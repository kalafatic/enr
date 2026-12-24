package ai.enr.compute.cuda;

import ai.enr.compute.ComputeBackend;
import ai.enr.compute.HybridKernels;
import ai.enr.compute.MlaKernels;
import ai.enr.compute.DeviceKvBackend;
import ai.enr.compute.DeviceInfo;
import ai.enr.compute.DeviceType;
import ai.enr.compute.cpu.CpuBackend;
import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;

import java.io.IOException;
import java.io.InputStream;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.HashSet;
import java.util.WeakHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.logging.Logger;

/**
 * CUDA compute backend: FFM bindings to the CUDA driver API with PTX kernels
 * embedded as resources. Falls back to CPU when the driver or a GPU is not
 * available; exposes genuine device information and VRAM accounting.
 */
public final class CudaBackend implements ComputeBackend, HybridKernels, MlaKernels, DeviceKvBackend {

    private static final Logger LOG = Logger.getLogger(CudaBackend.class.getName());
    private static final int BLOCK = 256;
    private static final int TILE = 16;

    private final CpuBackend cpuFallback = new CpuBackend();
    private final boolean available;
    // DP4A Q8_0 GEMV (llama.cpp-style int8 dot products) is superseded by the
    // aligned split-layout exact GEMV (gemv_q8_0_split_exact), which is both
    // bit-exact and ~+32% faster on real bandwidth, so the DP4A dispatch was
    // removed. The DP4A kernels remain compiled/loaded for reference only.
    private final int deviceOrdinal;
    private final String deviceName;
    private final long totalMemory;
    private final int smCount;
    private final String driverVersion;
    private final String unavailableReason;
    private final GpuCapabilities capabilities;
    private final KernelRegistry kernelRegistry;
    private final KernelPlan kernelPlan;
    private long sm120Module;
    private volatile boolean sm120ModuleAvailable;
    private long fnSm120GemvQ8_0SplitExact;
    private long fnSm120GemvQ8_0BatchExactSplit;

    private Arena arena;
    private long module;
    // Per-backend view of the process-wide shared CUDA context. The context is
    // created once and kept alive across model unload/reload; each CudaBackend
    // owns only its PTX modules and device allocations. modulesReady is the
    // explicit publication barrier for module/function handles.
    private volatile long context;
    private volatile boolean modulesReady;
    // Process-wide shared CUDA context. Model instances own their weights and
    // session state, but the device context (and its memory pool / address space)
    // is a runtime-level resource that must survive individual model
    // load/unload cycles so reloading a model never tears down and rebuilds the
    // CUDA context. Guarded by SHARED_CONTEXT_LOCK.
    private static final Object SHARED_CONTEXT_LOCK = new Object();
    private static volatile long sharedContext;
    private static volatile int sharedContextDevice = -1;
    private volatile boolean closed;
    private final AtomicLong allocatedBytes = new AtomicLong();
    private final AtomicLong peakAllocatedBytes = new AtomicLong();
    private final AtomicLong activeAllocationCount = new AtomicLong();
    private final AtomicLong deviceAllocationCount = new AtomicLong();
    private final AtomicLong deviceFreeCount = new AtomicLong();
    private final AtomicLong allocationFailureCount = new AtomicLong();
    private final AtomicLong cleanupFailureCount = new AtomicLong();
    // Transfer / expert-cache metrics measured at the actual copy and cache points.
    private final java.util.concurrent.atomic.LongAdder h2dBytes = new java.util.concurrent.atomic.LongAdder();
    private final java.util.concurrent.atomic.LongAdder h2dTransfers = new java.util.concurrent.atomic.LongAdder();
    private final java.util.concurrent.atomic.LongAdder h2dNanos = new java.util.concurrent.atomic.LongAdder();
    private final java.util.concurrent.atomic.LongAdder d2hBytes = new java.util.concurrent.atomic.LongAdder();
    private final java.util.concurrent.atomic.LongAdder d2hTransfers = new java.util.concurrent.atomic.LongAdder();
    private final java.util.concurrent.atomic.LongAdder d2hNanos = new java.util.concurrent.atomic.LongAdder();
    private final java.util.concurrent.atomic.LongAdder quantCacheHits = new java.util.concurrent.atomic.LongAdder();
    private final java.util.concurrent.atomic.LongAdder quantCacheMisses = new java.util.concurrent.atomic.LongAdder();
    private final java.util.concurrent.atomic.LongAdder quantCacheEvictions = new java.util.concurrent.atomic.LongAdder();
    private final java.util.concurrent.atomic.LongAdder h2dFailures = new java.util.concurrent.atomic.LongAdder();
    private final java.util.concurrent.atomic.LongAdder d2hFailures = new java.util.concurrent.atomic.LongAdder();
    private final java.util.concurrent.atomic.LongAdder d2dFailures = new java.util.concurrent.atomic.LongAdder();
    // Device-resident KV storage metrics (actual allocations/uploads/copies).
    private final java.util.concurrent.atomic.LongAdder deviceKvAllocations = new java.util.concurrent.atomic.LongAdder();
    private final java.util.concurrent.atomic.LongAdder deviceKvFrees = new java.util.concurrent.atomic.LongAdder();
    private final java.util.concurrent.atomic.LongAdder deviceKvUploads = new java.util.concurrent.atomic.LongAdder();
    private final java.util.concurrent.atomic.LongAdder deviceKvUploadBytes = new java.util.concurrent.atomic.LongAdder();
    private final java.util.concurrent.atomic.LongAdder deviceKvCopies = new java.util.concurrent.atomic.LongAdder();
    private final java.util.concurrent.atomic.LongAdder deviceKvCopyBytes = new java.util.concurrent.atomic.LongAdder();
    // Weak keys: transient activation arrays must never be kept alive by the
    // device cache (previously strong HashMap keys caused multi-GB heap retention
    // and MIMO long-prompt OOM). Model weight arrays remain strongly referenced
    // by ModelWeights and stay cached. Stale device pointers are reclaimed when
    // a weakly-held key becomes unreachable.
    private final java.util.Map<float[], DeviceTensor> deviceCache = new WeakHashMap<>();
    private final java.util.Map<Long, DeviceTensor> cachedFloatTensors = new java.util.HashMap<>();
    private long cachedFloatBytes;
    // Device-resident per-session hybrid state (DeltaNet recurrence, conv carry)
    // and compact KV caches, keyed weakly by the owning host float[] identity.
    private final Object residentLock = new Object();
    private final java.util.Map<float[], ResidentBuffer> residentBuffers = new WeakHashMap<>();
    private final java.util.Map<Long, ResidentBuffer> residentTracked = new java.util.HashMap<>();
    /** Resident-buffer accesses between full stale-entry sweeps (amortized O(1) cleanup). */
    private int residentAccessCount;
    private static final int RESIDENT_SWEEP_INTERVAL = 64;
    private final Object deviceKvLock = new Object();
    private final java.util.Map<Long, CudaDeviceKvBuffer> activeDeviceKv = new java.util.LinkedHashMap<>();
    private static final class CudaDeviceKvBuffer implements DeviceKvBuffer {
        final long ptr;
        final long bytes;
        final int elementCapacity;
        volatile boolean freed;
        CudaDeviceKvBuffer(long ptr, long bytes, int elementCapacity) {
            this.ptr = ptr;
            this.bytes = bytes;
            this.elementCapacity = elementCapacity;
        }
        @Override public long devicePointer() { return ptr; }
        @Override public long bytes() { return bytes; }
        @Override public int elementCapacity() { return elementCapacity; }
        @Override public boolean isFreed() { return freed; }
    }
    private static final class ResidentBuffer {
        final long ptr;
        final long bytes;
        int uploadedFloats;
        ResidentBuffer(long ptr, long bytes, int uploadedFloats) {
            this.ptr = ptr; this.bytes = bytes; this.uploadedFloats = uploadedFloats;
        }
    }
    // Reusable host staging buffer: FFM Arena.allocate zero-fills the entire
    // segment, so allocating a fresh confined arena for every H2D/D2H copy
    // dominated per-op inference latency (hundreds of MB zeroed per token).
    private final Object stagingLock = new Object();
    private long stagingPtr;
    private MemorySegment stagingSegment;
    private long stagingCapacity;


    /**
     * Size-classed device scratch pool for short-lived per-operator
     * temporaries. A decode step launches ~450 operators, each of which
     * previously paid a {@code cuMemAlloc}+{@code cuMemFree} pair (measured at
     * ~5-13 us and ~4-5 us respectively in CudaDriverPrimitiveCostTest), i.e.
     * a large share of the non-kernel decode time. Freed buffers up to
     * {@link #SCRATCH_POOL_MAX_CLASS} are recycled by power-of-two size class
     * instead of being returned to the driver. Pooled (currently free) buffers
     * are excluded from {@link #allocatedVramBytes()}, which reports
     * checked-out memory only; the retained amount is reported by
     * {@link #scratchPoolBytes()} and is returned to the device by
     * {@link #flushScratchPool()} from {@link #clearResidentBuffers()} and
     * {@code close()}. Reuse is safe because every launch and copy shares the
     * default stream, so a recycled buffer can never be written while an
     * earlier kernel still reads it.
     */
    private static final long SCRATCH_POOL_MAX_CLASS = 1L << 20;  // pool classes up to 1 MiB
    private static final long SCRATCH_POOL_MAX_BYTES = 64L << 20; // retain at most 64 MiB
    private static final int SCRATCH_POOL_MAX_PER_CLASS = 32;
    private static final int SCRATCH_POOL_MAX_CLASSES = 512;
    private final java.util.Map<Integer, java.util.ArrayDeque<long[]>> scratchPool =
            new java.util.HashMap<>();
    private long scratchPoolBytes; // guarded by scratchPool monitor
    private final java.util.Set<Long> scratchPoolPtrs = new java.util.HashSet<>(); // double-free guard

    private long fnMatmul;
    private long fnMatmulT;
    private long fnRmsnorm;
    private long fnSiluMul;
    private long fnAdd;
    private long fnMul;
    private long fnSoftmaxMasked;
    private long fnScaleInplace;

    private long quantModule;
    private long fnGemvQ4K;
    private long fnGemvQ6K;
    private long fusedModule;
    private long fnGemvQ4KFast;
    private long fnGemvQ6KFast;
    private long fnRope;
    private long fnKvAppend;
    private long fnAttentionDecode;
    private long fnAddInplace;
    private long fnDeqBlock;
    private long fnEmbedding;
    private long hybridModule;
    private long fnGemvQ8_0;
    private long fnDeltaRule;
    private long fnConv1d;
    private long fnRopeHalf;
    private long fnSigmoidMul;
    private long fnDeltaRuleBatch;
    private long fnConv1dBatch;
    private long fnRmsnormGatedSilu;
    private long fnRmsnormGatedSigmoid;
    private long fnRopeHalfBatch;
    private long fnHybridAttention;
    private long fnHybridAttentionIndexed;
    private long fnQkvGather;
    private long fnSsmGateActivation;
    private long fnMamba2Conv;
    private long fnMamba2Scan;
    private long fnMamba2GroupNorm;
    private long prefillModule;
    private long fnGemvQ4KWarp;
    private long fnGemvQ6KWarp;
    private long fnGemvQ4KBatch;
    private long fnGemvQ6KBatch;
    private long fnEmbeddingBatchQ4K;
    private long fnEmbeddingBatchQ6K;
    private long fnRopeLlamaBatch;
    private long fnKvAppendBatch;
    private long fnKvAppendBatchF16;
    private long fnAttentionPrefill;
    private long fnAttentionPrefillMma;
    private long fnAttentionPrefillMmaMw;
    private long fnAttentionPrefillMmaMw16;
    private long fnAttentionPrefillMmaMw64;
    private long fnAttentionPrefillMmaMwF16;
    private long fnAttentionPrefillMmaMw16F16;
    private long fnAttentionPrefillMmaMw64F16;
    private long fnQuantizeXQ8_1;
    private long fnGemmQ4KMmq;
    private long fnQuantizeXMmqQ8_1;
    private long fnSiluMulQuantizeMmq;
    private long fnGemmQ4KMmqMma;
    private long fnGemmQ6KMmqMma;
    private long fnGemmQ4KMmqMmaAdd;
    private long fnGemmQ6KMmqMmaAdd;
    private long fnGemmQ4KMmqMmaStreamK;
    private long fnGemmQ6KMmqMmaStreamK;
    private long fnGemmQ4KMmqMmaStreamKAdd;
    private long fnGemmQ6KMmqMmaStreamKAdd;
    private long fnGemmMmqStreamKFixup;
    private long fnGemvQ4KQkv;
    private long fnGemvQ6KQkv;
    private long fnGemvQ4KAdd;
    private long fnGemvQ6KAdd;
    private long fnGateUpSiluQ4K;
    private long fnGateUpSiluQ6K;
    private long fnRopeLlamaDual;
    private long fnGemmQ4KMma;
    private long fnGemmQ6KMma;
    private long fnDequantQ4KF16;
    private long fnDequantQ6KF16;
    private long fnGemmF16Mma;
    private long fnGemvQ4KRow2;
    private long fnGemvQ6KRow2;
    private long fnAttentionDecodeWarps;
    private long fnAttentionDecodeWarpsF16;
    private long fnAttentionDecodeSplitG1;
    private long fnAttentionDecodeSplitG2;
    private long fnAttentionDecodeSplitG3;
    private long fnAttentionDecodeSplitG4;
    private long fnAttentionDecodeCombine;
    private long fnQkvRopeFused;
    private long fnEmbeddingDyn;
    private long fnQkvRopeFusedDyn;
    private long fnRopeLlamaDualDyn;
    private long fnRmsnormHeadsBatch;
    private long fnAddQkvBiasBatch;
    private long fnAddBiasVec;
    private long fnAttentionDecodeWarpsDyn;
    private long fnAttentionDecodeWarpsF16Dyn;
    private long fnAttentionDecodeSplitG1Dyn;
    private long fnAttentionDecodeSplitG2Dyn;
    private long fnAttentionDecodeSplitG3Dyn;
    private long fnAttentionDecodeSplitG4Dyn;
    private long fnQuantizeQ8_1Decode;
    private long fnMmvqQ4K;
    private long fnMmvqQ6K;
    private long fnMmvqQ4KAdd;
    private long fnMmvqQ6KAdd;
    private long fnMmvqGateUpSiluQ4K;
    private long fnMmvqGateUpSiluQ6K;
    private long fnArgmax;
    private long fnQuantizeQ8;
    private long fnGemvQ4KDp4a;
    private long fnGemvQ4KDp4aAdd;
    private long fnGateUpSiluQ4KDp4a;
    private long fnGateUpSiluQ4KShared;
    private long fnGemvQ4KAddShared;
    private long fnGemvQ4KShared;
    private long fnGemvQ8_0Warp;
    private long fnGemvQ8_0BatchExact;
    private long fnGemvQ8_0Dp4a;
    private long fnDequantQ8_0F16;
    private long fnMlaDecode;
    // Q8_0 aligned split-layout kernels (repack + consumers). Q8_0 weights are
    // repacked on first upload into [int8 data | fp16 scales] (same total bytes)
    // so decode GEMV reads are 32-byte-aligned and contiguous.
    private long fnRepackQ8_0;
    private long fnGemvQ8_0SplitExact;
    private long fnGemvQ8_0BatchExactSplit;
    private long fnDequantQ8_0SplitF16;
    // Reusable dense-extension kernels (row norm, activations, biases, softcap,
    // generic attention with headDim <= 256 / SWA / score softcap).
    private long fnRowNorm;
    private long fnGatedActivation;
    private long fnInplaceActivation;
    private long fnAddBiasBatch;
    private long fnLogitSoftcap;
    private long fnAttentionPrefillExt;
    private long fnAttentionDecodeExt;
    private long fnAttentionDecodeExtF16;
    private long fnAttentionDecodeExtDyn;
    private long fnAttentionDecodeExtF16Dyn;
    private long fnEmbeddingQ8_0Split;
    private long fnEmbeddingQ8_0SplitDyn;
    private long fnEmbeddingBatchQ8_0Split;
    private long fnGemvQ5KWarp;
    private long fnGemvQ5KBatch;
    private long fnEmbeddingQ5K;
    private long fnEmbeddingQ5KDyn;
    private long fnEmbeddingBatchQ5K;
    private long fnGemvExtraWarp;
    private long fnGemvExtraBatch;
    private long fnEmbeddingExtra;
    private long fnEmbeddingExtraDyn;
    private long fnEmbeddingExtraBatch;
    private final java.util.Map<float[], Long> mlaWeightCache = new java.util.HashMap<>();
    private long mlaWeightCachedBytes;
    private long convScratchPtr;
    private long convScratchBytes;
    // Optional CUDA graph capture/replay (reference: llama.cpp ggml/src/ggml-cuda/ggml-cuda.cu
    // ggml_cuda_graph_evaluate_and_capture / ggml_backend_cuda_graph_compute and
    // ggml_cuda_stream). Graphs run on a dedicated non-blocking stream; default
    // launches continue to use stream 0. Disable via -Denr.cuda.graphs=false
    // or ENR_CUDA_GRAPHS=false.
    private final boolean cudaGraphsEnabled = Boolean.parseBoolean(
            System.getProperty("enr.cuda.graphs",
                    System.getenv().getOrDefault("ENR_CUDA_GRAPHS", "true")));
    private final Object graphLock = new Object();
    private final java.util.Set<Long> graphExecs = new java.util.HashSet<>();
    private final ThreadLocal<Long> launchStreamOverride = new ThreadLocal<>();
    private static final int GRAPH_PARAM_SLOTS = 4;
    private long graphStream;
    private long graphParamsHost;
    private final long[] graphParamEvents = new long[GRAPH_PARAM_SLOTS];
    private int graphParamSlot;
    private boolean graphCaptureActive;
    private volatile boolean graphsDisabledByFailure;
    private volatile String graphFailureReason;
    // Optional per-kernel profiler (disabled by default; zero overhead when off).
    private boolean profileEnabled;
    private final java.util.Map<Long, String> kernelNames = new java.util.HashMap<>();
    private final java.util.List<ProfileRecord> profileRecords = new java.util.ArrayList<>();
    private record ProfileRecord(String op, long startEvent, long endEvent, long hostNanos) {}
    private final ThreadLocal<LaunchScratch> launchScratch = ThreadLocal.withInitial(LaunchScratch::new);
    private record QuantKey(byte[] data, int byteOffset, int rows, int cols, int ggmlType) {}
    private static final class CachedWeight {
        final QuantKey key;
        final long ptr;
        final long bytes;
        boolean pinned;
        int activeUses;
        CachedWeight(QuantKey key, long ptr, long bytes) {
            this.key = key;
            this.ptr = ptr;
            this.bytes = bytes;
        }
    }
    private final java.util.LinkedHashMap<QuantKey, CachedWeight> quantWeightCache =
            new java.util.LinkedHashMap<>(64, 0.75f, true);
    private long quantWeightCacheBytes;
    /** Bytes currently evictable (unpinned and not leased by an active operation). */
    private long quantWeightCacheReclaimableBytes;
    /** O(1) pointer index for explicit release/ownership checks (mirrors cachedFloatTensors). */
    private final java.util.concurrent.ConcurrentHashMap<Long, CachedWeight> cachedWeightByPtr =
            new java.util.concurrent.ConcurrentHashMap<>();
    /** Uncached weight pointers returned by the legacy raw-pointer hook; freed on explicit free or close. */
    private final java.util.concurrent.ConcurrentHashMap<Long, Long> detachedWeightAllocations =
            new java.util.concurrent.ConcurrentHashMap<>();

    public CudaBackend() {
        GpuCapabilities detected = GpuDetector.detect();
        this.capabilities = detected;
        boolean ok = detected.available();
        this.available = ok;
        this.deviceOrdinal = ok ? detected.deviceIndex() : -1;
        this.deviceName = ok ? detected.deviceName() : "unknown";
        this.totalMemory = ok ? detected.totalMemoryBytes() : 0L;
        this.smCount = ok ? detected.smCount() : 0;
        this.driverVersion = detected.driverCudaVersion() > 0
                ? String.valueOf(detected.driverCudaVersion()) : "unknown";
        this.unavailableReason = ok ? null : detected.hardwareReason();
        this.kernelRegistry = KernelRegistry.builtins();
        this.kernelPlan = new KernelPlan(detected, kernelRegistry,
                this::isKernelRuntimeAvailable);
    }

    /** Verified hardware/toolkit capabilities discovered at runtime initialization. */
    public GpuCapabilities capabilities() {
        return capabilities;
    }

    public KernelRegistry kernelRegistry() {
        return kernelRegistry;
    }

    public KernelPlan kernelPlan() {
        return kernelPlan;
    }

    /** Planning-time selection using the backend's capability snapshot and registry. */
    public KernelSelection selectKernel(KernelQuery query) {
        return kernelPlan.select(query);
    }

    /** Plans a single-token quantized matvec (decode) request. */
    public KernelSelection planQuantMatvec(int ggmlType, int in, int out) {
        return kernelPlan.select(KernelQuery.builder(KernelOp.QUANT_MATVEC)
                .ggmlType(ggmlType).inDim(in).outDim(out).seqLen(1)
                .mode(ExecutionMode.DECODE).build());
    }

    /** Plans a quantized matmul (prefill/batch) request. */
    public KernelSelection planQuantMatmul(int ggmlType, int in, int out, int seqLen) {
        return kernelPlan.select(KernelQuery.builder(KernelOp.QUANT_MATMUL)
                .ggmlType(ggmlType).inDim(in).outDim(out).seqLen(seqLen)
                .mode(ExecutionMode.PREFILL).build());
    }

    /** Four-level support status (hardware, toolkit, kernel, runtime). */
    public GpuSupportStatus supportStatus() {
        boolean hardware = capabilities.available();
        boolean toolkit = capabilities.toolkitSupported();
        KernelSelection probe = kernelPlan.select(KernelQuery.builder(KernelOp.MATMUL_F32)
                .inDim(128).outDim(128).seqLen(1).build());
        boolean kernel = hardware && toolkit && probe.available();
        boolean runtime = modulesReady && !closed;
        String detail = hardware
                ? capabilities.deviceName() + " " + capabilities.compileTarget()
                + " driver CUDA " + capabilities.driverVersionString()
                + "; toolkit=" + toolkit + " (" + capabilities.toolkitReason() + ")"
                + "; kernel=" + (probe.available() ? probe.kernelId() : probe.reason())
                + "; runtime=" + runtime
                : capabilities.hardwareReason();
        return new GpuSupportStatus(hardware, toolkit, kernel, runtime, detail);
    }

    /** True when the isolated SM120 module was loaded and its symbols resolved. */
    public boolean sm120ModuleAvailable() {
        return sm120ModuleAvailable;
    }

    public long fnSm120GemvQ8_0SplitExact() {
        return fnSm120GemvQ8_0SplitExact;
    }

    public long fnSm120GemvQ8_0BatchExactSplit() {
        return fnSm120GemvQ8_0BatchExactSplit;
    }

    private boolean isKernelRuntimeAvailable(KernelDescriptor descriptor) {
        if (descriptor == null) {
            return false;
        }
        if (GpuKernelDescriptors.SM120_PTX.equals(descriptor.moduleResource())) {
            // Before modules are initialized, eligibility is purely capability/
            // toolkit based; once initialized, an optional module failure must
            // exclude exact-architecture descriptors at selection time.
            return !modulesReady || sm120ModuleAvailable;
        }
        return true;
    }

    @Override
    public String name() {
        return "cuda";
    }

    @Override
    public DeviceInfo deviceInfo() {
        if (!available) {
            return DeviceInfo.unavailable(DeviceType.CUDA, 0, unavailableReason);
        }
        try (Arena probe = Arena.ofConfined()) {
            if (context != 0L) bindContext();
            long[] info = CudaDriver.cuMemGetInfo(probe);
            return new DeviceInfo(deviceOrdinal, DeviceType.CUDA, deviceName,
                    totalMemory, info[0], driverVersion, true);
        } catch (Throwable t) {
            return new DeviceInfo(deviceOrdinal, DeviceType.CUDA, deviceName,
                    totalMemory, 0, driverVersion, true);
        }
    }

    /**
     * Capability contract for the INT8 Tensor-Core MMQ prefill GEMM kernels.
     * Supported weight formats are Q4_K and Q6_K (read directly from their GGUF
     * blocks); K must be a multiple of 256 (one K-quant superblock) and the
     * batch must contain more than one token (decode uses the GEMV path).
     */
    public boolean supportsMmqMma(int ggmlType, int k, int seq) {
        return available
                && capabilities.supportsInt8TensorCores()
                && (ggmlType == GgufQuant.GGML_TYPE_Q4_K || ggmlType == GgufQuant.GGML_TYPE_Q6_K)
                && (k & 255) == 0 && seq >= 2;
    }

    /** Dynamic shared-memory bytes for the INT8-MMA MMQ kernel tile (I=128, J tokens). */
    public int mmqMmaSharedBytes(int j) {
        return (j * 36 + 128 * 76) * 4;
    }

    /** Streaming multiprocessor count reported by the CUDA device, 0 if unavailable. */
    public int smCount() {
        return smCount;
    }

    /**
     * Capability contract for the multi-warp FP16-MMA prefill attention kernel
     * ({@code attention_prefill_mma_mw}). Supported shape: standard dense causal
     * GQA/MHA attention with head dimension 128 and an integral query/KV head
     * ratio. Hybrid, MLA and recurrent attention paths must not use this kernel.
     */
    public boolean supportsMultiWarpAttention(int headDim, int heads, int kvHeads) {
        return available && capabilities.supportsFp16TensorCores()
                && headDim == 128 && heads > 0 && kvHeads > 0 && heads % kvHeads == 0;
    }

    /** Dynamic shared-memory bytes for {@code attention_prefill_mma_mw} with the given warp count. */
    public int multiWarpAttentionSharedBytes(int nwarps) {
        return multiWarpAttentionSharedBytes(nwarps, 32);
    }

    /** Dynamic shared-memory bytes for the multi-warp attention kernel with NKEY keys per tile. */
    public int multiWarpAttentionSharedBytes(int nwarps, int nkey) {
        // nwarps*[16][136] Q + [nkey][136] K + [128][nkey+8] V^T, all fp16.
        // P is kept in registers and packed directly for the PV MMA A operand.
        return (nwarps * 16 * 136 + nkey * 136 + 128 * (nkey + 8)) * 2;
    }

    /** Maximum dynamic shared-memory budget configured for the multi-warp attention kernels. */
    public int maxMultiWarpAttentionSharedBytes() {
        return 89088;
    }

    /** Maximum block warps allowed by the compiled kernel resource limits. */
    public int maxWarpsForMultiWarpAttention(int nkey, boolean half) {
        ensureReady();
        long fn = nkey == 16 ? (half ? fnAttentionPrefillMmaMw16F16 : fnAttentionPrefillMmaMw16)
                : nkey == 64 ? (half ? fnAttentionPrefillMmaMw64F16 : fnAttentionPrefillMmaMw64)
                : (half ? fnAttentionPrefillMmaMwF16 : fnAttentionPrefillMmaMw);
        try {
            return Math.max(1, CudaDriver.cuFuncGetAttribute(0, fn) / 32);
        } catch (Throwable t) {
            return 8;
        }
    }

    /**
     * Returns the process-wide CUDA context for the given device, creating it on
     * first use. The context is owned by the runtime, not by any single model
     * instance: {@link #close()} releases model-owned resources but leaves the
     * context alive so subsequent model loads reuse the same address space and
     * memory pool. Destroyed only by {@link #destroySharedContext()}.
     */
    private static long acquireSharedContext(int deviceOrdinal) {
        synchronized (SHARED_CONTEXT_LOCK) {
            if (sharedContext != 0L && sharedContextDevice == deviceOrdinal) {
                return sharedContext;
            }
            if (sharedContext != 0L) {
                // A different device was requested after the context was created;
                // keep the existing context (single-GPU runtime) rather than
                // tearing it down underneath another model.
                return sharedContext;
            }
            try (Arena local = Arena.ofConfined()) {
                long created = CudaDriver.cuCtxCreate(local, deviceOrdinal);
                int rc = CudaDriver.cuCtxSetCurrent(created);
                if (rc != CudaDriver.CUDA_SUCCESS) {
                    try { CudaDriver.cuCtxDestroy(created); } catch (Throwable ignored) {}
                    throw new IllegalStateException("cuCtxSetCurrent after create failed: " + rc);
                }
                sharedContext = created;
                sharedContextDevice = deviceOrdinal;
            } catch (Throwable t) {
                throw new IllegalStateException("Shared CUDA context creation failed: " + t.getMessage(), t);
            }
            return sharedContext;
        }
    }

    /** Destroys the process-wide CUDA context (explicit runtime shutdown). */
    public static void destroySharedContext() {
        synchronized (SHARED_CONTEXT_LOCK) {
            if (sharedContext != 0L) {
                try { CudaDriver.cuCtxDestroy(sharedContext); } catch (Throwable ignored) {}
                sharedContext = 0L;
                sharedContextDevice = -1;
            }
        }
    }

    /**
     * Explicitly binds this backend's shared context to the calling OS thread.
     *
     * <p>ENR executes requests on virtual threads. A Java ThreadLocal is NOT a
     * valid cache for CUDA context affinity: a virtual thread may resume on a
     * different carrier OS thread after unmounting (locks, blocking calls), and
     * CUDA's current-context slot is per OS thread, not per Java thread. Always
     * issuing {@code cuCtxSetCurrent} here (mirroring llama.cpp's
     * {@code ggml_cuda_set_device} / {@code cudaSetDevice} pattern on every CUDA
     * entry) guarantees the context is current on whichever OS thread executes
     * the driver call. The operation is idempotent and cheap relative to kernel
     * launches.</p>
     */
    private void bindContext() {
        long ctx = context;
        if (ctx == 0L) {
            return;
        }
        try {
            int rc = CudaDriver.cuCtxSetCurrent(ctx);
            if (rc != CudaDriver.CUDA_SUCCESS) {
                throw new IllegalStateException("cuCtxSetCurrent failed: " + rc);
            }
        } catch (IllegalStateException e) {
            throw e;
        } catch (Throwable t) {
            throw new IllegalStateException("CUDA context bind failed: " + t.getMessage(), t);
        }
    }

    private void ensureReady() {
        if (closed) {
            throw new IllegalStateException("CUDA backend is closed");
        }
        if (!available) {
            throw new IllegalStateException("CUDA backend unavailable: " + unavailableReason);
        }
        if (!modulesReady) {
            synchronized (this) {
                if (closed) {
                    throw new IllegalStateException("CUDA backend is closed");
                }
                if (!modulesReady) {
                    initModule();
                }
            }
        }
        // Context affinity is per OS thread; bind after the module-ready
        // publication barrier so every caller thread has a valid current context.
        bindContext();
    }

    private void initModule() {
        try {
            arena = Arena.ofShared();
            context = acquireSharedContext(deviceOrdinal);
            // CUDA context binding MUST precede cuModuleLoadData: a fresh request
            // thread (or carrier after virtual-thread migration) has no current
            // context even though the shared context exists, which produced
            // CUDA_ERROR_INVALID_CONTEXT (201).
            bindContext();
            String ptx = loadPtx();
            try (Arena local = Arena.ofConfined()) {
                MemorySegment ptxSeg = local.allocateFrom(ptx, StandardCharsets.UTF_8);
                module = CudaDriver.cuModuleLoadData(arena, ptxSeg);
            }
            fnMatmul = CudaDriver.cuModuleGetFunction(arena, module, "matmul");
            fnMatmulT = CudaDriver.cuModuleGetFunction(arena, module, "matmulT");
            fnRmsnorm = CudaDriver.cuModuleGetFunction(arena, module, "rmsnorm");
            fnSiluMul = CudaDriver.cuModuleGetFunction(arena, module, "silu_mul");
            fnAdd = CudaDriver.cuModuleGetFunction(arena, module, "add");
            fnMul = CudaDriver.cuModuleGetFunction(arena, module, "mul");
            fnSoftmaxMasked = CudaDriver.cuModuleGetFunction(arena, module, "softmax_rows_masked");
            fnScaleInplace = CudaDriver.cuModuleGetFunction(arena, module, "scale_inplace");
            String quantPtx = loadResource("/ai/enr/compute/cuda/enr_quant_kernels.ptx");
            try (Arena local = Arena.ofConfined()) {
                MemorySegment quantSeg = local.allocateFrom(quantPtx, StandardCharsets.UTF_8);
                quantModule = CudaDriver.cuModuleLoadData(arena, quantSeg);
            }
            fnGemvQ4K = CudaDriver.cuModuleGetFunction(arena, quantModule, "gemv_q4_k");
            fnGemvQ6K = CudaDriver.cuModuleGetFunction(arena, quantModule, "gemv_q6_k");
            String fusedPtx = loadResource("/ai/enr/compute/cuda/fused_kernels.ptx");
            try (Arena local = Arena.ofConfined()) {
                MemorySegment fusedSeg = local.allocateFrom(fusedPtx, StandardCharsets.UTF_8);
                fusedModule = CudaDriver.cuModuleLoadData(arena, fusedSeg);
            }
            fnGemvQ4KFast = CudaDriver.cuModuleGetFunction(arena, fusedModule, "gemv_q4_k");
            fnGemvQ6KFast = CudaDriver.cuModuleGetFunction(arena, fusedModule, "gemv_q6_k");
            fnRope = CudaDriver.cuModuleGetFunction(arena, fusedModule, "rope");
            fnKvAppend = CudaDriver.cuModuleGetFunction(arena, fusedModule, "kv_append");
            fnAttentionDecode = CudaDriver.cuModuleGetFunction(arena, fusedModule, "attention_decode");
            fnAddInplace = CudaDriver.cuModuleGetFunction(arena, fusedModule, "add_inplace");
            fnDeqBlock = CudaDriver.cuModuleGetFunction(arena, fusedModule, "deq_block");
            fnEmbedding = CudaDriver.cuModuleGetFunction(arena, fusedModule, "embedding");
            String hybridPtx = loadResource("/ai/enr/compute/cuda/enr_hybrid_kernels.ptx");
            try (Arena local = Arena.ofConfined()) {
                MemorySegment hybridSeg = local.allocateFrom(hybridPtx, StandardCharsets.UTF_8);
                hybridModule = CudaDriver.cuModuleLoadData(arena, hybridSeg);
            }
            fnGemvQ8_0 = CudaDriver.cuModuleGetFunction(arena, hybridModule, "gemv_q8_0");
            fnDeltaRule = CudaDriver.cuModuleGetFunction(arena, hybridModule, "delta_rule_recurrent");
            fnConv1d = CudaDriver.cuModuleGetFunction(arena, hybridModule, "conv1d_causal_silu");
            fnRopeHalf = CudaDriver.cuModuleGetFunction(arena, hybridModule, "rope_half");
            fnSigmoidMul = CudaDriver.cuModuleGetFunction(arena, hybridModule, "sigmoid_mul");
            fnDeltaRuleBatch = CudaDriver.cuModuleGetFunction(arena, hybridModule, "delta_rule_batch");
            fnConv1dBatch = CudaDriver.cuModuleGetFunction(arena, hybridModule, "conv1d_batch_causal_silu");
            fnRmsnormGatedSilu = CudaDriver.cuModuleGetFunction(arena, hybridModule, "rmsnorm_gated_silu");
            fnRmsnormGatedSigmoid = CudaDriver.cuModuleGetFunction(arena, hybridModule, "rmsnorm_gated_sigmoid");
            fnRopeHalfBatch = CudaDriver.cuModuleGetFunction(arena, hybridModule, "rope_half_batch");
            fnHybridAttention = CudaDriver.cuModuleGetFunction(arena, hybridModule, "hybrid_attention");
            fnHybridAttentionIndexed = CudaDriver.cuModuleGetFunction(arena, hybridModule, "hybrid_attention_indexed");
            fnQkvGather = CudaDriver.cuModuleGetFunction(arena, hybridModule, "qkv_gather");
            fnSsmGateActivation = CudaDriver.cuModuleGetFunction(arena, hybridModule, "ssm_gate_activation");
            fnMamba2Conv = CudaDriver.cuModuleGetFunction(arena, hybridModule, "mamba2_conv_batch");
            fnMamba2Scan = CudaDriver.cuModuleGetFunction(arena, hybridModule, "mamba2_scan_batch");
            fnMamba2GroupNorm = CudaDriver.cuModuleGetFunction(arena, hybridModule, "mamba2_group_norm");
            String prefillPtx = loadResource("/ai/enr/compute/cuda/enr_prefill_kernels.ptx");
            try (Arena local = Arena.ofConfined()) {
                MemorySegment prefillSeg = local.allocateFrom(prefillPtx, StandardCharsets.UTF_8);
                prefillModule = CudaDriver.cuModuleLoadData(arena, prefillSeg);
            }
            fnGemvQ4KWarp = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q4_k_warp");
            fnGemvQ6KWarp = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q6_k_warp");
            fnGemvQ4KBatch = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q4_k_batch");
            fnGemvQ6KBatch = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q6_k_batch");
            fnEmbeddingBatchQ4K = CudaDriver.cuModuleGetFunction(arena, prefillModule, "embedding_batch_q4_k");
            fnEmbeddingBatchQ6K = CudaDriver.cuModuleGetFunction(arena, prefillModule, "embedding_batch_q6_k");
            fnRopeLlamaBatch = CudaDriver.cuModuleGetFunction(arena, prefillModule, "rope_llama_batch");
            fnKvAppendBatch = CudaDriver.cuModuleGetFunction(arena, prefillModule, "kv_append_batch");
            fnKvAppendBatchF16 = CudaDriver.cuModuleGetFunction(arena, prefillModule, "kv_append_batch_f16");
            fnAttentionPrefill = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_prefill");
            fnAttentionPrefillMma = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_prefill_mma");
            fnAttentionPrefillMmaMw = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_prefill_mma_mw");
            fnAttentionPrefillMmaMw16 = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_prefill_mma_mw16");
            fnAttentionPrefillMmaMw64 = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_prefill_mma_mw64");
            fnAttentionPrefillMmaMwF16 = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_prefill_mma_mw_f16");
            fnAttentionPrefillMmaMw16F16 = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_prefill_mma_mw16_f16");
            fnAttentionPrefillMmaMw64F16 = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_prefill_mma_mw64_f16");
            // Multi-warp attention uses up to 89,088 B dynamic shared memory (>48 KiB default).
            int mwMaxShared = maxMultiWarpAttentionSharedBytes();
            for (long fn : new long[]{fnAttentionPrefillMmaMw, fnAttentionPrefillMmaMw16,
                    fnAttentionPrefillMmaMw64, fnAttentionPrefillMmaMwF16,
                    fnAttentionPrefillMmaMw16F16, fnAttentionPrefillMmaMw64F16}) {
                int rcAttr = CudaDriver.cuFuncSetAttribute(
                        CudaDriver.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        fn, mwMaxShared);
                if (rcAttr != CudaDriver.CUDA_SUCCESS) {
                    throw new IllegalStateException("cuFuncSetAttribute(attention_prefill_mma_mw) failed: " + rcAttr);
                }
            }
            fnQuantizeXQ8_1 = CudaDriver.cuModuleGetFunction(arena, prefillModule, "quantize_x_q8_1");
            fnGemmQ4KMmq = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemm_q4_k_mmq");
            fnQuantizeXMmqQ8_1 = CudaDriver.cuModuleGetFunction(arena, prefillModule, "quantize_x_mmq_q8_1");
            fnSiluMulQuantizeMmq = CudaDriver.cuModuleGetFunction(arena, prefillModule, "silu_mul_quantize_mmq");
            fnGemmQ4KMmqMma = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemm_q4_k_mmq_mma");
            fnGemmQ6KMmqMma = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemm_q6_k_mmq_mma");
            fnGemmQ4KMmqMmaAdd = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemm_q4_k_mmq_mma_add");
            fnGemmQ6KMmqMmaAdd = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemm_q6_k_mmq_mma_add");
            fnGemmQ4KMmqMmaStreamK = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemm_q4_k_mmq_mma_stream_k");
            fnGemmQ6KMmqMmaStreamK = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemm_q6_k_mmq_mma_stream_k");
            fnGemmQ4KMmqMmaStreamKAdd = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemm_q4_k_mmq_mma_stream_k_add");
            fnGemmQ6KMmqMmaStreamKAdd = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemm_q6_k_mmq_mma_stream_k_add");
            fnGemmMmqStreamKFixup = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemm_mmq_stream_k_fixup");
            fnGemvQ4KQkv = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q4_k_qkv");
            fnGemvQ6KQkv = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q6_k_qkv");
            fnGemvQ4KAdd = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q4_k_add");
            fnGemvQ6KAdd = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q6_k_add");
            fnGateUpSiluQ4K = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gate_up_silu_q4_k");
            fnGateUpSiluQ6K = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gate_up_silu_q6_k");
            fnRopeLlamaDual = CudaDriver.cuModuleGetFunction(arena, prefillModule, "rope_llama_dual");
            fnGemmQ4KMma = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemm_q4_k_mma");
            fnGemmQ6KMma = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemm_q6_k_mma");
            fnDequantQ4KF16 = CudaDriver.cuModuleGetFunction(arena, prefillModule, "dequant_q4_k_to_f16");
            fnDequantQ6KF16 = CudaDriver.cuModuleGetFunction(arena, prefillModule, "dequant_q6_k_to_f16");
            fnGemmF16Mma = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemm_f16_mma");
            fnGemvQ4KRow2 = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q4_k_row2");
            fnGemvQ6KRow2 = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q6_k_row2");
            fnAttentionDecodeWarps = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_decode_warps");
            fnAttentionDecodeWarpsF16 = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_decode_warps_f16");
            fnAttentionDecodeSplitG1 = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_decode_gqa_split_g1");
            fnAttentionDecodeSplitG2 = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_decode_gqa_split_g2");
            fnAttentionDecodeSplitG3 = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_decode_gqa_split_g3");
            fnAttentionDecodeSplitG4 = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_decode_gqa_split_g4");
            fnAttentionDecodeCombine = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_decode_combine");
            fnQkvRopeFused = CudaDriver.cuModuleGetFunction(arena, prefillModule, "qkv_rope_fused");
            fnEmbeddingDyn = CudaDriver.cuModuleGetFunction(arena, prefillModule, "embedding_dyn");
            fnQkvRopeFusedDyn = CudaDriver.cuModuleGetFunction(arena, prefillModule, "qkv_rope_fused_dyn");
            fnRopeLlamaDualDyn = CudaDriver.cuModuleGetFunction(arena, prefillModule, "rope_llama_dual_dyn");
            fnRmsnormHeadsBatch = CudaDriver.cuModuleGetFunction(arena, prefillModule, "rmsnorm_heads_batch");
            fnAddQkvBiasBatch = CudaDriver.cuModuleGetFunction(arena, prefillModule, "add_qkv_bias_batch");
            fnAddBiasVec = CudaDriver.cuModuleGetFunction(arena, prefillModule, "add_bias_vec");
            fnAttentionDecodeWarpsDyn = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_decode_warps_dyn");
            fnAttentionDecodeWarpsF16Dyn = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_decode_warps_f16_dyn");
            fnAttentionDecodeSplitG1Dyn = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_decode_gqa_split_g1_dyn");
            fnAttentionDecodeSplitG2Dyn = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_decode_gqa_split_g2_dyn");
            fnAttentionDecodeSplitG3Dyn = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_decode_gqa_split_g3_dyn");
            fnAttentionDecodeSplitG4Dyn = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_decode_gqa_split_g4_dyn");
            fnQuantizeQ8_1Decode = CudaDriver.cuModuleGetFunction(arena, prefillModule, "quantize_q8_1_decode");
            fnMmvqQ4K = CudaDriver.cuModuleGetFunction(arena, prefillModule, "mmvq_q4_k");
            fnMmvqQ6K = CudaDriver.cuModuleGetFunction(arena, prefillModule, "mmvq_q6_k");
            fnMmvqQ4KAdd = CudaDriver.cuModuleGetFunction(arena, prefillModule, "mmvq_q4_k_add");
            fnMmvqQ6KAdd = CudaDriver.cuModuleGetFunction(arena, prefillModule, "mmvq_q6_k_add");
            fnMmvqGateUpSiluQ4K = CudaDriver.cuModuleGetFunction(arena, prefillModule, "mmvq_gate_up_silu_q4_k");
            fnMmvqGateUpSiluQ6K = CudaDriver.cuModuleGetFunction(arena, prefillModule, "mmvq_gate_up_silu_q6_k");
            fnArgmax = CudaDriver.cuModuleGetFunction(arena, prefillModule, "argmax_f32");
            fnQuantizeQ8 = CudaDriver.cuModuleGetFunction(arena, prefillModule, "quantize_q8_0");
            fnGemvQ4KDp4a = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q4_k_dp4a");
            fnGemvQ4KDp4aAdd = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q4_k_dp4a_add");
            fnGateUpSiluQ4KDp4a = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gate_up_silu_q4_k_dp4a");
            fnGateUpSiluQ4KShared = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gate_up_silu_q4_k_shared");
            fnGemvQ4KAddShared = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q4_k_add_shared");
            fnGemvQ4KShared = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q4_k_shared");
            fnGemvQ8_0Warp = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q8_0_warp");
            fnGemvQ8_0BatchExact = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q8_0_batch_exact");
            fnGemvQ8_0Dp4a = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q8_0_dp4a");
            fnDequantQ8_0F16 = CudaDriver.cuModuleGetFunction(arena, prefillModule, "dequant_q8_0_to_f16");
            fnMlaDecode = CudaDriver.cuModuleGetFunction(arena, prefillModule, "mla_decode");
            fnRepackQ8_0 = CudaDriver.cuModuleGetFunction(arena, prefillModule, "repack_q8_0_split");
            fnGemvQ8_0SplitExact = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q8_0_split_exact");
            fnGemvQ8_0BatchExactSplit = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q8_0_batch_exact_split");
            fnDequantQ8_0SplitF16 = CudaDriver.cuModuleGetFunction(arena, prefillModule, "dequant_q8_0_split_to_f16");
            fnRowNorm = CudaDriver.cuModuleGetFunction(arena, prefillModule, "row_norm");
            fnGatedActivation = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gated_activation");
            fnInplaceActivation = CudaDriver.cuModuleGetFunction(arena, prefillModule, "inplace_activation");
            fnAddBiasBatch = CudaDriver.cuModuleGetFunction(arena, prefillModule, "add_bias_batch");
            fnLogitSoftcap = CudaDriver.cuModuleGetFunction(arena, prefillModule, "logit_softcap");
            fnAttentionPrefillExt = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_prefill_ext");
            fnAttentionDecodeExt = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_decode_ext");
            fnAttentionDecodeExtF16 = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_decode_ext_f16");
            fnAttentionDecodeExtDyn = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_decode_ext_dyn");
            fnAttentionDecodeExtF16Dyn = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_decode_ext_f16_dyn");
            fnEmbeddingQ8_0Split = CudaDriver.cuModuleGetFunction(arena, prefillModule, "embedding_q8_0_split");
            fnEmbeddingQ8_0SplitDyn = CudaDriver.cuModuleGetFunction(arena, prefillModule, "embedding_q8_0_split_dyn");
            fnEmbeddingBatchQ8_0Split = CudaDriver.cuModuleGetFunction(arena, prefillModule, "embedding_batch_q8_0_split");
            fnGemvQ5KWarp = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q5_k_warp");
            fnGemvQ5KBatch = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q5_k_batch");
            fnEmbeddingQ5K = CudaDriver.cuModuleGetFunction(arena, prefillModule, "embedding_q5_k");
            fnEmbeddingQ5KDyn = CudaDriver.cuModuleGetFunction(arena, prefillModule, "embedding_q5_k_dyn");
            fnEmbeddingBatchQ5K = CudaDriver.cuModuleGetFunction(arena, prefillModule, "embedding_batch_q5_k");
            fnGemvExtraWarp = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_extra_warp");
            fnGemvExtraBatch = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_extra_batch");
            fnEmbeddingExtra = CudaDriver.cuModuleGetFunction(arena, prefillModule, "embedding_extra");
            fnEmbeddingExtraDyn = CudaDriver.cuModuleGetFunction(arena, prefillModule, "embedding_extra_dyn");
            fnEmbeddingExtraBatch = CudaDriver.cuModuleGetFunction(arena, prefillModule, "embedding_extra_batch");
            registerKernelNames();
            loadSm120Module();
            modulesReady = true;
            kernelPlan.invalidate();
        } catch (Throwable t) {
            cleanupAfterFailedInit();
            throw new IllegalStateException("CUDA backend initialization failed: " + t.getMessage(), t);
        }
    }

    /**
     * Loads the isolated Blackwell SM120 specialization module when the exact
     * architecture and bundled resource are present. Failure is non-fatal: the
     * registry excludes exact-architecture descriptors and generic CUDA kernels
     * remain the reference/fallback path.
     */
    private void loadSm120Module() {
        sm120ModuleAvailable = false;
        fnSm120GemvQ8_0SplitExact = 0L;
        fnSm120GemvQ8_0BatchExactSplit = 0L;
        if (capabilities.profile() != GpuProfile.BLACKWELL_SM120
                || !KernelRegistry.sm120DefaultEnabled()) {
            return;
        }
        String ptx = loadResourceOptional(GpuKernelDescriptors.SM120_PTX);
        if (ptx == null || ptx.isBlank()) {
            LOG.info("SM120 kernel module resource not present; using generic CUDA kernels");
            return;
        }
        long loaded = 0L;
        try {
            try (Arena local = Arena.ofConfined()) {
                MemorySegment ptxSeg = local.allocateFrom(ptx, StandardCharsets.UTF_8);
                loaded = CudaDriver.cuModuleLoadData(arena, ptxSeg);
            }
            long split = CudaDriver.cuModuleGetFunction(arena, loaded,
                    "sm120_gemv_q8_0_split_exact");
            long batch = CudaDriver.cuModuleGetFunction(arena, loaded,
                    "sm120_gemv_q8_0_batch_exact_split");
            sm120Module = loaded;
            fnSm120GemvQ8_0SplitExact = split;
            fnSm120GemvQ8_0BatchExactSplit = batch;
            sm120ModuleAvailable = true;
            synchronized (kernelNames) {
                kernelNames.put(split, "sm120_gemv_q8_0_split_exact");
                kernelNames.put(batch, "sm120_gemv_q8_0_batch_exact_split");
            }
        } catch (Throwable t) {
            if (loaded != 0L) {
                try { CudaDriver.cuModuleUnload(loaded); } catch (Throwable ignored) {}
            }
            sm120Module = 0L;
            fnSm120GemvQ8_0SplitExact = 0L;
                fnSm120GemvQ8_0BatchExactSplit = 0L;
            sm120ModuleAvailable = false;
            LOG.warning(() -> "SM120 kernel module unavailable, using generic CUDA kernels: "
                    + t.getMessage());
        }
    }

    /**
     * Rolls back a partially completed module initialization so a later load or
     * request can retry from a clean state. Only this backend's modules are
     * unloaded; the process-wide shared context remains owned by the runtime.
     */
    private void cleanupAfterFailedInit() {
        modulesReady = false;
        if (context != 0L) {
            try { CudaDriver.cuCtxSetCurrent(context); } catch (Throwable ignored) {}
        }
        for (long m : new long[]{module, quantModule, fusedModule, hybridModule, prefillModule,
                sm120Module}) {
            if (m != 0L) {
                try { CudaDriver.cuModuleUnload(m); } catch (Throwable ignored) {}
            }
        }
        module = 0;
        quantModule = 0;
        fusedModule = 0;
        hybridModule = 0;
        prefillModule = 0;
        sm120Module = 0;
        sm120ModuleAvailable = false;
        fnSm120GemvQ8_0SplitExact = 0L;
        fnSm120GemvQ8_0BatchExactSplit = 0L;
        if (arena != null) {
            try { arena.close(); } catch (Throwable ignored) {}
            arena = null;
        }
        context = 0L;
    }

    private void registerKernelNames() {
        synchronized (kernelNames) {
            kernelNames.clear();
            kernelNames.put(fnMatmul, "matmul");
            kernelNames.put(fnMatmulT, "matmulT");
            kernelNames.put(fnRmsnorm, "rmsnorm");
            kernelNames.put(fnSiluMul, "silu_mul");
            kernelNames.put(fnAdd, "add");
            kernelNames.put(fnGemvQ4K, "gemv_q4_k");
            kernelNames.put(fnGemvQ6K, "gemv_q6_k");
            kernelNames.put(fnGemvQ4KFast, "gemv_q4_k_fast");
            kernelNames.put(fnGemvQ6KFast, "gemv_q6_k_fast");
            kernelNames.put(fnRope, "rope");
            kernelNames.put(fnKvAppend, "kv_append");
            kernelNames.put(fnAttentionDecode, "attention_decode");
            kernelNames.put(fnAddInplace, "add_inplace");
            kernelNames.put(fnEmbedding, "embedding");
            kernelNames.put(fnGemvQ8_0, "gemv_q8_0");
            kernelNames.put(fnDeltaRule, "delta_rule_recurrent");
            kernelNames.put(fnConv1d, "conv1d_causal_silu");
            kernelNames.put(fnRopeHalf, "rope_half");
            kernelNames.put(fnSigmoidMul, "sigmoid_mul");
            kernelNames.put(fnDeltaRuleBatch, "delta_rule_batch");
            kernelNames.put(fnConv1dBatch, "conv1d_batch_causal_silu");
            kernelNames.put(fnRmsnormGatedSilu, "rmsnorm_gated_silu");
            kernelNames.put(fnRmsnormGatedSigmoid, "rmsnorm_gated_sigmoid");
            kernelNames.put(fnRopeHalfBatch, "rope_half_batch");
            kernelNames.put(fnHybridAttention, "hybrid_attention");
            kernelNames.put(fnQkvGather, "qkv_gather");
            kernelNames.put(fnSsmGateActivation, "ssm_gate_activation");
            kernelNames.put(fnMamba2Conv, "mamba2_conv_batch");
            kernelNames.put(fnMamba2Scan, "mamba2_scan_batch");
            kernelNames.put(fnMamba2GroupNorm, "mamba2_group_norm");
            kernelNames.put(fnGemvQ4KWarp, "gemv_q4_k_warp");
            kernelNames.put(fnGemvQ6KWarp, "gemv_q6_k_warp");
            kernelNames.put(fnGemvQ4KBatch, "gemv_q4_k_batch");
            kernelNames.put(fnGemvQ6KBatch, "gemv_q6_k_batch");
            kernelNames.put(fnEmbeddingBatchQ4K, "embedding_batch_q4_k");
            kernelNames.put(fnEmbeddingBatchQ6K, "embedding_batch_q6_k");
            kernelNames.put(fnRopeLlamaBatch, "rope_llama_batch");
            kernelNames.put(fnKvAppendBatch, "kv_append_batch");
            kernelNames.put(fnKvAppendBatchF16, "kv_append_batch_f16");
            kernelNames.put(fnAttentionPrefill, "attention_prefill");
            kernelNames.put(fnAttentionPrefillMma, "attention_prefill_mma");
            kernelNames.put(fnAttentionPrefillMmaMw, "attention_prefill_mma_mw");
            kernelNames.put(fnAttentionPrefillMmaMw16, "attention_prefill_mma_mw16");
            kernelNames.put(fnAttentionPrefillMmaMw64, "attention_prefill_mma_mw64");
            kernelNames.put(fnAttentionPrefillMmaMwF16, "attention_prefill_mma_mw_f16");
            kernelNames.put(fnAttentionPrefillMmaMw16F16, "attention_prefill_mma_mw16_f16");
            kernelNames.put(fnAttentionPrefillMmaMw64F16, "attention_prefill_mma_mw64_f16");
            kernelNames.put(fnQuantizeXQ8_1, "quantize_x_q8_1");
            kernelNames.put(fnGemmQ4KMmq, "gemm_q4_k_mmq");
            kernelNames.put(fnQuantizeXMmqQ8_1, "quantize_x_mmq_q8_1");
            kernelNames.put(fnSiluMulQuantizeMmq, "silu_mul_quantize_mmq");
            kernelNames.put(fnGemmQ4KMmqMma, "gemm_q4_k_mmq_mma");
            kernelNames.put(fnGemmQ6KMmqMma, "gemm_q6_k_mmq_mma");
            kernelNames.put(fnGemmQ4KMmqMmaAdd, "gemm_q4_k_mmq_mma_add");
            kernelNames.put(fnGemmQ6KMmqMmaAdd, "gemm_q6_k_mmq_mma_add");
            kernelNames.put(fnGemmQ4KMmqMmaStreamK, "gemm_q4_k_mmq_mma_stream_k");
            kernelNames.put(fnGemmQ6KMmqMmaStreamK, "gemm_q6_k_mmq_mma_stream_k");
            kernelNames.put(fnGemmQ4KMmqMmaStreamKAdd, "gemm_q4_k_mmq_mma_stream_k_add");
            kernelNames.put(fnGemmQ6KMmqMmaStreamKAdd, "gemm_q6_k_mmq_mma_stream_k_add");
            kernelNames.put(fnGemmMmqStreamKFixup, "gemm_mmq_stream_k_fixup");
            kernelNames.put(fnGemvQ4KQkv, "gemv_q4_k_qkv");
            kernelNames.put(fnGemvQ6KQkv, "gemv_q6_k_qkv");
            kernelNames.put(fnGemvQ4KAdd, "gemv_q4_k_add");
            kernelNames.put(fnGemvQ6KAdd, "gemv_q6_k_add");
            kernelNames.put(fnGateUpSiluQ4K, "gate_up_silu_q4_k");
            kernelNames.put(fnGateUpSiluQ6K, "gate_up_silu_q6_k");
            kernelNames.put(fnRopeLlamaDual, "rope_llama_dual");
            kernelNames.put(fnGemmQ4KMma, "gemm_q4_k_mma");
            kernelNames.put(fnGemmQ6KMma, "gemm_q6_k_mma");
            kernelNames.put(fnDequantQ4KF16, "dequant_q4_k_to_f16");
            kernelNames.put(fnDequantQ6KF16, "dequant_q6_k_to_f16");
            kernelNames.put(fnGemmF16Mma, "gemm_f16_mma");
            kernelNames.put(fnGemvQ4KRow2, "gemv_q4_k_row2");
            kernelNames.put(fnGemvQ6KRow2, "gemv_q6_k_row2");
            kernelNames.put(fnAttentionDecodeWarps, "attention_decode_warps");
            kernelNames.put(fnAttentionDecodeWarpsF16, "attention_decode_warps_f16");
            kernelNames.put(fnAttentionDecodeSplitG1, "attention_decode_gqa_split_g1");
            kernelNames.put(fnAttentionDecodeSplitG2, "attention_decode_gqa_split_g2");
            kernelNames.put(fnAttentionDecodeSplitG3, "attention_decode_gqa_split_g3");
            kernelNames.put(fnAttentionDecodeSplitG4, "attention_decode_gqa_split_g4");
            kernelNames.put(fnAttentionDecodeCombine, "attention_decode_combine");
            kernelNames.put(fnQkvRopeFused, "qkv_rope_fused");
            kernelNames.put(fnEmbeddingDyn, "embedding_dyn");
            kernelNames.put(fnQkvRopeFusedDyn, "qkv_rope_fused_dyn");
            kernelNames.put(fnRopeLlamaDualDyn, "rope_llama_dual_dyn");
            kernelNames.put(fnRmsnormHeadsBatch, "rmsnorm_heads_batch");
            kernelNames.put(fnAddQkvBiasBatch, "add_qkv_bias_batch");
            kernelNames.put(fnAddBiasVec, "add_bias_vec");
            kernelNames.put(fnAttentionDecodeWarpsDyn, "attention_decode_warps_dyn");
            kernelNames.put(fnAttentionDecodeWarpsF16Dyn, "attention_decode_warps_f16_dyn");
            kernelNames.put(fnAttentionDecodeSplitG1Dyn, "attention_decode_gqa_split_g1_dyn");
            kernelNames.put(fnAttentionDecodeSplitG2Dyn, "attention_decode_gqa_split_g2_dyn");
            kernelNames.put(fnAttentionDecodeSplitG3Dyn, "attention_decode_gqa_split_g3_dyn");
            kernelNames.put(fnAttentionDecodeSplitG4Dyn, "attention_decode_gqa_split_g4_dyn");
            kernelNames.put(fnQuantizeQ8_1Decode, "quantize_q8_1_decode");
            kernelNames.put(fnMmvqQ4K, "mmvq_q4_k");
            kernelNames.put(fnMmvqQ6K, "mmvq_q6_k");
            kernelNames.put(fnMmvqQ4KAdd, "mmvq_q4_k_add");
            kernelNames.put(fnMmvqQ6KAdd, "mmvq_q6_k_add");
            kernelNames.put(fnMmvqGateUpSiluQ4K, "mmvq_gate_up_silu_q4_k");
            kernelNames.put(fnMmvqGateUpSiluQ6K, "mmvq_gate_up_silu_q6_k");
            kernelNames.put(fnArgmax, "argmax_f32");
            kernelNames.put(fnQuantizeQ8, "quantize_q8_0");
            kernelNames.put(fnGemvQ4KDp4a, "gemv_q4_k_dp4a");
            kernelNames.put(fnGemvQ4KDp4aAdd, "gemv_q4_k_dp4a_add");
            kernelNames.put(fnGateUpSiluQ4KDp4a, "gate_up_silu_q4_k_dp4a");
            kernelNames.put(fnGateUpSiluQ4KShared, "gate_up_silu_q4_k_shared");
            kernelNames.put(fnGemvQ4KAddShared, "gemv_q4_k_add_shared");
            kernelNames.put(fnGemvQ4KShared, "gemv_q4_k_shared");
            kernelNames.put(fnGemvQ8_0Warp, "gemv_q8_0_warp");
            kernelNames.put(fnGemvQ8_0BatchExact, "gemv_q8_0_batch_exact");
            kernelNames.put(fnGemvQ8_0Dp4a, "gemv_q8_0_dp4a");
            kernelNames.put(fnDequantQ8_0F16, "dequant_q8_0_to_f16");
            kernelNames.put(fnMlaDecode, "mla_decode");
            kernelNames.put(fnRepackQ8_0, "repack_q8_0_split");
            kernelNames.put(fnGemvQ8_0SplitExact, "gemv_q8_0_split_exact");
            kernelNames.put(fnGemvQ8_0BatchExactSplit, "gemv_q8_0_batch_exact_split");
            kernelNames.put(fnDequantQ8_0SplitF16, "dequant_q8_0_split_to_f16");
            kernelNames.put(fnRowNorm, "row_norm");
            kernelNames.put(fnGatedActivation, "gated_activation");
            kernelNames.put(fnInplaceActivation, "inplace_activation");
            kernelNames.put(fnAddBiasBatch, "add_bias_batch");
            kernelNames.put(fnLogitSoftcap, "logit_softcap");
            kernelNames.put(fnAttentionPrefillExt, "attention_prefill_ext");
            kernelNames.put(fnAttentionDecodeExt, "attention_decode_ext");
            kernelNames.put(fnAttentionDecodeExtF16, "attention_decode_ext_f16");
            kernelNames.put(fnAttentionDecodeExtDyn, "attention_decode_ext_dyn");
            kernelNames.put(fnAttentionDecodeExtF16Dyn, "attention_decode_ext_f16_dyn");
            kernelNames.put(fnEmbeddingQ8_0Split, "embedding_q8_0_split");
            kernelNames.put(fnEmbeddingQ8_0SplitDyn, "embedding_q8_0_split_dyn");
            kernelNames.put(fnEmbeddingBatchQ8_0Split, "embedding_batch_q8_0_split");
            kernelNames.put(fnGemvQ5KWarp, "gemv_q5_k_warp");
            kernelNames.put(fnGemvQ5KBatch, "gemv_q5_k_batch");
            kernelNames.put(fnEmbeddingQ5K, "embedding_q5_k");
            kernelNames.put(fnEmbeddingQ5KDyn, "embedding_q5_k_dyn");
            kernelNames.put(fnEmbeddingBatchQ5K, "embedding_batch_q5_k");
            kernelNames.put(fnGemvExtraWarp, "gemv_extra_warp");
            kernelNames.put(fnGemvExtraBatch, "gemv_extra_batch");
            kernelNames.put(fnEmbeddingExtra, "embedding_extra");
            kernelNames.put(fnEmbeddingExtraDyn, "embedding_extra_dyn");
            kernelNames.put(fnEmbeddingExtraBatch, "embedding_extra_batch");
        }
    }

    /** Enables per-kernel event timing + host launch overhead collection. */
    public void beginKernelProfile() {
        ensureReady();
        clearKernelProfile();
        profileEnabled = true;
    }

    private void clearKernelProfile() {
        if (!profileRecords.isEmpty()) {
            if (context != 0L) bindContext();
        }
        for (ProfileRecord rec : profileRecords) {
            try { CudaDriver.cuEventDestroy(rec.startEvent); } catch (Throwable ignored) {}
            try { CudaDriver.cuEventDestroy(rec.endEvent); } catch (Throwable ignored) {}
        }
        profileRecords.clear();
    }

    /**
     * Synchronizes and returns per-op profiling data:
     * op -> {calls, kernelMs, hostLaunchMs, bytes?}. Host launch time covers
     * FFM parameter filling + cuLaunchKernel; kernel time comes from CUDA events.
     */
    public java.util.Map<String, double[]> endKernelProfile() {
        profileEnabled = false;
        syncDevice();
        bindContext();
        java.util.Map<String, double[]> out = new java.util.LinkedHashMap<>();
        for (ProfileRecord rec : profileRecords) {
            double kernelMs;
            try {
                kernelMs = CudaDriver.cuEventElapsedTime(rec.startEvent, rec.endEvent);
            } catch (Throwable t) {
                kernelMs = Double.NaN;
            }
            double[] st = out.computeIfAbsent(rec.op, k -> new double[3]);
            st[0] += 1;
            st[1] += kernelMs;
            st[2] += rec.hostNanos / 1_000_000.0;
        }
        clearKernelProfile();
        return out;
    }

    public boolean isKernelProfileEnabled() {
        return profileEnabled;
    }

    /** Returns a CUfunction attribute (4 = registers/thread, 1 = static shared bytes). */
    public int kernelAttribute(int attribute, long function) {
        try {
            bindContext();
            return CudaDriver.cuFuncGetAttribute(attribute, function);
        } catch (Throwable t) {
            return -1;
        }
    }

    private String kernelName(long function) {
        synchronized (kernelNames) {
            return kernelNames.getOrDefault(function, "kernel_" + function);
        }
    }

    private static String loadPtx() {
        return loadResource("/ai/enr/compute/cuda/enr_kernels.ptx");
    }

    private static String loadResource(String path) {
        String value = loadResourceOptional(path);
        if (value == null) {
            throw new IllegalStateException("PTX kernel resource not found: " + path);
        }
        return value;
    }

    private static String loadResourceOptional(String path) {
        try (InputStream in = CudaBackend.class.getResourceAsStream(path)) {
            if (in == null) {
                return null;
            }
            return new String(in.readAllBytes(), StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new IllegalStateException("Failed to load PTX kernels " + path, e);
        }
    }

    /** Power-of-two size class for {@code bytes}, or 0 when not poolable. */
    private static long scratchClass(long bytes) {
        if (bytes <= 0 || bytes > SCRATCH_POOL_MAX_CLASS) {
            return 0L;
        }
        long need = Math.max(bytes, 4096L);
        return Long.highestOneBit(need - 1) << 1;
    }

    private long allocDevice(long bytes) {
        ensureReady();
        long cls = scratchClass(bytes);
        if (cls != 0L) {
            synchronized (scratchPool) {
                java.util.ArrayDeque<long[]> bucket = scratchPool.get((int) cls);
                if (bucket != null) {
                    long[] recycled = bucket.pollFirst();
                    if (recycled != null) {
                        scratchPoolPtrs.remove(recycled[0]);
                        scratchPoolBytes -= recycled[1];
                        allocatedBytes.addAndGet(recycled[1]);
                        activeAllocationCount.incrementAndGet();
                        return recycled[0];
                    }
                }
            }
        }
        long request = cls != 0L ? cls : bytes;
        try {
            bindContext();
            long ptr = CudaDriver.cuMemAlloc(arena, request);
            long now = allocatedBytes.addAndGet(request);
            peakAllocatedBytes.accumulateAndGet(now, Math::max);
            activeAllocationCount.incrementAndGet();
            deviceAllocationCount.incrementAndGet();
            return ptr;
        } catch (Throwable t) {
            allocationFailureCount.incrementAndGet();
            throw new IllegalStateException("Device allocation failed: " + t.getMessage(), t);
        }
    }

    private boolean freeDevice(long ptr, long bytes) {
        if (ptr == 0L) {
            return true;
        }
        long cls = scratchClass(bytes);
        if (cls != 0L && !closed) {
            synchronized (scratchPool) {
                if (scratchPoolPtrs.contains(ptr)) {
                    // Duplicate free of a pooled buffer: dropping it keeps the
                    // pooled copy valid instead of aliasing one pointer into
                    // two future allocations. Report it rather than hiding it.
                    recordCleanupFailure("duplicate free of pooled device pointer " + ptr, null);
                    return true;
                }
                if (scratchPoolBytes + cls <= SCRATCH_POOL_MAX_BYTES
                        && scratchPool.size() < SCRATCH_POOL_MAX_CLASSES) {
                    java.util.ArrayDeque<long[]> bucket =
                            scratchPool.computeIfAbsent((int) cls, k -> new java.util.ArrayDeque<>());
                    if (bucket.size() < SCRATCH_POOL_MAX_PER_CLASS) {
                        bucket.add(new long[]{ptr, cls});
                        scratchPoolPtrs.add(ptr);
                        scratchPoolBytes += cls;
                        // Pooled buffers are free from the backend's point of
                        // view: allocatedVramBytes() reports checked-out memory.
                        allocatedBytes.updateAndGet(v -> Math.max(0L, v - cls));
                        activeAllocationCount.updateAndGet(v -> Math.max(0L, v - 1));
                        return true;
                    }
                }
            }
        }
        return freeDeviceNow(ptr, bytes);
    }

    private void recordCleanupFailure(String what, Throwable error) {
        cleanupFailureCount.incrementAndGet();
        if (error == null) {
            LOG.warning("CUDA cleanup failure: " + what);
        } else {
            LOG.warning("CUDA cleanup failure: " + what + ": " + error.getMessage());
        }
    }

    /**
     * Returns {@code bytes} of device memory to the driver without touching the
     * scratch pool (used by explicit reclamation paths such as
     * {@link #clearResidentBuffers()}, where retaining the memory would defeat
     * the purpose of the call).
     *
     * @return true when the driver accepted the free; false on cleanup failure
     */
    private boolean freeDeviceNow(long ptr, long bytes) {
        if (ptr == 0L) {
            return true;
        }
        long cls = scratchClass(bytes);
        long accounted = cls != 0L ? cls : bytes;
        // Always return the memory to the driver: with the shared runtime-owned
        // context, `closed` no longer implies the context has been destroyed, so
        // the address space must be reclaimed explicitly during close().
        try {
            bindContext();
            int rc = CudaDriver.cuMemFree(ptr);
            if (rc != CudaDriver.CUDA_SUCCESS) {
                recordCleanupFailure("cuMemFree(" + ptr + ") returned " + rc, null);
                return false;
            }
        } catch (Throwable t) {
            recordCleanupFailure("cuMemFree(" + ptr + ") failed", t);
            return false;
        }
        deviceFreeCount.incrementAndGet();
        allocatedBytes.updateAndGet(v -> Math.max(0L, v - accounted));
        activeAllocationCount.updateAndGet(v -> Math.max(0L, v - 1));
        return true;
    }

    /** Bytes currently retained by the scratch pool (free, reusable). */
    public long scratchPoolBytes() {
        synchronized (scratchPool) {
            return scratchPoolBytes;
        }
    }

    /** Returns every pooled scratch buffer to the device. */
    private void flushScratchPool() {
        long[][] entries;
        synchronized (scratchPool) {
            int n = 0;
            for (java.util.ArrayDeque<long[]> q : scratchPool.values()) {
                n += q.size();
            }
            entries = new long[n][];
            int i = 0;
            for (java.util.ArrayDeque<long[]> q : scratchPool.values()) {
                for (long[] e : q) {
                    entries[i++] = e;
                }
            }
            scratchPool.clear();
            scratchPoolPtrs.clear();
            scratchPoolBytes = 0;
        }
        for (long[] e : entries) {
            try {
                bindContext();
                int rc = CudaDriver.cuMemFree(e[0]);
                if (rc != CudaDriver.CUDA_SUCCESS) {
                    recordCleanupFailure("scratch pool cuMemFree(" + e[0] + ") returned " + rc, null);
                } else {
                    deviceFreeCount.incrementAndGet();
                }
            } catch (Throwable t) {
                recordCleanupFailure("scratch pool cuMemFree(" + e[0] + ") failed", t);
            }
        }
    }

    /**
     * Releases a device tensor unless it is resident in the weight cache
     * (cached tensors are owned by the cache and freed on close/eviction).
     * Ownership is answered in O(1) from the ptr index: every cache insert
     * updates {@code cachedFloatTensors} together with {@code deviceCache}.
     */
    private void release(DeviceTensor tensor) {
        if (tensor == null) {
            return;
        }
        if (tensor.owner != null) {
            if (tensor.leased) {
                synchronized (quantWeightCache) {
                    CachedWeight cw = tensor.owner;
                    if (cw.activeUses > 0) {
                        cw.activeUses--;
                        if (cw.activeUses == 0 && !cw.pinned
                                && (quantWeightCache.get(cw.key) == cw)) {
                            quantWeightCacheReclaimableBytes += cw.bytes;
                        }
                    }
                }
            }
            return;
        }
        synchronized (deviceCache) {
            if (cachedFloatTensors.containsKey(tensor.ptr)) {
                return;
            }
        }
        freeDevice(tensor.ptr, tensor.bytes);
    }

    public long allocatedVramBytes() {
        return allocatedBytes.get();
    }

    public long peakAllocatedVramBytes() {
        return peakAllocatedBytes.get();
    }

    /** Number of currently checked-out device allocations (pooled free buffers excluded). */
    public long activeAllocationCount() {
        return activeAllocationCount.get();
    }

    /** Number of successful driver-level cuMemAlloc calls made by this backend. */
    public long deviceAllocationCount() {
        return deviceAllocationCount.get();
    }

    /** Number of successful driver-level cuMemFree calls made by this backend. */
    public long deviceFreeCount() {
        return deviceFreeCount.get();
    }

    /** Number of failed device allocation attempts (e.g. CUDA out of memory). */
    /** Host-to-device copy helper with byte/count/latency accounting. */
    private int h2dCopy(long dst, MemorySegment src, long bytes) throws Throwable {
        long start = System.nanoTime();
        int rc = CudaDriver.cuMemcpyHtoD(dst, src, bytes);
        if (rc == CudaDriver.CUDA_SUCCESS) {
            h2dBytes.add(bytes);
            h2dTransfers.increment();
            h2dNanos.add(System.nanoTime() - start);
        } else {
            h2dFailures.increment();
        }
        return rc;
    }

    /** Device-to-host copy helper with byte/count/latency accounting. */
    private int d2hCopy(MemorySegment dst, long src, long bytes) throws Throwable {
        long start = System.nanoTime();
        int rc = CudaDriver.cuMemcpyDtoH(dst, src, bytes);
        if (rc == CudaDriver.CUDA_SUCCESS) {
            d2hBytes.add(bytes);
            d2hTransfers.increment();
            d2hNanos.add(System.nanoTime() - start);
        } else {
            d2hFailures.increment();
        }
        return rc;
    }

    public long hostToDeviceBytes() { return h2dBytes.sum(); }
    public long hostToDeviceTransfers() { return h2dTransfers.sum(); }
    public long hostToDeviceNanos() { return h2dNanos.sum(); }
    public long deviceToHostBytes() { return d2hBytes.sum(); }
    public long deviceToHostTransfers() { return d2hTransfers.sum(); }
    public long deviceToHostNanos() { return d2hNanos.sum(); }
    public long quantizedWeightCacheHits() { return quantCacheHits.sum(); }
    public long quantizedWeightCacheMisses() { return quantCacheMisses.sum(); }
    public long quantizedWeightCacheEvictions() { return quantCacheEvictions.sum(); }

    @Override
    public java.util.Map<String, Long> metrics() {
        java.util.Map<String, Long> m = new java.util.LinkedHashMap<>();
        m.put("host_to_device_bytes", hostToDeviceBytes());
        m.put("host_to_device_transfers", hostToDeviceTransfers());
        m.put("host_to_device_nanos", hostToDeviceNanos());
        m.put("device_to_host_bytes", deviceToHostBytes());
        m.put("device_to_host_transfers", deviceToHostTransfers());
        m.put("device_to_host_nanos", deviceToHostNanos());
        m.put("quantized_weight_cache_hits", quantizedWeightCacheHits());
        m.put("quantized_weight_cache_misses", quantizedWeightCacheMisses());
        m.put("quantized_weight_cache_evictions", quantizedWeightCacheEvictions());
        m.put("quantized_weight_cache_leases", quantizedWeightCacheLeases());
        m.put("quantized_weight_cache_entries", (long) quantizedWeightCacheEntries());
        m.put("quantized_weight_cache_bytes", quantizedWeightCacheBytes());
        m.put("allocated_vram_bytes", allocatedVramBytes());
        m.put("peak_allocated_vram_bytes", peakAllocatedVramBytes());
        m.put("active_allocations", activeAllocationCount());
        m.put("allocation_failures", allocationFailureCount());
        m.put("device_kv_allocations", deviceKvAllocations.sum());
        m.put("device_kv_frees", deviceKvFrees.sum());
        m.put("device_kv_uploads", deviceKvUploads.sum());
        m.put("device_kv_upload_bytes", deviceKvUploadBytes.sum());
        m.put("device_kv_copies", deviceKvCopies.sum());
        m.put("device_kv_copy_bytes", deviceKvCopyBytes.sum());
        m.put("device_kv_active_buffers", deviceKvActiveBuffers());
        m.put("device_kv_active_bytes", deviceKvActiveBytes());
        m.put("host_to_device_failures", h2dFailures.sum());
        m.put("device_to_host_failures", d2hFailures.sum());
        m.put("device_to_device_failures", d2dFailures.sum());
        m.put("transfer_failures", h2dFailures.sum() + d2hFailures.sum() + d2dFailures.sum());
        long hNanos = h2dNanos.sum();
        long dNanos = d2hNanos.sum();
        m.put("host_to_device_bytes_per_second",
                hNanos > 0 ? (long) (h2dBytes.sum() * 1_000_000_000.0 / hNanos) : 0L);
        m.put("device_to_host_bytes_per_second",
                dNanos > 0 ? (long) (d2hBytes.sum() * 1_000_000_000.0 / dNanos) : 0L);
        return m;
    }

    public long quantizedWeightCacheLeases() {
        synchronized (quantWeightCache) {
            long leases = 0;
            for (CachedWeight cw : quantWeightCache.values()) {
                leases += cw.activeUses;
            }
            return leases;
        }
    }

    public long allocationFailureCount() {
        return allocationFailureCount.get();
    }

    /** Number of device release/cleanup failures observed (never silently dropped). */
    public long cleanupFailureCount() {
        return cleanupFailureCount.get();
    }

    /** Bytes currently retained by the quantized weight cache. */
    public long quantizedWeightCacheBytes() {
        synchronized (quantWeightCache) {
            return quantWeightCacheBytes;
        }
    }

    /** Number of entries currently retained by the quantized weight cache. */
    public int quantizedWeightCacheEntries() {
        synchronized (quantWeightCache) {
            return quantWeightCache.size();
        }
    }

    private void expungeResidentBuffers() {
        residentBuffers.size();
        if (residentTracked.isEmpty()) return;
        HashSet<Long> live = new HashSet<>();
        for (ResidentBuffer b : residentBuffers.values()) live.add(b.ptr);
        var it = residentTracked.entrySet().iterator();
        while (it.hasNext()) {
            var e = it.next();
            if (!live.contains(e.getKey())) {
                it.remove();
                freeDevice(e.getValue().ptr, e.getValue().bytes);
            }
        }
    }

    /**
     * Reconciles GC'd resident buffers against the device every
     * {@link #RESIDENT_SWEEP_INTERVAL} accesses instead of on every resident
     * lookup. Between sweeps at most {@code RESIDENT_SWEEP_INTERVAL} new buffers
     * can accumulate (bounded), and each lookup becomes O(1) rather than O(n).
     */
    private void maybeExpungeResidentBuffers() {
        if (++residentAccessCount % RESIDENT_SWEEP_INTERVAL == 0) {
            expungeResidentBuffers();
        }
    }

    private void uploadFloatRange(float[] data, int offsetFloats, int countFloats, long devicePtr) {
        long bytes = (long) countFloats * 4L;
        if (bytes <= 0) return;
        try {
            synchronized (stagingLock) {
                bindContext();
                MemorySegment host = staging(bytes);
                MemorySegment.copy(MemorySegment.ofArray(data), (long) offsetFloats * 4L, host, 0, bytes);
                int rc = h2dCopy(devicePtr, host, bytes);
                if (rc != CudaDriver.CUDA_SUCCESS) {
                    throw new IllegalStateException("H2D range copy failed: " + rc);
                }
            }
        } catch (IllegalStateException e) {
            throw e;
        } catch (Throwable t) {
            throw new IllegalStateException("H2D range copy failed: " + t.getMessage(), t);
        }
    }

    private long residentStatePtr(float[] state) {
        synchronized (residentLock) {
            maybeExpungeResidentBuffers();
            ResidentBuffer rb = residentBuffers.get(state);
            if (rb != null && rb.bytes >= (long) state.length * 4L) {
                return rb.ptr;
            }
            if (rb != null) {
                if (!freeDeviceNow(rb.ptr, rb.bytes)) {
                    throw new IllegalStateException(
                            "Failed to release resized resident state buffer at " + rb.ptr);
                }
                residentBuffers.remove(state);
                residentTracked.remove(rb.ptr, rb);
            }
            long bytes = (long) state.length * 4L;
            long ptr = 0L;
            try {
                ptr = allocDevice(bytes);
                uploadFloatRange(state, 0, state.length, ptr);
                ResidentBuffer created = new ResidentBuffer(ptr, bytes, state.length);
                try {
                    residentBuffers.put(state, created);
                    residentTracked.put(ptr, created);
                } catch (Throwable t) {
                    residentBuffers.remove(state, created);
                    residentTracked.remove(ptr, created);
                    throw t;
                }
                return ptr;
            } catch (Throwable t) {
                if (ptr != 0L) {
                    freeDeviceWithSuppressed(ptr, bytes, t);
                }
                if (t instanceof RuntimeException re) {
                    throw re;
                }
                throw new IllegalStateException("Resident state upload failed: " + t.getMessage(), t);
            }
        }
    }

    private long residentKvPtr(float[] cache, int prefixFloats) {
        synchronized (residentLock) {
            maybeExpungeResidentBuffers();
            ResidentBuffer rb = residentBuffers.get(cache);
            long need = (long) prefixFloats * 4L;
            if (rb == null || rb.bytes < need) {
                if (rb != null) {
                    if (!freeDeviceNow(rb.ptr, rb.bytes)) {
                        throw new IllegalStateException(
                                "Failed to release resized resident KV buffer at " + rb.ptr);
                    }
                    residentBuffers.remove(cache);
                    residentTracked.remove(rb.ptr, rb);
                }
                long bytes = Math.max(need * 2L, 4096L);
                long ptr = 0L;
                try {
                    ptr = allocDevice(bytes);
                    uploadFloatRange(cache, 0, prefixFloats, ptr);
                    ResidentBuffer created = new ResidentBuffer(ptr, bytes, prefixFloats);
                    try {
                        residentBuffers.put(cache, created);
                        residentTracked.put(ptr, created);
                    } catch (Throwable t) {
                        residentBuffers.remove(cache, created);
                        residentTracked.remove(ptr, created);
                        throw t;
                    }
                    return ptr;
                } catch (Throwable t) {
                    if (ptr != 0L) {
                        freeDeviceWithSuppressed(ptr, bytes, t);
                    }
                    if (t instanceof RuntimeException re) {
                        throw re;
                    }
                    throw new IllegalStateException("Resident KV upload failed: " + t.getMessage(), t);
                }
            }
            if (rb.uploadedFloats < prefixFloats) {
                uploadFloatRange(cache, rb.uploadedFloats, prefixFloats - rb.uploadedFloats,
                        rb.ptr + (long) rb.uploadedFloats * 4L);
                rb.uploadedFloats = prefixFloats;
            } else if (rb.uploadedFloats > prefixFloats) {
                uploadFloatRange(cache, 0, prefixFloats, rb.ptr);
                rb.uploadedFloats = prefixFloats;
            }
            return rb.ptr;
        }
    }

    /** Returns a reusable page-locked host staging slice of at least {@code bytes}. */
    private MemorySegment staging(long bytes) {
        if (stagingPtr != 0L && stagingCapacity >= bytes) {
            return stagingSegment.asSlice(0, bytes);
        }
        try {
            bindContext();
            long newCap = Math.max(Math.max(bytes, 1L << 20), stagingCapacity * 2L);
            if (stagingPtr != 0L) {
                try { CudaDriver.cuMemHostFree(stagingPtr); } catch (Throwable ignored) {}
                stagingPtr = 0L;
                stagingSegment = null;
                stagingCapacity = 0L;
            }
            bindContext();
            long ptr = CudaDriver.cuMemHostAlloc(newCap);
            stagingPtr = ptr;
            stagingCapacity = newCap;
            stagingSegment = MemorySegment.ofAddress(ptr).reinterpret(newCap);
            return stagingSegment.asSlice(0, bytes);
        } catch (Throwable t) {
            // Fall back to a leaf allocation if pinned memory is unavailable.
            Arena local = Arena.ofShared();
            stagingSegment = local.allocate(bytes);
            stagingCapacity = bytes;
            return stagingSegment;
        }
    }

    private DeviceTensor upload(float[] data) {
        DeviceTensor cached = cachedDeviceTensor(data);
        if (cached != null) {
            return cached;
        }
        long bytes = (long) data.length * 4;
        long ptr = allocDevice(bytes);
        try {
            synchronized (stagingLock) {
                bindContext();
                MemorySegment host = staging(bytes);
                MemorySegment.copy(MemorySegment.ofArray(data), 0, host, 0, bytes);
                int rc = h2dCopy(ptr, host, bytes);
                if (rc != CudaDriver.CUDA_SUCCESS) {
                    throw new IllegalStateException("H2D copy failed: " + rc);
                }
            }
        } catch (Throwable t) {
            freeDevice(ptr, bytes);
            if (t instanceof IllegalStateException e) {
                throw e;
            }
            throw new IllegalStateException("H2D copy failed: " + t.getMessage(), t);
        }
        return new DeviceTensor(ptr, bytes);
    }

    /**
     * Returns an explicitly cached device copy if the same float[] instance is
     * a registered stable weight ({@link #uploadStableFloats} /
     * {@link #matmulStableWeight}). Arbitrary activation arrays are never
     * registered here because callers may legally reuse and mutate them.
     */
    private DeviceTensor cachedDeviceTensor(float[] data) {
        synchronized (deviceCache) {
            return deviceCache.get(data);
        }
    }

    private void clearDeviceCache() {
        synchronized (deviceCache) {
            HashSet<Long> freed = new HashSet<>();
            for (DeviceTensor tensor : cachedFloatTensors.values()) {
                if (tensor != null && freed.add(tensor.ptr)) {
                    freeDeviceNow(tensor.ptr, tensor.bytes);
                }
            }
            // Defensive: free any deviceCache entry not present in the pointer index.
            for (DeviceTensor tensor : deviceCache.values()) {
                if (tensor != null && freed.add(tensor.ptr)) {
                    freeDeviceNow(tensor.ptr, tensor.bytes);
                }
            }
            deviceCache.clear();
            cachedFloatTensors.clear();
            cachedFloatBytes = 0L;
        }
    }

    private float[] download(DeviceTensor tensor) {
        float[] out = new float[(int) (tensor.bytes / 4)];
        try {
            synchronized (stagingLock) {
                bindContext();
                MemorySegment host = staging(tensor.bytes);
                int rc = d2hCopy(host, tensor.ptr, tensor.bytes);
                if (rc != CudaDriver.CUDA_SUCCESS) {
                    throw new IllegalStateException("D2H copy failed: " + rc);
                }
                MemorySegment.copy(host, 0, MemorySegment.ofArray(out), 0, tensor.bytes);
            }
        } catch (Throwable t) {
            throw new IllegalStateException("D2H copy failed: " + t.getMessage(), t);
        }
        return out;
    }

    private void launch(long function, long[] ptrArgs, int[] intArgs, int gridX, int gridY,
                        int blockX, int blockY) {
        launch(function, ptrArgs, intArgs, gridX, gridY, blockX, blockY, 0);
    }

    private void launch(long function, long[] ptrArgs, int[] intArgs, int gridX, int gridY,
                        int blockX, int blockY, int sharedMemBytes) {
        // Use the shared non-synchronizing launcher (reusable FFM scratch, profiler
        // hooks). Subsequent synchronous D2H copies in the public operations order
        // after the default stream, so a per-kernel cuCtxSynchronize is unnecessary.
        launchRaw(function, ptrArgs, intArgs, gridX, gridY, blockX, blockY, sharedMemBytes);
    }

    private record DeviceTensor(long ptr, long bytes, CachedWeight owner, boolean leased) {
        DeviceTensor(long ptr, long bytes) {
            this(ptr, bytes, null, false);
        }
    }

    @Override
    public FloatTensor matmul(FloatTensor a, FloatTensor b) {
        if (!available) {
            return cpuFallback.matmul(a, b);
        }
        int m = (int) a.shape()[0];
        int k = (int) a.shape()[1];
        int n = (int) b.shape()[1];
        DeviceTensor da = null;
        DeviceTensor db = null;
        DeviceTensor dc = null;
        try {
            da = upload(a.data());
            db = upload(b.data());
            long outBytes = (long) m * n * 4;
            dc = new DeviceTensor(allocDevice(outBytes), outBytes);
            launch(fnMatmul, new long[]{da.ptr, db.ptr, dc.ptr}, new int[]{m, n, k},
                    (n + TILE - 1) / TILE, (m + TILE - 1) / TILE, TILE, TILE);
            return new FloatTensor(new long[]{m, n}, download(dc));
        } catch (RuntimeException | Error t) {
            syncBeforeCleanup(t);
            throw t;
        } finally {
            release(da);
            release(db);
            release(dc);
        }
    }

    @Override
    public FloatTensor matmulStableWeight(FloatTensor a, FloatTensor b) {
        if (!available) {
            return cpuFallback.matmul(a, b);
        }
        int m = (int) a.shape()[0];
        int k = (int) a.shape()[1];
        int n = (int) b.shape()[1];
        DeviceTensor da = null;
        DeviceTensor db = null;
        DeviceTensor dc = null;
        try {
            da = upload(a.data());
            db = new DeviceTensor(uploadStableFloats(b.data()),
                    (long) b.data().length * 4L);
            long outBytes = (long) m * n * 4;
            dc = new DeviceTensor(allocDevice(outBytes), outBytes);
            launch(fnMatmul, new long[]{da.ptr, db.ptr, dc.ptr}, new int[]{m, n, k},
                    (n + TILE - 1) / TILE, (m + TILE - 1) / TILE, TILE, TILE);
            return new FloatTensor(new long[]{m, n}, download(dc));
        } catch (RuntimeException | Error t) {
            syncBeforeCleanup(t);
            throw t;
        } finally {
            release(da);
            release(db);
            release(dc);
        }
    }

    /**
     * Quantized matrix multiply that keeps the weight in its compact GGUF block
     * representation on the device. Only Q4_K and Q6_K are natively supported;
     * any other quant type (or the absence of a CUDA device) uses the CPU
     * backend's block-wise GEMV as a bounded, non-full-tensor fallback.
     */
    @Override
    public FloatTensor matmulQuantized(FloatTensor x, QuantizedWeight w) {
        if (!available) {
            return cpuFallback.matmulQuantized(x, w);
        }
        ensureReady();
        int seqLen = (int) x.shape()[0];
        int in = (int) x.shape()[1];
        int out = w.rows();
        if (in != w.cols()) {
            throw new IllegalArgumentException("Quantized matmul shape mismatch: x="
                    + java.util.Arrays.toString(x.shape()) + " vs weight cols=" + w.cols());
        }
        boolean q4 = w.ggmlType() == GgufQuant.GGML_TYPE_Q4_K;
        boolean q6 = w.ggmlType() == GgufQuant.GGML_TYPE_Q6_K;
        boolean q8 = w.ggmlType() == GgufQuant.GGML_TYPE_Q8_0;
        boolean q5 = w.ggmlType() == GgufQuant.GGML_TYPE_Q5_K;
        boolean q2 = w.ggmlType() == GgufQuant.GGML_TYPE_Q2_K;
        boolean q3 = w.ggmlType() == GgufQuant.GGML_TYPE_Q3_K;
        boolean iq4 = w.ggmlType() == GgufQuant.GGML_TYPE_IQ4_NL;
        boolean extraQuant = q2 || q3 || iq4;
        boolean extraAligned = (!extraQuant || in % (iq4 ? 32 : 256) == 0)
                && (!q5 || in % 256 == 0);
        if (!q4 && !q6 && !q8 && !q5 && !extraQuant) {
            return cpuFallback.matmulQuantized(x, w);
        }
        if (!extraAligned) {
            return cpuFallback.matmulQuantized(x, w);
        }
        DeviceTensor dx = null;
        DeviceTensor dw = null;
        DeviceTensor dy = null;
        try {
            dx = upload(x.data());
            dw = uploadQuantized(w);
            long outBytes = (long) seqLen * out * 4;
            dy = new DeviceTensor(allocDevice(outBytes), outBytes);
            boolean fastHandled = false;
            if (q8 && seqLen == 1) {
                // Q8_0 weights are repacked to the aligned split layout on
                // upload; the exact split GEMV is bit-identical to the old
                // 34-byte warp kernel and ~+32% faster (aligned contiguous reads).
                gemvQ8_0Split(dx.ptr, dw.ptr, dy.ptr, in, out);
                fastHandled = true;
            } else if (q8 && seqLen > 1 && in % 32 == 0) {
                long wf16Bytes = (long) out * in * 2L;
                if (seqLen >= 32 && (in % 64) == 0 && wf16Bytes <= (512L << 20)) {
                    // Q8 production batch path: convert the compact Q8 matrix
                    // once to reusable FP16 scratch then run FP16-operand MMA
                    // (FP32 accumulation) instead of re-reading Q8 weights for
                    // every 8-token group. Small batches and huge matrices keep
                    // the exact FP32 batch kernel below.
                    long wf16 = ensureConversionScratch(wf16Bytes);
                    launch(fnDequantQ8_0SplitF16, new long[]{dw.ptr, dw.ptr + (long) out * in, wf16},
                            new int[]{in, out}, out, 1, BLOCK, 1, 0);
                    int gridX = (out + 63) / 64;
                    int gridY = (seqLen + 127) / 128;
                    int shared = (128 * 72 + 64 * 72) * 2;
                    launch(fnGemmF16Mma, new long[]{dx.ptr, wf16, dy.ptr},
                            new int[]{in, out, seqLen}, gridX, gridY, BLOCK, 1, shared);
                } else {
                    // Exact FP32 accumulation preserves strict CPU equivalence
                    // (1e-3) for small batches / untileable shapes.
                    launch(q8_0BatchFunction(in, out, seqLen),
                            new long[]{dx.ptr, dw.ptr, dw.ptr + (long) out * in, dy.ptr},
                            new int[]{in, out, seqLen}, (out + 7) / 8, 1, BLOCK, 1, 0);
                }
                fastHandled = true;
            } else if ((q4 || q6) && seqLen == 1 && in % 256 == 0) {
                launch(q4 ? fnGemvQ4KWarp : fnGemvQ6KWarp,
                        new long[]{dx.ptr, dw.ptr, dy.ptr}, new int[]{in, out},
                        (out + 7) / 8, 1, BLOCK, 1, 0);
                fastHandled = true;
            } else if (extraQuant) {
                int type = w.ggmlType();
                if (seqLen == 1) {
                    launch(fnGemvExtraWarp, new long[]{dx.ptr, dw.ptr, dy.ptr},
                            new int[]{in, out, type}, (out + 7) / 8, 1, BLOCK, 1, 0);
                } else {
                    launch(fnGemvExtraBatch, new long[]{dx.ptr, dw.ptr, dy.ptr},
                            new int[]{in, out, seqLen, type}, (out + 7) / 8, seqLen, BLOCK, 1, 0);
                }
                fastHandled = true;
            } else if (q5) {
                if (seqLen == 1) {
                    launch(fnGemvQ5KWarp, new long[]{dx.ptr, dw.ptr, dy.ptr},
                            new int[]{in, out}, (out + 7) / 8, 1, BLOCK, 1, 0);
                } else {
                    launch(fnGemvQ5KBatch, new long[]{dx.ptr, dw.ptr, dy.ptr},
                            new int[]{in, out, seqLen}, (out + 7) / 8, seqLen, BLOCK, 1, 0);
                }
                fastHandled = true;
            }
            if (!fastHandled) {
                long fn = q4 ? fnGemvQ4KFast : q6 ? fnGemvQ6KFast : fnGemvQ8_0;
                if (q8) {
                    int total = out * seqLen;
                    int grid = (total + BLOCK - 1) / BLOCK;
                    launch(fn, new long[]{dx.ptr, dw.ptr, dy.ptr},
                            new int[]{in, out, seqLen}, grid, 1, BLOCK, 1, 0);
                } else {
                    int blocksPerRow = in / 256;
                    int shared = (q4 ? (blocksPerRow * 16 + BLOCK) : (blocksPerRow + BLOCK)) * 4;
                    launch(fn, new long[]{dx.ptr, dw.ptr, dy.ptr},
                            new int[]{in, out, seqLen},
                            out * seqLen, 1, BLOCK, 1, shared);
                }
            }
            return new FloatTensor(new long[]{seqLen, out}, download(dy));
        } catch (RuntimeException | Error t) {
            syncBeforeCleanup(t);
            throw t;
        } finally {
            release(dx);
            release(dw); // cache lease release or uncached temporary free
            release(dy);
        }
    }

    /**
     * Effective cache budget for quantized weights. Uses the configured cap but
     * also accounts for currently free device memory so external allocations or
     * large activation buffers cannot be starved by the resident weight cache.
     * Only unpinned entries with no active operation lease are reclaimable.
     */
    private long effectiveWeightCacheLimit() {
        long cap = Math.max(512L << 20, Math.min(totalMemory * 3 / 4, 12L << 30));
        try (Arena probe = Arena.ofConfined()) {
            bindContext();
            long[] info = CudaDriver.cuMemGetInfo(probe);
            long reserve = Math.max(512L << 20, Math.min(2L << 30, totalMemory / 16));
            long usable = info[0] + quantWeightCacheReclaimableBytes - reserve;
            return Math.max(0L, Math.min(cap, usable));
        } catch (Throwable t) {
            return cap;
        }
    }

    /** Frees the least-recently-used evictable cached quantized weight. Caller holds the cache lock. */
    private boolean evictOldestWeight() {
        if (quantWeightCache.isEmpty()) {
            return false;
        }
        var it = quantWeightCache.entrySet().iterator();
        while (it.hasNext()) {
            var eldest = it.next();
            CachedWeight cw = eldest.getValue();
            if (cw.pinned || cw.activeUses > 0) {
                continue;
            }
            if (!freeDeviceNow(cw.ptr, cw.bytes)) {
                return false;
            }
            it.remove();
            cachedWeightByPtr.remove(cw.ptr, cw);
            quantCacheEvictions.increment();
            quantWeightCacheBytes -= cw.bytes;
            quantWeightCacheReclaimableBytes =
                    Math.max(0L, quantWeightCacheReclaimableBytes - cw.bytes);
            return true;
        }
        return false;
    }

    private long allocateWeightBuffer(int rawSize) {
        while (true) {
            try {
                return allocDevice(rawSize);
            } catch (RuntimeException e) {
                if (!evictOldestWeight()) {
                    throw e;
                }
            }
        }
    }

    private void freeDeviceWithSuppressed(long ptr, long bytes, Throwable primary) {
        if (ptr == 0L) {
            return;
        }
        if (!freeDevice(ptr, bytes) && primary != null) {
            primary.addSuppressed(new IllegalStateException(
                    "Device cleanup failed for allocation " + ptr + " (" + bytes + " bytes)"));
        }
    }

    /**
     * Drains queued default-stream work after a failure before operation-scoped
     * buffers are released, so a failed later launch cannot make an earlier
     * queued kernel read freed memory. Any drain failure is attached to the
     * original exception rather than replacing it.
     */
    private void syncBeforeCleanup(Throwable primary) {
        try {
            syncDevice();
        } catch (Throwable cleanup) {
            if (primary != null) {
                primary.addSuppressed(cleanup);
            }
            recordCleanupFailure("CUDA synchronization during failure cleanup failed", cleanup);
        }
    }

    /** Uploads a quantized weight for operation-scoped use; caller must release the returned lease. */
    private DeviceTensor uploadQuantized(QuantizedWeight w) {
        return uploadQuantizedInternal(w, false, true);
    }

    /**
     * Uploads a model-level quantized weight whose device pointer remains
     * resident for the model lifetime. Pinned entries are never evicted by the
     * LRU slice cache; allocation failure surfaces as an explicit OOM instead
     * of invalidating a live GpuTransformer weight table.
     */
    private DeviceTensor uploadQuantized(QuantizedWeight w, boolean pin) {
        return uploadQuantizedInternal(w, pin, !pin);
    }

    /**
     * Checks out a cached quantized weight pointer without an operation lease
     * (used by the legacy raw-pointer diagnostic hook). Uncached results are
     * tracked for explicit free or backend close.
     */
    private DeviceTensor uploadQuantizedLegacy(QuantizedWeight w) {
        DeviceTensor tensor = uploadQuantizedInternal(w, false, false);
        if (tensor.owner == null) {
            try {
                detachedWeightAllocations.put(tensor.ptr, tensor.bytes);
            } catch (Throwable t) {
                IllegalStateException failure = new IllegalStateException(
                        "Uncached weight ownership tracking failed: " + t.getMessage(), t);
                freeDeviceWithSuppressed(tensor.ptr, tensor.bytes, failure);
                throw failure;
            }
        }
        return tensor;
    }

    private DeviceTensor uploadQuantizedInternal(QuantizedWeight w, boolean pin, boolean lease) {
        ensureReady();
        QuantKey key = new QuantKey(w.data(), w.byteOffset(), w.rows(), w.cols(), w.ggmlType());
        int rawSize = w.rawSizeBytes();
        int dataOff = w.byteOffset();
        boolean q8 = w.ggmlType() == GgufQuant.GGML_TYPE_Q8_0
                && w.cols() > 0 && w.cols() % 32 == 0;
        synchronized (quantWeightCache) {
            CachedWeight cached = quantWeightCache.get(key);
            if (cached != null) {
                quantCacheHits.increment();
                if (pin && !cached.pinned) {
                    if (cached.activeUses == 0) {
                        quantWeightCacheReclaimableBytes =
                                Math.max(0L, quantWeightCacheReclaimableBytes - cached.bytes);
                    }
                    cached.pinned = true;
                }
                if (lease) {
                    if (cached.activeUses == 0 && !cached.pinned) {
                        quantWeightCacheReclaimableBytes =
                                Math.max(0L, quantWeightCacheReclaimableBytes - cached.bytes);
                    }
                    cached.activeUses++;
                }
                return new DeviceTensor(cached.ptr, cached.bytes, cached, lease);
            }
            quantCacheMisses.increment();
            long maxCacheBytes = effectiveWeightCacheLimit();
            boolean cacheable = pin || rawSize <= maxCacheBytes;
            if (!cacheable) {
                long ptr = 0L;
                try {
                    // Operation-scoped (non-cacheable) upload: never evict cached
                    // model weights to satisfy a temporary allocation. If this
                    // allocation fails, existing cache entries stay intact and
                    // the failure propagates with exact accounting.
                    ptr = allocDevice(rawSize);
                    try {
                        uploadBytes(dataOff, rawSize, ptr, w.data());
                    } catch (Throwable t) {
                        throw new IllegalStateException("Quantized weight upload failed: "
                                + t.getMessage(), t);
                    }
                    if (q8) {
                        long raw = ptr;
                        ptr = 0L; // repack owns the raw buffer and frees it on success or failure
                        ptr = repackQ8_0(raw, rawSize, w.rows(), w.cols());
                    }
                    long resultPtr = ptr;
                    ptr = 0L;
                    // Not cacheable: caller owns the temporary allocation and releases it.
                    return new DeviceTensor(resultPtr, rawSize);
                } catch (Throwable t) {
                    if (ptr != 0L) {
                        freeDeviceWithSuppressed(ptr, rawSize, t);
                    }
                    if (t instanceof RuntimeException re) {
                        throw re;
                    }
                    throw new IllegalStateException("Quantized weight upload failed: "
                            + t.getMessage(), t);
                }
            }
            if (!pin) {
                while (quantWeightCacheBytes + rawSize > maxCacheBytes) {
                    if (!evictOldestWeight()) {
                        break;
                    }
                }
            }
            long ptr = 0L;
            try {
                ptr = allocateWeightBuffer(rawSize);
                try {
                    uploadBytes(dataOff, rawSize, ptr, w.data());
                } catch (Throwable t) {
                    throw new IllegalStateException("Quantized weight upload failed: "
                            + t.getMessage(), t);
                }
                if (q8) {
                    long raw = ptr;
                    ptr = 0L;
                    ptr = repackQ8_0(raw, rawSize, w.rows(), w.cols());
                }
                CachedWeight cw = new CachedWeight(key, ptr, rawSize);
                cw.pinned = pin;
                cw.activeUses = lease ? 1 : 0;
                boolean counted = false;
                try {
                    quantWeightCache.put(key, cw);
                    if (quantWeightCache.get(key) != cw) {
                        throw new IllegalStateException(
                                "Quantized weight cache insertion failed: entry replaced");
                    }
                    quantWeightCacheBytes += rawSize;
                    if (!cw.pinned && cw.activeUses == 0) {
                        quantWeightCacheReclaimableBytes += rawSize;
                    }
                    counted = true;
                    cachedWeightByPtr.put(cw.ptr, cw);
                    DeviceTensor result = new DeviceTensor(ptr, rawSize, cw, lease);
                    ptr = 0L; // ownership transferred to cache
                    return result;
                } catch (Throwable t) {
                    if (quantWeightCache.get(key) == cw) {
                        quantWeightCache.remove(key);
                        if (counted) {
                            quantWeightCacheBytes -= rawSize;
                            if (!cw.pinned && cw.activeUses == 0) {
                                quantWeightCacheReclaimableBytes =
                                        Math.max(0L, quantWeightCacheReclaimableBytes - rawSize);
                            }
                        }
                    }
                    cachedWeightByPtr.remove(cw.ptr, cw);
                    long rollbackPtr = ptr != 0L ? ptr : cw.ptr;
                    if (rollbackPtr != 0L) {
                        freeDeviceWithSuppressed(rollbackPtr, rawSize, t);
                        ptr = 0L;
                    }
                    if (t instanceof RuntimeException re) {
                        throw re;
                    }
                    throw new IllegalStateException("Quantized weight cache insertion failed: "
                            + t.getMessage(), t);
                }
            } catch (Throwable t) {
                if (ptr != 0L) {
                    freeDeviceWithSuppressed(ptr, rawSize, t);
                }
                if (t instanceof RuntimeException re) {
                    throw re;
                }
                throw new IllegalStateException("Quantized weight upload failed: "
                        + t.getMessage(), t);
            }
        }
    }

    /** Uploads a model-owned weight and pins it against LRU cache eviction. */
    public long pinnedQuantizedWeightDevicePtr(QuantizedWeight w) {
        return uploadQuantized(w, true).ptr;
    }

    /**
     * Repacks a raw Q8_0 weight (34-byte blocks: f16 scale d + 32 i8) into the
     * aligned split layout [int8 data (rows*cols bytes) | fp16 scales
     * (rows*cols/16 bytes)] in a same-sized buffer, then frees the raw buffer.
     * Takes ownership of {@code rawPtr}: the raw allocation is released on
     * success and rolled back on any failure. Same total bytes, so the resident
     * weight cache footprint is unchanged; decode GEMV reads become 32-byte-aligned
     * and contiguous (~+32% bandwidth, bit-exact — see ENR_MIMO_BANDWIDTH_ANALYSIS.md).
     */
    private long repackQ8_0(long rawPtr, int rawSize, int rows, int cols) {
        long repacked;
        try {
            repacked = allocDevice(rawSize);
        } catch (Throwable t) {
            freeDeviceWithSuppressed(rawPtr, rawSize, t);
            if (t instanceof RuntimeException re) {
                throw re;
            }
            throw new IllegalStateException("Q8_0 repack failed: " + t.getMessage(), t);
        }
        try {
            launchRaw(fnRepackQ8_0,
                    new long[]{rawPtr, repacked, repacked + (long) rows * cols},
                    new int[]{cols, rows},
                    (int) (((long) rows * cols + BLOCK - 1) / BLOCK), 1, BLOCK, 1, 0);
            // The repack reads the raw buffer asynchronously; sync before the raw
            // buffer is returned to the pool so it can never be reused mid-read.
            syncDevice();
        } catch (Throwable t) {
            IllegalStateException failure =
                    new IllegalStateException("Q8_0 repack failed: " + t.getMessage(), t);
            freeDeviceWithSuppressed(repacked, rawSize, failure);
            freeDeviceWithSuppressed(rawPtr, rawSize, failure);
            throw failure;
        }
        freeDevice(rawPtr, rawSize);
        return repacked;
    }

    /**
     * Launches the aligned split-layout Q8_0 GEMV (one warp per output row).
     * {@code wPtr} holds the repacked buffer [int8 data | fp16 scales]; the
     * scale array begins at {@code wPtr + out*in} bytes.
     */
    private void gemvQ8_0Split(long xPtr, long wPtr, long yPtr, int in, int out) {
        launchRaw(q8_0DecodeFunction(in, out),
                new long[]{xPtr, wPtr, wPtr + (long) out * in, yPtr},
                new int[]{in, out}, (out + 7) / 8, 1, BLOCK, 1, 0);
    }

    /**
     * Function handle selected at planning time for the Q8_0 single-token
     * quantized matvec. Selects the isolated SM120 kernel only when the exact
     * architecture, module availability and query eligibility all match;
     * otherwise the existing generic split-layout kernel is the fallback.
     */
    public long q8_0DecodeFunction(int in, int out) {
        ensureReady();
        KernelSelection selection = planQuantMatvec(GgufQuant.GGML_TYPE_Q8_0, in, out);
        if (selection.available()
                && "sm120.gemv_q8_0_split_exact".equals(selection.kernelId())
                && fnSm120GemvQ8_0SplitExact != 0L) {
            return fnSm120GemvQ8_0SplitExact;
        }
        return fnGemvQ8_0SplitExact;
    }

    /** Function handle selected at planning time for Q8_0 exact batch matmul. */
    public long q8_0BatchFunction(int in, int out, int seqLen) {
        ensureReady();
        KernelSelection selection = planQuantMatmul(GgufQuant.GGML_TYPE_Q8_0, in, out, seqLen);
        if (selection.available()
                && "sm120.gemv_q8_0_batch_exact_split".equals(selection.kernelId())
                && fnSm120GemvQ8_0BatchExactSplit != 0L) {
            return fnSm120GemvQ8_0BatchExactSplit;
        }
        return fnGemvQ8_0BatchExactSplit;
    }

    private void uploadBytes(int dataOffset, int length, long devicePtr, byte[] data) {
        try {
            synchronized (stagingLock) {
                bindContext();
                MemorySegment host = staging(length);
                MemorySegment.copy(MemorySegment.ofArray(data), dataOffset, host, 0, length);
                int rc = h2dCopy(devicePtr, host, length);
                if (rc != CudaDriver.CUDA_SUCCESS) {
                    throw new IllegalStateException("H2D copy failed: " + rc);
                }
            }
        } catch (IllegalStateException e) {
            throw e;
        } catch (Throwable t) {
            throw new IllegalStateException("H2D copy failed: " + t.getMessage(), t);
        }
    }

    private void uploadBytes(byte[] data, long devicePtr) {
        try {
            synchronized (stagingLock) {
                bindContext();
                MemorySegment host = staging(data.length);
                MemorySegment.copy(MemorySegment.ofArray(data), 0, host, 0, data.length);
                int rc = h2dCopy(devicePtr, host, data.length);
                if (rc != CudaDriver.CUDA_SUCCESS) {
                    throw new IllegalStateException("H2D copy failed: " + rc);
                }
            }
        } catch (IllegalStateException e) {
            throw e;
        } catch (Throwable t) {
            throw new IllegalStateException("H2D copy failed: " + t.getMessage(), t);
        }
    }

    /** Reusable conversion scratch buffer (grows on demand; freed with context). */
    private synchronized long ensureConversionScratch(long bytes) {
        if (bytes <= 0) return 0L;
        if (convScratchBytes >= bytes && convScratchPtr != 0L) return convScratchPtr;
        if (convScratchPtr != 0L) {
            long oldPtr = convScratchPtr;
            long oldBytes = convScratchBytes;
            convScratchPtr = 0L;
            convScratchBytes = 0L;
            if (!freeDeviceNow(oldPtr, oldBytes)) {
                convScratchPtr = oldPtr;
                convScratchBytes = oldBytes;
                throw new IllegalStateException(
                        "Failed to release conversion scratch at " + oldPtr);
            }
        }
        long aligned = (bytes + 255L) & ~255L;
        long allocated = allocDevice(aligned);
        convScratchPtr = allocated;
        convScratchBytes = aligned;
        return allocated;
    }

    // ---- public low-level hooks for the fused GPU transformer ----

    public void ensureFusedReady() {
        ensureReady();
    }

    public long allocateDevice(long bytes) {
        return allocDevice(bytes);
    }

    public void freeDevicePtr(long ptr, long bytes) {
        if (ptr == 0L) {
            return;
        }
        Long detachedBytes = detachedWeightAllocations.remove(ptr);
        if (detachedBytes != null) {
            freeDevice(ptr, detachedBytes);
            return;
        }
        CachedWeight cachedWeight = cachedWeightByPtr.get(ptr);
        if (cachedWeight != null) {
            freeCachedWeightExplicitly(cachedWeight);
            return;
        }
        freeDevice(ptr, bytes);
    }

    private void freeCachedWeightExplicitly(CachedWeight cw) {
        synchronized (quantWeightCache) {
            if (cw.activeUses > 0) {
                throw new IllegalStateException(
                        "Cannot free cached quantized weight while it is in active use: " + cw.ptr);
            }
            if (!freeDeviceNow(cw.ptr, cw.bytes)) {
                throw new IllegalStateException(
                        "Failed to free cached quantized weight at " + cw.ptr);
            }
            if (quantWeightCache.get(cw.key) == cw) {
                quantWeightCache.remove(cw.key);
                quantWeightCacheBytes -= cw.bytes;
                if (!cw.pinned && cw.activeUses == 0) {
                    quantWeightCacheReclaimableBytes =
                            Math.max(0L, quantWeightCacheReclaimableBytes - cw.bytes);
                }
            }
            cachedWeightByPtr.remove(cw.ptr, cw);
        }
    }

    public long uploadRawBytes(byte[] data) {
        long ptr = allocDevice(data.length);
        try {
            uploadBytes(data, ptr);
        } catch (Throwable t) {
            freeDevice(ptr, data.length);
            throw new IllegalStateException("Raw byte upload failed: " + t.getMessage(), t);
        }
        return ptr;
    }

    public long uploadRawFloats(float[] data) {
        return uploadRawFloats(data, data.length);
    }

    /**
     * Uploads a <em>stable</em> float[] (model weight/norm arrays, referenced
     * strongly by {@code ModelWeights}) into a device buffer and caches it by
     * array identity on the first call, so repeated per-layer uploads become an
     * O(1) lookup. The returned pointer is owned by the device cache and must
     * not be freed by the caller; it is reclaimed on cache eviction or close.
     * Unlike {@link #uploadRawFloats}, no fresh allocation/copy happens per call.
     */
    public long uploadStableFloats(float[] data) {
        synchronized (deviceCache) {
            DeviceTensor cached = deviceCache.get(data);
            if (cached != null) {
                return cached.ptr;
            }
        }
        long bytes = (long) data.length * 4;
        long ptr = allocDevice(bytes);
        try {
            synchronized (stagingLock) {
                bindContext();
                MemorySegment host = staging(bytes);
                if (bytes > 0) {
                    MemorySegment.copy(MemorySegment.ofArray(data), 0, host, 0, bytes);
                }
                int rc = h2dCopy(ptr, host, bytes);
                if (rc != CudaDriver.CUDA_SUCCESS) {
                    throw new IllegalStateException("H2D copy failed: " + rc);
                }
            }
        } catch (Throwable t) {
            IllegalStateException failure =
                    new IllegalStateException("Float upload failed: " + t.getMessage(), t);
            freeDeviceWithSuppressed(ptr, bytes, failure);
            throw failure;
        }
        DeviceTensor tensor = new DeviceTensor(ptr, bytes);
        synchronized (deviceCache) {
            DeviceTensor raced = deviceCache.get(data);
            if (raced != null) {
                // Another thread cached the same array first; drop this copy.
                freeDevice(ptr, bytes);
                return raced.ptr;
            }
            // Stable weight/norm arrays must be reusable across repeated calls
            // (e.g. per-layer stable norms in fused decode) and are freed on
            // close. Rejecting residency would re-upload and accumulate copies on
            // every call. Cache every stable array by identity and track its
            // pointer for deterministic close-time release.
            try {
                deviceCache.put(data, tensor);
                cachedFloatTensors.put(ptr, tensor);
                cachedFloatBytes += bytes;
            } catch (Throwable t) {
                if (deviceCache.get(data) == tensor) {
                    deviceCache.remove(data, tensor);
                }
                cachedFloatTensors.remove(ptr, tensor);
                IllegalStateException failure = new IllegalStateException(
                        "Float cache insertion failed: " + t.getMessage(), t);
                freeDeviceWithSuppressed(ptr, bytes, failure);
                throw failure;
            }
            return ptr;
        }
    }

    /** Uploads the first {@code count} floats of {@code data} into a new device buffer. */
    public long uploadRawFloats(float[] data, int count) {
        if (count < 0 || count > data.length) {
            throw new IllegalArgumentException("upload count out of range: " + count);
        }
        long bytes = (long) count * 4;
        long ptr = allocDevice(bytes);
        try {
            synchronized (stagingLock) {
                bindContext();
                MemorySegment host = staging(bytes);
                if (bytes > 0) {
                    MemorySegment.copy(MemorySegment.ofArray(data), 0, host, 0, bytes);
                }
                int rc = h2dCopy(ptr, host, bytes);
                if (rc != CudaDriver.CUDA_SUCCESS) {
                    throw new IllegalStateException("H2D copy failed: " + rc);
                }
            }
        } catch (Throwable t) {
            freeDevice(ptr, bytes);
            throw new IllegalStateException("Float upload failed: " + t.getMessage(), t);
        }
        return ptr;
    }

    public long uploadRawInts(int[] data) {
        long bytes = (long) data.length * 4;
        long ptr = allocDevice(bytes);
        try {
            synchronized (stagingLock) {
                bindContext();
                MemorySegment host = staging(bytes);
                MemorySegment.copy(MemorySegment.ofArray(data), 0, host, 0, bytes);
                int rc = h2dCopy(ptr, host, bytes);
                if (rc != CudaDriver.CUDA_SUCCESS) {
                    throw new IllegalStateException("H2D copy failed: " + rc);
                }
            }
        } catch (Throwable t) {
            freeDevice(ptr, bytes);
            throw new IllegalStateException("Int upload failed: " + t.getMessage(), t);
        }
        return ptr;
    }

    /** Uploads an array of 64-bit device pointers (little-endian native order). */
    public long uploadRawPointers(long[] data) {
        long bytes = (long) data.length * 8;
        long ptr = allocDevice(bytes);
        try {
            synchronized (stagingLock) {
                bindContext();
                MemorySegment host = staging(bytes);
                for (int i = 0; i < data.length; i++) {
                    host.set(ValueLayout.JAVA_LONG, (long) i * 8, data[i]);
                }
                int rc = h2dCopy(ptr, host, bytes);
                if (rc != CudaDriver.CUDA_SUCCESS) {
                    throw new IllegalStateException("H2D copy failed: " + rc);
                }
            }
        } catch (Throwable t) {
            freeDevice(ptr, bytes);
            throw new IllegalStateException("Pointer upload failed: " + t.getMessage(), t);
        }
        return ptr;
    }

    /** Device-to-device copy used to grow the GPU KV cache in place. */
    public void copyDevice(long dst, long src, long bytes) {
        try {
            bindContext();
            int rc = CudaDriver.cuMemcpyDtoD(dst, src, bytes);
            if (rc != CudaDriver.CUDA_SUCCESS) {
                d2dFailures.increment();
                throw new IllegalStateException("D2D copy failed: " + rc);
            }
        } catch (Throwable t) {
            if (!(t instanceof IllegalStateException)) {
                d2dFailures.increment();
            }
            throw new IllegalStateException("D2D copy failed: " + t.getMessage(), t);
        }
    }

    public float[] downloadFloats(long devicePtr, int count) {
        long bytes = (long) count * 4;
        float[] out = new float[count];
        try {
            synchronized (stagingLock) {
                bindContext();
                MemorySegment host = staging(bytes);
                int rc = d2hCopy(host, devicePtr, bytes);
                if (rc != CudaDriver.CUDA_SUCCESS) {
                    throw new IllegalStateException("D2H copy failed: " + rc);
                }
                MemorySegment.copy(host, 0, MemorySegment.ofArray(out), 0, bytes);
            }
        } catch (Throwable t) {
            throw new IllegalStateException("Float download failed: " + t.getMessage(), t);
        }
        return out;
    }

    /** Copies one 32-bit integer from device memory (sampled token result). */
    public int downloadInt(long devicePtr) {
        try {
            synchronized (stagingLock) {
                bindContext();
                MemorySegment host = staging(4L);
                int rc = d2hCopy(host, devicePtr, 4L);
                if (rc != CudaDriver.CUDA_SUCCESS) {
                    throw new IllegalStateException("D2H copy failed: " + rc);
                }
                return host.get(ValueLayout.JAVA_INT, 0L);
            }
        } catch (Throwable t) {
            throw new IllegalStateException("Int download failed: " + t.getMessage(), t);
        }
    }

    public void launchFused(long function, long[] ptrArgs, int[] intArgs,
                            int gridX, int gridY, int blockX, int blockY, int sharedMem) {
        launch(function, ptrArgs, intArgs, gridX, gridY, blockX, blockY, sharedMem);
    }

    /**
     * Launches a kernel on the default stream without synchronizing. Used by the
     * device-resident transformer to queue many dependent kernels and synchronize
     * once, when the logits are downloaded.
     */
    public void launchRaw(long function, long[] ptrArgs, int[] intArgs,
                          int gridX, int gridY, int blockX, int blockY, int sharedMem) {
        // Bind on the actual OS thread executing the driver call (virtual threads
        // may migrate carriers between requests/tokens). Do this before any
        // context-dependent driver operation below.
        bindContext();
        long launchStream = currentLaunchStream();
        boolean prof = profileEnabled;
        long evStart = 0L, evEnd = 0L;
        try {
            if (prof) {
                evStart = CudaDriver.cuEventCreate();
                CudaDriver.cuEventRecord(evStart, launchStream);
            }
            long h0 = prof ? System.nanoTime() : 0L;
            LaunchScratch scratch = launchScratch.get();
            MemorySegment paramArray = scratch.fill(ptrArgs, intArgs);
            int rc = CudaDriver.cuLaunchKernel(function, gridX, gridY, 1, blockX, blockY, 1,
                    sharedMem, launchStream, paramArray);
            if (rc != CudaDriver.CUDA_SUCCESS) {
                throw new IllegalStateException("cuLaunchKernel failed: " + rc);
            }
            if (prof) {
                long hostNanos = System.nanoTime() - h0;
                evEnd = CudaDriver.cuEventCreate();
                int recordRc = CudaDriver.cuEventRecord(evEnd, launchStream);
                if (recordRc != CudaDriver.CUDA_SUCCESS) {
                    throw new IllegalStateException("cuEventRecord failed: " + recordRc);
                }
                profileRecords.add(new ProfileRecord(kernelName(function), evStart, evEnd, hostNanos));
            }
        } catch (Throwable t) {
            if (evStart != 0L) {
                try { CudaDriver.cuEventDestroy(evStart); } catch (Throwable ignored) {}
            }
            if (t instanceof IllegalStateException e) {
                throw e;
            }
            throw new IllegalStateException("CUDA kernel launch failed: " + t.getMessage(), t);
        }
    }

    /** Per-thread reusable FFM launch-parameter storage (no native allocation per kernel). */
    private static final class LaunchScratch {
        private static final int MAX_ARGS = 32;
        private final Arena arena = Arena.ofConfined();
        private final MemorySegment paramArray = arena.allocate(ValueLayout.ADDRESS, MAX_ARGS);
        private final MemorySegment slots = arena.allocate(8L * MAX_ARGS, 8);
        private final MemorySegment[] ptrSlots = new MemorySegment[MAX_ARGS];
        private final MemorySegment[] intSlots = new MemorySegment[MAX_ARGS];

        LaunchScratch() {
            for (int i = 0; i < MAX_ARGS; i++) {
                ptrSlots[i] = slots.asSlice((long) i * 8L, 8);
                intSlots[i] = slots.asSlice((long) i * 8L, 4);
            }
        }

        MemorySegment fill(long[] ptrArgs, int[] intArgs) {
            int count = ptrArgs.length + intArgs.length;
            if (count > MAX_ARGS) {
                throw new IllegalArgumentException("Too many kernel arguments: " + count);
            }
            int idx = 0;
            for (long ptr : ptrArgs) {
                MemorySegment slot = ptrSlots[idx];
                slot.set(ValueLayout.ADDRESS, 0, MemorySegment.ofAddress(ptr));
                paramArray.setAtIndex(ValueLayout.ADDRESS, idx, slot);
                idx++;
            }
            for (int value : intArgs) {
                MemorySegment slot = intSlots[idx];
                slot.set(ValueLayout.JAVA_INT, 0, value);
                paramArray.setAtIndex(ValueLayout.ADDRESS, idx, slot);
                idx++;
            }
            return paramArray;
        }
    }

    // ---- CUDA graph capture/replay (shared decode execution primitive) ----

    private long currentLaunchStream() {
        Long s = launchStreamOverride.get();
        return s == null ? 0L : s;
    }

    /** Whether CUDA graph capture/replay is enabled and healthy for this backend. */
    public boolean cudaGraphsAvailable() {
        return available && cudaGraphsEnabled && !graphsDisabledByFailure && !closed;
    }

    /** Diagnostic: reason graphs were disabled after a failure, or null. */
    public String cudaGraphFailureReason() {
        return graphFailureReason;
    }

    /** Diagnostic: number of live executable graphs tracked by this backend. */
    public int activeGraphCount() {
        synchronized (graphLock) {
            return graphExecs.size();
        }
    }

    /** Explicitly disables graph use after an unrecoverable capture/launch failure. */
    public void disableCudaGraphs(String reason) {
        if (!graphsDisabledByFailure) {
            graphsDisabledByFailure = true;
            graphFailureReason = reason;
            LOG.warning("CUDA graph path disabled; falling back to direct launches: " + reason);
        }
    }

    private long ensureGraphStream() throws Throwable {
        synchronized (graphLock) {
            if (graphStream == 0L) {
                bindContext();
                graphStream = CudaDriver.cuStreamCreate();
            }
            return graphStream;
        }
    }

    /**
     * Begins capture on the backend's dedicated non-blocking stream. While the
     * capture is active, launchRaw/launchFused route all kernels to that stream.
     * Mirrors llama.cpp cudaStreamBeginCapture(cudaStreamCaptureModeRelaxed)
     * in ggml_backend_cuda_graph_compute.
     */
    public void beginGraphCapture() {
        try {
            ensureReady();
            bindContext();
            synchronized (graphLock) {
                if (graphCaptureActive) {
                    throw new IllegalStateException("CUDA graph capture already active on this backend");
                }
                if (profileEnabled) {
                    throw new IllegalStateException("CUDA graph capture with kernel profiling enabled is not supported");
                }
                long stream = ensureGraphStream();
                int syncRc = CudaDriver.cuStreamSynchronize(stream);
                if (syncRc != CudaDriver.CUDA_SUCCESS) {
                    throw new IllegalStateException("cuStreamSynchronize before capture failed: " + syncRc);
                }
                int rc = CudaDriver.cuStreamBeginCapture(stream);
                if (rc != CudaDriver.CUDA_SUCCESS) {
                    throw new IllegalStateException("cuStreamBeginCapture failed: " + rc);
                }
                launchStreamOverride.set(stream);
                graphCaptureActive = true;
            }
        } catch (IllegalStateException e) {
            throw e;
        } catch (Throwable t) {
            throw new IllegalStateException("CUDA graph capture start failed: " + t.getMessage(), t);
        }
    }

    /**
     * Ends capture and instantiates an executable graph (upstream
     * cudaStreamEndCapture + cudaGraphInstantiate). The raw graph is destroyed
     * after instantiation because this backend keys one executable per stable
     * decode state and never mutates graph topology.
     */
    public long endGraphCapture() {
        synchronized (graphLock) {
            Long streamObj = launchStreamOverride.get();
            long graph = 0L;
            try {
                if (streamObj == null || streamObj == 0L || !graphCaptureActive) {
                    throw new IllegalStateException("no active CUDA graph capture");
                }
                graph = CudaDriver.cuStreamEndCapture(streamObj);
                long exec = CudaDriver.cuGraphInstantiate(graph);
                graphExecs.add(exec);
                return exec;
            } catch (IllegalStateException e) {
                throw e;
            } catch (Throwable t) {
                throw new IllegalStateException("CUDA graph capture end/instantiate failed: " + t.getMessage(), t);
            } finally {
                if (graph != 0L) {
                    try { CudaDriver.cuGraphDestroy(graph); } catch (Throwable ignored) {}
                }
                launchStreamOverride.remove();
                graphCaptureActive = false;
            }
        }
    }

    /** Aborts a failed capture and clears the launch-stream override. */
    public void abortGraphCapture() {
        synchronized (graphLock) {
            Long streamObj = launchStreamOverride.get();
            if (streamObj != null && streamObj != 0L) {
                try {
                    long graph = CudaDriver.cuStreamEndCapture(streamObj);
                    if (graph != 0L) {
                        try { CudaDriver.cuGraphDestroy(graph); } catch (Throwable ignored) {}
                    }
                } catch (Throwable ignored) {
                    // Capture may already have been terminated by the driver error.
                }
            }
            launchStreamOverride.remove();
            graphCaptureActive = false;
        }
    }

    /**
     * Updates the fixed device params buffer ([0]=token, [1]=position) with a
     * small pinned async H2D copy on the graph stream, then replays the graph.
     * Uses a ring of pinned host parameter slots with per-slot completion
     * events (event-based ordering, like upstream's in-place input refresh on
     * its stream): slot reuse only waits when a prior async copy/launch has not
     * completed, so the steady-state synchronous-decode path never blocks on a
     * redundant pre-replay stream synchronization and a queued/async caller can
     * never overwrite a host parameter slot while the GPU is still reading it.
     */
    public void launchDecodeGraph(long graphExec, long paramsDev, int token, int pos) {
        try {
            ensureReady();
            bindContext();
            synchronized (graphLock) {
                if (graphExec == 0L) {
                    throw new IllegalStateException("null graph executable");
                }
                long stream = ensureGraphStream();
                if (graphParamsHost == 0L) {
                    graphParamsHost = CudaDriver.cuMemHostAlloc(16L * GRAPH_PARAM_SLOTS);
                }
                final int slot = graphParamSlot;
                graphParamSlot = (graphParamSlot + 1) % GRAPH_PARAM_SLOTS;
                long event = graphParamEvents[slot];
                if (event != 0L) {
                    int queryRc = CudaDriver.cuEventQuery(event);
                    if (queryRc == CudaDriver.CUDA_ERROR_NOT_READY) {
                        int syncRc = CudaDriver.cuStreamSynchronize(stream);
                        if (syncRc != CudaDriver.CUDA_SUCCESS) {
                            throw new IllegalStateException("cuStreamSynchronize before graph replay failed: " + syncRc);
                        }
                    } else if (queryRc != CudaDriver.CUDA_SUCCESS) {
                        throw new IllegalStateException("cuEventQuery before graph replay failed: " + queryRc);
                    }
                } else {
                    event = CudaDriver.cuEventCreate();
                    graphParamEvents[slot] = event;
                }
                MemorySegment host = MemorySegment.ofAddress(graphParamsHost + (long) slot * 16L)
                        .reinterpret(8L);
                host.set(ValueLayout.JAVA_INT, 0L, token);
                host.set(ValueLayout.JAVA_INT, 4L, pos);
                int copyRc = CudaDriver.cuMemcpyHtoDAsync(paramsDev, host, 8L, stream);
                if (copyRc != CudaDriver.CUDA_SUCCESS) {
                    throw new IllegalStateException("cuMemcpyHtoDAsync(params) failed: " + copyRc);
                }
                int launchRc = CudaDriver.cuGraphLaunch(graphExec, stream);
                if (launchRc != CudaDriver.CUDA_SUCCESS) {
                    throw new IllegalStateException("cuGraphLaunch failed: " + launchRc);
                }
                int recRc = CudaDriver.cuEventRecord(event, stream);
                if (recRc != CudaDriver.CUDA_SUCCESS) {
                    throw new IllegalStateException("cuEventRecord after graph replay failed: " + recRc);
                }
            }
        } catch (IllegalStateException e) {
            throw e;
        } catch (Throwable t) {
            throw new IllegalStateException("CUDA graph launch failed: " + t.getMessage(), t);
        }
    }

    /** Destroys one executable graph; safe to call repeatedly. */
    public void destroyGraph(long graphExec) {
        if (graphExec == 0L) {
            return;
        }
        try {
            bindContext();
            synchronized (graphLock) {
                if (graphExecs.remove(graphExec)) {
                    int rc = CudaDriver.cuGraphExecDestroy(graphExec);
                    if (rc != CudaDriver.CUDA_SUCCESS) {
                        LOG.warning("cuGraphExecDestroy failed: " + rc);
                    }
                }
            }
        } catch (Throwable t) {
            LOG.warning("CUDA graph destroy failed: " + t.getMessage());
        }
    }

    /** Synchronizes the current context (waits for all queued kernels). */
    public void syncDevice() {
        try {
            bindContext();
            int rc = CudaDriver.cuCtxSynchronize();
            if (rc != CudaDriver.CUDA_SUCCESS) {
                throw new IllegalStateException("cuCtxSynchronize failed: " + rc);
            }
        } catch (IllegalStateException e) {
            if (e.getMessage() != null && e.getMessage().startsWith("CUDA synchronize failed")) {
                throw e;
            }
            throw new IllegalStateException("CUDA synchronize failed: " + e.getMessage(), e);
        } catch (Throwable t) {
            throw new IllegalStateException("CUDA synchronize failed: " + t.getMessage(), t);
        }
    }

    /** Copies host floats into an existing device buffer (no allocation). */
    public void copyHostToDevice(float[] data, long dstPtr) {
        long bytes = (long) data.length * 4;
        try {
            synchronized (stagingLock) {
                bindContext();
                MemorySegment host = staging(bytes);
                MemorySegment.copy(MemorySegment.ofArray(data), 0, host, 0, bytes);
                int rc = h2dCopy(dstPtr, host, bytes);
                if (rc != CudaDriver.CUDA_SUCCESS) {
                    throw new IllegalStateException("H2D copy failed: " + rc);
                }
            }
        } catch (Throwable t) {
            throw new IllegalStateException("H2D copy failed: " + t.getMessage(), t);
        }
    }

    /** Returns the cached device pointer for a quantized weight, uploading it once. */
    public long quantizedWeightDevicePtr(QuantizedWeight w) {
        ensureReady();
        return uploadQuantizedLegacy(w).ptr;
    }

    public long fnGemvQ4KFast() {
        return fnGemvQ4KFast;
    }

    public long fnGemvQ6KFast() {
        return fnGemvQ6KFast;
    }

    public long fnRope() {
        return fnRope;
    }

    public long fnKvAppend() {
        return fnKvAppend;
    }

    public long fnAttentionDecode() {
        return fnAttentionDecode;
    }

    public long fnRmsnorm() {
        return fnRmsnorm;
    }

    public long fnSiluMul() {
        return fnSiluMul;
    }

    public long fnAdd() {
        return fnAdd;
    }

    public long fnAddInplace() {
        return fnAddInplace;
    }

    public long fnDeqBlock() {
        return fnDeqBlock;
    }

    public long fnEmbedding() {
        return fnEmbedding;
    }

    public long fnGemvQ8_0() {
        return fnGemvQ8_0;
    }

    public long fnDeltaRule() {
        return fnDeltaRule;
    }

    public long fnConv1d() {
        return fnConv1d;
    }

    public long fnRopeHalf() {
        return fnRopeHalf;
    }

    public long fnSigmoidMul() {
        return fnSigmoidMul;
    }

    public long fnGemvQ4KWarp() { return fnGemvQ4KWarp; }
    public long fnGemvQ6KWarp() { return fnGemvQ6KWarp; }
    public long fnGemvQ4KBatch() { return fnGemvQ4KBatch; }
    public long fnGemvQ6KBatch() { return fnGemvQ6KBatch; }
    public long fnEmbeddingBatchQ4K() { return fnEmbeddingBatchQ4K; }
    public long fnEmbeddingBatchQ6K() { return fnEmbeddingBatchQ6K; }
    public long fnRopeLlamaBatch() { return fnRopeLlamaBatch; }
    public long fnKvAppendBatch() { return fnKvAppendBatch; }
    public long fnKvAppendBatchF16() { return fnKvAppendBatchF16; }
    public long fnAttentionPrefill() { return fnAttentionPrefill; }
    public long fnAttentionPrefillMma() { return fnAttentionPrefillMma; }
    public long fnAttentionPrefillMmaMw() { return fnAttentionPrefillMmaMw; }
    public long fnAttentionPrefillMmaMw16() { return fnAttentionPrefillMmaMw16; }
    public long fnAttentionPrefillMmaMw64() { return fnAttentionPrefillMmaMw64; }
    public long fnAttentionPrefillMmaMwF16() { return fnAttentionPrefillMmaMwF16; }
    public long fnAttentionPrefillMmaMw16F16() { return fnAttentionPrefillMmaMw16F16; }
    public long fnAttentionPrefillMmaMw64F16() { return fnAttentionPrefillMmaMw64F16; }
    public long fnQuantizeXQ8_1() { return fnQuantizeXQ8_1; }
    public long fnGemmQ4KMmq() { return fnGemmQ4KMmq; }
    public long fnQuantizeXMmqQ8_1() { return fnQuantizeXMmqQ8_1; }
    public long fnSiluMulQuantizeMmq() { return fnSiluMulQuantizeMmq; }
    public long fnGemmQ4KMmqMma() { return fnGemmQ4KMmqMma; }
    public long fnGemmQ6KMmqMma() { return fnGemmQ6KMmqMma; }
    public long fnGemmQ4KMmqMmaAdd() { return fnGemmQ4KMmqMmaAdd; }
    public long fnGemmQ6KMmqMmaAdd() { return fnGemmQ6KMmqMmaAdd; }
    public long fnGemmQ4KMmqMmaStreamK() { return fnGemmQ4KMmqMmaStreamK; }
    public long fnGemmQ6KMmqMmaStreamK() { return fnGemmQ6KMmqMmaStreamK; }
    public long fnGemmQ4KMmqMmaStreamKAdd() { return fnGemmQ4KMmqMmaStreamKAdd; }
    public long fnGemmQ6KMmqMmaStreamKAdd() { return fnGemmQ6KMmqMmaStreamKAdd; }
    public long fnGemmMmqStreamKFixup() { return fnGemmMmqStreamKFixup; }
    public long fnGemvQ4KQkv() { return fnGemvQ4KQkv; }
    public long fnGemvQ6KQkv() { return fnGemvQ6KQkv; }
    public long fnGemvQ4KAdd() { return fnGemvQ4KAdd; }
    public long fnGemvQ6KAdd() { return fnGemvQ6KAdd; }
    public long fnGateUpSiluQ4K() { return fnGateUpSiluQ4K; }
    public long fnGateUpSiluQ6K() { return fnGateUpSiluQ6K; }
    public long fnRopeLlamaDual() { return fnRopeLlamaDual; }
    public long fnGemmQ4KMma() { return fnGemmQ4KMma; }
    public long fnGemmQ6KMma() { return fnGemmQ6KMma; }
    public long fnDequantQ4KF16() { return fnDequantQ4KF16; }
    public long fnDequantQ6KF16() { return fnDequantQ6KF16; }
    public long fnGemmF16Mma() { return fnGemmF16Mma; }
    public long fnGemvQ4KRow2() { return fnGemvQ4KRow2; }
    public long fnGemvQ6KRow2() { return fnGemvQ6KRow2; }
    public long fnAttentionDecodeWarps() { return fnAttentionDecodeWarps; }
    public long fnAttentionDecodeWarpsF16() { return fnAttentionDecodeWarpsF16; }
    public long fnAttentionDecodeSplitG1() { return fnAttentionDecodeSplitG1; }
    public long fnAttentionDecodeSplitG2() { return fnAttentionDecodeSplitG2; }
    public long fnAttentionDecodeSplitG3() { return fnAttentionDecodeSplitG3; }
    public long fnAttentionDecodeSplitG4() { return fnAttentionDecodeSplitG4; }
    public long fnAttentionDecodeCombine() { return fnAttentionDecodeCombine; }
    public long fnQkvRopeFused() { return fnQkvRopeFused; }
    public long fnEmbeddingDyn() { return fnEmbeddingDyn; }
    public long fnQkvRopeFusedDyn() { return fnQkvRopeFusedDyn; }
    public long fnRopeLlamaDualDyn() { return fnRopeLlamaDualDyn; }
    public long fnRmsnormHeadsBatch() { return fnRmsnormHeadsBatch; }
    public long fnAddQkvBiasBatch() { return fnAddQkvBiasBatch; }
    public long fnAddBiasVec() { return fnAddBiasVec; }
    public long fnAttentionDecodeWarpsDyn() { return fnAttentionDecodeWarpsDyn; }
    public long fnAttentionDecodeWarpsF16Dyn() { return fnAttentionDecodeWarpsF16Dyn; }
    public long fnAttentionDecodeSplitG1Dyn() { return fnAttentionDecodeSplitG1Dyn; }
    public long fnAttentionDecodeSplitG2Dyn() { return fnAttentionDecodeSplitG2Dyn; }
    public long fnAttentionDecodeSplitG3Dyn() { return fnAttentionDecodeSplitG3Dyn; }
    public long fnAttentionDecodeSplitG4Dyn() { return fnAttentionDecodeSplitG4Dyn; }
    public long fnQuantizeQ8_1Decode() { return fnQuantizeQ8_1Decode; }
    public long fnMmvqQ4K() { return fnMmvqQ4K; }
    public long fnMmvqQ6K() { return fnMmvqQ6K; }
    public long fnMmvqQ4KAdd() { return fnMmvqQ4KAdd; }
    public long fnMmvqQ6KAdd() { return fnMmvqQ6KAdd; }
    public long fnMmvqGateUpSiluQ4K() { return fnMmvqGateUpSiluQ4K; }
    public long fnMmvqGateUpSiluQ6K() { return fnMmvqGateUpSiluQ6K; }
    public long fnArgmax() { return fnArgmax; }
    public long fnQuantizeQ8() { return fnQuantizeQ8; }
    public long fnGemvQ4KDp4a() { return fnGemvQ4KDp4a; }
    public long fnGemvQ4KDp4aAdd() { return fnGemvQ4KDp4aAdd; }
    public long fnGateUpSiluQ4KDp4a() { return fnGateUpSiluQ4KDp4a; }
    public long fnGateUpSiluQ4KShared() { return fnGateUpSiluQ4KShared; }
    public long fnGemvQ4KAddShared() { return fnGemvQ4KAddShared; }
    public long fnGemvQ4KShared() { return fnGemvQ4KShared; }
    public long fnGemvQ8_0Warp() { return fnGemvQ8_0Warp; }
    public long fnRowNorm() { return fnRowNorm; }
    public long fnGatedActivation() { return fnGatedActivation; }
    public long fnInplaceActivation() { return fnInplaceActivation; }
    public long fnAddBiasBatch() { return fnAddBiasBatch; }
    public long fnLogitSoftcap() { return fnLogitSoftcap; }
    public long fnAttentionPrefillExt() { return fnAttentionPrefillExt; }
    public long fnAttentionDecodeExt() { return fnAttentionDecodeExt; }
    public long fnAttentionDecodeExtF16() { return fnAttentionDecodeExtF16; }
    public long fnAttentionDecodeExtDyn() { return fnAttentionDecodeExtDyn; }
    public long fnAttentionDecodeExtF16Dyn() { return fnAttentionDecodeExtF16Dyn; }
    public long fnEmbeddingQ8_0Split() { return fnEmbeddingQ8_0Split; }
    public long fnEmbeddingQ8_0SplitDyn() { return fnEmbeddingQ8_0SplitDyn; }
    public long fnEmbeddingBatchQ8_0Split() { return fnEmbeddingBatchQ8_0Split; }
    public long fnGemvQ8_0SplitExact() { return fnGemvQ8_0SplitExact; }
    public long fnGemvQ8_0BatchExactSplit() { return fnGemvQ8_0BatchExactSplit; }
    public long fnDequantQ8_0SplitF16() { return fnDequantQ8_0SplitF16; }
    public long fnGemvQ5KWarp() { return fnGemvQ5KWarp; }
    public long fnGemvQ5KBatch() { return fnGemvQ5KBatch; }
    public long fnEmbeddingQ5K() { return fnEmbeddingQ5K; }
    public long fnEmbeddingQ5KDyn() { return fnEmbeddingQ5KDyn; }
    public long fnEmbeddingBatchQ5K() { return fnEmbeddingBatchQ5K; }
    public long fnGemvExtraWarp() { return fnGemvExtraWarp; }
    public long fnGemvExtraBatch() { return fnGemvExtraBatch; }
    public long fnEmbeddingExtra() { return fnEmbeddingExtra; }
    public long fnEmbeddingExtraDyn() { return fnEmbeddingExtraDyn; }
    public long fnEmbeddingExtraBatch() { return fnEmbeddingExtraBatch; }

    /** Scales a device-resident float vector in place using the shared kernel. */
    public void scaleDeviceInPlace(long ptr, float scalar, int n) {
        if (n <= 0) return;
        ensureReady();
        launchRaw(fnScaleInplace, new long[]{ptr},
                new int[]{Float.floatToIntBits(scalar), n},
                (n + BLOCK - 1) / BLOCK, 1, BLOCK, 1, 0);
    }
    public long fnDequantQ8_0F16() { return fnDequantQ8_0F16; }

    @Override
    public float[] mamba2Forward(float[] projection, int seq, int dInner, int dState,
                                 int nHead, int nGroup, int dConv,
                                 float[] convKernel, float[] convBias, float[] dtBias,
                                 float[] a, float[] d, float[] normWeight,
                                 float[] convState, float[] ssmState, float eps) {
        if (!available || closed) return null;
        if (projection == null || convKernel == null || dtBias == null || a == null
                || d == null || normWeight == null || seq <= 0 || dInner <= 0
                || dState <= 0 || nHead <= 0 || nGroup <= 0 || dConv <= 1
                || dInner % nHead != 0 || dInner % nGroup != 0 || nHead % nGroup != 0) {
            return null;
        }
        ensureReady();
        int convDim = dInner + 2 * nGroup * dState;
        int dProj = dInner + convDim + nHead;
        if (projection.length != seq * dProj) return null;
        if (convState == null) convState = new float[(dConv - 1) * convDim];
        if (ssmState == null) ssmState = new float[dInner * dState];
        long projPtr = 0, kernelPtr = 0, biasPtr = 0, dtPtr = 0, aPtr = 0, dPtr = 0, normPtr = 0;
        long convOutPtr = 0, yPtr = 0, outPtr = 0;
        long convStatePtr = residentStatePtr(convState);
        long ssmStatePtr = residentStatePtr(ssmState);
        try {
            projPtr = uploadRawFloats(projection);
            kernelPtr = uploadRawFloats(convKernel);
            biasPtr = convBias == null ? 0L : uploadRawFloats(convBias);
            dtPtr = uploadRawFloats(dtBias);
            aPtr = uploadRawFloats(a);
            dPtr = uploadRawFloats(d);
            normPtr = uploadRawFloats(normWeight);
            convOutPtr = allocDevice((long) seq * convDim * 4L);
            yPtr = allocDevice((long) seq * dInner * 4L);
            outPtr = allocDevice((long) seq * dInner * 4L);
            launchRaw(fnMamba2Conv,
                    new long[]{projPtr, convOutPtr, convStatePtr, kernelPtr, biasPtr},
                    new int[]{seq, dInner, convDim, dProj, dConv},
                    (convDim + BLOCK - 1) / BLOCK, 1, BLOCK, 1, 0);
            launchRaw(fnMamba2Scan,
                    new long[]{projPtr, convOutPtr, ssmStatePtr, dtPtr, aPtr, dPtr, yPtr},
                    new int[]{seq, dInner, dState, nHead, nGroup, convDim, dProj},
                    (dInner + 63) / 64, 1, 64, 1, 0);
            launchRaw(fnMamba2GroupNorm,
                    new long[]{yPtr, normPtr, outPtr},
                    new int[]{seq, dInner, nGroup, Float.floatToIntBits(eps)},
                    seq * nGroup, 1, BLOCK, 1, 0);
            syncDevice();
            return downloadFloats(outPtr, seq * dInner);
        } catch (RuntimeException | Error t) {
            syncBeforeCleanup(t);
            throw t;
        } finally {
            if (projPtr != 0) freeDevicePtr(projPtr, (long) projection.length * 4L);
            if (kernelPtr != 0) freeDevicePtr(kernelPtr, (long) convKernel.length * 4L);
            if (biasPtr != 0) freeDevicePtr(biasPtr, (long) convBias.length * 4L);
            if (dtPtr != 0) freeDevicePtr(dtPtr, (long) dtBias.length * 4L);
            if (aPtr != 0) freeDevicePtr(aPtr, (long) a.length * 4L);
            if (dPtr != 0) freeDevicePtr(dPtr, (long) d.length * 4L);
            if (normPtr != 0) freeDevicePtr(normPtr, (long) normWeight.length * 4L);
            if (convOutPtr != 0) freeDevicePtr(convOutPtr, (long) seq * convDim * 4L);
            if (yPtr != 0) freeDevicePtr(yPtr, (long) seq * dInner * 4L);
            if (outPtr != 0) freeDevicePtr(outPtr, (long) seq * dInner * 4L);
        }
    }

    @Override
    public float[] denseMlpQ8(float[] x, QuantizedWeight gate, QuantizedWeight up,
                              QuantizedWeight down, int seq, int dModel, int dff) {
        if (gate == null || up == null || down == null
                || gate.ggmlType() != GgufQuant.GGML_TYPE_Q8_0
                || up.ggmlType() != GgufQuant.GGML_TYPE_Q8_0
                || down.ggmlType() != GgufQuant.GGML_TYPE_Q8_0
                || gate.rows() != dff || gate.cols() != dModel
                || up.rows() != dff || up.cols() != dModel
                || down.rows() != dModel || down.cols() != dff
                || (dModel % 64) != 0 || (dff % 64) != 0 || seq <= 0) {
            return null;
        }
        long gateF16Bytes = (long) dff * dModel * 2L;
        long downF16Bytes = (long) dModel * dff * 2L;
        // Decode-sized steps read the compact Q8 blocks directly with the
        // single-row GEMV kernels: converting whole matrices to FP16 first
        // costs far more than it saves at seq=1 (and is the reason the fused
        // path used to be gated to prefill only). gemv_q8_0_warp computes one
        // output row, so this path is strictly seq==1; longer steps keep the
        // dequant+MMA path, which amortises the conversion over many rows.
        boolean gemvPath = seq == 1;
        if (!gemvPath && Math.max(gateF16Bytes, downF16Bytes) > (512L << 20)) {
            return null;
        }
        ensureReady();
        int chunk = Math.min(seq, 256);
        long xDev = 0, yDev = 0, gateBuf = 0, upBuf = 0, hBuf = 0;
        DeviceTensor gateUpload = null, upUpload = null, downUpload = null;
        try {
            xDev = uploadRawFloats(x);
            yDev = allocDevice((long) seq * dModel * 4L);
            gateBuf = allocDevice((long) chunk * dff * 4L);
            upBuf = allocDevice((long) chunk * dff * 4L);
            hBuf = allocDevice((long) chunk * dff * 4L);
            gateUpload = uploadQuantized(gate);
            upUpload = uploadQuantized(up);
            downUpload = uploadQuantized(down);
            long gateW = gateUpload.ptr;
            long upW = upUpload.ptr;
            long downW = downUpload.ptr;
            long wf16 = gemvPath ? 0L
                    : ensureConversionScratch(Math.max(gateF16Bytes, downF16Bytes));
            int shared = (128 * 72 + 64 * 72) * 2;
            int block = BLOCK;
            for (int off = 0; off < seq; off += chunk) {
                int n = Math.min(chunk, seq - off);
                long xSlice = xDev + (long) off * dModel * 4L;
                long ySlice = yDev + (long) off * dModel * 4L;
                if (gemvPath) {
                    // Same Q8 GEMV math as the per-matrix fallback below (each
                    // output row is computed independently with identical
                    // operations), so results are unchanged while the
                    // intermediates never leave the device: 2 host<->device
                    // copies per block instead of 9.
                    gemvQ8_0Split(xSlice, gateW, gateBuf, dModel, dff);
                    gemvQ8_0Split(xSlice, upW, upBuf, dModel, dff);
                    int hidden = n * dff;
                    launch(fnSiluMul, new long[]{gateBuf, upBuf, hBuf}, new int[]{hidden},
                            (hidden + block - 1) / block, 1, block, 1, 0);
                    gemvQ8_0Split(hBuf, downW, ySlice, dff, dModel);
                    continue;
                }
                // gate
                launch(fnDequantQ8_0SplitF16, new long[]{gateW, gateW + (long) dff * dModel, wf16},
                        new int[]{dModel, dff}, dff, 1, block, 1, 0);
                launch(fnGemmF16Mma, new long[]{xSlice, wf16, gateBuf},
                        new int[]{dModel, dff, n}, (dff + 63) / 64, (n + 127) / 128,
                        block, 1, shared);
                // up
                launch(fnDequantQ8_0SplitF16, new long[]{upW, upW + (long) dff * dModel, wf16},
                        new int[]{dModel, dff}, dff, 1, block, 1, 0);
                launch(fnGemmF16Mma, new long[]{xSlice, wf16, upBuf},
                        new int[]{dModel, dff, n}, (dff + 63) / 64, (n + 127) / 128,
                        block, 1, shared);
                int hidden = n * dff;
                launch(fnSiluMul, new long[]{gateBuf, upBuf, hBuf}, new int[]{hidden},
                        (hidden + block - 1) / block, 1, block, 1, 0);
                // down
                launch(fnDequantQ8_0SplitF16, new long[]{downW, downW + (long) dModel * dff, wf16},
                        new int[]{dff, dModel}, dModel, 1, block, 1, 0);
                launch(fnGemmF16Mma, new long[]{hBuf, wf16, ySlice},
                        new int[]{dff, dModel, n}, (dModel + 63) / 64, (n + 127) / 128,
                        block, 1, shared);
            }
            syncDevice();
            return downloadFloats(yDev, seq * dModel);
        } catch (RuntimeException | Error t) {
            syncBeforeCleanup(t);
            throw t;
        } finally {
            if (xDev != 0) freeDevicePtr(xDev, (long) x.length * 4L);
            if (yDev != 0) freeDevicePtr(yDev, (long) seq * dModel * 4L);
            if (gateBuf != 0) freeDevicePtr(gateBuf, (long) chunk * dff * 4L);
            if (upBuf != 0) freeDevicePtr(upBuf, (long) chunk * dff * 4L);
            if (hBuf != 0) freeDevicePtr(hBuf, (long) chunk * dff * 4L);
            release(gateUpload);
            release(upUpload);
            release(downUpload);
        }
    }

    /**
     * Fused, device-resident Q8_0 Gated DeltaNet decode layer (seq == 1). Mirrors
     * {@link ai.enr.inference.HybridTransformer#deltaNetLayer} exactly: the same
     * kernels (gemv_q8_0_warp, conv1d_batch_causal_silu, delta_rule_batch,
     * rmsnorm_gated_silu) plus a pure-remap qkv_gather, so every output float is
     * bit-identical to the per-matrix fallback. Only the small g/beta activation
     * (softplus/sigmoid over numVHeads scalars) is computed on the host. The large
     * intermediates (qkv/gate/core/ssm_out) never leave the device, so the per-block
     * host&lt;-&gt;device round trips drop from ~8 to 1.
     */
    @Override
    public float[] deltaNetQ8Decode(
            float[] xn,
            QuantizedWeight qkvW, QuantizedWeight gateW, QuantizedWeight alphaW,
            QuantizedWeight betaW, QuantizedWeight outW,
            float[] convKernel, float[] convState, float[] recurrentState,
            float[] ssmNorm, float[] aLog, float[] dtBias, float eps,
            int numVHeads, int numKHeads, int headKDim, int headVDim) {
        int valueDim = numVHeads * headVDim;
        int keyDim = numKHeads * headKDim;
        int convDim = 2 * keyDim + valueDim;
        int dModel = xn.length;
        int stateLen = numVHeads * headKDim * headVDim;
        if (qkvW == null || gateW == null || alphaW == null || betaW == null || outW == null
                || qkvW.ggmlType() != GgufQuant.GGML_TYPE_Q8_0
                || gateW.ggmlType() != GgufQuant.GGML_TYPE_Q8_0
                || alphaW.ggmlType() != GgufQuant.GGML_TYPE_Q8_0
                || betaW.ggmlType() != GgufQuant.GGML_TYPE_Q8_0
                || outW.ggmlType() != GgufQuant.GGML_TYPE_Q8_0
                || qkvW.rows() != convDim || qkvW.cols() != dModel
                || gateW.rows() != valueDim || gateW.cols() != dModel
                || alphaW.rows() != numVHeads || alphaW.cols() != dModel
                || betaW.rows() != numVHeads || betaW.cols() != dModel
                || outW.rows() != dModel || outW.cols() != valueDim
                || convKernel == null || convKernel.length % convDim != 0
                || ssmNorm == null || ssmNorm.length != headVDim
                || aLog == null || aLog.length != numVHeads
                || dtBias == null || dtBias.length != numVHeads
                || convState == null || recurrentState == null
                || convState.length % convDim != 0
                || recurrentState.length != stateLen) {
            return null;
        }
        int K = convKernel.length / convDim;
        if (convState.length != (K - 1) * convDim) {
            return null;
        }
        ensureReady();
        long xDev = 0, qkvDev = 0, zDev = 0, aDev = 0, bDev = 0, convDev = 0;
        long qDev = 0, kDev = 0, vDev = 0, coreDev = 0, yDev = 0;
        long gDev = 0, betaDev = 0, convKernelPtr = 0, ssmNormPtr = 0;
        DeviceTensor qkvUpload = null, gateUpload = null, alphaUpload = null,
                betaUpload = null, outUpload = null;
        try {
            xDev = uploadRawFloats(xn);
            qkvDev = allocDevice((long) convDim * 4L);
            zDev = allocDevice((long) valueDim * 4L);
            aDev = allocDevice((long) numVHeads * 4L);
            bDev = allocDevice((long) numVHeads * 4L);
            convDev = allocDevice((long) convDim * 4L);
            qDev = allocDevice((long) numVHeads * headKDim * 4L);
            kDev = allocDevice((long) numVHeads * headKDim * 4L);
            vDev = allocDevice((long) valueDim * 4L);
            coreDev = allocDevice((long) valueDim * 4L);
            yDev = allocDevice((long) dModel * 4L);

            qkvUpload = uploadQuantized(qkvW);
            gateUpload = uploadQuantized(gateW);
            alphaUpload = uploadQuantized(alphaW);
            betaUpload = uploadQuantized(betaW);
            outUpload = uploadQuantized(outW);
            long qkvWPtr = qkvUpload.ptr;
            long gateWPtr = gateUpload.ptr;
            long alphaWPtr = alphaUpload.ptr;
            long betaWPtr = betaUpload.ptr;
            long outWPtr = outUpload.ptr;

            // 1. Input projections (all device-resident).
            gemvQ8_0Split(xDev, qkvWPtr, qkvDev, dModel, convDim);
            gemvQ8_0Split(xDev, gateWPtr, zDev, dModel, valueDim);
            gemvQ8_0Split(xDev, alphaWPtr, aDev, dModel, numVHeads);
            gemvQ8_0Split(xDev, betaWPtr, bDev, dModel, numVHeads);

            // 2. Small host round-trip for the g/beta activation.
            syncDevice();
            float[] alpha = downloadFloats(aDev, numVHeads);
            float[] betaRaw = downloadFloats(bDev, numVHeads);
            float[] g = new float[numVHeads];
            float[] beta = new float[numVHeads];
            for (int h = 0; h < numVHeads; h++) {
                double sp = softplus(alpha[h] + dtBias[h]);
                g[h] = (float) (aLog[h] * sp);
                beta[h] = (float) sigmoid(betaRaw[h]);
            }
            gDev = uploadRawFloats(g);
            betaDev = uploadRawFloats(beta);

            // 3. Causal conv (updates the resident conv state in place).
            long convStatePtr = residentStatePtr(convState);
            convKernelPtr = uploadRawFloats(convKernel);
            launchRaw(fnConv1dBatch, new long[]{qkvDev, convStatePtr, convKernelPtr, convDev},
                    new int[]{1, convDim, K, 1}, (convDim + BLOCK - 1) / BLOCK, 1, BLOCK, 1, 0);

            // 4. Gather conv output into q/k/v layouts (pure index remap).
            long gatherTotal = (long) numVHeads * headKDim + (long) valueDim;
            launchRaw(fnQkvGather, new long[]{convDev, qDev, kDev, vDev},
                    new int[]{numVHeads, numKHeads, headKDim, headVDim},
                    (int) ((gatherTotal + BLOCK - 1) / BLOCK), 1, BLOCK, 1, 0);

            // 5. Delta rule (updates the resident recurrent state in place).
            long recStatePtr = residentStatePtr(recurrentState);
            int block = Math.min(256, Math.max(32, ((headVDim + 31) / 32) * 32));
            launchRaw(fnDeltaRuleBatch, new long[]{qDev, kDev, vDev, gDev, betaDev, recStatePtr, coreDev},
                    new int[]{1, numVHeads, headKDim, headVDim, 1}, numVHeads, 1, block, 1, 0);

            // 6. Gated RMSNorm (in place on coreDev) then output projection.
            ssmNormPtr = uploadRawFloats(ssmNorm);
            launchRaw(fnRmsnormGatedSilu, new long[]{coreDev, zDev, ssmNormPtr},
                    new int[]{numVHeads, headVDim, Float.floatToIntBits(eps)},
                    numVHeads, 1, block, 1, 0);
            gemvQ8_0Split(coreDev, outWPtr, yDev, valueDim, dModel);

            syncDevice();
            return downloadFloats(yDev, dModel);
        } catch (RuntimeException | Error t) {
            syncBeforeCleanup(t);
            throw t;
        } finally {
            if (convKernelPtr != 0) freeDevicePtr(convKernelPtr, (long) convKernel.length * 4L);
            if (ssmNormPtr != 0) freeDevicePtr(ssmNormPtr, (long) ssmNorm.length * 4L);
            if (xDev != 0) freeDevicePtr(xDev, (long) xn.length * 4L);
            if (qkvDev != 0) freeDevicePtr(qkvDev, (long) convDim * 4L);
            if (zDev != 0) freeDevicePtr(zDev, (long) valueDim * 4L);
            if (aDev != 0) freeDevicePtr(aDev, (long) numVHeads * 4L);
            if (bDev != 0) freeDevicePtr(bDev, (long) numVHeads * 4L);
            if (convDev != 0) freeDevicePtr(convDev, (long) convDim * 4L);
            if (qDev != 0) freeDevicePtr(qDev, (long) numVHeads * headKDim * 4L);
            if (kDev != 0) freeDevicePtr(kDev, (long) numVHeads * headKDim * 4L);
            if (vDev != 0) freeDevicePtr(vDev, (long) valueDim * 4L);
            if (coreDev != 0) freeDevicePtr(coreDev, (long) valueDim * 4L);
            if (yDev != 0) freeDevicePtr(yDev, (long) dModel * 4L);
            if (gDev != 0) freeDevicePtr(gDev, (long) numVHeads * 4L);
            if (betaDev != 0) freeDevicePtr(betaDev, (long) numVHeads * 4L);
            release(qkvUpload);
            release(gateUpload);
            release(alphaUpload);
            release(betaUpload);
            release(outUpload);
        }
    }

    /**
     * Fused, device-resident full Gated DeltaNet decoder block (seq == 1): the
     * attention-norm RMSNorm, delta-net mixer, residual add, post-attention
     * RMSNorm, fused SwiGLU MLP and final residual add, in a single device
     * sequence with one host round-trip (plus the small g/beta scalar round-trip).
     * Every kernel is shared with the per-matrix path, so the result is
     * bit-identical to the un-fused layer loop.
     */
    @Override
    public float[] deltaBlockQ8Decode(
            float[] x,
            float[] attnNorm, float[] postNorm, float eps,
            QuantizedWeight qkvW, QuantizedWeight gateW, QuantizedWeight alphaW,
            QuantizedWeight betaW, QuantizedWeight outW,
            float[] convKernel, float[] convState, float[] recurrentState,
            float[] ssmNorm, float[] aLog, float[] dtBias,
            QuantizedWeight ffnGateW, QuantizedWeight ffnUpW, QuantizedWeight ffnDownW,
            int numVHeads, int numKHeads, int headKDim, int headVDim, int dff) {
        int valueDim = numVHeads * headVDim;
        int keyDim = numKHeads * headKDim;
        int convDim = 2 * keyDim + valueDim;
        int dModel = x.length;
        int stateLen = numVHeads * headKDim * headVDim;
        if (qkvW == null || gateW == null || alphaW == null || betaW == null || outW == null
                || ffnGateW == null || ffnUpW == null || ffnDownW == null
                || qkvW.ggmlType() != GgufQuant.GGML_TYPE_Q8_0
                || gateW.ggmlType() != GgufQuant.GGML_TYPE_Q8_0
                || alphaW.ggmlType() != GgufQuant.GGML_TYPE_Q8_0
                || betaW.ggmlType() != GgufQuant.GGML_TYPE_Q8_0
                || outW.ggmlType() != GgufQuant.GGML_TYPE_Q8_0
                || ffnGateW.ggmlType() != GgufQuant.GGML_TYPE_Q8_0
                || ffnUpW.ggmlType() != GgufQuant.GGML_TYPE_Q8_0
                || ffnDownW.ggmlType() != GgufQuant.GGML_TYPE_Q8_0
                || qkvW.rows() != convDim || qkvW.cols() != dModel
                || gateW.rows() != valueDim || gateW.cols() != dModel
                || alphaW.rows() != numVHeads || alphaW.cols() != dModel
                || betaW.rows() != numVHeads || betaW.cols() != dModel
                || outW.rows() != dModel || outW.cols() != valueDim
                || ffnGateW.rows() != dff || ffnGateW.cols() != dModel
                || ffnUpW.rows() != dff || ffnUpW.cols() != dModel
                || ffnDownW.rows() != dModel || ffnDownW.cols() != dff
                || attnNorm == null || attnNorm.length != dModel
                || postNorm == null || postNorm.length != dModel
                || convKernel == null || convKernel.length % convDim != 0
                || ssmNorm == null || ssmNorm.length != headVDim
                || aLog == null || aLog.length != numVHeads
                || dtBias == null || dtBias.length != numVHeads
                || convState == null || recurrentState == null
                || convState.length % convDim != 0
                || recurrentState.length != stateLen
                || (dModel % 64) != 0 || (dff % 64) != 0) {
            return null;
        }
        int K = convKernel.length / convDim;
        if (convState.length != (K - 1) * convDim) {
            return null;
        }
        ensureReady();
        long xDev = 0, xnDev = 0, xn2Dev = 0, residualDev = 0, yDev = 0;
        long qkvDev = 0, zDev = 0, aDev = 0, bDev = 0, convDev = 0;
        long qDev = 0, kDev = 0, vDev = 0, coreDev = 0, mixerDev = 0;
        long gDev = 0, betaDev = 0, convKernelPtr = 0, ssmNormPtr = 0;
        long attnNormPtr = 0, postNormPtr = 0, aLogPtr = 0, dtBiasPtr = 0;
        long gateBuf = 0, upBuf = 0, hBuf = 0;
        DeviceTensor qkvUpload = null, gateUpload = null, alphaUpload = null,
                betaUpload = null, outUpload = null, ffnGateUpload = null,
                ffnUpUpload = null, ffnDownUpload = null;
        try {
            xDev = uploadRawFloats(x);
            xnDev = allocDevice((long) dModel * 4L);
            xn2Dev = allocDevice((long) dModel * 4L);
            residualDev = allocDevice((long) dModel * 4L);
            yDev = allocDevice((long) dModel * 4L);
            qkvDev = allocDevice((long) convDim * 4L);
            zDev = allocDevice((long) valueDim * 4L);
            aDev = allocDevice((long) numVHeads * 4L);
            bDev = allocDevice((long) numVHeads * 4L);
            convDev = allocDevice((long) convDim * 4L);
            qDev = allocDevice((long) numVHeads * headKDim * 4L);
            kDev = allocDevice((long) numVHeads * headKDim * 4L);
            vDev = allocDevice((long) valueDim * 4L);
            coreDev = allocDevice((long) valueDim * 4L);
            mixerDev = allocDevice((long) dModel * 4L);
            gateBuf = allocDevice((long) dff * 4L);
            upBuf = allocDevice((long) dff * 4L);
            hBuf = allocDevice((long) dff * 4L);

            qkvUpload = uploadQuantized(qkvW);
            gateUpload = uploadQuantized(gateW);
            alphaUpload = uploadQuantized(alphaW);
            betaUpload = uploadQuantized(betaW);
            outUpload = uploadQuantized(outW);
            ffnGateUpload = uploadQuantized(ffnGateW);
            ffnUpUpload = uploadQuantized(ffnUpW);
            ffnDownUpload = uploadQuantized(ffnDownW);
            long qkvWPtr = qkvUpload.ptr;
            long gateWPtr = gateUpload.ptr;
            long alphaWPtr = alphaUpload.ptr;
            long betaWPtr = betaUpload.ptr;
            long outWPtr = outUpload.ptr;
            long ffnGateWPtr = ffnGateUpload.ptr;
            long ffnUpWPtr = ffnUpUpload.ptr;
            long ffnDownWPtr = ffnDownUpload.ptr;

            attnNormPtr = uploadStableFloats(attnNorm);
            // 1. attention-norm RMSNorm (same kernel as backend().rmsNorm).
            launchRaw(fnRmsnorm, new long[]{xDev, attnNormPtr, xnDev},
                    new int[]{dModel, Float.floatToIntBits(eps)}, 1, 1, BLOCK, 1, BLOCK * 4);

            // 2. delta-net input projections.
            gemvQ8_0Split(xnDev, qkvWPtr, qkvDev, dModel, convDim);
            gemvQ8_0Split(xnDev, gateWPtr, zDev, dModel, valueDim);
            gemvQ8_0Split(xnDev, alphaWPtr, aDev, dModel, numVHeads);
            gemvQ8_0Split(xnDev, betaWPtr, bDev, dModel, numVHeads);

            // 3. g/beta activation on the device (double precision, bit-identical
            // to the host softplus/sigmoid path). Removes the per-block scalar
            // host<->device round-trip (2 D2H + 2 H2D + one pipeline drain).
            aLogPtr = uploadStableFloats(aLog);
            dtBiasPtr = uploadStableFloats(dtBias);
            gDev = allocDevice((long) numVHeads * 4L);
            betaDev = allocDevice((long) numVHeads * 4L);
            launchRaw(fnSsmGateActivation,
                    new long[]{aDev, dtBiasPtr, aLogPtr, bDev, gDev, betaDev},
                    new int[]{numVHeads}, (numVHeads + BLOCK - 1) / BLOCK, 1, BLOCK, 1, 0);

            // 4. causal conv + gather + delta rule + gated norm + output projection.
            long convStatePtr = residentStatePtr(convState);
            convKernelPtr = uploadStableFloats(convKernel);
            launchRaw(fnConv1dBatch, new long[]{qkvDev, convStatePtr, convKernelPtr, convDev},
                    new int[]{1, convDim, K, 1}, (convDim + BLOCK - 1) / BLOCK, 1, BLOCK, 1, 0);
            long gatherTotal = (long) numVHeads * headKDim + (long) valueDim;
            launchRaw(fnQkvGather, new long[]{convDev, qDev, kDev, vDev},
                    new int[]{numVHeads, numKHeads, headKDim, headVDim},
                    (int) ((gatherTotal + BLOCK - 1) / BLOCK), 1, BLOCK, 1, 0);
            long recStatePtr = residentStatePtr(recurrentState);
            int block = Math.min(256, Math.max(32, ((headVDim + 31) / 32) * 32));
            launchRaw(fnDeltaRuleBatch, new long[]{qDev, kDev, vDev, gDev, betaDev, recStatePtr, coreDev},
                    new int[]{1, numVHeads, headKDim, headVDim, 1}, numVHeads, 1, block, 1, 0);
            ssmNormPtr = uploadStableFloats(ssmNorm);
            launchRaw(fnRmsnormGatedSilu, new long[]{coreDev, zDev, ssmNormPtr},
                    new int[]{numVHeads, headVDim, Float.floatToIntBits(eps)},
                    numVHeads, 1, block, 1, 0);
            gemvQ8_0Split(coreDev, outWPtr, mixerDev, valueDim, dModel);

            // 5. residual add + post-attention norm.
            launchRaw(fnAdd, new long[]{xDev, mixerDev, residualDev}, new int[]{dModel},
                    (dModel + BLOCK - 1) / BLOCK, 1, BLOCK, 1, 0);
            postNormPtr = uploadStableFloats(postNorm);
            launchRaw(fnRmsnorm, new long[]{residualDev, postNormPtr, xn2Dev},
                    new int[]{dModel, Float.floatToIntBits(eps)}, 1, 1, BLOCK, 1, BLOCK * 4);

            // 6. fused SwiGLU MLP.
            gemvQ8_0Split(xn2Dev, ffnGateWPtr, gateBuf, dModel, dff);
            gemvQ8_0Split(xn2Dev, ffnUpWPtr, upBuf, dModel, dff);
            launchRaw(fnSiluMul, new long[]{gateBuf, upBuf, hBuf}, new int[]{dff},
                    (dff + BLOCK - 1) / BLOCK, 1, BLOCK, 1, 0);
            gemvQ8_0Split(hBuf, ffnDownWPtr, yDev, dff, dModel);
            // mixerDev is free after step 5; reuse it as the final residual output
            // so the add never aliases its inputs (bit-exact elementwise c=a+b).
            launchRaw(fnAdd, new long[]{residualDev, yDev, mixerDev}, new int[]{dModel},
                    (dModel + BLOCK - 1) / BLOCK, 1, BLOCK, 1, 0);

            syncDevice();
            return downloadFloats(mixerDev, dModel);
        } catch (RuntimeException | Error t) {
            syncBeforeCleanup(t);
            throw t;
        } finally {
            // convKernelPtr/ssmNormPtr/attnNormPtr/postNormPtr/aLogPtr/dtBiasPtr are
            // stable weight arrays owned by the device cache (uploadStableFloats);
            // they are reclaimed on cache eviction/close, not per call.
            if (xDev != 0) freeDevicePtr(xDev, (long) x.length * 4L);
            if (xnDev != 0) freeDevicePtr(xnDev, (long) dModel * 4L);
            if (xn2Dev != 0) freeDevicePtr(xn2Dev, (long) dModel * 4L);
            if (residualDev != 0) freeDevicePtr(residualDev, (long) dModel * 4L);
            if (yDev != 0) freeDevicePtr(yDev, (long) dModel * 4L);
            if (qkvDev != 0) freeDevicePtr(qkvDev, (long) convDim * 4L);
            if (zDev != 0) freeDevicePtr(zDev, (long) valueDim * 4L);
            if (aDev != 0) freeDevicePtr(aDev, (long) numVHeads * 4L);
            if (bDev != 0) freeDevicePtr(bDev, (long) numVHeads * 4L);
            if (convDev != 0) freeDevicePtr(convDev, (long) convDim * 4L);
            if (qDev != 0) freeDevicePtr(qDev, (long) numVHeads * headKDim * 4L);
            if (kDev != 0) freeDevicePtr(kDev, (long) numVHeads * headKDim * 4L);
            if (vDev != 0) freeDevicePtr(vDev, (long) valueDim * 4L);
            if (coreDev != 0) freeDevicePtr(coreDev, (long) valueDim * 4L);
            if (mixerDev != 0) freeDevicePtr(mixerDev, (long) dModel * 4L);
            if (gDev != 0) freeDevicePtr(gDev, (long) numVHeads * 4L);
            if (betaDev != 0) freeDevicePtr(betaDev, (long) numVHeads * 4L);
            if (gateBuf != 0) freeDevicePtr(gateBuf, (long) dff * 4L);
            if (upBuf != 0) freeDevicePtr(upBuf, (long) dff * 4L);
            if (hBuf != 0) freeDevicePtr(hBuf, (long) dff * 4L);
            release(qkvUpload);
            release(gateUpload);
            release(alphaUpload);
            release(betaUpload);
            release(outUpload);
            release(ffnGateUpload);
            release(ffnUpUpload);
            release(ffnDownUpload);
        }
    }

    /** Numerically stable softplus (double), matching HybridTransformer exactly. */
    private static double softplus(double x) {
        if (x > 20.0) {
            return x;
        }
        if (x < -20.0) {
            return Math.exp(x);
        }
        return Math.log1p(Math.exp(x));
    }

    /** Logistic sigmoid (double), matching HybridTransformer exactly. */
    private static double sigmoid(double x) {
        return 1.0 / (1.0 + Math.exp(-x));
    }

    @Override
    public void releaseResidentBuffer(float[] buffer) {
        if (buffer == null) return;
        synchronized (residentLock) {
            ResidentBuffer rb = residentBuffers.remove(buffer);
            if (rb != null) {
                residentTracked.remove(rb.ptr);
                freeDevice(rb.ptr, rb.bytes);
            }
        }
    }

    @Override
    public void clearResidentBuffers() {
        synchronized (residentLock) {
            expungeResidentBuffers();
            HashSet<Long> freedResident = new HashSet<>();
            for (ResidentBuffer rb : residentBuffers.values()) {
                if (freedResident.add(rb.ptr)) {
                    freeDeviceNow(rb.ptr, rb.bytes);
                }
            }
            for (ResidentBuffer rb : residentTracked.values()) {
                if (freedResident.add(rb.ptr)) {
                    freeDeviceNow(rb.ptr, rb.bytes);
                }
            }
            residentBuffers.clear();
            residentTracked.clear();
        }
        // Resident reclamation must actually return memory to the device, so the
        // scratch pool is flushed with it rather than holding recycled buffers.
        flushScratchPool();
    }

    /**
     * Compact GQA attention over a token-major KV cache ([kvLen][kvHeads][headDim])
     * with token-major Q/O ([seq][heads][headDim]). Used by the hybrid GPU path to
     * avoid materialising per-head replicated K/V and O(seq^2) score tensors.
     */
    @Override
    public float[] attentionHybrid(float[] q, float[] cacheK, float[] cacheV,
                                   int seq, int heads, int kvHeads, int headDim,
                                   int kvLen, int pos0, float scale) {
        ensureReady();
        if (seq <= 0 || heads <= 0 || kvHeads <= 0 || headDim <= 0 || headDim > 256
                || heads % kvHeads != 0 || kvLen < pos0 + seq) {
            throw new IllegalArgumentException("Invalid hybrid attention shape: seq=" + seq
                    + " heads=" + heads + " kvHeads=" + kvHeads + " headDim=" + headDim
                    + " kvLen=" + kvLen + " pos0=" + pos0);
        }
        int cacheCount = Math.multiplyExact(Math.multiplyExact(kvLen, kvHeads), headDim);
        if (cacheK.length < cacheCount || cacheV.length < cacheCount) {
            throw new IllegalArgumentException("KV cache too small for attention");
        }
        int outCount = Math.multiplyExact(Math.multiplyExact(seq, heads), headDim);
        int cachePrefix = Math.multiplyExact(Math.multiplyExact(kvLen, kvHeads), headDim);
        long qp = 0, op = 0;
        long kp = residentKvPtr(cacheK, cachePrefix);
        long vp = residentKvPtr(cacheV, cachePrefix);
        try {
            qp = uploadRawFloats(q, outCount);
            op = allocDevice((long) outCount * 4L);
            int shared = (int) (((long) 8 * headDim + (long) headDim * 17) * 4L);
            launchRaw(fnHybridAttention, new long[]{qp, kp, vp, op},
                    new int[]{seq, heads, kvHeads, headDim, kvLen, pos0,
                            Float.floatToIntBits(scale)},
                    (seq + 7) / 8, heads, BLOCK, 1, shared);
            syncDevice();
            return downloadFloats(op, outCount);
        } finally {
            if (qp != 0) freeDevicePtr(qp, (long) outCount * 4L);
            if (op != 0) freeDevicePtr(op, (long) outCount * 4L);
        }
    }

    // ------------------------------------------------------ device KV capability

    @Override
    public boolean deviceKvAvailable() {
        return available && !closed;
    }

    @Override
    public DeviceKvBuffer allocateDeviceKv(long bytes) {
        if (bytes <= 0) {
            throw new IllegalArgumentException("Device KV buffer size must be positive: " + bytes);
        }
        long elements = (bytes + 3L) / 4L;
        if (elements > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("Device KV buffer too large: " + bytes);
        }
        long ptr = allocDevice(bytes);
        CudaDeviceKvBuffer buf = new CudaDeviceKvBuffer(ptr, bytes, (int) elements);
        synchronized (deviceKvLock) {
            activeDeviceKv.put(ptr, buf);
        }
        deviceKvAllocations.increment();
        return buf;
    }

    private CudaDeviceKvBuffer requireKv(DeviceKvBuffer buffer, String role) {
        if (!(buffer instanceof CudaDeviceKvBuffer kv)) {
            throw new IllegalArgumentException(role + " is not a buffer of this CUDA backend");
        }
        if (kv.freed) {
            throw new IllegalStateException(role + " device KV buffer has been freed");
        }
        return kv;
    }

    @Override
    public void uploadDeviceKv(DeviceKvBuffer target, int elementOffset,
                               float[] source, int sourceOffset, int count) {
        CudaDeviceKvBuffer kv = requireKv(target, "target");
        if (source == null || count < 0 || elementOffset < 0 || sourceOffset < 0
                || sourceOffset + count > source.length
                || elementOffset + count > kv.elementCapacity) {
            throw new IllegalArgumentException("Invalid device KV upload range: offset="
                    + elementOffset + " count=" + count + " capacity=" + kv.elementCapacity);
        }
        if (count == 0) {
            return;
        }
        long devicePtr = kv.ptr + (long) elementOffset * 4L;
        uploadFloatRange(source, sourceOffset, count, devicePtr);
        deviceKvUploads.increment();
        deviceKvUploadBytes.add((long) count * 4L);
    }

    @Override
    public void copyDeviceKv(DeviceKvBuffer source, int sourceElementOffset,
                             DeviceKvBuffer target, int targetElementOffset, int count) {
        CudaDeviceKvBuffer src = requireKv(source, "source");
        CudaDeviceKvBuffer dst = requireKv(target, "target");
        if (count < 0 || sourceElementOffset < 0 || targetElementOffset < 0
                || sourceElementOffset + count > src.elementCapacity
                || targetElementOffset + count > dst.elementCapacity) {
            throw new IllegalArgumentException("Invalid device KV copy range: count=" + count
                    + " srcCap=" + src.elementCapacity + " dstCap=" + dst.elementCapacity);
        }
        if (count == 0) {
            return;
        }
        long bytes = (long) count * 4L;
        copyDevice(dst.ptr + (long) targetElementOffset * 4L,
                src.ptr + (long) sourceElementOffset * 4L, bytes);
        deviceKvCopies.increment();
        deviceKvCopyBytes.add(bytes);
    }

    @Override
    public void freeDeviceKv(DeviceKvBuffer buffer) {
        if (buffer == null) {
            return;
        }
        if (!(buffer instanceof CudaDeviceKvBuffer kv)) {
            throw new IllegalArgumentException("buffer is not a device KV buffer of this CUDA backend");
        }
        synchronized (deviceKvLock) {
            if (kv.freed) {
                return;
            }
            kv.freed = true;
            activeDeviceKv.remove(kv.ptr, kv);
        }
        freeDevice(kv.ptr, kv.bytes);
        deviceKvFrees.increment();
    }

    @Override
    public float[] attentionDeviceKv(DeviceKvBuffer keys, DeviceKvBuffer values, float[] q,
                                     int seq, int heads, int kvHeads, int headDim,
                                     int kvLen, int pos0, float scale) {
        CudaDeviceKvBuffer k = requireKv(keys, "key");
        CudaDeviceKvBuffer v = requireKv(values, "value");
        long required = (long) Math.max(0, kvLen) * kvHeads * headDim;
        if (required > k.elementCapacity || required > v.elementCapacity) {
            throw new IllegalArgumentException("Device KV buffer too small for attention: required "
                    + required + " elements, keyCap=" + k.elementCapacity
                    + ", valueCap=" + v.elementCapacity);
        }
        return hybridAttentionDevice(q, k.ptr, v.ptr, fnHybridAttention, null, seq, heads,
                kvHeads, headDim, kvLen, pos0, scale);
    }

    @Override
    public float[] attentionDeviceKvIndexed(DeviceKvBuffer keys, DeviceKvBuffer values,
                                            int[] indices, float[] q, int seq, int heads,
                                            int kvHeads, int headDim, int kvLen, int pos0,
                                            float scale) {
        CudaDeviceKvBuffer k = requireKv(keys, "key");
        CudaDeviceKvBuffer v = requireKv(values, "value");
        if (indices == null || indices.length < kvLen || kvLen <= 0) {
            throw new IllegalArgumentException("Invalid indexed KV attention selection");
        }
        int maxCell = -1;
        for (int i = 0; i < kvLen; i++) {
            int cell = indices[i];
            if (cell < 0) {
                throw new IllegalArgumentException("Negative KV cell index at slot " + i);
            }
            if (cell > maxCell) {
                maxCell = cell;
            }
        }
        long required = (long) (maxCell + 1) * kvHeads * headDim;
        if (required > k.elementCapacity || required > v.elementCapacity) {
            throw new IllegalArgumentException("Device KV buffer too small for indexed attention: "
                    + "required " + required + " elements, keyCap=" + k.elementCapacity
                    + ", valueCap=" + v.elementCapacity);
        }
        if (fnHybridAttentionIndexed == 0L) {
            throw new IllegalStateException("hybrid_attention_indexed kernel unavailable");
        }
        return hybridAttentionDevice(q, k.ptr, v.ptr, fnHybridAttentionIndexed, indices, seq,
                heads, kvHeads, headDim, kvLen, pos0, scale);
    }

    @Override
    public boolean supportsIndexedDeviceKv() {
        return available && !closed;
    }

    private float[] hybridAttentionDevice(float[] q, long kp, long vp, long kernel,
                                          int[] indices, int seq, int heads, int kvHeads,
                                          int headDim, int kvLen, int pos0, float scale) {
        ensureReady();
        boolean indexed = indices != null;
        if (seq <= 0 || heads <= 0 || kvHeads <= 0 || headDim <= 0 || headDim > 256
                || heads % kvHeads != 0 || kvLen <= 0
                || (!indexed && kvLen < pos0 + seq) || pos0 < 0) {
            throw new IllegalArgumentException("Invalid device KV attention shape: seq=" + seq
                    + " heads=" + heads + " kvHeads=" + kvHeads + " headDim=" + headDim
                    + " kvLen=" + kvLen + " pos0=" + pos0 + " indexed=" + indexed);
        }
        int outCount = Math.multiplyExact(Math.multiplyExact(seq, heads), headDim);
        if (q == null || q.length < outCount) {
            throw new IllegalArgumentException("Device KV attention query too small");
        }
        long qp = 0, op = 0, ip = 0;
        try {
            qp = uploadRawFloats(q, outCount);
            if (indices != null) {
                ip = uploadRawInts(indices);
            }
            op = allocDevice((long) outCount * 4L);
            long fn;
            long[] args;
            if (indices != null) {
                fn = kernel;
                args = new long[]{qp, kp, vp, ip, op};
            } else {
                fn = fnHybridAttention;
                args = new long[]{qp, kp, vp, op};
            }
            int shared = (int) (((long) 8 * headDim + (long) headDim * 17) * 4L);
            launchRaw(fn, args,
                    new int[]{seq, heads, kvHeads, headDim, kvLen, pos0,
                            Float.floatToIntBits(scale)},
                    (seq + 7) / 8, heads, BLOCK, 1, shared);
            syncDevice();
            return downloadFloats(op, outCount);
        } finally {
            if (qp != 0) freeDevicePtr(qp, (long) outCount * 4L);
            if (op != 0) freeDevicePtr(op, (long) outCount * 4L);
            if (ip != 0) freeDevicePtr(ip, (long) indices.length * 4L);
        }
    }

    public long deviceKvActiveBuffers() {
        synchronized (deviceKvLock) {
            return activeDeviceKv.size();
        }
    }

    public long deviceKvActiveBytes() {
        synchronized (deviceKvLock) {
            long total = 0;
            for (CudaDeviceKvBuffer kv : activeDeviceKv.values()) {
                total += kv.bytes;
            }
            return total;
        }
    }

    @Override
    public FloatTensor rowNorm(FloatTensor x, float[] weight, float[] bias,
                               boolean layerNorm, float eps) {
        if (!available) {
            return cpuFallback.rowNorm(x, weight, bias, layerNorm, eps);
        }
        int rows = (int) x.shape()[0];
        int dim = (int) x.shape()[1];
        ensureReady();
        long xp = 0, wp = 0, bp = 0, yp = 0;
        try {
            xp = uploadRawFloats(x.data());
            wp = weight == null ? 0L : uploadRawFloats(weight);
            bp = bias == null ? 0L : uploadRawFloats(bias);
            yp = allocDevice((long) rows * dim * 4L);
            launchRaw(fnRowNorm, new long[]{xp, wp, bp, yp},
                    new int[]{rows, dim, Float.floatToIntBits(eps), layerNorm ? 1 : 0},
                    rows, 1, BLOCK, 1, 0);
            syncDevice();
            float[] out = downloadFloats(yp, rows * dim);
            return FloatTensor.of(out, rows, dim);
        } finally {
            if (xp != 0) freeDevicePtr(xp, (long) x.data().length * 4L);
            if (wp != 0) freeDevicePtr(wp, (long) weight.length * 4L);
            if (bp != 0) freeDevicePtr(bp, (long) bias.length * 4L);
            if (yp != 0) freeDevicePtr(yp, (long) rows * dim * 4L);
        }
    }

    @Override
    public float[] gatedActivation(float[] gate, float[] up, int mode) {
        if (!available) {
            return cpuFallback.gatedActivation(gate, up, mode);
        }
        ensureReady();
        int n = gate.length;
        long gp = 0, upPtr = 0, yp = 0;
        try {
            gp = uploadRawFloats(gate);
            upPtr = uploadRawFloats(up);
            yp = allocDevice((long) n * 4L);
            launchRaw(fnGatedActivation, new long[]{gp, upPtr, yp}, new int[]{n, mode},
                    (n + BLOCK - 1) / BLOCK, 1, BLOCK, 1, 0);
            syncDevice();
            return downloadFloats(yp, n);
        } finally {
            if (gp != 0) freeDevicePtr(gp, (long) n * 4L);
            if (upPtr != 0) freeDevicePtr(upPtr, (long) n * 4L);
            if (yp != 0) freeDevicePtr(yp, (long) n * 4L);
        }
    }

    @Override
    public float[] inplaceActivation(float[] x, int mode) {
        if (!available) {
            return cpuFallback.inplaceActivation(x, mode);
        }
        ensureReady();
        int n = x.length;
        long xp = 0;
        try {
            xp = uploadRawFloats(x);
            launchRaw(fnInplaceActivation, new long[]{xp}, new int[]{n, mode},
                    (n + BLOCK - 1) / BLOCK, 1, BLOCK, 1, 0);
            syncDevice();
            return downloadFloats(xp, n);
        } finally {
            if (xp != 0) freeDevicePtr(xp, (long) n * 4L);
        }
    }

    @Override
    public FloatTensor rmsNorm(FloatTensor x, float[] weight, float eps) {
        if (!available) {
            return cpuFallback.rmsNorm(x, weight, eps);
        }
        int rows = (int) x.shape()[0];
        int dim = (int) x.shape()[1];
        DeviceTensor dx = null;
        DeviceTensor dw = null;
        DeviceTensor dy = null;
        try {
            dx = upload(x.data());
            dw = upload(weight);
            long outBytes = (long) rows * dim * 4;
            dy = new DeviceTensor(allocDevice(outBytes), outBytes);
            launch(fnRmsnorm, new long[]{dx.ptr, dw.ptr, dy.ptr}, new int[]{dim, Float.floatToIntBits(eps)},
                    rows, 1, BLOCK, 1, BLOCK * 4);
            return new FloatTensor(x.shape(), download(dy));
        } finally {
            release(dx);
            release(dw);
            release(dy);
        }
    }

    @Override
    public FloatTensor softmaxRows(FloatTensor x) {
        if (!available) {
            return cpuFallback.softmaxRows(x);
        }
        int rows = (int) x.shape()[0];
        int cols = (int) x.shape()[1];
        DeviceTensor dx = null;
        DeviceTensor dy = null;
        try {
            dx = upload(x.data());
            long outBytes = (long) rows * cols * 4;
            dy = new DeviceTensor(allocDevice(outBytes), outBytes);
            launch(fnSoftmaxMasked, new long[]{dx.ptr, dy.ptr}, new int[]{rows, cols, cols - 1, rows, cols},
                    rows, 1, BLOCK, 1, BLOCK * 4);
            return new FloatTensor(x.shape(), download(dy));
        } finally {
            release(dx);
            release(dy);
        }
    }

    @Override
    public FloatTensor silu(FloatTensor x) {
        if (!available) {
            return cpuFallback.silu(x);
        }
        int n = (int) x.size();
        DeviceTensor dx = null;
        DeviceTensor dy = null;
        try {
            dx = upload(x.data());
            long outBytes = (long) n * 4;
            dy = new DeviceTensor(allocDevice(outBytes), outBytes);
            launch(fnSiluMul, new long[]{dx.ptr, dx.ptr, dy.ptr}, new int[]{n},
                    (n + BLOCK - 1) / BLOCK, 1, BLOCK, 1);
            return new FloatTensor(x.shape(), download(dy));
        } finally {
            release(dx);
            release(dy);
        }
    }

    @Override
    public FloatTensor siluMul(FloatTensor gate, FloatTensor up) {
        if (!available) {
            return cpuFallback.siluMul(gate, up);
        }
        int n = (int) gate.size();
        DeviceTensor dg = null;
        DeviceTensor du = null;
        DeviceTensor dy = null;
        try {
            dg = upload(gate.data());
            du = upload(up.data());
            long outBytes = (long) n * 4;
            dy = new DeviceTensor(allocDevice(outBytes), outBytes);
            launch(fnSiluMul, new long[]{dg.ptr, du.ptr, dy.ptr}, new int[]{n},
                    (n + BLOCK - 1) / BLOCK, 1, BLOCK, 1);
            return new FloatTensor(gate.shape(), download(dy));
        } finally {
            release(dg);
            release(du);
            release(dy);
        }
    }

    @Override
    public FloatTensor add(FloatTensor a, FloatTensor b) {
        if (!available) {
            return cpuFallback.add(a, b);
        }
        int n = (int) a.size();
        DeviceTensor da = null;
        DeviceTensor db = null;
        DeviceTensor dc = null;
        try {
            da = upload(a.data());
            db = upload(b.data());
            long outBytes = (long) n * 4;
            dc = new DeviceTensor(allocDevice(outBytes), outBytes);
            launch(fnAdd, new long[]{da.ptr, db.ptr, dc.ptr}, new int[]{n},
                    (n + BLOCK - 1) / BLOCK, 1, BLOCK, 1);
            return new FloatTensor(a.shape(), download(dc));
        } finally {
            release(da);
            release(db);
            release(dc);
        }
    }

    @Override
    public FloatTensor mul(FloatTensor a, FloatTensor b) {
        if (!available) {
            return cpuFallback.mul(a, b);
        }
        int n = (int) a.size();
        DeviceTensor da = null;
        DeviceTensor db = null;
        DeviceTensor dc = null;
        try {
            da = upload(a.data());
            db = upload(b.data());
            long outBytes = (long) n * 4;
            dc = new DeviceTensor(allocDevice(outBytes), outBytes);
            launch(fnMul, new long[]{da.ptr, db.ptr, dc.ptr}, new int[]{n},
                    (n + BLOCK - 1) / BLOCK, 1, BLOCK, 1);
            return new FloatTensor(a.shape(), download(dc));
        } finally {
            release(da);
            release(db);
            release(dc);
        }
    }

    @Override
    public FloatTensor attention(FloatTensor q, FloatTensor k, FloatTensor v, float scale, int startPos) {
        if (!available) {
            return cpuFallback.attention(q, k, v, scale, startPos);
        }
        int heads = (int) q.shape()[0];
        int seqLen = (int) q.shape()[1];
        int kvSeqLen = (int) k.shape()[1];
        int headDim = (int) q.shape()[2];

        FloatTensor scores = matmulT(q, k); // [heads*seqLen, heads*kvSeqLen]
        scaleInPlace(scores, scale);
        FloatTensor probs = maskedSoftmax(scores, startPos, seqLen, kvSeqLen);
        float[] vFlat = v.data();
        FloatTensor vMatrix = new FloatTensor(new long[]{(long) heads * kvSeqLen, headDim}, vFlat);
        FloatTensor out = matmul(probs, vMatrix); // [heads*seqLen, headDim]
        return new FloatTensor(new long[]{heads, seqLen, headDim}, out.data());
    }

    private void scaleInPlace(FloatTensor tensor, float scalar) {
        int n = (int) tensor.size();
        DeviceTensor d = null;
        try {
            d = upload(tensor.data());
            launch(fnScaleInplace, new long[]{d.ptr}, new int[]{Float.floatToIntBits(scalar), n},
                    (n + BLOCK - 1) / BLOCK, 1, BLOCK, 1);
            float[] scaled = download(d);
            System.arraycopy(scaled, 0, tensor.data(), 0, n);
        } finally {
            release(d);
        }
    }

    private FloatTensor matmulT(FloatTensor a, FloatTensor b) {
        int m = (int) (a.shape()[0] * a.shape()[1]);
        int k = (int) a.shape()[2];
        int n = (int) (b.shape()[0] * b.shape()[1]);
        DeviceTensor da = null;
        DeviceTensor db = null;
        DeviceTensor dc = null;
        try {
            da = upload(a.data());
            db = upload(b.data());
            long outBytes = (long) m * n * 4;
            dc = new DeviceTensor(allocDevice(outBytes), outBytes);
            launch(fnMatmulT, new long[]{da.ptr, db.ptr, dc.ptr}, new int[]{m, n, k},
                    (n + TILE - 1) / TILE, (m + TILE - 1) / TILE, TILE, TILE);
            return new FloatTensor(new long[]{m, n}, download(dc));
        } finally {
            release(da);
            release(db);
            release(dc);
        }
    }

    private FloatTensor maskedSoftmax(FloatTensor scores, int startPos, int seqLen, int kvSeqLen) {
        int rows = (int) scores.shape()[0];
        int cols = (int) scores.shape()[1];
        DeviceTensor dx = null;
        DeviceTensor dy = null;
        try {
            dx = upload(scores.data());
            long outBytes = (long) rows * cols * 4;
            dy = new DeviceTensor(allocDevice(outBytes), outBytes);
            launch(fnSoftmaxMasked, new long[]{dx.ptr, dy.ptr},
                    new int[]{rows, cols, startPos, seqLen, kvSeqLen},
                    rows, 1, BLOCK, 1, BLOCK * 4);
            return new FloatTensor(scores.shape(), download(dy));
        } finally {
            release(dx);
            release(dy);
        }
    }

    // ---- optional hybrid operation kernels (HybridKernels) ----

    @Override
    public boolean hybridCudaAvailable() {
        return available && !closed;
    }

    @Override
    public float[] deltaRuleBatch(float[] q, float[] k, float[] v, float[] g, float[] beta,
                                  int L, int H, int Dk, int Dv, float[] state, boolean l2norm) {
        ensureReady();
        int stateLen = H * Dk * Dv;
        if (state == null) state = new float[stateLen];
        long qp = 0, kp = 0, vp = 0, gp = 0, bp = 0, op = 0;
        long sp = residentStatePtr(state);
        try {
            qp = uploadRawFloats(q);
            kp = uploadRawFloats(k);
            vp = uploadRawFloats(v);
            gp = uploadRawFloats(g);
            bp = uploadRawFloats(beta);
            long outBytes = (long) L * H * Dv * 4L;
            op = allocDevice(outBytes);
            int block = Math.min(256, Math.max(32, ((Dv + 31) / 32) * 32));
            launchRaw(fnDeltaRuleBatch, new long[]{qp, kp, vp, gp, bp, sp, op},
                    new int[]{L, H, Dk, Dv, l2norm ? 1 : 0}, H, 1, block, 1, 0);
            syncDevice();
            return downloadFloats(op, L * H * Dv);
        } finally {
            if (qp != 0) freeDevicePtr(qp, (long) q.length * 4);
            if (kp != 0) freeDevicePtr(kp, (long) k.length * 4);
            if (vp != 0) freeDevicePtr(vp, (long) v.length * 4);
            if (gp != 0) freeDevicePtr(gp, (long) g.length * 4);
            if (bp != 0) freeDevicePtr(bp, (long) beta.length * 4);
            if (op != 0) freeDevicePtr(op, (long) L * H * Dv * 4);
        }
    }

    @Override
    public float[] causalConv1dBatch(float[] x, int seq, int channels, float[] kernel, int K,
                                     float[] state, boolean silu) {
        ensureReady();
        int stateLen = (K - 1) * channels;
        if (state == null) state = new float[Math.max(0, stateLen)];
        long xp = 0, kp = 0, op = 0;
        long sp = stateLen > 0 ? residentStatePtr(state) : 0L;
        try {
            xp = uploadRawFloats(x);
            kp = uploadRawFloats(kernel);
            long outBytes = (long) seq * channels * 4L;
            op = allocDevice(outBytes);
            int grid = (channels + BLOCK - 1) / BLOCK;
            launchRaw(fnConv1dBatch, new long[]{xp, sp, kp, op},
                    new int[]{seq, channels, K, silu ? 1 : 0}, grid, 1, BLOCK, 1, 0);
            syncDevice();
            return downloadFloats(op, seq * channels);
        } finally {
            if (xp != 0) freeDevicePtr(xp, (long) x.length * 4);
            if (kp != 0) freeDevicePtr(kp, (long) kernel.length * 4);
            if (op != 0) freeDevicePtr(op, (long) seq * channels * 4);
        }
    }

    @Override
    public void gatedRmsNormSilu(float[] core, float[] z, float[] weight,
                                 int rows, int dim, float eps) {
        ensureReady();
        long cp = 0, zp = 0, wp = 0;
        try {
            cp = uploadRawFloats(core);
            zp = uploadRawFloats(z);
            wp = uploadRawFloats(weight);
            int block = Math.min(256, Math.max(32, ((dim + 31) / 32) * 32));
            launchRaw(fnRmsnormGatedSilu, new long[]{cp, zp, wp},
                    new int[]{rows, dim, Float.floatToIntBits(eps)},
                    rows, 1, block, 1, 0);
            syncDevice();
            float[] out = downloadFloats(cp, core.length);
            System.arraycopy(out, 0, core, 0, core.length);
        } finally {
            if (cp != 0) freeDevicePtr(cp, (long) core.length * 4);
            if (zp != 0) freeDevicePtr(zp, (long) z.length * 4);
            if (wp != 0) freeDevicePtr(wp, (long) weight.length * 4);
        }
    }

    @Override
    public void gatedRmsNormSigmoid(float[] core, float[] z, float[] weight,
                                    int rows, int dim, float eps) {
        ensureReady();
        long cp = 0, zp = 0, wp = 0;
        try {
            cp = uploadRawFloats(core);
            zp = uploadRawFloats(z);
            wp = uploadRawFloats(weight);
            int block = Math.min(256, Math.max(32, ((dim + 31) / 32) * 32));
            launchRaw(fnRmsnormGatedSigmoid, new long[]{cp, zp, wp},
                    new int[]{rows, dim, Float.floatToIntBits(eps)},
                    rows, 1, block, 1, 0);
            syncDevice();
            float[] out = downloadFloats(cp, core.length);
            System.arraycopy(out, 0, core, 0, core.length);
        } finally {
            if (cp != 0) freeDevicePtr(cp, (long) core.length * 4);
            if (zp != 0) freeDevicePtr(zp, (long) z.length * 4);
            if (wp != 0) freeDevicePtr(wp, (long) weight.length * 4);
        }
    }

    @Override
    public void partialRopeHalf(float[] x, int seq, int nHeads, int headDim, int rotDim,
                                float theta, int startPos) {
        ensureReady();
        long xp = 0;
        try {
            xp = uploadRawFloats(x);
            long total = (long) seq * nHeads * (rotDim / 2);
            int grid = (int) ((total + BLOCK - 1) / BLOCK);
            launchRaw(fnRopeHalfBatch, new long[]{xp},
                    new int[]{seq, nHeads, headDim, rotDim, startPos,
                            Float.floatToIntBits(theta)},
                    grid, 1, BLOCK, 1, 0);
            syncDevice();
            float[] out = downloadFloats(xp, x.length);
            System.arraycopy(out, 0, x, 0, x.length);
        } finally {
            if (xp != 0) freeDevicePtr(xp, (long) x.length * 4);
        }
    }

    @Override
    public void sigmoidMul(float[] x, float[] gate, int n) {
        ensureReady();
        long xp = 0, gp = 0;
        try {
            xp = uploadRawFloats(x);
            gp = uploadRawFloats(gate);
            launchRaw(fnSigmoidMul, new long[]{xp, gp}, new int[]{n},
                    (n + BLOCK - 1) / BLOCK, 1, BLOCK, 1, 0);
            syncDevice();
            float[] out = downloadFloats(xp, n);
            System.arraycopy(out, 0, x, 0, n);
        } finally {
            if (xp != 0) freeDevicePtr(xp, (long) x.length * 4);
            if (gp != 0) freeDevicePtr(gp, (long) gate.length * 4);
        }
    }

    @Override
    public float[] swiGlu(float[] gate, float[] up) {
        ensureReady();
        int n = gate.length;
        long gp = 0, upPtr = 0, op = 0;
        try {
            gp = uploadRawFloats(gate);
            upPtr = uploadRawFloats(up);
            op = allocDevice((long) n * 4L);
            launchRaw(fnSiluMul, new long[]{gp, upPtr, op}, new int[]{n},
                    (n + BLOCK - 1) / BLOCK, 1, BLOCK, 1, 0);
            syncDevice();
            return downloadFloats(op, n);
        } finally {
            if (gp != 0) freeDevicePtr(gp, (long) n * 4);
            if (upPtr != 0) freeDevicePtr(upPtr, (long) n * 4);
            if (op != 0) freeDevicePtr(op, (long) n * 4);
        }
    }

    @Override
    public boolean mlaCudaAvailable() {
        return available && !closed;
    }

    private long uploadMlaWeight(float[] data) {
        synchronized (mlaWeightCache) {
            Long ptr = mlaWeightCache.get(data);
            if (ptr != null) return ptr;
            long allocated = uploadRawFloats(data);
            try {
                mlaWeightCache.put(data, allocated);
                mlaWeightCachedBytes += (long) data.length * 4L;
            } catch (Throwable t) {
                IllegalStateException failure = new IllegalStateException(
                        "MLA weight cache insertion failed: " + t.getMessage(), t);
                freeDeviceWithSuppressed(allocated, (long) data.length * 4L, failure);
                throw failure;
            }
            return allocated;
        }
    }

    @Override
    public float[] mlaDecode(float[] qNope, float[] qPe, float[] kvC, float[] kPe,
                             float[] wkB, float[] wvB, int nHead, int nopeDim, int ropeDim,
                             int kvLora, int vDim, int seq, float scale) {
        ensureReady();
        long qnp = 0, qpp = 0, kvp = 0, kpp = 0, sp = 0, op = 0;
        try {
            qnp = uploadRawFloats(qNope);
            qpp = uploadRawFloats(qPe);
            kvp = uploadRawFloats(kvC);
            kpp = uploadRawFloats(kPe);
            long wkp = uploadMlaWeight(wkB);
            long wvp = uploadMlaWeight(wvB);
            sp = allocDevice((long) seq * 4L);
            op = allocDevice((long) nHead * vDim * 4L);
            int shared = (kvLora + 32) * 4;
            launchRaw(fnMlaDecode, new long[]{qnp, qpp, kvp, kpp, wkp, wvp, sp, op},
                    new int[]{nopeDim, ropeDim, kvLora, vDim, seq, Float.floatToIntBits(scale)},
                    nHead, 1, BLOCK, 1, shared);
            syncDevice();
            return downloadFloats(op, nHead * vDim);
        } catch (RuntimeException | Error t) {
            syncBeforeCleanup(t);
            throw t;
        } finally {
            if (qnp != 0) freeDevicePtr(qnp, (long) qNope.length * 4);
            if (qpp != 0) freeDevicePtr(qpp, (long) qPe.length * 4);
            if (kvp != 0) freeDevicePtr(kvp, (long) kvC.length * 4);
            if (kpp != 0) freeDevicePtr(kpp, (long) kPe.length * 4);
            if (sp != 0) freeDevicePtr(sp, (long) seq * 4);
            if (op != 0) freeDevicePtr(op, (long) nHead * vDim * 4);
        }
    }

    public boolean isClosed() {
        return closed;
    }

    /** Whether modules are initialized and the shared context is bound-ready. */
    public boolean isReady() {
        return modulesReady && context != 0L && !closed;
    }

    /** True iff this thread currently has this backend's shared CUDA context bound. */
    public boolean isContextCurrentOnCallingThread() {
        long ctx = context;
        if (ctx == 0L) {
            return false;
        }
        try (Arena local = Arena.ofConfined()) {
            return CudaDriver.cuCtxGetCurrent(local) == ctx;
        } catch (Throwable t) {
            return false;
        }
    }

    @Override
    public synchronized void close() {
        if (closed) {
            return;
        }
        closed = true;
        modulesReady = false;
        long ctx = context;
        if (ctx == 0) {
            module = 0;
            quantModule = 0;
            fusedModule = 0;
            hybridModule = 0;
            prefillModule = 0;
            sm120Module = 0;
            sm120ModuleAvailable = false;
            fnSm120GemvQ8_0SplitExact = 0L;
                fnSm120GemvQ8_0BatchExactSplit = 0L;
            if (arena != null) {
                arena.close();
                arena = null;
            }
            kernelPlan.invalidate();
            return;
        }
        // The shared CUDA context owns every device allocation made for this
        // model (weights, KV/scratch tensors). Bind it on the unload thread before
        // releasing this backend's buffers/modules; the shared context itself is
        // kept alive for other models and future reloads.
        try {
            bindContext();
        } catch (Throwable t) {
            LOG.warning(() -> "CUDA context bind during close failed: " + t.getMessage());
        }
        synchronized (graphLock) {
            for (Long exec : new java.util.ArrayList<>(graphExecs)) {
                try { CudaDriver.cuGraphExecDestroy(exec); } catch (Throwable ignored) {}
            }
            graphExecs.clear();
            if (graphStream != 0L) {
                try { CudaDriver.cuStreamDestroy(graphStream); } catch (Throwable ignored) {}
                graphStream = 0L;
            }
            for (int i = 0; i < GRAPH_PARAM_SLOTS; i++) {
                if (graphParamEvents[i] != 0L) {
                    try { CudaDriver.cuEventDestroy(graphParamEvents[i]); } catch (Throwable ignored) {}
                    graphParamEvents[i] = 0L;
                }
            }
            graphParamSlot = 0;
            if (graphParamsHost != 0L) {
                try { CudaDriver.cuMemHostFree(graphParamsHost); } catch (Throwable ignored) {}
                graphParamsHost = 0L;
            }
            launchStreamOverride.remove();
            graphCaptureActive = false;
        }
        // Explicitly free every cached device allocation. The original per-model
        // design relied on cuCtxDestroy to reclaim the whole address space; with
        // the shared (still-alive) context these caches must be freed explicitly
        // so unloading a model returns its weights to the device.
        synchronized (deviceKvLock) {
            for (CudaDeviceKvBuffer kv : activeDeviceKv.values()) {
                if (!kv.freed) {
                    kv.freed = true;
                    freeDeviceNow(kv.ptr, kv.bytes);
                }
            }
            activeDeviceKv.clear();
        }
        clearDeviceCache();
        synchronized (quantWeightCache) {
            for (CachedWeight cw : quantWeightCache.values()) {
                if (cw.activeUses > 0) {
                    LOG.warning("Closing CUDA backend with active weight lease: ptr=" + cw.ptr);
                }
                freeDeviceNow(cw.ptr, cw.bytes);
            }
            quantWeightCache.clear();
            cachedWeightByPtr.clear();
            quantWeightCacheBytes = 0L;
            quantWeightCacheReclaimableBytes = 0L;
        }
        for (var entry : new java.util.ArrayList<>(detachedWeightAllocations.entrySet())) {
            freeDeviceNow(entry.getKey(), entry.getValue());
        }
        detachedWeightAllocations.clear();
        synchronized (mlaWeightCache) {
            for (var entry : mlaWeightCache.entrySet()) {
                long ptr = entry.getValue();
                long bytes = (long) entry.getKey().length * 4L;
                freeDeviceNow(ptr, bytes);
            }
            mlaWeightCache.clear();
            mlaWeightCachedBytes = 0L;
        }
        if (convScratchPtr != 0L) {
            freeDeviceNow(convScratchPtr, convScratchBytes);
            convScratchPtr = 0L;
            convScratchBytes = 0L;
        }
        synchronized (stagingLock) {
            bindContext();
            if (stagingPtr != 0L) {
                try {
                    int rc = CudaDriver.cuMemHostFree(stagingPtr);
                    if (rc != CudaDriver.CUDA_SUCCESS) {
                        recordCleanupFailure("cuMemHostFree returned " + rc, null);
                    }
                } catch (Throwable t) {
                    recordCleanupFailure("cuMemHostFree failed", t);
                }
            }
            stagingPtr = 0L;
            stagingSegment = null;
            stagingCapacity = 0L;
        }
        synchronized (residentLock) {
            HashSet<Long> freedResident = new HashSet<>();
            for (ResidentBuffer rb : residentBuffers.values()) {
                if (freedResident.add(rb.ptr)) {
                    freeDeviceNow(rb.ptr, rb.bytes);
                }
            }
            for (ResidentBuffer rb : residentTracked.values()) {
                if (freedResident.add(rb.ptr)) {
                    freeDeviceNow(rb.ptr, rb.bytes);
                }
            }
            residentBuffers.clear();
            residentTracked.clear();
        }
        flushScratchPool();
        long remainingBytes = allocatedBytes.get();
        if (remainingBytes != 0L) {
            LOG.warning("CUDA backend close completed with " + remainingBytes
                    + " tracked bytes remaining; cleanupFailures=" + cleanupFailureCount.get());
        }
        peakAllocatedBytes.set(0);
        // Unload this backend's PTX modules (their device code was loaded onto the
        // shared context). The shared context itself is deliberately NOT destroyed:
        // it is a runtime-level resource that must survive model unload so the next
        // model load reuses the same address space and memory pool.
        try { bindContext(); } catch (Throwable ignored) {}
        for (long m : new long[]{module, quantModule, fusedModule, hybridModule, prefillModule,
                sm120Module}) {
            if (m != 0L) {
                try { CudaDriver.cuModuleUnload(m); } catch (Throwable ignored) {}
            }
        }
        context = 0;
        modulesReady = false;
        module = 0;
        quantModule = 0;
        fusedModule = 0;
        hybridModule = 0;
        prefillModule = 0;
        sm120Module = 0;
        sm120ModuleAvailable = false;
        fnSm120GemvQ8_0SplitExact = 0L;
        fnSm120GemvQ8_0BatchExactSplit = 0L;
        kernelPlan.invalidate();
        if (arena != null) {
            arena.close();
            arena = null;
        }
    }
}
