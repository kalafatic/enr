package ai.enr.compute.cuda;

import ai.enr.compute.ComputeBackend;
import ai.enr.compute.HybridKernels;
import ai.enr.compute.MlaKernels;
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
public final class CudaBackend implements ComputeBackend, HybridKernels, MlaKernels {

    private static final Logger LOG = Logger.getLogger(CudaBackend.class.getName());
    private static final int BLOCK = 256;
    private static final int TILE = 16;

    private final CpuBackend cpuFallback = new CpuBackend();
    private final boolean available;
    private final int deviceOrdinal;
    private final String deviceName;
    private final long totalMemory;
    private final String driverVersion;
    private final String unavailableReason;

    private Arena arena;
    private long module;
    private long context;
    private final ThreadLocal<Long> boundContext = ThreadLocal.withInitial(() -> -1L);
    private volatile boolean closed;
    private final AtomicLong allocatedBytes = new AtomicLong();
    private final AtomicLong peakAllocatedBytes = new AtomicLong();
    // Weak keys: transient activation arrays must never be kept alive by the
    // device cache (previously strong HashMap keys caused multi-GB heap retention
    // and MIMO long-prompt OOM). Model weight arrays remain strongly referenced
    // by ModelWeights and stay cached. Stale device pointers are reclaimed when
    // a weakly-held key becomes unreachable.
    private final java.util.Map<float[], DeviceTensor> deviceCache = new WeakHashMap<>();
    private final java.util.Map<float[], Integer> arraySeen = new WeakHashMap<>();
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
    private static final int DEVICE_CACHE_MAX_TENSORS = 1024;
    private static final long DEVICE_CACHE_MAX_BYTES = 1L << 30; // 1 GiB resident cap
    /**
     * Upload/release call interval between full weak-cache sweeps. A sweep
     * iterates every cached tensor to build a live-pointer set, so running it
     * on each call is O(n) host work per kernel launch (measured at ~87% of
     * inference-thread CPU in JFR profiles). Dead weak keys only delay
     * reclamation of already-unreachable cached buffers; they can never
     * produce a cache hit, so amortising the sweep is memory-safe. The cache
     * byte/tensor caps are enforced at insert time independently.
     */
    private static final int DEVICE_CACHE_SWEEP_INTERVAL = 4096;
    private int deviceCacheCallsUntilSweep = DEVICE_CACHE_SWEEP_INTERVAL; // guarded by deviceCache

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
    private long prefillModule;
    private long fnGemvQ4KWarp;
    private long fnGemvQ6KWarp;
    private long fnGemvQ4KBatch;
    private long fnGemvQ6KBatch;
    private long fnEmbeddingBatchQ4K;
    private long fnEmbeddingBatchQ6K;
    private long fnRopeLlamaBatch;
    private long fnKvAppendBatch;
    private long fnAttentionPrefill;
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
    private long fnQkvRopeFused;
    private long fnQuantizeQ8;
    private long fnGemvQ4KDp4a;
    private long fnGemvQ4KDp4aAdd;
    private long fnGateUpSiluQ4KDp4a;
    private long fnGateUpSiluQ4KShared;
    private long fnGemvQ4KAddShared;
    private long fnGemvQ4KShared;
    private long fnGemvQ8_0Warp;
    private long fnGemvQ8_0BatchExact;
    private long fnDequantQ8_0F16;
    private long fnMlaDecode;
    private final java.util.Map<float[], Long> mlaWeightCache = new java.util.HashMap<>();
    private long mlaWeightCachedBytes;
    private long convScratchPtr;
    private long convScratchBytes;
    // Optional per-kernel profiler (disabled by default; zero overhead when off).
    private boolean profileEnabled;
    private final java.util.Map<Long, String> kernelNames = new java.util.HashMap<>();
    private final java.util.List<ProfileRecord> profileRecords = new java.util.ArrayList<>();
    private record ProfileRecord(String op, long startEvent, long endEvent, long hostNanos) {}
    private final ThreadLocal<LaunchScratch> launchScratch = ThreadLocal.withInitial(LaunchScratch::new);
    private record QuantKey(byte[] data, int byteOffset, int rows, int cols, int ggmlType) {}
    private static final class CachedWeight {
        final long ptr;
        final long bytes;
        CachedWeight(long ptr, long bytes) { this.ptr = ptr; this.bytes = bytes; }
    }
    private final java.util.LinkedHashMap<QuantKey, CachedWeight> quantWeightCache =
            new java.util.LinkedHashMap<>(64, 0.75f, true);
    private long quantWeightCacheBytes;

    public CudaBackend() {
        boolean ok = false;
        int ordinal = -1;
        String name = "unknown";
        long total = 0;
        String driver = "unknown";
        String reason = null;
        try {
            if (!CudaDriver.available()) {
                reason = "libcuda.so.1 not found";
            } else {
                try (Arena probe = Arena.ofConfined()) {
                    int rc = CudaDriver.cuInit(0);
                    if (rc != CudaDriver.CUDA_SUCCESS) {
                        reason = "cuInit failed: " + rc;
                    } else {
                        driver = String.valueOf(CudaDriver.cuDriverGetVersion(probe));
                        int count = CudaDriver.cuDeviceGetCount(probe);
                        if (count <= 0) {
                            reason = "no CUDA devices";
                        } else {
                            ordinal = CudaDriver.cuDeviceGet(probe, 0);
                            name = CudaDriver.cuDeviceGetName(probe, ordinal);
                            total = CudaDriver.cuDeviceTotalMem(probe, ordinal);
                            ok = true;
                        }
                    }
                }
            }
        } catch (Throwable t) {
            reason = t.getMessage();
        }
        this.available = ok;
        this.deviceOrdinal = ordinal;
        this.deviceName = name;
        this.totalMemory = total;
        this.driverVersion = driver;
        this.unavailableReason = reason;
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
            long[] info = CudaDriver.cuMemGetInfo(probe);
            return new DeviceInfo(deviceOrdinal, DeviceType.CUDA, deviceName,
                    totalMemory, info[0], driverVersion, true);
        } catch (Throwable t) {
            return new DeviceInfo(deviceOrdinal, DeviceType.CUDA, deviceName,
                    totalMemory, 0, driverVersion, true);
        }
    }

    private void bindContext() {
        long ctx = context;
        if (ctx == 0L) return;
        Long current = boundContext.get();
        if (current == null || current.longValue() != ctx) {
            try {
                CudaDriver.cuCtxSetCurrent(ctx);
                boundContext.set(ctx);
            } catch (Throwable ignored) {
                // best effort; subsequent operations will fail with a clear error
            }
        }
    }

    private void ensureReady() {
        if (closed) {
            throw new IllegalStateException("CUDA backend is closed");
        }
        if (!available) {
            throw new IllegalStateException("CUDA backend unavailable: " + unavailableReason);
        }
        if (module == 0) {
            synchronized (this) {
                if (closed) {
                    throw new IllegalStateException("CUDA backend is closed");
                }
                if (module == 0) {
                    initModule();
                }
            }
        }
        // The CUDA context is thread-local: the ENR server runs each request on a
        // different thread, so re-establish it when this thread's binding differs.
        bindContext();
    }

    private void initModule() {
        try {
            arena = Arena.ofShared();
            context = CudaDriver.cuCtxCreate(arena, deviceOrdinal);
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
            fnAttentionPrefill = CudaDriver.cuModuleGetFunction(arena, prefillModule, "attention_prefill");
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
            fnQkvRopeFused = CudaDriver.cuModuleGetFunction(arena, prefillModule, "qkv_rope_fused");
            fnQuantizeQ8 = CudaDriver.cuModuleGetFunction(arena, prefillModule, "quantize_q8_0");
            fnGemvQ4KDp4a = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q4_k_dp4a");
            fnGemvQ4KDp4aAdd = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q4_k_dp4a_add");
            fnGateUpSiluQ4KDp4a = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gate_up_silu_q4_k_dp4a");
            fnGateUpSiluQ4KShared = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gate_up_silu_q4_k_shared");
            fnGemvQ4KAddShared = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q4_k_add_shared");
            fnGemvQ4KShared = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q4_k_shared");
            fnGemvQ8_0Warp = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q8_0_warp");
            fnGemvQ8_0BatchExact = CudaDriver.cuModuleGetFunction(arena, prefillModule, "gemv_q8_0_batch_exact");
            fnDequantQ8_0F16 = CudaDriver.cuModuleGetFunction(arena, prefillModule, "dequant_q8_0_to_f16");
            fnMlaDecode = CudaDriver.cuModuleGetFunction(arena, prefillModule, "mla_decode");
            registerKernelNames();
        } catch (Throwable t) {
            throw new IllegalStateException("CUDA backend initialization failed: " + t.getMessage(), t);
        }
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
            kernelNames.put(fnGemvQ4KWarp, "gemv_q4_k_warp");
            kernelNames.put(fnGemvQ6KWarp, "gemv_q6_k_warp");
            kernelNames.put(fnGemvQ4KBatch, "gemv_q4_k_batch");
            kernelNames.put(fnGemvQ6KBatch, "gemv_q6_k_batch");
            kernelNames.put(fnEmbeddingBatchQ4K, "embedding_batch_q4_k");
            kernelNames.put(fnEmbeddingBatchQ6K, "embedding_batch_q6_k");
            kernelNames.put(fnRopeLlamaBatch, "rope_llama_batch");
            kernelNames.put(fnKvAppendBatch, "kv_append_batch");
            kernelNames.put(fnAttentionPrefill, "attention_prefill");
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
            kernelNames.put(fnQkvRopeFused, "qkv_rope_fused");
            kernelNames.put(fnQuantizeQ8, "quantize_q8_0");
            kernelNames.put(fnGemvQ4KDp4a, "gemv_q4_k_dp4a");
            kernelNames.put(fnGemvQ4KDp4aAdd, "gemv_q4_k_dp4a_add");
            kernelNames.put(fnGateUpSiluQ4KDp4a, "gate_up_silu_q4_k_dp4a");
            kernelNames.put(fnGateUpSiluQ4KShared, "gate_up_silu_q4_k_shared");
            kernelNames.put(fnGemvQ4KAddShared, "gemv_q4_k_add_shared");
            kernelNames.put(fnGemvQ4KShared, "gemv_q4_k_shared");
            kernelNames.put(fnGemvQ8_0Warp, "gemv_q8_0_warp");
            kernelNames.put(fnGemvQ8_0BatchExact, "gemv_q8_0_batch_exact");
            kernelNames.put(fnDequantQ8_0F16, "dequant_q8_0_to_f16");
            kernelNames.put(fnMlaDecode, "mla_decode");
        }
    }

    /** Enables per-kernel event timing + host launch overhead collection. */
    public void beginKernelProfile() {
        ensureReady();
        clearKernelProfile();
        profileEnabled = true;
    }

    private void clearKernelProfile() {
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
        try (InputStream in = CudaBackend.class.getResourceAsStream(path)) {
            if (in == null) {
                throw new IllegalStateException("PTX kernel resource not found: " + path);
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
                        return recycled[0];
                    }
                }
            }
        }
        long request = cls != 0L ? cls : bytes;
        try {
            long ptr = CudaDriver.cuMemAlloc(arena, request);
            long now = allocatedBytes.addAndGet(request);
            peakAllocatedBytes.accumulateAndGet(now, Math::max);
            return ptr;
        } catch (Throwable t) {
            throw new IllegalStateException("Device allocation failed: " + t.getMessage(), t);
        }
    }

    private void freeDevice(long ptr, long bytes) {
        if (ptr == 0L) {
            return;
        }
        long cls = scratchClass(bytes);
        if (cls != 0L && !closed) {
            synchronized (scratchPool) {
                if (scratchPoolPtrs.contains(ptr)) {
                    // Duplicate free of a pooled buffer: dropping it keeps the
                    // pooled copy valid instead of aliasing one pointer into
                    // two future allocations.
                    return;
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
                        long remaining = allocatedBytes.addAndGet(-cls);
                        if (remaining < 0) {
                            allocatedBytes.set(0);
                        }
                        return;
                    }
                }
            }
        }
        freeDeviceNow(ptr, bytes);
    }

    /**
     * Returns {@code bytes} of device memory to the driver without touching the
     * scratch pool (used by explicit reclamation paths such as
     * {@link #clearResidentBuffers()}, where retaining the memory would defeat
     * the purpose of the call).
     */
    private void freeDeviceNow(long ptr, long bytes) {
        if (ptr == 0L) {
            return;
        }
        long cls = scratchClass(bytes);
        long accounted = cls != 0L ? cls : bytes;
        if (!closed) {
            try {
                bindContext();
                CudaDriver.cuMemFree(ptr);
            } catch (Throwable ignored) {
                // best effort on shutdown
            }
        }
        long remaining = allocatedBytes.addAndGet(-accounted);
        if (remaining < 0) {
            allocatedBytes.set(0);
        }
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
            if (closed) {
                break; // context destroyed: driver memory already released
            }
            try {
                bindContext();
                CudaDriver.cuMemFree(e[0]);
            } catch (Throwable ignored) {
                // best effort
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
        synchronized (deviceCache) {
            if (cachedFloatTensors.containsKey(tensor.ptr)) {
                return;
            }
        }
        freeDevice(tensor.ptr, tensor.bytes);
    }

    /**
     * Runs the full weak-key sweep at most every
     * {@link #DEVICE_CACHE_SWEEP_INTERVAL} cache-maintenance calls. Caller
     * holds the {@code deviceCache} monitor.
     */
    private void maybeSweepDeviceCache() {
        if (--deviceCacheCallsUntilSweep <= 0) {
            deviceCacheCallsUntilSweep = DEVICE_CACHE_SWEEP_INTERVAL;
            expungeFloatCache();
        }
    }

    public long allocatedVramBytes() {
        return allocatedBytes.get();
    }

    public long peakAllocatedVramBytes() {
        return peakAllocatedBytes.get();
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
                MemorySegment host = staging(bytes);
                MemorySegment.copy(MemorySegment.ofArray(data), (long) offsetFloats * 4L, host, 0, bytes);
                int rc = CudaDriver.cuMemcpyHtoD(devicePtr, host, bytes);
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
                residentBuffers.remove(state);
                residentTracked.remove(rb.ptr);
                freeDevice(rb.ptr, rb.bytes);
            }
            long bytes = (long) state.length * 4L;
            long ptr = allocDevice(bytes);
            uploadFloatRange(state, 0, state.length, ptr);
            ResidentBuffer created = new ResidentBuffer(ptr, bytes, state.length);
            residentBuffers.put(state, created);
            residentTracked.put(ptr, created);
            return ptr;
        }
    }

    private long residentKvPtr(float[] cache, int prefixFloats) {
        synchronized (residentLock) {
            maybeExpungeResidentBuffers();
            ResidentBuffer rb = residentBuffers.get(cache);
            long need = (long) prefixFloats * 4L;
            if (rb == null || rb.bytes < need) {
                if (rb != null) {
                    residentBuffers.remove(cache);
                    residentTracked.remove(rb.ptr);
                    freeDevice(rb.ptr, rb.bytes);
                }
                long bytes = Math.max(need * 2L, 4096L);
                long ptr = allocDevice(bytes);
                uploadFloatRange(cache, 0, prefixFloats, ptr);
                ResidentBuffer created = new ResidentBuffer(ptr, bytes, prefixFloats);
                residentBuffers.put(cache, created);
                residentTracked.put(ptr, created);
                return ptr;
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
            if (context != 0L) {
                CudaDriver.cuCtxSetCurrent(context);
            }
            long newCap = Math.max(Math.max(bytes, 1L << 20), stagingCapacity * 2L);
            if (stagingPtr != 0L) {
                try { CudaDriver.cuMemHostFree(stagingPtr); } catch (Throwable ignored) {}
                stagingPtr = 0L;
                stagingSegment = null;
                stagingCapacity = 0L;
            }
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
                MemorySegment host = staging(bytes);
                MemorySegment.copy(MemorySegment.ofArray(data), 0, host, 0, bytes);
                int rc = CudaDriver.cuMemcpyHtoD(ptr, host, bytes);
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
        DeviceTensor tensor = new DeviceTensor(ptr, bytes);
        rememberForCaching(data, tensor);
        return tensor;
    }

    /**
     * Returns a cached device copy if the same float[] instance has been
     * uploaded before (stable arrays: model weights). One-shot activation
     * arrays are never cached. The KV cache buffers are excluded by the
     * caller (they are mutated in place between calls).
     */
    private DeviceTensor cachedDeviceTensor(float[] data) {
        synchronized (deviceCache) {
            // No sweep here: WeakHashMap.get() itself expunges dead keys, a
            // dead key can never produce a hit, and the ptr index is only
            // reconciled by the amortised sweep in maybeSweepDeviceCache().
            return deviceCache.get(data);
        }
    }

    /**
     * Reclaims cached device buffers whose host float[] keys have been GC'd.
     * Caller holds the deviceCache monitor. Only weakly reachable entries are
     * collected here, so an in-flight operation holding its input array strongly
     * can never have its device tensor freed underneath it. Invoked amortised
     * through maybeSweepDeviceCache() on the hot path.
     */
    private void expungeFloatCache() {
        deviceCache.size(); // WeakHashMap expunges stale entries
        if (cachedFloatTensors.isEmpty()) {
            return;
        }
        HashSet<Long> live = new HashSet<>();
        for (DeviceTensor t : deviceCache.values()) {
            live.add(t.ptr);
        }
        java.util.Iterator<java.util.Map.Entry<Long, DeviceTensor>> it =
                cachedFloatTensors.entrySet().iterator();
        while (it.hasNext()) {
            var e = it.next();
            if (!live.contains(e.getKey())) {
                DeviceTensor stale = e.getValue();
                it.remove();
                cachedFloatBytes -= stale.bytes;
                freeDevice(stale.ptr, stale.bytes);
            }
        }
    }

    private void rememberForCaching(float[] data, DeviceTensor tensor) {
        synchronized (deviceCache) {
            maybeSweepDeviceCache();
            int seen = arraySeen.getOrDefault(data, 0) + 1;
            arraySeen.put(data, seen);
            if (seen >= 2 && !deviceCache.containsKey(data)) {
                if (deviceCache.size() < DEVICE_CACHE_MAX_TENSORS
                        && cachedFloatBytes + tensor.bytes <= DEVICE_CACHE_MAX_BYTES) {
                    deviceCache.put(data, tensor);
                    cachedFloatTensors.put(tensor.ptr, tensor);
                    cachedFloatBytes += tensor.bytes;
                }
            }
        }
    }

    private void clearDeviceCache() {
        synchronized (deviceCache) {
            for (DeviceTensor tensor : deviceCache.values()) {
                try {
                    freeDevice(tensor.ptr, tensor.bytes);
                } catch (RuntimeException ignored) {
                    // best effort
                }
            }
            deviceCache.clear();
            cachedFloatTensors.clear();
            cachedFloatBytes = 0L;
            arraySeen.clear();
        }
    }

    private float[] download(DeviceTensor tensor) {
        float[] out = new float[(int) (tensor.bytes / 4)];
        try {
            synchronized (stagingLock) {
                MemorySegment host = staging(tensor.bytes);
                int rc = CudaDriver.cuMemcpyDtoH(host, tensor.ptr, tensor.bytes);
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

    private record DeviceTensor(long ptr, long bytes) {
    }

    @Override
    public FloatTensor matmul(FloatTensor a, FloatTensor b) {
        if (!available) {
            return cpuFallback.matmul(a, b);
        }
        int m = (int) a.shape()[0];
        int k = (int) a.shape()[1];
        int n = (int) b.shape()[1];
        DeviceTensor da = upload(a.data());
        DeviceTensor db = upload(b.data());
        DeviceTensor dc = new DeviceTensor(allocDevice((long) m * n * 4), (long) m * n * 4);
        try {
            launch(fnMatmul, new long[]{da.ptr, db.ptr, dc.ptr}, new int[]{m, n, k},
                    (n + TILE - 1) / TILE, (m + TILE - 1) / TILE, TILE, TILE);
            return new FloatTensor(new long[]{m, n}, download(dc));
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
        if (!q4 && !q6 && !q8) {
            return cpuFallback.matmulQuantized(x, w);
        }
        DeviceTensor dx = upload(x.data());
        DeviceTensor dw = uploadQuantized(w);
        DeviceTensor dy = new DeviceTensor(allocDevice((long) seqLen * out * 4), (long) seqLen * out * 4);
        try {
            boolean fastHandled = false;
            if (q8 && seqLen == 1) {
                launch(fnGemvQ8_0Warp, new long[]{dx.ptr, dw.ptr, dy.ptr},
                        new int[]{in, out}, (out + 7) / 8, 1, BLOCK, 1, 0);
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
                    launch(fnDequantQ8_0F16, new long[]{dw.ptr, wf16},
                            new int[]{in, out}, out, 1, BLOCK, 1, 0);
                    int gridX = (out + 63) / 64;
                    int gridY = (seqLen + 127) / 128;
                    int shared = (128 * 72 + 64 * 72) * 2;
                    launch(fnGemmF16Mma, new long[]{dx.ptr, wf16, dy.ptr},
                            new int[]{in, out, seqLen}, gridX, gridY, BLOCK, 1, shared);
                } else {
                    // Exact FP32 accumulation preserves strict CPU equivalence
                    // (1e-3) for small batches / untileable shapes.
                    launch(fnGemvQ8_0BatchExact, new long[]{dx.ptr, dw.ptr, dy.ptr},
                            new int[]{in, out, seqLen}, (out + 7) / 8, 1, BLOCK, 1, 0);
                }
                fastHandled = true;
            } else if ((q4 || q6) && seqLen == 1 && in % 256 == 0) {
                launch(q4 ? fnGemvQ4KWarp : fnGemvQ6KWarp,
                        new long[]{dx.ptr, dw.ptr, dy.ptr}, new int[]{in, out},
                        (out + 7) / 8, 1, BLOCK, 1, 0);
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
        } finally {
            release(dx);
            release(dy);
            // dw stays resident in the quantized weight cache
        }
    }

    /**
     * Effective cache budget for quantized weights. Uses the configured cap but
     * also accounts for currently free device memory so external allocations or
     * large activation buffers cannot be starved by the resident weight cache.
     * Existing cache entries count as reclaimable via LRU eviction.
     */
    private long effectiveWeightCacheLimit() {
        long cap = Math.max(512L << 20, Math.min(totalMemory * 3 / 4, 12L << 30));
        try (Arena probe = Arena.ofConfined()) {
            long[] info = CudaDriver.cuMemGetInfo(probe);
            long reserve = Math.max(512L << 20, Math.min(2L << 30, totalMemory / 16));
            long usable = info[0] + quantWeightCacheBytes - reserve;
            return Math.max(0L, Math.min(cap, usable));
        } catch (Throwable t) {
            return cap;
        }
    }

    /** Frees the least-recently-used cached quantized weight. Caller holds the cache lock. */
    private boolean evictOldestWeight() {
        if (quantWeightCache.isEmpty()) {
            return false;
        }
        var it = quantWeightCache.entrySet().iterator();
        var eldest = it.next();
        it.remove();
        freeDevice(eldest.getValue().ptr, eldest.getValue().bytes);
        quantWeightCacheBytes -= eldest.getValue().bytes;
        return true;
    }

    /** Uploads a quantized weight's compact bytes to the device, caching it. */
    private DeviceTensor uploadQuantized(QuantizedWeight w) {
        QuantKey key = new QuantKey(w.data(), w.byteOffset(), w.rows(), w.cols(), w.ggmlType());
        int rawSize = w.rawSizeBytes();
        int dataOff = w.byteOffset();
        synchronized (quantWeightCache) {
            CachedWeight cached = quantWeightCache.get(key);
            if (cached != null) {
                return new DeviceTensor(cached.ptr, cached.bytes);
            }
            // Keep the device weight cache bounded so repeated expert slices cannot
            // exhaust VRAM; evict least-recently-used weights before growing or when
            // an allocation fails due to other resident GPU allocations.
            long maxCacheBytes = effectiveWeightCacheLimit();
            if (rawSize > maxCacheBytes) {
                long ptr;
                while (true) {
                    try {
                        ptr = allocDevice(rawSize);
                        break;
                    } catch (RuntimeException e) {
                        if (!evictOldestWeight()) {
                            throw e;
                        }
                    }
                }
                try {
                    uploadBytes(dataOff, rawSize, ptr, w.data());
                } catch (Throwable t) {
                    freeDevice(ptr, rawSize);
                    throw new IllegalStateException("Quantized weight upload failed: " + t.getMessage(), t);
                }
                return new DeviceTensor(ptr, rawSize); // not cacheable; caller keeps until context close
            }
            while (quantWeightCacheBytes + rawSize > maxCacheBytes && evictOldestWeight()) {
                // evict until the budget allows the new weight
            }
            long ptr;
            while (true) {
                try {
                    ptr = allocDevice(rawSize);
                    break;
                } catch (RuntimeException e) {
                    if (!evictOldestWeight()) {
                        throw e;
                    }
                }
            }
            try {
                uploadBytes(dataOff, rawSize, ptr, w.data());
            } catch (Throwable t) {
                freeDevice(ptr, rawSize);
                throw new IllegalStateException("Quantized weight upload failed: " + t.getMessage(), t);
            }
            CachedWeight cw = new CachedWeight(ptr, rawSize);
            quantWeightCache.put(key, cw);
            quantWeightCacheBytes += rawSize;
            return new DeviceTensor(ptr, rawSize);
        }
    }

    private void uploadBytes(int dataOffset, int length, long devicePtr, byte[] data) {
        try {
            synchronized (stagingLock) {
                MemorySegment host = staging(length);
                MemorySegment.copy(MemorySegment.ofArray(data), dataOffset, host, 0, length);
                int rc = CudaDriver.cuMemcpyHtoD(devicePtr, host, length);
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
                MemorySegment host = staging(data.length);
                MemorySegment.copy(MemorySegment.ofArray(data), 0, host, 0, data.length);
                int rc = CudaDriver.cuMemcpyHtoD(devicePtr, host, data.length);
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
            freeDevice(convScratchPtr, convScratchBytes);
            convScratchPtr = 0L;
            convScratchBytes = 0L;
        }
        long aligned = (bytes + 255L) & ~255L;
        convScratchPtr = allocDevice(aligned);
        convScratchBytes = aligned;
        return convScratchPtr;
    }

    // ---- public low-level hooks for the fused GPU transformer ----

    public void ensureFusedReady() {
        ensureReady();
    }

    public long allocateDevice(long bytes) {
        return allocDevice(bytes);
    }

    public void freeDevicePtr(long ptr, long bytes) {
        freeDevice(ptr, bytes);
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

    /** Uploads the first {@code count} floats of {@code data} into a new device buffer. */
    public long uploadRawFloats(float[] data, int count) {
        if (count < 0 || count > data.length) {
            throw new IllegalArgumentException("upload count out of range: " + count);
        }
        long bytes = (long) count * 4;
        long ptr = allocDevice(bytes);
        try {
            synchronized (stagingLock) {
                MemorySegment host = staging(bytes);
                if (bytes > 0) {
                    MemorySegment.copy(MemorySegment.ofArray(data), 0, host, 0, bytes);
                }
                int rc = CudaDriver.cuMemcpyHtoD(ptr, host, bytes);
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
                MemorySegment host = staging(bytes);
                MemorySegment.copy(MemorySegment.ofArray(data), 0, host, 0, bytes);
                int rc = CudaDriver.cuMemcpyHtoD(ptr, host, bytes);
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
                MemorySegment host = staging(bytes);
                for (int i = 0; i < data.length; i++) {
                    host.set(ValueLayout.JAVA_LONG, (long) i * 8, data[i]);
                }
                int rc = CudaDriver.cuMemcpyHtoD(ptr, host, bytes);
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
            int rc = CudaDriver.cuMemcpyDtoD(dst, src, bytes);
            if (rc != CudaDriver.CUDA_SUCCESS) {
                throw new IllegalStateException("D2D copy failed: " + rc);
            }
        } catch (Throwable t) {
            throw new IllegalStateException("D2D copy failed: " + t.getMessage(), t);
        }
    }

    public float[] downloadFloats(long devicePtr, int count) {
        long bytes = (long) count * 4;
        float[] out = new float[count];
        try {
            synchronized (stagingLock) {
                MemorySegment host = staging(bytes);
                int rc = CudaDriver.cuMemcpyDtoH(host, devicePtr, bytes);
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
        boolean prof = profileEnabled;
        long evStart = 0L, evEnd = 0L;
        try {
            if (prof) {
                evStart = CudaDriver.cuEventCreate();
                CudaDriver.cuEventRecord(evStart, 0L);
            }
            long h0 = prof ? System.nanoTime() : 0L;
            LaunchScratch scratch = launchScratch.get();
            MemorySegment paramArray = scratch.fill(ptrArgs, intArgs);
            CudaDriver.cuLaunchKernel(function, gridX, gridY, 1, blockX, blockY, 1, sharedMem, paramArray);
            if (prof) {
                long hostNanos = System.nanoTime() - h0;
                evEnd = CudaDriver.cuEventCreate();
                CudaDriver.cuEventRecord(evEnd, 0L);
                profileRecords.add(new ProfileRecord(kernelName(function), evStart, evEnd, hostNanos));
            }
        } catch (Throwable t) {
            if (evStart != 0L) {
                try { CudaDriver.cuEventDestroy(evStart); } catch (Throwable ignored) {}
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

    /** Synchronizes the current context (waits for all queued kernels). */
    public void syncDevice() {
        try {
            int rc = CudaDriver.cuCtxSynchronize();
            if (rc != CudaDriver.CUDA_SUCCESS) {
                throw new IllegalStateException("cuCtxSynchronize failed: " + rc);
            }
        } catch (Throwable t) {
            throw new IllegalStateException("CUDA synchronize failed: " + t.getMessage(), t);
        }
    }

    /** Copies host floats into an existing device buffer (no allocation). */
    public void copyHostToDevice(float[] data, long dstPtr) {
        long bytes = (long) data.length * 4;
        try {
            synchronized (stagingLock) {
                MemorySegment host = staging(bytes);
                MemorySegment.copy(MemorySegment.ofArray(data), 0, host, 0, bytes);
                int rc = CudaDriver.cuMemcpyHtoD(dstPtr, host, bytes);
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
        return uploadQuantized(w).ptr;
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
    public long fnAttentionPrefill() { return fnAttentionPrefill; }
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
    public long fnQkvRopeFused() { return fnQkvRopeFused; }
    public long fnQuantizeQ8() { return fnQuantizeQ8; }
    public long fnGemvQ4KDp4a() { return fnGemvQ4KDp4a; }
    public long fnGemvQ4KDp4aAdd() { return fnGemvQ4KDp4aAdd; }
    public long fnGateUpSiluQ4KDp4a() { return fnGateUpSiluQ4KDp4a; }
    public long fnGateUpSiluQ4KShared() { return fnGateUpSiluQ4KShared; }
    public long fnGemvQ4KAddShared() { return fnGemvQ4KAddShared; }
    public long fnGemvQ4KShared() { return fnGemvQ4KShared; }
    public long fnGemvQ8_0Warp() { return fnGemvQ8_0Warp; }
    public long fnDequantQ8_0F16() { return fnDequantQ8_0F16; }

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
        try {
            xDev = uploadRawFloats(x);
            yDev = allocDevice((long) seq * dModel * 4L);
            gateBuf = allocDevice((long) chunk * dff * 4L);
            upBuf = allocDevice((long) chunk * dff * 4L);
            hBuf = allocDevice((long) chunk * dff * 4L);
            long gateW = uploadQuantized(gate).ptr;
            long upW = uploadQuantized(up).ptr;
            long downW = uploadQuantized(down).ptr;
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
                    launch(fnGemvQ8_0Warp, new long[]{xSlice, gateW, gateBuf},
                            new int[]{dModel, dff}, (dff + 7) / 8, 1, block, 1, 0);
                    launch(fnGemvQ8_0Warp, new long[]{xSlice, upW, upBuf},
                            new int[]{dModel, dff}, (dff + 7) / 8, 1, block, 1, 0);
                    int hidden = n * dff;
                    launch(fnSiluMul, new long[]{gateBuf, upBuf, hBuf}, new int[]{hidden},
                            (hidden + block - 1) / block, 1, block, 1, 0);
                    launch(fnGemvQ8_0Warp, new long[]{hBuf, downW, ySlice},
                            new int[]{dff, dModel}, (dModel + 7) / 8, 1, block, 1, 0);
                    continue;
                }
                // gate
                launch(fnDequantQ8_0F16, new long[]{gateW, wf16}, new int[]{dModel, dff},
                        dff, 1, block, 1, 0);
                launch(fnGemmF16Mma, new long[]{xSlice, wf16, gateBuf},
                        new int[]{dModel, dff, n}, (dff + 63) / 64, (n + 127) / 128,
                        block, 1, shared);
                // up
                launch(fnDequantQ8_0F16, new long[]{upW, wf16}, new int[]{dModel, dff},
                        dff, 1, block, 1, 0);
                launch(fnGemmF16Mma, new long[]{xSlice, wf16, upBuf},
                        new int[]{dModel, dff, n}, (dff + 63) / 64, (n + 127) / 128,
                        block, 1, shared);
                int hidden = n * dff;
                launch(fnSiluMul, new long[]{gateBuf, upBuf, hBuf}, new int[]{hidden},
                        (hidden + block - 1) / block, 1, block, 1, 0);
                // down
                launch(fnDequantQ8_0F16, new long[]{downW, wf16}, new int[]{dff, dModel},
                        dModel, 1, block, 1, 0);
                launch(fnGemmF16Mma, new long[]{hBuf, wf16, ySlice},
                        new int[]{dff, dModel, n}, (dModel + 63) / 64, (n + 127) / 128,
                        block, 1, shared);
            }
            syncDevice();
            return downloadFloats(yDev, seq * dModel);
        } finally {
            if (xDev != 0) freeDevicePtr(xDev, (long) x.length * 4L);
            if (yDev != 0) freeDevicePtr(yDev, (long) seq * dModel * 4L);
            if (gateBuf != 0) freeDevicePtr(gateBuf, (long) chunk * dff * 4L);
            if (upBuf != 0) freeDevicePtr(upBuf, (long) chunk * dff * 4L);
            if (hBuf != 0) freeDevicePtr(hBuf, (long) chunk * dff * 4L);
        }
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
            for (ResidentBuffer rb : residentBuffers.values()) {
                try { freeDeviceNow(rb.ptr, rb.bytes); } catch (Throwable ignored) {}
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

    @Override
    public FloatTensor rmsNorm(FloatTensor x, float[] weight, float eps) {
        if (!available) {
            return cpuFallback.rmsNorm(x, weight, eps);
        }
        int rows = (int) x.shape()[0];
        int dim = (int) x.shape()[1];
        DeviceTensor dx = upload(x.data());
        DeviceTensor dw = upload(weight);
        DeviceTensor dy = new DeviceTensor(allocDevice((long) rows * dim * 4), (long) rows * dim * 4);
        try {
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
        DeviceTensor dx = upload(x.data());
        DeviceTensor dy = new DeviceTensor(allocDevice((long) rows * cols * 4), (long) rows * cols * 4);
        try {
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
        DeviceTensor dx = upload(x.data());
        DeviceTensor dy = new DeviceTensor(allocDevice((long) n * 4), (long) n * 4);
        try {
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
        DeviceTensor dg = upload(gate.data());
        DeviceTensor du = upload(up.data());
        DeviceTensor dy = new DeviceTensor(allocDevice((long) n * 4), (long) n * 4);
        try {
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
        DeviceTensor da = upload(a.data());
        DeviceTensor db = upload(b.data());
        DeviceTensor dc = new DeviceTensor(allocDevice((long) n * 4), (long) n * 4);
        try {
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
        DeviceTensor da = upload(a.data());
        DeviceTensor db = upload(b.data());
        DeviceTensor dc = new DeviceTensor(allocDevice((long) n * 4), (long) n * 4);
        try {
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
        DeviceTensor d = upload(tensor.data());
        try {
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
        DeviceTensor da = upload(a.data());
        DeviceTensor db = upload(b.data());
        DeviceTensor dc = new DeviceTensor(allocDevice((long) m * n * 4), (long) m * n * 4);
        try {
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
        DeviceTensor dx = upload(scores.data());
        DeviceTensor dy = new DeviceTensor(allocDevice((long) rows * cols * 4), (long) rows * cols * 4);
        try {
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
        }
        long ptr = uploadRawFloats(data);
        synchronized (mlaWeightCache) {
            mlaWeightCache.put(data, ptr);
            mlaWeightCachedBytes += (long) data.length * 4L;
        }
        return ptr;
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

    @Override
    public synchronized void close() {
        if (closed) {
            return;
        }
        closed = true;
        long ctx = context;
        if (ctx == 0) {
            module = 0;
            quantModule = 0;
            fusedModule = 0;
            hybridModule = 0;
            prefillModule = 0;
            if (arena != null) {
                arena.close();
                arena = null;
            }
            return;
        }
        // The CUDA context owns every device allocation made for this model
        // (weights, KV/scratch tensors). Make it current when possible and
        // destroy it so the driver returns the whole device address space.
        try {
            CudaDriver.cuCtxSetCurrent(ctx);
        } catch (Throwable ignored) {
            // best effort: destroying the context still releases its memory
        }
        synchronized (deviceCache) {
            deviceCache.clear();
            cachedFloatTensors.clear();
            cachedFloatBytes = 0L;
            arraySeen.clear();
        }
        synchronized (quantWeightCache) {
            quantWeightCache.clear();
            quantWeightCacheBytes = 0L;
        }
        synchronized (mlaWeightCache) {
            mlaWeightCache.clear();
            mlaWeightCachedBytes = 0L;
        }
        if (convScratchPtr != 0L) {
            try { CudaDriver.cuMemFree(convScratchPtr); } catch (Throwable ignored) {}
            convScratchPtr = 0L;
            convScratchBytes = 0L;
        }
        synchronized (stagingLock) {
            if (stagingPtr != 0L) {
                try { CudaDriver.cuMemHostFree(stagingPtr); } catch (Throwable ignored) {}
            }
            stagingPtr = 0L;
            stagingSegment = null;
            stagingCapacity = 0L;
        }
        synchronized (residentLock) {
            for (ResidentBuffer rb : residentBuffers.values()) {
                try { freeDevice(rb.ptr, rb.bytes); } catch (Throwable ignored) {}
            }
            residentBuffers.clear();
            residentTracked.clear();
        }
        flushScratchPool();
        allocatedBytes.set(0);
        peakAllocatedBytes.set(0);
        try {
            int rc = CudaDriver.cuCtxDestroy(ctx);
            if (rc != CudaDriver.CUDA_SUCCESS) {
                LOG.warning(() -> "cuCtxDestroy returned " + rc);
            }
        } catch (Throwable t) {
            LOG.warning(() -> "CUDA context destroy failed: " + t.getMessage());
        }
        try {
            // Never leave a destroyed context bound to this thread.
            CudaDriver.cuCtxSetCurrent(0L);
        } catch (Throwable ignored) {
            // best effort
        }
        boundContext.set(-1L);
        context = 0;
        module = 0;
        quantModule = 0;
        fusedModule = 0;
        hybridModule = 0;
        prefillModule = 0;
        if (arena != null) {
            arena.close();
            arena = null;
        }
    }
}
