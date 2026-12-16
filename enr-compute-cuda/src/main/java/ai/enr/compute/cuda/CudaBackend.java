package ai.enr.compute.cuda;

import ai.enr.compute.ComputeBackend;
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
import java.util.concurrent.atomic.AtomicLong;
import java.util.logging.Logger;

/**
 * CUDA compute backend: FFM bindings to the CUDA driver API with PTX kernels
 * embedded as resources. Falls back to CPU when the driver or a GPU is not
 * available; exposes genuine device information and VRAM accounting.
 */
public final class CudaBackend implements ComputeBackend {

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
    private volatile boolean closed;
    private final AtomicLong allocatedBytes = new AtomicLong();
    private final AtomicLong peakAllocatedBytes = new AtomicLong();
    private final java.util.HashMap<float[], DeviceTensor> deviceCache = new java.util.HashMap<>();
    private final java.util.HashMap<float[], Integer> arraySeen = new java.util.HashMap<>();
    private static final int DEVICE_CACHE_MAX_TENSORS = 1024;
    private static final long DEVICE_CACHE_MAX_BYTES = 1L << 30; // 1 GiB resident cap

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
    private final ThreadLocal<LaunchScratch> launchScratch = ThreadLocal.withInitial(LaunchScratch::new);
    private final java.util.HashMap<QuantizedWeight, DeviceTensor> quantWeightCache = new java.util.HashMap<>();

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
        // different virtual thread, so re-establish the context as current here.
        try {
            CudaDriver.cuCtxSetCurrent(context);
        } catch (Throwable ignored) {
            // best effort; subsequent operations will fail with a clear error
        }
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
        } catch (Throwable t) {
            throw new IllegalStateException("CUDA backend initialization failed: " + t.getMessage(), t);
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

    private long allocDevice(long bytes) {
        ensureReady();
        try {
            long ptr = CudaDriver.cuMemAlloc(arena, bytes);
            long now = allocatedBytes.addAndGet(bytes);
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
        if (!closed) {
            try {
                CudaDriver.cuMemFree(ptr);
            } catch (Throwable ignored) {
                // best effort on shutdown
            }
        }
        long remaining = allocatedBytes.addAndGet(-bytes);
        if (remaining < 0) {
            allocatedBytes.set(0);
        }
    }

    /**
     * Releases a device tensor unless it is resident in the weight cache
     * (cached tensors are owned by the cache and freed on close/eviction).
     */
    private void release(DeviceTensor tensor) {
        synchronized (deviceCache) {
            for (DeviceTensor cached : deviceCache.values()) {
                if (cached.ptr == tensor.ptr) {
                    return;
                }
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

    private DeviceTensor upload(float[] data) {
        DeviceTensor cached = cachedDeviceTensor(data);
        if (cached != null) {
            return cached;
        }
        long bytes = (long) data.length * 4;
        long ptr = allocDevice(bytes);
        try (Arena local = Arena.ofConfined()) {
            MemorySegment host = local.allocate(bytes);
            MemorySegment.copy(MemorySegment.ofArray(data), 0, host, 0, bytes);
            int rc = CudaDriver.cuMemcpyHtoD(ptr, host, bytes);
            if (rc != CudaDriver.CUDA_SUCCESS) {
                throw new IllegalStateException("H2D copy failed: " + rc);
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
            return deviceCache.get(data);
        }
    }

    private void rememberForCaching(float[] data, DeviceTensor tensor) {
        synchronized (deviceCache) {
            if (arraySeen.size() > 8192) {
                arraySeen.clear();
            }
            int seen = arraySeen.getOrDefault(data, 0) + 1;
            arraySeen.put(data, seen);
            if (seen >= 2 && !deviceCache.containsKey(data)) {
                if (deviceCache.size() < DEVICE_CACHE_MAX_TENSORS
                        && allocatedBytes.get() < DEVICE_CACHE_MAX_BYTES) {
                    deviceCache.put(data, tensor);
                } else {
                    clearDeviceCache();
                    deviceCache.put(data, tensor);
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
        }
    }

    private float[] download(DeviceTensor tensor) {
        float[] out = new float[(int) (tensor.bytes / 4)];
        try (Arena local = Arena.ofConfined()) {
            MemorySegment host = local.allocate(tensor.bytes);
            int rc = CudaDriver.cuMemcpyDtoH(host, tensor.ptr, tensor.bytes);
            if (rc != CudaDriver.CUDA_SUCCESS) {
                throw new IllegalStateException("D2H copy failed: " + rc);
            }
            MemorySegment.copy(host, 0, MemorySegment.ofArray(out), 0, tensor.bytes);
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
        try (Arena local = Arena.ofConfined()) {
            MemorySegment paramArray = local.allocate(ValueLayout.ADDRESS, ptrArgs.length + intArgs.length);
            int idx = 0;
            for (long ptr : ptrArgs) {
                MemorySegment slot = local.allocate(ValueLayout.ADDRESS);
                slot.set(ValueLayout.ADDRESS, 0, MemorySegment.ofAddress(ptr));
                paramArray.setAtIndex(ValueLayout.ADDRESS, idx++, slot);
            }
            for (int value : intArgs) {
                MemorySegment slot = local.allocate(ValueLayout.JAVA_INT);
                slot.set(ValueLayout.JAVA_INT, 0, value);
                paramArray.setAtIndex(ValueLayout.ADDRESS, idx++, slot);
            }
            CudaDriver.cuLaunchKernel(function, gridX, gridY, 1, blockX, blockY, 1, sharedMemBytes, paramArray);
            int rc = CudaDriver.cuCtxSynchronize();
            if (rc != CudaDriver.CUDA_SUCCESS) {
                throw new IllegalStateException("CUDA kernel launch/sync failed: " + rc);
            }
        } catch (IllegalStateException e) {
            throw e;
        } catch (Throwable t) {
            throw new IllegalStateException("CUDA kernel launch failed: " + t.getMessage(), t);
        }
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
        long fn = q4 ? fnGemvQ4KFast : q6 ? fnGemvQ6KFast : q8 ? fnGemvQ8_0 : 0L;
        if (fn == 0L) {
            return cpuFallback.matmulQuantized(x, w);
        }
        DeviceTensor dx = upload(x.data());
        DeviceTensor dw = uploadQuantized(w);
        DeviceTensor dy = new DeviceTensor(allocDevice((long) seqLen * out * 4), (long) seqLen * out * 4);
        try {
            if (q8) {
                // One thread per output element; no shared-memory reduction.
                int total = out * seqLen;
                int grid = (total + BLOCK - 1) / BLOCK;
                launch(fnGemvQ8_0, new long[]{dx.ptr, dw.ptr, dy.ptr},
                        new int[]{in, out, seqLen}, grid, 1, BLOCK, 1, 0);
            } else {
                int blocksPerRow = in / 256;
                int shared = (q4 ? (blocksPerRow * 16 + BLOCK) : (blocksPerRow + BLOCK)) * 4;
                launch(fn, new long[]{dx.ptr, dw.ptr, dy.ptr},
                        new int[]{in, out, seqLen},
                        out * seqLen, 1, BLOCK, 1, shared);
            }
            return new FloatTensor(new long[]{seqLen, out}, download(dy));
        } finally {
            release(dx);
            release(dy);
            // dw stays resident in the quantized weight cache
        }
    }

    /** Uploads a quantized weight's compact bytes to the device, caching it. */
    private DeviceTensor uploadQuantized(QuantizedWeight w) {
        synchronized (quantWeightCache) {
            DeviceTensor cached = quantWeightCache.get(w);
            if (cached != null) {
                return cached;
            }
            byte[] bytes = w.data();
            long ptr = allocDevice(bytes.length);
            try {
                uploadBytes(bytes, ptr);
            } catch (Throwable t) {
                freeDevice(ptr, bytes.length);
                throw new IllegalStateException("Quantized weight upload failed: " + t.getMessage(), t);
            }
            DeviceTensor tensor = new DeviceTensor(ptr, bytes.length);
            quantWeightCache.put(w, tensor);
            return tensor;
        }
    }

    private void uploadBytes(byte[] data, long devicePtr) {
        try (Arena local = Arena.ofConfined()) {
            MemorySegment host = local.allocate(data.length);
            MemorySegment.copy(MemorySegment.ofArray(data), 0, host, 0, data.length);
            int rc = CudaDriver.cuMemcpyHtoD(devicePtr, host, data.length);
            if (rc != CudaDriver.CUDA_SUCCESS) {
                throw new IllegalStateException("H2D copy failed: " + rc);
            }
        } catch (IllegalStateException e) {
            throw e;
        } catch (Throwable t) {
            throw new IllegalStateException("H2D copy failed: " + t.getMessage(), t);
        }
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
        long bytes = (long) data.length * 4;
        long ptr = allocDevice(bytes);
        try (Arena local = Arena.ofConfined()) {
            MemorySegment host = local.allocate(bytes);
            MemorySegment.copy(MemorySegment.ofArray(data), 0, host, 0, bytes);
            int rc = CudaDriver.cuMemcpyHtoD(ptr, host, bytes);
            if (rc != CudaDriver.CUDA_SUCCESS) {
                throw new IllegalStateException("H2D copy failed: " + rc);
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
        try (Arena local = Arena.ofConfined()) {
            MemorySegment host = local.allocate(bytes);
            MemorySegment.copy(MemorySegment.ofArray(data), 0, host, 0, bytes);
            int rc = CudaDriver.cuMemcpyHtoD(ptr, host, bytes);
            if (rc != CudaDriver.CUDA_SUCCESS) {
                throw new IllegalStateException("H2D copy failed: " + rc);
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
        try (Arena local = Arena.ofConfined()) {
            MemorySegment host = local.allocate(bytes);
            for (int i = 0; i < data.length; i++) {
                host.set(ValueLayout.JAVA_LONG, (long) i * 8, data[i]);
            }
            int rc = CudaDriver.cuMemcpyHtoD(ptr, host, bytes);
            if (rc != CudaDriver.CUDA_SUCCESS) {
                throw new IllegalStateException("H2D copy failed: " + rc);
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
        try (Arena local = Arena.ofConfined()) {
            MemorySegment host = local.allocate(bytes);
            int rc = CudaDriver.cuMemcpyDtoH(host, devicePtr, bytes);
            if (rc != CudaDriver.CUDA_SUCCESS) {
                throw new IllegalStateException("D2H copy failed: " + rc);
            }
            MemorySegment.copy(host, 0, MemorySegment.ofArray(out), 0, bytes);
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
        try {
            LaunchScratch scratch = launchScratch.get();
            MemorySegment paramArray = scratch.fill(ptrArgs, intArgs);
            CudaDriver.cuLaunchKernel(function, gridX, gridY, 1, blockX, blockY, 1, sharedMem, paramArray);
        } catch (Throwable t) {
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
        try (Arena local = Arena.ofConfined()) {
            MemorySegment host = local.allocate(bytes);
            MemorySegment.copy(MemorySegment.ofArray(data), 0, host, 0, bytes);
            int rc = CudaDriver.cuMemcpyHtoD(dstPtr, host, bytes);
            if (rc != CudaDriver.CUDA_SUCCESS) {
                throw new IllegalStateException("H2D copy failed: " + rc);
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
            arraySeen.clear();
        }
        synchronized (quantWeightCache) {
            quantWeightCache.clear();
        }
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
