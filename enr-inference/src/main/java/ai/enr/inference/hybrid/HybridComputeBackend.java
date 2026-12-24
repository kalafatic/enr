package ai.enr.inference.hybrid;

import ai.enr.compute.ComputeBackend;
import ai.enr.compute.DeviceInfo;
import ai.enr.compute.DeviceKvBackend;
import ai.enr.compute.DeviceType;
import ai.enr.core.json.JsonObject;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.loader.plan.ModelMemoryPlanner.TensorPlacement;

import java.util.Map;
import java.util.Optional;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.LongAdder;

/**
 * Placement-aware {@link ComputeBackend} that dispatches each model-weight
 * operation to the CUDA backend (GPU-resident / streamed-expert weights) or the
 * CPU backend (host-resident weights) according to the {@link
 * ModelMemoryPlanner} plan, reusing the existing CUDA and CPU backends — no
 * second execution engine.
 *
 * <p>Dispatch is explicit: a weight planned GPU-resident/streamed throws an
 * explicit error when no CUDA backend is available instead of silently running
 * on CPU. Activation-only operations run on the GPU backend when present, else
 * CPU. All counters are actual execution counts and are exposed via
 * {@link #metricsJson()} for observability.</p>
 */
public final class HybridComputeBackend implements ComputeBackend, DeviceKvBackend {

    private final ComputeBackend gpu;
    private final ComputeBackend cpu;
    private final HybridPlacementContext placement;
    private final Map<String, LongAdder> counters = new ConcurrentHashMap<>();

    public HybridComputeBackend(ComputeBackend gpu, ComputeBackend cpu,
                                HybridPlacementContext placement) {
        if (cpu == null && gpu == null) {
            throw new IllegalArgumentException("At least one compute backend is required");
        }
        this.gpu = gpu;
        this.cpu = cpu;
        this.placement = placement == null ? HybridPlacementContext.of(Map.of()) : placement;
    }

    public HybridPlacementContext placement() {
        return placement;
    }

    @Override
    public String name() {
        return "hybrid[" + (gpu == null ? "no-gpu" : gpu.name()) + "+"
                + (cpu == null ? "no-cpu" : cpu.name()) + "]";
    }

    @Override
    public DeviceInfo deviceInfo() {
        if (gpu != null) {
            return gpu.deviceInfo();
        }
        return cpu != null ? cpu.deviceInfo() : DeviceInfo.unavailable(DeviceType.CPU, 0, "no backend");
    }

    // ------------------------------------------------------------ dispatch

    private ComputeBackend requireGpu(String source) {
        if (gpu == null) {
            throw new IllegalStateException("Tensor '" + source
                    + "' is planned GPU-resident/streamed but the CUDA backend is unavailable");
        }
        return gpu;
    }

    private ComputeBackend requireCpu(String source) {
        if (cpu == null) {
            throw new IllegalStateException("Tensor '" + source
                    + "' is planned host-resident but the CPU backend is unavailable");
        }
        return cpu;
    }

    private void inc(String key) {
        counters.computeIfAbsent(key, k -> new LongAdder()).increment();
    }

    /**
     * Whether the existing CUDA backend natively executes this quantized weight
     * (matches CudaBackend.matmulQuantized's supported types/alignment). A weight
     * the CUDA backend would internally delegate to its CPU fallback is executed
     * explicitly on the CPU backend instead, so execution counters never report a
     * CPU operation as GPU execution.
     */
    private static boolean cudaSupportsQuant(QuantizedWeight w) {
        int type = w.ggmlType();
        int in = w.cols();
        boolean q4 = type == GgufQuant.GGML_TYPE_Q4_K;
        boolean q6 = type == GgufQuant.GGML_TYPE_Q6_K;
        boolean q8 = type == GgufQuant.GGML_TYPE_Q8_0;
        boolean q5 = type == GgufQuant.GGML_TYPE_Q5_K;
        boolean q2 = type == GgufQuant.GGML_TYPE_Q2_K;
        boolean q3 = type == GgufQuant.GGML_TYPE_Q3_K;
        boolean iq4 = type == GgufQuant.GGML_TYPE_IQ4_NL;
        boolean extra = q2 || q3 || iq4;
        boolean aligned = (!extra || in % (iq4 ? 32 : 256) == 0)
                && (!q5 || in % 256 == 0);
        return (q4 || q6 || q8 || q5 || extra) && aligned;
    }

    @Override
    public FloatTensor matmulQuantized(FloatTensor x, QuantizedWeight w) {
        String source = w == null ? null : w.source();
        Optional<TensorPlacement> placementOf = placement.placementOfSource(source);
        if (placementOf.isEmpty()) {
            // Synthetic/unplanned quantized weight: explicit CPU execution, counted as unmapped.
            inc("unmapped_quantized_ops");
            return requireCpu(source).matmulQuantized(x, w);
        }
        return switch (placementOf.get()) {
            case GPU_RESIDENT -> {
                if (!cudaSupportsQuant(w)) {
                    inc("cpu_gpu_planned_unsupported_quant_ops");
                    yield requireCpu(source).matmulQuantized(x, w);
                }
                inc("gpu_resident_quantized_ops");
                yield requireGpu(source).matmulQuantized(x, w);
            }
            case HOST_RESIDENT -> {
                inc("cpu_host_resident_quantized_ops");
                yield requireCpu(source).matmulQuantized(x, w);
            }
            case EXPERT_STREAMED -> {
                if (gpu != null && placement.expertCacheBytes() > 0 && cudaSupportsQuant(w)) {
                    // Existing CudaBackend owns the bounded LRU expert/weight cache
                    // with pinning + active-use leases; dispatching here uses that cache.
                    inc("gpu_streamed_expert_ops");
                    yield gpu.matmulQuantized(x, w);
                }
                // No GPU expert cache budget (or quant type handled only by CPU):
                // execute the host-resident expert on CPU.
                inc("cpu_streamed_expert_ops");
                yield requireCpu(source).matmulQuantized(x, w);
            }
        };
    }

    private FloatTensor matmulF32(FloatTensor a, FloatTensor b, boolean stable) {
        Optional<TensorPlacement> p = placement.placementOfF32(b);
        if (p.isPresent()) {
            return switch (p.get()) {
                case GPU_RESIDENT -> {
                    inc("gpu_resident_f32_ops");
                    ComputeBackend g = requireGpu("f32-weight");
                    yield stable ? g.matmulStableWeight(a, b) : g.matmul(a, b);
                }
                case HOST_RESIDENT -> {
                    inc("cpu_host_resident_f32_ops");
                    ComputeBackend c = requireCpu("f32-weight");
                    yield stable ? c.matmulStableWeight(a, b) : c.matmul(a, b);
                }
                case EXPERT_STREAMED -> {
                    inc("gpu_streamed_f32_ops");
                    ComputeBackend g = requireGpu("f32-weight");
                    yield stable ? g.matmulStableWeight(a, b) : g.matmul(a, b);
                }
            };
        }
        inc("unmapped_f32_ops");
        ComputeBackend fallback = gpu != null ? gpu : cpu;
        return stable ? fallback.matmulStableWeight(a, b) : fallback.matmul(a, b);
    }

    @Override
    public FloatTensor matmul(FloatTensor a, FloatTensor b) {
        return matmulF32(a, b, false);
    }

    @Override
    public FloatTensor matmulStableWeight(FloatTensor a, FloatTensor b) {
        return matmulF32(a, b, true);
    }

    /** Backend used for activation-only operations (no model weight operand). */
    private ComputeBackend otherBackend() {
        if (gpu != null) {
            inc("gpu_other_ops");
            return gpu;
        }
        inc("cpu_other_ops");
        return cpu;
    }

    @Override
    public FloatTensor rmsNorm(FloatTensor x, float[] weight, float eps) {
        return otherBackend().rmsNorm(x, weight, eps);
    }

    @Override
    public FloatTensor softmaxRows(FloatTensor x) {
        return otherBackend().softmaxRows(x);
    }

    @Override
    public FloatTensor silu(FloatTensor x) {
        return otherBackend().silu(x);
    }

    @Override
    public FloatTensor siluMul(FloatTensor gate, FloatTensor up) {
        return otherBackend().siluMul(gate, up);
    }

    @Override
    public FloatTensor add(FloatTensor a, FloatTensor b) {
        return otherBackend().add(a, b);
    }

    @Override
    public FloatTensor mul(FloatTensor a, FloatTensor b) {
        return otherBackend().mul(a, b);
    }

    @Override
    public FloatTensor attention(FloatTensor q, FloatTensor k, FloatTensor v, float scale, int startPos) {
        return otherBackend().attention(q, k, v, scale, startPos);
    }

    // ------------------------------------------------------ device KV capability

    private DeviceKvBackend requireDeviceKv() {
        if (gpu instanceof DeviceKvBackend dkv && dkv.deviceKvAvailable()) {
            return dkv;
        }
        throw new IllegalStateException(
                "Device-resident KV requested but no device KV backend is available");
    }

    @Override
    public boolean deviceKvAvailable() {
        return gpu instanceof DeviceKvBackend dkv && dkv.deviceKvAvailable();
    }

    @Override
    public DeviceKvBuffer allocateDeviceKv(long bytes) {
        return requireDeviceKv().allocateDeviceKv(bytes);
    }

    @Override
    public void uploadDeviceKv(DeviceKvBuffer target, int elementOffset,
                               float[] source, int sourceOffset, int count) {
        requireDeviceKv().uploadDeviceKv(target, elementOffset, source, sourceOffset, count);
    }

    @Override
    public void copyDeviceKv(DeviceKvBuffer source, int sourceElementOffset,
                             DeviceKvBuffer target, int targetElementOffset, int count) {
        requireDeviceKv().copyDeviceKv(source, sourceElementOffset, target, targetElementOffset, count);
    }

    @Override
    public void freeDeviceKv(DeviceKvBuffer buffer) {
        if (buffer == null || buffer.isFreed()) {
            return;
        }
        if (gpu instanceof DeviceKvBackend dkv) {
            // Free is delegated even if the device is no longer available so an
            // already-closed backend can release/bless an idempotent handle.
            dkv.freeDeviceKv(buffer);
            return;
        }
        throw new IllegalStateException("No device KV backend available to free KV buffers");
    }

    @Override
    public float[] attentionDeviceKv(DeviceKvBuffer keys, DeviceKvBuffer values, float[] q,
                                     int seq, int heads, int kvHeads, int headDim,
                                     int kvLen, int pos0, float scale) {
        return requireDeviceKv().attentionDeviceKv(keys, values, q, seq, heads, kvHeads,
                headDim, kvLen, pos0, scale);
    }

    @Override
    public float[] attentionDeviceKvIndexed(DeviceKvBuffer keys, DeviceKvBuffer values,
                                            int[] indices, float[] q, int seq, int heads,
                                            int kvHeads, int headDim, int kvLen, int pos0,
                                            float scale) {
        return requireDeviceKv().attentionDeviceKvIndexed(keys, values, indices, q, seq, heads,
                kvHeads, headDim, kvLen, pos0, scale);
    }

    @Override
    public boolean supportsIndexedDeviceKv() {
        return gpu instanceof DeviceKvBackend dkv && dkv.supportsIndexedDeviceKv();
    }

    /** Actual execution counters and planned placement summary (observability). */
    public JsonObject metricsJson() {
        JsonObject out = new JsonObject();
        JsonObject c = new JsonObject();
        for (Map.Entry<String, LongAdder> e : counters.entrySet()) {
            c.put(e.getKey(), e.getValue().sum());
        }
        out.put("counters", c);
        out.put("backend", name());
        out.put("gpu_available", gpu != null);
        out.put("planned_gpu_resident_tensors", placement.count(TensorPlacement.GPU_RESIDENT));
        out.put("planned_host_resident_tensors", placement.count(TensorPlacement.HOST_RESIDENT));
        out.put("planned_expert_streamed_tensors", placement.count(TensorPlacement.EXPERT_STREAMED));
        if (gpu != null && !gpu.metrics().isEmpty()) {
            JsonObject gm = new JsonObject();
            for (Map.Entry<String, Long> e : gpu.metrics().entrySet()) {
                gm.put(e.getKey(), e.getValue());
            }
            out.put("gpu_backend_metrics", gm);
        }
        if (cpu != null && !cpu.metrics().isEmpty()) {
            JsonObject cm = new JsonObject();
            for (Map.Entry<String, Long> e : cpu.metrics().entrySet()) {
                cm.put(e.getKey(), e.getValue());
            }
            out.put("cpu_backend_metrics", cm);
        }
        return out;
    }

    @Override
    public void close() {
        RuntimeException first = null;
        if (gpu != null) {
            try {
                gpu.close();
            } catch (RuntimeException e) {
                first = e;
            }
        }
        if (cpu != null) {
            try {
                cpu.close();
            } catch (RuntimeException e) {
                if (first == null) {
                    first = e;
                } else {
                    first.addSuppressed(e);
                }
            }
        }
        if (first != null) {
            throw first;
        }
    }
}
