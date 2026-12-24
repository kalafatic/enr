package ai.enr.inference.hybrid;

import ai.enr.compute.ComputeBackend;
import ai.enr.compute.DeviceInfo;
import ai.enr.compute.DeviceType;
import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.loader.plan.ModelMemoryPlanner.TensorPlacement;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Placement-aware dispatch of {@link HybridComputeBackend} (fake CPU/GPU backends). */
class HybridComputeBackendTest {

    private static final class FakeBackend implements ComputeBackend {
        final String id;
        final DeviceType type;
        final List<String> calls = new ArrayList<>();

        FakeBackend(String id, DeviceType type) {
            this.id = id;
            this.type = type;
        }

        @Override public String name() { return id; }
        @Override public DeviceInfo deviceInfo() {
            return new DeviceInfo(0, type, id, 1L << 30, 1L << 30, "test", true);
        }
        @Override public FloatTensor matmul(FloatTensor a, FloatTensor b) {
            calls.add(id + ":matmul"); return FloatTensor.of(new float[]{1}, 1, 1);
        }
        @Override public FloatTensor matmulStableWeight(FloatTensor a, FloatTensor b) {
            calls.add(id + ":matmulStable"); return FloatTensor.of(new float[]{1}, 1, 1);
        }
        @Override public FloatTensor matmulQuantized(FloatTensor x, QuantizedWeight w) {
            calls.add(id + ":quant:" + w.source());
            return FloatTensor.of(new float[(int) x.shape()[0] * w.rows()], (int) x.shape()[0], w.rows());
        }
        @Override public FloatTensor rmsNorm(FloatTensor x, float[] weight, float eps) { calls.add(id + ":norm"); return x; }
        @Override public FloatTensor softmaxRows(FloatTensor x) { calls.add(id + ":softmax"); return x; }
        @Override public FloatTensor silu(FloatTensor x) { return x; }
        @Override public FloatTensor siluMul(FloatTensor g, FloatTensor u) { calls.add(id + ":siluMul"); return u; }
        @Override public FloatTensor add(FloatTensor a, FloatTensor b) { return a; }
        @Override public FloatTensor mul(FloatTensor a, FloatTensor b) { return a; }
        @Override public FloatTensor attention(FloatTensor q, FloatTensor k, FloatTensor v, float s, int p) {
            calls.add(id + ":attention"); return q;
        }
        @Override public Map<String, Long> metrics() {
            return Map.of(id + "_metric", 7L);
        }
    }

    private static QuantizedWeight weight(String source) {
        // 2x256 Q4_K weight (CUDA-supported quant) carrying tensor identity.
        int rows = 2, cols = 256;
        long bytes = GgufQuant.rowSizeBytes(GgufQuant.GGML_TYPE_Q4_K, (long) rows * cols);
        return new QuantizedWeight(GgufQuant.GGML_TYPE_Q4_K, rows, cols, new byte[(int) bytes])
                .withSource(source);
    }

    private static QuantizedWeight f16Weight(String source) {
        return new QuantizedWeight(GgufQuant.GGML_TYPE_F16, 2, 4, new byte[16]).withSource(source);
    }

    private static FloatTensor x() {
        return FloatTensor.of(new float[256], 1, 256);
    }

    @Test
    void gpuResidentQuantizedRoutesToGpu() {
        FakeBackend gpu = new FakeBackend("gpu", DeviceType.CUDA);
        FakeBackend cpu = new FakeBackend("cpu", DeviceType.CPU);
        HybridPlacementContext ctx = HybridPlacementContext.of(
                Map.of("blk.0.attn_q.weight", TensorPlacement.GPU_RESIDENT));
        HybridComputeBackend hybrid = new HybridComputeBackend(gpu, cpu, ctx);

        hybrid.matmulQuantized(x(), weight("blk.0.attn_q.weight"));

        assertEquals(List.of("gpu:quant:blk.0.attn_q.weight"), gpu.calls);
        assertTrue(cpu.calls.isEmpty());
        assertEquals(1L, hybrid.metricsJson().getObject("counters").getLong("gpu_resident_quantized_ops", 0));
    }

    @Test
    void hostResidentQuantizedRoutesToCpu() {
        FakeBackend gpu = new FakeBackend("gpu", DeviceType.CUDA);
        FakeBackend cpu = new FakeBackend("cpu", DeviceType.CPU);
        HybridPlacementContext ctx = HybridPlacementContext.of(
                Map.of("blk.0.attn_q.weight", TensorPlacement.HOST_RESIDENT));
        HybridComputeBackend hybrid = new HybridComputeBackend(gpu, cpu, ctx);

        hybrid.matmulQuantized(x(), weight("blk.0.attn_q.weight"));

        assertEquals(List.of("cpu:quant:blk.0.attn_q.weight"), cpu.calls);
        assertTrue(gpu.calls.isEmpty());
    }

    @Test
    void streamedExpertRoutesToGpuCachePath() {
        FakeBackend gpu = new FakeBackend("gpu", DeviceType.CUDA);
        FakeBackend cpu = new FakeBackend("cpu", DeviceType.CPU);
        HybridPlacementContext ctx = HybridPlacementContext.of(
                Map.of("blk.0.ffn_up_exps.weight", TensorPlacement.EXPERT_STREAMED));
        HybridComputeBackend hybrid = new HybridComputeBackend(gpu, cpu, ctx);

        hybrid.matmulQuantized(x(), weight("blk.0.ffn_up_exps.weight"));

        assertEquals(List.of("gpu:quant:blk.0.ffn_up_exps.weight"), gpu.calls);
        assertEquals(1L, hybrid.metricsJson().getObject("counters").getLong("gpu_streamed_expert_ops", 0));
    }

    @Test
    void gpuPlannedWeightThrowsWhenCudaUnavailable() {
        FakeBackend cpu = new FakeBackend("cpu", DeviceType.CPU);
        HybridPlacementContext ctx = HybridPlacementContext.of(
                Map.of("blk.0.attn_q.weight", TensorPlacement.GPU_RESIDENT));
        HybridComputeBackend hybrid = new HybridComputeBackend(null, cpu, ctx);

        IllegalStateException e = assertThrows(IllegalStateException.class,
                () -> hybrid.matmulQuantized(x(), weight("blk.0.attn_q.weight")));
        assertTrue(e.getMessage().contains("CUDA backend is unavailable"), e.getMessage());
        assertTrue(cpu.calls.isEmpty(), "must not silently run a GPU-planned weight on CPU");
    }

    @Test
    void streamedExpertRunsOnCpuWhenGpuExpertCacheDisabled() {
        FakeBackend gpu = new FakeBackend("gpu", DeviceType.CUDA);
        FakeBackend cpu = new FakeBackend("cpu", DeviceType.CPU);
        HybridPlacementContext ctx = HybridPlacementContext.of(
                Map.of("blk.0.ffn_up_exps.weight", TensorPlacement.EXPERT_STREAMED), 0L);
        HybridComputeBackend hybrid = new HybridComputeBackend(gpu, cpu, ctx);

        hybrid.matmulQuantized(x(), weight("blk.0.ffn_up_exps.weight"));

        assertEquals(List.of("cpu:quant:blk.0.ffn_up_exps.weight"), cpu.calls);
        assertTrue(gpu.calls.isEmpty());
        assertEquals(1L, hybrid.metricsJson().getObject("counters").getLong("cpu_streamed_expert_ops", 0));
    }

    @Test
    void unsupportedCudaQuantExecutesOnCpuExplicitly() {
        FakeBackend gpu = new FakeBackend("gpu", DeviceType.CUDA);
        FakeBackend cpu = new FakeBackend("cpu", DeviceType.CPU);
        HybridPlacementContext ctx = HybridPlacementContext.of(
                Map.of("blk.0.attn_q.weight", TensorPlacement.GPU_RESIDENT));
        HybridComputeBackend hybrid = new HybridComputeBackend(gpu, cpu, ctx);
        // F16 is not natively executed by CudaBackend.matmulQuantized.
        hybrid.matmulQuantized(FloatTensor.of(new float[4], 1, 4), f16Weight("blk.0.attn_q.weight"));
        assertEquals(List.of("cpu:quant:blk.0.attn_q.weight"), cpu.calls);
        assertTrue(gpu.calls.isEmpty());
        assertTrue(hybrid.metricsJson().getObject("counters")
                .getLong("cpu_gpu_planned_unsupported_quant_ops", 0) == 1L);
    }

    @Test
    void metricsIncludeBackendMetrics() {
        FakeBackend gpu = new FakeBackend("gpu", DeviceType.CUDA);
        FakeBackend cpu = new FakeBackend("cpu", DeviceType.CPU);
        HybridComputeBackend hybrid = new HybridComputeBackend(gpu, cpu,
                HybridPlacementContext.of(Map.of("w", TensorPlacement.GPU_RESIDENT)));
        assertEquals(7L, hybrid.metricsJson().getObject("gpu_backend_metrics")
                .getLong("gpu_metric", 0));
        assertEquals(7L, hybrid.metricsJson().getObject("cpu_backend_metrics")
                .getLong("cpu_metric", 0));
    }

    @Test
    void f32WeightsRouteByRegisteredIdentity() {
        FakeBackend gpu = new FakeBackend("gpu", DeviceType.CUDA);
        FakeBackend cpu = new FakeBackend("cpu", DeviceType.CPU);
        HybridPlacementContext ctx = HybridPlacementContext.of(Map.of(
                "blk.0.attn_output.weight", TensorPlacement.HOST_RESIDENT,
                "output.weight", TensorPlacement.GPU_RESIDENT));
        HybridComputeBackend hybrid = new HybridComputeBackend(gpu, cpu, ctx);
        FloatTensor hostW = FloatTensor.of(new float[4], 1, 4);
        FloatTensor gpuW = FloatTensor.of(new float[4], 1, 4);
        ctx.registerF32("blk.0.attn_output.weight", hostW);
        ctx.registerF32("output.weight", gpuW);

        hybrid.matmulStableWeight(x(), hostW);
        hybrid.matmulStableWeight(x(), gpuW);

        assertEquals(List.of("cpu:matmulStable"), cpu.calls);
        assertEquals(List.of("gpu:matmulStable"), gpu.calls);
    }

    @Test
    void activationOpsRunOnGpuWhenPresentElseCpu() {
        FakeBackend gpu = new FakeBackend("gpu", DeviceType.CUDA);
        FakeBackend cpu = new FakeBackend("cpu", DeviceType.CPU);
        HybridComputeBackend hybrid = new HybridComputeBackend(gpu, cpu,
                HybridPlacementContext.of(Map.of()));
        hybrid.rmsNorm(x(), new float[4], 1e-6f);
        assertEquals(List.of("gpu:norm"), gpu.calls);
        assertTrue(cpu.calls.isEmpty());

        HybridComputeBackend cpuOnly = new HybridComputeBackend(null, cpu,
                HybridPlacementContext.of(Map.of()));
        cpuOnly.rmsNorm(x(), new float[4], 1e-6f);
        assertEquals(List.of("cpu:norm"), cpu.calls);
    }
}
