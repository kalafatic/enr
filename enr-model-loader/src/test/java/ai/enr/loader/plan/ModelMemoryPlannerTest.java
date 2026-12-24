package ai.enr.loader.plan;

import ai.enr.core.tensor.DType;
import ai.enr.loader.api.Architecture;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.api.ModelFormat;
import ai.enr.loader.api.TensorEntry;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ModelMemoryPlannerTest {

    private static final long MB = 1L << 20;
    private static final long GB = 1L << 30;

    private static Architecture moeArch() {
        return new Architecture()
                .family("qwen4exp")
                .vocabSize(1000)
                .dModel(2048)
                .numHeads(16)
                .numKvHeads(2)
                .numBlocks(8)
                .dff(1024)
                .maxSeqLen(32768)
                .keyLength(256)
                .valueLength(256)
                .fullAttentionInterval(4)
                .expertCount(256)
                .expertUsedCount(8)
                .expertFfnLength(512)
                .ssmInnerSize(4096)
                .ssmTimeStepRank(32);
    }

    private static TensorEntry tensor(int id, String name, long[] shape, long bytes) {
        return new TensorEntry(id, name, DType.F32, shape, 0, 0, bytes, bytes, 0, "", null);
    }

    private static LoadedModel model(Architecture arch, List<TensorEntry> tensors) {
        return new LoadedModel(ModelFormat.GGUF_V3, "3", "planner-test", 0, "", arch, null,
                java.util.Map.of(), tensors);
    }

    private static LoadedModel denseModel() {
        List<TensorEntry> tensors = new ArrayList<>();
        tensors.add(tensor(0, "token_embd.weight", new long[]{1000, 2048}, 500 * MB));
        tensors.add(tensor(1, "blk.0.attn_q.weight", new long[]{2048, 2048}, 200 * MB));
        tensors.add(tensor(2, "blk.1.ffn_down.weight", new long[]{2048, 1024}, 100 * MB));
        return model(new Architecture().family("qwen3").vocabSize(1000).dModel(2048)
                .numHeads(16).numKvHeads(2).numBlocks(2).dff(1024).maxSeqLen(32768), tensors);
    }

    private static LoadedModel moeModel() {
        List<TensorEntry> tensors = new ArrayList<>();
        tensors.add(tensor(0, "token_embd.weight", new long[]{1000, 2048}, 500 * MB));
        tensors.add(tensor(1, "blk.0.attn_q.weight", new long[]{2048, 2048}, 200 * MB));
        tensors.add(tensor(2, "blk.0.ffn_gate_exps.weight", new long[]{512, 2048, 256}, 800 * MB));
        tensors.add(tensor(3, "blk.0.ffn_up_exps.weight", new long[]{512, 2048, 256}, 800 * MB));
        tensors.add(tensor(4, "blk.0.ffn_down_exps.weight", new long[]{2048, 512, 256}, 800 * MB));
        return model(moeArch(), tensors);
    }

    @Test
    void autoSelectsFullGpuWhenEverythingFits() {
        ModelMemoryPlanner.Plan plan = ModelMemoryPlanner.planAuto(denseModel(), 4096, 1,
                64 * GB, 100 * GB, 512 * MB, 2 * GB);
        assertTrue(plan.feasible(), plan.error());
        assertEquals(ModelMemoryPlanner.PlacementPolicy.GPU_FIRST, plan.policy());
        assertEquals("FULL_GPU", plan.executionClass());
        assertEquals(plan.totalWeightBytes(), plan.gpuWeightBytes());
        assertEquals(0, plan.hostWeightBytes());
    }

    @Test
    void hybridStreamsMoeExpertsWhenVramIsLimited() {
        // Available VRAM (~3.2 GiB) is far below total weights (~4.2 GiB), host is ample.
        ModelMemoryPlanner.Plan plan = ModelMemoryPlanner.plan(moeModel(), 4096, 1,
                3200 * MB, 100 * GB, 512 * MB, 1024 * MB,
                ModelMemoryPlanner.PlacementPolicy.HYBRID);
        assertTrue(plan.feasible(), plan.error());
        assertEquals("PARTIAL_GPU", plan.executionClass());
        assertTrue(plan.gpuWeightBytes() > 0, "dense tensors must be GPU-resident");
        assertTrue(plan.hostWeightBytes() > 0, "some weights must be host-resident");
        long streamed = plan.tensors().stream()
                .filter(t -> t.placement() == ModelMemoryPlanner.TensorPlacement.EXPERT_STREAMED)
                .count();
        assertTrue(streamed > 0, "MoE experts must be streamed when they do not fit");
    }

    @Test
    void cpuFirstKeepsAllWeightsOnHost() {
        ModelMemoryPlanner.Plan plan = ModelMemoryPlanner.plan(moeModel(), 4096, 1,
                16 * GB, 100 * GB, 512 * MB, 1 * GB,
                ModelMemoryPlanner.PlacementPolicy.CPU_FIRST);
        assertTrue(plan.feasible(), plan.error());
        assertEquals(0, plan.gpuWeightBytes());
        assertEquals(plan.totalWeightBytes(), plan.hostWeightBytes());
        assertEquals("CPU_ONLY", plan.executionClass());
        assertTrue(plan.tensors().stream().allMatch(
                t -> t.placement() == ModelMemoryPlanner.TensorPlacement.HOST_RESIDENT));
    }

    @Test
    void infeasibleWhenHostMemoryIsInsufficient() {
        ModelMemoryPlanner.Plan plan = ModelMemoryPlanner.plan(moeModel(), 4096, 1,
                12 * GB, 1 * GB, 512 * MB, 1 * GB,
                ModelMemoryPlanner.PlacementPolicy.CPU_FIRST);
        assertFalse(plan.feasible());
        assertNotNull(plan.error());
        assertTrue(plan.error().toLowerCase().contains("host memory"), plan.error());
    }

    @Test
    void infeasibleWhenGpuOverheadExceedsAvailable() {
        // Available GPU smaller than reserve + KV + workspace.
        ModelMemoryPlanner.Plan plan = ModelMemoryPlanner.plan(denseModel(), 262144, 4,
                64 * MB, 100 * GB, 512 * MB, 0,
                ModelMemoryPlanner.PlacementPolicy.GPU_FIRST);
        assertFalse(plan.feasible());
        assertNotNull(plan.error());
        assertTrue(plan.error().toLowerCase().contains("gpu memory"), plan.error());
    }

    @Test
    void kvPlacementHostKeepsKvOffDevice() {
        ModelMemoryPlanner.Plan plan = ModelMemoryPlanner.plan(denseModel(), 4096, 1,
                16 * GB, 100 * GB, 512 * MB, 0,
                ModelMemoryPlanner.PlacementPolicy.HYBRID,
                ModelMemoryPlanner.KvPlacementPolicy.HOST);
        assertTrue(plan.feasible(), plan.error());
        assertEquals(ModelMemoryPlanner.KvPlacement.HOST_RESIDENT, plan.kvPlacement());
        assertEquals(0, plan.kvGpuBytes());
        assertEquals(plan.kvBytes(), plan.kvHostBytes());
        assertEquals(0, plan.kvGpuLayers());
        assertEquals(ModelMemoryPlanner.attentionLayerCount(denseModel().architecture()),
                plan.kvHostLayers());
    }

    @Test
    void kvPlacementGpuPlacesAllLayersOnDeviceWhenItFits() {
        Architecture arch = denseModel().architecture();
        long kv = ModelMemoryPlanner.estimateKvBytes(arch, 4096, 1);
        ModelMemoryPlanner.Plan plan = ModelMemoryPlanner.plan(denseModel(), 4096, 1,
                16 * GB, 100 * GB, 512 * MB, 0,
                ModelMemoryPlanner.PlacementPolicy.HYBRID,
                ModelMemoryPlanner.KvPlacementPolicy.GPU);
        assertTrue(plan.feasible(), plan.error());
        assertEquals(ModelMemoryPlanner.KvPlacement.GPU_RESIDENT, plan.kvPlacement());
        assertEquals(kv, plan.kvGpuBytes());
        assertEquals(0, plan.kvHostBytes());
        assertEquals(ModelMemoryPlanner.attentionLayerCount(arch), plan.kvGpuLayers());
        assertEquals(0, plan.kvHostLayers());
    }

    @Test
    void kvPlacementGpuIsInfeasibleWhenKvDoesNotFit() {
        // Available GPU is only slightly above reserve + workspace.
        ModelMemoryPlanner.Plan plan = ModelMemoryPlanner.plan(denseModel(), 32768, 1,
                600 * MB, 100 * GB, 512 * MB, 0,
                ModelMemoryPlanner.PlacementPolicy.HYBRID,
                ModelMemoryPlanner.KvPlacementPolicy.GPU);
        assertFalse(plan.feasible());
        assertNotNull(plan.error());
        assertTrue(plan.error().toLowerCase().contains("gpu memory"), plan.error());
    }

    @Test
    void kvPlacementHybridSplitsLayersByAvailableHeadroom() {
        Architecture arch = denseModel().architecture();
        int context = 32768;
        long perLayer = ModelMemoryPlanner.perLayerKvBytes(arch, context, 1);
        long ws = ModelMemoryPlanner.estimateWorkspaceBytes(arch, 1, context);
        long reserveFloor = 512 * MB;
        // Reserve leaves headroom for one full layer plus half a layer.
        long available = reserveFloor + ws + perLayer + perLayer / 2;
        ModelMemoryPlanner.Plan plan = ModelMemoryPlanner.plan(denseModel(), context, 1,
                available, 100 * GB, 0, 0,
                ModelMemoryPlanner.PlacementPolicy.HYBRID,
                ModelMemoryPlanner.KvPlacementPolicy.HYBRID);
        assertTrue(plan.feasible(), plan.error());
        assertEquals(ModelMemoryPlanner.KvPlacement.HYBRID, plan.kvPlacement());
        assertEquals(1, plan.kvGpuLayers());
        assertEquals(perLayer, plan.kvGpuBytes());
        assertEquals(plan.kvBytes() - perLayer, plan.kvHostBytes());
        assertEquals(ModelMemoryPlanner.attentionLayerCount(arch) - 1, plan.kvHostLayers());
    }

    @Test
    void kvPlacementAutoSelectsDeviceWhenItFitsAndFallsBackToHost() {
        ModelMemoryPlanner.Plan gpu = ModelMemoryPlanner.plan(denseModel(), 4096, 1,
                16 * GB, 100 * GB, 512 * MB, 0,
                ModelMemoryPlanner.PlacementPolicy.HYBRID,
                ModelMemoryPlanner.KvPlacementPolicy.AUTO);
        assertTrue(gpu.feasible(), gpu.error());
        assertEquals(ModelMemoryPlanner.KvPlacement.GPU_RESIDENT, gpu.kvPlacement());

        // Tiny device headroom where not even one KV layer fits -> host KV.
        Architecture arch = denseModel().architecture();
        long ws = ModelMemoryPlanner.estimateWorkspaceBytes(arch, 1, 4096);
        long available = 512 * MB + ws + 1024; // 1 KiB for KV: below one layer
        ModelMemoryPlanner.Plan host = ModelMemoryPlanner.plan(denseModel(), 4096, 1,
                available, 100 * GB, 512 * MB, 0,
                ModelMemoryPlanner.PlacementPolicy.HYBRID,
                ModelMemoryPlanner.KvPlacementPolicy.AUTO);
        assertTrue(host.feasible(), host.error());
        assertEquals(ModelMemoryPlanner.KvPlacement.HOST_RESIDENT, host.kvPlacement());
        assertEquals(0, host.kvGpuBytes());
    }

    @Test
    void kvEstimateScalesWithContextAndBatch() {
        Architecture arch = moeArch();
        long kv4k = ModelMemoryPlanner.estimateKvBytes(arch, 4096, 1);
        long kv8k = ModelMemoryPlanner.estimateKvBytes(arch, 8192, 1);
        long kv8kBatch2 = ModelMemoryPlanner.estimateKvBytes(arch, 8192, 2);
        assertEquals(kv4k * 2, kv8k);
        assertEquals(kv8k * 2, kv8kBatch2);
        assertTrue(kv4k > 0);
    }
}
