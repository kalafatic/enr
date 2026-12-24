package ai.enr.runtime;

import ai.enr.core.json.JsonObject;
import ai.enr.inference.hybrid.HybridComputeBackend;
import ai.enr.inference.session.InferenceSession;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.plan.ModelMemoryPlanner;
import org.junit.jupiter.api.Test;

import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Loads a real GGUF through the hybrid-planned path and runs inference. */
class HybridLoadTest {

    @Test
    void loadsThroughHybridPlanRunsInferenceAndReloads() throws Exception {
        Path modelsDir = Path.of("src/test/resources/models").toAbsolutePath();
        RuntimeConfig config = RuntimeConfig.builder()
                .addModelDirectory(modelsDir)
                .preferredBackend("hybrid")
                .maxConcurrentSessions(4)
                .defaultMaxTokens(16)
                .build();
        EnrRuntime runtime = new EnrRuntime(config);
        try {
            ModelInstance instance = runtime.loadModel(modelsDir.resolve("tiny-evo.gguf"));
            assertNotNull(instance.memoryPlan(), "hybrid load must retain the effective memory plan");
            assertTrue(instance.memoryPlan().feasible(), instance.memoryPlan().error());
            assertTrue(instance.memoryPlan().totalWeightBytes() > 0);
            assertFalse(instance.memoryPlan().tensors().isEmpty());
            assertTrue(instance.backend().name().startsWith("hybrid[")
                    || instance.backend() instanceof ai.enr.inference.hybrid.HybridComputeBackend,
                    "expected hybrid backend, got " + instance.backend().name());
            assertNotNull(instance.transformer().weights());

            var result = runtime.infer("tiny-evo", "token_4 token_5 token_6",
                    EnrRuntime.InferenceOptions.defaults(), null);
            assertFalse(result.text().endsWith("ERROR"), "inference failed: " + result.text()
                    + " reason=" + result.reason());

            runtime.unloadModel("tiny-evo", false);
            assertEquals(0, runtime.models().list().size(), "model must be unloaded");

            ModelInstance reloaded = runtime.loadModel(modelsDir.resolve("tiny-evo.gguf"));
            assertNotNull(reloaded.memoryPlan());
            assertTrue(reloaded.memoryPlan().feasible());
            var result2 = runtime.infer("tiny-evo", "token_4 token_5 token_6",
                    EnrRuntime.InferenceOptions.defaults(), null);
            assertFalse(result2.text().endsWith("ERROR"), "reload inference failed: " + result2.reason());
        } finally {
            runtime.shutdown();
        }
    }

    @Test
    void kvPlacementPolicyChangesActualStorageAndPreservesOutput() throws Exception {
        Path modelsDir = Path.of("src/test/resources/models").toAbsolutePath();
        Path path = modelsDir.resolve("tiny-evo.gguf");
        String prompt = "token_4 token_5 token_6";

        // ---- Host-resident KV policy ----
        System.setProperty("enr.hybrid.kvPlacement", "host");
        java.util.List<Integer> hostTokens;
        try {
            RuntimeConfig config = RuntimeConfig.builder()
                    .addModelDirectory(modelsDir)
                    .preferredBackend("hybrid")
                    .maxConcurrentSessions(4)
                    .defaultMaxTokens(4)
                    .build();
            EnrRuntime runtime = new EnrRuntime(config);
            try {
                ModelInstance inst = runtime.loadModel(path);
                assertEquals(ModelMemoryPlanner.KvPlacement.HOST_RESIDENT, inst.kvPlacement());
                assertEquals(0, inst.memoryPlan().kvGpuBytes());
                InferenceSession session = runtime.createSession("tiny-evo");
                var options = new EnrRuntime.InferenceOptions(4,
                        ai.enr.inference.sample.SamplingConfig.defaults(), java.util.Set.of(),
                        session.id(), null);
                var res = runtime.infer("tiny-evo", prompt, options, null);
                assertFalse(res.failed(), "host-KV inference failed: " + res.error());
                hostTokens = res.tokenIds();
                JsonObject kv = session.kvCache().metrics();
                assertEquals("HOST_RESIDENT", kv.getString("placement"));
                assertEquals(0L, kv.getLong("gpu_bytes", -1));
                assertTrue(kv.getLong("host_bytes", 0) > 0);
                assertTrue(kv.getLong("allocated_bytes", 0) > 0);
                runtime.deleteSession(session.id());
                runtime.unloadModel("tiny-evo", false);
            } finally {
                runtime.shutdown();
            }
        } finally {
            System.clearProperty("enr.hybrid.kvPlacement");
        }

        // ---- GPU-resident KV policy ----
        System.setProperty("enr.hybrid.kvPlacement", "gpu");
        try {
            RuntimeConfig config = RuntimeConfig.builder()
                    .addModelDirectory(modelsDir)
                    .preferredBackend("hybrid")
                    .maxConcurrentSessions(4)
                    .defaultMaxTokens(4)
                    .build();
            EnrRuntime runtime = new EnrRuntime(config);
            try {
                ModelInstance inst = runtime.loadModel(path);
                if (!(inst.backend() instanceof ai.enr.compute.DeviceKvBackend dkv
                        && dkv.deviceKvAvailable())) {
                    return; // CUDA/device KV unavailable on this host
                }
                assertEquals(ModelMemoryPlanner.KvPlacement.GPU_RESIDENT, inst.kvPlacement());
                assertTrue(inst.memoryPlan().kvGpuBytes() > 0);
                InferenceSession session = runtime.createSession("tiny-evo");
                var options = new EnrRuntime.InferenceOptions(4,
                        ai.enr.inference.sample.SamplingConfig.defaults(), java.util.Set.of(),
                        session.id(), null);
                var res = runtime.infer("tiny-evo", prompt, options, null);
                assertFalse(res.failed(), "device-KV inference failed: " + res.error());
                assertEquals(hostTokens, res.tokenIds(),
                        "host and device KV placement must produce identical tokens");
                JsonObject kv = session.kvCache().metrics();
                assertEquals("GPU_RESIDENT", kv.getString("placement"));
                assertTrue(kv.getLong("gpu_bytes", 0) > 0);
                assertEquals(0L, kv.getLong("host_bytes", -1));
                assertTrue(kv.getLong("gpu_layers", 0) > 0);

                HybridComputeBackend hybrid = (HybridComputeBackend) inst.backend();
                JsonObject gpuMetrics = hybrid.metricsJson().getObject("gpu_backend_metrics");
                assertTrue(gpuMetrics.getLong("device_kv_allocations", 0) > 0,
                        "device KV allocation must be measured: " + gpuMetrics);
                assertTrue(gpuMetrics.getLong("device_kv_uploads", 0) > 0,
                        "device KV uploads must be measured: " + gpuMetrics);
                assertTrue(gpuMetrics.getLong("device_kv_upload_bytes", 0) > 0);
                assertTrue(gpuMetrics.getLong("device_kv_active_buffers", 0) > 0,
                        "device KV buffers live while session exists");
                runtime.deleteSession(session.id());
                JsonObject after = hybrid.metricsJson().getObject("gpu_backend_metrics");
                assertEquals(0L, after.getLong("device_kv_active_buffers", -1),
                        "session removal must release device KV buffers");
                assertEquals(0L, after.getLong("device_kv_active_bytes", -1));
                runtime.unloadModel("tiny-evo", false);
            } finally {
                runtime.shutdown();
            }
        } finally {
            System.clearProperty("enr.hybrid.kvPlacement");
        }
    }

    @Test
    void configuredPlacementPoliciesSelectRealWeightAndKvPlacement() throws Exception {
        Path modelsDir = Path.of("src/test/resources/models").toAbsolutePath();
        Path path = modelsDir.resolve("tiny-evo.gguf");

        // CPU_FIRST: all weights and KV on host; no GPU backend attached.
        RuntimeConfig cpuFirstCfg = RuntimeConfig.builder()
                .addModelDirectory(modelsDir)
                .preferredBackend("cpu")
                .placementPolicy("cpu_first")
                .maxConcurrentSessions(2)
                .defaultMaxTokens(4)
                .build();
        EnrRuntime cpuFirstRuntime = new EnrRuntime(cpuFirstCfg);
        try {
            ModelInstance inst = cpuFirstRuntime.loadModel(path);
            assertEquals(ModelMemoryPlanner.PlacementPolicy.CPU_FIRST,
                    inst.memoryPlan().policy());
            assertEquals(0, inst.memoryPlan().gpuWeightBytes());
            assertEquals(inst.memoryPlan().totalWeightBytes(), inst.memoryPlan().hostWeightBytes());
            assertEquals(ModelMemoryPlanner.KvPlacement.HOST_RESIDENT,
                    inst.memoryPlan().kvPlacement());
            assertTrue(inst.backend().name().startsWith("hybrid[no-gpu+"),
                    "CPU_FIRST must not attach a GPU backend: " + inst.backend().name());
            var res = cpuFirstRuntime.infer("tiny-evo", "token_4 token_5",
                    EnrRuntime.InferenceOptions.defaults(), null);
            assertFalse(res.failed(), "CPU_FIRST inference failed: " + res.error());
            cpuFirstRuntime.unloadModel("tiny-evo", false);
        } finally {
            cpuFirstRuntime.shutdown();
        }

        // GPU_FIRST: all weights placed on GPU when the device has capacity.
        RuntimeConfig gpuFirstCfg = RuntimeConfig.builder()
                .addModelDirectory(modelsDir)
                .preferredBackend("cpu")
                .placementPolicy("gpu_first")
                .maxConcurrentSessions(2)
                .defaultMaxTokens(4)
                .build();
        EnrRuntime gpuFirstRuntime = new EnrRuntime(gpuFirstCfg);
        try {
            ModelInstance inst = gpuFirstRuntime.loadModel(path);
            assertEquals(ModelMemoryPlanner.PlacementPolicy.GPU_FIRST,
                    inst.memoryPlan().policy());
            assertEquals(inst.memoryPlan().totalWeightBytes(),
                    inst.memoryPlan().gpuWeightBytes());
            assertEquals("FULL_GPU", inst.memoryPlan().executionClass());
            var res = gpuFirstRuntime.infer("tiny-evo", "token_4 token_5",
                    EnrRuntime.InferenceOptions.defaults(), null);
            assertFalse(res.failed(), "GPU_FIRST inference failed: " + res.error());
            gpuFirstRuntime.unloadModel("tiny-evo", false);
        } finally {
            gpuFirstRuntime.shutdown();
        }

        // AUTO: selects the fitting policy from actual device capacity.
        RuntimeConfig autoCfg = RuntimeConfig.builder()
                .addModelDirectory(modelsDir)
                .preferredBackend("cpu")
                .placementPolicy("auto")
                .maxConcurrentSessions(2)
                .defaultMaxTokens(4)
                .build();
        EnrRuntime autoRuntime = new EnrRuntime(autoCfg);
        try {
            ModelInstance inst = autoRuntime.loadModel(path);
            // AUTO resolves to the fitting effective policy (GPU_FIRST here).
            assertTrue(inst.memoryPlan().feasible());
            assertEquals(ModelMemoryPlanner.PlacementPolicy.GPU_FIRST,
                    inst.memoryPlan().policy());
            assertEquals("FULL_GPU", inst.memoryPlan().executionClass());
            autoRuntime.unloadModel("tiny-evo", false);
        } finally {
            autoRuntime.shutdown();
        }
    }

    @Test
    void mixedCpuGpuPlacementExecutesRealInference() throws Exception {
        Path modelsDir = Path.of("src/test/resources/models").toAbsolutePath();
        Path path = modelsDir.resolve("tiny-evo.gguf");
        LoadedModel lm = ModelSources.open(path);
        int context = Math.min(lm.architecture().maxSeqLen(), 4096);
        if (context <= 0) {
            context = 4096;
        }
        long reserve = 512L << 20;
        long kv = ModelMemoryPlanner.estimateKvBytes(lm.architecture(), context, 1);
        long ws = ModelMemoryPlanner.estimateWorkspaceBytes(lm.architecture(), 1, context);
        long cap = reserve + kv + ws + Math.max(1L, lm.weightBytes() / 2);
        System.setProperty("enr.hybrid.gpuBudgetBytes", Long.toString(cap));
        RuntimeConfig config = RuntimeConfig.builder()
                .addModelDirectory(modelsDir)
                .preferredBackend("hybrid")
                .maxConcurrentSessions(4)
                .defaultMaxTokens(16)
                .build();
        EnrRuntime runtime = new EnrRuntime(config);
        try {
            ModelInstance inst = runtime.loadModel(path);
            ModelMemoryPlanner.Plan plan = inst.memoryPlan();
            assertNotNull(plan);
            assertTrue(plan.feasible(), plan.error());
            assertTrue(plan.gpuWeightBytes() > 0, "expected GPU-resident tensors: " + plan.toJson());
            assertTrue(plan.hostWeightBytes() > 0, "expected host-resident tensors: " + plan.toJson());
            assertEquals("PARTIAL_GPU", plan.executionClass());

            var result = runtime.infer("tiny-evo", "token_4 token_5 token_6",
                    EnrRuntime.InferenceOptions.defaults(), null);
            assertFalse(result.text().endsWith("ERROR"), "mixed-placement inference failed: "
                    + result.reason());

            runtime.unloadModel("tiny-evo", false);
            assertEquals(0, runtime.models().list().size());
        } finally {
            System.clearProperty("enr.hybrid.gpuBudgetBytes");
            runtime.shutdown();
        }
    }
}
