package ai.enr.runtime;

import ai.enr.core.json.JsonObject;
import ai.enr.inference.hybrid.HybridComputeBackend;
import org.junit.jupiter.api.Test;

import java.nio.file.Path;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Failure recovery and lifecycle matrix for the hybrid runtime: infeasible
 * partial allocation rollback, cancellation during loading, force unload with
 * an active generation (pending device work), and repeated load/infer/unload
 * cycles with device KV metrics/leases returning to a clean state.
 */
class HybridRecoveryTest {

    private static final Path MODELS = Path.of("src/test/resources/models").toAbsolutePath();

    private static RuntimeConfig hybridConfig() {
        return RuntimeConfig.builder()
                .addModelDirectory(MODELS)
                .preferredBackend("hybrid")
                .maxConcurrentSessions(4)
                .defaultMaxTokens(8)
                .build();
    }

    @Test
    void infeasibleHybridLoadRollsBackBackendAndLeavesRuntimeClean() throws Exception {
        System.setProperty("enr.hybrid.gpuBudgetBytes", "1");
        RuntimeConfig cfg = hybridConfig();
        EnrRuntime runtime = new EnrRuntime(cfg);
        try {
            Path tiny = MODELS.resolve("tiny-evo.gguf");
            IllegalStateException err = assertThrows(IllegalStateException.class,
                    () -> runtime.loadModel(tiny));
            assertTrue(err.getMessage().contains("cannot be loaded"), err.getMessage());
            assertTrue(runtime.models().list().isEmpty(), "failed load must not register a model");
            System.clearProperty("enr.hybrid.gpuBudgetBytes");

            ModelInstance loaded = runtime.loadModel(tiny);
            assertTrue(loaded.memoryPlan().feasible(), loaded.memoryPlan().error());
            var res = runtime.infer("tiny-evo", "token_4 token_5",
                    EnrRuntime.InferenceOptions.defaults(), null);
            assertFalse(res.failed(), "reload after infeasible load failed: " + res.error());
            runtime.unloadModel("tiny-evo", false);
            assertTrue(runtime.models().list().isEmpty());
        } finally {
            System.clearProperty("enr.hybrid.gpuBudgetBytes");
            runtime.shutdown();
        }
    }

    @Test
    void infeasibleHostAllocationRejectsLoadAndLeavesRuntimeClean() throws Exception {
        RuntimeConfig cfg = RuntimeConfig.builder()
                .addModelDirectory(MODELS)
                .preferredBackend("hybrid")
                .cpuMemoryLimitBytes(1024L)
                .maxConcurrentSessions(2)
                .defaultMaxTokens(4)
                .build();
        EnrRuntime runtime = new EnrRuntime(cfg);
        try {
            Path tiny = MODELS.resolve("tiny-evo.gguf");
            IllegalStateException err = assertThrows(IllegalStateException.class,
                    () -> runtime.loadModel(tiny));
            assertTrue(err.getMessage().toLowerCase().contains("host memory"), err.getMessage());
            assertTrue(runtime.models().list().isEmpty());
        } finally {
            runtime.shutdown();
        }
    }

    @Test
    void cancelledLoadAbortsBeforeRegistrationAndCanBeRetried() throws Exception {
        RuntimeConfig cfg = hybridConfig();
        EnrRuntime runtime = new EnrRuntime(cfg);
        Path tiny = MODELS.resolve("tiny-evo.gguf");
        try {
            Thread.currentThread().interrupt();
            assertThrows(java.util.concurrent.CancellationException.class,
                    () -> runtime.loadModel(tiny));
            assertTrue(runtime.models().list().isEmpty(), "cancelled load must not register a model");
        } finally {
            Thread.interrupted(); // clear interrupted status for retry
        }
        try {
            ModelInstance loaded = runtime.loadModel(tiny);
            assertNotNull(loaded.memoryPlan());
            var res = runtime.infer("tiny-evo", "token_4",
                    EnrRuntime.InferenceOptions.defaults(), null);
            assertFalse(res.failed(), "retry after cancelled load failed: " + res.error());
            runtime.unloadModel("tiny-evo", false);
        } finally {
            runtime.shutdown();
        }
    }

    @Test
    void forceUnloadWithActiveGenerationReleasesDeviceKvAndAllowsReload() throws Exception {
        RuntimeConfig cfg = hybridConfig();
        EnrRuntime runtime = new EnrRuntime(cfg);
        Path tiny = MODELS.resolve("tiny-evo.gguf");
        try {
            ModelInstance inst = runtime.loadModel(tiny);
            var defaults = EnrRuntime.InferenceOptions.defaults();
            CountDownLatch started = new CountDownLatch(1);
            var options = new EnrRuntime.InferenceOptions(16, defaults.sampling(),
                    defaults.stopTokenIds(), null, null);
            var handle = runtime.inferStream("tiny-evo", "token_4 token_5", options, (id, piece) -> {
                started.countDown();
                try {
                    Thread.sleep(250);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            });
            assertTrue(started.await(10, TimeUnit.SECONDS), "generation did not start");
            runtime.unloadModel("tiny-evo", true);
            var result = handle.future().get(30, TimeUnit.SECONDS);
            assertNotNull(result);
            assertTrue(inst.awaitClosed(30_000), "force unload did not close the model instance");
            if (inst.backend() instanceof HybridComputeBackend hybrid) {
                JsonObject bm = hybrid.metricsJson().getObject("gpu_backend_metrics");
                if (bm != null) {
                    assertEquals(0L, bm.getLong("device_kv_active_buffers", -1),
                            "active generation unload left device KV buffers live: " + bm);
                }
            }
            assertTrue(runtime.models().list().isEmpty());

            ModelInstance reloaded = runtime.loadModel(tiny);
            var again = runtime.infer("tiny-evo", "token_4 token_5",
                    EnrRuntime.InferenceOptions.defaults(), null);
            assertFalse(again.failed(), "reload after forced unload failed: " + again.error());
            runtime.unloadModel("tiny-evo", false);
            assertTrue(runtime.models().list().isEmpty());
        } finally {
            runtime.shutdown();
        }
    }

    @Test
    void repeatedHybridLoadInferUnloadCyclesReleaseKvAndDeviceMemory() throws Exception {
        RuntimeConfig cfg = hybridConfig();
        EnrRuntime runtime = new EnrRuntime(cfg);
        Path tiny = MODELS.resolve("tiny-evo.gguf");
        try {
            for (int cycle = 0; cycle < 3; cycle++) {
                ModelInstance inst = runtime.loadModel(tiny);
                var res = runtime.infer("tiny-evo", "token_4 token_5",
                        EnrRuntime.InferenceOptions.defaults(), null);
                assertFalse(res.failed(), "cycle " + cycle + " failed: " + res.error());
                if (inst.backend() instanceof HybridComputeBackend hybrid) {
                    JsonObject m = hybrid.metricsJson();
                    JsonObject bm = m.getObject("gpu_backend_metrics");
                    if (bm != null) {
                        assertEquals(0L, bm.getLong("device_kv_active_buffers", -1),
                                "cycle " + cycle + " leaked device KV buffers: " + bm);
                        assertEquals(bm.getLong("device_kv_allocations", 0),
                                bm.getLong("device_kv_frees", -1),
                                "cycle " + cycle + " allocated/freed device KV mismatch: " + bm);
                        assertEquals(0L, bm.getLong("quantized_weight_cache_leases", -1),
                                "cycle " + cycle + " left active weight leases: " + bm);
                    }
                    JsonObject counters = m.getObject("counters");
                    if (counters != null) {
                        assertEquals(0L, counters.getLong("gpu_streamed_expert_ops", 0));
                    }
                }
                runtime.unloadModel("tiny-evo", false);
                assertTrue(runtime.models().list().isEmpty(), "cycle " + cycle + " did not unload");
                if (inst.backend() instanceof HybridComputeBackend hybrid) {
                    JsonObject bm = hybrid.metricsJson().getObject("gpu_backend_metrics");
                    if (bm != null) {
                        assertEquals(0L, bm.getLong("device_kv_active_buffers", -1),
                                "cycle " + cycle + " device KV live after unload: " + bm);
                        assertEquals(0L, bm.getLong("allocated_vram_bytes", 0),
                                "cycle " + cycle + " VRAM not returned after unload: " + bm);
                    }
                }
            }
        } finally {
            runtime.shutdown();
        }
    }
}
