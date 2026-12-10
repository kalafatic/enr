package ai.enr.tests;

import ai.enr.inference.GenerationEngine;
import ai.enr.inference.sample.SamplingConfig;
import ai.enr.runtime.EnrRuntime;
import ai.enr.runtime.GpuTransformer;
import ai.enr.runtime.ModelInstance;
import ai.enr.runtime.RuntimeConfig;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import static org.junit.jupiter.api.Assertions.*;

/** Concurrent fused-GPU requests across virtual threads (gated). */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class GpuConcurrentTest {

    @Test
    void concurrentRequests() throws Exception {
        Path modelPath = Path.of(System.getProperty("enr.model.path"));
        RuntimeConfig config = RuntimeConfig.builder()
                .preferredBackend("cuda")
                .defaultMaxTokens(16)
                .maxConcurrentSessions(16)
                .requestTimeoutSeconds(120)
                .build();
        EnrRuntime runtime = new EnrRuntime(config);
        ModelInstance model = runtime.loadModel(modelPath, "cuda");
        assertTrue(((GpuTransformer) model.transformer()).fused(), "fused not active");

        int requests = 8;
        ExecutorService pool = Executors.newFixedThreadPool(requests);
        List<Callable<Boolean>> tasks = new ArrayList<>();
        for (int i = 0; i < requests; i++) {
            final int idx = i;
            tasks.add(() -> {
                var options = new EnrRuntime.InferenceOptions(16, SamplingConfig.defaults(), java.util.Set.of(), null, 120);
                var result = runtime.infer(model.id(), "The cat sat on the mat " + idx, options, null);
                return !result.failed() && result.generatedTokens() > 0;
            });
        }
        List<Future<Boolean>> futures = pool.invokeAll(tasks);
        int ok = 0;
        for (Future<Boolean> f : futures) {
            if (f.get()) ok++;
        }
        pool.shutdown();
        System.out.println("concurrent ok=" + ok + "/" + requests);
        assertEquals(requests, ok, "some concurrent requests failed");
        runtime.shutdown();
    }
}
