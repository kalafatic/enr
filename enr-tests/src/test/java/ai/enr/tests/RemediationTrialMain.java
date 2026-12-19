package ai.enr.tests;

import ai.enr.inference.sample.SamplingConfig;
import ai.enr.runtime.EnrRuntime;
import ai.enr.runtime.ModelInstance;
import ai.enr.runtime.RuntimeConfig;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;

/**
 * Child-process helper for fresh-process real-GPU trials (initialization and
 * simultaneous first requests). Launched by CriticalRemediationHeavyGpuTest.
 */
public final class RemediationTrialMain {
    private RemediationTrialMain() {}

    public static void main(String[] args) throws Exception {
        String mode = args[0];
        Path modelPath = Path.of(args[1]);
        RuntimeConfig cfg = RuntimeConfig.builder()
                .preferredBackend("cuda")
                .allowCudaFallback(false)
                .defaultMaxTokens(8)
                .maxConcurrentSessions(32)
                .requestTimeoutSeconds(120)
                .build();
        EnrRuntime runtime = new EnrRuntime(cfg);
        try {
            ModelInstance model = runtime.loadModel(modelPath, "trial-model", "cuda");
            if (!model.fused()) {
                throw new IllegalStateException("fused CUDA path not active");
            }
            if ("fresh".equals(mode)) {
                var r = runtime.infer(model.id(), "Hello", options(4), null);
                if (r.failed() || r.generatedTokens() <= 0) {
                    throw new IllegalStateException("first inference failed: " + r.error());
                }
                System.out.println("FRESH_TRIAL_OK path=" + model.executionPath()
                        + " tokens=" + r.generatedTokens() + " prefill_ms=" + r.prefillMs());
            } else if ("concurrent".equals(mode)) {
                int level = Integer.parseInt(args[2]);
                CountDownLatch ready = new CountDownLatch(level);
                CountDownLatch go = new CountDownLatch(1);
                ExecutorService pool = Executors.newVirtualThreadPerTaskExecutor();
                List<Future<String>> futures = new ArrayList<>();
                for (int i = 0; i < level; i++) {
                    final int id = i;
                    futures.add(pool.submit(() -> {
                        ready.countDown();
                        go.await(10, TimeUnit.SECONDS);
                        var r = runtime.infer(model.id(), "The capital of France is " + id,
                                options(4), null);
                        if (r.failed() || r.generatedTokens() <= 0) {
                            return "ERROR:" + r.error();
                        }
                        return "OK:" + r.generatedTokens();
                    }));
                }
                if (!ready.await(10, TimeUnit.SECONDS)) {
                    throw new IllegalStateException("workers not ready");
                }
                go.countDown();
                int ok = 0;
                List<String> failures = new ArrayList<>();
                for (Future<String> f : futures) {
                    String s = f.get(120, TimeUnit.SECONDS);
                    if (s.startsWith("OK:")) ok++;
                    else failures.add(s);
                }
                pool.shutdown();
                if (ok != level) {
                    throw new IllegalStateException("concurrent trial failures: " + failures);
                }
                System.out.println("CONCURRENT_TRIAL_OK level=" + level + " ok=" + ok);
            } else {
                throw new IllegalArgumentException("unknown mode: " + mode);
            }
            runtime.unloadModel(model.id(), false);
        } finally {
            runtime.shutdown();
        }
    }

    private static EnrRuntime.InferenceOptions options(int maxTokens) {
        return new EnrRuntime.InferenceOptions(maxTokens,
                new SamplingConfig(0f, 1f, 0, 1f, 0f, 0f, 42L),
                Set.of(), null, 120);
    }
}
