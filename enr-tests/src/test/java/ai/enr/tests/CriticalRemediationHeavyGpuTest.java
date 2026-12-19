package ai.enr.tests;

import ai.enr.inference.sample.SamplingConfig;
import ai.enr.runtime.EnrRuntime;
import ai.enr.runtime.ModelInstance;
import ai.enr.runtime.RuntimeConfig;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.concurrent.Callable;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Heavy real-RTX-5070-Ti verification scenarios. Run explicitly with
 * {@code -Denr.model.path=... -Denr.remediation.heavy=true}. Not part of the
 * default reactor because it performs 100 load/unload cycles, 20 fresh-process
 * initialization trials, 30 fresh-process concurrent-first-request trials and
 * 400 sustained concurrency requests.
 */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
@EnabledIfSystemProperty(named = "enr.remediation.heavy", matches = "true")
class CriticalRemediationHeavyGpuTest {

    private static Path modelPath() {
        return Path.of(System.getProperty("enr.model.path"));
    }

    private static RuntimeConfig config() {
        return RuntimeConfig.builder()
                .preferredBackend("cuda")
                .allowCudaFallback(false)
                .defaultMaxTokens(16)
                .maxConcurrentSessions(64)
                .requestTimeoutSeconds(120)
                .build();
    }

    private static EnrRuntime.InferenceOptions options(int maxTokens) {
        return new EnrRuntime.InferenceOptions(maxTokens,
                new SamplingConfig(0f, 1f, 0, 1f, 0f, 0f, 42L),
                Set.of(), null, 120);
    }

    private static String testClasspath() {
        String cp = System.getProperty("surefire.test.class.path");
        if (cp == null || cp.isBlank()) cp = System.getProperty("java.class.path");
        return cp;
    }

    private static String javaBinary() {
        return Path.of(System.getProperty("java.home"), "bin", "java").toString();
    }

    private static String runTrial(String mode, String level, int timeoutSeconds) throws Exception {
        List<String> cmd = new ArrayList<>();
        cmd.add(javaBinary());
        cmd.add("--enable-native-access=ALL-UNNAMED");
        cmd.add("-Xmx4g");
        cmd.add("-cp");
        cmd.add(testClasspath());
        cmd.add("ai.enr.tests.RemediationTrialMain");
        cmd.add(mode);
        cmd.add(modelPath().toString());
        if (level != null) cmd.add(level);
        Process p = new ProcessBuilder(cmd).redirectErrorStream(true).start();
        String output = new String(p.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
        if (!p.waitFor(timeoutSeconds, TimeUnit.SECONDS)) {
            p.destroyForcibly();
            fail("trial timed out: " + mode + " " + level + "\n" + output);
        }
        assertEquals(0, p.exitValue(), "trial failed: " + mode + " " + level + "\n" + output);
        return output.trim();
    }

    @Test
    void test1_twentyFreshProcessInitializationTrials() throws Exception {
        long start = System.nanoTime();
        for (int trial = 0; trial < 20; trial++) {
            String out = runTrial("fresh", null, 120);
            assertTrue(out.contains("FRESH_TRIAL_OK"),
                    "trial " + trial + " missing success marker: " + out);
            System.out.println("[fresh-init] trial " + (trial + 1) + "/20: " + out.lines()
                    .filter(l -> l.contains("FRESH_TRIAL_OK")).findFirst().orElse(out));
        }
        double seconds = (System.nanoTime() - start) / 1e9;
        System.out.println("[fresh-init] 20/20 fresh-process trials PASS in " + String.format("%.2f", seconds) + "s");
    }

    @Test
    void test2_concurrentFirstRequestsInFreshProcesses() throws Exception {
        for (int level : new int[]{2, 4, 8}) {
            for (int round = 0; round < 10; round++) {
                String out = runTrial("concurrent", String.valueOf(level), 120);
                assertTrue(out.contains("CONCURRENT_TRIAL_OK level=" + level + " ok=" + level),
                        "level " + level + " round " + round + " failed: " + out);
            }
            System.out.println("[concurrent-first] level=" + level + " 10/10 fresh-process trials PASS");
        }
    }

    @Test
    void test3_sustainedConcurrencyOneTwoFourEightHundredRequestsEach() throws Exception {
        EnrRuntime runtime = new EnrRuntime(config());
        try {
            ModelInstance model = runtime.loadModel(modelPath(), "sustained-model", "cuda");
            for (int level : new int[]{1, 2, 4, 8}) {
                int requests = 100;
                ExecutorService pool = Executors.newFixedThreadPool(level);
                List<Callable<String>> tasks = new ArrayList<>();
                for (int i = 0; i < requests; i++) {
                    final int id = i;
                    tasks.add(() -> {
                        long t0 = System.nanoTime();
                        var r = runtime.infer(model.id(), "Request " + id + ": The capital of France is",
                                options(16), null);
                        long ms = (System.nanoTime() - t0) / 1_000_000L;
                        if (r.failed() || r.generatedTokens() <= 0) {
                            return "ERROR:" + r.error();
                        }
                        return "OK:" + ms;
                    });
                }
                long start = System.nanoTime();
                List<Future<String>> futures = pool.invokeAll(tasks);
                int ok = 0;
                List<Long> latencies = new ArrayList<>();
                List<String> failures = new ArrayList<>();
                for (Future<String> f : futures) {
                    String s = f.get(180, TimeUnit.SECONDS);
                    if (s.startsWith("OK:")) {
                        ok++;
                        latencies.add(Long.parseLong(s.substring(3)));
                    } else {
                        failures.add(s);
                    }
                }
                pool.shutdown();
                double wallSec = (System.nanoTime() - start) / 1e9;
                assertEquals(requests, ok, "level " + level + " failures: " + failures);
                latencies.sort(Long::compare);
                long sum = latencies.stream().mapToLong(Long::longValue).sum();
                System.out.printf(java.util.Locale.US,
                        "[sustained] concurrency=%d requests=%d success=%d wall_s=%.3f aggregate_req_s=%.2f "
                                + "latency_ms(min/median/p95/max)=%d/%.1f/%d/%d%n",
                        level, requests, ok, wallSec, requests / wallSec,
                        latencies.get(0), (double) latencies.get(latencies.size() / 2),
                        latencies.get((int) (0.95 * (latencies.size() - 1))), latencies.get(latencies.size() - 1));
            }
            runtime.unloadModel(model.id(), false);
        } finally {
            runtime.shutdown();
        }
    }

    @Test
    void test5_hundredLoadInferUnloadReloadCycles() throws Exception {
        EnrRuntime runtime = new EnrRuntime(config());
        try {
            long start = System.nanoTime();
            long baselineMiB = gpuMemoryUsedMiB();
            long minCheckpoint = Long.MAX_VALUE;
            long maxCheckpoint = 0L;
            for (int cycle = 0; cycle < 100; cycle++) {
                ModelInstance model = runtime.loadModel(modelPath(), "cycle-model", "cuda");
                assertTrue(model.fused(), "cycle " + cycle + " not fused");
                assertTrue(model.backend() instanceof ai.enr.compute.cuda.CudaBackend cb && cb.isReady(),
                        "cycle " + cycle + " backend not ready at load");
                var r = runtime.infer(model.id(), "Hello", options(4), null);
                assertFalse(r.failed(), "cycle " + cycle + " first inference failed: " + r.error());
                assertTrue(r.generatedTokens() > 0, "cycle " + cycle + " generated 0 tokens");
                runtime.unloadModel(model.id(), false);
                assertNull(runtime.models().get(model.id()), "cycle " + cycle + " model still registered");
                if (cycle == 0 || (cycle + 1) % 10 == 0) {
                    long mem = gpuMemoryUsedMiB();
                    minCheckpoint = Math.min(minCheckpoint, mem);
                    maxCheckpoint = Math.max(maxCheckpoint, mem);
                    System.out.println("[reload] cycles completed=" + (cycle + 1)
                            + " gpu_mem_after_unload_mib=" + mem + " baseline_mib=" + baselineMiB);
                }
            }
            double sec = (System.nanoTime() - start) / 1e9;
            long drift = maxCheckpoint - minCheckpoint;
            System.out.printf(java.util.Locale.US,
                    "[reload] 100/100 load-infer-unload-reload cycles PASS in %.2fs (%.2fs/cycle); "
                            + "gpu_mem_after_unload(checkpoint min/max)=%d/%d MiB drift=%d MiB baseline=%d MiB%n",
                    sec, sec / 100.0, minCheckpoint, maxCheckpoint, drift, baselineMiB);
            assertTrue(drift <= 300,
                    "GPU memory grew across load/unload checkpoints by " + drift + " MiB: "
                            + minCheckpoint + " -> " + maxCheckpoint);
        } finally {
            runtime.shutdown();
        }
    }

    private static long gpuMemoryUsedMiB() {
        try {
            Process p = new ProcessBuilder("nvidia-smi",
                    "--query-gpu=memory.used", "--format=csv,noheader,nounits")
                    .redirectErrorStream(true).start();
            String out = new String(p.getInputStream().readAllBytes()).trim();
            p.waitFor();
            return Long.parseLong(out.split("\\R")[0].trim());
        } catch (Exception e) {
            return -1L;
        }
    }
}
