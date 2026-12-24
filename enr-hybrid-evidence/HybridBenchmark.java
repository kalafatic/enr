import ai.enr.core.json.Json;
import ai.enr.core.json.JsonObject;
import ai.enr.inference.hybrid.HybridComputeBackend;
import ai.enr.inference.sample.SamplingConfig;
import ai.enr.runtime.*;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

public class HybridBenchmark {
    private static final long MB = 1024L * 1024L;

    public static void main(String[] a) throws Exception {
        Path modelPath = Path.of(a[0]);
        String id = a[1];
        String prompt = a[2];
        int maxTokens = Integer.parseInt(a[3]);
        int context = Integer.parseInt(a[4]);
        String kvPlacement = a[5];
        long expertCache = Long.parseLong(a[6]);
        long reserve = Long.parseLong(a[7]);
        String[] policies = a[8].split(",");

        for (String policy : policies) {
            runOne(modelPath, id, prompt, maxTokens, context, kvPlacement, expertCache, reserve,
                    policy.trim());
        }
    }

    private static void runOne(Path modelPath, String id, String prompt, int maxTokens,
                               int context, String kvPlacement, long expertCache, long reserve,
                               String policy) throws Exception {
        RuntimeConfig.Builder b = RuntimeConfig.builder()
                .preferredBackend("cpu")
                .maxConcurrentSessions(2)
                .defaultMaxTokens(maxTokens)
                .hybridContextTokens(context)
                .gpuReserveBytes(reserve)
                .expertCacheBytes(expertCache)
                .kvPlacement(kvPlacement);
        if ("cuda".equals(policy) || "cpu".equals(policy)) {
            b.preferredBackend(policy).placementPolicy("");
        } else {
            b.placementPolicy(policy);
        }
        EnrRuntime runtime = new EnrRuntime(b.build());
        Sampler sampler = new Sampler();
        sampler.start();
        try {
            long vramBefore = gpuUsedMiB();
            long rssBefore = currentRssMiB();
            long t0 = System.nanoTime();
            ModelInstance inst = runtime.loadModel(modelPath, id, null);
            long loadMs = (System.nanoTime() - t0) / 1_000_000L;
            long loadPeakRss = sampler.peakRss();
            long loadPeakGpuAfterLoad = sampler.peakGpu();

            SamplingConfig greedy = new SamplingConfig(0f, 1f, 0, 1f, 0f, 0f, 42L);
            var session = runtime.createSession(id);
            var options = new EnrRuntime.InferenceOptions(maxTokens, greedy, Set.of(),
                    session.id(), 600);
            long t1 = System.nanoTime();
            var result = runtime.infer(id, prompt, options, null);
            long inferWallMs = (System.nanoTime() - t1) / 1_000_000L;
            JsonObject kvMetrics = session.kvCache().metrics();
            JsonObject backendMetrics = new JsonObject();
            if (inst.backend() instanceof HybridComputeBackend h) {
                backendMetrics = h.metricsJson();
            }
            runtime.deleteSession(session.id());

            JsonObject plan = new JsonObject();
            if (inst.memoryPlan() != null) {
                var p = inst.memoryPlan();
                plan.put("policy", p.policy().name());
                plan.put("execution_class", p.executionClass());
                plan.put("gpu_weight_bytes", p.gpuWeightBytes());
                plan.put("host_weight_bytes", p.hostWeightBytes());
                plan.put("expert_cache_bytes", p.expertCacheBytes());
                plan.put("kv_bytes", p.kvBytes());
                plan.put("kv_placement", p.kvPlacement().name());
                plan.put("kv_gpu_bytes", p.kvGpuBytes());
                plan.put("kv_host_bytes", p.kvHostBytes());
                plan.put("kv_gpu_layers", p.kvGpuLayers());
                plan.put("kv_host_layers", p.kvHostLayers());
                plan.put("context_length", p.contextLength());
                plan.put("batch_size", p.batchSize());
                plan.put("estimated_peak_gpu_bytes", p.estimatedPeakGpuBytes());
                plan.put("estimated_peak_host_bytes", p.estimatedPeakHostBytes());
            }
            long t2 = System.nanoTime();
            runtime.unloadModel(id, true);
            long unloadMs = (System.nanoTime() - t2) / 1_000_000L;
            Thread.sleep(300);
            long vramAfter = gpuUsedMiB();
            long rssAfter = currentRssMiB();
            sampler.stopNow();
            long peakGpu = sampler.peakGpu();
            long peakRss = sampler.peakRss();

            JsonObject out = new JsonObject();
            out.put("model", id);
            out.put("policy_requested", policy);
            out.put("backend", inst.backend().name());
            out.put("plan", plan);
            out.put("kv", kvMetrics);
            out.put("backend_metrics", backendMetrics);
            out.put("load_ms", loadMs);
            out.put("infer_wall_ms", inferWallMs);
            out.put("prefill_ms", result.prefillMs());
            out.put("decode_ms", result.decodeMs());
            out.put("ttft_ms", result.ttftMs());
            out.put("prompt_tokens", result.promptTokens());
            out.put("generated_tokens", result.generatedTokens());
            out.put("reason", result.reason().name());
            out.put("error", result.error() == null ? "" : result.error());
            out.put("text", result.text());
            out.put("tokens", result.tokenIds().toString());
            out.put("prefill_tokens_per_second", result.prefillMs() > 0
                    ? result.promptTokens() * 1000.0 / result.prefillMs() : 0.0);
            out.put("decode_tokens_per_second", result.decodeMs() > 0
                    ? Math.max(0, result.generatedTokens() - 1) * 1000.0 / result.decodeMs() : 0.0);
            out.put("unload_ms", unloadMs);
            out.put("vram_before_mib", vramBefore);
            out.put("vram_peak_load_mib", loadPeakGpuAfterLoad);
            out.put("vram_peak_mib", peakGpu);
            out.put("vram_after_unload_mib", vramAfter);
            out.put("host_rss_before_mib", rssBefore);
            out.put("host_rss_peak_load_mib", loadPeakRss);
            out.put("host_rss_peak_mib", peakRss);
            out.put("host_rss_after_unload_mib", rssAfter);
            System.out.println("BENCH_RESULT " + Json.write(out, false));
        } catch (Throwable e) {
            JsonObject err = new JsonObject();
            err.put("model", id);
            err.put("policy_requested", policy);
            err.put("error", e.toString());
            System.out.println("BENCH_FAILED " + Json.write(err, false));
            e.printStackTrace(System.out);
        } finally {
            sampler.stopNow();
            try { runtime.shutdown(); } catch (RuntimeException ignored) {}
        }
    }

    private static long gpuUsedMiB() {
        try {
            Process p = new ProcessBuilder("nvidia-smi", "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits").redirectErrorStream(true).start();
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            try (InputStream in = p.getInputStream()) { in.transferTo(out); }
            p.waitFor();
            String s = out.toString().trim();
            return Long.parseLong(s.split("\\n")[0].trim());
        } catch (Exception e) {
            return -1;
        }
    }

    private static long currentRssMiB() {
        try {
            for (String line : Files.readAllLines(Path.of("/proc/self/status"))) {
                if (line.startsWith("VmRSS:")) {
                    return Long.parseLong(line.replaceAll("[^0-9]", "")) / 1024L;
                }
            }
        } catch (Exception ignored) {}
        return -1;
    }

    private static final class Sampler {
        private final AtomicBoolean running = new AtomicBoolean(true);
        private final AtomicLong peakGpu = new AtomicLong(-1);
        private final AtomicLong peakRss = new AtomicLong(-1);
        private final Thread thread;

        Sampler() {
            thread = new Thread(() -> {
                while (running.get()) {
                    long g = gpuUsedMiB();
                    if (g > 0) peakGpu.accumulateAndGet(g, Math::max);
                    long r = currentRssMiB();
                    if (r > 0) peakRss.accumulateAndGet(r, Math::max);
                    try { Thread.sleep(100); } catch (InterruptedException e) { return; }
                }
            }, "bench-sampler");
            thread.setDaemon(true);
        }

        void start() { thread.start(); }
        void stopNow() {
            running.set(false);
            thread.interrupt();
        }
        long peakGpu() { return peakGpu.get(); }
        long peakRss() { return peakRss.get(); }
    }
}
