package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.DeepSeekTransformer;
import ai.enr.inference.HybridTransformer;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.NemotronHTransformer;
import ai.enr.inference.Qwen4Transformer;
import ai.enr.inference.Transformer;
import ai.enr.inference.TransformerConfig;
import ai.enr.inference.arch.ArchitectureAdapter;
import ai.enr.inference.arch.ArchitectureRegistry;
import ai.enr.loader.api.Architecture;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.gguf.GgufReader;
import ai.enr.runtime.GpuTransformer;
import ai.enr.tokenizer.EvoBpeTokenizer;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Controlled real-model CUDA benchmark harness. Gated by {@code -Denr.bench.path};
 * records load/VRAM, prefill tokens/s, TTFT, decode latency percentiles and
 * tokens/s, batch-vs-sequential (fused dense), single-vs-concurrent session
 * throughput, fallback counts and GPU kernel vs host-wall overhead.
 */
class CudaStabilizationBenchmarkTest {

    @Test
    @EnabledIfSystemProperty(named = "enr.bench.path", matches = ".+")
    void benchmark() throws Exception {
        Path path = Path.of(System.getProperty("enr.bench.path"));
        Assumptions.assumeTrue(Files.exists(path), "missing model " + path);
        String label = System.getProperty("enr.bench.label", path.getFileName().toString());
        int promptLen = Integer.getInteger("enr.bench.promptLen", 32);
        int decodeTokens = Integer.getInteger("enr.bench.decodeTokens", 8);
        int reps = Integer.getInteger("enr.bench.reps", 3);
        int concurrent = Integer.getInteger("enr.bench.concurrent", 2);
        int concurrentTokens = Integer.getInteger("enr.bench.concurrentTokens", decodeTokens);

        LoadedModel model = new GgufReader().read(path, false);
        Architecture arch = model.architecture();
        ArchitectureAdapter adapter = ArchitectureRegistry.withBuiltins()
                .find(arch.family()).orElseThrow();
        TransformerConfig config = TransformerConfig.from(arch);
        EvoBpeTokenizer tok = tokenizer(model);
        int[] prompt = buildPrompt(tok, promptLen);
        String kind = adapter.executorKind() + "/" + arch.family();

        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        try {
            long loadStart = System.nanoTime();
            Transformer t = createExecutor(arch, config, new ModelWeights(model), cuda);
            // Warm-up (includes weight upload/first forward initialization).
            runOnce(t, arch, config, prompt, Math.min(2, decodeTokens));
            double warmMs = (System.nanoTime() - loadStart) / 1e6;
            if (cuda.deviceInfo().available()) cuda.syncDevice();
            long steadyVram = cuda.allocatedVramBytes();
            System.out.printf(Locale.ROOT,
                    "BENCH BEGIN label=%s kind=%s model=%s arch=%s warmMs=%.2f steadyVramMB=%.2f%n",
                    label, kind, path.getFileName(), arch.family(), warmMs, steadyVram / (1024.0 * 1024.0));

            // Prefill timing (fresh sessions, warm weight cache).
            double[] prefillMs = new double[reps];
            for (int r = 0; r < reps; r++) {
                KVCache kv = newKv(t, arch, config);
                long t0 = System.nanoTime();
                t.forward(prompt, kv);
                prefillMs[r] = (System.nanoTime() - t0) / 1e6;
                t.releaseSession(kv);
            }
            t.releaseAllSessions();
            double prefillMed = percentile(prefillMs, 50);
            double prefillP95 = percentile(prefillMs, 95);
            System.out.printf(Locale.ROOT,
                    "BENCH PREFILL label=%s tokens=%d medianMs=%.3f p95Ms=%.3f medianTokensPerSec=%.2f ttftMs=%.3f%n",
                    label, prompt.length, prefillMed, prefillP95,
                    prompt.length * 1000.0 / Math.max(prefillMed, 1e-9), prefillMed);

            // Decode timing (single session after one prefill).
            KVCache kvDecode = newKv(t, arch, config);
            float[] logits = t.forward(prompt, kvDecode);
            double[] decodeMs = new double[decodeTokens];
            List<Integer> greedy = new ArrayList<>();
            for (int i = 0; i < decodeTokens; i++) {
                int next = argmax(logits);
                greedy.add(next);
                long t0 = System.nanoTime();
                logits = t.forward(new int[]{next}, kvDecode);
                decodeMs[i] = (System.nanoTime() - t0) / 1e6;
            }
            t.releaseSession(kvDecode);
            t.releaseAllSessions();
            double decodeMed = percentile(decodeMs, 50);
            double decodeP95 = percentile(decodeMs, 95);
            double decodeMean = mean(decodeMs);
            System.out.printf(Locale.ROOT,
                    "BENCH DECODE label=%s tokens=%d meanMs=%.3f medianMs=%.3f p95Ms=%.3f maxMs=%.3f meanTokensPerSec=%.2f greedy=%s%n",
                    label, decodeTokens, decodeMean, decodeMed, decodeP95,
                    Arrays.stream(decodeMs).max().orElse(0), 1000.0 / Math.max(decodeMean, 1e-9), greedy);

            // Batch-vs-sequential prefill throughput for fused dense executors.
            if (t instanceof GpuTransformer g && g.fused()) {
                KVCache kvSeq = newKv(t, arch, config);
                long t0 = System.nanoTime();
                g.forwardSequential(prompt, kvSeq);
                double seqMs = (System.nanoTime() - t0) / 1e6;
                t.releaseSession(kvSeq);
                System.out.printf(Locale.ROOT,
                        "BENCH BATCH_SEQ label=%s batchedMs=%.3f sequentialMs=%.3f batchedTokensPerSec=%.2f sequentialTokensPerSec=%.2f%n",
                        label, prefillMed, seqMs, prompt.length * 1000.0 / Math.max(prefillMed, 1e-9),
                        prompt.length * 1000.0 / Math.max(seqMs, 1e-9));
            } else {
                System.out.printf(Locale.ROOT,
                        "BENCH BATCH_SEQ label=%s mode=per-token-executor batchedMs=N/A sequentialMs=N/A%n", label);
            }
            t.releaseAllSessions();

            // Single-session workload (same prompt + concurrentTokens as each
            // concurrent session below, so aggregate throughput is comparable).
            long singleStart = System.nanoTime();
            runOnce(t, arch, config, prompt, concurrentTokens);
            double singleTaskMs = (System.nanoTime() - singleStart) / 1e6;
            t.releaseAllSessions();
            double singleDecodeTps = concurrentTokens * 1000.0 / Math.max(singleTaskMs, 1e-9);

            // Concurrent-session workload (each session: prefill + concurrentTokens).
            ExecutorService pool = Executors.newFixedThreadPool(concurrent);
            CountDownLatch go = new CountDownLatch(1);
            List<Future<Double>> futures = new ArrayList<>();
            List<Double> concurrentLatencies = Collections.synchronizedList(new ArrayList<>());
            for (int i = 0; i < concurrent; i++) {
                futures.add(pool.submit(() -> {
                    go.await();
                    long t0 = System.nanoTime();
                    try {
                        runOnce(t, arch, config, prompt, concurrentTokens);
                        return (System.nanoTime() - t0) / 1e6;
                    } finally {
                        // session already released inside runOnce
                    }
                }));
            }
            go.countDown();
            long concStart = System.nanoTime();
            for (Future<Double> f : futures) {
                concurrentLatencies.add(f.get(300, TimeUnit.SECONDS));
            }
            double concWallMs = (System.nanoTime() - concStart) / 1e6;
            pool.shutdownNow();
            t.releaseAllSessions();
            double concTps = concurrent * concurrentTokens * 1000.0 / Math.max(concWallMs, 1e-9);
            System.out.printf(Locale.ROOT,
                    "BENCH CONCURRENCY label=%s sessions=%d tokensPerSession=%d singleTaskMs=%.2f singleDecodeTokensPerSec=%.2f "
                            + "concurrentWallMs=%.2f concurrentDecodeTokensPerSec=%.2f latencyP50Ms=%.2f latencyP95Ms=%.2f%n",
                    label, concurrent, concurrentTokens, singleTaskMs, singleDecodeTps, concWallMs,
                    concTps, percentile(concurrentLatencies.stream().mapToDouble(Double::doubleValue).toArray(), 50),
                    percentile(concurrentLatencies.stream().mapToDouble(Double::doubleValue).toArray(), 95));

            // GPU kernel vs host-wall overhead for one prefill + one decode token.
            t.releaseAllSessions();
            if (cuda.deviceInfo().available()) cuda.syncDevice();
            long steadyVram2 = cuda.allocatedVramBytes();
            cuda.beginKernelProfile();
            KVCache profKv = newKv(t, arch, config);
            long profStart = System.nanoTime();
            float[] profLogits = t.forward(prompt, profKv);
            int next = argmax(profLogits);
            profLogits = t.forward(new int[]{next}, profKv);
            double profWallMs = (System.nanoTime() - profStart) / 1e6;
            Map<String, double[]> profile = cuda.endKernelProfile();
            t.releaseSession(profKv);
            t.releaseAllSessions();
            double kernelMs = 0, launchHostMs = 0, calls = 0;
            for (double[] st : profile.values()) {
                calls += st[0];
                kernelMs += st[1];
                launchHostMs += st[2];
            }
            double nonKernelMs = Math.max(0, profWallMs - kernelMs);
            System.out.printf(Locale.ROOT,
                    "BENCH OVERHEAD label=%s kernelLaunches=%.0f kernelMs=%.3f launchHostMs=%.3f "
                            + "nonKernelWallMs=%.3f totalWallMs=%.3f nonKernelPercent=%.1f%n",
                    label, calls, kernelMs, launchHostMs, nonKernelMs, profWallMs,
                    100.0 * nonKernelMs / Math.max(profWallMs, 1e-9));

            Map<String, Long> fallbacks = fallbacks(t);
            if (cuda.deviceInfo().available()) cuda.syncDevice();
            long endVram = cuda.allocatedVramBytes();
            System.out.printf(Locale.ROOT,
                    "BENCH DONE label=%s fallbacks=%s steadyVramMB=%.2f endVramMB=%.2f peakVramMB=%.2f%n",
                    label, fallbacks, steadyVram2 / (1024.0 * 1024.0), endVram / (1024.0 * 1024.0),
                    cuda.peakAllocatedVramBytes() / (1024.0 * 1024.0));
            assertEquals(0L, fallbacks.values().stream().mapToLong(Long::longValue).sum(),
                    label + " recorded CPU fallbacks: " + fallbacks);
            assertEquals(steadyVram2, endVram, label + " VRAM not reclaimed after benchmark");

            cuda.close();
            assertEquals(0L, cuda.allocatedVramBytes(), label + " VRAM not released on close");
        } finally {
            try { cuda.close(); } catch (RuntimeException ignored) {}
            model.releaseHostCaches();
        }
    }

    private static Map<String, Long> fallbacks(Transformer t) {
        if (t instanceof GpuTransformer g) return g.cpuFallbackCounts();
        if (t instanceof HybridTransformer h) return h.cpuFallbackCounts();
        if (t instanceof Qwen4Transformer q) return q.cpuFallbackCounts();
        if (t instanceof NemotronHTransformer n) return n.cpuFallbackCounts();
        if (t instanceof DeepSeekTransformer d) return d.cpuFallbackCounts();
        return Map.of();
    }

    private static EvoBpeTokenizer tokenizer(LoadedModel model) {
        var ti = model.tokenizer();
        return new EvoBpeTokenizer(ti.tokenToId(), ti.bosTokenId(), ti.eosTokenId(),
                ti.unkTokenId(), ti.padTokenId(), ti.merges(), ti.tokenTypes(),
                ti.preTokenizer(), ti.addSpacePrefix());
    }

    private static Transformer createExecutor(Architecture arch, TransformerConfig config,
                                              ModelWeights weights, CudaBackend cuda) {
        ArchitectureAdapter adapter = ArchitectureRegistry.withBuiltins()
                .find(arch.family()).orElseThrow();
        return switch (adapter.executorKind()) {
            case STANDARD -> new GpuTransformer(config, weights, cuda,
                    adapter.denseTransformerLayout(), adapter.denseTransformerSpec(arch));
            case HYBRID -> new HybridTransformer(arch, config, weights, cuda);
            case NEMOTRON_H -> new NemotronHTransformer(arch, config, weights, cuda);
            case QWEN4 -> new Qwen4Transformer(arch, config, weights, cuda);
            case DEEPSEEK -> new DeepSeekTransformer(arch, config, weights, cuda);
        };
    }

    private static KVCache newKv(Transformer t, Architecture arch, TransformerConfig config) {
        if (t instanceof Qwen4Transformer q) {
            return new KVCache(q.trunkLayerCount(), arch.numKvHeads(), arch.keyLength(), 2048);
        }
        return new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(),
                Math.max(config.maxSeqLen(), 256));
    }

    private static int[] buildPrompt(EvoBpeTokenizer tok, int length) {
        StringBuilder text = new StringBuilder();
        String sentence = "The quick brown fox jumps over the lazy dog while measuring "
                + "deterministic inference latency, throughput and numerical consistency. ";
        while (true) {
            text.append(sentence);
            int[] ids = tok.encodeToArray(text.toString());
            if (ids.length >= length) return Arrays.copyOf(ids, length);
        }
    }

    private static void runOnce(Transformer t, Architecture arch, TransformerConfig config,
                                int[] prompt, int tokens) {
        KVCache kv = newKv(t, arch, config);
        try {
            float[] logits = t.forward(prompt, kv);
            for (int i = 0; i < tokens; i++) {
                int next = argmax(logits);
                if (i + 1 < tokens) logits = t.forward(new int[]{next}, kv);
            }
        } finally {
            t.releaseSession(kv);
        }
    }

    private static int argmax(float[] v) {
        int best = 0;
        for (int i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
        return best;
    }

    private static double mean(double[] v) {
        double s = 0;
        for (double x : v) s += x;
        return s / v.length;
    }

    private static double percentile(double[] v, double p) {
        double[] c = v.clone();
        Arrays.sort(c);
        int idx = (int) Math.min(c.length - 1, Math.ceil(p / 100.0 * c.length) - 1);
        return c[Math.max(0, idx)];
    }
}
