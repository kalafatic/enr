package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.Transformer;
import ai.enr.inference.TransformerConfig;
import ai.enr.inference.arch.ArchitectureAdapter;
import ai.enr.inference.arch.ArchitectureRegistry;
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
import java.util.List;
import java.util.Locale;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Diagnostic investigation of batched-prefill vs token-by-token CUDA numerical
 * differences on real models. Prints per-layer first-divergence data, logits
 * relRMS/maxAbs, top-1/top-5, greedy sequences, and short/long context results.
 * Gated by {@code -Denr.diag.path}; intended for evidence collection.
 */
class NumericalConsistencyDiagnosticsTest {

    private static final int[] PROMPT_GEMMA2 = {2, 651, 6037, 576, 6081, 603};
    private static final int[] PROMPT_NEMOTRON = {2, 1401, 5614, 1299, 6451, 1336};
    private static final int[] PROMPT_QWEN3 = {785, 6722, 315, 9625, 374};
    private static final int[] PROMPT_GEMMA3 = {2, 818, 5279, 529, 7001, 563};
    private static final int[] PROMPT_PHI2 = {464, 3139, 286, 4881, 318};
    private static final int[] PROMPT_PHI3 = {1, 450, 7483, 310, 3444, 338};
    private static final int[] PROMPT_GEMMA = {2, 714, 6037, 576, 6081, 603};

    @Test
    @EnabledIfSystemProperty(named = "enr.diag.path", matches = ".+")
    void investigateBatchedVsSequential() throws Exception {
        Path path = Path.of(System.getProperty("enr.diag.path"));
        Assumptions.assumeTrue(Files.exists(path), "missing model " + path);
        int longLen = Integer.getInteger("enr.diag.long", 96);

        LoadedModel model = new GgufReader().read(path, false);
        var arch = model.architecture();
        ArchitectureAdapter adapter = ArchitectureRegistry.withBuiltins()
                .find(arch.family()).orElseThrow();
        TransformerConfig config = TransformerConfig.from(arch);
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        try {
            GpuTransformer gpu = new GpuTransformer(config, new ModelWeights(model), cuda,
                    adapter.denseTransformerLayout(), adapter.denseTransformerSpec(arch));
            assertTrue(gpu.fused(), "not fused: " + gpu.fallbackReason());
            gpu.ensureReadyForInference();

            int[] shortPrompt = shortPromptForFamily(model, arch.family());
            System.out.println("DIAG model=" + path.getFileName() + " family=" + arch.family()
                    + " shortTokens=" + shortPrompt.length + " longLen=" + longLen);

            KVCache kvSnapB = newKv(config);
            KVCache kvSnapS = newKv(config);
            try {
                float[][] snapB = gpu.forwardLayerSnapshots(shortPrompt, kvSnapB, true);
                float[][] snapS = gpu.forwardLayerSnapshots(shortPrompt, kvSnapS, false);
                int dModel = config.dModel();
                double firstLayerOver1e6 = -1;
                double firstLayerOver1e4 = -1;
                double firstLayerOver1e3 = -1;
                for (int l = 0; l < snapB.length; l++) {
                    double rel = relRms(snapB[l], snapS[l]);
                    double maxDiff = maxAbsDiff(snapB[l], snapS[l]);
                    double tok0Rel = relRms(
                            Arrays.copyOfRange(snapB[l], 0, dModel),
                            Arrays.copyOfRange(snapS[l], 0, dModel));
                    if (firstLayerOver1e6 < 0 && rel > 1e-6) firstLayerOver1e6 = l;
                    if (firstLayerOver1e4 < 0 && rel > 1e-4) firstLayerOver1e4 = l;
                    if (firstLayerOver1e3 < 0 && rel > 1e-3) firstLayerOver1e3 = l;
                    System.out.printf(Locale.ROOT,
                            "DIAG layer=%d relRms=%.6e maxAbsDiff=%.6e token0RelRms=%.6e%n",
                            l, rel, maxDiff, tok0Rel);
                }
                System.out.printf(Locale.ROOT,
                        "DIAG firstDivergence rel>1e-6=%s rel>1e-4=%s rel>1e-3=%s%n",
                        firstLayerOver1e6, firstLayerOver1e4, firstLayerOver1e3);
            } catch (UnsupportedOperationException e) {
                System.out.println("DIAG layerSnapshots=N/A reason=" + e.getMessage());
            } finally {
                gpu.releaseSession(kvSnapB);
                gpu.releaseSession(kvSnapS);
            }

            KVCache kvB = newKv(config);
            KVCache kvS = newKv(config);
            float[] batchedLogits = gpu.forward(shortPrompt, kvB);
            float[] seqLogits = gpu.forwardSequential(shortPrompt, kvS);
            Transformer cpu = new Transformer(config, new ModelWeights(model), new CpuBackend(1),
                    adapter.denseTransformerLayout(), adapter.denseTransformerSpec(arch));
            KVCache kvC = newKv(config);
            float[] cpuLogits = cpu.forward(shortPrompt, kvC);
            reportLogits("SHORT batched-vs-seq", batchedLogits, seqLogits);
            reportLogits("SHORT batched-vs-cpu", batchedLogits, cpuLogits);
            reportLogits("SHORT seq-vs-cpu", seqLogits, cpuLogits);

            double[] shortTimes = timedForward(gpu, shortPrompt, 5, true);
            double[] shortSeqTimes = timedForward(gpu, shortPrompt, 3, false);
            System.out.printf(Locale.ROOT,
                    "DIAG SHORT_BENCH prefillBatchedMedianMs=%.3f prefillSeqMedianMs=%.3f%n",
                    median(shortTimes), median(shortSeqTimes));
            double[] decodeTimes = timedDecode(gpu, shortPrompt, 8);
            System.out.printf(Locale.ROOT,
                    "DIAG SHORT_BENCH decodeMeanMs=%.3f decodeMedianMs=%.3f decodeP95Ms=%.3f decodeTokensPerSec=%.2f%n",
                    mean(decodeTimes), median(decodeTimes), percentile(decodeTimes, 95),
                    1000.0 / Math.max(mean(decodeTimes), 1e-9));

            List<Integer> greedyB = greedySequence(gpu, shortPrompt, 8, true);
            List<Integer> greedyS = greedySequence(gpu, shortPrompt, 8, false);
            System.out.println("DIAG greedy batched=" + greedyB + " sequential=" + greedyS
                    + " equal=" + greedyB.equals(greedyS));
            assertEquals(argmax(batchedLogits), argmax(seqLogits), "short argmax mismatch");
            assertEquals(argmax(batchedLogits), argmax(cpuLogits), "short CPU argmax mismatch");
            gpu.releaseSession(kvB);
            gpu.releaseSession(kvS);
            gpu.releaseSession(kvC);

            int[] longPrompt = buildLongPrompt(model, longLen);
            KVCache kvLB = newKv(config);
            KVCache kvLS = newKv(config);
            long t0 = System.nanoTime();
            float[] longBatched = gpu.forward(longPrompt, kvLB);
            double bMs = (System.nanoTime() - t0) / 1e6;
            long t1 = System.nanoTime();
            float[] longSeq = gpu.forwardSequential(longPrompt, kvLS);
            double sMs = (System.nanoTime() - t1) / 1e6;
            System.out.printf(Locale.ROOT,
                    "DIAG LONG len=%d batchedMs=%.2f sequentialMs=%.2f%n",
                    longPrompt.length, bMs, sMs);
            reportLogits("LONG batched-vs-seq", longBatched, longSeq);
            List<Integer> longGreedyB = greedySequence(gpu, longPrompt, 4, true);
            List<Integer> longGreedyS = greedySequence(gpu, longPrompt, 4, false);
            System.out.println("DIAG LONG greedy batched=" + longGreedyB
                    + " sequential=" + longGreedyS + " equal=" + longGreedyB.equals(longGreedyS));
            assertEquals(argmax(longBatched), argmax(longSeq), "long argmax mismatch");
            gpu.releaseSession(kvLB);
            gpu.releaseSession(kvLS);
            assertTrue(gpu.cpuFallbackCounts().isEmpty(),
                    "fused path recorded CPU fallbacks: " + gpu.cpuFallbackCounts());
            gpu.releaseAllSessions();
            assertEquals(0, gpu.liveSessionCount(), "session leak");
        } finally {
            cuda.close();
            model.releaseHostCaches();
        }
    }

    private static KVCache newKv(TransformerConfig config) {
        return new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(),
                Math.max(config.maxSeqLen(), 512));
    }

    private static int[] shortPromptForFamily(LoadedModel model, String family) {
        return switch (family) {
            case "gemma2" -> PROMPT_GEMMA2;
            case "nemotron" -> PROMPT_NEMOTRON;
            case "qwen3" -> PROMPT_QWEN3;
            case "gemma3" -> PROMPT_GEMMA3;
            case "phi2" -> PROMPT_PHI2;
            case "phi3" -> PROMPT_PHI3;
            case "gemma" -> PROMPT_GEMMA;
            default -> {
                var ti = model.tokenizer();
                EvoBpeTokenizer tok = new EvoBpeTokenizer(ti.tokenToId(), ti.bosTokenId(),
                        ti.eosTokenId(), ti.unkTokenId(), ti.padTokenId(), ti.merges(),
                        ti.tokenTypes(), ti.preTokenizer(), ti.addSpacePrefix());
                int[] ids = tok.encodeToArray("The capital of France is");
                yield ids.length > 0 ? ids : new int[]{1};
            }
        };
    }

    private static int[] buildLongPrompt(LoadedModel model, int length) {
        var ti = model.tokenizer();
        EvoBpeTokenizer tok = new EvoBpeTokenizer(ti.tokenToId(), ti.bosTokenId(),
                ti.eosTokenId(), ti.unkTokenId(), ti.padTokenId(), ti.merges(),
                ti.tokenTypes(), ti.preTokenizer());
        StringBuilder text = new StringBuilder();
        String sentence = "The quick brown fox jumps over the lazy dog while measuring "
                + "deterministic inference latency and numerical accuracy. ";
        while (true) {
            text.append(sentence);
            int[] ids = tok.encodeToArray(text.toString());
            if (ids.length >= length) {
                return Arrays.copyOf(ids, length);
            }
        }
    }

    private static List<Integer> greedySequence(GpuTransformer gpu, int[] prompt, int steps,
                                                boolean batchedPrefill) {
        KVCache kv = newKv(gpu.config());
        float[] logits = batchedPrefill ? gpu.forward(prompt, kv)
                : gpu.forwardSequential(prompt, kv);
        List<Integer> out = new ArrayList<>();
        for (int i = 0; i < steps; i++) {
            int tok = argmax(logits);
            out.add(tok);
            if (i + 1 < steps) {
                logits = gpu.forward(new int[]{tok}, kv);
            }
        }
        gpu.releaseSession(kv);
        return out;
    }

    private static double[] timedForward(GpuTransformer gpu, int[] prompt, int reps,
                                         boolean batched) {
        // Warm up once.
        KVCache warm = newKv(gpu.config());
        if (batched) gpu.forward(prompt, warm);
        else gpu.forwardSequential(prompt, warm);
        gpu.releaseSession(warm);
        double[] times = new double[reps];
        for (int r = 0; r < reps; r++) {
            KVCache kv = newKv(gpu.config());
            long t0 = System.nanoTime();
            if (batched) gpu.forward(prompt, kv);
            else gpu.forwardSequential(prompt, kv);
            times[r] = (System.nanoTime() - t0) / 1e6;
            gpu.releaseSession(kv);
        }
        return times;
    }

    private static double[] timedDecode(GpuTransformer gpu, int[] prompt, int steps) {
        KVCache kv = newKv(gpu.config());
        float[] logits = gpu.forward(prompt, kv);
        double[] times = new double[steps];
        for (int s = 0; s < steps; s++) {
            int tok = argmax(logits);
            long t0 = System.nanoTime();
            logits = gpu.forward(new int[]{tok}, kv);
            times[s] = (System.nanoTime() - t0) / 1e6;
        }
        gpu.releaseSession(kv);
        return times;
    }

    private static double mean(double[] v) {
        double s = 0;
        for (double x : v) s += x;
        return s / v.length;
    }

    private static double median(double[] v) {
        double[] c = v.clone();
        Arrays.sort(c);
        return c[c.length / 2];
    }

    private static double percentile(double[] v, double p) {
        double[] c = v.clone();
        Arrays.sort(c);
        int idx = (int) Math.min(c.length - 1, Math.ceil(p / 100.0 * c.length) - 1);
        return c[Math.max(0, idx)];
    }

    private static void reportLogits(String label, float[] a, float[] b) {
        double rel = relRms(a, b);
        double maxDiff = maxAbsDiff(a, b);
        double maxAbs = 0;
        for (float v : b) maxAbs = Math.max(maxAbs, Math.abs((double) v));
        int[] topA = topK(a, 5);
        int[] topB = topK(b, 5);
        int overlap = 0;
        for (int x : topA) for (int y : topB) if (x == y) overlap++;
        System.out.printf(Locale.ROOT,
                "DIAG %s relRms=%.6e maxAbsDiff=%.6e maxAbs=%.4f top1=%d/%d top5Overlap=%d/5 topA=%s topB=%s%n",
                label, rel, maxDiff, maxAbs, argmax(a), argmax(b), overlap,
                Arrays.toString(topA), Arrays.toString(topB));
    }

    private static int[] topK(float[] v, int k) {
        Integer[] idx = new Integer[v.length];
        for (int i = 0; i < v.length; i++) idx[i] = i;
        Arrays.sort(idx, (x, y) -> Float.compare(v[y], v[x]));
        int[] out = new int[Math.min(k, v.length)];
        for (int i = 0; i < out.length; i++) out[i] = idx[i];
        return out;
    }

    private static int argmax(float[] v) {
        int best = 0;
        for (int i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
        return best;
    }

    private static double maxAbsDiff(float[] a, float[] b) {
        double m = 0;
        for (int i = 0; i < a.length; i++) m = Math.max(m, Math.abs((double) a[i] - b[i]));
        return m;
    }

    private static double relRms(float[] a, float[] b) {
        double num = 0, den = 0;
        for (int i = 0; i < a.length; i++) {
            double d = (double) a[i] - b[i];
            num += d * d;
            den += (double) b[i] * b[i];
        }
        return Math.sqrt(num / Math.max(den, 1e-30));
    }
}
