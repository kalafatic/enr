package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Gated real-model verification of the decode CUDA Graph and MMVQ paths:
 * baseline (both off), CUDA Graphs only, MMVQ only, and both enabled.
 * Covers prompt lengths 17/44/200 tokens, generated lengths 32/64/96 tokens,
 * KV-capacity growth graph invalidation, graph resource cleanup on session
 * release/backend close, greedy-token equivalence, and logit tolerances.
 */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class DecodeGraphMmvqTest {

    private static final int[][] CASES = {
            {44, 32},
            {17, 64},
            {200, 96}, // crosses KV capacity 256 growth while decoding
    };

    @Test
    void graphsAndMmvqMatchBaselineAndCleanUp() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        TransformerConfig config = TransformerConfig.from(model.architecture());
        String oldGraphs = System.getProperty("enr.cuda.graphs");
        String oldMmvq = System.getProperty("enr.decode.mmvq");
        try {
            Result baseline = run(model, config, false, false);
            assertTrue(baseline.graphCount == 0, "graphs off but graphs created");
            assertNull(baseline.graphFailure);

            Result graphsOnly = run(model, config, true, false);
            assertNull(graphsOnly.graphFailure, "graph capture failed unexpectedly: " + graphsOnly.graphFailure);
            assertTrue(graphsOnly.graphCount > 0, "CUDA graph was not captured/reused");
            assertTrue(graphsOnly.graphsAfterRelease == 0, "graph exec leaked after session release");
            assertTrue(graphsOnly.graphsAfterClose == 0, "graph exec leaked after backend close");
            for (int c = 0; c < CASES.length; c++) {
                assertArrayEquals(baseline.tokens[c], graphsOnly.tokens[c],
                        "graph-only greedy tokens diverged case " + c);
                assertArrayEquals(baseline.logits[c], graphsOnly.logits[c], 0.0f,
                        "graph-only logits must be bit-identical case " + c);
            }

            Result mmvqOnly = run(model, config, false, true);
            assertNull(mmvqOnly.graphFailure);
            assertEquals(0, mmvqOnly.graphCount, "graphs disabled but graphs created");
            assertTrue(mmvqOnly.graphsAfterRelease == 0 && mmvqOnly.graphsAfterClose == 0);
            assertNumericalEquivalence(baseline, mmvqOnly, "MMVQ-only");

            Result both = run(model, config, true, true);
            assertNull(both.graphFailure, "graph capture failed with MMVQ: " + both.graphFailure);
            assertTrue(both.graphCount > 0, "combined path did not capture CUDA graphs");
            assertEquals(0, both.graphsAfterRelease, "combined graph exec leaked after release");
            assertEquals(0, both.graphsAfterClose, "combined graph exec leaked after close");
            assertNumericalEquivalence(baseline, both, "graphs+MMVQ");
            for (int c = 0; c < CASES.length; c++) {
                assertArrayEquals(mmvqOnly.logits[c], both.logits[c], 0.0f,
                        "graph replay must not alter MMVQ logits case " + c);
                assertArrayEquals(mmvqOnly.tokens[c], both.tokens[c],
                        "graph replay must not alter MMVQ tokens case " + c);
            }
        } finally {
            restore("enr.cuda.graphs", oldGraphs);
            restore("enr.decode.mmvq", oldMmvq);
        }
    }

    private static void assertNumericalEquivalence(Result base, Result opt, String label) {
        for (int c = 0; c < CASES.length; c++) {
            assertArrayEquals(base.tokens[c], opt.tokens[c],
                    label + " greedy tokens diverged case " + c);
            float[] a = base.logits[c];
            float[] b = opt.logits[c];
            assertEquals(a.length, b.length);
            int b0 = argmax(a), b1 = argmax(b);
            assertEquals(b0, b1, label + " argmax diverged case " + c);
            double maxAbs = 0, sq = 0, refSq = 0;
            for (int i = 0; i < a.length; i++) {
                assertTrue(Float.isFinite(b[i]), label + " non-finite logit");
                double d = (double) a[i] - b[i];
                maxAbs = Math.max(maxAbs, Math.abs(d));
                sq += d * d;
                refSq += (double) a[i] * a[i];
            }
            double relRms = Math.sqrt(sq / Math.max(refSq, 1e-30));
            List<Integer> topA = topK(a, 5), topB = topK(b, 5);
            assertEquals(topA, topB, label + " top-5 diverged case " + c);
            double maxLogit = 0;
            for (float v : a) maxLogit = Math.max(maxLogit, Math.abs(v));
            System.out.printf(java.util.Locale.ROOT,
                    "%s case=%d prompt=%d gen=%d maxAbs=%.6f maxLogit=%.3f relRms=%.6f%n",
                    label, c, CASES[c][0], CASES[c][1], maxAbs, maxLogit, relRms);
            // Reference MMVQ uses llama.cpp block_q8_1 activation quantization;
            // full-model greedy tokens/argmax/top-5 must match strictly, while
            // logits are allowed the measured ~1% quantization band.
            assertTrue(maxAbs < 0.5, label + " logit maxAbs diverged: " + maxAbs);
            assertTrue(relRms < 0.02, label + " logit relRMS diverged: " + relRms);
        }
    }

    private static Result run(LoadedModel model, TransformerConfig config,
                              boolean graphs, boolean mmvq) throws Exception {
        System.setProperty("enr.cuda.graphs", Boolean.toString(graphs));
        System.setProperty("enr.decode.mmvq", Boolean.toString(mmvq));
        CudaBackend cuda = new CudaBackend();
        GpuTransformer t = new GpuTransformer(config, new ModelWeights(model), cuda);
        assertTrue(t.fused(), "fused path inactive: " + t.fallbackReason());
        t.ensureReadyForInference();
        Result r = new Result();
        r.tokens = new int[CASES.length][];
        r.logits = new float[CASES.length][];
        try {
            // warm-up
            for (int w = 0; w < 2; w++) {
                KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(),
                        config.headDim(), config.maxSeqLen());
                t.forward(seq(64), kv);
                t.releaseSession(kv);
            }
            for (int c = 0; c < CASES.length; c++) {
                int promptLen = CASES[c][0], gen = CASES[c][1];
                KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(),
                        config.headDim(), config.maxSeqLen());
                float[] logits = t.forward(seq(promptLen), kv);
                int tok = argmax(logits);
                int[] toks = new int[gen];
                for (int i = 0; i < gen; i++) {
                    logits = t.forward(new int[]{tok}, kv);
                    tok = argmax(logits);
                    toks[i] = tok;
                }
                r.graphCount = Math.max(r.graphCount, cuda.activeGraphCount());
                r.tokens[c] = toks;
                r.logits[c] = logits.clone();
                t.releaseSession(kv);
                assertEquals(0, t.liveSessionCount(), "session not released");
                assertEquals(0L, t.sessionDeviceBytes(), "session device bytes not released");
                assertEquals(0, cuda.activeGraphCount(), "graph exec survived session release");
            }
            r.graphFailure = cuda.cudaGraphFailureReason();
            r.graphsAfterRelease = cuda.activeGraphCount();
        } finally {
            t.releaseAllSessions();
            cuda.close();
        }
        assertEquals(0, cuda.activeGraphCount(), "graph exec survived backend close");
        r.graphsAfterClose = cuda.activeGraphCount();
        return r;
    }

    private static final class Result {
        int[][] tokens;
        float[][] logits;
        int graphCount;
        int graphsAfterRelease;
        int graphsAfterClose;
        String graphFailure;
    }

    private static int[] seq(int n) {
        int[] base = {128000, 3923, 374, 279, 6864, 315, 9822, 30,
                22559, 449, 1120, 279, 3363, 836, 13};
        int[] out = new int[n];
        for (int i = 0; i < n; i++) out[i] = base[i % base.length];
        return out;
    }

    private static int argmax(float[] v) {
        int b = 0;
        for (int i = 1; i < v.length; i++) if (v[i] > v[b]) b = i;
        return b;
    }

    private static List<Integer> topK(float[] v, int k) {
        Integer[] idx = new Integer[v.length];
        for (int i = 0; i < idx.length; i++) idx[i] = i;
        Arrays.sort(idx, (a, b) -> Float.compare(v[b], v[a]));
        List<Integer> out = new ArrayList<>(k);
        for (int i = 0; i < Math.min(k, idx.length); i++) out.add(idx[i]);
        return out;
    }

    private static void restore(String key, String value) {
        if (value == null) System.clearProperty(key);
        else System.setProperty(key, value);
    }
}
