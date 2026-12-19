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

import static org.junit.jupiter.api.Assertions.*;

/**
 * Gated real-model numerical verification of the long-context decode split-KV
 * heuristic: the default 16K-context split count (35 splits on a 70-SM device)
 * must match the single-split decode attention path with greedy-token
 * equivalence and the documented logit tolerance.
 */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class LongContextSplitParityTest {

    private static final int CONTEXT = 16384;
    private static final int GEN = 8;

    @Test
    void longContextSplitMatchesSingleSplit() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        TransformerConfig config = TransformerConfig.from(model.architecture());
        String oldMin = System.getProperty("enr.decode.split.minlen");
        try {
            float[][] logits = new float[2][];
            int[][] tokens = new int[2][];
            for (int mode = 0; mode < 2; mode++) {
                // mode 0 uses default long-context splits; mode 1 disables splitting.
                if (mode == 1) System.setProperty("enr.decode.split.minlen", "1000000");
                else if (oldMin == null) System.clearProperty("enr.decode.split.minlen");
                else System.setProperty("enr.decode.split.minlen", oldMin);
                CudaBackend cuda = new CudaBackend();
                GpuTransformer t = new GpuTransformer(config, new ModelWeights(model), cuda);
                assertTrue(t.fused(), "fused path inactive: " + t.fallbackReason());
                t.ensureReadyForInference();
                try {
                    KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(),
                            config.headDim(), config.maxSeqLen());
                    float[] l = t.forward(seq(CONTEXT), kv);
                    int tok = argmax(l);
                    int[] gen = new int[GEN];
                    for (int i = 0; i < GEN; i++) {
                        l = t.forward(new int[]{tok}, kv);
                        tok = argmax(l);
                        gen[i] = tok;
                    }
                    logits[mode] = l.clone();
                    tokens[mode] = gen;
                    assertNull(cuda.cudaGraphFailureReason());
                    t.releaseSession(kv);
                    assertEquals(0, cuda.activeGraphCount(), "graph exec survived release, mode=" + mode);
                } finally {
                    t.releaseAllSessions();
                    cuda.close();
                }
            }
            assertArrayEquals(tokens[0], tokens[1], "long-context split greedy tokens diverged");
            double maxAbs = 0, sq = 0, refSq = 0;
            for (int i = 0; i < logits[0].length; i++) {
                double d = (double) logits[0][i] - logits[1][i];
                maxAbs = Math.max(maxAbs, Math.abs(d));
                sq += d * d;
                refSq += (double) logits[0][i] * logits[0][i];
            }
            double relRms = Math.sqrt(sq / Math.max(refSq, 1e-30));
            System.out.printf(java.util.Locale.ROOT,
                    "long-context split parity: context=%d gen=%d maxAbsLogitDiff=%.7g relRms=%.7g%n",
                    CONTEXT, GEN, maxAbs, relRms);
            assertTrue(maxAbs < 0.5, "long-context split logit maxAbs=" + maxAbs);
            assertTrue(relRms < 0.02, "long-context split logit relRms=" + relRms);
        } finally {
            if (oldMin == null) System.clearProperty("enr.decode.split.minlen");
            else System.setProperty("enr.decode.split.minlen", oldMin);
        }
    }

    private static int[] seq(int n) {
        int[] base = {128000, 3923, 374, 279, 6864, 315, 9822, 30,
                22559, 449, 1120, 279, 3363, 836, 13};
        int[] out = new int[n];
        for (int i = 0; i < n; i++) out[i] = base[i % base.length];
        return out;
    }

    private static int argmax(float[] v) {
        int best = 0;
        for (int i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
        return best;
    }
}
