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
 * Gated real-model verification of the GPU greedy-token fast path
 * (upstream llama.cpp CUDA argmax integrated into the decode graph):
 * token-by-token output and final logits must be bit-identical to the normal
 * forward()+host-argmax path with graphs both disabled and enabled, and graph
 * resources must be released cleanly.
 */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class DecodeGreedyArgmaxTest {

    private static final int[][] CASES = {
            {44, 64},
            {17, 48},
            {200, 64}, // crosses the decode split-KV threshold and KV capacity growth
    };

    @Test
    void greedyTokenMatchesForwardWithAndWithoutGraphs() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        TransformerConfig config = TransformerConfig.from(model.architecture());
        String oldGraphs = System.getProperty("enr.cuda.graphs");
        try {
            for (boolean graphs : new boolean[]{false, true}) {
                System.setProperty("enr.cuda.graphs", Boolean.toString(graphs));
                CudaBackend cuda = new CudaBackend();
                GpuTransformer t = new GpuTransformer(config, new ModelWeights(model), cuda);
                assertTrue(t.fused(), "fused path inactive: " + t.fallbackReason());
                assertTrue(t.supportsGreedyToken(), "GPU greedy fast path unavailable");
                t.ensureReadyForInference();
                try {
                    for (int w = 0; w < 2; w++) {
                        KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(),
                                config.headDim(), config.maxSeqLen());
                        t.forward(seq(64), kv);
                        t.releaseSession(kv);
                    }
                    for (int c = 0; c < CASES.length; c++) {
                        int promptLen = CASES[c][0], gen = CASES[c][1];
                        KVCache kvGreedy = new KVCache(config.numBlocks(), config.numKvHeads(),
                                config.headDim(), config.maxSeqLen());
                        KVCache kvFull = new KVCache(config.numBlocks(), config.numKvHeads(),
                                config.headDim(), config.maxSeqLen());
                        try {
                            int tokG = t.greedyToken(seq(promptLen), kvGreedy);
                            float[] logitsF = t.forward(seq(promptLen), kvFull);
                            int tokF = argmax(logitsF);
                            assertEquals(tokF, tokG, "prompt token diverged graphs=" + graphs + " case=" + c);
                            for (int i = 0; i < gen; i++) {
                                assertEquals(tokF, tokG,
                                        "generated token diverged graphs=" + graphs + " case=" + c + " step=" + i);
                                if (i + 1 < gen) {
                                    tokG = t.greedyToken(new int[]{tokG}, kvGreedy);
                                    logitsF = t.forward(new int[]{tokF}, kvFull);
                                    tokF = argmax(logitsF);
                                }
                            }
                            float[] lastG = t.lastLogits(kvGreedy);
                            assertNotNull(lastG, "lastLogits contract must be preserved on fast path");
                            assertEquals(logitsF.length, lastG.length);
                            assertArrayEquals(logitsF, lastG, 0.0f,
                                    "last logits must be bit-identical to forward path graphs=" + graphs
                                            + " case=" + c);
                            assertNull(cuda.cudaGraphFailureReason());
                        } finally {
                            t.releaseSession(kvGreedy);
                            t.releaseSession(kvFull);
                        }
                        assertEquals(0, cuda.activeGraphCount(),
                                "graph exec survived session release graphs=" + graphs);
                        assertEquals(0, t.liveSessionCount());
                        assertEquals(0L, t.sessionDeviceBytes());
                    }
                } finally {
                    t.releaseAllSessions();
                    cuda.close();
                }
                assertEquals(0, cuda.activeGraphCount(), "graph exec survived backend close");
            }
        } finally {
            if (oldGraphs == null) System.clearProperty("enr.cuda.graphs");
            else System.setProperty("enr.cuda.graphs", oldGraphs);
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
