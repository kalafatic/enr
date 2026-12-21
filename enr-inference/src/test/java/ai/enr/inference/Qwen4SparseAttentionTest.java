package ai.enr.inference;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.core.tensor.DType;
import ai.enr.loader.api.Architecture;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.api.ModelFormat;
import ai.enr.loader.api.TensorEntry;
import ai.enr.loader.api.TensorStores;
import ai.enr.loader.api.TokenizerInfo;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Synthetic end-to-end Qwen4 executor test for the QSA sparse-attention path:
 * a tiny all-attention Qwen4 model with kpool=2 and indexer top_k=4 (budget 2
 * blocks) is checked against an independent inline reference. When the visible
 * blocks fit the budget, QSA selects every cell and must equal the dense
 * attention path; beyond the budget (3+ complete blocks / 6+ tokens) it must
 * still match the reference's top-block-plus-tail selection.
 */
class Qwen4SparseAttentionTest {

    private static final int VOCAB = 16, N_EMB = 8, HEADS = 2, KV_HEADS = 1, HEAD_DIM = 4;
    private static final int HC = 2, HC_DIM = HC * N_EMB, HC_LR = 2, DFF = 4;
    private static final int IDX_HEADS = 1, IDX_DIM = 4, KPOOL = 2, TOP_K = 4, BUDGET = TOP_K / KPOOL;
    private static final float EPS = 1e-6f, THETA = 10000f;
    private static final int ROPE_DIM = 4;

    @Test
    void qsaMatchesDenseWhenAllBlocksFitBudget() {
        Fixture fx = new Fixture(31);
        Qwen4Transformer qsa = fx.transformer(KPOOL);
        Qwen4Transformer dense = fx.transformer(0);
        for (int tokens : new int[]{4, 5}) {
            KVCache kvQ = fx.kv();
            KVCache kvD = fx.kv();
            Qwen4Transformer.State stQ = fx.state();
            Qwen4Transformer.State stD = fx.state();
            float[] a = qsa.forward(fx.ids(tokens), kvQ, stQ);
            float[] b = dense.forward(fx.ids(tokens), kvD, stD);
            assertClose(b, a, 1e-4f, "QSA vs dense at " + tokens + " tokens");
        }
    }

    @Test
    void hiddenExtractionIsExplicitlyUnsupported() {
        Fixture fx = new Fixture(43);
        Qwen4Transformer qsa = fx.transformer(KPOOL);
        UnsupportedOperationException e = assertThrows(UnsupportedOperationException.class,
                () -> qsa.forwardHidden(new int[]{1}, fx.kv()));
        assertTrue(e.getMessage().contains("MTP") && e.getMessage().contains("hidden-state"),
                "unclear unsupported message: " + e.getMessage());
    }

    @Test
    void incrementalDecodeAcrossKvGrowthMatchesReference() {
        Fixture fx = new Fixture(41);
        Qwen4Transformer qsa = fx.transformer(KPOOL);
        KVCache kv = new KVCache(1, KV_HEADS, HEAD_DIM, 64, 3); // forces growth
        Qwen4Transformer.State st = fx.state();
        int[] all = fx.ids(10);
        for (int n = 1; n <= all.length; n++) {
            float[] got = qsa.forward(new int[]{all[n - 1]}, kv, st);
            float[] ref = Reference.forward(fx, Arrays.copyOf(all, n), false);
            assertClose(ref, got, 2e-3f, "incremental n=" + n);
            assertEquals(n, kv.size());
        }
        assertTrue(kv.capacity() >= all.length && kv.capacity() > 3, "KV cache did not grow");
    }

    @Test
    void qsaSparseSelectionMatchesIndependentReference() {
        Fixture fx = new Fixture(37);
        Qwen4Transformer qsa = fx.transformer(KPOOL);
        for (int tokens : new int[]{4, 5, 6, 10}) {
            KVCache kv = fx.kv();
            Qwen4Transformer.State st = fx.state();
            float[] got = qsa.forward(fx.ids(tokens), kv, st);
            float[] ref = Reference.forward(fx, fx.ids(tokens), false);
            assertClose(ref, got, 2e-3f, "QSA sparse " + tokens + " tokens");
        }
    }

    // ---- tiny synthetic fixture ----

    private static final class Fixture {
        final Random rnd;
        final Map<String, float[]> data = new LinkedHashMap<>();
        final Map<String, long[]> shapes = new LinkedHashMap<>();
        final Architecture arch;

        Fixture(long seed) {
            rnd = new Random(seed);
            put("token_embd.weight", new long[]{VOCAB, N_EMB}, rand(VOCAB * N_EMB));
            // One full-attention trunk layer (full_attention_interval = 1), dense FFN.
            put("blk.0.hc_attn_norm.weight", new long[]{HC_DIM}, norm(HC_DIM));
            put("blk.0.hc_attn_down_inject.weight", new long[]{HC_DIM, HC_LR + HC}, rand(HC_DIM * (HC_LR + HC)));
            put("blk.0.hc_attn_up.weight", new long[]{HC_LR, HC_DIM}, rand(HC_LR * HC_DIM));
            put("blk.0.attn_q.weight", new long[]{N_EMB, 2 * HEADS * HEAD_DIM}, rand(N_EMB * 2 * HEADS * HEAD_DIM));
            put("blk.0.attn_k.weight", new long[]{N_EMB, KV_HEADS * HEAD_DIM}, rand(N_EMB * KV_HEADS * HEAD_DIM));
            put("blk.0.attn_v.weight", new long[]{N_EMB, KV_HEADS * HEAD_DIM}, rand(N_EMB * KV_HEADS * HEAD_DIM));
            put("blk.0.attn_q_norm.weight", new long[]{HEAD_DIM}, norm(HEAD_DIM));
            put("blk.0.attn_k_norm.weight", new long[]{HEAD_DIM}, norm(HEAD_DIM));
            put("blk.0.attn_output.weight", new long[]{HEADS * HEAD_DIM, N_EMB}, rand(HEADS * HEAD_DIM * N_EMB));
            put("blk.0.indexer.q_proj.weight", new long[]{N_EMB, IDX_HEADS * IDX_DIM}, rand(N_EMB * IDX_HEADS * IDX_DIM));
            put("blk.0.indexer.k_proj.weight", new long[]{N_EMB, IDX_DIM}, rand(N_EMB * IDX_DIM));
            put("blk.0.indexer.q_norm.weight", new long[]{IDX_DIM}, norm(IDX_DIM));
            put("blk.0.indexer.k_norm.weight", new long[]{IDX_DIM}, norm(IDX_DIM));
            put("blk.0.hc_ffn_norm.weight", new long[]{HC_DIM}, norm(HC_DIM));
            put("blk.0.hc_ffn_down_inject.weight", new long[]{HC_DIM, HC_LR + HC}, rand(HC_DIM * (HC_LR + HC)));
            put("blk.0.hc_ffn_up.weight", new long[]{HC_LR, HC_DIM}, rand(HC_LR * HC_DIM));
            put("blk.0.ffn_gate.weight", new long[]{N_EMB, DFF}, rand(N_EMB * DFF));
            put("blk.0.ffn_up.weight", new long[]{N_EMB, DFF}, rand(N_EMB * DFF));
            put("blk.0.ffn_down.weight", new long[]{DFF, N_EMB}, rand(DFF * N_EMB));
            put("output_hc_norm.weight", new long[]{HC_DIM}, norm(HC_DIM));
            put("output_hc_down.weight", new long[]{HC_DIM, HC_LR}, rand(HC_DIM * HC_LR));
            put("output_hc_up.weight", new long[]{HC_LR, HC_DIM}, rand(HC_LR * HC_DIM));
            put("output.weight", new long[]{N_EMB, VOCAB}, rand(N_EMB * VOCAB));

            arch = new Architecture()
                    .family("qwen4exp")
                    .vocabSize(VOCAB).dModel(N_EMB).numHeads(HEADS).numKvHeads(KV_HEADS)
                    .numBlocks(1).dff(DFF).maxSeqLen(64).normEps(EPS)
                    .positionalEncoding("rope").ropeTheta(THETA).ropeDim(ROPE_DIM)
                    .keyLength(HEAD_DIM).valueLength(HEAD_DIM)
                    .fullAttentionInterval(1).ssmConvKernel(4).ssmStateSize(4)
                    .ssmGroupCount(1).ssmInnerSize(4).ssmTimeStepRank(1)
                    .hcCount(HC).hcLowRank(HC_LR)
                    .indexerHeadCount(IDX_HEADS).indexerKeyLength(IDX_DIM).indexerTopK(TOP_K)
                    .expertCount(0);
        }

        void put(String name, long[] shape, float[] values) {
            shapes.put(name, shape);
            data.put(name, values);
        }

        float[] rand(int n) {
            float[] a = new float[n];
            for (int i = 0; i < n; i++) {
                a[i] = (float) (rnd.nextGaussian() * 0.2);
            }
            return a;
        }

        float[] norm(int n) {
            float[] a = new float[n];
            for (int i = 0; i < n; i++) {
                a[i] = (float) (1.0 + rnd.nextGaussian() * 0.05);
            }
            return a;
        }

        Qwen4Transformer transformer(int compressRatio) {
            Architecture a = new Architecture()
                    .family(arch.family()).vocabSize(VOCAB).dModel(N_EMB)
                    .numHeads(HEADS).numKvHeads(KV_HEADS)
                    .numBlocks(1).dff(DFF).maxSeqLen(64).normEps(EPS)
                    .positionalEncoding("rope").ropeTheta(THETA).ropeDim(ROPE_DIM)
                    .keyLength(HEAD_DIM).valueLength(HEAD_DIM)
                    .fullAttentionInterval(1).ssmConvKernel(4).ssmStateSize(4)
                    .ssmGroupCount(1).ssmInnerSize(4).ssmTimeStepRank(1)
                    .hcCount(HC).hcLowRank(HC_LR)
                    .indexerHeadCount(IDX_HEADS).indexerKeyLength(IDX_DIM).indexerTopK(TOP_K)
                    .expertCount(0)
                    .compressRatios(new int[]{compressRatio});
            List<TensorEntry> entries = new ArrayList<>();
            int id = 0;
            for (Map.Entry<String, float[]> e : data.entrySet()) {
                entries.add(new TensorEntry(id++, e.getKey(), DType.F32, shapes.get(e.getKey()),
                        0, 0, 0, 0, 0, "", TensorStores.eager(e.getValue())));
            }
            LoadedModel model = new LoadedModel(ModelFormat.GGUF_V3, "3", "qwen4-tiny", 0, "",
                    a, new TokenizerInfo(), Map.of(), entries);
            return new Qwen4Transformer(a, new ModelWeights(model), new CpuBackend(1));
        }

        KVCache kv() {
            return new KVCache(1, KV_HEADS, HEAD_DIM, 64);
        }

        Qwen4Transformer.State state() {
            int convDim = 1 * 4 * 2 + 4;
            return new Qwen4Transformer.State(1, 1, 4, 4, 4, convDim, 0, 0);
        }

        int[] ids(int n) {
            int[] ids = new int[n];
            for (int i = 0; i < n; i++) {
                ids[i] = (i * 7 + 3) % VOCAB;
            }
            return ids;
        }
    }

    // ---- independent reference implementation ----

    private static final class Reference {
        static float[] forward(Fixture fx, int[] ids, boolean dense) {
            Map<String, float[]> w = fx.data;
            float[] tok = w.get("token_embd.weight");
            float[][] keys = new float[ids.length][];
            float[][] values = new float[ids.length][];
            List<float[]> pooled = new ArrayList<>();
            List<Integer> pooledStart = new ArrayList<>();
            List<float[]> tail = new ArrayList<>();
            int tailStart = 0;
            float[][] out = new float[ids.length][];
            for (int pos = 0; pos < ids.length; pos++) {
                int tokId = ids[pos];
                float[] emb = new float[N_EMB];
                System.arraycopy(tok, tokId * N_EMB, emb, 0, N_EMB);
                float[][] res = new float[HC][N_EMB];
                for (int s = 0; s < HC; s++) {
                    System.arraycopy(emb, 0, res[s], 0, N_EMB);
                }
                // --- attention HC mix ---
                float[][] xn = cloneNorm(res, w.get("blk.0.hc_attn_norm.weight"));
                Mix mix = hcMix(xn, w.get("blk.0.hc_attn_down_inject.weight"),
                        w.get("blk.0.hc_attn_up.weight"), HC_LR + HC);
                float[] x = mix.mixed;

                // --- QSA indexer update + selection (independent implementation) ---
                float[] qRaw = matvec(x, w.get("blk.0.indexer.q_proj.weight"), N_EMB, IDX_HEADS * IDX_DIM);
                float[] kRaw = matvec(x, w.get("blk.0.indexer.k_proj.weight"), N_EMB, IDX_DIM);
                if (tail.isEmpty()) {
                    tailStart = pos;
                }
                tail.add(kRaw);
                if (tail.size() == KPOOL) {
                    float[] pk = new float[IDX_DIM];
                    for (float[] t : tail) {
                        for (int d = 0; d < IDX_DIM; d++) {
                            pk[d] += t[d];
                        }
                    }
                    for (int d = 0; d < IDX_DIM; d++) {
                        pk[d] /= KPOOL;
                    }
                    rmsNorm(pk, 0, IDX_DIM, w.get("blk.0.indexer.k_norm.weight"));
                    rope(pk, 1, 1, IDX_DIM, ROPE_DIM, tailStart);
                    pooled.add(pk);
                    pooledStart.add(tailStart);
                    tail = new ArrayList<>();
                }
                int[] cells;
                if (dense) {
                    cells = new int[pos + 1];
                    for (int i = 0; i <= pos; i++) {
                        cells[i] = i;
                    }
                } else {
                    float[] q = qRaw.clone();
                    rmsNorm(q, 0, IDX_DIM, w.get("blk.0.indexer.q_norm.weight"));
                    rope(q, 1, 1, IDX_DIM, ROPE_DIM, pos);
                    int keep = Math.min(pooled.size(), BUDGET);
                    Integer[] order = new Integer[pooled.size()];
                    float[] score = new float[pooled.size()];
                    for (int b = 0; b < pooled.size(); b++) {
                        order[b] = b;
                        double dot = 0;
                        for (int d = 0; d < IDX_DIM; d++) {
                            dot += (double) q[d] * pooled.get(b)[d];
                        }
                        score[b] = (float) (Math.max(dot, 0.0) / Math.sqrt(IDX_DIM));
                    }
                    final float[] sc = score;
                    java.util.Arrays.sort(order, (a, b) -> {
                        int c = Float.compare(sc[b], sc[a]);
                        return c != 0 ? c : Integer.compare(a, b);
                    });
                    List<Integer> chosen = new ArrayList<>();
                    for (int i = 0; i < keep; i++) {
                        chosen.add(order[i]);
                    }
                    java.util.Collections.sort(chosen);
                    List<Integer> cellList = new ArrayList<>();
                    for (int b : chosen) {
                        for (int k = 0; k < KPOOL; k++) {
                            cellList.add(pooledStart.get(b) + k);
                        }
                    }
                    for (int t = 0; t < tail.size(); t++) {
                        cellList.add(tailStart + t);
                    }
                    cells = cellList.stream().mapToInt(Integer::intValue).toArray();
                }

                // --- Q/K/V with gated Q and per-head norm ---
                float[] qg = matvec(x, w.get("blk.0.attn_q.weight"), N_EMB, 2 * HEADS * HEAD_DIM);
                float[] k = matvec(x, w.get("blk.0.attn_k.weight"), N_EMB, KV_HEADS * HEAD_DIM);
                float[] v = matvec(x, w.get("blk.0.attn_v.weight"), N_EMB, KV_HEADS * HEAD_DIM);
                float[] q = new float[HEADS * HEAD_DIM];
                float[] gate = new float[HEADS * HEAD_DIM];
                for (int h = 0; h < HEADS; h++) {
                    for (int d = 0; d < HEAD_DIM; d++) {
                        q[h * HEAD_DIM + d] = qg[h * 2 * HEAD_DIM + d];
                        gate[h * HEAD_DIM + d] = qg[h * 2 * HEAD_DIM + HEAD_DIM + d];
                    }
                    rmsNorm(q, h * HEAD_DIM, HEAD_DIM, w.get("blk.0.attn_q_norm.weight"));
                }
                rmsNorm(k, 0, KV_HEADS * HEAD_DIM, w.get("blk.0.attn_k_norm.weight"));
                rope(q, 1, HEADS, HEAD_DIM, ROPE_DIM, pos);
                rope(k, 1, KV_HEADS, HEAD_DIM, ROPE_DIM, pos);
                keys[pos] = k;
                values[pos] = v;

                int group = HEADS / KV_HEADS;
                float[] attnOut = new float[HEADS * HEAD_DIM];
                float scale = 1.0f / (float) Math.sqrt(HEAD_DIM);
                for (int h = 0; h < HEADS; h++) {
                    int kh = h / group;
                    double max = Double.NEGATIVE_INFINITY;
                    double[] logits = new double[cells.length];
                    for (int c = 0; c < cells.length; c++) {
                        int cell = cells[c];
                        double dot = 0;
                        for (int d = 0; d < HEAD_DIM; d++) {
                            dot += (double) q[h * HEAD_DIM + d]
                                    * keys[cell][kh * HEAD_DIM + d];
                        }
                        logits[c] = dot * scale;
                        max = Math.max(max, logits[c]);
                    }
                    double sum = 0;
                    for (int c = 0; c < cells.length; c++) {
                        logits[c] = Math.exp(logits[c] - max);
                        sum += logits[c];
                    }
                    for (int d = 0; d < HEAD_DIM; d++) {
                        double acc = 0;
                        for (int c = 0; c < cells.length; c++) {
                            acc += logits[c] / sum * values[cells[c]][kh * HEAD_DIM + d];
                        }
                        float g = sigmoid(gate[h * HEAD_DIM + d]);
                        attnOut[h * HEAD_DIM + d] = (float) (acc * g);
                    }
                }
                float[] attnBlock = matvec(attnOut, w.get("blk.0.attn_output.weight"),
                        HEADS * HEAD_DIM, N_EMB);
                combine(res, attnBlock, mix.inject);

                // --- FFN HC mix + dense SwiGLU ---
                float[][] xn2 = cloneNorm(res, w.get("blk.0.hc_ffn_norm.weight"));
                Mix fmix = hcMix(xn2, w.get("blk.0.hc_ffn_down_inject.weight"),
                        w.get("blk.0.hc_ffn_up.weight"), HC_LR + HC);
                float[] fg = matvec(fmix.mixed, w.get("blk.0.ffn_gate.weight"), N_EMB, DFF);
                float[] fu = matvec(fmix.mixed, w.get("blk.0.ffn_up.weight"), N_EMB, DFF);
                float[] fh = new float[DFF];
                for (int j = 0; j < DFF; j++) {
                    fh[j] = (float) (fg[j] / (1.0 + Math.exp(-fg[j]))) * fu[j];
                }
                float[] ffnBlock = matvec(fh, w.get("blk.0.ffn_down.weight"), DFF, N_EMB);
                combine(res, ffnBlock, fmix.inject);

                // --- output head HC mix + projection ---
                float[][] xnOut = cloneNorm(res, w.get("output_hc_norm.weight"));
                float[] lo = matvec(flatten(xnOut), w.get("output_hc_down.weight"), HC_DIM, HC_LR);
                for (int i = 0; i < HC_LR; i++) {
                    lo[i] = (float) ((lo[i] / HC) / (1.0 + Math.exp(-(lo[i] / HC))));
                }
                float[] og = matvec(lo, w.get("output_hc_up.weight"), HC_LR, HC_DIM);
                float[] mixed = new float[N_EMB];
                for (int n = 0; n < N_EMB; n++) {
                    double acc = 0;
                    for (int s = 0; s < HC; s++) {
                        acc += xnOut[s][n] * sigmoid(og[s * N_EMB + n]);
                    }
                    mixed[n] = (float) (acc / HC);
                }
                out[pos] = matvec(mixed, w.get("output.weight"), N_EMB, VOCAB);
            }
            return out[ids.length - 1];
        }

        private static float[][] cloneNorm(float[][] res, float[] wNorm) {
            float[][] out = new float[HC][N_EMB];
            for (int s = 0; s < HC; s++) {
                out[s] = res[s].clone();
                rmsNorm(out[s], 0, N_EMB, java.util.Arrays.copyOfRange(wNorm, s * N_EMB, (s + 1) * N_EMB));
            }
            return out;
        }

        private record Mix(float[] mixed, float[] inject) {
        }

        private static Mix hcMix(float[][] xn, float[] downInject, float[] up, int loInjectRows) {
            float[] flat = flatten(xn);
            float[] li = matvec(flat, downInject, HC_DIM, loInjectRows);
            for (int i = 0; i < li.length; i++) {
                li[i] /= HC;
            }
            float[] lo = new float[HC_LR];
            for (int i = 0; i < HC_LR; i++) {
                lo[i] = (float) (li[i] / (1.0 + Math.exp(-li[i])));
            }
            float[] inject = new float[HC];
            System.arraycopy(li, HC_LR, inject, 0, HC);
            float[] gate = matvec(lo, up, HC_LR, HC_DIM);
            float[] mixed = new float[N_EMB];
            for (int n = 0; n < N_EMB; n++) {
                double acc = 0;
                for (int s = 0; s < HC; s++) {
                    acc += xn[s][n] * sigmoid(gate[s * N_EMB + n]);
                }
                mixed[n] = (float) (acc / HC);
            }
            return new Mix(mixed, inject);
        }

        private static void combine(float[][] res, float[] blockOut, float[] inject) {
            for (int s = 0; s < HC; s++) {
                float w = 2.0f * sigmoid(inject[s]);
                for (int n = 0; n < N_EMB; n++) {
                    res[s][n] += blockOut[n] * w;
                }
            }
        }

        private static float[] flatten(float[][] a) {
            float[] out = new float[a.length * a[0].length];
            for (int s = 0; s < a.length; s++) {
                System.arraycopy(a[s], 0, out, s * a[0].length, a[0].length);
            }
            return out;
        }

        private static float[] matvec(float[] x, float[] w, int in, int out) {
            float[] y = new float[out];
            for (int o = 0; o < out; o++) {
                double acc = 0;
                for (int i = 0; i < in; i++) {
                    acc += (double) x[i] * w[i * out + o];
                }
                y[o] = (float) acc;
            }
            return y;
        }

        private static void rmsNorm(float[] x, int off, int dim, float[] w) {
            double ss = 0;
            for (int i = 0; i < dim; i++) {
                double v = x[off + i];
                ss += v * v;
            }
            double r = 1.0 / Math.sqrt(ss / dim + EPS);
            for (int i = 0; i < dim; i++) {
                x[off + i] = (float) (x[off + i] * r * w[i]);
            }
        }

        private static void rope(float[] t, int seq, int heads, int headDim, int rotDim, int startPos) {
            int half = rotDim / 2;
            for (int s = 0; s < seq; s++) {
                int pos = startPos + s;
                for (int h = 0; h < heads; h++) {
                    int base = (s * heads + h) * headDim;
                    for (int i = 0; i < half; i++) {
                        double ang = (double) pos / Math.pow(THETA, (2.0 * i) / rotDim);
                        float c = (float) Math.cos(ang);
                        float sn = (float) Math.sin(ang);
                        float a = t[base + i];
                        float b = t[base + i + half];
                        t[base + i] = a * c - b * sn;
                        t[base + i + half] = a * sn + b * c;
                    }
                }
            }
        }

        private static float sigmoid(float v) {
            return (float) (1.0 / (1.0 + Math.exp(-v)));
        }
    }

    private static void assertClose(float[] expected, float[] actual, float tol, String label) {
        assertEquals(expected.length, actual.length, label + " length");
        float maxDiff = 0f;
        int argE = 0, argA = 0;
        for (int i = 0; i < expected.length; i++) {
            assertTrue(Float.isFinite(actual[i]), label + " non-finite at " + i);
            maxDiff = Math.max(maxDiff, Math.abs(expected[i] - actual[i]));
            if (expected[i] > expected[argE]) {
                argE = i;
            }
            if (actual[i] > actual[argA]) {
                argA = i;
            }
        }
        assertTrue(maxDiff <= tol, label + " max diff " + maxDiff + " > " + tol);
        assertEquals(argE, argA, label + " argmax");
    }
}
