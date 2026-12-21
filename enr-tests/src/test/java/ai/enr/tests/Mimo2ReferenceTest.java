package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.core.tensor.DType;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.Transformer;
import ai.enr.inference.TransformerConfig;
import ai.enr.inference.arch.ArchitectureAdapter;
import ai.enr.inference.arch.ArchitectureDescriptor;
import ai.enr.inference.arch.ArchitectureRegistry;
import ai.enr.inference.arch.DenseTransformerSpec;
import ai.enr.inference.arch.ExecutionPlanner;
import ai.enr.inference.arch.Mimo2Adapter;
import ai.enr.inference.arch.RuntimeCapabilities;
import ai.enr.loader.api.Architecture;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.api.ModelFormat;
import ai.enr.loader.api.TensorEntry;
import ai.enr.loader.api.TensorStores;
import ai.enr.loader.api.TokenizerInfo;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Independent reference verification of the MiMo2 dense/MoE extensions:
 * per-layer KV head counts, distinct key/value head dimensions, SWA mask and
 * SWA RoPE theta override, attention sinks, attention output value scale,
 * fused QKV and sigmoid-gated MoE with selection bias.
 */
class Mimo2ReferenceTest {

    private static final int VOCAB = 7;
    private static final int D_MODEL = 8;
    private static final int HEADS = 2;
    private static final int KEY_DIM = 4;
    private static final int VALUE_DIM = 2;
    private static final int BLOCKS = 3;
    private static final int EXPERTS = 4;
    private static final int USED = 2;
    private static final int EXP_FFN = 3;
    private static final float EPS = 1e-5f;
    private static final float THETA = 10000f;
    private static final float SWA_THETA = 50000f;
    private static final int WINDOW = 2;
    private static final float VALUE_SCALE = 0.707f;

    @Test
    void mimo2SpecMatchesIndependentReferenceAndIncrementalParity() {
        Random rnd = new Random(20261219);
        Architecture arch = new Architecture()
                .family("mimo2").vocabSize(VOCAB).dModel(D_MODEL).numHeads(HEADS).numKvHeads(2)
                .numBlocks(BLOCKS).dff(EXP_FFN).maxSeqLen(32).normType("rms_norm").normEps(EPS)
                .positionalEncoding("rope").ropeTheta(THETA).ropeDim(KEY_DIM)
                .embeddingTied(false).keyLength(KEY_DIM).valueLength(VALUE_DIM)
                .expertCount(EXPERTS).expertUsedCount(USED).expertFfnLength(EXP_FFN)
                .expertWeightsScale(1.0f).slidingWindow(WINDOW)
                .slidingWindowLayers(new boolean[]{true, false, true})
                .slidingWindowRopeTheta(SWA_THETA).attentionValueScale(VALUE_SCALE)
                .headCountKvLayers(new int[]{2, 1, 2});
        Mimo2Adapter adapter = new Mimo2Adapter();
        DenseTransformerSpec spec = adapter.denseTransformerSpec(arch);

        Map<String, float[]> w = new LinkedHashMap<>();
        List<TensorEntry> entries = new ArrayList<>();
        int[] ids = {0};
        w.put("token_embd.weight", rand(rnd, VOCAB * D_MODEL));
        entries.add(entry(ids[0]++, "token_embd.weight", new long[]{VOCAB, D_MODEL}, w.get("token_embd.weight")));
        addVec(w, entries, ids, "output_norm.weight", D_MODEL, rnd);
        addMat(w, entries, ids, "output.weight", D_MODEL, VOCAB, rnd);
        for (int b = 0; b < BLOCKS; b++) {
            String p = "blk." + b + ".";
            int kv = b == 1 ? 1 : 2;
            int qWidth = HEADS * KEY_DIM;
            int kWidth = kv * KEY_DIM;
            int vWidth = kv * VALUE_DIM;
            addVec(w, entries, ids, p + "attn_norm.weight", D_MODEL, rnd);
            addVec(w, entries, ids, p + "ffn_norm.weight", D_MODEL, rnd);
            addMat(w, entries, ids, p + "attn_qkv.weight", D_MODEL, qWidth + kWidth + vWidth, rnd);
            addMat(w, entries, ids, p + "attn_output.weight", HEADS * VALUE_DIM, D_MODEL, rnd);
            if (b != 1) {
                addVec(w, entries, ids, p + "attn_sinks.weight", HEADS, rnd);
            }
            addMat(w, entries, ids, p + "ffn_gate_inp.weight", D_MODEL, EXPERTS, rnd);
            addVec(w, entries, ids, p + "exp_probs_b.bias", EXPERTS, rnd);
            addExpert(w, entries, ids, p + "ffn_gate_exps.weight", D_MODEL, EXP_FFN, EXPERTS, rnd);
            addExpert(w, entries, ids, p + "ffn_up_exps.weight", D_MODEL, EXP_FFN, EXPERTS, rnd);
            addExpert(w, entries, ids, p + "ffn_down_exps.weight", EXP_FFN, D_MODEL, EXPERTS, rnd);
        }
        LoadedModel model = new LoadedModel(ModelFormat.GGUF_V3, "3", "mimo2-synthetic", 0, "",
                arch, new TokenizerInfo(), Map.of(), entries);
        TransformerConfig config = TransformerConfig.from(arch);
        Transformer t = new Transformer(config, new ModelWeights(model), new CpuBackend(),
                adapter.denseTransformerLayout(), spec);

        int[] prompt = {1, 4, 2, 5};
        KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(),
                config.headDim(), config.valueHeadDim(), config.maxSeqLen(), 16, 2f);
        float[] got = t.forward(prompt, kv);
        float[] ref = referenceForward(w, prompt, 0, null, null);
        assertClose(ref, got, 2e-3f, "mimo2 prefill");

        // Incremental decode must match a fresh full-prefix forward.
        int next = argmax(got);
        float[] inc = t.forward(new int[]{next}, kv);
        Transformer t2 = new Transformer(config, new ModelWeights(model), new CpuBackend(),
                adapter.denseTransformerLayout(), spec);
        KVCache kv2 = new KVCache(config.numBlocks(), config.numKvHeads(),
                config.headDim(), config.valueHeadDim(), config.maxSeqLen(), 16, 2f);
        int[] full = {1, 4, 2, 5, next};
        float[] fresh = t2.forward(full, kv2);
        assertClose(fresh, inc, 2e-3f, "mimo2 incremental vs fresh");
    }

    @Test
    void mimo2AdapterDescriptorAndPlanAreExecutable() {
        Map<String, Object> kv = new LinkedHashMap<>();
        kv.put("general.architecture", "mimo2");
        kv.put("mimo2.embedding_length", 4096);
        kv.put("mimo2.attention.head_count", 64);
        kv.put("mimo2.attention.key_length", 192);
        kv.put("mimo2.attention.value_length", 128);
        kv.put("mimo2.attention.head_count_kv", List.of(4, 8, 8, 4));
        kv.put("mimo2.block_count", 7);
        kv.put("mimo2.nextn_predict_layers", 3);
        kv.put("mimo2.feed_forward_length", 0);
        kv.put("mimo2.context_length", 131072);
        kv.put("mimo2.attention.layer_norm_rms_epsilon", 1e-5f);
        kv.put("mimo2.rope.freq_base", 10000.0f);
        kv.put("mimo2.rope.dimension_count", 64);
        kv.put("mimo2.rope.freq_base_swa", 10000.0f);
        kv.put("mimo2.attention.sliding_window", 128);
        kv.put("mimo2.attention.sliding_window_pattern", List.of(0, 1, 1, 0));
        kv.put("mimo2.attention.value_scale", 0.707f);
        kv.put("mimo2.expert_count", 256);
        kv.put("mimo2.expert_used_count", 8);
        kv.put("mimo2.expert_feed_forward_length", 2048);
        kv.put("tokenizer.ggml.tokens", List.of("<unk>", "<s>", "</s>"));
        var view = new ai.enr.inference.arch.GgufModelView(kv,
                List.of("blk.0.attn_qkv.weight", "blk.0.attn_sinks.weight", "output.weight"));
        ArchitectureAdapter adapter = ArchitectureRegistry.withBuiltins().find("mimo2").orElseThrow();
        ArchitectureDescriptor d = adapter.describe(view);
        assertEquals("mimo2", d.family());
        assertEquals(4, d.numBlocks(), "MTP blocks excluded from primary descriptor");
        assertEquals(8, d.numKvHeads());
        assertEquals(192, d.headDim());
        assertTrue(d.requiredCapabilities().contains(ArchitectureDescriptor.Capability.SIGMOID_MOE));
        assertTrue(d.requiredCapabilities().contains(ArchitectureDescriptor.Capability.ATTENTION_SINKS));
        assertTrue(d.requiredCapabilities().contains(ArchitectureDescriptor.Capability.SLIDING_WINDOW));
        assertTrue(new ExecutionPlanner().plan(d, RuntimeCapabilities.current()).executable());
    }

    // ---------------- independent reference ----------------

    private static float[] referenceForward(Map<String, float[]> w, int[] ids,
                                            int startPos, float[][] prevK, float[][] prevV) {
        int seq = ids.length;
        float[] emb = w.get("token_embd.weight");
        float[] x = new float[seq * D_MODEL];
        for (int r = 0; r < seq; r++) {
            System.arraycopy(emb, ids[r] * D_MODEL, x, r * D_MODEL, D_MODEL);
        }
        float[] kCache = prevK == null ? null : prevK[0];
        float[] vCache = prevV == null ? null : prevV[0];
        for (int b = 0; b < BLOCKS; b++) {
            String p = "blk." + b + ".";
            boolean sliding = b != 1;
            int kvHeads = b == 1 ? 1 : 2;
            int qWidth = HEADS * KEY_DIM;
            int kWidth = kvHeads * KEY_DIM;
            int vWidth = kvHeads * VALUE_DIM;
            float[] xn = rmsNorm(x, seq, D_MODEL, w.get(p + "attn_norm.weight"));
            float[] qkv = matmul(xn, seq, D_MODEL, qWidth + kWidth + vWidth, w.get(p + "attn_qkv.weight"));
            float[] q = new float[seq * qWidth];
            float[] k = new float[seq * kWidth];
            float[] v = new float[seq * vWidth];
            for (int r = 0; r < seq; r++) {
                int src = r * (qWidth + kWidth + vWidth);
                System.arraycopy(qkv, src, q, r * qWidth, qWidth);
                System.arraycopy(qkv, src + qWidth, k, r * kWidth, kWidth);
                System.arraycopy(qkv, src + qWidth + kWidth, v, r * vWidth, vWidth);
            }
            float theta = sliding ? SWA_THETA : THETA;
            applyRope(q, seq, HEADS, KEY_DIM, KEY_DIM, theta, startPos);
            applyRope(k, seq, kvHeads, KEY_DIM, KEY_DIM, theta, startPos);
            int kvLen = startPos + seq;
            float[] keys = new float[HEADS * kvLen * KEY_DIM];
            float[] vals = new float[HEADS * kvLen * VALUE_DIM];
            for (int h = 0; h < HEADS; h++) {
                int kvh = h / (HEADS / kvHeads);
                for (int c = 0; c < kvLen; c++) {
                    if (c < startPos) {
                        // Only single-layer previous arrays are used in tests; for
                        // simplicity previous prompt state is recomputed via reference.
                        throw new UnsupportedOperationException();
                    } else {
                        int row = c - startPos;
                        System.arraycopy(k, row * kWidth + kvh * KEY_DIM,
                                keys, (h * kvLen + c) * KEY_DIM, KEY_DIM);
                        System.arraycopy(v, row * vWidth + kvh * VALUE_DIM,
                                vals, (h * kvLen + c) * VALUE_DIM, VALUE_DIM);
                    }
                }
            }
            float[] sinks = w.get(p + "attn_sinks.weight");
            float scale = (float) (1.0 / Math.sqrt(KEY_DIM));
            float[] attn = new float[seq * HEADS * VALUE_DIM];
            for (int h = 0; h < HEADS; h++) {
                int kvh = h / (HEADS / kvHeads);
                for (int r = 0; r < seq; r++) {
                    int pos = startPos + r;
                    int min = sliding ? Math.max(0, pos - WINDOW + 1) : 0;
                    int maxC = pos;
                    int n = maxC - min + 1;
                    double[] scores = new double[n];
                    double max = Double.NEGATIVE_INFINITY;
                    for (int c = min; c <= maxC; c++) {
                        double dot = 0;
                        for (int d = 0; d < KEY_DIM; d++) {
                            dot += (double) q[r * qWidth + h * KEY_DIM + d]
                                    * keys[(h * kvLen + c) * KEY_DIM + d];
                        }
                        scores[c - min] = dot * scale;
                        max = Math.max(max, scores[c - min]);
                    }
                    double sink = sinks == null ? Double.NEGATIVE_INFINITY : sinks[h];
                    double maxAll = Math.max(max, sink);
                    double sum = sink == Double.NEGATIVE_INFINITY ? 0 : Math.exp(sink - maxAll);
                    for (int i = 0; i < n; i++) {
                        scores[i] = Math.exp(scores[i] - maxAll);
                        sum += scores[i];
                    }
                    for (int d = 0; d < VALUE_DIM; d++) {
                        double acc = 0;
                        for (int i = 0; i < n; i++) {
                            acc += scores[i] / sum * vals[(h * kvLen + min + i) * VALUE_DIM + d];
                        }
                        attn[(r * HEADS + h) * VALUE_DIM + d] = (float) acc;
                    }
                }
            }
            float[] o = matmul(attn, seq, HEADS * VALUE_DIM, D_MODEL, w.get(p + "attn_output.weight"));
            for (int i = 0; i < o.length; i++) o[i] *= VALUE_SCALE;
            for (int i = 0; i < x.length; i++) x[i] += o[i];

            float[] xn2 = rmsNorm(x, seq, D_MODEL, w.get(p + "ffn_norm.weight"));
            float[] router = matmul(xn2, seq, D_MODEL, EXPERTS, w.get(p + "ffn_gate_inp.weight"));
            float[] bias = w.get(p + "exp_probs_b.bias");
            float[] moeOut = new float[seq * D_MODEL];
            for (int r = 0; r < seq; r++) {
                double[] prob = new double[EXPERTS];
                double[] select = new double[EXPERTS];
                for (int e = 0; e < EXPERTS; e++) {
                    double z = router[r * EXPERTS + e];
                    prob[e] = 1.0 / (1.0 + Math.exp(-z));
                    select[e] = prob[e] + bias[e];
                }
                Integer[] order = new Integer[EXPERTS];
                for (int e = 0; e < EXPERTS; e++) order[e] = e;
                java.util.Arrays.sort(order, (a, c) -> Double.compare(select[c], select[a]));
                double sum = 0;
                for (int s = 0; s < USED; s++) sum += prob[order[s]];
                double clamp = Math.max(sum, 6.103515625e-5);
                float[] xrow = java.util.Arrays.copyOfRange(xn2, r * D_MODEL, (r + 1) * D_MODEL);
                for (int s = 0; s < USED; s++) {
                    int e = order[s];
                    float ew = (float) (prob[e] / clamp);
                    float[] g = expertMatVec(w.get(p + "ffn_gate_exps.weight"), e, EXP_FFN, D_MODEL, xrow);
                    float[] u = expertMatVec(w.get(p + "ffn_up_exps.weight"), e, EXP_FFN, D_MODEL, xrow);
                    float[] h = new float[EXP_FFN];
                    for (int j = 0; j < EXP_FFN; j++) {
                        h[j] = (float) (g[j] / (1.0 + Math.exp(-g[j]))) * u[j];
                    }
                    float[] d = expertMatVec(w.get(p + "ffn_down_exps.weight"), e, D_MODEL, EXP_FFN, h);
                    for (int i = 0; i < D_MODEL; i++) {
                        moeOut[r * D_MODEL + i] += ew * d[i];
                    }
                }
            }
            for (int i = 0; i < x.length; i++) x[i] += moeOut[i];
        }
        float[] xn = rmsNorm(x, seq, D_MODEL, w.get("output_norm.weight"));
        float[] logits = matmul(xn, seq, D_MODEL, VOCAB, w.get("output.weight"));
        return java.util.Arrays.copyOfRange(logits, (seq - 1) * VOCAB, seq * VOCAB);
    }

    private static float[] rmsNorm(float[] x, int rows, int dim, float[] w) {
        float[] y = new float[x.length];
        for (int r = 0; r < rows; r++) {
            double ss = 0;
            for (int c = 0; c < dim; c++) ss += (double) x[r * dim + c] * x[r * dim + c];
            float inv = (float) (1.0 / Math.sqrt(ss / dim + EPS));
            for (int c = 0; c < dim; c++) y[r * dim + c] = x[r * dim + c] * inv * w[c];
        }
        return y;
    }

    private static float[] matmul(float[] x, int rows, int in, int out, float[] w) {
        float[] y = new float[rows * out];
        for (int r = 0; r < rows; r++) {
            for (int k = 0; k < in; k++) {
                float xv = x[r * in + k];
                int wb = k * out;
                for (int c = 0; c < out; c++) y[r * out + c] += xv * w[wb + c];
            }
        }
        return y;
    }

    private static void applyRope(float[] data, int rows, int heads, int headDim, int rotDim,
                                  float theta, int startPos) {
        int half = rotDim / 2;
        for (int r = 0; r < rows; r++) {
            int pos = startPos + r;
            for (int h = 0; h < heads; h++) {
                int base = (r * heads + h) * headDim;
                for (int p = 0; p < half; p++) {
                    double inv = 1.0 / Math.pow(theta, (double) (2 * p) / rotDim);
                    double angle = pos * inv;
                    float c = (float) Math.cos(angle);
                    float s = (float) Math.sin(angle);
                    int i = p, j = p + half;
                    float a = data[base + i], b = data[base + j];
                    data[base + i] = a * c - b * s;
                    data[base + j] = a * s + b * c;
                }
            }
        }
    }

    private static float[] expertMatVec(float[] w, int expert, int out, int in, float[] x) {
        float[] y = new float[out];
        int base = expert * out * in;
        for (int o = 0; o < out; o++) {
            double acc = 0;
            for (int i = 0; i < in; i++) acc += w[base + o * in + i] * x[i];
            y[o] = (float) acc;
        }
        return y;
    }

    // ---------------- fixture helpers ----------------

    private static void addVec(Map<String, float[]> w, List<TensorEntry> entries, int[] ids,
                               String name, int n, Random rnd) {
        float[] data = rand(rnd, n);
        w.put(name, data);
        entries.add(entry(ids[0]++, name, new long[]{n}, data));
    }

    private static void addMat(Map<String, float[]> w, List<TensorEntry> entries, int[] ids,
                               String name, int in, int out, Random rnd) {
        float[] data = rand(rnd, in * out);
        w.put(name, data);
        entries.add(entry(ids[0]++, name, new long[]{in, out}, data));
    }

    private static void addExpert(Map<String, float[]> w, List<TensorEntry> entries, int[] ids,
                                  String name, int in, int out, int experts, Random rnd) {
        float[] data = rand(rnd, in * out * experts);
        w.put(name, data);
        entries.add(entry(ids[0]++, name, new long[]{in, out, experts}, data));
    }

    private static TensorEntry entry(int id, String name, long[] shape, float[] data) {
        return new TensorEntry(id, name, DType.F32, shape, 0, 0, data.length * 4L,
                data.length * 4L, 0, "", TensorStores.eager(data));
    }

    private static float[] rand(Random rnd, int n) {
        float[] a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float) (rnd.nextGaussian() * 0.35);
        return a;
    }

    private static int argmax(float[] v) {
        int best = 0;
        for (int i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
        return best;
    }

    private static void assertClose(float[] ref, float[] got, float tol, String what) {
        assertEquals(ref.length, got.length, what);
        float max = 0f;
        for (int i = 0; i < ref.length; i++) max = Math.max(max, Math.abs(ref[i] - got[i]));
        assertTrue(max <= tol, what + " maxDiff=" + max + " tol=" + tol);
    }
}
