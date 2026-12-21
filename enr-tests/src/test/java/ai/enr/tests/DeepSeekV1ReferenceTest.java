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
import ai.enr.inference.arch.DeepSeekV1Adapter;
import ai.enr.inference.arch.ExecutionPlanner;
import ai.enr.inference.arch.GgufModelView;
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
 * Independent reference verification of original DeepSeek V1 ({@code deepseek}):
 * leading dense SwiGLU layers followed by softmax-gated routed MoE with a
 * gated shared SwiGLU expert, using the shared dense Transformer executor.
 */
class DeepSeekV1ReferenceTest {

    private static final int VOCAB = 7, D_MODEL = 8, HEADS = 2, KV_HEADS = 1, HEAD_DIM = 4;
    private static final int DFF = 5, BLOCKS = 2, LEAD = 1, EXPERTS = 4, USED = 2, EXP_FFN = 3;
    private static final int SHARED = 1;
    private static final float EPS = 1e-5f;
    private static final float THETA = 10000f;

    @Test
    void deepSeekV1DenseLeadAndMoESharedMatchesReference() {
        Random rnd = new Random(1616);
        Architecture arch = new Architecture()
                .family("deepseek").vocabSize(VOCAB).dModel(D_MODEL).numHeads(HEADS)
                .numKvHeads(KV_HEADS).numBlocks(BLOCKS).dff(DFF).maxSeqLen(32)
                .normType("rms_norm").normEps(EPS).positionalEncoding("rope")
                .ropeTheta(THETA).ropeDim(HEAD_DIM).embeddingTied(false)
                .leadingDenseBlockCount(LEAD).expertCount(EXPERTS).expertUsedCount(USED)
                .expertFfnLength(EXP_FFN).expertSharedCount(SHARED)
                .expertWeightsScale(1.0f).expertWeightsNorm(false);
        DeepSeekV1Adapter adapter = new DeepSeekV1Adapter();
        var spec = adapter.denseTransformerSpec(arch);

        Map<String, float[]> w = new LinkedHashMap<>();
        List<TensorEntry> entries = new ArrayList<>();
        int[] ids = {0};
        w.put("token_embd.weight", rand(rnd, VOCAB * D_MODEL));
        entries.add(entry(ids[0]++, "token_embd.weight", new long[]{VOCAB, D_MODEL}, w.get("token_embd.weight")));
        addVec(w, entries, ids, "output_norm.weight", D_MODEL, rnd);
        addMat(w, entries, ids, "output.weight", D_MODEL, VOCAB, rnd);
        for (int b = 0; b < BLOCKS; b++) {
            String p = "blk." + b + ".";
            addVec(w, entries, ids, p + "attn_norm.weight", D_MODEL, rnd);
            addVec(w, entries, ids, p + "ffn_norm.weight", D_MODEL, rnd);
            addMat(w, entries, ids, p + "attn_q.weight", D_MODEL, HEADS * HEAD_DIM, rnd);
            addMat(w, entries, ids, p + "attn_k.weight", D_MODEL, KV_HEADS * HEAD_DIM, rnd);
            addMat(w, entries, ids, p + "attn_v.weight", D_MODEL, KV_HEADS * HEAD_DIM, rnd);
            addMat(w, entries, ids, p + "attn_output.weight", HEADS * HEAD_DIM, D_MODEL, rnd);
            if (b < LEAD) {
                addMat(w, entries, ids, p + "ffn_gate.weight", D_MODEL, DFF, rnd);
                addMat(w, entries, ids, p + "ffn_up.weight", D_MODEL, DFF, rnd);
                addMat(w, entries, ids, p + "ffn_down.weight", DFF, D_MODEL, rnd);
            } else {
                addMat(w, entries, ids, p + "ffn_gate_inp.weight", D_MODEL, EXPERTS, rnd);
                addExpert(w, entries, ids, p + "ffn_gate_exps.weight", D_MODEL, EXP_FFN, EXPERTS, rnd);
                addExpert(w, entries, ids, p + "ffn_up_exps.weight", D_MODEL, EXP_FFN, EXPERTS, rnd);
                addExpert(w, entries, ids, p + "ffn_down_exps.weight", EXP_FFN, D_MODEL, EXPERTS, rnd);
                int sharedWidth = SHARED * EXP_FFN;
                addMat(w, entries, ids, p + "ffn_gate_shexp.weight", D_MODEL, sharedWidth, rnd);
                addMat(w, entries, ids, p + "ffn_up_shexp.weight", D_MODEL, sharedWidth, rnd);
                addMat(w, entries, ids, p + "ffn_down_shexp.weight", sharedWidth, D_MODEL, rnd);
            }
        }
        LoadedModel model = new LoadedModel(ModelFormat.GGUF_V3, "3", "deepseek-v1-synthetic", 0, "",
                arch, new TokenizerInfo(), Map.of(), entries);
        TransformerConfig config = TransformerConfig.from(arch);
        Transformer t = new Transformer(config, new ModelWeights(model), new CpuBackend(),
                adapter.denseTransformerLayout(), spec);
        int[] prompt = {2, 5, 1};
        KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), 32);
        float[] got = t.forward(prompt, kv);
        float[] ref = referenceForward(w, prompt);
        assertClose(ref, got, 2e-3f, "deepseek v1 prefill");

        int next = argmax(got);
        float[] inc = t.forward(new int[]{next}, kv);
        Transformer t2 = new Transformer(config, new ModelWeights(model), new CpuBackend(),
                adapter.denseTransformerLayout(), spec);
        KVCache kv2 = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), 32);
        int[] full = {2, 5, 1, next};
        assertClose(t2.forward(full, kv2), inc, 2e-3f, "deepseek v1 incremental vs fresh");
    }

    @Test
    void deepSeekV1AdapterDescriptorAndPlanAreExecutable() {
        Map<String, Object> kv = new LinkedHashMap<>();
        kv.put("general.architecture", "deepseek");
        kv.put("deepseek.embedding_length", 2048);
        kv.put("deepseek.attention.head_count", 16);
        kv.put("deepseek.attention.head_count_kv", 16);
        kv.put("deepseek.block_count", 28);
        kv.put("deepseek.feed_forward_length", 10944);
        kv.put("deepseek.context_length", 4096);
        kv.put("deepseek.attention.layer_norm_rms_epsilon", 1e-6f);
        kv.put("deepseek.rope.freq_base", 10000f);
        kv.put("deepseek.rope.dimension_count", 128);
        kv.put("deepseek.leading_dense_block_count", 1);
        kv.put("deepseek.expert_count", 64);
        kv.put("deepseek.expert_used_count", 6);
        kv.put("deepseek.expert_feed_forward_length", 1408);
        kv.put("deepseek.expert_shared_count", 2);
        kv.put("deepseek.expert_weights_scale", 1.0f);
        kv.put("tokenizer.ggml.tokens", List.of("<unk>", "<s>", "</s>"));
        GgufModelView view = new GgufModelView(kv, List.of("token_embd.weight", "output.weight"));
        ArchitectureAdapter adapter = ArchitectureRegistry.withBuiltins().find("deepseek").orElseThrow();
        ArchitectureDescriptor d = adapter.describe(view);
        assertEquals("deepseek", d.family());
        assertEquals(ArchitectureDescriptor.MlpKind.DENSE_SWIGLU, d.layerMlps().get(0));
        assertEquals(ArchitectureDescriptor.MlpKind.MOE_TOPK, d.layerMlps().get(1));
        assertNotNull(d.moe());
        assertEquals(64, d.moe().expertCount());
        assertEquals(2 * 1408, d.moe().sharedExpertFfnLength());
        assertNull(d.mla(), "DeepSeek V1 has no MLA");
        assertTrue(d.requiredCapabilities().contains(ArchitectureDescriptor.Capability.MOE_TOPK));
        assertTrue(new ExecutionPlanner().plan(d, RuntimeCapabilities.current()).executable());
    }

    private static float[] referenceForward(Map<String, float[]> w, int[] ids) {
        int seq = ids.length;
        float[] emb = w.get("token_embd.weight");
        float[] x = new float[seq * D_MODEL];
        for (int r = 0; r < seq; r++) {
            System.arraycopy(emb, ids[r] * D_MODEL, x, r * D_MODEL, D_MODEL);
        }
        for (int b = 0; b < BLOCKS; b++) {
            String p = "blk." + b + ".";
            float[] xn = rmsNorm(x, seq, D_MODEL, w.get(p + "attn_norm.weight"));
            int qWidth = HEADS * HEAD_DIM, kvWidth = KV_HEADS * HEAD_DIM;
            float[] q = matmul(xn, seq, D_MODEL, qWidth, w.get(p + "attn_q.weight"));
            float[] k = matmul(xn, seq, D_MODEL, kvWidth, w.get(p + "attn_k.weight"));
            float[] v = matmul(xn, seq, D_MODEL, kvWidth, w.get(p + "attn_v.weight"));
            applyRope(q, seq, HEADS, HEAD_DIM);
            applyRope(k, seq, KV_HEADS, HEAD_DIM);
            float[] attn = new float[seq * HEADS * HEAD_DIM];
            float scale = (float) (1.0 / Math.sqrt(HEAD_DIM));
            for (int h = 0; h < HEADS; h++) {
                int kvh = h / (HEADS / KV_HEADS);
                for (int r = 0; r < seq; r++) {
                    double[] scores = new double[r + 1];
                    double max = Double.NEGATIVE_INFINITY;
                    for (int c = 0; c <= r; c++) {
                        double dot = 0;
                        for (int d = 0; d < HEAD_DIM; d++) {
                            dot += (double) q[(r * HEADS + h) * HEAD_DIM + d]
                                    * k[(c * KV_HEADS + kvh) * HEAD_DIM + d];
                        }
                        scores[c] = dot * scale;
                        max = Math.max(max, scores[c]);
                    }
                    double sum = 0;
                    for (int c = 0; c <= r; c++) {
                        scores[c] = Math.exp(scores[c] - max);
                        sum += scores[c];
                    }
                    for (int d = 0; d < HEAD_DIM; d++) {
                        double acc = 0;
                        for (int c = 0; c <= r; c++) {
                            acc += scores[c] / sum * v[(c * KV_HEADS + kvh) * HEAD_DIM + d];
                        }
                        attn[(r * HEADS + h) * HEAD_DIM + d] = (float) acc;
                    }
                }
            }
            float[] o = matmul(attn, seq, HEADS * HEAD_DIM, D_MODEL, w.get(p + "attn_output.weight"));
            for (int i = 0; i < x.length; i++) x[i] += o[i];
            float[] xn2 = rmsNorm(x, seq, D_MODEL, w.get(p + "ffn_norm.weight"));
            float[] ffn;
            if (b < LEAD) {
                float[] g = matmul(xn2, seq, D_MODEL, DFF, w.get(p + "ffn_gate.weight"));
                float[] u = matmul(xn2, seq, D_MODEL, DFF, w.get(p + "ffn_up.weight"));
                float[] h = new float[seq * DFF];
                for (int i = 0; i < h.length; i++) {
                    float gv = g[i];
                    h[i] = (float) (gv / (1.0 + Math.exp(-gv))) * u[i];
                }
                ffn = matmul(h, seq, DFF, D_MODEL, w.get(p + "ffn_down.weight"));
            } else {
                float[] router = matmul(xn2, seq, D_MODEL, EXPERTS, w.get(p + "ffn_gate_inp.weight"));
                float[] out = new float[seq * D_MODEL];
                for (int r = 0; r < seq; r++) {
                    double[] prob = new double[EXPERTS];
                    double max = Double.NEGATIVE_INFINITY;
                    for (int e = 0; e < EXPERTS; e++) max = Math.max(max, router[r * EXPERTS + e]);
                    double sum = 0;
                    for (int e = 0; e < EXPERTS; e++) {
                        prob[e] = Math.exp(router[r * EXPERTS + e] - max);
                        sum += prob[e];
                    }
                    for (int e = 0; e < EXPERTS; e++) prob[e] /= sum;
                    Integer[] order = new Integer[EXPERTS];
                    for (int e = 0; e < EXPERTS; e++) order[e] = e;
                    java.util.Arrays.sort(order, (a, c) -> Double.compare(prob[c], prob[a]));
                    float[] xrow = java.util.Arrays.copyOfRange(xn2, r * D_MODEL, (r + 1) * D_MODEL);
                    for (int s = 0; s < USED; s++) {
                        int e = order[s];
                        float ew = (float) prob[e];
                        float[] g = expertMatVec(w.get(p + "ffn_gate_exps.weight"), e, EXP_FFN, D_MODEL, xrow);
                        float[] u = expertMatVec(w.get(p + "ffn_up_exps.weight"), e, EXP_FFN, D_MODEL, xrow);
                        float[] h = new float[EXP_FFN];
                        for (int j = 0; j < EXP_FFN; j++) {
                            h[j] = (float) (g[j] / (1.0 + Math.exp(-g[j]))) * u[j];
                        }
                        float[] dd = expertMatVec(w.get(p + "ffn_down_exps.weight"), e, D_MODEL, EXP_FFN, h);
                        for (int i = 0; i < D_MODEL; i++) out[r * D_MODEL + i] += ew * dd[i];
                    }
                    // Full gated shared expert added unscaled.
                    float[] sg = matvec(w.get(p + "ffn_gate_shexp.weight"), D_MODEL, EXP_FFN * SHARED, xrow);
                    float[] su = matvec(w.get(p + "ffn_up_shexp.weight"), D_MODEL, EXP_FFN * SHARED, xrow);
                    float[] sh = new float[EXP_FFN * SHARED];
                    for (int j = 0; j < sh.length; j++) {
                        sh[j] = (float) (sg[j] / (1.0 + Math.exp(-sg[j]))) * su[j];
                    }
                    float[] sd = matvec(w.get(p + "ffn_down_shexp.weight"), EXP_FFN * SHARED, D_MODEL, sh);
                    for (int i = 0; i < D_MODEL; i++) out[r * D_MODEL + i] += sd[i];
                }
                ffn = out;
            }
            for (int i = 0; i < x.length; i++) x[i] += ffn[i];
        }
        float[] xn = rmsNorm(x, seq, D_MODEL, w.get("output_norm.weight"));
        float[] logits = matmul(xn, seq, D_MODEL, VOCAB, w.get("output.weight"));
        return java.util.Arrays.copyOfRange(logits, (seq - 1) * VOCAB, seq * VOCAB);
    }

    private static float[] matvec(float[] w, int in, int out, float[] x) {
        float[] y = new float[out];
        for (int o = 0; o < out; o++) {
            double acc = 0;
            for (int i = 0; i < in; i++) acc += w[i * out + o] * x[i];
            y[o] = (float) acc;
        }
        return y;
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

    private static void applyRope(float[] data, int rows, int heads, int headDim) {
        int half = headDim / 2;
        for (int r = 0; r < rows; r++) {
            for (int h = 0; h < heads; h++) {
                int base = (r * heads + h) * headDim;
                for (int p = 0; p < half; p++) {
                    double inv = 1.0 / Math.pow(THETA, (double) (2 * p) / headDim);
                    double angle = r * inv;
                    float c = (float) Math.cos(angle), s = (float) Math.sin(angle);
                    int i = 2 * p, j = 2 * p + 1;
                    float a = data[base + i], b = data[base + j];
                    data[base + i] = a * c - b * s;
                    data[base + j] = a * s + b * c;
                }
            }
        }
    }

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
