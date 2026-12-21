package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.core.tensor.DType;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.Transformer;
import ai.enr.inference.TransformerConfig;
import ai.enr.inference.arch.ArchitectureAdapter;
import ai.enr.inference.arch.DenseTransformerLayout;
import ai.enr.inference.arch.Gemma2Adapter;
import ai.enr.inference.arch.Gemma3Adapter;
import ai.enr.inference.arch.GemmaAdapter;
import ai.enr.inference.arch.NemotronAdapter;
import ai.enr.inference.arch.Phi2Adapter;
import ai.enr.inference.arch.Phi3Adapter;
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

/** Independent CPU references for the shared dense-executor family extensions. */
class DenseExtensionsReferenceTest {

    private static final float EPS = 1e-5f;
    private static final float THETA = 10000f;

    @Test
    void phi2LayerNormParallelResidualGeluMatchesReference() {
        Random rnd = new Random(101);
        int vocab = 5, d = 4, heads = 2, hd = 2, dff = 4, blocks = 1;
        Architecture arch = new Architecture().family("phi2").vocabSize(vocab).dModel(d)
                .numHeads(heads).numKvHeads(heads).numBlocks(blocks).dff(dff).maxSeqLen(32)
                .normType("layer_norm").normEps(EPS).positionalEncoding("rope")
                .ropeTheta(THETA).ropeDim(hd).embeddingTied(false);
        Fixture f = new Fixture(rnd, vocab, d);
        f.emb("token_embd.weight", vocab, d);
        f.vec("output_norm.weight", d); f.vec("output_norm.bias", d);
        f.mat("output.weight", d, vocab); f.vec("output.bias", vocab);
        f.vec("blk.0.attn_norm.weight", d); f.vec("blk.0.attn_norm.bias", d);
        f.mat("blk.0.attn_q.weight", d, heads * hd);
        f.mat("blk.0.attn_k.weight", d, heads * hd);
        f.mat("blk.0.attn_v.weight", d, heads * hd);
        f.vec("blk.0.attn_q.bias", heads * hd);
        f.vec("blk.0.attn_k.bias", heads * hd);
        f.vec("blk.0.attn_v.bias", heads * hd);
        f.mat("blk.0.attn_output.weight", heads * hd, d);
        f.vec("blk.0.attn_output.bias", d);
        f.mat("blk.0.ffn_up.weight", d, dff); f.vec("blk.0.ffn_up.bias", dff);
        f.mat("blk.0.ffn_down.weight", dff, d); f.vec("blk.0.ffn_down.bias", d);

        Phi2Adapter adapter = new Phi2Adapter();
        Transformer t = build(arch, f, adapter.denseTransformerLayout(), adapter.denseTransformerSpec(arch));
        int[] prompt = {1, 3};
        float[] got = t.forward(prompt, kv(arch, 32));
        float[] ref = phi2Reference(f.w, prompt, vocab, d, heads, hd, dff);
        assertClose(ref, got, 2e-4f, "phi2");
    }

    @Test
    void phi3FusedQkvAndFusedGateUpMatchesReference() {
        Random rnd = new Random(202);
        int vocab = 5, d = 4, heads = 2, kvHeads = 1, hd = 2, dff = 3, blocks = 1;
        Architecture arch = new Architecture().family("phi3").vocabSize(vocab).dModel(d)
                .numHeads(heads).numKvHeads(kvHeads).numBlocks(blocks).dff(dff).maxSeqLen(32)
                .normType("rms_norm").normEps(EPS).positionalEncoding("rope")
                .ropeTheta(THETA).ropeDim(2).embeddingTied(false).keyLength(hd).valueLength(hd);
        Fixture f = new Fixture(rnd, vocab, d);
        f.emb("token_embd.weight", vocab, d);
        f.vec("output_norm.weight", d);
        f.mat("output.weight", d, vocab); f.vec("output.bias", vocab);
        f.vec("blk.0.attn_norm.weight", d); f.vec("blk.0.ffn_norm.weight", d);
        int qw = heads * hd, kw = kvHeads * hd;
        f.mat("blk.0.attn_qkv.weight", d, qw + kw + kw);
        f.mat("blk.0.attn_output.weight", qw, d);
        f.mat("blk.0.ffn_up.weight", d, 2 * dff);
        f.mat("blk.0.ffn_down.weight", dff, d);

        Phi3Adapter adapter = new Phi3Adapter();
        Transformer t = build(arch, f, adapter.denseTransformerLayout(), adapter.denseTransformerSpec(arch));
        int[] prompt = {2, 4};
        float[] got = t.forward(prompt, kv(arch, 32));
        float[] ref = phi3Reference(f.w, prompt, vocab, d, heads, kvHeads, hd, dff);
        assertClose(ref, got, 2e-4f, "phi3");
    }

    @Test
    void gemma2PostNormSwaSoftcapMatchesReference() {
        checkGemma(new Gemma2Adapter(), false, 303);
    }

    @Test
    void gemma3QkNormPostNormFinalSoftcapMatchesReference() {
        checkGemma(new Gemma3Adapter(), true, 404);
    }

    @Test
    void gemma1ScaledEmbeddingGeGluMatchesReference() {
        checkGemma(new GemmaAdapter(), false, 505);
    }

    private static void checkGemma(ArchitectureAdapter adapter, boolean qkNorm, int seed) {
        Random rnd = new Random(seed);
        int vocab = 5, d = 4, heads = 1, hd = 4, dff = 4, blocks = 3;
        boolean gemma2 = adapter.id().equals("gemma2");
        boolean gemma3 = adapter.id().equals("gemma3");
        Architecture arch = new Architecture().family(adapter.id()).vocabSize(vocab).dModel(d)
                .numHeads(heads).numKvHeads(1).numBlocks(blocks).dff(dff).maxSeqLen(32)
                .normType("rms_norm").normEps(EPS).positionalEncoding("rope")
                .ropeTheta(THETA).ropeDim(hd).embeddingTied(true)
                .keyLength(hd).valueLength(hd);
        if (gemma2) {
            arch.attentionLogitSoftcap(50f).finalLogitSoftcap(30f)
                    .slidingWindow(2).slidingWindowPattern(2);
        }
        if (gemma3) {
            arch.finalLogitSoftcap(30f).slidingWindow(2).slidingWindowPattern(2)
                    .slidingWindowRopeTheta(THETA);
        }
        Fixture f = new Fixture(rnd, vocab, d);
        f.emb("token_embd.weight", vocab, d);
        f.vec("output_norm.weight", d);
        for (int b = 0; b < blocks; b++) {
            String p = "blk." + b + ".";
            f.vec(p + "attn_norm.weight", d);
            f.vec(p + "ffn_norm.weight", d);
            f.mat(p + "attn_q.weight", d, heads * hd);
            f.mat(p + "attn_k.weight", d, heads * hd);
            f.mat(p + "attn_v.weight", d, heads * hd);
            f.mat(p + "attn_output.weight", heads * hd, d);
            f.mat(p + "ffn_gate.weight", d, dff);
            f.mat(p + "ffn_up.weight", d, dff);
            f.mat(p + "ffn_down.weight", dff, d);
            if (gemma2 || gemma3) {
                f.vec(p + "post_attention_norm.weight", d);
                f.vec(p + "post_ffw_norm.weight", d);
            }
            if (qkNorm) {
                f.vec(p + "attn_q_norm.weight", hd);
                f.vec(p + "attn_k_norm.weight", hd);
            }
        }
        Transformer t = build(arch, f, adapter.denseTransformerLayout(), adapter.denseTransformerSpec(arch));
        int[] prompt = {1, 4, 2};
        float[] got = t.forward(prompt, kv(arch, 32));
        float[] ref = gemmaReference(f.w, prompt, vocab, d, heads, hd, dff, blocks,
                gemma2, gemma3, qkNorm, adapter.id().equals("gemma"));
        assertClose(ref, got, 3e-4f, adapter.id());
    }

    @Test
    void nemotronDenseLayerNormReluSquaredMatchesReference() {
        Random rnd = new Random(606);
        int vocab = 5, d = 4, heads = 2, kvHeads = 2, hd = 2, dff = 4, blocks = 1;
        Architecture arch = new Architecture().family("nemotron").vocabSize(vocab).dModel(d)
                .numHeads(heads).numKvHeads(kvHeads).numBlocks(blocks).dff(dff).maxSeqLen(32)
                .normType("layer_norm").normEps(EPS).positionalEncoding("rope")
                .ropeTheta(THETA).ropeDim(2).embeddingTied(false).keyLength(hd).valueLength(hd);
        Fixture f = new Fixture(rnd, vocab, d);
        f.emb("token_embd.weight", vocab, d);
        f.vec("output_norm.weight", d); f.vec("output_norm.bias", d);
        f.mat("output.weight", d, vocab);
        f.vec("blk.0.attn_norm.weight", d); f.vec("blk.0.attn_norm.bias", d);
        f.vec("blk.0.ffn_norm.weight", d); f.vec("blk.0.ffn_norm.bias", d);
        f.mat("blk.0.attn_q.weight", d, heads * hd);
        f.mat("blk.0.attn_k.weight", d, kvHeads * hd);
        f.mat("blk.0.attn_v.weight", d, kvHeads * hd);
        f.mat("blk.0.attn_output.weight", heads * hd, d);
        f.vec("blk.0.attn_output.bias", d);
        f.mat("blk.0.ffn_up.weight", d, dff); f.vec("blk.0.ffn_up.bias", dff);
        f.mat("blk.0.ffn_down.weight", dff, d); f.vec("blk.0.ffn_down.bias", d);

        NemotronAdapter adapter = new NemotronAdapter();
        Transformer t = build(arch, f, adapter.denseTransformerLayout(), adapter.denseTransformerSpec(arch));
        int[] prompt = {2, 4};
        float[] got = t.forward(prompt, kv(arch, 32));
        float[] ref = nemotronReference(f.w, prompt, vocab, d, heads, kvHeads, hd, dff);
        assertClose(ref, got, 2e-4f, "nemotron");
    }

    // ---------------- shared build/fixture ----------------

    private static Transformer build(Architecture arch, Fixture f,
                                    DenseTransformerLayout layout, ai.enr.inference.arch.DenseTransformerSpec spec) {
        LoadedModel model = new LoadedModel(ModelFormat.GGUF_V3, "3", arch.family() + "-synthetic", 0, "",
                f.modelArch(arch), new TokenizerInfo(), Map.of(), f.entries);
        return new Transformer(TransformerConfig.from(arch), new ModelWeights(model),
                new CpuBackend(), layout, spec);
    }

    private static KVCache kv(Architecture arch, int maxSeq) {
        return new KVCache(arch.numBlocks(), arch.numKvHeads(), arch.keyLength(), maxSeq);
    }

    private static final class Fixture {
        final Random rnd;
        final int vocab;
        final int dModel;
        final Map<String, float[]> w = new LinkedHashMap<>();
        final List<TensorEntry> entries = new ArrayList<>();
        int nextId;

        Fixture(Random rnd, int vocab, int dModel) {
            this.rnd = rnd;
            this.vocab = vocab;
            this.dModel = dModel;
        }

        Architecture modelArch(Architecture arch) {
            return arch;
        }

        void emb(String name, int rows, int cols) {
            add(name, new long[]{rows, cols}, rand(rnd, rows * cols));
        }

        void vec(String name, int n) {
            add(name, new long[]{n}, rand(rnd, n));
        }

        void mat(String name, int in, int out) {
            add(name, new long[]{in, out}, rand(rnd, in * out));
        }

        private void add(String name, long[] shape, float[] data) {
            w.put(name, data);
            entries.add(new TensorEntry(nextId++, name, DType.F32, shape, 0, 0,
                    data.length * 4L, data.length * 4L, 0, "", TensorStores.eager(data)));
        }
    }

    // ---------------- references ----------------

    private static float[] phi2Reference(Map<String, float[]> w, int[] ids, int vocab,
                                         int d, int heads, int hd, int dff) {
        int seq = ids.length;
        float[] x = embed(w.get("token_embd.weight"), ids, d);
        float[] xn = layerNorm(x, seq, d, w.get("blk.0.attn_norm.weight"),
                w.get("blk.0.attn_norm.bias"));
        int width = heads * hd;
        float[] q = addBias(matmul(xn, seq, d, width, w.get("blk.0.attn_q.weight")), seq, width, w.get("blk.0.attn_q.bias"));
        float[] k = addBias(matmul(xn, seq, d, width, w.get("blk.0.attn_k.weight")), seq, width, w.get("blk.0.attn_k.bias"));
        float[] v = addBias(matmul(xn, seq, d, width, w.get("blk.0.attn_v.weight")), seq, width, w.get("blk.0.attn_v.bias"));
        applyRope(q, seq, heads, hd, hd, THETA, 0);
        applyRope(k, seq, heads, hd, hd, THETA, 0);
        float[] attn = attention(q, k, v, seq, heads, heads, hd, hd, (float) (1.0 / Math.sqrt(hd)),
                0, 0f, null);
        float[] o = addBias(matmul(attn, seq, width, d, w.get("blk.0.attn_output.weight")),
                seq, d, w.get("blk.0.attn_output.bias"));
        float[] up = addBias(matmul(xn, seq, d, dff, w.get("blk.0.ffn_up.weight")),
                seq, dff, w.get("blk.0.ffn_up.bias"));
        for (int i = 0; i < up.length; i++) up[i] = gelu(up[i]);
        float[] down = addBias(matmul(up, seq, dff, d, w.get("blk.0.ffn_down.weight")),
                seq, d, w.get("blk.0.ffn_down.bias"));
        float[] y = new float[x.length];
        for (int i = 0; i < x.length; i++) y[i] = x[i] + o[i] + down[i];
        float[] yn = layerNorm(y, seq, d, w.get("output_norm.weight"), w.get("output_norm.bias"));
        float[] logits = addBias(matmul(yn, seq, d, vocab, w.get("output.weight")),
                seq, vocab, w.get("output.bias"));
        return last(logits, seq, vocab);
    }

    private static float[] phi3Reference(Map<String, float[]> w, int[] ids, int vocab,
                                         int d, int heads, int kvHeads, int hd, int dff) {
        int seq = ids.length;
        float[] x = embed(w.get("token_embd.weight"), ids, d);
        float[] xn = rmsNorm(x, seq, d, w.get("blk.0.attn_norm.weight"));
        int qw = heads * hd, kw = kvHeads * hd;
        float[] qkv = matmul(xn, seq, d, qw + kw + kw, w.get("blk.0.attn_qkv.weight"));
        float[] q = new float[seq * qw], k = new float[seq * kw], v = new float[seq * kw];
        for (int r = 0; r < seq; r++) {
            int src = r * (qw + 2 * kw);
            System.arraycopy(qkv, src, q, r * qw, qw);
            System.arraycopy(qkv, src + qw, k, r * kw, kw);
            System.arraycopy(qkv, src + qw + kw, v, r * kw, kw);
        }
        applyRope(q, seq, heads, hd, 2, THETA, 0);
        applyRope(k, seq, kvHeads, hd, 2, THETA, 0);
        float[] attn = attention(q, k, v, seq, heads, kvHeads, hd, hd,
                (float) (1.0 / Math.sqrt(hd)), 0, 0f, null);
        float[] o = matmul(attn, seq, qw, d, w.get("blk.0.attn_output.weight"));
        for (int i = 0; i < x.length; i++) x[i] += o[i];
        float[] xn2 = rmsNorm(x, seq, d, w.get("blk.0.ffn_norm.weight"));
        float[] up = matmul(xn2, seq, d, 2 * dff, w.get("blk.0.ffn_up.weight"));
        float[] h = new float[seq * dff];
        for (int r = 0; r < seq; r++) {
            int src = r * 2 * dff;
            for (int j = 0; j < dff; j++) {
                float g = up[src + j];
                h[r * dff + j] = (float) (g / (1.0 + Math.exp(-g))) * up[src + dff + j];
            }
        }
        float[] down = matmul(h, seq, dff, d, w.get("blk.0.ffn_down.weight"));
        for (int i = 0; i < x.length; i++) x[i] += down[i];
        float[] yn = rmsNorm(x, seq, d, w.get("output_norm.weight"));
        float[] logits = addBias(matmul(yn, seq, d, vocab, w.get("output.weight")),
                seq, vocab, w.get("output.bias"));
        return last(logits, seq, vocab);
    }

    private static float[] gemmaReference(Map<String, float[]> w, int[] ids, int vocab,
                                          int d, int heads, int hd, int dff, int blocks,
                                          boolean gemma2, boolean gemma3, boolean qkNorm,
                                          boolean gemma1) {
        int seq = ids.length;
        float[] x = embed(w.get("token_embd.weight"), ids, d);
        float scale = (float) Math.sqrt(d);
        for (int i = 0; i < x.length; i++) x[i] *= scale;
        int width = heads * hd;
        for (int b = 0; b < blocks; b++) {
            String p = "blk." + b + ".";
            boolean sliding = (gemma2 || gemma3) && b % 2 == 0;
            float[] xn = rmsNorm(x, seq, d, w.get(p + "attn_norm.weight"));
            float[] q = matmul(xn, seq, d, width, w.get(p + "attn_q.weight"));
            float[] k = matmul(xn, seq, d, width, w.get(p + "attn_k.weight"));
            float[] v = matmul(xn, seq, d, width, w.get(p + "attn_v.weight"));
            if (qkNorm) {
                headRmsNorm(q, seq, heads, hd, w.get(p + "attn_q_norm.weight"));
                headRmsNorm(k, seq, heads, hd, w.get(p + "attn_k_norm.weight"));
            }
            applyRope(q, seq, heads, hd, hd, THETA, 0);
            applyRope(k, seq, heads, hd, hd, THETA, 0);
            float[] attn = attention(q, k, v, seq, heads, heads, hd, hd,
                    (float) (1.0 / Math.sqrt(hd)), sliding ? 2 : 0,
                    gemma2 ? 50f : 0f, null);
            float[] o = matmul(attn, seq, width, d, w.get(p + "attn_output.weight"));
            if (gemma2 || gemma3) {
                o = rmsNorm(o, seq, d, w.get(p + "post_attention_norm.weight"));
            }
            float[] residual = new float[x.length];
            for (int i = 0; i < x.length; i++) residual[i] = x[i] + o[i];
            float[] xn2 = rmsNorm(residual, seq, d, w.get(p + "ffn_norm.weight"));
            float[] g = matmul(xn2, seq, d, dff, w.get(p + "ffn_gate.weight"));
            float[] u = matmul(xn2, seq, d, dff, w.get(p + "ffn_up.weight"));
            float[] h = new float[seq * dff];
            for (int i = 0; i < h.length; i++) h[i] = gelu(g[i]) * u[i];
            float[] down = matmul(h, seq, dff, d, w.get(p + "ffn_down.weight"));
            if (gemma2 || gemma3) {
                down = rmsNorm(down, seq, d, w.get(p + "post_ffw_norm.weight"));
            }
            for (int i = 0; i < x.length; i++) x[i] = residual[i] + down[i];
        }
        float[] yn = rmsNorm(x, seq, d, w.get("output_norm.weight"));
        float[] logits;
        if (w.containsKey("output.weight")) {
            logits = matmul(yn, seq, d, vocab, w.get("output.weight"));
        } else {
            float[] emb = w.get("token_embd.weight");
            logits = new float[seq * vocab];
            for (int r = 0; r < seq; r++) {
                for (int v = 0; v < vocab; v++) {
                    double acc = 0;
                    for (int c = 0; c < d; c++) acc += (double) yn[r * d + c] * emb[v * d + c];
                    logits[r * vocab + v] = (float) acc;
                }
            }
        }
        if (gemma2 || gemma3) {
            float cap = 30f;
            for (int i = 0; i < logits.length; i++) logits[i] = (float) (cap * Math.tanh(logits[i] / cap));
        }
        return last(logits, seq, vocab);
    }

    private static float[] nemotronReference(Map<String, float[]> w, int[] ids, int vocab,
                                             int d, int heads, int kvHeads, int hd, int dff) {
        int seq = ids.length;
        float[] x = embed(w.get("token_embd.weight"), ids, d);
        float[] xn = layerNorm(x, seq, d, w.get("blk.0.attn_norm.weight"),
                w.get("blk.0.attn_norm.bias"));
        int qw = heads * hd, kw = kvHeads * hd;
        float[] q = matmul(xn, seq, d, qw, w.get("blk.0.attn_q.weight"));
        float[] k = matmul(xn, seq, d, kw, w.get("blk.0.attn_k.weight"));
        float[] v = matmul(xn, seq, d, kw, w.get("blk.0.attn_v.weight"));
        applyRope(q, seq, heads, hd, 2, THETA, 0);
        applyRope(k, seq, kvHeads, hd, 2, THETA, 0);
        float[] attn = attention(q, k, v, seq, heads, kvHeads, hd, hd,
                (float) (1.0 / Math.sqrt(hd)), 0, 0f, null);
        float[] o = addBias(matmul(attn, seq, qw, d, w.get("blk.0.attn_output.weight")),
                seq, d, w.get("blk.0.attn_output.bias"));
        for (int i = 0; i < x.length; i++) x[i] += o[i];
        float[] xn2 = layerNorm(x, seq, d, w.get("blk.0.ffn_norm.weight"),
                w.get("blk.0.ffn_norm.bias"));
        float[] up = addBias(matmul(xn2, seq, d, dff, w.get("blk.0.ffn_up.weight")),
                seq, dff, w.get("blk.0.ffn_up.bias"));
        for (int i = 0; i < up.length; i++) {
            float vv = up[i] > 0 ? up[i] : 0f;
            up[i] = vv * vv;
        }
        float[] down = addBias(matmul(up, seq, dff, d, w.get("blk.0.ffn_down.weight")),
                seq, d, w.get("blk.0.ffn_down.bias"));
        for (int i = 0; i < x.length; i++) x[i] += down[i];
        float[] yn = layerNorm(x, seq, d, w.get("output_norm.weight"),
                w.get("output_norm.bias"));
        float[] logits = matmul(yn, seq, d, vocab, w.get("output.weight"));
        return last(logits, seq, vocab);
    }

    private static float[] embed(float[] emb, int[] ids, int d) {
        float[] x = new float[ids.length * d];
        for (int r = 0; r < ids.length; r++) {
            System.arraycopy(emb, ids[r] * d, x, r * d, d);
        }
        return x;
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

    private static float[] layerNorm(float[] x, int rows, int dim, float[] w, float[] b) {
        float[] y = new float[x.length];
        for (int r = 0; r < rows; r++) {
            double mean = 0;
            for (int c = 0; c < dim; c++) mean += x[r * dim + c];
            mean /= dim;
            double var = 0;
            for (int c = 0; c < dim; c++) {
                double d = x[r * dim + c] - mean;
                var += d * d;
            }
            double inv = 1.0 / Math.sqrt(var / dim + EPS);
            for (int c = 0; c < dim; c++) {
                y[r * dim + c] = (float) ((x[r * dim + c] - mean) * inv * w[c] + b[c]);
            }
        }
        return y;
    }

    private static void headRmsNorm(float[] data, int rows, int heads, int hd, float[] w) {
        for (int r = 0; r < rows; r++) {
            for (int h = 0; h < heads; h++) {
                int base = (r * heads + h) * hd;
                double ss = 0;
                for (int d = 0; d < hd; d++) ss += (double) data[base + d] * data[base + d];
                float inv = (float) (1.0 / Math.sqrt(ss / hd + EPS));
                for (int d = 0; d < hd; d++) data[base + d] = data[base + d] * inv * w[d];
            }
        }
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

    private static float[] addBias(float[] y, int rows, int cols, float[] b) {
        if (b == null) return y;
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) y[r * cols + c] += b[c];
        }
        return y;
    }

    private static void applyRope(float[] data, int rows, int heads, int headDim, int rotDim,
                                  float theta, int startPos) {
        int half = rotDim / 2;
        for (int r = 0; r < rows; r++) {
            for (int h = 0; h < heads; h++) {
                int base = (r * heads + h) * headDim;
                for (int p = 0; p < half; p++) {
                    double inv = 1.0 / Math.pow(theta, (double) (2 * p) / rotDim);
                    double angle = (startPos + r) * inv;
                    float c = (float) Math.cos(angle), s = (float) Math.sin(angle);
                    int i = p, j = p + half;
                    float a = data[base + i], b = data[base + j];
                    data[base + i] = a * c - b * s;
                    data[base + j] = a * s + b * c;
                }
            }
        }
    }

    private static float[] attention(float[] q, float[] k, float[] v, int seq,
                                     int heads, int kvHeads, int keyDim, int valueDim,
                                     float scale, int window, float softcap, float[] sinks) {
        float[] out = new float[seq * heads * valueDim];
        for (int h = 0; h < heads; h++) {
            int kvh = h / (heads / kvHeads);
            for (int r = 0; r < seq; r++) {
                int min = window > 0 ? Math.max(0, r - window + 1) : 0;
                int n = r - min + 1;
                double[] scores = new double[n];
                double max = Double.NEGATIVE_INFINITY;
                for (int c = min; c <= r; c++) {
                    double dot = 0;
                    for (int d = 0; d < keyDim; d++) {
                        dot += (double) q[(r * heads + h) * keyDim + d]
                                * k[(c * kvHeads + kvh) * keyDim + d];
                    }
                    double s = dot * scale;
                    if (softcap > 0) s = softcap * Math.tanh(s / softcap);
                    scores[c - min] = s;
                    max = Math.max(max, s);
                }
                double sink = sinks == null ? Double.NEGATIVE_INFINITY : sinks[h];
                double maxAll = Math.max(max, sink);
                double sum = 0;
                for (int i = 0; i < n; i++) {
                    scores[i] = Math.exp(scores[i] - maxAll);
                    sum += scores[i];
                }
                if (sinks != null) sum += Math.exp(sink - maxAll);
                for (int d = 0; d < valueDim; d++) {
                    double acc = 0;
                    for (int i = 0; i < n; i++) {
                        acc += scores[i] / sum * v[((min + i) * kvHeads + kvh) * valueDim + d];
                    }
                    out[(r * heads + h) * valueDim + d] = (float) acc;
                }
            }
        }
        return out;
    }

    private static float gelu(float x) {
        return (float) (0.5 * x * (1.0 + Math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))));
    }

    private static float[] last(float[] all, int seq, int vocab) {
        return java.util.Arrays.copyOfRange(all, (seq - 1) * vocab, seq * vocab);
    }

    private static float[] rand(Random rnd, int n) {
        float[] a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float) (rnd.nextGaussian() * 0.3);
        return a;
    }

    private static void assertClose(float[] ref, float[] got, float tol, String what) {
        assertEquals(ref.length, got.length, what);
        float max = 0f;
        for (int i = 0; i < ref.length; i++) max = Math.max(max, Math.abs(ref[i] - got[i]));
        assertTrue(max <= tol, what + " maxDiff=" + max + " tol=" + tol);
    }
}
