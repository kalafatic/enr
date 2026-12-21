package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.core.tensor.DType;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.Transformer;
import ai.enr.inference.TransformerConfig;
import ai.enr.inference.arch.DenseTransformerLayout;
import ai.enr.inference.arch.Qwen2Adapter;
import ai.enr.inference.arch.Qwen3Adapter;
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
 * Independent CPU reference verification of the shared Transformer path for
 * the genuine Qwen2/Qwen3 dense differences: QKV/output biases (Qwen2),
 * per-head Q/K RMSNorm before RoPE (Qwen3), and untied output projection.
 */
class QwenTransformerReferenceTest {

    @Test
    void qwen2LayoutBiasAndUntiedOutputMatchReference() {
        runReference(new Qwen2Adapter().denseTransformerLayout(), false);
    }

    @Test
    void qwen3LayoutQkNormAndUntiedOutputMatchReference() {
        runReference(new Qwen3Adapter().denseTransformerLayout(), true);
    }

    private static void runReference(DenseTransformerLayout layout, boolean qwen3) {
        Random rnd = new Random(qwen3 ? 2201 : 1101);
        int vocab = 5, dModel = 8, heads = 2, kvHeads = 1, headDim = 4, dff = 8;
        int blocks = 1;
        float eps = 1e-5f;
        float theta = 10000f;
        java.util.Map<String, float[]> data = new LinkedHashMap<>();
        data.put(layout.tokenEmbedding(), rand(rnd, vocab * dModel));
        data.put(layout.outputNorm(), rand(rnd, dModel));
        data.put(layout.outputWeight(), rand(rnd, dModel * vocab));
        if (layout.outputBias() != null) {
            data.put(layout.outputBias(), rand(rnd, vocab));
        }
        for (int b = 0; b < blocks; b++) {
            data.put(layout.attentionNorm(b), rand(rnd, dModel));
            data.put(layout.ffnNorm(b), rand(rnd, dModel));
            data.put(layout.attentionQ(b), rand(rnd, dModel * dModel));
            data.put(layout.attentionK(b), rand(rnd, dModel * kvHeads * headDim));
            data.put(layout.attentionV(b), rand(rnd, dModel * kvHeads * headDim));
            data.put(layout.attentionOutput(b), rand(rnd, dModel * dModel));
            data.put(layout.ffnGate(b), rand(rnd, dModel * dff));
            data.put(layout.ffnUp(b), rand(rnd, dModel * dff));
            data.put(layout.ffnDown(b), rand(rnd, dff * dModel));
            if (layout.attentionQBias(b) != null && !qwen3) {
                data.put(layout.attentionQBias(b), rand(rnd, dModel));
                data.put(layout.attentionKBias(b), rand(rnd, kvHeads * headDim));
                data.put(layout.attentionVBias(b), rand(rnd, kvHeads * headDim));
            }
            if (layout.attentionQNorm(b) != null && qwen3) {
                data.put(layout.attentionQNorm(b), rand(rnd, headDim));
                data.put(layout.attentionKNorm(b), rand(rnd, headDim));
            }
        }

        Architecture arch = new Architecture()
                .family(qwen3 ? "qwen3" : "qwen2")
                .vocabSize(vocab)
                .dModel(dModel)
                .numHeads(heads)
                .numKvHeads(kvHeads)
                .numBlocks(blocks)
                .dff(dff)
                .maxSeqLen(32)
                .normEps(eps)
                .positionalEncoding("rope")
                .ropeTheta(theta)
                .ropeDim(headDim)
                .embeddingTied(false);
        List<TensorEntry> entries = new ArrayList<>();
        int id = 0;
        for (Map.Entry<String, float[]> e : data.entrySet()) {
            long[] shape = shapeOf(e.getKey(), e.getValue().length, vocab, dModel, dff, headDim);
            entries.add(new TensorEntry(id++, e.getKey(), DType.F32, shape, 0, 0, 0,
                    0, 0, "", TensorStores.eager(e.getValue())));
        }
        LoadedModel model = new LoadedModel(ModelFormat.GGUF_V3, "3", qwen3 ? "qwen3-ref" : "qwen2-ref",
                0, "", arch, new TokenizerInfo(), Map.of(), entries);
        Transformer t = new Transformer(TransformerConfig.from(arch), new ModelWeights(model),
                new CpuBackend(), layout);

        int[] prompt = {1, 3, 2};
        KVCache kv = new KVCache(blocks, kvHeads, headDim, 32);
        float[] got = t.forward(prompt, kv);
        float[] ref = referenceForward(data, layout, prompt, null, vocab, dModel, heads, kvHeads,
                headDim, dff, eps, theta);
        assertClose(qwen3 ? "qwen3" : "qwen2", ref, got, 2e-4);

        int[] next = {4};
        float[] got2 = t.forward(next, kv);
        float[] ref2 = referenceForward(data, layout, next, prompt, vocab, dModel, heads, kvHeads,
                headDim, dff, eps, theta);
        assertClose((qwen3 ? "qwen3" : "qwen2") + " decode", ref2, got2, 2e-4);
    }

    private static long[] shapeOf(String name, int len, int vocab, int dModel, int dff, int headDim) {
        if (name.equals("token_embd.weight")) return new long[]{vocab, dModel};
        if (len == 1) return new long[]{1};
        if (name.endsWith("attn_k.weight") || name.endsWith("attn_v.weight")) {
            // len = dModel * kvDim; infer cols from standard dModel here.
            return new long[]{dModel, len / dModel};
        }
        if (name.endsWith("ffn_gate.weight") || name.endsWith("ffn_up.weight")) {
            return new long[]{dModel, dff};
        }
        if (name.endsWith("ffn_down.weight")) return new long[]{dff, dModel};
        if (name.equals("output.weight")) return new long[]{dModel, vocab};
        if (len == dModel * dModel) return new long[]{dModel, dModel};
        return new long[]{len};
    }

    /**
     * Independent single-block forward using the same explicit tensor data
     * convention as the synthetic fixture: 2-D weights are [in][out] row-major.
     */
    private static float[] referenceForward(Map<String, float[]> w, DenseTransformerLayout layout,
                                            int[] ids, int[] previousIds, int vocab, int dModel,
                                            int heads, int kvHeads, int headDim, int dff,
                                            float eps, float theta) {
        float[] emb = w.get(layout.tokenEmbedding());
        int seq = ids.length;
        float[] x = new float[seq * dModel];
        for (int t = 0; t < seq; t++) {
            System.arraycopy(emb, ids[t] * dModel, x, t * dModel, dModel);
        }
        int startPos = previousIds == null ? 0 : previousIds.length;
        int kvLen = startPos + seq;
        int kvDim = kvHeads * headDim;
        float[] kAll = new float[kvLen * kvDim];
        float[] vAll = new float[kvLen * kvDim];

        int b = 0;
        float[] xn = rmsNormRows(x, seq, dModel, w.get(layout.attentionNorm(b)), eps);
        float[] q = matmul(xn, seq, dModel, dModel, w.get(layout.attentionQ(b)));
        float[] k = matmul(xn, seq, dModel, kvDim, w.get(layout.attentionK(b)));
        float[] v = matmul(xn, seq, dModel, kvDim, w.get(layout.attentionV(b)));
        if (w.containsKey(layout.attentionQBias(b))) {
            addBiasRows(q, seq, dModel, w.get(layout.attentionQBias(b)));
            addBiasRows(k, seq, kvDim, w.get(layout.attentionKBias(b)));
            addBiasRows(v, seq, kvDim, w.get(layout.attentionVBias(b)));
        }
        if (w.containsKey(layout.attentionQNorm(b))) {
            headRmsNorm(q, seq, heads, headDim, w.get(layout.attentionQNorm(b)), eps);
            headRmsNorm(k, seq, kvHeads, headDim, w.get(layout.attentionKNorm(b)), eps);
        }
        applyRope(q, seq, heads, headDim, theta, startPos, layout.neoxRope());
        applyRope(k, seq, kvHeads, headDim, theta, startPos, layout.neoxRope());
        // previous KV values for the single block (if any) were derived by re-running
        // the same reference on the prefix; for this test we recompute prefix K/V.
        if (previousIds != null) {
            float[] px = new float[previousIds.length * dModel];
            for (int t = 0; t < previousIds.length; t++) {
                System.arraycopy(emb, previousIds[t] * dModel, px, t * dModel, dModel);
            }
            float[] pxn = rmsNormRows(px, previousIds.length, dModel, w.get(layout.attentionNorm(b)), eps);
            float[] pk = matmul(pxn, previousIds.length, dModel, kvDim, w.get(layout.attentionK(b)));
            float[] pv = matmul(pxn, previousIds.length, dModel, kvDim, w.get(layout.attentionV(b)));
            if (w.containsKey(layout.attentionKBias(b))) {
                addBiasRows(pk, previousIds.length, kvDim, w.get(layout.attentionKBias(b)));
                addBiasRows(pv, previousIds.length, kvDim, w.get(layout.attentionVBias(b)));
            }
            if (w.containsKey(layout.attentionKNorm(b))) {
                headRmsNorm(pk, previousIds.length, kvHeads, headDim, w.get(layout.attentionKNorm(b)), eps);
            }
            applyRope(pk, previousIds.length, kvHeads, headDim, theta, 0, layout.neoxRope());
            System.arraycopy(pk, 0, kAll, 0, previousIds.length * kvDim);
            System.arraycopy(pv, 0, vAll, 0, previousIds.length * kvDim);
        }
        System.arraycopy(k, 0, kAll, startPos * kvDim, seq * kvDim);
        System.arraycopy(v, 0, vAll, startPos * kvDim, seq * kvDim);

        float[] attn = attention(q, kAll, vAll, seq, kvLen, heads, kvHeads, headDim, startPos);
        float[] o = matmul(attn, seq, dModel, dModel, w.get(layout.attentionOutput(b)));
        for (int i = 0; i < x.length; i++) x[i] += o[i];

        float[] xn2 = rmsNormRows(x, seq, dModel, w.get(layout.ffnNorm(b)), eps);
        float[] gate = matmul(xn2, seq, dModel, dff, w.get(layout.ffnGate(b)));
        float[] up = matmul(xn2, seq, dModel, dff, w.get(layout.ffnUp(b)));
        float[] h = new float[seq * dff];
        for (int i = 0; i < h.length; i++) {
            float g = gate[i];
            h[i] = (float) (g / (1.0 + Math.exp(-g))) * up[i];
        }
        float[] down = matmul(h, seq, dff, dModel, w.get(layout.ffnDown(b)));
        for (int i = 0; i < x.length; i++) x[i] += down[i];

        float[] outNorm = rmsNormRows(x, seq, dModel, w.get(layout.outputNorm()), eps);
        float[] logits = matmul(outNorm, seq, dModel, vocab, w.get(layout.outputWeight()));
        float[] last = new float[vocab];
        System.arraycopy(logits, (seq - 1) * vocab, last, 0, vocab);
        if (w.containsKey(layout.outputBias())) {
            addBiasRows(last, 1, vocab, w.get(layout.outputBias()));
        }
        return last;
    }

    private static float[] attention(float[] q, float[] kAll, float[] vAll, int seq, int kvLen,
                                     int heads, int kvHeads, int headDim, int startPos) {
        float[] out = new float[seq * heads * headDim];
        int group = heads / kvHeads;
        float scale = 1f / (float) Math.sqrt(headDim);
        for (int h = 0; h < heads; h++) {
            int kh = h / group;
            for (int r = 0; r < seq; r++) {
                int pos = startPos + r;
                float[] scores = new float[pos + 1];
                float max = Float.NEGATIVE_INFINITY;
                for (int c = 0; c <= pos; c++) {
                    float dot = 0;
                    for (int d = 0; d < headDim; d++) {
                        dot += q[(r * heads + h) * headDim + d]
                                * kAll[c * kvHeads * headDim + kh * headDim + d];
                    }
                    scores[c] = dot * scale;
                    max = Math.max(max, scores[c]);
                }
                float sum = 0;
                for (int c = 0; c <= pos; c++) {
                    scores[c] = (float) Math.exp(scores[c] - max);
                    sum += scores[c];
                }
                for (int d = 0; d < headDim; d++) {
                    float acc = 0;
                    for (int c = 0; c <= pos; c++) {
                        acc += scores[c] / sum * vAll[c * kvHeads * headDim + kh * headDim + d];
                    }
                    out[(r * heads + h) * headDim + d] = acc;
                }
            }
        }
        return out;
    }

    private static float[] rmsNormRows(float[] x, int rows, int cols, float[] weight, float eps) {
        float[] y = new float[x.length];
        for (int r = 0; r < rows; r++) {
            double sum = 0;
            for (int c = 0; c < cols; c++) {
                double v = x[r * cols + c];
                sum += v * v;
            }
            float inv = (float) (1.0 / Math.sqrt(sum / cols + eps));
            for (int c = 0; c < cols; c++) y[r * cols + c] = x[r * cols + c] * inv * weight[c];
        }
        return y;
    }

    private static void headRmsNorm(float[] data, int rows, int heads, int headDim,
                                    float[] weight, float eps) {
        for (int r = 0; r < rows; r++) {
            for (int h = 0; h < heads; h++) {
                int base = (r * heads + h) * headDim;
                double sum = 0;
                for (int d = 0; d < headDim; d++) {
                    double v = data[base + d];
                    sum += v * v;
                }
                float inv = (float) (1.0 / Math.sqrt(sum / headDim + eps));
                for (int d = 0; d < headDim; d++) data[base + d] = data[base + d] * inv * weight[d];
            }
        }
    }

    private static void applyRope(float[] data, int rows, int heads, int headDim,
                                  float theta, int startPos, boolean neox) {
        int half = headDim / 2;
        for (int r = 0; r < rows; r++) {
            int pos = startPos + r;
            for (int h = 0; h < heads; h++) {
                int base = (r * heads + h) * headDim;
                for (int p = 0; p < half; p++) {
                    int i = neox ? p : 2 * p;
                    int j = neox ? p + half : 2 * p + 1;
                    double inv = Math.pow(theta, -(double) (2 * p) / headDim);
                    double angle = pos * inv;
                    float c = (float) Math.cos(angle);
                    float s = (float) Math.sin(angle);
                    float a = data[base + i];
                    float b = data[base + j];
                    data[base + i] = a * c - b * s;
                    data[base + j] = a * s + b * c;
                }
            }
        }
    }

    private static void addBiasRows(float[] y, int rows, int cols, float[] bias) {
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) y[r * cols + c] += bias[c];
        }
    }

    private static float[] matmul(float[] x, int rows, int in, int out, float[] w) {
        float[] y = new float[rows * out];
        for (int r = 0; r < rows; r++) {
            for (int k = 0; k < in; k++) {
                float xv = x[r * in + k];
                int wBase = k * out;
                for (int c = 0; c < out; c++) y[r * out + c] += xv * w[wBase + c];
            }
        }
        return y;
    }

    private static float[] rand(Random rnd, int n) {
        float[] a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float) (rnd.nextGaussian() * 0.4);
        return a;
    }

    private static void assertClose(String what, float[] ref, float[] got, double tol) {
        assertEquals(ref.length, got.length);
        double max = 0;
        for (int i = 0; i < ref.length; i++) max = Math.max(max, Math.abs((double) ref[i] - got[i]));
        assertTrue(max < tol, what + " maxDiff=" + max);
    }
}
