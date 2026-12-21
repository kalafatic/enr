package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.core.tensor.DType;
import ai.enr.inference.KVCache;
import ai.enr.inference.Mamba2;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.NemotronHTransformer;
import ai.enr.inference.TransformerConfig;
import ai.enr.inference.arch.ArchitectureDescriptor;
import ai.enr.inference.arch.ArchitectureRegistry;
import ai.enr.inference.arch.ExecutionPlanner;
import ai.enr.inference.arch.GgufModelView;
import ai.enr.inference.arch.NemotronHAdapter;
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
 * Independent reference verification of NVIDIA Nemotron-H hybrid execution:
 * recurrent Mamba-2 + NoPE attention + ReLU² dense/MoE layers, plus the MoE
 * latent projections/shared expert and session state carry.
 */
class NemotronHReferenceTest {

    private static final int VOCAB = 7, D_MODEL = 8, HEADS = 2, KV_HEADS = 1, HEAD_DIM = 4;
    private static final int D_INNER = 4, D_STATE = 2, N_HEAD = 2, N_GROUP = 1, D_CONV = 2;
    private static final float EPS = 1e-5f;

    @Test
    void mambaAttentionDenseHybridMatchesReferenceAndIncrementalParity() {
        Random rnd = new Random(771);
        Architecture arch = baseArch()
                .numBlocks(3).dff(4).headCountKvLayers(new int[]{0, 1, 0})
                .feedForwardLayers(new int[]{0, 0, 4});
        NemotronHAdapter adapter = new NemotronHAdapter();
        Map<String, float[]> w = new LinkedHashMap<>();
        List<TensorEntry> entries = new ArrayList<>();
        int[] ids = {0};
        addEmbeddings(w, entries, ids, rnd);
        addVec(w, entries, ids, "blk.0.attn_norm.weight", D_MODEL, rnd);
        addVec(w, entries, ids, "blk.1.attn_norm.weight", D_MODEL, rnd);
        addVec(w, entries, ids, "blk.2.attn_norm.weight", D_MODEL, rnd);
        // Layer 0 Mamba2.
        addMat(w, entries, ids, "blk.0.ssm_in.weight", D_MODEL, mambaCfg().dInProj(), rnd);
        addVec2d(w, entries, ids, "blk.0.ssm_conv1d.weight", D_CONV, mambaCfg().convDim(), rnd);
        addVec(w, entries, ids, "blk.0.ssm_conv1d.bias", mambaCfg().convDim(), rnd);
        addVec(w, entries, ids, "blk.0.ssm_dt.bias", N_HEAD, rnd);
        addVec(w, entries, ids, "blk.0.ssm_a", N_HEAD, rnd);
        addVec(w, entries, ids, "blk.0.ssm_d", N_HEAD, rnd);
        addVec(w, entries, ids, "blk.0.ssm_norm.weight", D_INNER, rnd);
        addMat(w, entries, ids, "blk.0.ssm_out.weight", D_INNER, D_MODEL, rnd);
        // Layer 1 NoPE attention.
        addVec(w, entries, ids, "blk.1.attn_norm.weight", D_MODEL, rnd);
        addMat(w, entries, ids, "blk.1.attn_q.weight", D_MODEL, HEADS * HEAD_DIM, rnd);
        addMat(w, entries, ids, "blk.1.attn_k.weight", D_MODEL, KV_HEADS * HEAD_DIM, rnd);
        addMat(w, entries, ids, "blk.1.attn_v.weight", D_MODEL, KV_HEADS * HEAD_DIM, rnd);
        addMat(w, entries, ids, "blk.1.attn_output.weight", HEADS * HEAD_DIM, D_MODEL, rnd);
        // Layer 2 dense ReLU² FFN.
        addMat(w, entries, ids, "blk.2.ffn_up.weight", D_MODEL, 4, rnd);
        addMat(w, entries, ids, "blk.2.ffn_down.weight", 4, D_MODEL, rnd);

        LoadedModel model = new LoadedModel(ModelFormat.GGUF_V3, "3", "nemotron-h-synthetic", 0, "",
                arch, new TokenizerInfo(), Map.of(), entries);
        TransformerConfig config = TransformerConfig.from(arch);
        NemotronHTransformer t = new NemotronHTransformer(arch, config,
                new ModelWeights(model), new CpuBackend());
        int[] prompt = {1, 3, 2, 6};
        KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(),
                config.headDim(), config.maxSeqLen());
        float[] got = t.forward(prompt, kv);
        float[] ref = referenceForward(w, prompt, mambaCfg(), false, 4);
        assertClose(ref, got, 2e-3f, "nemotron_h hybrid prefill");

        int next = argmax(got);
        float[] inc = t.forward(new int[]{next}, kv);
        NemotronHTransformer t2 = new NemotronHTransformer(arch, config,
                new ModelWeights(model), new CpuBackend());
        KVCache kv2 = new KVCache(config.numBlocks(), config.numKvHeads(),
                config.headDim(), config.maxSeqLen());
        int[] full = {1, 3, 2, 6, next};
        assertClose(t2.forward(full, kv2), inc, 2e-3f, "nemotron_h incremental vs fresh");

        // Session reset clears recurrent state and KV history.
        kv.clear();
        float[] again = t.forward(prompt, kv);
        assertClose(got, again, 1e-6f, "nemotron_h reset determinism");
        t.releaseAllSessions();
    }

    @Test
    void mambaMoELatentSharedMatchesReference() {
        Random rnd = new Random(991);
        int experts = 4, used = 2, expFfn = 3, latent = 4, sharedFfn = 2;
        Architecture arch = baseArch()
                .numBlocks(2).dff(expFfn).headCountKvLayers(new int[]{0, 0})
                .feedForwardLayers(new int[]{0, 4})
                .expertCount(experts).expertUsedCount(used).expertFfnLength(expFfn)
                .expertSharedCount(1).expertSharedFfnLength(sharedFfn)
                .expertWeightsNorm(true).expertWeightsScale(1.0f).moeLatentSize(latent);
        Map<String, float[]> w = new LinkedHashMap<>();
        List<TensorEntry> entries = new ArrayList<>();
        int[] ids = {0};
        addEmbeddings(w, entries, ids, rnd);
        addVec(w, entries, ids, "blk.0.attn_norm.weight", D_MODEL, rnd);
        addVec(w, entries, ids, "blk.1.attn_norm.weight", D_MODEL, rnd);
        addMat(w, entries, ids, "blk.0.ssm_in.weight", D_MODEL, mambaCfg().dInProj(), rnd);
        addVec2d(w, entries, ids, "blk.0.ssm_conv1d.weight", D_CONV, mambaCfg().convDim(), rnd);
        addVec(w, entries, ids, "blk.0.ssm_conv1d.bias", mambaCfg().convDim(), rnd);
        addVec(w, entries, ids, "blk.0.ssm_dt.bias", N_HEAD, rnd);
        addVec(w, entries, ids, "blk.0.ssm_a", N_HEAD, rnd);
        addVec(w, entries, ids, "blk.0.ssm_d", N_HEAD, rnd);
        addVec(w, entries, ids, "blk.0.ssm_norm.weight", D_INNER, rnd);
        addMat(w, entries, ids, "blk.0.ssm_out.weight", D_INNER, D_MODEL, rnd);
        String p = "blk.1.";
        addMat(w, entries, ids, p + "ffn_gate_inp.weight", D_MODEL, experts, rnd);
        addVec(w, entries, ids, p + "exp_probs_b.bias", experts, rnd);
        addMat(w, entries, ids, p + "ffn_latent_down.weight", D_MODEL, latent, rnd);
        addMat(w, entries, ids, p + "ffn_latent_up.weight", latent, D_MODEL, rnd);
        addExpert(w, entries, ids, p + "ffn_up_exps.weight", latent, expFfn, experts, rnd);
        addExpert(w, entries, ids, p + "ffn_down_exps.weight", expFfn, latent, experts, rnd);
        addMat(w, entries, ids, p + "ffn_up_shexp.weight", D_MODEL, sharedFfn, rnd);
        addMat(w, entries, ids, p + "ffn_down_shexp.weight", sharedFfn, D_MODEL, rnd);

        LoadedModel model = new LoadedModel(ModelFormat.GGUF_V3, "3", "nemotron-h-moe-synthetic", 0, "",
                arch, new TokenizerInfo(), Map.of(), entries);
        TransformerConfig config = TransformerConfig.from(arch);
        NemotronHTransformer t = new NemotronHTransformer(arch, config,
                new ModelWeights(model), new CpuBackend());
        int[] prompt = {2, 5, 1};
        KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(),
                config.headDim(), config.maxSeqLen());
        float[] got = t.forward(prompt, kv);
        float[] ref = referenceForward(w, prompt, mambaCfg(), true, 4);
        assertClose(ref, got, 2e-3f, "nemotron_h_moe hybrid prefill");
    }

    @Test
    void adapterDescriptorAndPlanForNemotronHFamilies() {
        for (String fam : new String[]{"nemotron_h", "nemotron_h_moe"}) {
            Map<String, Object> kv = new LinkedHashMap<>();
            kv.put("general.architecture", fam);
            kv.put(fam + ".embedding_length", 4096);
            kv.put(fam + ".attention.head_count", List.of(0, 32, 0, 32));
            kv.put(fam + ".attention.head_count_kv", List.of(0, 8, 0, 8));
            kv.put(fam + ".attention.key_length", 128);
            kv.put(fam + ".attention.value_length", 128);
            kv.put(fam + ".block_count", 4);
            kv.put(fam + ".feed_forward_length", List.of(0, 0, 8192, 0));
            kv.put(fam + ".context_length", 8192);
            kv.put(fam + ".attention.layer_norm_rms_epsilon", 1e-5f);
            kv.put(fam + ".ssm.conv_kernel", 4);
            kv.put(fam + ".ssm.inner_size", 4096);
            kv.put(fam + ".ssm.state_size", 128);
            kv.put(fam + ".ssm.time_step_rank", 32);
            kv.put(fam + ".ssm.group_count", 8);
            if (fam.endsWith("_moe")) {
                kv.put(fam + ".expert_count", 8);
                kv.put(fam + ".expert_used_count", 2);
                kv.put(fam + ".expert_feed_forward_length", 1024);
                kv.put(fam + ".expert_shared_feed_forward_length", 1024);
                kv.put(fam + ".expert_shared_count", 1);
                kv.put(fam + ".expert_weights_norm", true);
                kv.put(fam + ".expert_weights_scale", 1.0f);
            }
            kv.put("tokenizer.ggml.tokens", List.of("<unk>", "<s>", "</s>"));
            GgufModelView view = new GgufModelView(kv, List.of("token_embd.weight", "output.weight"));
            NemotronHAdapter adapter = new NemotronHAdapter();
            ArchitectureDescriptor d = adapter.describe(view);
            assertEquals(ArchitectureDescriptor.TokenMixerKind.LINEAR_ATTENTION_MAMBA2, d.layerMixers().get(0));
            assertEquals(ArchitectureDescriptor.TokenMixerKind.FULL_ATTENTION, d.layerMixers().get(1));
            assertEquals(ArchitectureDescriptor.TokenMixerKind.MLP_ONLY, d.layerMixers().get(2));
            assertEquals(ArchitectureDescriptor.RopeType.NONE, d.rope().type());
            assertEquals(4096, d.ssm().innerSize());
            if (fam.endsWith("_moe")) {
                assertNotNull(d.moe());
                assertEquals(8, d.moe().expertCount());
                assertTrue(d.requiredCapabilities().contains(ArchitectureDescriptor.Capability.SIGMOID_MOE));
            }
            assertTrue(d.requiredCapabilities().contains(ArchitectureDescriptor.Capability.MAMBA2_SSM));
            assertTrue(new ExecutionPlanner().plan(d, RuntimeCapabilities.current()).executable());
            assertEquals(adapter.id(), ArchitectureRegistry.withBuiltins().find(fam).orElseThrow().id());
        }
    }

    // ---------------- reference ----------------

    private static Architecture baseArch() {
        return new Architecture()
                .family("nemotron_h").vocabSize(VOCAB).dModel(D_MODEL).numHeads(HEADS)
                .numKvHeads(KV_HEADS).numBlocks(3).dff(4).maxSeqLen(32)
                .normType("rms_norm").normEps(EPS).positionalEncoding("none")
                .ropeTheta(10000f).ropeDim(0).embeddingTied(false)
                .keyLength(HEAD_DIM).valueLength(HEAD_DIM)
                .ssmConvKernel(D_CONV).ssmStateSize(D_STATE).ssmGroupCount(N_GROUP)
                .ssmInnerSize(D_INNER).ssmTimeStepRank(N_HEAD);
    }

    private static Mamba2.Config mambaCfg() {
        return new Mamba2.Config(D_INNER, D_STATE, N_HEAD, N_GROUP, D_CONV, EPS);
    }

    private static void addEmbeddings(Map<String, float[]> w, List<TensorEntry> entries,
                                      int[] ids, Random rnd) {
        float[] emb = rand(rnd, VOCAB * D_MODEL);
        w.put("token_embd.weight", emb);
        entries.add(entry(ids[0]++, "token_embd.weight", new long[]{VOCAB, D_MODEL}, emb));
        addVec(w, entries, ids, "output_norm.weight", D_MODEL, rnd);
        addMat(w, entries, ids, "output.weight", D_MODEL, VOCAB, rnd);
    }

    private static float[] referenceForward(Map<String, float[]> w, int[] ids,
                                            Mamba2.Config cfg, boolean moeLayer, int dff) {
        int seq = ids.length;
        float[] emb = w.get("token_embd.weight");
        float[] x = new float[seq * D_MODEL];
        for (int r = 0; r < seq; r++) {
            System.arraycopy(emb, ids[r] * D_MODEL, x, r * D_MODEL, D_MODEL);
        }
        // Layer 0: Mamba2.
        float[] xn = rmsNorm(x, seq, D_MODEL, w.get("blk.0.attn_norm.weight"));
        float[] proj = matmul(xn, seq, D_MODEL, cfg.dInProj(), w.get("blk.0.ssm_in.weight"));
        float[] y = Mamba2.forward(cfg, proj, seq, w.get("blk.0.ssm_conv1d.weight"),
                w.get("blk.0.ssm_conv1d.bias"), w.get("blk.0.ssm_dt.bias"),
                w.get("blk.0.ssm_a"), w.get("blk.0.ssm_d"), w.get("blk.0.ssm_norm.weight"),
                new float[(cfg.dConv() - 1) * cfg.convDim()],
                new float[cfg.dInner() * cfg.dState()]);
        float[] mambaOut = matmul(y, seq, cfg.dInner(), D_MODEL, w.get("blk.0.ssm_out.weight"));
        for (int i = 0; i < x.length; i++) x[i] += mambaOut[i];

        if (!moeLayer) {
            // Layer 1: NoPE attention.
            float[] xn1 = rmsNorm(x, seq, D_MODEL, w.get("blk.1.attn_norm.weight"));
            int qWidth = HEADS * HEAD_DIM, kvWidth = KV_HEADS * HEAD_DIM;
            float[] q = matmul(xn1, seq, D_MODEL, qWidth, w.get("blk.1.attn_q.weight"));
            float[] k = matmul(xn1, seq, D_MODEL, kvWidth, w.get("blk.1.attn_k.weight"));
            float[] v = matmul(xn1, seq, D_MODEL, kvWidth, w.get("blk.1.attn_v.weight"));
            float[] attn = causalAttention(q, k, v, seq, HEADS, KV_HEADS, HEAD_DIM);
            float[] ao = matmul(attn, seq, qWidth, D_MODEL, w.get("blk.1.attn_output.weight"));
            for (int i = 0; i < x.length; i++) x[i] += ao[i];
            // Layer 2: dense ReLU² sequential FFN.
            float[] xn2 = rmsNorm(x, seq, D_MODEL, w.get("blk.2.attn_norm.weight"));
            float[] up = matmul(xn2, seq, D_MODEL, dff, w.get("blk.2.ffn_up.weight"));
            for (int i = 0; i < up.length; i++) {
                float vv = up[i] > 0 ? up[i] : 0f;
                up[i] = vv * vv;
            }
            float[] down = matmul(up, seq, dff, D_MODEL, w.get("blk.2.ffn_down.weight"));
            for (int i = 0; i < x.length; i++) x[i] += down[i];
        } else {
            // Layer 1: latent MoE with ReLU² experts and shared ReLU² expert.
            int experts = 4, used = 2, expFfn = 3, latent = 4, sharedFfn = 2;
            String p = "blk.1.";
            float[] xn1 = rmsNorm(x, seq, D_MODEL, w.get(p + "attn_norm.weight"));
            float[] router = matmul(xn1, seq, D_MODEL, experts, w.get(p + "ffn_gate_inp.weight"));
            float[] latentX = matmul(xn1, seq, D_MODEL, latent, w.get(p + "ffn_latent_down.weight"));
            float[] bias = w.get(p + "exp_probs_b.bias");
            float[] latentOut = new float[seq * latent];
            for (int r = 0; r < seq; r++) {
                double[] prob = new double[experts];
                double[] select = new double[experts];
                for (int e = 0; e < experts; e++) {
                    double z = router[r * experts + e];
                    prob[e] = 1.0 / (1.0 + Math.exp(-z));
                    select[e] = prob[e] + bias[e];
                }
                Integer[] order = new Integer[experts];
                for (int e = 0; e < experts; e++) order[e] = e;
                java.util.Arrays.sort(order, (a, c) -> Double.compare(select[c], select[a]));
                double sum = 0;
                for (int s = 0; s < used; s++) sum += prob[order[s]];
                double clamp = Math.max(sum, 6.103515625e-5);
                float[] lrow = java.util.Arrays.copyOfRange(latentX, r * latent, (r + 1) * latent);
                for (int s = 0; s < used; s++) {
                    int e = order[s];
                    float ew = (float) (prob[e] / clamp);
                    float[] u = expertMatVec(w.get(p + "ffn_up_exps.weight"), e, expFfn, latent, lrow);
                    for (int j = 0; j < expFfn; j++) {
                        float vv = u[j] > 0 ? u[j] : 0f;
                        u[j] = vv * vv;
                    }
                    float[] dd = expertMatVec(w.get(p + "ffn_down_exps.weight"), e, latent, expFfn, u);
                    for (int i = 0; i < latent; i++) latentOut[r * latent + i] += ew * dd[i];
                }
            }
            float[] upCast = matmul(latentOut, seq, latent, D_MODEL, w.get(p + "ffn_latent_up.weight"));
            float[] xrowAll = new float[seq * D_MODEL];
            System.arraycopy(xn1, 0, xrowAll, 0, xn1.length);
            float[] sharedUp = matmul(xrowAll, seq, D_MODEL, sharedFfn, w.get(p + "ffn_up_shexp.weight"));
            for (int i = 0; i < sharedUp.length; i++) {
                float vv = sharedUp[i] > 0 ? sharedUp[i] : 0f;
                sharedUp[i] = vv * vv;
            }
            float[] sharedDown = matmul(sharedUp, seq, sharedFfn, D_MODEL, w.get(p + "ffn_down_shexp.weight"));
            for (int i = 0; i < x.length; i++) x[i] += upCast[i] + sharedDown[i];
        }
        float[] xnOut = rmsNorm(x, seq, D_MODEL, w.get("output_norm.weight"));
        float[] logits = matmul(xnOut, seq, D_MODEL, VOCAB, w.get("output.weight"));
        return java.util.Arrays.copyOfRange(logits, (seq - 1) * VOCAB, seq * VOCAB);
    }

    private static float[] causalAttention(float[] q, float[] k, float[] v, int seq,
                                           int heads, int kvHeads, int headDim) {
        float[] out = new float[seq * heads * headDim];
        float scale = (float) (1.0 / Math.sqrt(headDim));
        for (int h = 0; h < heads; h++) {
            int kvh = h / (heads / kvHeads);
            for (int r = 0; r < seq; r++) {
                double[] scores = new double[r + 1];
                double max = Double.NEGATIVE_INFINITY;
                for (int c = 0; c <= r; c++) {
                    double dot = 0;
                    for (int d = 0; d < headDim; d++) {
                        dot += (double) q[(r * heads + h) * headDim + d]
                                * k[(c * kvHeads + kvh) * headDim + d];
                    }
                    scores[c] = dot * scale;
                    max = Math.max(max, scores[c]);
                }
                double sum = 0;
                for (int c = 0; c <= r; c++) {
                    scores[c] = Math.exp(scores[c] - max);
                    sum += scores[c];
                }
                for (int d = 0; d < headDim; d++) {
                    double acc = 0;
                    for (int c = 0; c <= r; c++) {
                        acc += scores[c] / sum * v[(c * kvHeads + kvh) * headDim + d];
                    }
                    out[(r * heads + h) * headDim + d] = (float) acc;
                }
            }
        }
        return out;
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

    private static void addVec(Map<String, float[]> w, List<TensorEntry> entries, int[] ids,
                               String name, int n, Random rnd) {
        float[] data = rand(rnd, n);
        w.put(name, data);
        entries.add(entry(ids[0]++, name, new long[]{n}, data));
    }

    private static void addVec2d(Map<String, float[]> w, List<TensorEntry> entries, int[] ids,
                                 String name, int d0, int d1, Random rnd) {
        float[] data = rand(rnd, d0 * d1);
        w.put(name, data);
        entries.add(entry(ids[0]++, name, new long[]{d0, d1}, data));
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
