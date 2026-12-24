package ai.enr.inference;

import ai.enr.compute.ComputeBackend;
import ai.enr.compute.HybridKernels;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.loader.api.Architecture;

import java.util.Arrays;
import java.util.Map;
import java.util.Collections;
import java.util.WeakHashMap;
import java.util.concurrent.locks.ReentrantLock;

/**
 * Shared hybrid executor for the Qwen3.5 / Qwen3-Next ({@code qwen35} /
 * {@code qwen3next}) family: a stack of Gated DeltaNet linear-attention layers
 * interleaved (one full-attention layer every {@code full_attention_interval})
 * with gated grouped-query attention, followed by a dense SwiGLU MLP.
 *
 * <p>This class is the <em>execution</em> half of the architecture framework.
 * The architecture-specific description (layer schedule, SSM parameters,
 * normalization variant, RoPE) comes from the {@link Architecture}; the
 * numerical primitives are the shared {@link GatedDeltaNet} (delta rule) and
 * {@link HybridOps} (RMSNorm, rotate-half partial RoPE, causal depthwise conv1d,
 * SwiGLU). Nothing here duplicates the standard transformer executor: it extends
 * {@link Transformer} and overrides only the forward pass.</p>
 *
 * <p>Text-only: the multimodal vision tower is not executed. Image tokens are
 * not supported by this executor and are rejected by the loader.</p>
 *
 * <p>Session state (per-layer recurrent state and convolution history) is keyed
 * by the caller's {@link KVCache}, exactly like the fused GPU transformer, so
 * concurrent sessions never share recurrence.</p>
 *
 * <p><b>Value-head order.</b> The GGUF converter rewrites the value-head-indexed
 * tensors ({@code in_proj_qkv} V part, {@code in_proj_z}, {@code in_proj_a/b},
 * {@code A_log}, {@code dt_bias}, {@code ssm_conv1d} V channels,
 * {@code out_proj} input) from HF's grouped order
 * {@code [G0_v0, G0_v1, G1_v0, ...]} to ggml's tiled order
 * {@code [G0_v0, G1_v0, ..., G0_v1, G1_v1, ...]}. This executor works in the
 * GGUF's tiled order, so for tiled value head {@code hv} the key head is
 * {@code hv % num_k_heads}. Verified token-for-token against a llama.cpp
 * reference in {@code MiMoHybridOracleTest}.</p>
 */
public final class HybridTransformer extends Transformer {

    private final int dModel;
    private final int heads;
    private final int kvHeads;
    private final int headDim;
    private final int numBlocks;
    private final int dff;
    private final int vocab;
    private final int ropeDim;
    private final float ropeTheta;
    private final float eps;
    private final int convKernel;

    // DeltaNet dimensions, derived from the SSM descriptor.
    private final int numVHeads;
    private final int numKHeads;
    private final int headKDim;      // per-key-head dimension (ssm.state_size)
    private final int headVDim;      // per-value-head dimension
    private final int keyDim;        // num_k_heads * head_k_dim
    private final int valueDim;      // num_v_heads * head_v_dim
    private final int convDim;       // 2*key_dim + value_dim

    private final boolean[] fullAttention;
    private final float attentionScale;

    // Fused device-resident delta-net decode (bit-exact, same kernels). Toggle
    // for A/B benchmarking and safe rollback: -Denr.mimo.fusedDeltaNet=false.
    private final boolean fusedDeltaNet = Boolean.parseBoolean(
            System.getProperty("enr.mimo.fusedDeltaNet",
                    System.getenv().getOrDefault("ENR_MIMO_FUSED_DELTANET", "true")));



    private final Map<KVCache, State> sessions =
            Collections.synchronizedMap(new WeakHashMap<>());
    private final HybridKernels hybridKernels;
    private final ReentrantLock executionLock = new ReentrantLock();
    private static final int PREFILL_CHUNK_TOKENS = 512;

    /**
     * Whether the shared hybrid executor can execute this architecture. Only the
     * Qwen3.5/Qwen3-Next text path is supported here; Qwen4's MoE/hyper-connection
     * ops are handled separately.
     */
    public static boolean supports(Architecture arch) {
        if (!arch.isHybrid()) {
            return false;
        }
        // Delegate family selection to the adapter registry so this executor does
        // not hardcode a family list: the shared hybrid executor is selected for
        // exactly the families whose adapter declares ExecutorKind.HYBRID.
        return ai.enr.inference.arch.ArchitectureRegistry.withBuiltins()
                .supportsExecutor(arch.family(),
                        ai.enr.inference.arch.ArchitectureAdapter.ExecutorKind.HYBRID);
    }

    public HybridTransformer(Architecture arch, TransformerConfig config, ModelWeights weights,
                             ComputeBackend backend) {
        super(config, weights, backend);
        this.hybridKernels = (backend instanceof HybridKernels hk && hk.hybridCudaAvailable())
                ? hk : null;
        this.dModel = arch.dModel();
        this.heads = arch.numHeads();
        this.kvHeads = arch.numKvHeads();
        this.headDim = arch.keyLength();
        this.numBlocks = arch.numBlocks();
        this.dff = arch.dff();
        this.vocab = arch.vocabSize();
        this.ropeDim = Math.min(arch.ropeDim(), headDim);
        this.ropeTheta = arch.ropeTheta();
        this.eps = arch.normEps();
        this.convKernel = arch.ssmConvKernel();

        this.numVHeads = arch.ssmTimeStepRank();
        this.numKHeads = arch.ssmGroupCount();
        this.headKDim = arch.ssmStateSize();
        this.valueDim = arch.ssmInnerSize();
        this.headVDim = numVHeads > 0 ? valueDim / numVHeads : 0;
        this.keyDim = numKHeads * headKDim;
        this.convDim = keyDim * 2 + valueDim;
        this.attentionScale = 1.0f / (float) Math.sqrt(headDim);

        int fullInterval = arch.fullAttentionInterval();
        if (fullInterval <= 0) {
            throw new IllegalStateException("Hybrid architecture requires full_attention_interval");
        }
        if (numVHeads <= 0 || numKHeads <= 0 || headVDim <= 0 || headKDim <= 0
                || convKernel <= 1 || numVHeads % numKHeads != 0) {
            throw new IllegalStateException("Invalid Gated DeltaNet dimensions: "
                    + "numVHeads=" + numVHeads + " numKHeads=" + numKHeads
                    + " headVDim=" + headVDim + " headKDim=" + headKDim
                    + " convKernel=" + convKernel);
        }
        if (heads % kvHeads != 0) {
            throw new IllegalStateException("num_heads (" + heads
                    + ") not divisible by num_kv_heads (" + kvHeads + ")");
        }
        if (config.headDim() != headDim) {
            throw new IllegalStateException("KV cache head dimension " + config.headDim()
                    + " does not match attention head dimension " + headDim);
        }
        this.fullAttention = new boolean[numBlocks];
        for (int b = 0; b < numBlocks; b++) {
            fullAttention[b] = (b + 1) % fullInterval == 0;
        }
        // The KV cache advances its token counter on the final layer. A linear
        // final layer would desynchronise positions, so reject it explicitly.
        if (!fullAttention[numBlocks - 1]) {
            throw new IllegalStateException("Hybrid executor requires the last layer to be full "
                    + "attention (full_attention_interval must divide block_count)");
        }
    }

    @Override
    public float[] forward(int[] ids, KVCache kvCache) {
        executionLock.lock();
        try {
            if (ids.length <= PREFILL_CHUNK_TOKENS) {
                return runLayersLocked(ids, kvCache, numBlocks, false);
            }
            // Large prompts are processed in bounded chunks so per-request Java
            // scratch allocations stay bounded and GC can reclaim between chunks.
            // Recurrent/conv state and the KV cache carry across chunks.
            float[] logits = null;
            for (int pos = 0; pos < ids.length; pos += PREFILL_CHUNK_TOKENS) {
                int n = Math.min(PREFILL_CHUNK_TOKENS, ids.length - pos);
                int[] chunk = Arrays.copyOfRange(ids, pos, pos + n);
                boolean last = pos + n == ids.length;
                logits = runLayersLocked(chunk, kvCache, numBlocks, !last);
            }
            return logits;
        } catch (RuntimeException | Error t) {
            invalidateSessionAfterFailure(kvCache);
            throw t;
        } finally {
            executionLock.unlock();
        }
    }

    @Override
    public float[] forwardHidden(int[] ids, KVCache kvCache) {
        executionLock.lock();
        try {
            if (ids.length <= PREFILL_CHUNK_TOKENS) {
                return runLayersLocked(ids, kvCache, numBlocks, true);
            }
            float[] all = new float[ids.length * dModel];
            for (int pos = 0; pos < ids.length; pos += PREFILL_CHUNK_TOKENS) {
                int n = Math.min(PREFILL_CHUNK_TOKENS, ids.length - pos);
                int[] chunk = Arrays.copyOfRange(ids, pos, pos + n);
                float[] hidden = runLayersLocked(chunk, kvCache, numBlocks, true);
                System.arraycopy(hidden, 0, all, pos * dModel, n * dModel);
            }
            return all;
        } catch (RuntimeException | Error t) {
            invalidateSessionAfterFailure(kvCache);
            throw t;
        } finally {
            executionLock.unlock();
        }
    }

    /**
     * A failed forward may have already advanced device-resident recurrent/conv
     * state or partially written layer KV entries. Drop the session and clear
     * its KV cache so the next request starts from a well-defined empty state
     * instead of continuing from a partially updated sequence.
     */
    private void invalidateSessionAfterFailure(KVCache kvCache) {
        if (kvCache == null) {
            return;
        }
        State removed;
        synchronized (sessions) {
            removed = sessions.remove(kvCache);
        }
        if (removed != null && hybridKernels != null) {
            for (int b = 0; b < numBlocks; b++) {
                if (removed.recurrent[b] != null) {
                    hybridKernels.releaseResidentBuffer(removed.recurrent[b]);
                    Arrays.fill(removed.recurrent[b], 0f);
                }
                if (removed.conv[b] != null) {
                    hybridKernels.releaseResidentBuffer(removed.conv[b]);
                    Arrays.fill(removed.conv[b], 0f);
                }
            }
        }
        if (hybridKernels != null) {
            for (int b = 0; b < numBlocks; b++) {
                if (kvCache.isDeviceLayer(b)) {
                    continue;
                }
                float[] keyCache = kvCache.keyCache(b);
                float[] valueCache = kvCache.valueCache(b);
                if (keyCache != null) {
                    hybridKernels.releaseResidentBuffer(keyCache);
                }
                if (valueCache != null) {
                    hybridKernels.releaseResidentBuffer(valueCache);
                }
            }
        }
        kvCache.clear();
    }

    private float[] run(int[] ids, KVCache kvCache, boolean hiddenOnly) {
        return runLayers(ids, kvCache, numBlocks, hiddenOnly);
    }

    /**
     * Diagnostic entry point: returns the post-layer hidden state (residual
     * stream, before the final output norm) after {@code layerCount} decoder
     * layers. Used by correctness tests to compare intermediate activations
     * against an independent reference implementation.
     */
    public float[] hiddenAfterLayers(int[] ids, KVCache kvCache, int layerCount) {
        if (layerCount < 1 || layerCount > numBlocks) {
            throw new IllegalArgumentException("layerCount must be in [1," + numBlocks + "]");
        }
        return runLayers(ids, kvCache, layerCount, false);
    }

    private float[] runLayers(int[] ids, KVCache kvCache, int stopAfter, boolean hiddenOnly) {
        executionLock.lock();
        try {
            return runLayersLocked(ids, kvCache, stopAfter, hiddenOnly);
        } finally {
            executionLock.unlock();
        }
    }

    private float[] runLayersLocked(int[] ids, KVCache kvCache, int stopAfter, boolean hiddenOnly) {
        int seq = ids.length;
        if (seq == 0) {
            throw new IllegalArgumentException("Empty token sequence");
        }
        for (int id : ids) {
            if (id < 0 || id >= vocab) {
                throw new IllegalArgumentException("Token id " + id
                        + " outside vocabulary [0," + vocab + ")");
            }
        }

        State state;
        synchronized (sessions) {
            state = sessions.computeIfAbsent(kvCache, k -> new State());
        }
        int startPos = kvCache.size();
        if (startPos == 0) {
            state.reset();
        }

        float[] x = embed(ids);
        for (int b = 0; b < stopAfter; b++) {
            String p = "blk." + b + ".";
            if (seq == 1 && hybridKernels != null && !fullAttention[b] && fusedDeltaNet) {
                float[] next = deltaBlockDecode(b, p, x, state);
                if (next != null) {
                    x = next;
                    continue;
                }
            }
            float[] attnNorm = weights().get(p + "attn_norm.weight").data();

            float[] residual = x.clone();
            float[] xn = backend().rmsNorm(FloatTensor.of(x, seq, dModel), attnNorm, eps).data();
            float[] mixer = fullAttention[b]
                    ? fullAttentionLayer(b, p, xn, seq, startPos, kvCache)
                    : deltaNetLayer(b, p, xn, seq, state);
            addInPlace(residual, mixer);
            x = residual;

            float[] residual2 = x.clone();
            float[] postNorm = weights().get(p + "post_attention_norm.weight").data();
            float[] xn2 = backend().rmsNorm(FloatTensor.of(x, seq, dModel), postNorm, eps).data();
            float[] mlp = denseMlp(p, xn2, seq);
            addInPlace(residual2, mlp);
            x = residual2;
        }

        if (stopAfter < numBlocks) {
            return x;
        }

        float[] outNorm = weights().get("output_norm.weight").data();
        float[] xn = backend().rmsNorm(FloatTensor.of(x, seq, dModel), outNorm, eps).data();
        if (hiddenOnly) {
            return xn;
        }

        float[] lastHidden = Arrays.copyOfRange(xn, (seq - 1) * dModel, seq * dModel);
        return outputLogits(lastHidden);
    }

    /** Output projection, honoring tied token_embd when output.weight is absent. */
    private float[] outputLogits(float[] hidden) {
        if (config().embeddingTied() || !weights().hasTensor("output.weight")) {
            QuantizedWeight emb = weights().quantizedWeight("token_embd.weight");
            FloatTensor xt = FloatTensor.of(hidden, 1, dModel);
            if (emb != null) {
                return backend().matmulQuantized(xt, emb).data();
            }
            FloatTensor e = weights().get("token_embd.weight"); // [vocab][dModel]
            int vocab = (int) e.shape()[0];
            FloatTensor projection = ai.enr.core.tensor.TensorMath.transpose(
                    FloatTensor.of(e.data(), vocab, dModel));
            return backend().matmul(xt, projection).data();
        }
        return matmul("output.weight", hidden, 1, dModel);
    }

    // ---- Gated DeltaNet linear-attention layer ----

    /**
     * Fused full Gated DeltaNet decoder block (seq == 1): attention-norm + mixer
     * + residual + post-norm + MLP + residual in one device-resident round trip.
     * Returns null when the weights are not eligible (falls back to the per-matrix
     * path below, whose numerics are unchanged).
     */
    private float[] deltaBlockDecode(int b, String p, float[] x, State state) {
        QuantizedWeight qkvW = weights().quantizedWeight(p + "attn_qkv.weight");
        QuantizedWeight gateW = weights().quantizedWeight(p + "attn_gate.weight");
        QuantizedWeight alphaW = weights().quantizedWeight(p + "ssm_alpha.weight");
        QuantizedWeight betaW = weights().quantizedWeight(p + "ssm_beta.weight");
        QuantizedWeight outW = weights().quantizedWeight(p + "ssm_out.weight");
        QuantizedWeight ffnGateW = weights().quantizedWeight(p + "ffn_gate.weight");
        QuantizedWeight ffnUpW = weights().quantizedWeight(p + "ffn_up.weight");
        QuantizedWeight ffnDownW = weights().quantizedWeight(p + "ffn_down.weight");
        float[] attnNorm = weights().get(p + "attn_norm.weight").data();
        float[] postNorm = weights().get(p + "post_attention_norm.weight").data();
        float[] convKernelW = weights().get(p + "ssm_conv1d.weight").data();
        float[] ssmNorm = weights().get(p + "ssm_norm.weight").data();
        float[] aLog = weights().get(p + "ssm_a").data();
        float[] dtBias = weights().get(p + "ssm_dt.bias").data();
        if (state.conv[b] == null) {
            state.conv[b] = new float[(convKernel - 1) * convDim];
        }
        if (state.recurrent[b] == null) {
            state.recurrent[b] = new float[numVHeads * headKDim * headVDim];
        }
        return hybridKernels.deltaBlockQ8Decode(
                x, attnNorm, postNorm, eps,
                qkvW, gateW, alphaW, betaW, outW,
                convKernelW, state.conv[b], state.recurrent[b], ssmNorm, aLog, dtBias,
                ffnGateW, ffnUpW, ffnDownW,
                numVHeads, numKHeads, headKDim, headVDim, dff);
    }

    private float[] deltaNetLayer(int b, String p, float[] xn, int seq, State state) {
        if (seq == 1 && hybridKernels != null && fusedDeltaNet) {
            QuantizedWeight qkvW = weights().quantizedWeight(p + "attn_qkv.weight");
            QuantizedWeight gateW = weights().quantizedWeight(p + "attn_gate.weight");
            QuantizedWeight alphaW = weights().quantizedWeight(p + "ssm_alpha.weight");
            QuantizedWeight betaW = weights().quantizedWeight(p + "ssm_beta.weight");
            QuantizedWeight outW = weights().quantizedWeight(p + "ssm_out.weight");
            float[] convKernelW = weights().get(p + "ssm_conv1d.weight").data();
            float[] ssmNorm = weights().get(p + "ssm_norm.weight").data();
            float[] aLog = weights().get(p + "ssm_a").data();
            float[] dtBias = weights().get(p + "ssm_dt.bias").data();
            if (state.conv[b] == null) {
                state.conv[b] = new float[(convKernel - 1) * convDim];
            }
            if (state.recurrent[b] == null) {
                state.recurrent[b] = new float[numVHeads * headKDim * headVDim];
            }
            float[] fused = hybridKernels.deltaNetQ8Decode(
                    xn, qkvW, gateW, alphaW, betaW, outW,
                    convKernelW, state.conv[b], state.recurrent[b], ssmNorm, aLog, dtBias, eps,
                    numVHeads, numKHeads, headKDim, headVDim);
            if (fused != null) {
                return fused;
            }
        }
        float[] qkv = matmul(p + "attn_qkv.weight", xn, seq, dModel);    // [seq][conv_dim]
        float[] z = matmul(p + "attn_gate.weight", xn, seq, dModel);     // [seq][value_dim]
        float[] alpha = matmul(p + "ssm_alpha.weight", xn, seq, dModel);  // [seq][num_v_heads]
        float[] betaRaw = matmul(p + "ssm_beta.weight", xn, seq, dModel); // [seq][num_v_heads]

        float[] aLog = weights().get(p + "ssm_a").data();
        float[] dtBias = weights().get(p + "ssm_dt.bias").data();
        float[] g = new float[seq * numVHeads];
        float[] beta = new float[seq * numVHeads];
        for (int t = 0; t < seq; t++) {
            for (int h = 0; h < numVHeads; h++) {
                int idx = t * numVHeads + h;
                double sp = HybridOps.softplus(alpha[idx] + dtBias[h]);
                // ssm_a stores -exp(A_log) (llama.cpp converter), so the decay
                // is a direct product with softplus(alpha + dt_bias).
                g[idx] = (float) (aLog[h] * sp);
                beta[idx] = (float) HybridOps.sigmoid(betaRaw[idx]);
            }
        }

        float[] kernel = weights().get(p + "ssm_conv1d.weight").data();
        if (state.conv[b] == null) {
            state.conv[b] = new float[(convKernel - 1) * convDim];
        }
        float[] convOut;
        if (hybridKernels != null) {
            convOut = hybridKernels.causalConv1dBatch(qkv, seq, convDim, kernel,
                    convKernel, state.conv[b], true);
        } else {
            cpuFallback("conv1d_causal_silu");
            convOut = HybridOps.causalDepthwiseConv1d(qkv, seq, convDim, kernel,
                    convKernel, state.conv[b], true);
        }

        float[] qExp = new float[seq * numVHeads * headKDim];
        float[] kExp = new float[seq * numVHeads * headKDim];
        float[] v = new float[seq * valueDim];
        for (int t = 0; t < seq; t++) {
            int base = t * convDim;
            for (int hv = 0; hv < numVHeads; hv++) {
                // The GGUF stores value heads in *tiled* order (grouped HF order
                // is [G0_v0, G0_v1, G1_v0, ...]; ggml uses [G0_v0, G1_v0, ...,
                // G0_v1, G1_v1, ...]). For tiled index hv the key head is
                // hv % num_k_heads, which also matches the tiled q/k broadcast.
                int kh = hv % numKHeads;
                int qSrc = base + kh * headKDim;
                int kSrc = base + keyDim + kh * headKDim;
                int vSrc = base + 2 * keyDim + hv * headVDim;
                int dst = (t * numVHeads + hv) * headKDim;
                System.arraycopy(convOut, qSrc, qExp, dst, headKDim);
                System.arraycopy(convOut, kSrc, kExp, dst, headKDim);
                System.arraycopy(convOut, vSrc, v, (t * numVHeads + hv) * headVDim, headVDim);
            }
        }

        if (state.recurrent[b] == null) {
            state.recurrent[b] = new float[numVHeads * headKDim * headVDim];
        }
        float[] core;
        if (hybridKernels != null) {
            core = hybridKernels.deltaRuleBatch(qExp, kExp, v, g, beta, seq,
                    numVHeads, headKDim, headVDim, state.recurrent[b], true);
        } else {
            cpuFallback("gated_delta_rule");
            GatedDeltaNet.Result result = GatedDeltaNet.recurrent(qExp, kExp, v, g, beta, seq,
                    numVHeads, headKDim, headVDim, state.recurrent[b], true);
            state.recurrent[b] = result.finalState();
            core = result.out();
        }

        float[] ssmNorm = weights().get(p + "ssm_norm.weight").data();
        if (hybridKernels != null) {
            hybridKernels.gatedRmsNormSilu(core, z, ssmNorm, seq * numVHeads, headVDim, eps);
        } else {
            cpuFallback("rmsnorm_gated_silu");
            for (int t = 0; t < seq; t++) {
                for (int h = 0; h < numVHeads; h++) {
                    int rowOff = (t * numVHeads + h) * headVDim;
                    int zOff = t * valueDim + h * headVDim;
                    // Reference RMSNormGated: RMSNorm (with weight) first, then silu(z).
                    HybridOps.rmsNorm(core, rowOff, headVDim, ssmNorm, 0, eps);
                    for (int d = 0; d < headVDim; d++) {
                        float zv = z[zOff + d];
                        core[rowOff + d] *= HybridOps.silu(zv);
                    }
                }
            }
        }
        return matmul(p + "ssm_out.weight", core, seq, valueDim);
    }

    // ---- Gated grouped-query attention layer ----

    private float[] fullAttentionLayer(int b, String p, float[] xn, int seq, int startPos,
                                       KVCache kvCache) {
        int qWidth = heads * headDim;
        float[] qg = matmul(p + "attn_q.weight", xn, seq, dModel);   // [seq][2*heads*head_dim]
        float[] k = matmul(p + "attn_k.weight", xn, seq, dModel);    // [seq][kv_heads*head_dim]
        float[] v = matmul(p + "attn_v.weight", xn, seq, dModel);    // [seq][kv_heads*head_dim]

        float[] qNorm = weights().get(p + "attn_q_norm.weight").data();
        float[] kNorm = weights().get(p + "attn_k_norm.weight").data();

        float[] q = new float[seq * qWidth];
        float[] gate = new float[seq * qWidth];
        for (int t = 0; t < seq; t++) {
            int tokenBase = t * 2 * qWidth;
            for (int h = 0; h < heads; h++) {
                // The q projection emits [head][query | gate] per token, matching
                // the HF `view(..., num_heads, 2*head_dim)` + chunk and llama.cpp's
                // per-head view.
                int src = tokenBase + h * 2 * headDim;
                System.arraycopy(qg, src, q, t * qWidth + h * headDim, headDim);
                System.arraycopy(qg, src + headDim, gate, t * qWidth + h * headDim, headDim);
                HybridOps.rmsNorm(q, t * qWidth + h * headDim, headDim, qNorm, 0, eps);
            }
            for (int kh = 0; kh < kvHeads; kh++) {
                HybridOps.rmsNorm(k, t * kvHeads * headDim + kh * headDim, headDim, kNorm, 0, eps);
            }
        }

        if (ropeDim > 0) {
            if (hybridKernels != null) {
                hybridKernels.partialRopeHalf(q, seq, heads, headDim, ropeDim, ropeTheta, startPos);
                hybridKernels.partialRopeHalf(k, seq, kvHeads, headDim, ropeDim, ropeTheta, startPos);
            } else {
                cpuFallback("partial_rope_half");
                HybridOps.partialRopeHalf(q, seq, heads, headDim, ropeDim, ropeTheta, startPos);
                HybridOps.partialRopeHalf(k, seq, kvHeads, headDim, ropeDim, ropeTheta, startPos);
            }
        }

        if (kvCache.isDeviceLayer(b)) {
            // Device-resident KV: upload only the newly appended tokens and
            // attend directly against the device KV buffers. No host KV mirror
            // or replicated per-head K/V arrays are materialised.
            if (headDim > 256) {
                throw new IllegalStateException("Device KV attention requires headDim <= 256, got "
                        + headDim + " at hybrid layer " + b);
            }
            kvCache.append(b, k, v, seq);
            int kvLen = startPos + seq;
            float[] flat = kvCache.attentionDevice(b, q, seq, heads, kvHeads, headDim,
                    kvLen, startPos, attentionScale);
            if (hybridKernels != null) {
                hybridKernels.sigmoidMul(flat, gate, flat.length);
            } else {
                for (int i = 0; i < flat.length; i++) {
                    flat[i] *= (float) HybridOps.sigmoid(gate[i]);
                }
            }
            return matmul(p + "attn_output.weight", flat, seq, qWidth);
        }
        if (hybridKernels != null && headDim <= 256) {
            // Compact GPU attention path: append the new token-major K/V to the
            // session cache and attend directly over the compact cache prefix.
            // No per-head replicated K/V arrays or O(seq^2) score tensors are
            // materialised on the host.
            kvCache.append(b, k, v, seq);
            int kvLen = startPos + seq;
            float[] flat = hybridKernels.attentionHybrid(q, kvCache.keyCache(b),
                    kvCache.valueCache(b), seq, heads, kvHeads, headDim, kvLen,
                    startPos, attentionScale);
            hybridKernels.sigmoidMul(flat, gate, flat.length);
            return matmul(p + "attn_output.weight", flat, seq, qWidth);
        }
        int kvLen = startPos + seq;
        float[] keys = new float[heads * kvLen * headDim];
        float[] values = new float[heads * kvLen * headDim];
        float[] pastK = kvCache.keyCache(b);
        float[] pastV = kvCache.valueCache(b);
        int group = heads / kvHeads;
        for (int h = 0; h < heads; h++) {
            int kh = h / group;
            for (int c = 0; c < kvLen; c++) {
                int dst = h * kvLen * headDim + c * headDim;
                if (c < startPos) {
                    System.arraycopy(pastK, (c * kvHeads + kh) * headDim, keys, dst, headDim);
                    System.arraycopy(pastV, (c * kvHeads + kh) * headDim, values, dst, headDim);
                } else {
                    int row = c - startPos;
                    System.arraycopy(k, row * kvHeads * headDim + kh * headDim, keys, dst, headDim);
                    System.arraycopy(v, row * kvHeads * headDim + kh * headDim, values, dst, headDim);
                }
            }
        }

        float[] qView = new float[heads * seq * headDim];
        for (int h = 0; h < heads; h++) {
            for (int r = 0; r < seq; r++) {
                System.arraycopy(q, r * qWidth + h * headDim, qView, (h * seq + r) * headDim, headDim);
            }
        }
        FloatTensor attn = backend().attention(
                FloatTensor.of(qView, heads, seq, headDim),
                FloatTensor.of(keys, heads, kvLen, headDim),
                FloatTensor.of(values, heads, kvLen, headDim),
                attentionScale, startPos);

        float[] attnData = attn.data();
        float[] flat = new float[seq * qWidth];
        for (int h = 0; h < heads; h++) {
            for (int r = 0; r < seq; r++) {
                System.arraycopy(attnData, (h * seq + r) * headDim, flat, r * qWidth + h * headDim, headDim);
            }
        }
        if (hybridKernels != null) {
            hybridKernels.sigmoidMul(flat, gate, flat.length);
        } else {
            cpuFallback("attention_sigmoid_mul");
            for (int i = 0; i < flat.length; i++) {
                flat[i] *= (float) HybridOps.sigmoid(gate[i]);
            }
        }

        float[] out = matmul(p + "attn_output.weight", flat, seq, qWidth);

        float[] kvKeys = new float[seq * kvHeads * headDim];
        float[] kvValues = new float[seq * kvHeads * headDim];
        for (int kh = 0; kh < kvHeads; kh++) {
            for (int r = 0; r < seq; r++) {
                System.arraycopy(k, r * kvHeads * headDim + kh * headDim,
                        kvKeys, r * kvHeads * headDim + kh * headDim, headDim);
                System.arraycopy(v, r * kvHeads * headDim + kh * headDim,
                        kvValues, r * kvHeads * headDim + kh * headDim, headDim);
            }
        }
        kvCache.append(b, kvKeys, kvValues, seq);
        return out;
    }

    // ---- dense SwiGLU MLP ----

    private float[] denseMlp(String p, float[] xn, int seq) {
        // Q8 models take the fused device MLP for decode (seq==1, compact-Q8
        // GEMVs keep the intermediates resident: 2 host<->device round trips
        // per block instead of 9) and for prefill (seq>=16, dequant+MMA, the
        // existing behaviour). Intermediate sizes (2..15 tokens, e.g. a short
        // final prefill chunk) keep the per-matrix fallback exactly as before
        // so their numerical behaviour is untouched.
        if (hybridKernels != null && (seq == 1 || seq >= 16)) {
            QuantizedWeight gw = weights().quantizedWeight(p + "ffn_gate.weight");
            QuantizedWeight uw = weights().quantizedWeight(p + "ffn_up.weight");
            QuantizedWeight dw = weights().quantizedWeight(p + "ffn_down.weight");
            float[] fused = hybridKernels.denseMlpQ8(xn, gw, uw, dw, seq, dModel, dff);
            if (fused != null) {
                return fused;
            }
        }
        float[] gate = matmul(p + "ffn_gate.weight", xn, seq, dModel);
        float[] up = matmul(p + "ffn_up.weight", xn, seq, dModel);
        float[] h;
        if (hybridKernels != null) {
            h = hybridKernels.swiGlu(gate, up);
        } else {
            cpuFallback("dense_mlp_swiglu");
            h = new float[seq * dff];
            for (int i = 0; i < h.length; i++) {
                float g = gate[i];
                h[i] = HybridOps.silu(g) * up[i];
            }
        }
        return matmul(p + "ffn_down.weight", h, seq, dff);
    }

    // ---- helpers ----

    private float[] embed(int[] ids) {
        float[] x = new float[ids.length * dModel];
        embedTokens(ids, x);
        return x;
    }

    /** {@code y = x @ W} where W may be stored quantized or F32. */
    private float[] matmul(String name, float[] x, int seq, int inDim) {
        return matmulWeight(FloatTensor.of(x, seq, inDim), name).data();
    }

    @Override
    public void releaseSession(KVCache kvCache) {
        if (kvCache == null) return;
        State removed;
        synchronized (sessions) {
            removed = sessions.remove(kvCache);
        }
        if (hybridKernels != null && removed != null) {
            for (int b = 0; b < numBlocks; b++) {
                if (removed.recurrent[b] != null) hybridKernels.releaseResidentBuffer(removed.recurrent[b]);
                if (removed.conv[b] != null) hybridKernels.releaseResidentBuffer(removed.conv[b]);
                if (!kvCache.isDeviceLayer(b)) {
                    float[] kc = kvCache.keyCache(b);
                    float[] vc = kvCache.valueCache(b);
                    if (kc != null) hybridKernels.releaseResidentBuffer(kc);
                    if (vc != null) hybridKernels.releaseResidentBuffer(vc);
                }
            }
        }
        kvCache.clear();
    }

    @Override
    public void releaseAllSessions() {
        java.util.List<State> states;
        java.util.List<KVCache> caches;
        synchronized (sessions) {
            states = new java.util.ArrayList<>(sessions.values());
            caches = new java.util.ArrayList<>(sessions.keySet());
            sessions.clear();
        }
        if (hybridKernels != null) {
            for (State st : states) {
                for (int b = 0; b < numBlocks; b++) {
                    if (st.recurrent[b] != null) hybridKernels.releaseResidentBuffer(st.recurrent[b]);
                    if (st.conv[b] != null) hybridKernels.releaseResidentBuffer(st.conv[b]);
                }
            }
            hybridKernels.clearResidentBuffers();
        }
        for (KVCache kv : caches) {
            kv.clear();
        }
    }

    /** Per-session recurrence and convolution history, keyed by the caller's KV cache. */
    private final class State {
        final float[][] recurrent;
        final float[][] conv;

        State() {
            this.recurrent = new float[numBlocks][];
            this.conv = new float[numBlocks][];
        }

        void reset() {
            for (int i = 0; i < recurrent.length; i++) {
                if (recurrent[i] != null) {
                    if (hybridKernels != null) hybridKernels.releaseResidentBuffer(recurrent[i]);
                    Arrays.fill(recurrent[i], 0f);
                }
                if (conv[i] != null) {
                    if (hybridKernels != null) hybridKernels.releaseResidentBuffer(conv[i]);
                    Arrays.fill(conv[i], 0f);
                }
            }
        }
    }
}
