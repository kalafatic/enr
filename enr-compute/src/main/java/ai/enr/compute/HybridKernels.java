package ai.enr.compute;

/**
 * Optional backend extension for hybrid (Qwen35/Qwen3-Next/MiMo) and latent
 * attention operations. Implementations keep the shared tensor layouts and
 * semantics of the portable Java primitives so architecture executors can
 * dispatch to GPU without duplicating the inference runtime.
 */
public interface HybridKernels {

    /** True when the accelerated implementation is usable on this backend. */
    boolean hybridCudaAvailable();

    /**
     * Batched gated delta rule over {@code L} tokens for {@code H} heads,
     * updating {@code state[H*Dk*Dv]} in place and returning {@code out[L*H*Dv]}.
     * Layouts match {@link ai.enr.inference.GatedDeltaNet}: q/k [L][H][Dk],
     * v [L][H][Dv], g/beta [L][H].
     */
    float[] deltaRuleBatch(float[] q, float[] k, float[] v, float[] g, float[] beta,
                           int L, int H, int Dk, int Dv, float[] state, boolean l2norm);

    /** Batched causal depthwise conv1d with optional SiLU, updating carry state. */
    float[] causalConv1dBatch(float[] x, int seq, int channels, float[] kernel, int K,
                              float[] state, boolean silu);

    /** Per-row RMSNorm followed by SiLU gating: core[r] *= silu(z[r]). */
    void gatedRmsNormSilu(float[] core, float[] z, float[] weight, int rows, int dim, float eps);

    /** Per-row RMSNorm followed by sigmoid gating (Qwen4): core[r] *= sigmoid(z[r]). */
    void gatedRmsNormSigmoid(float[] core, float[] z, float[] weight, int rows, int dim, float eps);

    /** Batched rotate-half partial RoPE over [seq][nHeads][headDim]. */
    void partialRopeHalf(float[] x, int seq, int nHeads, int headDim, int rotDim,
                         float theta, int startPos);

    /** Elementwise x[i] *= sigmoid(gate[i]). */
    void sigmoidMul(float[] x, float[] gate, int n);

    /** SwiGLU: out[i] = silu(gate[i]) * up[i]. */
    float[] swiGlu(float[] gate, float[] up);

    /**
     * Compact GQA causal attention over a token-major KV cache:
     * q/out are [seq][heads][headDim], cacheK/cacheV are [kvLen][kvHeads][headDim]
     * (capacity prefix). Query at absolute position pos0+i attends keys 0..pos0+i.
     * Returned array is token-major [seq][heads][headDim].
     */
    default float[] attentionHybrid(float[] q, float[] cacheK, float[] cacheV,
                                    int seq, int heads, int kvHeads, int headDim,
                                    int kvLen, int pos0, float scale) {
        throw new UnsupportedOperationException("attentionHybrid not implemented");
    }

    /**
     * Mamba-2 selective-SSM layer over the projected xBC|z|dt stream. Updates
     * persistent convolution and SSM state and returns the normalized/gated
     * mixer output [seq][dInner] before the ssm_out projection. Returns null
     * when this backend does not implement Mamba-2 acceleration.
     */
    default float[] mamba2Forward(float[] projection, int seq, int dInner, int dState,
                                  int nHead, int nGroup, int dConv,
                                  float[] convKernel, float[] convBias, float[] dtBias,
                                  float[] a, float[] d, float[] normWeight,
                                  float[] convState, float[] ssmState, float eps) {
        return null;
    }

    /**
     * Fused Q8_0 SwiGLU MLP (gate/up/down) keeping intermediate activations on
     * the device. Returns null when the weights/shapes are not eligible.
     */
    default float[] denseMlpQ8(float[] x, ai.enr.core.tensor.QuantizedWeight gate,
                               ai.enr.core.tensor.QuantizedWeight up,
                               ai.enr.core.tensor.QuantizedWeight down,
                               int seq, int dModel, int dff) {
        return null;
    }

    /**
     * Fused, device-resident Gated DeltaNet decode layer (seq == 1). Mirrors
     * {@link ai.enr.inference.HybridTransformer#deltaNetLayer} exactly: the four
     * input projections (attn_qkv/attn_gate/ssm_alpha/ssm_beta), the causal conv1d,
     * the delta-rule recurrent update, the gated RMSNorm, and the ssm_out projection
     * all run on the device, so the per-block host&lt;-&gt;device round trips drop from
     * ~8 to 1. The small g/beta activation (softplus/sigmoid over {@code numVHeads}
     * scalars) is computed on the host between the projections and the delta rule.
     * Returns null when the weights/shapes are not eligible; the caller falls back
     * to the per-matrix path, whose numerics are unchanged.
     */
    default float[] deltaNetQ8Decode(
            float[] xn,
            ai.enr.core.tensor.QuantizedWeight qkvW,
            ai.enr.core.tensor.QuantizedWeight gateW,
            ai.enr.core.tensor.QuantizedWeight alphaW,
            ai.enr.core.tensor.QuantizedWeight betaW,
            ai.enr.core.tensor.QuantizedWeight outW,
            float[] convKernel,
            float[] convState,
            float[] recurrentState,
            float[] ssmNorm,
            float[] aLog,
            float[] dtBias,
            float eps,
            int numVHeads, int numKHeads, int headKDim, int headVDim) {
        return null;
    }

    /**
     * Fused, device-resident full Gated DeltaNet decoder block (seq == 1): the
     * attention-norm RMSNorm, the entire delta-net mixer, the residual add, the
     * post-attention RMSNorm, the fused SwiGLU MLP and the final residual add all
     * run on the device, returning the next residual stream. Mirrors
     * {@link ai.enr.inference.HybridTransformer} layer loop exactly, so the output
     * is bit-identical to the per-matrix path. The small g/beta activation is
     * still computed on the host (double precision, matching the reference).
     * Returns null when the weights/shapes are not eligible.
     */
    default float[] deltaBlockQ8Decode(
            float[] x,
            float[] attnNorm, float[] postNorm, float eps,
            ai.enr.core.tensor.QuantizedWeight qkvW,
            ai.enr.core.tensor.QuantizedWeight gateW,
            ai.enr.core.tensor.QuantizedWeight alphaW,
            ai.enr.core.tensor.QuantizedWeight betaW,
            ai.enr.core.tensor.QuantizedWeight outW,
            float[] convKernel, float[] convState, float[] recurrentState,
            float[] ssmNorm, float[] aLog, float[] dtBias,
            ai.enr.core.tensor.QuantizedWeight ffnGateW,
            ai.enr.core.tensor.QuantizedWeight ffnUpW,
            ai.enr.core.tensor.QuantizedWeight ffnDownW,
            int numVHeads, int numKHeads, int headKDim, int headVDim, int dff) {
        return null;
    }

    /** Releases any device-resident cache associated with this host buffer identity. */
    default void releaseResidentBuffer(float[] buffer) {
    }

    /** Releases all device-resident hybrid state/KV buffers owned by this backend. */
    default void clearResidentBuffers() {
    }
}
