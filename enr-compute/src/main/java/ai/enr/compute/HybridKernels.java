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
     * Fused Q8_0 SwiGLU MLP (gate/up/down) keeping intermediate activations on
     * the device. Returns null when the weights/shapes are not eligible.
     */
    default float[] denseMlpQ8(float[] x, ai.enr.core.tensor.QuantizedWeight gate,
                               ai.enr.core.tensor.QuantizedWeight up,
                               ai.enr.core.tensor.QuantizedWeight down,
                               int seq, int dModel, int dff) {
        return null;
    }

    /** Releases any device-resident cache associated with this host buffer identity. */
    default void releaseResidentBuffer(float[] buffer) {
    }

    /** Releases all device-resident hybrid state/KV buffers owned by this backend. */
    default void clearResidentBuffers() {
    }
}
