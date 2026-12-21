package ai.enr.inference.arch;

import java.util.List;

/**
 * Immutable tensor-mapping contract for a standard dense decoder transformer
 * (full GQA attention + dense SwiGLU MLP + weight-scaled RMSNorm). The shared
 * executor consumes this contract instead of hard-coding tensor names, so an
 * architecture adapter declares only its genuine metadata/tensor differences.
 *
 * <p>Llama 3.2 is the reference implementation of this contract
 * ({@link #llama()}). Qwen2 ({@link #qwen2()}) and Qwen3 ({@link #qwen3()})
 * reuse the same executor and only declare their genuine differences:
 * optional attention/output biases, per-head Q/K RMSNorm, and NEOX half-split
 * RoPE pairing.</p>
 */
public record DenseTransformerLayout(
        String layerPrefixPattern,
        String tokenEmbedding,
        String outputNorm,
        String attentionNormSuffix,
        String ffnNormSuffix,
        String attentionQSuffix,
        String attentionKSuffix,
        String attentionVSuffix,
        String attentionOutputSuffix,
        String ffnGateSuffix,
        String ffnUpSuffix,
        String ffnDownSuffix,
        String attentionQBiasSuffix,
        String attentionKBiasSuffix,
        String attentionVBiasSuffix,
        String attentionQNormSuffix,
        String attentionKNormSuffix,
        String outputWeight,
        String outputBiasSuffix,
        boolean neoxRope,
        String attentionPostNormSuffix,
        String ffnPostNormSuffix,
        String fusedAttentionQkvSuffix) {

    /** Backward-compatible constructor without optional post-norm/fused-QKV tensors. */
    public DenseTransformerLayout(
            String layerPrefixPattern,
            String tokenEmbedding,
            String outputNorm,
            String attentionNormSuffix,
            String ffnNormSuffix,
            String attentionQSuffix,
            String attentionKSuffix,
            String attentionVSuffix,
            String attentionOutputSuffix,
            String ffnGateSuffix,
            String ffnUpSuffix,
            String ffnDownSuffix,
            String attentionQBiasSuffix,
            String attentionKBiasSuffix,
            String attentionVBiasSuffix,
            String attentionQNormSuffix,
            String attentionKNormSuffix,
            String outputWeight,
            String outputBiasSuffix,
            boolean neoxRope) {
        this(layerPrefixPattern, tokenEmbedding, outputNorm, attentionNormSuffix, ffnNormSuffix,
                attentionQSuffix, attentionKSuffix, attentionVSuffix, attentionOutputSuffix,
                ffnGateSuffix, ffnUpSuffix, ffnDownSuffix, attentionQBiasSuffix,
                attentionKBiasSuffix, attentionVBiasSuffix, attentionQNormSuffix,
                attentionKNormSuffix, outputWeight, outputBiasSuffix, neoxRope,
                null, null, null);
    }

    /** Preserves the original 15-component contract for custom standard layouts. */
    public DenseTransformerLayout(
            String layerPrefixPattern,
            String tokenEmbedding,
            String outputNorm,
            String attentionNormSuffix,
            String ffnNormSuffix,
            String attentionQSuffix,
            String attentionKSuffix,
            String attentionVSuffix,
            String attentionOutputSuffix,
            String ffnGateSuffix,
            String ffnUpSuffix,
            String ffnDownSuffix,
            String attentionQBiasSuffix,
            String attentionKBiasSuffix,
            String attentionVBiasSuffix) {
        this(layerPrefixPattern, tokenEmbedding, outputNorm, attentionNormSuffix, ffnNormSuffix,
                attentionQSuffix, attentionKSuffix, attentionVSuffix, attentionOutputSuffix,
                ffnGateSuffix, ffnUpSuffix, ffnDownSuffix, attentionQBiasSuffix,
                attentionKBiasSuffix, attentionVBiasSuffix, null, null,
                "output.weight", null, false);
    }

    /** Fluent builder initialized with the canonical Llama GGUF layout. */
    public static Builder builder() {
        return new Builder();
    }

    public static final class Builder {
        private String layerPrefixPattern = "blk.%d.";
        private String tokenEmbedding = "token_embd.weight";
        private String outputNorm = "output_norm.weight";
        private String attentionNormSuffix = "attn_norm.weight";
        private String ffnNormSuffix = "ffn_norm.weight";
        private String attentionQSuffix = "attn_q.weight";
        private String attentionKSuffix = "attn_k.weight";
        private String attentionVSuffix = "attn_v.weight";
        private String attentionOutputSuffix = "attn_output.weight";
        private String ffnGateSuffix = "ffn_gate.weight";
        private String ffnUpSuffix = "ffn_up.weight";
        private String ffnDownSuffix = "ffn_down.weight";
        private String attentionQBiasSuffix = "attn_q.bias";
        private String attentionKBiasSuffix = "attn_k.bias";
        private String attentionVBiasSuffix = "attn_v.bias";
        private String attentionQNormSuffix;
        private String attentionKNormSuffix;
        private String outputWeight = "output.weight";
        private String outputBiasSuffix;
        private boolean neoxRope;
        private String attentionPostNormSuffix;
        private String ffnPostNormSuffix;
        private String fusedAttentionQkvSuffix;

        public Builder layerPrefix(String value) { layerPrefixPattern = value; return this; }
        public Builder tokenEmbedding(String value) { tokenEmbedding = value; return this; }
        public Builder outputNorm(String value) { outputNorm = value; return this; }
        public Builder norms(String attentionNorm, String ffnNorm) {
            attentionNormSuffix = attentionNorm;
            ffnNormSuffix = ffnNorm;
            return this;
        }
        public Builder attentionProjections(String q, String k, String v, String output) {
            attentionQSuffix = q;
            attentionKSuffix = k;
            attentionVSuffix = v;
            attentionOutputSuffix = output;
            return this;
        }
        public Builder ffnProjections(String gate, String up, String down) {
            ffnGateSuffix = gate;
            ffnUpSuffix = up;
            ffnDownSuffix = down;
            return this;
        }
        public Builder biases(String q, String k, String v) {
            attentionQBiasSuffix = q;
            attentionKBiasSuffix = k;
            attentionVBiasSuffix = v;
            return this;
        }
        public Builder qkNorm(String qNorm, String kNorm) {
            attentionQNormSuffix = qNorm;
            attentionKNormSuffix = kNorm;
            return this;
        }
        public Builder outputWeight(String weight, String bias) {
            outputWeight = weight;
            outputBiasSuffix = bias;
            return this;
        }
        public Builder neoxRope(boolean value) { neoxRope = value; return this; }
        public Builder postNorms(String attentionPostNorm, String ffnPostNorm) {
            attentionPostNormSuffix = attentionPostNorm;
            ffnPostNormSuffix = ffnPostNorm;
            return this;
        }
        public Builder fusedAttentionQkv(String suffix) {
            fusedAttentionQkvSuffix = suffix;
            return this;
        }

        public DenseTransformerLayout build() {
            return new DenseTransformerLayout(layerPrefixPattern, tokenEmbedding, outputNorm,
                    attentionNormSuffix, ffnNormSuffix, attentionQSuffix, attentionKSuffix,
                    attentionVSuffix, attentionOutputSuffix, ffnGateSuffix, ffnUpSuffix,
                    ffnDownSuffix, attentionQBiasSuffix, attentionKBiasSuffix,
                    attentionVBiasSuffix, attentionQNormSuffix, attentionKNormSuffix,
                    outputWeight, outputBiasSuffix, neoxRope, attentionPostNormSuffix,
                    ffnPostNormSuffix, fusedAttentionQkvSuffix);
        }
    }

    /** Canonical GGUF tensor layout shared by Llama and the standard dense executor. */
    public static DenseTransformerLayout llama() {
        return builder().build();
    }

    /**
     * Qwen2 dense layout: canonical tensor names plus optional per-layer
     * attention Q/K/V biases, an optional final output projection bias, and
     * NEOX half-split RoPE pairing.
     */
    public static DenseTransformerLayout qwen2() {
        return builder()
                .outputWeight("output.weight", "output.bias")
                .neoxRope(true)
                .build();
    }

    /**
     * Qwen3 dense layout: no attention biases; per-head RMSNorm applied to Q
     * and K after projection and before RoPE; NEOX half-split RoPE pairing;
     * optional explicit output weight (fallback tied token embedding is handled
     * by the executor).
     */
    public static DenseTransformerLayout qwen3() {
        return builder()
                .biases(null, null, null)
                .qkNorm("attn_q_norm.weight", "attn_k_norm.weight")
                .neoxRope(true)
                .build();
    }

    /**
     * Gemma family layout: canonical projections plus optional Q/K per-head
     * RMSNorm (Gemma3) and optional post-attention/post-FFN RMSNorm tensors
     * (Gemma2/Gemma3). Gemma v1 has neither norm tensor and the executor skips
     * absent optional suffixes.
     */
    public static DenseTransformerLayout gemma() {
        return builder()
                .biases(null, null, null)
                .qkNorm("attn_q_norm.weight", "attn_k_norm.weight")
                .neoxRope(true)
                .postNorms("post_attention_norm.weight", "post_ffw_norm.weight")
                .build();
    }

    /**
     * Phi-2 layout: LayerNorm weights/biases (bias resolved from the weight
     * name), parallel residuals with a shared attention-norm output, optional
     * Q/K/V and attention-output biases, sequential GELU FFN and output bias.
     */
    public static DenseTransformerLayout phi2() {
        return builder()
                .norms("attn_norm.weight", "attn_norm.weight")
                .ffnProjections(null, "ffn_up.weight", "ffn_down.weight")
                .outputWeight("output.weight", "output.bias")
                .neoxRope(true)
                .fusedAttentionQkv("attn_qkv.weight")
                .build();
    }

    /**
     * Phi-3 layout: canonical RMSNorm / projection names with optional fused
     * {@code attn_qkv.weight}, optional biases, and the single 2*nff
     * {@code ffn_up.weight} SwiGLU projection (no separate gate tensor).
     */
    public static DenseTransformerLayout phi3() {
        return builder()
                .ffnProjections(null, "ffn_up.weight", "ffn_down.weight")
                .outputWeight("output.weight", "output.bias")
                .neoxRope(true)
                .fusedAttentionQkv("attn_qkv.weight")
                .build();
    }

    /**
     * NVIDIA Nemotron dense layout: LayerNorm affine weights and biases
     * (derived from each weight name), canonical projections with optional
     * biases, and sequential ReLU-squared {@code ffn_up}/{@code ffn_down}.
     */
    public static DenseTransformerLayout nemotron() {
        return builder()
                .ffnProjections(null, "ffn_up.weight", "ffn_down.weight")
                .neoxRope(true)
                .build();
    }

    /**
     * MiMo2 layout: canonical RMSNorm/attention/FFN tensor names, optional
     * fused {@code attn_qkv.weight} and optional attention sinks. Per-layer KV
     * head counts, SWA schedule, value scale and MoE routing are declared in
     * {@link DenseTransformerSpec}.
     */
    public static DenseTransformerLayout mimo2() {
        return builder()
                .neoxRope(true)
                .fusedAttentionQkv("attn_qkv.weight")
                .build();
    }

    /**
     * NVIDIA Nemotron-H layout: canonical attn_qkv/attn_qkv biases or split
     * q/k/v tensors, attn_output, dense ffn_up/ffn_down (ReLU²), attn_norm on
     * every block, and MoE tensors ({@code ffn_gate_inp}, expert tensors,
     * latent projections and shared expert) addressed by the shared MoE path.
     */
    public static DenseTransformerLayout nemotronH() {
        return builder()
                .ffnProjections(null, "ffn_up.weight", "ffn_down.weight")
                .neoxRope(true)
                .fusedAttentionQkv("attn_qkv.weight")
                .build();
    }

    /** DeepSeek V1 dense/MoE layout: canonical projections with optional QKV/attn-output biases. */
    public static DenseTransformerLayout deepSeekV1() {
        return llama();
    }

    /** Generic standard layout; adapters with non-standard names override this. */
    public static DenseTransformerLayout standard() {
        return llama();
    }

    public String layerPrefix(int block) {
        return String.format(layerPrefixPattern, block);
    }

    public String attentionNorm(int block) {
        return layerPrefix(block) + attentionNormSuffix;
    }

    public String ffnNorm(int block) {
        return layerPrefix(block) + ffnNormSuffix;
    }

    public String attentionQ(int block) {
        return attentionQSuffix == null ? null : layerPrefix(block) + attentionQSuffix;
    }

    public String attentionK(int block) {
        return attentionKSuffix == null ? null : layerPrefix(block) + attentionKSuffix;
    }

    public String attentionV(int block) {
        return attentionVSuffix == null ? null : layerPrefix(block) + attentionVSuffix;
    }

    public String attentionOutput(int block) {
        return layerPrefix(block) + attentionOutputSuffix;
    }

    public String ffnGate(int block) {
        return ffnGateSuffix == null ? null : layerPrefix(block) + ffnGateSuffix;
    }

    public String ffnUp(int block) {
        return layerPrefix(block) + ffnUpSuffix;
    }

    public String ffnDown(int block) {
        return layerPrefix(block) + ffnDownSuffix;
    }

    public String attentionQBias(int block) {
        return attentionQBiasSuffix == null ? null : layerPrefix(block) + attentionQBiasSuffix;
    }

    public String attentionKBias(int block) {
        return attentionKBiasSuffix == null ? null : layerPrefix(block) + attentionKBiasSuffix;
    }

    public String attentionVBias(int block) {
        return attentionVBiasSuffix == null ? null : layerPrefix(block) + attentionVBiasSuffix;
    }

    public String attentionQNorm(int block) {
        return attentionQNormSuffix == null ? null : layerPrefix(block) + attentionQNormSuffix;
    }

    public String attentionKNorm(int block) {
        return attentionKNormSuffix == null ? null : layerPrefix(block) + attentionKNormSuffix;
    }

    public String attentionPostNorm(int block) {
        return attentionPostNormSuffix == null ? null : layerPrefix(block) + attentionPostNormSuffix;
    }

    public String ffnPostNorm(int block) {
        return ffnPostNormSuffix == null ? null : layerPrefix(block) + ffnPostNormSuffix;
    }

    public String fusedAttentionQkv(int block) {
        return fusedAttentionQkvSuffix == null ? null : layerPrefix(block) + fusedAttentionQkvSuffix;
    }

    /** Post-attention normalization tensor name, or null when absent. */
    public String attentionPostNorm() {
        return attentionPostNormSuffix;
    }

    /** Post-FFN normalization tensor name, or null when absent. */
    public String ffnPostNorm() {
        return ffnPostNormSuffix;
    }

    /** Fused QKV projection suffix, or null when split Q/K/V tensors are used. */
    public String fusedAttentionQkv() {
        return fusedAttentionQkvSuffix;
    }

    /** Optional final output projection bias tensor name, or {@code null}. */
    public String outputBias() {
        return outputBiasSuffix;
    }

    /** Whether this layout declares a separate FFN gate tensor. */
    public boolean hasFfnGate() {
        return ffnGateSuffix != null;
    }

    /** Whether this layout declares separate Q/K/V attention projections. */
    public boolean hasSeparateAttentionQkv() {
        return attentionQSuffix != null && attentionKSuffix != null
                && attentionVSuffix != null && fusedAttentionQkvSuffix == null;
    }

    /** All required per-block projection tensor names in canonical preparation order.
     *  Entries are {@code null} when a layout uses fused or optional projections. */
    public List<String> projectionTensors(int block) {
        return java.util.Arrays.asList(
                attentionQSuffix == null ? null : attentionQ(block),
                attentionKSuffix == null ? null : attentionK(block),
                attentionVSuffix == null ? null : attentionV(block),
                attentionOutput(block),
                ffnGateSuffix == null ? null : ffnGate(block),
                ffnUp(block),
                ffnDown(block));
    }
}
