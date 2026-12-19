package ai.enr.inference.arch;

import java.util.List;

/**
 * Immutable tensor-mapping contract for a standard dense decoder transformer
 * (full GQA attention + dense SwiGLU MLP + weight-scaled RMSNorm). The shared
 * executor consumes this contract instead of hard-coding tensor names, so an
 * architecture adapter declares only its genuine metadata/tensor differences.
 *
 * <p>Llama 3.2 is the reference implementation of this contract. Qwen2, Qwen3
 * and other standard dense adapters reuse {@link #llama()} unchanged unless
 * their GGUF tensor names or optional tensors genuinely differ.</p>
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
        String outputBiasSuffix) {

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
                "output.weight", null);
    }

    /** Canonical GGUF tensor layout shared by Llama and the standard dense executor. */
    public static DenseTransformerLayout llama() {
        return new DenseTransformerLayout(
                "blk.%d.",
                "token_embd.weight",
                "output_norm.weight",
                "attn_norm.weight",
                "ffn_norm.weight",
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
                "attn_q.bias",
                "attn_k.bias",
                "attn_v.bias",
                null,
                null,
                "output.weight",
                null);
    }

    /**
     * Qwen2 dense layout: canonical tensor names plus optional per-layer
     * attention Q/K/V biases and an optional final output projection bias.
     */
    public static DenseTransformerLayout qwen2() {
        return new DenseTransformerLayout(
                "blk.%d.",
                "token_embd.weight",
                "output_norm.weight",
                "attn_norm.weight",
                "ffn_norm.weight",
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
                "attn_q.bias",
                "attn_k.bias",
                "attn_v.bias",
                null,
                null,
                "output.weight",
                "output.bias");
    }

    /**
     * Qwen3 dense layout: no attention biases; per-head RMSNorm applied to Q
     * and K after projection and before RoPE; optional explicit output weight
     * (fallback tied token embedding is handled by the executor).
     */
    public static DenseTransformerLayout qwen3() {
        return new DenseTransformerLayout(
                "blk.%d.",
                "token_embd.weight",
                "output_norm.weight",
                "attn_norm.weight",
                "ffn_norm.weight",
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
                null,
                null,
                null,
                "attn_q_norm.weight",
                "attn_k_norm.weight",
                "output.weight",
                null);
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
        return layerPrefix(block) + attentionQSuffix;
    }

    public String attentionK(int block) {
        return layerPrefix(block) + attentionKSuffix;
    }

    public String attentionV(int block) {
        return layerPrefix(block) + attentionVSuffix;
    }

    public String attentionOutput(int block) {
        return layerPrefix(block) + attentionOutputSuffix;
    }

    public String ffnGate(int block) {
        return layerPrefix(block) + ffnGateSuffix;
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

    /** Optional final output projection bias tensor name, or {@code null}. */
    public String outputBias() {
        return outputBiasSuffix;
    }

    /** All required per-block projection tensor names in canonical preparation order. */
    public List<String> projectionTensors(int block) {
        return List.of(attentionQ(block), attentionK(block), attentionV(block),
                attentionOutput(block), ffnGate(block), ffnUp(block), ffnDown(block));
    }
}
