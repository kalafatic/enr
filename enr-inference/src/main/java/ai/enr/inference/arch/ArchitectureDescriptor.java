package ai.enr.inference.arch;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;

/**
 * The unified architecture descriptor: a complete, execution-agnostic description
 * of a model produced by an {@link ArchitectureAdapter}. This separates
 * <em>recognition</em> (what the model is) from <em>execution readiness</em> (what
 * the runtime can currently run — see {@link ExecutionPlanner}).
 */
public record ArchitectureDescriptor(
        String family,
        int vocabSize,
        int dModel,
        int numHeads,
        int numKvHeads,
        int headDim,
        int numBlocks,
        int dff,
        int maxSeqLen,
        float normEps,
        boolean tieEmbeddings,
        NormVariant normVariant,
        RopeSpec rope,
        List<TokenMixerKind> layerMixers,
        List<MlpKind> layerMlps,
        SsmSpec ssm,
        MoeSpec moe,
        HyperConnectionSpec hyperConnection,
        MlaSpec mla,
        Set<Capability> requiredCapabilities) {

    /** How a decoder layer mixes tokens. */
    public enum TokenMixerKind {
        FULL_ATTENTION,
        LINEAR_ATTENTION_DELTANET,
        LINEAR_ATTENTION_MAMBA2,
        MLP_ONLY
    }

    /** How a decoder layer computes its feed-forward block. */
    public enum MlpKind {
        DENSE_SWIGLU,
        /** Parallel GeGLU FFN (Gemma 1/2/3). */
        DENSE_GEGLU,
        /** Sequential GELU FFN (Phi-2). */
        DENSE_GELU,
        /** Sequential ReLU-squared FFN (Nemotron / Nemotron-H). */
        DENSE_RELU_SQUARED,
        /** Fused 2*nff SwiGLU projection FFN (Phi-3). */
        DENSE_SWIGLU_FUSED,
        MOE_TOPK
    }

    public enum NormVariant {
        /** {@code x * rsqrt(mean(x^2)+eps) * weight} (Llama/Mistral/Qwen2/Qwen3). */
        RMS_NORM,
        /** {@code (x-mean) * rsqrt(var+eps) * weight + bias} (Phi-2 / Nemotron). */
        LAYER_NORM,
        /** {@code x * rsqrt(mean(x^2)+eps) * (1 + weight)} (Qwen3.5 / Qwen4). */
        RMS_NORM_ONE_CENTERED
    }

    public enum RopeType {
        NONE,
        PARTIAL,
        MROPE
    }

    /** An execution primitive the runtime must provide to run this model. */
    public enum Capability {
        ATTENTION_GQA,
        GATED_ATTENTION,
        DELTANET,
        DENSE_SWIGLU,
        MOE_TOPK,
        HYPER_CONNECTION,
        PER_LAYER_EMBEDDINGS,
        ATTENTION_INDEXER,
        MTP,
        PARTIAL_ROPE,
        MROPE,
        RMS_NORM_ONE_CENTERED,
        CONV1D,
        MLA,
        /** Legacy DeepSeek V2 GGUF layout with a combined {@code attn_kv_b} tensor. */
        MLA_LEGACY_KV_B,
        /** Optional per-layer Q/K/V attention projection biases (Qwen2). */
        ATTENTION_BIAS,
        /** Per-head RMSNorm on projected Q/K before RoPE (Qwen3). */
        QK_NORM,
        /** Explicit output projection matrix distinct from token embeddings. */
        UNTIED_OUTPUT,
        /** NEOX half-split rotary pairing (Qwen2/Qwen3) instead of consecutive pairs. */
        NEOX_ROPE,
        /** LayerNorm + affine weight/bias pre-norm (Phi-2 / Nemotron). */
        LAYER_NORM,
        /** GeGLU activation FFN (Gemma gemma/gemma2/gemma3). */
        GEGLU_FFN,
        /** Sequential single-projection GELU FFN (Phi-2). */
        GELU_SEQUENTIAL_FFN,
        /** Fused 2*nff SwiGLU single projection FFN (Phi-3). */
        SWIGLU_FUSED_FFN,
        /** Sequential ReLU-squared FFN (Nemotron). */
        RELU_SQUARED_FFN,
        /** Parallel residual FFN sharing the attention pre-norm output (Phi-2). */
        PARALLEL_RESIDUAL_FFN,
        /** Post-attention and post-FFN RMSNorm before residual add (Gemma2/3). */
        POST_NORM,
        /** Sliding-window attention mask (Gemma2/3, MiMo2). */
        SLIDING_WINDOW,
        /** Attention-logit tanh soft-capping (Gemma2). */
        ATTENTION_LOGIT_SOFTCAP,
        /** Final-output-logit tanh soft-capping (Gemma2/3). */
        FINAL_LOGIT_SOFTCAP,
        /** Per-head attention sink logits (MiMo2). */
        ATTENTION_SINKS,
        /** Attention output value scaling (MiMo2). */
        ATTENTION_VALUE_SCALE,
        /** Fused QKV projection tensor (Phi-3 / MiMo2). */
        FUSED_QKV,
        /** Scaling of the token embeddings before layer 0 (Gemma). */
        EMBEDDING_SCALE,
        /** Sigmoid-gated MoE routing (MiMo2 / Nemotron-H). */
        SIGMOID_MOE,
        /** Mamba-2 selective state-space mixer (Nemotron-H). */
        MAMBA2_SSM
    }

    /**
     * DeepSeek Multi-head Latent Attention (V2/V3/R1): low-rank Q (0 = direct),
     * compressed latent KV rank, and the decoupled qk_nope / qk_rope / v head dims.
     */
    public record MlaSpec(int qLoraRank, int kvLoraRank, int nopeHeadDim, int ropeHeadDim, int vHeadDim) {
    }

    public record RopeSpec(RopeType type, int dim, float theta, float freqScale, List<Integer> mropeSections) {
    }

    /** Gated DeltaNet configuration (Qwen3.5 / Qwen4 linear-attention layers). */
    public record SsmSpec(int convKernel, int stateSize, int groupCount, int innerSize, int timeStepRank) {
    }

    /** Mixture-of-Experts configuration. */
    public record MoeSpec(int expertCount, int expertsPerToken, int expertFfnLength, int sharedExpertFfnLength) {
    }

    /** Hyper-connection configuration. */
    public record HyperConnectionSpec(int count, int lowRank) {
    }

    /**
     * Shared GGUF MoE descriptor mapping: counts/width from the common expert
     * metadata keys, with optional shared-expert width as
     * {@code expert_shared_count * expert_feed_forward_length}.
     */
    public static MoeSpec moeSpec(GgufModelView view, boolean includeShared) {
        int expertFfn = view.fieldInt("expert_feed_forward_length", 0);
        int shared = includeShared
                ? view.fieldInt("expert_shared_count", 0) * expertFfn : 0;
        return moeSpec(view, shared);
    }

    /** MoE descriptor with an explicit shared-expert FFN width. */
    public static MoeSpec moeSpec(GgufModelView view, int sharedFfn) {
        int experts = view.fieldInt("expert_count", 0);
        if (experts <= 0) {
            return null;
        }
        return new MoeSpec(experts, view.fieldInt("expert_used_count", 0),
                view.fieldInt("expert_feed_forward_length", 0), sharedFfn);
    }

    public boolean hasSsm() {
        return ssm != null;
    }

    public boolean hasMoe() {
        return moe != null;
    }

    public boolean hasAttention() {
        return layerMixers.stream().anyMatch(k -> k == TokenMixerKind.FULL_ATTENTION);
    }

    public boolean isHybrid() {
        return hasSsm() && hasAttention();
    }

    /**
     * Builds a hybrid layer schedule from a full-attention interval (every
     * {@code fullAttentionInterval}-th layer is full attention, the rest Gated
     * DeltaNet) — the schedule used by Qwen3.5 / Qwen4, matching their HF
     * {@code layer_types}. Shared by the hybrid adapters.
     */
    public static List<TokenMixerKind> hybridMixers(int blocks, long fullAttentionInterval) {
        List<TokenMixerKind> mixers = new ArrayList<>();
        for (int i = 0; i < blocks; i++) {
            boolean full = fullAttentionInterval > 0 && (i + 1) % fullAttentionInterval == 0;
            mixers.add(full ? TokenMixerKind.FULL_ATTENTION : TokenMixerKind.LINEAR_ATTENTION_DELTANET);
        }
        return mixers;
    }
}
