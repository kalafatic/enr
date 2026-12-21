package ai.enr.inference.arch;

import ai.enr.inference.arch.ArchitectureDescriptor.Capability;
import java.util.EnumSet;
import java.util.Set;

/**
 * What the shared execution engine can currently execute, separated from what is
 * merely recognition. {@code executable} = the engine runs it end-to-end;
 * {@code primitivesImplemented} = the math exists (verified) but is not yet wired
 * into a layer executor.
 */
public record RuntimeCapabilities(Set<Capability> executable, Set<Capability> primitivesImplemented) {

    /**
     * The capabilities of the current ENR engine: the standard transformer path
     * plus the shared hybrid executor ({@code HybridTransformer}) for the
     * Qwen3.5/Qwen3-Next text path. M-RoPE support is text-only (all rotary axes
     * share the token position); the vision tower is not executed.
     */
    public static RuntimeCapabilities current() {
        Set<Capability> executable = EnumSet.of(
                Capability.ATTENTION_GQA,
                Capability.DENSE_SWIGLU,
                Capability.PARTIAL_ROPE,
                Capability.GATED_ATTENTION,
                Capability.DELTANET,
                Capability.CONV1D,
                Capability.MROPE,
                // Shared MLA executor (DeepSeek V2/V3/R1) and packed quantized MoE.
                // Both the split attn_k_b/attn_v_b and the legacy combined
                // attn_kv_b layouts are executed by the shared MLA executor.
                Capability.MLA,
                Capability.MLA_LEGACY_KV_B,
                Capability.MOE_TOPK,
                // Qwen4 shared hybrid executor: hyper-connections, per-layer
                // embeddings and the k-pool lightning-indexer sparse attention
                // (QsaIndexer) are wired, including the top-k budget + incomplete
                // tail selection beyond the model's indexer top_k.
                Capability.HYPER_CONNECTION,
                Capability.PER_LAYER_EMBEDDINGS,
                Capability.ATTENTION_INDEXER,
                // Shared standard dense executor: optional QKV biases, Qwen3
                // per-head Q/K RMSNorm before RoPE, and untied output projection.
                Capability.ATTENTION_BIAS,
                Capability.QK_NORM,
                Capability.UNTIED_OUTPUT,
                Capability.NEOX_ROPE,
                // Shared dense transformer extensions (Gemma/Phi/Nemotron/MiMo2).
                Capability.LAYER_NORM,
                Capability.GEGLU_FFN,
                Capability.GELU_SEQUENTIAL_FFN,
                Capability.SWIGLU_FUSED_FFN,
                Capability.RELU_SQUARED_FFN,
                Capability.PARALLEL_RESIDUAL_FFN,
                Capability.POST_NORM,
                Capability.SLIDING_WINDOW,
                Capability.ATTENTION_LOGIT_SOFTCAP,
                Capability.FINAL_LOGIT_SOFTCAP,
                Capability.FUSED_QKV,
                Capability.EMBEDDING_SCALE,
                Capability.ATTENTION_SINKS,
                Capability.ATTENTION_VALUE_SCALE,
                Capability.SIGMOID_MOE,
                Capability.MAMBA2_SSM);
        Set<Capability> primitives = EnumSet.noneOf(Capability.class);
        return new RuntimeCapabilities(executable, primitives);
    }
}
