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
                // Qwen4 shared hybrid executor: hyper-connections and per-layer
                // embeddings are wired. ATTENTION_INDEXER is served by the exact
                // dense gated-attention fallback for sequences up to the model's
                // indexer top-k; Qwen4Transformer rejects longer sequences
                // explicitly instead of silently approximating the indexer.
                Capability.HYPER_CONNECTION,
                Capability.PER_LAYER_EMBEDDINGS,
                Capability.ATTENTION_INDEXER,
                // Shared standard dense executor: optional QKV biases, Qwen3
                // per-head Q/K RMSNorm before RoPE, and untied output projection.
                Capability.ATTENTION_BIAS,
                Capability.QK_NORM,
                Capability.UNTIED_OUTPUT);
        Set<Capability> primitives = EnumSet.noneOf(Capability.class);
        return new RuntimeCapabilities(executable, primitives);
    }
}
