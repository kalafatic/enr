package ai.enr.inference.arch;

/**
 * Architecture adapter: the single extension point for a model family. An adapter
 * recognizes its GGUF family and produces the unified {@link ArchitectureDescriptor}.
 *
 * <p>Adapters describe <em>what</em> a model is (tensor topology, layer schedule,
 * normalization/attention/SSM/MoE configuration, capability requirements). They do
 * not own the inference engine, memory management, CUDA, caches, generation or
 * streaming — those live in the shared core.</p>
 */
public interface ArchitectureAdapter {

    /** Shared executor family selected for models described by this adapter. */
    enum ExecutorKind {
        /** Standard dense decoder transformer (device-resident fused CUDA when supported, otherwise per-op). */
        STANDARD,
        /** Hybrid Gated DeltaNet + gated-attention executor. */
        HYBRID,
        /** Qwen4 hybrid MoE/hyper-connection/PLE executor. */
        QWEN4,
        /** DeepSeek MLA + MoE executor. */
        DEEPSEEK
    }

    /** Stable adapter id (e.g. {@code "qwen35"}). */
    String id();

    /** Whether this adapter handles the given GGUF {@code general.architecture} family. */
    boolean recognizes(String family);

    /** Parses the model metadata into the unified descriptor. */
    ArchitectureDescriptor describe(GgufModelView view);

    /**
     * Selects the shared executor family required by this architecture adapter.
     * Adapters describe requirements; {@code ArchitectureExecutors} maps the kind
     * to the single shared inference runtime. Unknown/new adapters default to the
     * standard decoder path only when their descriptor actually requires just the
     * standard capabilities.
     */
    default ExecutorKind executorKind() {
        return ExecutorKind.STANDARD;
    }

    /**
     * Tensor-mapping contract used by the shared standard dense executor.
     * Adapters that use the standard explicit execution plan return their
     * layout here; non-standard executors return {@code null} and own their
     * own tensor mapping inside that executor.
     */
    default DenseTransformerLayout denseTransformerLayout() {
        return executorKind() == ExecutorKind.STANDARD ? DenseTransformerLayout.standard() : null;
    }
}
