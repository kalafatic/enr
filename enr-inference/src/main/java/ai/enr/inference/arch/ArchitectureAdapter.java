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

    /** Stable adapter id (e.g. {@code "qwen35"}). */
    String id();

    /** Whether this adapter handles the given GGUF {@code general.architecture} family. */
    boolean recognizes(String family);

    /** Parses the model metadata into the unified descriptor. */
    ArchitectureDescriptor describe(GgufModelView view);
}
