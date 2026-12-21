package ai.enr.inference.arch;

/**
 * Dedicated adapter for the {@code llama} GGUF family (Llama 2 / 3 / 3.1 / 3.2).
 *
 * <p>Llama 3 is the first fully verified reference architecture for the ENR
 * runtime. Keeping a dedicated adapter guarantees that a future change to Qwen2,
 * Qwen3 or any other family cannot silently alter Llama execution semantics, and
 * vice versa. The shared standard dense-decoder topology parsing is inherited
 * from {@link AbstractStandardTransformerAdapter}.</p>
 */
public final class Llama3Adapter extends AbstractStandardTransformerAdapter {

    @Override
    public String id() {
        return "llama3";
    }

    @Override
    public boolean recognizes(String family) {
        return "llama".equals(family);
    }

    @Override
    public SupportStatus supportStatus() {
        return SupportStatus.VERIFIED;
    }

    /** Canonical reference tensor layout for the standard dense decoder executor. */
    @Override
    public DenseTransformerLayout denseTransformerLayout() {
        return DenseTransformerLayout.llama();
    }
}
