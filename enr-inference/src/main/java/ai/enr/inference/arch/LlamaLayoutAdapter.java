package ai.enr.inference.arch;

/**
 * Adapter for the remaining classic "llama-layout" transformer families that
 * ENR executes with the standard dense-decoder math: mistral, stablelm, yi,
 * internlm2. The {@code llama}, {@code qwen2} and {@code qwen3} families each
 * have their own dedicated adapter ({@link Llama3Adapter}, {@link Qwen2Adapter},
 * {@link Qwen3Adapter}) so a future change to one architecture cannot silently
 * alter another. The shared standard dense-decoder topology parsing is inherited
 * from {@link AbstractStandardTransformerAdapter}.
 */
public final class LlamaLayoutAdapter extends AbstractStandardTransformerAdapter {

    @Override
    public String id() {
        return "llama-layout";
    }

    @Override
    public boolean recognizes(String family) {
        return switch (family) {
            case "mistral", "stablelm", "yi", "internlm2" -> true;
            default -> false;
        };
    }

    @Override
    public SupportStatus supportStatus() {
        return SupportStatus.PARTIAL;
    }
}
