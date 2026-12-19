package ai.enr.inference.arch;

import ai.enr.inference.arch.ArchitectureDescriptor.Capability;
import java.util.Set;

/**
 * Dedicated adapter for the {@code qwen3} GGUF family. Qwen3 currently shares the
 * standard dense-decoder topology (inherited from
 * {@link AbstractStandardTransformerAdapter}) with Llama/Qwen2, but a future
 * change (attention bias, positional semantics, normalization, tensor layout, or
 * a distinct attention variant) belongs here and must not modify
 * {@link Qwen2Adapter} or {@link Llama3Adapter}.
 */
public final class Qwen3Adapter extends AbstractStandardTransformerAdapter {

    @Override
    public String id() {
        return "qwen3";
    }

    @Override
    public boolean recognizes(String family) {
        return "qwen3".equals(family);
    }

    @Override
    public DenseTransformerLayout denseTransformerLayout() {
        return DenseTransformerLayout.qwen3();
    }

    @Override
    protected void addRequiredCapabilities(Set<Capability> required, GgufModelView view) {
        required.add(Capability.QK_NORM);
    }
}
