package ai.enr.inference.arch;

import ai.enr.inference.arch.ArchitectureDescriptor.Capability;
import java.util.Set;

/**
 * Dedicated adapter for the {@code qwen2} GGUF family. Qwen2 currently shares the
 * standard dense-decoder topology (inherited from
 * {@link AbstractStandardTransformerAdapter}) with Llama/Qwen3, but a future
 * change (attention bias, positional semantics, normalization, tensor layout)
 * belongs here and must not modify {@link Qwen3Adapter} or {@link Llama3Adapter}.
 */
public final class Qwen2Adapter extends AbstractStandardTransformerAdapter {

    @Override
    public String id() {
        return "qwen2";
    }

    @Override
    public boolean recognizes(String family) {
        return "qwen2".equals(family);
    }

    @Override
    public DenseTransformerLayout denseTransformerLayout() {
        return DenseTransformerLayout.qwen2();
    }

    @Override
    protected void addRequiredCapabilities(Set<Capability> required, GgufModelView view) {
        required.add(Capability.ATTENTION_BIAS);
    }
}
