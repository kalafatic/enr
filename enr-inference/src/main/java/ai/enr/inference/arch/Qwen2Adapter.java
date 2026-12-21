package ai.enr.inference.arch;

import ai.enr.inference.arch.ArchitectureDescriptor.Capability;
import java.util.Set;

/**
 * Dedicated adapter for the {@code qwen2} GGUF family. Qwen2 uses the shared
 * standard dense-decoder topology (inherited from
 * {@link AbstractStandardTransformerAdapter}) with its genuine architectural
 * differences declared here: optional per-layer attention Q/K/V biases, an
 * optional output projection bias, NEOX half-split RoPE, and an untied
 * {@code output.weight} projection. Keeping these differences in this adapter
 * prevents changes from leaking into {@link Qwen3Adapter} or
 * {@link Llama3Adapter}.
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
    public SupportStatus supportStatus() {
        return SupportStatus.VERIFIED;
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
