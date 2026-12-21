package ai.enr.inference.arch;

import ai.enr.inference.arch.ArchitectureDescriptor.Capability;
import java.util.Set;

/**
 * Dedicated adapter for the {@code qwen3} GGUF family. Qwen3 uses the shared
 * standard dense-decoder topology (inherited from
 * {@link AbstractStandardTransformerAdapter}) with its genuine architectural
 * differences declared here: per-head RMSNorm on projected Q/K
 * ({@code attn_q_norm}/{@code attn_k_norm}) before NEOX half-split RoPE, no
 * attention or output biases, and an explicit untied {@code output.weight}
 * projection. Keeping these differences in this adapter prevents changes from
 * leaking into {@link Qwen2Adapter} or {@link Llama3Adapter}.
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
    public SupportStatus supportStatus() {
        return SupportStatus.VERIFIED;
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
