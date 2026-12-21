package ai.enr.inference.arch;

import java.util.Set;

/**
 * Adapter for {@code phi3}: RMSNorm, optional fused QKV projection
 * ({@code attn_qkv}), a single 2*nff {@code ffn_up} SwiGLU projection, optional
 * biases and partial RoPE. (Phi-3 SWA is disabled upstream and ignored.)
 */
public class Phi3Adapter extends AbstractStandardTransformerAdapter {

    @Override
    public String id() {
        return "phi3";
    }

    @Override
    public boolean recognizes(String family) {
        return "phi3".equals(family);
    }

    @Override
    public DenseTransformerLayout denseTransformerLayout() {
        return DenseTransformerLayout.phi3();
    }

    @Override
    protected DenseTransformerSpec buildSpec(ai.enr.loader.api.Architecture arch) {
        return DenseTransformerSpec.builder()
                .ffnKind(DenseTransformerSpec.FfnKind.SEQUENTIAL_FUSED_GATE_UP)
                .build();
    }

    @Override
    public SupportStatus supportStatus() {
        return SupportStatus.VERIFIED;
    }

    @Override
    protected ArchitectureDescriptor.MlpKind mlpKind(GgufModelView view, int layer) {
        return ArchitectureDescriptor.MlpKind.DENSE_SWIGLU_FUSED;
    }

    @Override
    protected void addRequiredCapabilities(Set<ArchitectureDescriptor.Capability> required,
                                           GgufModelView view) {
        if (view.hasTensor(denseTransformerLayout().fusedAttentionQkv(0))) {
            required.add(ArchitectureDescriptor.Capability.FUSED_QKV);
        }
    }
}
