package ai.enr.inference.arch;

import java.util.Set;

/**
 * Adapter for {@code phi2}: LayerNorm with affine bias, parallel residual FFN
 * that reuses the attention pre-norm output, sequential GELU FFN (no gate),
 * optional attention/output biases and partial RoPE.
 */
public final class Phi2Adapter extends AbstractStandardTransformerAdapter {

    @Override
    public String id() {
        return "phi2";
    }

    @Override
    public boolean recognizes(String family) {
        return "phi2".equals(family);
    }

    @Override
    public DenseTransformerLayout denseTransformerLayout() {
        return DenseTransformerLayout.phi2();
    }

    @Override
    protected DenseTransformerSpec buildSpec(ai.enr.loader.api.Architecture arch) {
        return DenseTransformerSpec.builder()
                .normKind(DenseTransformerSpec.NormKind.LAYER_NORM)
                .activation(DenseTransformerSpec.Activation.GELU)
                .ffnKind(DenseTransformerSpec.FfnKind.SEQUENTIAL_UP_DOWN)
                .residualMode(DenseTransformerSpec.ResidualMode.PARALLEL_SHARED_NORM)
                .build();
    }

    @Override
    public SupportStatus supportStatus() {
        return SupportStatus.VERIFIED;
    }

    @Override
    protected ArchitectureDescriptor.NormVariant normVariant(GgufModelView view) {
        return ArchitectureDescriptor.NormVariant.LAYER_NORM;
    }

    @Override
    protected ArchitectureDescriptor.MlpKind mlpKind(GgufModelView view, int layer) {
        return ArchitectureDescriptor.MlpKind.DENSE_GELU;
    }

    @Override
    protected void addRequiredCapabilities(Set<ArchitectureDescriptor.Capability> required,
                                           GgufModelView view) {
        required.add(ArchitectureDescriptor.Capability.PARALLEL_RESIDUAL_FFN);
        DenseTransformerLayout layout = denseTransformerLayout();
        if (view.hasTensor(layout.attentionQBias(0))
                || view.hasTensor(layout.fusedAttentionQkv(0))) {
            required.add(ArchitectureDescriptor.Capability.ATTENTION_BIAS);
        }
    }
}
