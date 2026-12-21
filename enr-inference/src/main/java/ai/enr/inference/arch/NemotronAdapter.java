package ai.enr.inference.arch;

/**
 * Adapter for NVIDIA Nemotron dense models ({@code nemotron}): LayerNorm with
 * affine weight/bias (converter folds +1), sequential ReLU-squared FFN,
 * canonical dense projections with optional biases and partial RoPE.
 */
public final class NemotronAdapter extends AbstractStandardTransformerAdapter {

    @Override
    public String id() {
        return "nemotron";
    }

    @Override
    public boolean recognizes(String family) {
        return "nemotron".equals(family);
    }

    @Override
    public DenseTransformerLayout denseTransformerLayout() {
        return DenseTransformerLayout.nemotron();
    }

    @Override
    protected DenseTransformerSpec buildSpec(ai.enr.loader.api.Architecture arch) {
        return DenseTransformerSpec.builder()
                .normKind(DenseTransformerSpec.NormKind.LAYER_NORM)
                .activation(DenseTransformerSpec.Activation.RELU_SQUARED)
                .ffnKind(DenseTransformerSpec.FfnKind.SEQUENTIAL_UP_DOWN)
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
        return ArchitectureDescriptor.MlpKind.DENSE_RELU_SQUARED;
    }
}
