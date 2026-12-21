package ai.enr.inference.arch;

import ai.enr.loader.api.Architecture;

/**
 * Adapter for the original {@code gemma} dense decoder (Gemma 1): RMSNorm with
 * converter-folded weights, scaled token embeddings, GeGLU parallel FFN and tied
 * output projection. Uses the shared standard dense executor extensions.
 */
public final class GemmaAdapter extends AbstractStandardTransformerAdapter {

    @Override
    public String id() {
        return "gemma";
    }

    @Override
    public boolean recognizes(String family) {
        return "gemma".equals(family);
    }

    @Override
    public DenseTransformerLayout denseTransformerLayout() {
        return DenseTransformerLayout.gemma();
    }

    @Override
    protected DenseTransformerSpec buildSpec(Architecture arch) {
        float embeddingScale = arch == null
                ? 1.0f : (float) Math.sqrt(Math.max(0, arch.dModel()));
        return DenseTransformerSpec.builder()
                .activation(DenseTransformerSpec.Activation.GEGLU)
                .ffnKind(DenseTransformerSpec.FfnKind.PARALLEL_GATED)
                .embeddingScale(embeddingScale)
                .build();
    }

    @Override
    public SupportStatus supportStatus() {
        return SupportStatus.VERIFIED;
    }

    @Override
    protected ArchitectureDescriptor.MlpKind mlpKind(GgufModelView view, int layer) {
        return ArchitectureDescriptor.MlpKind.DENSE_GEGLU;
    }

    @Override
    protected void addRequiredCapabilities(java.util.Set<ArchitectureDescriptor.Capability> required,
                                           GgufModelView view) {
        required.add(ArchitectureDescriptor.Capability.EMBEDDING_SCALE);
    }
}
