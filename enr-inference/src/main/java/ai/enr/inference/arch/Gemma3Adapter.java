package ai.enr.inference.arch;

import ai.enr.loader.api.Architecture;
import java.util.Set;

/**
 * Adapter for {@code gemma3}: Q/K per-head RMSNorm before RoPE, post-attention
 * and post-FFN RMSNorm, scaled embeddings, GeGLU FFN, optional sliding-window
 * attention with a default 6-layer period, optional final-logit softcap, and
 * tied/untied output projection.
 */
public final class Gemma3Adapter extends AbstractStandardTransformerAdapter {

    @Override
    public String id() {
        return "gemma3";
    }

    @Override
    public boolean recognizes(String family) {
        return "gemma3".equals(family);
    }

    @Override
    public DenseTransformerLayout denseTransformerLayout() {
        return DenseTransformerLayout.gemma();
    }

    @Override
    protected DenseTransformerSpec buildSpec(Architecture arch) {
        return spec(arch);
    }

    private static DenseTransformerSpec spec(Architecture arch) {
        float embeddingScale = arch == null ? 1.0f : (float) Math.sqrt(Math.max(0, arch.dModel()));
        int blocks = arch == null ? 0 : arch.numBlocks();
        int dModel = arch == null ? 0 : arch.dModel();
        int heads = arch == null ? 0 : arch.numHeads();
        int headDim = arch == null ? 0 : arch.keyLength();
        int window = arch == null ? 0 : arch.slidingWindow();
        boolean[] layers = arch == null ? new boolean[0] : arch.slidingWindowLayers();
        int pattern = arch != null && arch.slidingWindowPattern() > 0
                ? arch.slidingWindowPattern()
                : (window > 0 && layers.length == 0 ? 6 : 0);
        // llama.cpp leaves rope_freq_base_train_swa at its 10000 default for
        // Gemma3 SWA layers unless metadata overrides it (Gemma2 instead copies
        // the global base explicitly).
        float paddingTheta = arch == null ? 0.0f
                : arch.slidingWindowRopeTheta() > 0f ? arch.slidingWindowRopeTheta()
                : (arch.slidingWindow() > 0 ? 10000.0f : 0.0f);
        float attentionScale = Gemma2Adapter.gemmaAttentionScale(blocks, dModel, heads, headDim, 62);
        float finalCap = arch == null ? 0.0f : arch.finalLogitSoftcap();
        return DenseTransformerSpec.builder()
                .activation(DenseTransformerSpec.Activation.GEGLU)
                .ffnKind(DenseTransformerSpec.FfnKind.PARALLEL_GATED)
                .embeddingScale(embeddingScale)
                .attentionScale(attentionScale)
                .finalLogitSoftcap(finalCap)
                .slidingWindow(window, pattern, paddingTheta, layers)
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
    protected void addRequiredCapabilities(Set<ArchitectureDescriptor.Capability> required,
                                           GgufModelView view) {
        required.add(ArchitectureDescriptor.Capability.EMBEDDING_SCALE);
        required.add(ArchitectureDescriptor.Capability.POST_NORM);
        required.add(ArchitectureDescriptor.Capability.QK_NORM);
        if (view.fieldInt("attention.sliding_window", 0) > 0) {
            required.add(ArchitectureDescriptor.Capability.SLIDING_WINDOW);
        }
        if (view.fieldDouble("final_logit_softcapping", 0.0) > 0.0) {
            required.add(ArchitectureDescriptor.Capability.FINAL_LOGIT_SOFTCAP);
        }
    }
}
