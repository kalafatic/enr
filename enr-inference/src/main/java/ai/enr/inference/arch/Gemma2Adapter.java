package ai.enr.inference.arch;

import ai.enr.loader.api.Architecture;
import java.util.Set;

/**
 * Adapter for {@code gemma2}: GeGLU FFN, scaled embeddings, post-attention and
 * post-FFN RMSNorm before residual add, alternating sliding-window/global
 * attention, attention-logit softcap and final-logit softcap. Norm weights in
 * GGUF are converter-folded (+1), so they act as direct multipliers.
 */
public final class Gemma2Adapter extends AbstractStandardTransformerAdapter {

    @Override
    public String id() {
        return "gemma2";
    }

    @Override
    public boolean recognizes(String family) {
        return "gemma2".equals(family);
    }

    @Override
    public DenseTransformerLayout denseTransformerLayout() {
        return DenseTransformerLayout.gemma();
    }

    @Override
    protected DenseTransformerSpec buildSpec(Architecture arch) {
        return spec(arch);
    }

    static DenseTransformerSpec spec(Architecture arch) {
        float embeddingScale = arch == null ? 1.0f : (float) Math.sqrt(Math.max(0, arch.dModel()));
        int blocks = arch == null ? 0 : arch.numBlocks();
        int dModel = arch == null ? 0 : arch.dModel();
        int heads = arch == null ? 0 : arch.numHeads();
        int headDim = arch == null ? 0 : arch.keyLength();
        int window = arch != null && arch.slidingWindow() > 0 ? arch.slidingWindow() : 4096;
        int pattern = arch != null && arch.slidingWindowPattern() > 0 ? arch.slidingWindowPattern() : 2;
        boolean[] layers = arch == null ? new boolean[0] : arch.slidingWindowLayers();
        float paddingTheta = arch == null ? 0.0f : arch.slidingWindowRopeTheta();
        float attentionScale = gemmaAttentionScale(blocks, dModel, heads, headDim, 46);
        float attnCap = arch != null && arch.attentionLogitSoftcap() > 0f ? arch.attentionLogitSoftcap() : 50.0f;
        float finalCap = arch != null && arch.finalLogitSoftcap() > 0f ? arch.finalLogitSoftcap() : 30.0f;
        return DenseTransformerSpec.builder()
                .activation(DenseTransformerSpec.Activation.GEGLU)
                .ffnKind(DenseTransformerSpec.FfnKind.PARALLEL_GATED)
                .embeddingScale(embeddingScale)
                .attentionScale(attentionScale)
                .attentionLogitSoftcap(attnCap)
                .finalLogitSoftcap(finalCap)
                .slidingWindow(window, pattern, paddingTheta, layers)
                .build();
    }

    @Override
    public SupportStatus supportStatus() {
        return SupportStatus.VERIFIED;
    }

    /** llama.cpp Gemma2/Gemma3 27B uses 1/sqrt(dModel/heads); other sizes 1/sqrt(headDim). */
    static float gemmaAttentionScale(int blocks, int dModel, int heads, int headDim, int largeBlocks) {
        if (blocks == largeBlocks && dModel > 0 && heads > 0) {
            return (float) (1.0 / Math.sqrt((double) dModel / heads));
        }
        return 0.0f; // executor default 1/sqrt(headDim)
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
        required.add(ArchitectureDescriptor.Capability.SLIDING_WINDOW);
        required.add(ArchitectureDescriptor.Capability.ATTENTION_LOGIT_SOFTCAP);
        required.add(ArchitectureDescriptor.Capability.FINAL_LOGIT_SOFTCAP);
    }
}
