package ai.enr.inference.arch;

import ai.enr.inference.arch.ArchitectureDescriptor.Capability;
import ai.enr.inference.arch.ArchitectureDescriptor.MlpKind;
import ai.enr.inference.arch.ArchitectureDescriptor.MoeSpec;
import ai.enr.inference.arch.ArchitectureDescriptor.NormVariant;
import ai.enr.inference.arch.ArchitectureDescriptor.RopeSpec;
import ai.enr.inference.arch.ArchitectureDescriptor.RopeType;
import ai.enr.inference.arch.ArchitectureDescriptor.TokenMixerKind;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;

/**
 * Template-method base for adapters whose architecture is the standard dense
 * decoder transformer topology: full GQA attention + dense SwiGLU MLP +
 * weight-scaled RMSNorm + partial RoPE.
 *
 * <p>The shared descriptor parsing lives here once. Subclasses provide only the
 * architecture identity ({@link #id()}) and the GGUF families they recognize
 * ({@link #recognizes(String)}). A change to one subclass's identity or
 * metadata rules therefore cannot alter any sibling adapter's behaviour, while
 * the common topology parsing is not duplicated.</p>
 *
 * <p>Adapters that add genuinely different topology (hybrid DeltaNet, MoE,
 * MLA, hyper-connections, ...) do <em>not</em> extend this class; they implement
 * {@link ArchitectureAdapter} directly.</p>
 */
public abstract class AbstractStandardTransformerAdapter extends AbstractDenseTransformerAdapter {

    @Override
    public ArchitectureDescriptor describe(GgufModelView v) {
        String f = v.architecture();
        int dModel = v.embeddingLength();
        int heads = v.headCount();
        int kvHeads = v.fieldInt("attention.head_count_kv", heads);
        int blocks = v.blockCount();
        int dff = v.feedForwardLength();
        int context = v.contextLength(0);
        int headDim = v.keyLength(0);
        if (headDim <= 0) {
            headDim = v.valueLength(0);
        }
        if (headDim <= 0) {
            headDim = heads > 0 ? dModel / heads : 0;
        }
        int ropeDim = v.ropeDimensionCount(headDim);
        float eps = v.normEps(1e-5f);
        float theta = v.ropeTheta(10000.0f);
        int vocab = v.tokenizerVocabSize();

        List<TokenMixerKind> mixers = new ArrayList<>();
        List<MlpKind> mlps = new ArrayList<>();
        for (int i = 0; i < blocks; i++) {
            mixers.add(tokenMixerKind(v, i));
            mlps.add(mlpKind(v, i));
        }
        RopeSpec rope = ropeSpec(v, f, ropeDim, theta);
        Set<Capability> required = EnumSet.of(Capability.ATTENTION_GQA);
        required.add(Capability.PARTIAL_ROPE);
        addMlpCapabilities(required, mlps);
        NormVariant norm = normVariant(v);
        if (norm == NormVariant.LAYER_NORM) {
            required.add(Capability.LAYER_NORM);
        }
        DenseTransformerLayout layout = denseTransformerLayout();
        String outputWeight = layout != null && layout.outputWeight() != null
                ? layout.outputWeight() : "output.weight";
        boolean tieEmbeddings = !v.hasTensor(outputWeight);
        if (!tieEmbeddings) {
            required.add(Capability.UNTIED_OUTPUT);
        }
        if (layout != null && layout.neoxRope()) {
            required.add(Capability.NEOX_ROPE);
        }
        addRequiredCapabilities(required, v);
        return new ArchitectureDescriptor(f, vocab, dModel, heads, kvHeads, headDim, blocks, dff,
                context, eps, tieEmbeddings, norm, rope, mixers, mlps,
                null, moeSpec(v), null, null, required);
    }

    /** Layer token mixer hook; standard dense families use full attention. */
    protected TokenMixerKind tokenMixerKind(GgufModelView view, int layer) {
        return TokenMixerKind.FULL_ATTENTION;
    }

    /** Per-layer FFN topology hook; classic Llama/Qwen layouts use SwiGLU. */
    protected MlpKind mlpKind(GgufModelView view, int layer) {
        return MlpKind.DENSE_SWIGLU;
    }

    /** Normalization variant hook; classic Llama/Qwen layouts use RMSNorm. */
    protected NormVariant normVariant(GgufModelView view) {
        return NormVariant.RMS_NORM;
    }

    /** Optional MoE descriptor hook; dense families return null. */
    protected MoeSpec moeSpec(GgufModelView view) {
        return null;
    }

    /** RoPE description hook; standard dense layouts use partial RoPE frequencies. */
    protected RopeSpec ropeSpec(GgufModelView view, String family, int ropeDim, float theta) {
        return new RopeSpec(RopeType.PARTIAL, ropeDim, theta, view.ropeFreqScale(), List.of());
    }

    private static void addMlpCapabilities(Set<Capability> required, List<MlpKind> mlps) {
        for (MlpKind kind : mlps) {
            switch (kind) {
                case DENSE_SWIGLU -> required.add(Capability.DENSE_SWIGLU);
                case DENSE_GEGLU -> required.add(Capability.GEGLU_FFN);
                case DENSE_GELU -> required.add(Capability.GELU_SEQUENTIAL_FFN);
                case DENSE_RELU_SQUARED -> required.add(Capability.RELU_SQUARED_FFN);
                case DENSE_SWIGLU_FUSED -> {
                    required.add(Capability.SWIGLU_FUSED_FFN);
                    required.add(Capability.DENSE_SWIGLU);
                }
                case MOE_TOPK -> required.add(Capability.MOE_TOPK);
            }
        }
    }

    /**
     * Architecture-specific capability hook. Subclasses add only capabilities
     * genuinely required by their family; the shared descriptor parsing stays
     * here.
     */
    protected void addRequiredCapabilities(Set<Capability> required, GgufModelView view) {
    }
}
