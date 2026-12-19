package ai.enr.inference.arch;

import ai.enr.inference.arch.ArchitectureDescriptor.Capability;
import ai.enr.inference.arch.ArchitectureDescriptor.MlpKind;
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
public abstract class AbstractStandardTransformerAdapter implements ArchitectureAdapter {

    @Override
    public ArchitectureDescriptor describe(GgufModelView v) {
        String f = v.architecture();
        int dModel = (int) v.lng(f + ".embedding_length", 0);
        int heads = (int) v.lng(f + ".attention.head_count", 0);
        int kvHeads = (int) v.lng(f + ".attention.head_count_kv", heads);
        int blocks = (int) v.lng(f + ".block_count", 0);
        int dff = (int) v.lng(f + ".feed_forward_length", 0);
        int context = (int) v.lng(f + ".context_length", 0);
        int headDim = (int) v.lng(f + ".attention.key_length", 0);
        if (headDim <= 0) {
            headDim = (int) v.lng(f + ".attention.value_length", 0);
        }
        if (headDim <= 0) {
            headDim = heads > 0 ? dModel / heads : 0;
        }
        int ropeDim = (int) v.lng(f + ".rope.dimension_count", headDim);
        float eps = (float) v.dbl(f + ".attention.layer_norm_rms_epsilon", 1e-5);
        float theta = (float) v.dbl(f + ".rope.freq_base", 10000.0);
        int vocab = v.listSize("tokenizer.ggml.tokens");

        List<TokenMixerKind> mixers = new ArrayList<>();
        List<MlpKind> mlps = new ArrayList<>();
        for (int i = 0; i < blocks; i++) {
            mixers.add(TokenMixerKind.FULL_ATTENTION);
            mlps.add(MlpKind.DENSE_SWIGLU);
        }
        RopeSpec rope = new RopeSpec(RopeType.PARTIAL, ropeDim, theta, 1f, List.of());
        Set<Capability> required = EnumSet.of(
                Capability.ATTENTION_GQA, Capability.DENSE_SWIGLU, Capability.PARTIAL_ROPE);
        DenseTransformerLayout layout = denseTransformerLayout();
        String outputWeight = layout != null && layout.outputWeight() != null
                ? layout.outputWeight() : "output.weight";
        boolean tieEmbeddings = !v.hasTensor(outputWeight);
        if (!tieEmbeddings) {
            required.add(Capability.UNTIED_OUTPUT);
        }
        addRequiredCapabilities(required, v);
        return new ArchitectureDescriptor(f, vocab, dModel, heads, kvHeads, headDim, blocks, dff,
                context, eps, tieEmbeddings, NormVariant.RMS_NORM, rope, mixers, mlps,
                null, null, null, null, required);
    }

    /**
     * Architecture-specific capability hook. Subclasses add only capabilities
     * genuinely required by their family; the shared descriptor parsing stays
     * here.
     */
    protected void addRequiredCapabilities(Set<Capability> required, GgufModelView view) {
    }
}
