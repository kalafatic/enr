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
 * Adapter for the classic "llama-layout" transformer families that ENR already
 * executes: llama, mistral, stablelm, qwen2, qwen3, yi, internlm2. All layers are
 * full GQA attention with a dense SwiGLU MLP and standard (weight-scaled) RMSNorm.
 */
public final class LlamaLayoutAdapter implements ArchitectureAdapter {

    @Override
    public String id() {
        return "llama-layout";
    }

    @Override
    public boolean recognizes(String family) {
        return switch (family) {
            case "llama", "mistral", "stablelm", "qwen2", "qwen3", "yi", "internlm2" -> true;
            default -> false;
        };
    }

    @Override
    public ArchitectureDescriptor describe(GgufModelView v) {
        String f = v.architecture();
        int dModel = (int) v.lng(f + ".embedding_length", 0);
        int heads = (int) v.lng(f + ".attention.head_count", 0);
        int kvHeads = (int) v.lng(f + ".attention.head_count_kv", heads);
        int blocks = (int) v.lng(f + ".block_count", 0);
        int dff = (int) v.lng(f + ".feed_forward_length", 0);
        int context = (int) v.lng(f + ".context_length", 0);
        int headDim = heads > 0 ? dModel / heads : (int) v.lng(f + ".attention.key_length", 0);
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
        return new ArchitectureDescriptor(f, vocab, dModel, heads, kvHeads, headDim, blocks, dff,
                context, eps, false, NormVariant.RMS_NORM, rope, mixers, mlps, null, null, null, null, required);
    }
}
