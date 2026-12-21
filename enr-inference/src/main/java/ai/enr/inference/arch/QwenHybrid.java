package ai.enr.inference.arch;

import ai.enr.inference.arch.ArchitectureDescriptor.HyperConnectionSpec;
import ai.enr.inference.arch.ArchitectureDescriptor.MlpKind;
import ai.enr.inference.arch.ArchitectureDescriptor.MoeSpec;
import ai.enr.inference.arch.ArchitectureDescriptor.NormVariant;
import ai.enr.inference.arch.ArchitectureDescriptor.RopeSpec;
import ai.enr.inference.arch.ArchitectureDescriptor.RopeType;
import ai.enr.inference.arch.ArchitectureDescriptor.SsmSpec;
import ai.enr.inference.arch.ArchitectureDescriptor.TokenMixerKind;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;

/**
 * Shared parsing for the Qwen hybrid families (qwen35, qwen4exp) so the two
 * adapters do not duplicate the common dimension/schedule/SSM/rope work. This is
 * composition, not inheritance.
 */
final class QwenHybrid {

    record Base(String family, int vocab, int dModel, int heads, int kvHeads, int headDim,
                int blocks, int dff, int context, float eps, float theta, int ropeDim,
                float ropeFreqScale, List<Integer> ropeSections, List<TokenMixerKind> mixers,
                SsmSpec ssm) {
    }

    private QwenHybrid() {
    }

    static List<MlpKind> mlps(int blocks, boolean moe) {
        List<MlpKind> mlps = new ArrayList<>(blocks);
        MlpKind kind = moe ? MlpKind.MOE_TOPK : MlpKind.DENSE_SWIGLU;
        for (int i = 0; i < blocks; i++) {
            mlps.add(kind);
        }
        return mlps;
    }

    static ArchitectureDescriptor describe(Base b, List<MlpKind> mlps, MoeSpec moe,
                                            HyperConnectionSpec hc, Set<ArchitectureDescriptor.Capability> required) {
        RopeSpec rope = new RopeSpec(RopeType.MROPE, b.ropeDim(), b.theta(),
                b.ropeFreqScale(), b.ropeSections());
        return new ArchitectureDescriptor(b.family(), b.vocab(), b.dModel(), b.heads(),
                b.kvHeads(), b.headDim(), b.blocks(), b.dff(), b.context(), b.eps(), false,
                NormVariant.RMS_NORM, rope, b.mixers(), mlps, b.ssm(), moe, hc, null, required);
    }

    static Base parse(GgufModelView v) {
        String f = v.architecture();
        int dModel = v.embeddingLength();
        int heads = v.headCount();
        int kvHeads = v.fieldInt("attention.head_count_kv", heads);
        int blocks = v.blockCount();
        int dff = v.feedForwardLength();
        int context = v.contextLength(0);
        int headDim = v.keyLength(heads > 0 ? dModel / heads : 0);
        float eps = v.normEps(1e-6f);
        float theta = v.ropeTheta(1e7f);
        int ropeDim = v.ropeDimensionCount(headDim);
        float freqScale = v.ropeFreqScale();
        List<Integer> sections = v.intListField("rope.dimension_sections");
        int vocab = v.tokenizerVocabSize();
        long interval = v.fieldLong("full_attention_interval", 4);
        List<Boolean> recurrent = v.boolListField("attention.recurrent_layers");
        List<TokenMixerKind> mixers;
        if (recurrent.size() >= blocks) {
            mixers = new java.util.ArrayList<>(blocks);
            for (int i = 0; i < blocks; i++) {
                mixers.add(recurrent.get(i)
                        ? TokenMixerKind.LINEAR_ATTENTION_DELTANET
                        : TokenMixerKind.FULL_ATTENTION);
            }
        } else {
            mixers = ArchitectureDescriptor.hybridMixers(blocks, interval);
        }
        SsmSpec ssm = new SsmSpec(
                v.fieldInt("ssm.conv_kernel", 4),
                v.fieldInt("ssm.state_size", 0),
                v.fieldInt("ssm.group_count", 0),
                v.fieldInt("ssm.inner_size", 0),
                v.fieldInt("ssm.time_step_rank", 0));
        return new Base(f, vocab, dModel, heads, kvHeads, headDim, blocks, dff, context, eps,
                theta, ropeDim, freqScale, sections, mixers, ssm);
    }
}
