package ai.enr.inference.arch;

import ai.enr.inference.arch.ArchitectureDescriptor.SsmSpec;
import ai.enr.inference.arch.ArchitectureDescriptor.TokenMixerKind;
import java.util.List;

/**
 * Shared parsing for the Qwen hybrid families (qwen35, qwen4exp) so the two
 * adapters do not duplicate the common dimension/schedule/SSM/rope work. This is
 * composition, not inheritance.
 */
final class QwenHybrid {

    record Base(String family, int vocab, int dModel, int heads, int kvHeads, int headDim,
                int blocks, int dff, int context, float eps, float theta, int ropeDim,
                List<Integer> ropeSections, List<TokenMixerKind> mixers, SsmSpec ssm) {
    }

    private QwenHybrid() {
    }

    static Base parse(GgufModelView v) {
        String f = v.architecture();
        int dModel = (int) v.lng(f + ".embedding_length", 0);
        int heads = (int) v.lng(f + ".attention.head_count", 0);
        int kvHeads = (int) v.lng(f + ".attention.head_count_kv", heads);
        int blocks = (int) v.lng(f + ".block_count", 0);
        int dff = (int) v.lng(f + ".feed_forward_length", 0);
        int context = (int) v.lng(f + ".context_length", 0);
        int headDim = (int) v.lng(f + ".attention.key_length", heads > 0 ? dModel / heads : 0);
        float eps = (float) v.dbl(f + ".attention.layer_norm_rms_epsilon", 1e-6);
        float theta = (float) v.dbl(f + ".rope.freq_base", 1e7);
        int ropeDim = (int) v.lng(f + ".rope.dimension_count", headDim);
        List<Integer> sections = v.intList(f + ".rope.dimension_sections");
        int vocab = v.listSize("tokenizer.ggml.tokens");
        long interval = v.lng(f + ".full_attention_interval", 4);
        List<TokenMixerKind> mixers = ArchitectureDescriptor.hybridMixers(blocks, interval);
        SsmSpec ssm = new SsmSpec(
                (int) v.lng(f + ".ssm.conv_kernel", 4),
                (int) v.lng(f + ".ssm.state_size", 0),
                (int) v.lng(f + ".ssm.group_count", 0),
                (int) v.lng(f + ".ssm.inner_size", 0),
                (int) v.lng(f + ".ssm.time_step_rank", 0));
        return new Base(f, vocab, dModel, heads, kvHeads, headDim, blocks, dff, context, eps,
                theta, ropeDim, sections, mixers, ssm);
    }
}
