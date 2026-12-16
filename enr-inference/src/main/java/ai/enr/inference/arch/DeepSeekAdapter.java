package ai.enr.inference.arch;

import ai.enr.inference.arch.ArchitectureDescriptor.Capability;
import ai.enr.inference.arch.ArchitectureDescriptor.MlaSpec;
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
 * Adapter for the DeepSeek V2/V3/R1 native architecture ({@code deepseek2}): a
 * decoder stack of Multi-head Latent Attention (MLA) layers with a leading run of
 * dense FFN blocks followed by routed MoE (with optional shared experts).
 *
 * <p>Distilled DeepSeek models that are actually Llama or Qwen architectures carry
 * those architecture identifiers and are handled by {@link LlamaLayoutAdapter}, not
 * here.</p>
 */
public final class DeepSeekAdapter implements ArchitectureAdapter {

    @Override
    public String id() {
        return "deepseek2";
    }

    @Override
    public boolean recognizes(String family) {
        // V2, V2-Lite, V3, V3.1 and native R1 all use the deepseek2 GGUF
        // architecture and the same MLA + MoE executors. V1 ("deepseek") uses
        // standard MHA and OCR/V3.2/V4 have distinct semantics: not handled here.
        return "deepseek2".equals(family);
    }

    @Override
    public ExecutorKind executorKind() {
        return ExecutorKind.DEEPSEEK;
    }

    @Override
    public ArchitectureDescriptor describe(GgufModelView v) {
        String f = v.architecture();
        int dModel = (int) v.lng(f + ".embedding_length", 0);
        int heads = (int) v.lng(f + ".attention.head_count", 0);
        int blocks = (int) v.lng(f + ".block_count", 0);
        int context = (int) v.lng(f + ".context_length", 0);
        int keyMla = (int) v.lng(f + ".attention.key_length_mla", 0);
        if (keyMla <= 0) {
            keyMla = (int) v.lng(f + ".attention.key_length", heads > 0 ? dModel / heads : 0);
        }
        int valueMla = (int) v.lng(f + ".attention.value_length_mla", 0);
        if (valueMla <= 0) {
            valueMla = (int) v.lng(f + ".attention.value_length", keyMla);
        }
        int ropeDim = (int) v.lng(f + ".rope.dimension_count", 0);
        int kvLora = (int) v.lng(f + ".attention.kv_lora_rank", 0);
        int qLora = (int) v.lng(f + ".attention.q_lora_rank", 0);
        int nope = Math.max(0, keyMla - ropeDim);
        boolean legacyKvB = v.hasTensor("blk.0.attn_kv_b.weight")
                && !v.hasTensor("blk.0.attn_k_b.weight");
        float eps = (float) v.dbl(f + ".attention.layer_norm_rms_epsilon", 1e-6);
        float theta = (float) v.dbl(f + ".rope.freq_base", 10000.0);
        int vocab = v.listSize("tokenizer.ggml.tokens");
        int experts = (int) v.lng(f + ".expert_count", 0);
        int used = (int) v.lng(f + ".expert_used_count", 0);
        int shared = (int) v.lng(f + ".expert_shared_count", 0);
        int ffExp = (int) v.lng(f + ".expert_feed_forward_length", 0);
        int denseLead = (int) v.lng(f + ".leading_dense_block_count", 0);
        int denseFf = (int) v.lng(f + ".feed_forward_length", 0);
        int dff = ffExp > 0 ? ffExp : denseFf;

        List<TokenMixerKind> mixers = new ArrayList<>();
        List<MlpKind> mlps = new ArrayList<>();
        for (int i = 0; i < blocks; i++) {
            mixers.add(TokenMixerKind.FULL_ATTENTION);
            mlps.add(i < denseLead || experts == 0 ? MlpKind.DENSE_SWIGLU : MlpKind.MOE_TOPK);
        }
        MoeSpec moe = experts > 0 ? new MoeSpec(experts, used, ffExp, shared * ffExp) : null;
        MlaSpec mla = new MlaSpec(qLora, kvLora, nope, ropeDim, valueMla);
        RopeSpec rope = new RopeSpec(RopeType.PARTIAL, ropeDim, theta, 1f, List.of());

        Set<Capability> required = EnumSet.of(
                Capability.MLA, Capability.PARTIAL_ROPE, Capability.DENSE_SWIGLU);
        if (experts > 0) {
            required.add(Capability.MOE_TOPK);
        }
        if (legacyKvB) {
            // The split attn_k_b/attn_v_b MLA executor does not implement the
            // legacy combined attn_kv_b layout; keep the planner honest.
            required.add(Capability.MLA_LEGACY_KV_B);
        }
        return new ArchitectureDescriptor(f, vocab, dModel, heads,
                Math.max(1, (int) v.lng(f + ".attention.head_count_kv", 1)),
                keyMla, blocks, dff, context, eps, false, NormVariant.RMS_NORM,
                rope, mixers, mlps, null, moe, null, mla, required);
    }
}
