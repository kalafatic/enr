package ai.enr.inference.arch;

import ai.enr.inference.arch.ArchitectureDescriptor.Capability;
import ai.enr.inference.arch.ArchitectureDescriptor.MlpKind;
import ai.enr.inference.arch.ArchitectureDescriptor.MoeSpec;
import ai.enr.inference.arch.ArchitectureDescriptor.NormVariant;
import ai.enr.inference.arch.ArchitectureDescriptor.RopeSpec;
import ai.enr.inference.arch.ArchitectureDescriptor.RopeType;
import ai.enr.inference.arch.ArchitectureDescriptor.TokenMixerKind;
import ai.enr.loader.api.Architecture;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;

/**
 * Adapter for Xiaomi MiMo V2 ({@code mimo2}): RMSNorm, full + sliding-window
 * attention with per-layer KV head counts, partial RoPE with SWA theta override,
 * optional per-head attention sinks, attention output value scaling, optional
 * fused QKV, sigmoid-gated top-k MoE (256 experts, top-8) and optional MTP
 * trailing blocks (not executed by the primary pass).
 */
public final class Mimo2Adapter extends AbstractDenseTransformerAdapter {

    @Override
    public String id() {
        return "mimo2";
    }

    @Override
    public boolean recognizes(String family) {
        return "mimo2".equals(family);
    }

    @Override
    public DenseTransformerLayout denseTransformerLayout() {
        return DenseTransformerLayout.mimo2();
    }

    @Override
    protected DenseTransformerSpec buildSpec(Architecture arch) {
        DenseMoeSpec moe = DenseMoeSpec.fromArchitecture(arch,
                DenseMoeSpec.Gating.SIGMOID,
                DenseTransformerSpec.Activation.SWIGLU,
                DenseTransformerSpec.Activation.SWIGLU,
                true, false, false, 0);
        int window = arch == null ? 0 : arch.slidingWindow();
        float paddingTheta = arch == null ? 0.0f
                : arch.slidingWindowRopeTheta() > 0f ? arch.slidingWindowRopeTheta()
                : (window > 0 ? 10000.0f : 0.0f);
        return DenseTransformerSpec.builder()
                .finalLogitSoftcap(arch == null ? 0.0f : arch.finalLogitSoftcap())
                .slidingWindow(window, arch == null ? 0 : arch.slidingWindowPattern(),
                        paddingTheta, arch == null ? null : arch.slidingWindowLayers())
                .attentionValueScale(arch == null ? 1.0f : arch.attentionValueScale())
                .attentionSinks(true)
                .moe(moe)
                .kvHeadsPerLayer(arch == null ? null : arch.headCountKvLayers())
                .build();
    }

    @Override
    public SupportStatus supportStatus() {
        return SupportStatus.PARTIAL;
    }

    @Override
    public ArchitectureDescriptor describe(GgufModelView v) {
        int dModel = v.embeddingLength();
        int heads = v.headCount();
        int allBlocks = v.blockCount();
        int blocks = Math.max(0, allBlocks - Math.max(0, v.nextnPredictLayers()));
        int dff = v.feedForwardLength();
        int context = v.contextLength(0);
        int keyDim = v.keyLength(heads > 0 ? dModel / heads : 0);
        int ropeDim = v.ropeDimensionCount(keyDim);
        float eps = v.normEps(1e-5f);
        float theta = v.ropeTheta(10000.0f);
        int vocab = v.tokenizerVocabSize();

        int[] kvArr = v.intArrayOrScalarField("attention.head_count_kv");
        int kvHeads = kvArr.length > 0 ? GgufModelView.maxPositive(kvArr) : heads;
        int experts = v.fieldInt("expert_count", 0);
        int used = v.fieldInt("expert_used_count", 0);
        int expFfn = v.fieldInt("expert_feed_forward_length", 0);
        if (dff <= 0 && expFfn > 0) {
            dff = expFfn;
        }
        List<TokenMixerKind> mixers = new ArrayList<>(blocks);
        List<MlpKind> mlps = new ArrayList<>(blocks);
        for (int i = 0; i < blocks; i++) {
            mixers.add(TokenMixerKind.FULL_ATTENTION);
            mlps.add(experts > 0 ? MlpKind.MOE_TOPK : MlpKind.DENSE_SWIGLU);
        }
        MoeSpec moe = ArchitectureDescriptor.moeSpec(v, false);
        DenseTransformerLayout layout = denseTransformerLayout();
        RopeSpec rope = new RopeSpec(RopeType.PARTIAL, ropeDim, theta,
                v.ropeFreqScale(), List.of());
        Set<Capability> required = EnumSet.of(
                Capability.ATTENTION_GQA, Capability.PARTIAL_ROPE, Capability.NEOX_ROPE,
                Capability.MOE_TOPK, Capability.SIGMOID_MOE);
        if (v.hasTensor(layout.fusedAttentionQkv(0))) {
            required.add(Capability.FUSED_QKV);
        }
        boolean tied = !v.hasTensor(layout.outputWeight());
        if (!tied) {
            required.add(Capability.UNTIED_OUTPUT);
        }
        if (v.fieldInt("attention.sliding_window", 0) > 0) {
            required.add(Capability.SLIDING_WINDOW);
        }
        boolean anySinks = false;
        for (String t : v.tensorNames()) {
            if (t.startsWith("blk.") && t.endsWith(".attn_sinks.weight")) {
                anySinks = true;
                break;
            }
        }
        if (anySinks) {
            required.add(Capability.ATTENTION_SINKS);
        }
        if (Math.abs(v.fieldDouble("attention.value_scale", 1.0) - 1.0) > 1e-7) {
            required.add(Capability.ATTENTION_VALUE_SCALE);
        }
        return new ArchitectureDescriptor(v.architecture(), vocab, dModel, heads, kvHeads, keyDim, blocks, dff,
                context, eps, tied, NormVariant.RMS_NORM, rope,
                mixers, mlps, null, moe, null, null, required);
    }
}
