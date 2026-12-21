package ai.enr.inference.arch;

import ai.enr.inference.arch.ArchitectureDescriptor.Capability;
import ai.enr.inference.arch.ArchitectureDescriptor.MlpKind;
import ai.enr.inference.arch.ArchitectureDescriptor.MoeSpec;
import ai.enr.inference.arch.ArchitectureDescriptor.NormVariant;
import ai.enr.inference.arch.ArchitectureDescriptor.RopeSpec;
import ai.enr.inference.arch.ArchitectureDescriptor.RopeType;
import ai.enr.inference.arch.ArchitectureDescriptor.SsmSpec;
import ai.enr.inference.arch.ArchitectureDescriptor.TokenMixerKind;
import ai.enr.loader.api.Architecture;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;

/**
 * Adapter for NVIDIA Nemotron-H hybrid families ({@code nemotron_h} and
 * {@code nemotron_h_moe}): per-layer Mamba-2 recurrent blocks, NoPE full
 * attention layers and ReLU² dense/MoE FFN layers selected by llama.cpp's
 * recurrent classification ({@code head_count_kv == 0 && feed_forward == 0}).
 * MoE uses sigmoid routing, ReLU² experts, optional latent projections and a
 * shared ReLU² expert. MTP trailing blocks are optional and not executed by the
 * primary pass.
 */
public final class NemotronHAdapter extends AbstractDenseTransformerAdapter {

    @Override
    public String id() {
        return "nemotron_h";
    }

    @Override
    public boolean recognizes(String family) {
        return "nemotron_h".equals(family) || "nemotron_h_moe".equals(family);
    }

    @Override
    public ExecutorKind executorKind() {
        return ExecutorKind.NEMOTRON_H;
    }

    @Override
    public DenseTransformerLayout denseTransformerLayout() {
        return DenseTransformerLayout.nemotronH();
    }

    @Override
    protected DenseTransformerSpec buildSpec(Architecture arch) {
        DenseMoeSpec moe = DenseMoeSpec.fromArchitecture(arch,
                DenseMoeSpec.Gating.SIGMOID,
                DenseTransformerSpec.Activation.RELU_SQUARED,
                DenseTransformerSpec.Activation.RELU_SQUARED,
                arch != null && arch.expertWeightsNorm(),
                false, true, 0);
        return DenseTransformerSpec.builder()
                .activation(DenseTransformerSpec.Activation.RELU_SQUARED)
                .ffnKind(DenseTransformerSpec.FfnKind.SEQUENTIAL_UP_DOWN)
                .moe(moe)
                .kvHeadsPerLayer(arch == null ? null : arch.headCountKvLayers())
                .build();
    }

    @Override
    public SupportStatus supportStatus() {
        return SupportStatus.VERIFIED;
    }

    @Override
    public ArchitectureDescriptor describe(GgufModelView v) {
        int dModel = v.embeddingLength();
        int[] headArr = v.intArrayOrScalarField("attention.head_count");
        int heads = GgufModelView.maxPositive(headArr);
        int allBlocks = v.blockCount();
        int blocks = Math.max(0, allBlocks - Math.max(0, v.nextnPredictLayers()));
        int context = v.contextLength(2048);
        int keyDim = v.keyLength(heads > 0 ? dModel / heads : 0);
        float eps = v.normEps(1e-5f);
        int vocab = v.tokenizerVocabSize();
        int[] kvArr = v.intArrayOrScalarField("attention.head_count_kv");
        int[] ffArr = v.intArrayOrScalarField("feed_forward_length");
        int kvHeads = GgufModelView.maxPositive(kvArr);
        if (kvHeads <= 0) {
            kvHeads = heads;
        }
        int dff = GgufModelView.maxPositive(ffArr);
        int experts = v.fieldInt("expert_count", 0);
        int expFfn = v.fieldInt("expert_feed_forward_length", 0);
        int sharedFfn = v.fieldInt("expert_shared_feed_forward_length", 0);
        if (sharedFfn <= 0) {
            sharedFfn = v.fieldInt("expert_shared_count", 0) * expFfn;
        }
        if (dff <= 0 && expFfn > 0) {
            dff = expFfn;
        }

        List<TokenMixerKind> mixers = new ArrayList<>(blocks);
        List<MlpKind> mlps = new ArrayList<>(blocks);
        boolean anyRecurrent = false;
        boolean anyAttention = false;
        for (int i = 0; i < blocks; i++) {
            int kv = GgufModelView.layerValue(kvArr, i, kvHeads);
            int ff = GgufModelView.layerValue(ffArr, i, dff);
            boolean recurrent = kv == 0 && ff == 0;
            boolean attention = !recurrent && ff == 0 && kv > 0;
            if (recurrent) {
                anyRecurrent = true;
                mixers.add(TokenMixerKind.LINEAR_ATTENTION_MAMBA2);
            } else if (attention) {
                anyAttention = true;
                mixers.add(TokenMixerKind.FULL_ATTENTION);
            } else {
                mixers.add(TokenMixerKind.MLP_ONLY);
            }
            mlps.add(experts > 0 ? MlpKind.MOE_TOPK : MlpKind.DENSE_RELU_SQUARED);
        }
        SsmSpec ssm = new SsmSpec(
                v.fieldInt("ssm.conv_kernel", 0),
                v.fieldInt("ssm.state_size", 0),
                v.fieldInt("ssm.group_count", 0),
                v.fieldInt("ssm.inner_size", 0),
                v.fieldInt("ssm.time_step_rank", 0));
        MoeSpec moe = ArchitectureDescriptor.moeSpec(v, sharedFfn);
        RopeSpec rope = new RopeSpec(RopeType.NONE, 0, 1.0f, 1.0f, List.of());
        Set<Capability> required = EnumSet.of(Capability.RELU_SQUARED_FFN);
        if (anyAttention) {
            required.add(Capability.ATTENTION_GQA);
        }
        if (anyRecurrent) {
            required.add(Capability.MAMBA2_SSM);
            required.add(Capability.CONV1D);
        }
        if (experts > 0) {
            required.add(Capability.MOE_TOPK);
            required.add(Capability.SIGMOID_MOE);
        }
        boolean tied = !v.hasTensor(denseTransformerLayout().outputWeight());
        if (!tied) {
            required.add(Capability.UNTIED_OUTPUT);
        }
        return new ArchitectureDescriptor(v.architecture(), vocab, dModel, heads, kvHeads, keyDim, blocks, dff,
                context, eps, tied, NormVariant.RMS_NORM, rope, mixers, mlps,
                ssm, moe, null, null, required);
    }

}
