package ai.enr.inference.arch;

import ai.enr.loader.api.Architecture;

/**
 * Immutable behavioral contract for a dense-transformer layer that uses a
 * routed MoE FFN (DeepSeek V1, MiMo2, PhiMoE) with an optional shared expert.
 * Tensor names follow the canonical llama.cpp GGUF layout for
 * {@code blk.N.ffn_gate_inp.weight}, {@code ffn_{gate,up,down}_exps.weight},
 * {@code exp_probs_b.bias} and the optional {@code ffn_*_shexp.weight} tensors;
 * the layer prefix comes from {@link DenseTransformerLayout}.
 */
public record DenseMoeSpec(
        Gating gating,
        int expertCount,
        int expertsPerToken,
        int expertFfnLength,
        int sharedFfnLength,
        int groups,
        int groupsUsed,
        float weightsScale,
        boolean weightsNorm,
        DenseTransformerSpec.Activation routedActivation,
        DenseTransformerSpec.Activation sharedActivation,
        boolean sharedGated,
        int leadingDenseLayers) {

    public enum Gating {
        SOFTMAX,
        SIGMOID
    }

    /**
     * Builds an immutable MoE contract from shared GGUF expert metadata. Families
     * supply only their genuine routing/activation/shared-expert configuration;
     * expert counts, FFN width, group routing and routing scale are mapped once.
     * Returns {@code null} when the model has no routed experts.
     */
    public static DenseMoeSpec fromArchitecture(
            Architecture arch, Gating gating, DenseTransformerSpec.Activation routedActivation,
            DenseTransformerSpec.Activation sharedActivation, boolean weightsNorm,
            boolean sharedGated, boolean hasSharedExpert, int leadingDenseLayers) {
        if (arch == null || arch.expertCount() <= 0) {
            return null;
        }
        int sharedFfn = 0;
        if (hasSharedExpert) {
            sharedFfn = arch.expertSharedFfnLength() > 0
                    ? arch.expertSharedFfnLength()
                    : arch.expertSharedCount() * arch.expertFfnLength();
        }
        return new DenseMoeSpec(gating, arch.expertCount(), arch.expertUsedCount(),
                arch.expertFfnLength(), sharedFfn, arch.expertGroupCount(),
                arch.expertGroupUsedCount(), arch.expertWeightsScale(), weightsNorm,
                routedActivation, sharedActivation, sharedGated, leadingDenseLayers);
    }

    /** Routed/shared FFN activation; mirrors llama.cpp's expert FFN op. */
    public DenseTransformerSpec.Activation activation() {
        return routedActivation;
    }

    /** Smallest F16 normal used for llama.cpp routing-weight sum clamping. */
    public static float minRouteWeightSum() {
        return 6.103515625e-5f;
    }

    public boolean hasSharedExpert() {
        return sharedFfnLength > 0;
    }
}
