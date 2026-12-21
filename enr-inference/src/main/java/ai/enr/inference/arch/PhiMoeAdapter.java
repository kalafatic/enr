package ai.enr.inference.arch;

import ai.enr.loader.api.Architecture;

/**
 * Adapter for {@code phimoe} (Phi-3.5-MoE): Phi-3-style RMSNorm attention with
 * biases, optional fused QKV, and softmax-gated top-k MoE SwiGLU experts on
 * every block (no shared expert). Reuses the shared dense executor's MoE path.
 */
public final class PhiMoeAdapter extends Phi3Adapter {

    @Override
    public String id() {
        return "phimoe";
    }

    @Override
    public boolean recognizes(String family) {
        return "phimoe".equals(family);
    }

    @Override
    protected DenseTransformerSpec buildSpec(Architecture arch) {
        if (arch == null || arch.expertCount() <= 0) {
            return DenseTransformerSpec.standard();
        }
        DenseMoeSpec moe = DenseMoeSpec.fromArchitecture(arch,
                DenseMoeSpec.Gating.SOFTMAX,
                DenseTransformerSpec.Activation.SWIGLU,
                DenseTransformerSpec.Activation.SWIGLU,
                true, // llama.cpp phimoe build_moe_ffn passes norm_w=true
                false, false, 0);
        return DenseTransformerSpec.builder()
                .moe(moe)
                .build();
    }

    @Override
    public SupportStatus supportStatus() {
        return SupportStatus.PARTIAL;
    }

    @Override
    protected ArchitectureDescriptor.MlpKind mlpKind(GgufModelView view, int layer) {
        return ArchitectureDescriptor.MlpKind.MOE_TOPK;
    }

    @Override
    protected ArchitectureDescriptor.MoeSpec moeSpec(GgufModelView view) {
        return ArchitectureDescriptor.moeSpec(view, false);
    }

}
