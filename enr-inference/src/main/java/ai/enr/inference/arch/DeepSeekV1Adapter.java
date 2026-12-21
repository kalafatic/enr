package ai.enr.inference.arch;

import ai.enr.loader.api.Architecture;
import java.util.Set;

/**
 * Adapter for original DeepSeek V1 ({@code deepseek}): standard GQA attention
 * and RMSNorm with a leading run of dense SwiGLU blocks followed by softmax
 * routed MoE (plus a shared gated SwiGLU expert). Unlike {@code deepseek2} it
 * has no MLA; it uses the shared dense executor's MoE extension.
 */
public final class DeepSeekV1Adapter extends AbstractStandardTransformerAdapter {

    @Override
    public String id() {
        return "deepseek";
    }

    @Override
    public boolean recognizes(String family) {
        return "deepseek".equals(family);
    }

    @Override
    public DenseTransformerLayout denseTransformerLayout() {
        return DenseTransformerLayout.deepSeekV1();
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
                false, // llama.cpp deepseek.cpp passes norm_w=false
                true, true, arch.leadingDenseBlockCount());
        return DenseTransformerSpec.builder()
                .moe(moe)
                .build();
    }

    @Override
    public SupportStatus supportStatus() {
        return SupportStatus.VERIFIED;
    }

    @Override
    protected ArchitectureDescriptor.MlpKind mlpKind(GgufModelView view, int layer) {
        int leading = view.fieldInt("leading_dense_block_count", 0);
        int experts = view.fieldInt("expert_count", 0);
        return layer < leading || experts == 0
                ? ArchitectureDescriptor.MlpKind.DENSE_SWIGLU
                : ArchitectureDescriptor.MlpKind.MOE_TOPK;
    }

    @Override
    protected ArchitectureDescriptor.MoeSpec moeSpec(GgufModelView view) {
        return ArchitectureDescriptor.moeSpec(view, true);
    }

    @Override
    protected void addRequiredCapabilities(Set<ArchitectureDescriptor.Capability> required,
                                           GgufModelView view) {
        if (view.fieldInt("expert_count", 0) > 0) {
            required.add(ArchitectureDescriptor.Capability.MOE_TOPK);
        }
    }
}
