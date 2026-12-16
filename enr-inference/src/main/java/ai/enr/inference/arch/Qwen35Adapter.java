package ai.enr.inference.arch;

import ai.enr.inference.arch.ArchitectureDescriptor.Capability;
import ai.enr.inference.arch.ArchitectureDescriptor.MlpKind;
import ai.enr.inference.arch.ArchitectureDescriptor.NormVariant;
import ai.enr.inference.arch.ArchitectureDescriptor.RopeSpec;
import ai.enr.inference.arch.ArchitectureDescriptor.RopeType;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;

/**
 * Adapter for Qwen3.5 / MiMo ({@code qwen35}): a hybrid of Gated DeltaNet linear
 * attention (3 layers) and gated full attention (1 layer), dense SwiGLU MLP,
 * 1-centered RMSNorm, partial M-RoPE.
 */
public final class Qwen35Adapter implements ArchitectureAdapter {

    @Override
    public String id() {
        return "qwen35";
    }

    @Override
    public boolean recognizes(String family) {
        return switch (family) {
            case "qwen35", "qwen3next", "qwen3_5" -> true;
            default -> false;
        };
    }

    @Override
    public ExecutorKind executorKind() {
        return ExecutorKind.HYBRID;
    }

    @Override
    public ArchitectureDescriptor describe(GgufModelView v) {
        QwenHybrid.Base b = QwenHybrid.parse(v);
        List<MlpKind> mlps = new ArrayList<>();
        for (int i = 0; i < b.blocks(); i++) {
            mlps.add(MlpKind.DENSE_SWIGLU);
        }
        RopeSpec rope = new RopeSpec(RopeType.MROPE, b.ropeDim(), b.theta(), 1f, b.ropeSections());
        Set<Capability> required = EnumSet.of(
                Capability.GATED_ATTENTION, Capability.DELTANET, Capability.CONV1D,
                Capability.DENSE_SWIGLU, Capability.MROPE);
        // Norm weights in the released GGUF are centred on 1.0 (standard RMSNorm),
        // verified by inspecting the actual tensors.
        return new ArchitectureDescriptor(b.family(), b.vocab(), b.dModel(), b.heads(), b.kvHeads(),
                b.headDim(), b.blocks(), b.dff(), b.context(), b.eps(), false,
                NormVariant.RMS_NORM, rope, b.mixers(), mlps, b.ssm(), null, null, null, required);
    }
}
