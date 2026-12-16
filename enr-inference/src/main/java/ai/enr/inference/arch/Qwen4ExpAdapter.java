package ai.enr.inference.arch;

import ai.enr.inference.arch.ArchitectureDescriptor.Capability;
import ai.enr.inference.arch.ArchitectureDescriptor.HyperConnectionSpec;
import ai.enr.inference.arch.ArchitectureDescriptor.MlpKind;
import ai.enr.inference.arch.ArchitectureDescriptor.MoeSpec;
import ai.enr.inference.arch.ArchitectureDescriptor.NormVariant;
import ai.enr.inference.arch.ArchitectureDescriptor.RopeSpec;
import ai.enr.inference.arch.ArchitectureDescriptor.RopeType;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;

/**
 * Adapter for Qwen4 ({@code qwen4exp}): hybrid Gated DeltaNet + gated attention,
 * 256-expert top-k MoE, hyper-connections, per-layer n-gram embeddings (PLE),
 * attention indexer/compression, and MTP. Reuses the same base parse as
 * {@link Qwen35Adapter} and the shared engine.
 */
public final class Qwen4ExpAdapter implements ArchitectureAdapter {

    @Override
    public String id() {
        return "qwen4exp";
    }

    @Override
    public boolean recognizes(String family) {
        return "qwen4exp".equals(family);
    }

    @Override
    public ExecutorKind executorKind() {
        return ExecutorKind.QWEN4;
    }

    @Override
    public ArchitectureDescriptor describe(GgufModelView v) {
        QwenHybrid.Base b = QwenHybrid.parse(v);
        String f = b.family();
        int experts = (int) v.lng(f + ".expert_count", 0);
        int used = (int) v.lng(f + ".expert_used_count", 0);
        int expertFfn = (int) v.lng(f + ".expert_feed_forward_length", 0);
        int sharedFfn = (int) v.lng(f + ".expert_shared_feed_forward_length", 0);
        int hcCount = (int) v.lng(f + ".hyper_connection.count", 0);
        int hcLowRank = (int) v.lng(f + ".hyper_connection.low_rank", 0);

        List<MlpKind> mlps = new ArrayList<>();
        for (int i = 0; i < b.blocks(); i++) {
            mlps.add(experts > 0 ? MlpKind.MOE_TOPK : MlpKind.DENSE_SWIGLU);
        }
        MoeSpec moe = experts > 0 ? new MoeSpec(experts, used, expertFfn, sharedFfn) : null;
        HyperConnectionSpec hc = hcCount > 0 ? new HyperConnectionSpec(hcCount, hcLowRank) : null;
        RopeSpec rope = new RopeSpec(RopeType.MROPE, b.ropeDim(), b.theta(), 1f, b.ropeSections());
        // MTP/NextN is an optional auxiliary head, not required for primary
        // next-token inference, so it is deliberately not a hard requirement.
        Set<Capability> required = EnumSet.of(
                Capability.GATED_ATTENTION, Capability.DELTANET, Capability.CONV1D,
                Capability.MOE_TOPK, Capability.HYPER_CONNECTION, Capability.PER_LAYER_EMBEDDINGS,
                Capability.ATTENTION_INDEXER, Capability.MROPE,
                Capability.DENSE_SWIGLU);
        // Norm weights in the released GGUF are centred on 1.0 (standard RMSNorm).
        return new ArchitectureDescriptor(b.family(), b.vocab(), b.dModel(), b.heads(), b.kvHeads(),
                b.headDim(), b.blocks(), b.dff(), b.context(), b.eps(), false,
                NormVariant.RMS_NORM, rope, b.mixers(), mlps, b.ssm(), moe, hc, null, required);
    }
}
