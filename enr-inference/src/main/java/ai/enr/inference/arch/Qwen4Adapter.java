package ai.enr.inference.arch;

import ai.enr.inference.arch.ArchitectureDescriptor.Capability;
import ai.enr.inference.arch.ArchitectureDescriptor.HyperConnectionSpec;
import ai.enr.inference.arch.ArchitectureDescriptor.MoeSpec;
import java.util.EnumSet;
import java.util.Set;

/**
 * Dedicated adapter for Qwen4 ({@code qwen4exp}): hybrid Gated DeltaNet +
 * gated attention, 256-expert top-k MoE, hyper-connections, per-layer n-gram
 * embeddings (PLE), attention indexer/compression, and an optional MTP head.
 *
 * <p>Qwen4 is <em>not</em> implemented as an extension of {@link Qwen3Adapter},
 * {@link Qwen35Adapter}, or through Qwen3/Qwen35 conditional branches; this
 * class implements {@link ArchitectureAdapter} directly and selects the
 * dedicated {@link ExecutorKind#QWEN4} executor. It shares only the
 * package-private {@link QwenHybrid} metadata parser (composition, not
 * inheritance), mirroring {@link Qwen35Adapter}.
 */
public final class Qwen4Adapter implements ArchitectureAdapter {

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
        int experts = v.fieldInt("expert_count", 0);
        int hcCount = v.fieldInt("hyper_connection.count", 0);
        int hcLowRank = v.fieldInt("hyper_connection.low_rank", 0);
        MoeSpec moe = ArchitectureDescriptor.moeSpec(v,
                v.fieldInt("expert_shared_feed_forward_length", 0));
        HyperConnectionSpec hc = hcCount > 0 ? new HyperConnectionSpec(hcCount, hcLowRank) : null;
        // MTP/NextN is an optional auxiliary head, not required for primary
        // next-token inference, so it is deliberately not a hard requirement.
        Set<Capability> required = EnumSet.of(
                Capability.GATED_ATTENTION, Capability.DELTANET, Capability.CONV1D,
                Capability.MOE_TOPK, Capability.HYPER_CONNECTION, Capability.PER_LAYER_EMBEDDINGS,
                Capability.ATTENTION_INDEXER, Capability.MROPE,
                Capability.DENSE_SWIGLU);
        // Norm weights in the released GGUF are centred on 1.0 (standard RMSNorm).
        return QwenHybrid.describe(b, QwenHybrid.mlps(b.blocks(), experts > 0),
                moe, hc, required);
    }

    @Override
    public SupportStatus supportStatus() {
        return SupportStatus.VERIFIED;
    }
}
