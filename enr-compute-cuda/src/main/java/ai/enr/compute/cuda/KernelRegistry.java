package ai.enr.compute.cuda;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.function.Predicate;

/**
 * Kernel registry and deterministic fallback selection.
 *
 * <p>Ordering is: exact architecture, compatible architecture family, generic
 * CUDA, then an explicit existing-path fallback. Within one tier, higher
 * priority wins, then the more specific constraint (higher minimum compute
 * capability, alignment, explicit quantization set), then id for stability.
 * Selection considers capability/features, quantization/type, dimensions,
 * batch/sequence range, execution mode, context length and VRAM demand.</p>
 */
public final class KernelRegistry {

    private final List<KernelDescriptor> descriptors;

    public KernelRegistry(List<KernelDescriptor> descriptors) {
        List<KernelDescriptor> copy = new ArrayList<>(descriptors);
        copy.sort(Comparator.comparing(KernelDescriptor::id));
        this.descriptors = List.copyOf(copy);
    }

    /** Built-in registry derived from the existing CUDA kernel resources. */
    public static KernelRegistry builtins() {
        return new KernelRegistry(GpuKernelDescriptors.all(sm120DefaultEnabled()));
    }

    public static KernelRegistry builtins(boolean sm120Enabled) {
        return new KernelRegistry(GpuKernelDescriptors.all(sm120Enabled));
    }

    /** Whether the isolated SM120 specialization is enabled by default. */
    public static boolean sm120DefaultEnabled() {
        String value = System.getProperty("enr.gpu.sm120.enabled",
                System.getenv().getOrDefault("ENR_GPU_SM120", "true"));
        return Boolean.parseBoolean(value);
    }

    public List<KernelDescriptor> descriptors() {
        return descriptors;
    }

    public KernelSelection select(GpuCapabilities capabilities, KernelQuery query) {
        return select(capabilities, query, descriptor -> true);
    }

    public KernelSelection selectRequired(GpuCapabilities capabilities, KernelQuery query) {
        KernelSelection selection = select(capabilities, query);
        if (!selection.available()) {
            throw new KernelUnavailableException(selection.reason(), selection);
        }
        return selection;
    }

    public KernelSelection select(GpuCapabilities capabilities, KernelQuery query,
                                  Predicate<KernelDescriptor> runtimeAvailable) {
        if (query == null) {
            throw new IllegalArgumentException("query is required");
        }
        if (capabilities == null || !capabilities.available()) {
            String why = capabilities == null ? "no capabilities"
                    : capabilities.hardwareReason();
            return new KernelSelection(null, KernelTier.EXISTING_FALLBACK,
                    "CUDA hardware unavailable: " + why, List.of());
        }
        if (!capabilities.toolkitSupported()) {
            return new KernelSelection(null, KernelTier.EXISTING_FALLBACK,
                    "CUDA driver/toolkit unsupported: " + capabilities.toolkitReason(),
                    List.of());
        }
        List<String> considered = new ArrayList<>();
        List<Candidate> eligible = new ArrayList<>();
        for (KernelDescriptor d : descriptors) {
            if (d.op() != query.op()) {
                continue;
            }
            String rejection = rejectionReason(d, capabilities, query);
            if (rejection == null && runtimeAvailable != null
                    && !runtimeAvailable.test(d)) {
                rejection = "runtime module/function unavailable";
            }
            if (rejection != null) {
                considered.add(d.id() + ": " + rejection);
                continue;
            }
            considered.add(d.id() + ": eligible (" + d.tier() + ")");
            eligible.add(new Candidate(d, specificity(d)));
        }
        if (eligible.isEmpty()) {
            return new KernelSelection(null, KernelTier.EXISTING_FALLBACK,
                    "no eligible CUDA kernel for " + query.op()
                            + "; existing supported fallback required (no silent CPU fallback)",
                    considered);
        }
        eligible.sort(Candidate.ORDER);
        KernelDescriptor chosen = eligible.get(0).descriptor;
        return new KernelSelection(chosen, chosen.tier(),
                "selected " + chosen.id() + " (" + chosen.tier() + ")",
                considered);
    }

    private static int specificity(KernelDescriptor d) {
        int score = 0;
        if (d.targetProfile() != null && d.tier() != KernelTier.GENERIC_CUDA) {
            score += 1000;
        }
        score += d.minComputeCapabilityMajor() * 100 + d.minComputeCapabilityMinor() * 10;
        score += Math.min(500, d.requiredAlignment());
        if (!d.quantTypes().isEmpty()) {
            score += 100;
        }
        return score;
    }

    private static String rejectionReason(KernelDescriptor d, GpuCapabilities caps,
                                          KernelQuery q) {
        if (!d.enabled()) {
            return "disabled";
        }
        if (!d.quantTypes().isEmpty() && !d.quantTypes().contains(q.ggmlType())) {
            return "quant/type " + q.ggmlType() + " not supported";
        }
        if (q.inDim() < d.minInDim()
                || (d.maxInDim() > 0 && q.inDim() > d.maxInDim())) {
            return "inDim " + q.inDim() + " outside "
                    + d.minInDim() + ".." + (d.maxInDim() == 0 ? "inf" : d.maxInDim());
        }
        if (q.outDim() < d.minOutDim()
                || (d.maxOutDim() > 0 && q.outDim() > d.maxOutDim())) {
            return "outDim " + q.outDim() + " outside "
                    + d.minOutDim() + ".." + (d.maxOutDim() == 0 ? "inf" : d.maxOutDim());
        }
        if (d.requiredAlignment() > 0) {
            if (q.inDim() <= 0 || q.inDim() % d.requiredAlignment() != 0) {
                return "inDim " + q.inDim() + " not aligned to " + d.requiredAlignment();
            }
        }
        if (!d.modes().contains(q.mode())
                && !d.modes().contains(ExecutionMode.GENERIC)) {
            return "mode " + q.mode() + " not supported";
        }
        if (q.seqLen() < d.minSeqLen()
                || (d.maxSeqLen() > 0 && q.seqLen() > d.maxSeqLen())) {
            return "seqLen " + q.seqLen() + " outside "
                    + d.minSeqLen() + ".." + (d.maxSeqLen() == 0 ? "inf" : d.maxSeqLen());
        }
        if (q.batchSize() < d.minBatchSize()
                || (d.maxBatchSize() > 0 && q.batchSize() > d.maxBatchSize())) {
            return "batchSize " + q.batchSize() + " outside "
                    + d.minBatchSize() + ".."
                    + (d.maxBatchSize() == 0 ? "inf" : d.maxBatchSize());
        }
        if (q.contextLength() < d.minContextLength()
                || (d.maxContextLength() > 0 && q.contextLength() > d.maxContextLength())) {
            return "contextLength " + q.contextLength() + " outside "
                    + d.minContextLength() + ".."
                    + (d.maxContextLength() == 0 ? "inf" : d.maxContextLength());
        }
        if (d.requiresFp16() && !caps.supportsFp16()) {
            return "FP16 unsupported";
        }
        if (d.requiresFp16TensorCores() && !caps.supportsFp16TensorCores()) {
            return "FP16 tensor cores unsupported";
        }
        if (d.requiresInt8TensorCores() && !caps.supportsInt8TensorCores()) {
            return "INT8 tensor cores unsupported";
        }
        if (d.requiresDp4a() && !caps.supportsDp4a()) {
            return "DP4A unsupported";
        }
        if (d.requiresCudaGraphs() && !caps.supportsCudaGraphs()) {
            return "CUDA graphs unsupported";
        }
        if (q.requiresFp16() && !caps.supportsFp16()) {
            return "query requires FP16";
        }
        if (q.requiresFp16TensorCores() && !caps.supportsFp16TensorCores()) {
            return "query requires FP16 tensor cores";
        }
        if (q.requiresInt8TensorCores() && !caps.supportsInt8TensorCores()) {
            return "query requires INT8 tensor cores";
        }
        if (q.requiresDp4a() && !caps.supportsDp4a()) {
            return "query requires DP4A";
        }
        if (q.requiresCudaGraphs() && !caps.supportsCudaGraphs()) {
            return "query requires CUDA graphs";
        }
        if (d.minAvailableVramBytes() > 0) {
            long available = q.availableVramBytes() > 0
                    ? q.availableVramBytes() : caps.totalMemoryBytes();
            if (available < d.minAvailableVramBytes()) {
                return "available VRAM " + available + " < " + d.minAvailableVramBytes();
            }
            if (q.requiredVramBytes() > 0 && caps.totalMemoryBytes() > 0
                    && q.requiredVramBytes() + d.minAvailableVramBytes()
                    > caps.totalMemoryBytes()) {
                return "VRAM demand " + q.requiredVramBytes() + " + kernel "
                        + d.minAvailableVramBytes() + " exceeds total "
                        + caps.totalMemoryBytes();
            }
        }
        if (d.tier() == KernelTier.EXACT_ARCH) {
            if (d.targetProfile() == null || !d.targetProfile().isExactFor(caps)) {
                return "not exact architecture " + (d.targetProfile() == null
                        ? "unknown" : d.targetProfile().name());
            }
        } else if (d.tier() == KernelTier.COMPATIBLE_FAMILY) {
            if (d.targetProfile() == null || !d.targetProfile().isCompatibleFamilyFor(caps)) {
                return "not compatible family " + (d.targetProfile() == null
                        ? "unknown" : d.targetProfile().name());
            }
        } else if (d.tier() == KernelTier.GENERIC_CUDA) {
            if (!caps.isAtLeast(d.minComputeCapabilityMajor(),
                    d.minComputeCapabilityMinor())) {
                return "device CC " + caps.computeCapabilityMajor() + "."
                        + caps.computeCapabilityMinor() + " < generic kernel minimum "
                        + d.minComputeCapabilityMajor() + "."
                        + d.minComputeCapabilityMinor();
            }
        }
        // Architecture-tier kernels still require the declared minimum CC.
        if ((d.tier() == KernelTier.EXACT_ARCH || d.tier() == KernelTier.COMPATIBLE_FAMILY)
                && !caps.isAtLeast(d.minComputeCapabilityMajor(), d.minComputeCapabilityMinor())) {
            return "device CC below declared minimum";
        }
        return null;
    }

    private record Candidate(KernelDescriptor descriptor, int specificity) {
        private static final Comparator<Candidate> ORDER =
                Comparator.comparingInt((Candidate c) -> c.descriptor.tier().rank())
                        .thenComparing(Comparator.comparingInt(
                                (Candidate c) -> c.descriptor.priority()).reversed())
                        .thenComparing(Comparator.comparingInt(
                                (Candidate c) -> c.specificity).reversed())
                        .thenComparing(c -> c.descriptor.id());
    }

    /** Thrown by {@link #selectRequired} when no CUDA kernel satisfies the plan. */
    public static final class KernelUnavailableException extends IllegalStateException {
        private static final long serialVersionUID = 1L;
        private final transient KernelSelection selection;

        public KernelUnavailableException(String message, KernelSelection selection) {
            super(message);
            this.selection = selection;
        }

        public KernelSelection selection() {
            return selection;
        }
    }
}
