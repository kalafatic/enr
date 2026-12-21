package ai.enr.compute.cuda;

import java.util.List;

/**
 * Result of a planning-time kernel selection. A missing kernel is an explicit
 * {@link KernelTier#EXISTING_FALLBACK} outcome with a reason; the registry
 * never substitutes a CPU implementation silently.
 */
public record KernelSelection(KernelDescriptor kernel, KernelTier tier, String reason,
                             List<String> considered) {

    public KernelSelection {
        if (tier == null) {
            throw new IllegalArgumentException("tier is required");
        }
        considered = considered == null ? List.of() : List.copyOf(considered);
        reason = reason == null ? "" : reason;
    }

    public boolean available() {
        return kernel != null;
    }

    public boolean isFallback() {
        return kernel == null;
    }

    public String kernelId() {
        return kernel == null ? null : kernel.id();
    }
}
