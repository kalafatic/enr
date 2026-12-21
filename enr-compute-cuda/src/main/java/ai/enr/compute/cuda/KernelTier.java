package ai.enr.compute.cuda;

/**
 * Selection fallback hierarchy. Lower rank is preferred; a selection may only
 * end at {@link #EXISTING_FALLBACK} when no CUDA kernel is eligible, and that
 * outcome is always explicit (never a silent CPU substitution inside the
 * registry).
 */
public enum KernelTier {
    /** Kernel compiled/tuned for the exact detected compute capability. */
    EXACT_ARCH(0),
    /** Kernel for another capability in the same architecture family. */
    COMPATIBLE_FAMILY(1),
    /** Existing generic CUDA kernel, validated against its minimum capability. */
    GENERIC_CUDA(2),
    /** Existing supported execution path (caller decides; may be CPU or token-by-token). */
    EXISTING_FALLBACK(3);

    private final int rank;

    KernelTier(int rank) {
        this.rank = rank;
    }

    public int rank() {
        return rank;
    }
}
