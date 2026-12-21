package ai.enr.compute.cuda;

/**
 * GPU architecture profile derived from verified compute capability.
 *
 * <p>Profiles are used by the kernel registry to order kernel selection:
 * exact architecture first, then a compatible family, then generic CUDA.
 * Unknown compute capabilities still belong to a detected family where the
 * major architecture is known, so family-compatible kernels remain eligible
 * without pretending they are exact-architecture specializations.</p>
 */
public enum GpuProfile {
    BLACKWELL_SM120("blackwell", 12, 0, "sm_120"),
    BLACKWELL_SM100("blackwell", 10, 0, "sm_100"),
    HOPPER_SM90("hopper", 9, 0, "sm_90"),
    ADA_SM89("ada", 8, 9, "sm_89"),
    AMPERE_SM86("ampere", 8, 6, "sm_86"),
    AMPERE_SM80("ampere", 8, 0, "sm_80"),
    TURING_SM75("turing", 7, 5, "sm_75"),
    VOLTA_SM70("volta", 7, 0, "sm_70"),
    GENERIC_CUDA("generic", 0, 0, "generic"),
    UNKNOWN("unknown", 0, 0, "unknown");

    private final String family;
    private final int major;
    private final int minor;
    private final String target;

    GpuProfile(String family, int major, int minor, String target) {
        this.family = family;
        this.major = major;
        this.minor = minor;
        this.target = target;
    }

    public String family() {
        return family;
    }

    public int major() {
        return major;
    }

    public int minor() {
        return minor;
    }

    /** PTX target string for the profile, or {@code generic}/{@code unknown}. */
    public String target() {
        return target;
    }

    /** Exact profile for a compute capability, or {@link #GENERIC_CUDA} when unknown. */
    public static GpuProfile fromCapability(int major, int minor) {
        for (GpuProfile p : values()) {
            if (p != GENERIC_CUDA && p != UNKNOWN && p.major == major && p.minor == minor) {
                return p;
            }
        }
        return GENERIC_CUDA;
    }

    /** Architecture family for a compute capability (never returns {@code "unknown"}). */
    public static String familyOf(int major, int minor) {
        if (major == 12 || major == 10) {
            return "blackwell";
        }
        if (major == 9) {
            return "hopper";
        }
        if (major == 8 && minor == 9) {
            return "ada";
        }
        if (major == 8) {
            return "ampere";
        }
        if (major == 7 && minor >= 5) {
            return "turing";
        }
        if (major == 7) {
            return "volta";
        }
        return "generic";
    }

    /** True when this profile names the exact same compute capability as the device. */
    public boolean isExactFor(GpuCapabilities capabilities) {
        return capabilities != null
                && capabilities.available()
                && this != GENERIC_CUDA
                && this != UNKNOWN
                && this.major == capabilities.computeCapabilityMajor()
                && this.minor == capabilities.computeCapabilityMinor();
    }

    /**
     * True when this profile is a compatible family member: same detected
     * family and the device capability is at least the profile capability.
     */
    public boolean isCompatibleFamilyFor(GpuCapabilities capabilities) {
        return capabilities != null
                && capabilities.available()
                && this != GENERIC_CUDA
                && this != UNKNOWN
                && family.equals(capabilities.family())
                && capabilities.isAtLeast(major, minor);
    }
}
