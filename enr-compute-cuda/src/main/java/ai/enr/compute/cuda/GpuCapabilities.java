package ai.enr.compute.cuda;

import java.util.Objects;

/**
 * Verified hardware and driver capabilities of one CUDA device.
 *
 * <p>Discovery never creates a CUDA context and never allocates device memory:
 * every value comes from {@code cuDeviceGetAttribute},
 * {@code cuDeviceTotalMem_v2}, {@code cuDeviceGetName} or
 * {@code cuDriverGetVersion}. Feature flags are derived from the verified
 * compute capability and driver version; they are not inferred from the model
 * name.</p>
 *
 * <p>Support is separated into layers so diagnostics never conflate them:</p>
 * <ul>
 *   <li><b>hardware</b> — a real CUDA device was found and its properties read
 *       ({@link #hardwareSupported()}, {@link #available()}).</li>
 *   <li><b>toolkit/driver</b> — the installed driver supports the PTX ISA used
 *       by the bundled kernels ({@link #toolkitSupported()}).</li>
 *   <li><b>kernel</b> — individual kernel descriptors are eligible on this
 *       hardware/toolkit ({@link KernelRegistry}); selection returns an explicit
 *       result and never silently selects a CPU implementation.</li>
 *   <li><b>runtime</b> — modules are loaded and function handles resolved on
 *       the backend ({@code CudaBackend.isReady()}).</li>
 * </ul>
 */
public record GpuCapabilities(
        boolean hardwareSupported,
        int deviceIndex,
        String deviceName,
        int computeCapabilityMajor,
        int computeCapabilityMinor,
        long totalMemoryBytes,
        int smCount,
        int warpSize,
        int maxThreadsPerBlock,
        int maxThreadsPerMultiProcessor,
        int maxBlocksPerMultiProcessor,
        int maxSharedMemoryPerBlock,
        int maxSharedMemoryPerBlockOptin,
        int maxSharedMemoryPerMultiProcessor,
        int maxRegistersPerBlock,
        int maxRegistersPerMultiProcessor,
        int l2CacheSizeBytes,
        int driverCudaVersion,
        int asyncEngineCount,
        boolean toolkitSupported,
        String hardwareReason,
        String toolkitReason) {

    public GpuCapabilities {
        Objects.requireNonNull(deviceName, "deviceName");
        hardwareReason = hardwareReason == null ? "" : hardwareReason;
        toolkitReason = toolkitReason == null ? "" : toolkitReason;
    }

    public static GpuCapabilities unavailable(String reason) {
        return new GpuCapabilities(false, -1, "unavailable", 0, 0, 0L, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, false,
                reason == null ? "CUDA unavailable" : reason,
                "CUDA unavailable");
    }

    public static Builder builder() {
        return new Builder();
    }

    /** Whether a CUDA device was detected. */
    public boolean available() {
        return hardwareSupported && deviceIndex >= 0 && computeCapabilityMajor > 0;
    }

    public boolean hardwareSupported() {
        return available();
    }

    public GpuProfile profile() {
        return available()
                ? GpuProfile.fromCapability(computeCapabilityMajor, computeCapabilityMinor)
                : GpuProfile.UNKNOWN;
    }

    public String family() {
        return available()
                ? GpuProfile.familyOf(computeCapabilityMajor, computeCapabilityMinor)
                : "unknown";
    }

    public boolean isAtLeast(int major, int minor) {
        return available()
                && (computeCapabilityMajor > major
                || (computeCapabilityMajor == major && computeCapabilityMinor >= minor));
    }

    public String compileTarget() {
        return available()
                ? "sm_" + computeCapabilityMajor + computeCapabilityMinor
                : "unavailable";
    }

    /** Driver CUDA version formatted as {@code MAJOR.MINOR}, e.g. {@code 13.2}. */
    public String driverVersionString() {
        return driverCudaVersion > 0
                ? (driverCudaVersion / 1000) + "." + ((driverCudaVersion % 1000) / 10)
                : "unknown";
    }

    public boolean supportsFp16() {
        return isAtLeast(5, 3);
    }

    public boolean supportsFp16TensorCores() {
        return isAtLeast(7, 0);
    }

    /** INT8 tensor-core MMA (mma.sync s8) as used by the MMQ prefill kernels. */
    public boolean supportsInt8TensorCores() {
        return isAtLeast(8, 0);
    }

    public boolean supportsDp4a() {
        return isAtLeast(6, 1);
    }

    public boolean supportsBf16() {
        return isAtLeast(8, 0);
    }

    public boolean supportsCudaGraphs() {
        return available() && isAtLeast(3, 5) && driverCudaVersion >= 10000;
    }

    public boolean supportsTensorCores() {
        return isAtLeast(7, 0);
    }

    /** Effective opt-in shared-memory limit for dynamic kernel launches. */
    public int effectiveMaxSharedMemoryPerBlock() {
        return maxSharedMemoryPerBlockOptin > 0
                ? maxSharedMemoryPerBlockOptin : maxSharedMemoryPerBlock;
    }

    public static final class Builder {
        private boolean hardwareSupported;
        private int deviceIndex = -1;
        private String deviceName = "unknown";
        private int major;
        private int minor;
        private long totalMemoryBytes;
        private int smCount;
        private int warpSize = 32;
        private int maxThreadsPerBlock;
        private int maxThreadsPerMultiProcessor;
        private int maxBlocksPerMultiProcessor;
        private int maxSharedMemoryPerBlock;
        private int maxSharedMemoryPerBlockOptin;
        private int maxSharedMemoryPerMultiProcessor;
        private int maxRegistersPerBlock;
        private int maxRegistersPerMultiProcessor;
        private int l2CacheSizeBytes;
        private int driverCudaVersion;
        private int asyncEngineCount;
        private boolean toolkitSupported;
        private String hardwareReason = "";
        private String toolkitReason = "";

        public Builder hardwareSupported(boolean value) {
            this.hardwareSupported = value;
            return this;
        }

        public Builder deviceIndex(int value) {
            this.deviceIndex = value;
            return this;
        }

        public Builder deviceName(String value) {
            this.deviceName = value == null ? "unknown" : value;
            return this;
        }

        public Builder computeCapability(int major, int minor) {
            this.major = major;
            this.minor = minor;
            return this;
        }

        public Builder totalMemoryBytes(long value) {
            this.totalMemoryBytes = value;
            return this;
        }

        public Builder smCount(int value) {
            this.smCount = value;
            return this;
        }

        public Builder warpSize(int value) {
            this.warpSize = value;
            return this;
        }

        public Builder maxThreadsPerBlock(int value) {
            this.maxThreadsPerBlock = value;
            return this;
        }

        public Builder maxThreadsPerMultiProcessor(int value) {
            this.maxThreadsPerMultiProcessor = value;
            return this;
        }

        public Builder maxBlocksPerMultiProcessor(int value) {
            this.maxBlocksPerMultiProcessor = value;
            return this;
        }

        public Builder maxSharedMemoryPerBlock(int value) {
            this.maxSharedMemoryPerBlock = value;
            return this;
        }

        public Builder maxSharedMemoryPerBlockOptin(int value) {
            this.maxSharedMemoryPerBlockOptin = value;
            return this;
        }

        public Builder maxSharedMemoryPerMultiProcessor(int value) {
            this.maxSharedMemoryPerMultiProcessor = value;
            return this;
        }

        public Builder maxRegistersPerBlock(int value) {
            this.maxRegistersPerBlock = value;
            return this;
        }

        public Builder maxRegistersPerMultiProcessor(int value) {
            this.maxRegistersPerMultiProcessor = value;
            return this;
        }

        public Builder l2CacheSizeBytes(int value) {
            this.l2CacheSizeBytes = value;
            return this;
        }

        public Builder driverCudaVersion(int value) {
            this.driverCudaVersion = value;
            return this;
        }

        public Builder asyncEngineCount(int value) {
            this.asyncEngineCount = value;
            return this;
        }

        public Builder toolkitSupported(boolean value, String reason) {
            this.toolkitSupported = value;
            this.toolkitReason = reason == null ? "" : reason;
            return this;
        }

        public Builder hardwareReason(String value) {
            this.hardwareReason = value == null ? "" : value;
            return this;
        }

        public GpuCapabilities build() {
            return new GpuCapabilities(hardwareSupported, deviceIndex, deviceName,
                    major, minor, totalMemoryBytes, smCount, warpSize,
                    maxThreadsPerBlock, maxThreadsPerMultiProcessor,
                    maxBlocksPerMultiProcessor, maxSharedMemoryPerBlock,
                    maxSharedMemoryPerBlockOptin, maxSharedMemoryPerMultiProcessor,
                    maxRegistersPerBlock, maxRegistersPerMultiProcessor,
                    l2CacheSizeBytes, driverCudaVersion, asyncEngineCount,
                    toolkitSupported, hardwareReason, toolkitReason);
        }
    }
}
