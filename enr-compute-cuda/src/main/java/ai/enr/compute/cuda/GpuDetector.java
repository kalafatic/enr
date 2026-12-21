package ai.enr.compute.cuda;

import java.io.IOException;
import java.io.InputStream;
import java.lang.foreign.Arena;
import java.nio.charset.StandardCharsets;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * CUDA capability discovery using verified driver queries only.
 *
 * <p>Detection does not create a context, does not load modules and does not
 * allocate device memory. It also validates that the installed driver supports
 * the PTX ISA version used by the bundled kernel resources, keeping hardware
 * capability separate from toolkit/driver compatibility.</p>
 */
public final class GpuDetector {

    /** Bundled PTX resources; headers are inspected, never compiled during discovery. */
    private static final String[] BUNDLED_PTX_RESOURCES = {
            "/ai/enr/compute/cuda/enr_kernels.ptx",
            "/ai/enr/compute/cuda/enr_quant_kernels.ptx",
            "/ai/enr/compute/cuda/fused_kernels.ptx",
            "/ai/enr/compute/cuda/enr_hybrid_kernels.ptx",
            "/ai/enr/compute/cuda/enr_prefill_kernels.ptx",
            "/ai/enr/compute/cuda/enr_sm120_kernels.ptx"
    };

    private static final Pattern PTX_VERSION = Pattern.compile("\\.version\\s+(\\d+)\\.(\\d+)");

    private static final int MAX_HEADER_BYTES = 1024;

    private GpuDetector() {
    }

    /** Real driver-backed probe, also used by tests to inject failure scenarios. */
    interface Probe {
        boolean driverAvailable();

        int init() throws Throwable;

        int driverCudaVersion() throws Throwable;

        int deviceCount() throws Throwable;

        int device(int ordinal) throws Throwable;

        String deviceName(int device) throws Throwable;

        long totalMemory(int device) throws Throwable;

        int attribute(int attribute, int device) throws Throwable;
    }

    private static final class RealProbe implements Probe {
        @Override
        public boolean driverAvailable() {
            return CudaDriver.available();
        }

        @Override
        public int init() throws Throwable {
            return CudaDriver.cuInit(0);
        }

        @Override
        public int driverCudaVersion() throws Throwable {
            try (Arena arena = Arena.ofConfined()) {
                return CudaDriver.cuDriverGetVersion(arena);
            }
        }

        @Override
        public int deviceCount() throws Throwable {
            try (Arena arena = Arena.ofConfined()) {
                return CudaDriver.cuDeviceGetCount(arena);
            }
        }

        @Override
        public int device(int ordinal) throws Throwable {
            try (Arena arena = Arena.ofConfined()) {
                return CudaDriver.cuDeviceGet(arena, ordinal);
            }
        }

        @Override
        public String deviceName(int device) throws Throwable {
            try (Arena arena = Arena.ofConfined()) {
                return CudaDriver.cuDeviceGetName(arena, device);
            }
        }

        @Override
        public long totalMemory(int device) throws Throwable {
            try (Arena arena = Arena.ofConfined()) {
                return CudaDriver.cuDeviceTotalMem(arena, device);
            }
        }

        @Override
        public int attribute(int attribute, int device) throws Throwable {
            try (Arena arena = Arena.ofConfined()) {
                return CudaDriver.cuDeviceGetAttribute(arena, attribute, device);
            }
        }
    }

    /** Detects the default CUDA device (ordinal 0). */
    public static GpuCapabilities detect() {
        return detect(0);
    }

    /** Detects the requested CUDA device without allocating device memory. */
    public static GpuCapabilities detect(int deviceIndex) {
        try {
            return detect(new RealProbe(), deviceIndex);
        } catch (Throwable t) {
            return GpuCapabilities.unavailable("GPU detection failed: " + t.getMessage());
        }
    }

    static GpuCapabilities detect(Probe probe, int deviceIndex) {
        try {
            if (!probe.driverAvailable()) {
                return GpuCapabilities.unavailable("libcuda.so.1 not found");
            }
            int initRc;
            try {
                initRc = probe.init();
            } catch (Throwable t) {
                return GpuCapabilities.unavailable("cuInit failed: " + t.getMessage());
            }
            if (initRc != CudaDriver.CUDA_SUCCESS) {
                return GpuCapabilities.unavailable("cuInit failed: " + initRc);
            }
            int driverVersion;
            try {
                driverVersion = probe.driverCudaVersion();
            } catch (Throwable t) {
                return GpuCapabilities.unavailable("cuDriverGetVersion failed: " + t.getMessage());
            }
            int count;
            try {
                count = probe.deviceCount();
            } catch (Throwable t) {
                return GpuCapabilities.unavailable("cuDeviceGetCount failed: " + t.getMessage());
            }
            if (count <= 0) {
                return GpuCapabilities.unavailable("no CUDA devices");
            }
            if (deviceIndex < 0 || deviceIndex >= count) {
                return GpuCapabilities.unavailable("CUDA device ordinal " + deviceIndex
                        + " out of range (devices=" + count + ")");
            }
            int device;
            try {
                device = probe.device(deviceIndex);
            } catch (Throwable t) {
                return GpuCapabilities.unavailable("cuDeviceGet failed: " + t.getMessage());
            }
            if (device < 0) {
                return GpuCapabilities.unavailable("cuDeviceGet failed for ordinal " + deviceIndex);
            }
            String name;
            try {
                name = probe.deviceName(device);
            } catch (Throwable t) {
                return GpuCapabilities.unavailable("cuDeviceGetName failed: " + t.getMessage());
            }
            long totalMem;
            try {
                totalMem = probe.totalMemory(device);
            } catch (Throwable t) {
                return GpuCapabilities.unavailable("cuDeviceTotalMem failed: " + t.getMessage());
            }
            int major = requiredAttribute(probe, device,
                    CudaDriver.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, "compute capability major");
            if (major <= 0) {
                return GpuCapabilities.unavailable("compute capability unavailable");
            }
            int minor = requiredAttribute(probe, device,
                    CudaDriver.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, "compute capability minor");
            if (minor < 0) {
                return GpuCapabilities.unavailable("compute capability unavailable");
            }
            int smCount = attributeOrZero(probe, device,
                    CudaDriver.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
            int warpSize = attributeOrDefault(probe, device,
                    CudaDriver.CU_DEVICE_ATTRIBUTE_WARP_SIZE, 32);
            int maxThreadsPerBlock = attributeOrZero(probe, device,
                    CudaDriver.CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK);
            int maxThreadsPerSm = attributeOrZero(probe, device,
                    CudaDriver.CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR);
            int maxBlocksPerSm = attributeOrZero(probe, device,
                    CudaDriver.CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR);
            int sharedPerBlock = attributeOrZero(probe, device,
                    CudaDriver.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK);
            int sharedOptin = attributeOrZero(probe, device,
                    CudaDriver.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN);
            int sharedPerSm = attributeOrZero(probe, device,
                    CudaDriver.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR);
            int regsPerBlock = attributeOrZero(probe, device,
                    CudaDriver.CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK);
            int regsPerSm = attributeOrZero(probe, device,
                    CudaDriver.CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR);
            int l2 = attributeOrZero(probe, device,
                    CudaDriver.CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE);
            int asyncEngines = attributeOrZero(probe, device,
                    CudaDriver.CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT);

            PtxRequirement ptx = bundledPtxRequirement();
            boolean toolkitSupported = driverVersion > 0
                    && ptx.maxRequiredDriverVersion > 0
                    && driverVersion >= ptx.maxRequiredDriverVersion;
            String toolkitReason;
            if (driverVersion <= 0) {
                toolkitReason = "driver CUDA version unavailable";
            } else if (ptx.maxRequiredDriverVersion <= 0) {
                toolkitReason = "bundled PTX resources unavailable";
            } else if (!toolkitSupported) {
                toolkitReason = "driver CUDA " + formatDriverVersion(driverVersion)
                        + " is older than bundled PTX requirement "
                        + formatDriverVersion(ptx.maxRequiredDriverVersion);
            } else {
                toolkitReason = "driver CUDA " + formatDriverVersion(driverVersion)
                        + " supports bundled PTX ISA " + ptx.maxVersion;
            }
            return GpuCapabilities.builder()
                    .hardwareSupported(true)
                    .deviceIndex(deviceIndex)
                    .deviceName(name == null || name.isBlank() ? "unknown" : name)
                    .computeCapability(major, minor)
                    .totalMemoryBytes(totalMem)
                    .smCount(smCount)
                    .warpSize(warpSize > 0 ? warpSize : 32)
                    .maxThreadsPerBlock(maxThreadsPerBlock)
                    .maxThreadsPerMultiProcessor(maxThreadsPerSm)
                    .maxBlocksPerMultiProcessor(maxBlocksPerSm)
                    .maxSharedMemoryPerBlock(sharedPerBlock)
                    .maxSharedMemoryPerBlockOptin(sharedOptin)
                    .maxSharedMemoryPerMultiProcessor(sharedPerSm)
                    .maxRegistersPerBlock(regsPerBlock)
                    .maxRegistersPerMultiProcessor(regsPerSm)
                    .l2CacheSizeBytes(l2)
                    .driverCudaVersion(driverVersion)
                    .asyncEngineCount(asyncEngines)
                    .toolkitSupported(toolkitSupported, toolkitReason)
                    .hardwareReason("")
                    .build();
        } catch (Throwable t) {
            return GpuCapabilities.unavailable("GPU detection failed: " + t.getMessage());
        }
    }

    private static int requiredAttribute(Probe probe, int device, int attribute, String name) {
        try {
            return probe.attribute(attribute, device);
        } catch (Throwable t) {
            throw new IllegalStateException(name + " query failed: " + t.getMessage(), t);
        }
    }

    private static int attributeOrZero(Probe probe, int device, int attribute) {
        return attributeOrDefault(probe, device, attribute, 0);
    }

    private static int attributeOrDefault(Probe probe, int device, int attribute, int fallback) {
        try {
            return probe.attribute(attribute, device);
        } catch (Throwable t) {
            return fallback;
        }
    }

    private static String formatDriverVersion(int version) {
        return (version / 1000) + "." + ((version % 1000) / 10);
    }

    private record PtxRequirement(String maxVersion, int maxRequiredDriverVersion) {
    }

    private static volatile PtxRequirement cachedPtxRequirement;

    private static PtxRequirement bundledPtxRequirement() {
        PtxRequirement cached = cachedPtxRequirement;
        if (cached != null) {
            return cached;
        }
        String maxVersion = "none";
        int maxRequired = 0;
        for (String resource : BUNDLED_PTX_RESOURCES) {
            String header = readHeader(resource);
            if (header == null) {
                continue;
            }
            Matcher versionMatcher = PTX_VERSION.matcher(header);
            if (!versionMatcher.find()) {
                continue;
            }
            // Only the base resource set is required; the optional SM120 resource
            // contributes when present without making older valid builds fail.
            int vMajor = Integer.parseInt(versionMatcher.group(1));
            int vMinor = Integer.parseInt(versionMatcher.group(2));
            int required = minDriverCudaVersionForPtx(vMajor, vMinor);
            if (required > maxRequired) {
                maxRequired = required;
                maxVersion = vMajor + "." + vMinor;
            }
        }
        PtxRequirement result = new PtxRequirement(maxVersion, maxRequired);
        cachedPtxRequirement = result;
        return result;
    }

    /**
     * Conservative mapping from PTX ISA version to the minimum CUDA driver
     * version that can load/module-compile that PTX. This is used only for the
     * toolkit-compatibility layer; actual module loading remains the runtime
     * verification.
     */
    static int minDriverCudaVersionForPtx(int major, int minor) {
        if (major < 7) {
            return 7000 + Math.max(0, major) * 1000 + minor * 10;
        }
        if (major == 7) {
            return 11000 + minor * 1000;
        }
        if (major == 8) {
            return switch (minor) {
                case 0 -> 12000;
                case 1 -> 12010;
                case 2 -> 12020;
                case 3 -> 12030;
                case 4 -> 12040;
                case 5 -> 12050;
                case 6 -> 12060;
                case 7 -> 12080;
                default -> 12090;
            };
        }
        return 13000 + Math.max(0, minor) * 10;
    }

    private static String readHeader(String resource) {
        try (InputStream in = GpuDetector.class.getResourceAsStream(resource)) {
            if (in == null) {
                return null;
            }
            byte[] bytes = in.readNBytes(MAX_HEADER_BYTES);
            return new String(bytes, StandardCharsets.UTF_8);
        } catch (IOException e) {
            return null;
        }
    }
}
