package ai.enr.compute.cuda;

import org.junit.jupiter.api.Test;

import java.util.HashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/** GPU capability detection tests using both a fake driver probe and the real driver. */
class GpuCapabilityDetectionTest {

    private static final class FakeProbe implements GpuDetector.Probe {
        boolean driverAvailable = true;
        int initRc = CudaDriver.CUDA_SUCCESS;
        int driverVersion = 13020;
        int deviceCount = 1;
        String deviceName = "Mock GPU";
        long totalMemory = 8L << 30;
        final Map<Integer, Integer> attributes = new HashMap<>();

        FakeProbe() {
            attributes.put(CudaDriver.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, 12);
            attributes.put(CudaDriver.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, 0);
            attributes.put(CudaDriver.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, 70);
            attributes.put(CudaDriver.CU_DEVICE_ATTRIBUTE_WARP_SIZE, 32);
            attributes.put(CudaDriver.CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, 1024);
            attributes.put(CudaDriver.CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, 1536);
            attributes.put(CudaDriver.CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR, 24);
            attributes.put(CudaDriver.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, 49152);
            attributes.put(CudaDriver.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, 101376);
            attributes.put(CudaDriver.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, 102400);
            attributes.put(CudaDriver.CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK, 65536);
            attributes.put(CudaDriver.CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR, 65536);
            attributes.put(CudaDriver.CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, 48 << 20);
            attributes.put(CudaDriver.CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT, 2);
        }

        @Override
        public boolean driverAvailable() {
            return driverAvailable;
        }

        @Override
        public int init() {
            return initRc;
        }

        @Override
        public int driverCudaVersion() {
            return driverVersion;
        }

        @Override
        public int deviceCount() {
            return deviceCount;
        }

        @Override
        public int device(int ordinal) {
            return ordinal >= 0 && ordinal < deviceCount ? 100 + ordinal : -1;
        }

        @Override
        public String deviceName(int device) {
            return deviceName;
        }

        @Override
        public long totalMemory(int device) {
            return totalMemory;
        }

        @Override
        public int attribute(int attribute, int device) {
            Integer value = attributes.get(attribute);
            if (value == null) {
                throw new IllegalStateException("missing mock attribute " + attribute);
            }
            return value;
        }
    }

    @Test
    void missingDriverReturnsUnavailableCapabilities() {
        FakeProbe probe = new FakeProbe();
        probe.driverAvailable = false;
        GpuCapabilities caps = GpuDetector.detect(probe, 0);
        assertFalse(caps.available());
        assertFalse(caps.hardwareSupported());
        assertTrue(caps.hardwareReason().contains("libcuda"));
        assertEquals(GpuProfile.UNKNOWN, caps.profile());
        assertEquals(0L, caps.totalMemoryBytes());
    }

    @Test
    void initializationFailureAndZeroDevicesReturnUnavailable() {
        FakeProbe failing = new FakeProbe();
        failing.initRc = 999;
        GpuCapabilities init = GpuDetector.detect(failing, 0);
        assertFalse(init.available());
        assertTrue(init.hardwareReason().contains("cuInit failed: 999"));

        FakeProbe noDevices = new FakeProbe();
        noDevices.deviceCount = 0;
        GpuCapabilities none = GpuDetector.detect(noDevices, 0);
        assertFalse(none.available());
        assertTrue(none.hardwareReason().contains("no CUDA devices"));

        FakeProbe oneDevice = new FakeProbe();
        GpuCapabilities range = GpuDetector.detect(oneDevice, 2);
        assertFalse(range.available());
        assertTrue(range.hardwareReason().contains("out of range"));
    }

    @Test
    void sm120PropertiesAreReadFromDriverAttributes() {
        FakeProbe probe = new FakeProbe();
        GpuCapabilities caps = GpuDetector.detect(probe, 0);
        assertTrue(caps.available());
        assertTrue(caps.hardwareSupported());
        assertTrue(caps.toolkitSupported());
        assertTrue(caps.toolkitReason().contains("8.8"));
        assertEquals(0, caps.deviceIndex());
        assertEquals("Mock GPU", caps.deviceName());
        assertEquals(12, caps.computeCapabilityMajor());
        assertEquals(0, caps.computeCapabilityMinor());
        assertEquals(GpuProfile.BLACKWELL_SM120, caps.profile());
        assertEquals("blackwell", caps.family());
        assertEquals("sm_120", caps.compileTarget());
        assertEquals(70, caps.smCount());
        assertEquals(32, caps.warpSize());
        assertEquals(1024, caps.maxThreadsPerBlock());
        assertEquals(1536, caps.maxThreadsPerMultiProcessor());
        assertEquals(24, caps.maxBlocksPerMultiProcessor());
        assertEquals(101376, caps.effectiveMaxSharedMemoryPerBlock());
        assertEquals(48 << 20, caps.l2CacheSizeBytes());
        assertEquals("13.2", caps.driverVersionString());
        assertTrue(caps.supportsFp16());
        assertTrue(caps.supportsFp16TensorCores());
        assertTrue(caps.supportsInt8TensorCores());
        assertTrue(caps.supportsDp4a());
        assertTrue(caps.supportsBf16());
        assertTrue(caps.supportsCudaGraphs());
    }

    @Test
    void toolkitSupportIsSeparateFromHardwareSupport() {
        FakeProbe probe = new FakeProbe();
        probe.driverVersion = 12080; // CUDA 12.8 < required 12.9 for bundled PTX 8.8
        GpuCapabilities caps = GpuDetector.detect(probe, 0);
        assertTrue(caps.available(), "hardware must remain detected");
        assertFalse(caps.toolkitSupported(), "driver cannot satisfy bundled PTX ISA");
        assertTrue(caps.toolkitReason().contains("12.8"));
        assertTrue(caps.toolkitReason().contains("12.9"));
    }

    @Test
    void factoryFullyOperationalProbeHasNoRuntimeReadinessYet() {
        FakeProbe probe = new FakeProbe();
        GpuCapabilities caps = GpuDetector.detect(probe, 0);
        KernelRegistry registry = KernelRegistry.builtins(false);
        KernelQuery q = KernelQuery.builder(KernelOp.MATMUL_F32)
                .inDim(128).outDim(128).seqLen(1).build();
        KernelSelection selection = registry.select(caps, q);
        assertTrue(selection.available());
        assertEquals("generic.matmul_f32", selection.kernelId());
    }

    @Test
    void profileFamilyCompatibilityAllowsFamilyFallbackNotExactMatch() {
        GpuCapabilities sm121 = GpuCapabilities.builder()
                .hardwareSupported(true).deviceIndex(0).deviceName("Mock 12.1")
                .computeCapability(12, 1).totalMemoryBytes(8L << 30)
                .smCount(70).warpSize(32).driverCudaVersion(13020)
                .toolkitSupported(true, "ok").build();
        assertEquals(GpuProfile.GENERIC_CUDA, sm121.profile());
        assertEquals("blackwell", sm121.family());
        assertFalse(GpuProfile.BLACKWELL_SM120.isExactFor(sm121));
        assertTrue(GpuProfile.BLACKWELL_SM120.isCompatibleFamilyFor(sm121));
        assertTrue(sm121.isAtLeast(12, 0));
    }

    @Test
    void featureFlagsFollowVerifiedComputeCapability() {
        GpuCapabilities sm52 = GpuCapabilities.builder()
                .hardwareSupported(true).deviceIndex(0).deviceName("Maxwell")
                .computeCapability(5, 2).totalMemoryBytes(1L << 30)
                .smCount(10).warpSize(32).driverCudaVersion(13020)
                .toolkitSupported(true, "ok").build();
        assertFalse(sm52.supportsFp16(), "FP16 requires compute capability 5.3");
        assertFalse(sm52.supportsFp16TensorCores());
        assertFalse(sm52.supportsInt8TensorCores());
        assertFalse(sm52.supportsDp4a());
        assertFalse(sm52.supportsBf16());
        assertTrue(sm52.supportsCudaGraphs(), "graphs are a runtime feature with modern driver");

        GpuCapabilities sm75 = GpuCapabilities.builder()
                .hardwareSupported(true).deviceIndex(0).deviceName("Turing")
                .computeCapability(7, 5).totalMemoryBytes(4L << 30)
                .smCount(30).warpSize(32).driverCudaVersion(13020)
                .toolkitSupported(true, "ok").build();
        assertTrue(sm75.supportsFp16());
        assertTrue(sm75.supportsFp16TensorCores());
        assertTrue(sm75.supportsDp4a());
        assertFalse(sm75.supportsInt8TensorCores());
        assertFalse(sm75.supportsBf16());
        assertTrue(sm75.supportsCudaGraphs());
    }

    @Test
    void realDetectionReturnsVerifiedPropertiesOrExplicitUnavailability() {
        GpuCapabilities caps = GpuDetector.detect();
        if (caps.available()) {
            assertTrue(caps.totalMemoryBytes() > 0);
            assertFalse(caps.deviceName().isBlank());
            assertTrue(caps.computeCapabilityMajor() > 0);
            assertTrue(caps.warpSize() > 0);
            assertTrue(caps.driverCudaVersion() > 0);
            assertNotEquals(GpuProfile.UNKNOWN, caps.profile());
            System.out.println("Detected real GPU: " + caps.deviceName() + " "
                    + caps.compileTarget() + " profile=" + caps.profile()
                    + " sm=" + caps.smCount() + " vramMB=" + (caps.totalMemoryBytes() >> 20)
                    + " driver=" + caps.driverVersionString()
                    + " toolkit=" + caps.toolkitSupported());
        } else {
            assertFalse(caps.hardwareReason().isBlank(),
                    "no-GPU environment must report a reason");
        }
    }
}
