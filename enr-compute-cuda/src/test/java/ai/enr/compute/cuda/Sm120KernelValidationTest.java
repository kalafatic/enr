package ai.enr.compute.cuda;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Numerical parity, determinism, lifecycle, concurrency, selection and CUDA
 * graph compatibility for the isolated SM120 Q8_0 kernels against the generic
 * CUDA reference (and CPU where applicable).
 */
class Sm120KernelValidationTest {

    private static final int Q8_0 = GgufQuant.GGML_TYPE_Q8_0;

    private static float halfToFloat(short h) {
        int sign = (h & 0x8000) << 16;
        int exp = (h >> 10) & 0x1f;
        int mant = h & 0x3ff;
        int bits;
        if (exp == 0) {
            if (mant == 0) {
                bits = sign;
            } else {
                exp = 127 - 15 + 1;
                while ((mant & 0x400) == 0) {
                    mant <<= 1;
                    exp--;
                }
                mant &= 0x3ff;
                bits = sign | (exp << 23) | (mant << 13);
            }
        } else if (exp == 0x1f) {
            bits = sign | 0x7f800000 | (mant << 13);
        } else {
            bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
        }
        return Float.intBitsToFloat(bits);
    }

    private static short floatToHalf(float f) {
        int bits = Float.floatToRawIntBits(f);
        int sign = (bits >>> 16) & 0x8000;
        int exp = (bits >>> 23) & 0xff;
        int mant = bits & 0x7fffff;
        if (exp == 0xff) {
            return (short) (sign | 0x7c00 | (mant != 0 ? 0x200 : 0));
        }
        int e = exp - 127 + 15;
        if (e >= 0x1f) {
            return (short) (sign | 0x7c00);
        }
        if (e <= 0) {
            if (e < -10) {
                return (short) sign;
            }
            mant |= 0x800000;
            int shift = 14 - e;
            int rounded = (mant >>> shift) + ((mant >>> (shift - 1)) & 1);
            return (short) (sign | rounded);
        }
        int rounded = (mant >>> 13) + ((mant >>> 12) & 1);
        if (rounded > 0x3ff) {
            e++;
            rounded = 0;
        }
        return (short) (sign | (e << 10) | rounded);
    }

    private static final class SplitWeight {
        final byte[] data;
        final byte[] scales;
        final byte[] combined;
        final int in;
        final int out;

        SplitWeight(int in, int out, long seed) {
            this.in = in;
            this.out = out;
            int blocks = in / 32;
            data = new byte[out * in];
            scales = new byte[out * blocks * 2];
            Random rnd = new Random(seed);
            rnd.nextBytes(data);
            for (int r = 0; r < out; r++) {
                for (int b = 0; b < blocks; b++) {
                    // Valid normal fp16 scales to keep output finite.
                    float d = 0.001f + rnd.nextFloat() * 0.02f;
                    short hs = floatToHalf(d);
                    int p = (r * blocks + b) * 2;
                    scales[p] = (byte) (hs & 0xff);
                    scales[p + 1] = (byte) ((hs >> 8) & 0xff);
                }
            }
            combined = new byte[data.length + scales.length];
            System.arraycopy(data, 0, combined, 0, data.length);
            System.arraycopy(scales, 0, combined, data.length, scales.length);
        }
    }

    private static float[] randomVector(Random rnd, int n) {
        float[] x = new float[n];
        for (int i = 0; i < n; i++) {
            x[i] = (float) rnd.nextGaussian();
        }
        return x;
    }

    private static double cpuDot(SplitWeight w, float[] x, int row) {
        int blocks = w.in / 32;
        int p = row * blocks;
        double expect = 0.0;
        for (int b = 0; b < blocks; b++) {
            short hs = (short) ((w.scales[(p + b) * 2] & 0xff)
                    | ((w.scales[(p + b) * 2 + 1] << 8) & 0xff00));
            float d = halfToFloat(hs);
            double sum = 0.0;
            for (int k = 0; k < 32; k++) {
                sum += w.data[row * w.in + b * 32 + k] * (double) x[b * 32 + k];
            }
            expect += d * sum;
        }
        return expect;
    }

    @Test
    void sm120SelectionAndModuleStateReflectValidatedConfiguration() {
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        try {
            cuda.ensureFusedReady();
            KernelSelection selection = cuda.planQuantMatvec(Q8_0, 4096, 4096);
            assertEquals(KernelSelection.class, selection.getClass());
            if (cuda.capabilities().profile() == GpuProfile.BLACKWELL_SM120
                    && KernelRegistry.sm120DefaultEnabled()
                    && cuda.sm120ModuleAvailable()) {
                assertEquals("sm120.gemv_q8_0_split_exact", selection.kernelId());
                assertEquals(KernelTier.EXACT_ARCH, selection.tier());
                assertTrue(cuda.fnSm120GemvQ8_0SplitExact() != 0L);
            } else if (cuda.capabilities().profile() == GpuProfile.BLACKWELL_SM120) {
                assertEquals("generic.gemv_q8_0_split_exact", selection.kernelId());
                assertEquals(KernelTier.GENERIC_CUDA, selection.tier());
            } else {
                assertNotEquals(KernelTier.EXACT_ARCH, selection.tier());
            }
            KernelSelection small = cuda.planQuantMatvec(Q8_0, 512, 128);
            if (cuda.capabilities().profile() == GpuProfile.BLACKWELL_SM120) {
                assertEquals("generic.gemv_q8_0_split_exact", small.kernelId());
            }
            GpuSupportStatus status = cuda.supportStatus();
            assertTrue(status.hardwareSupported());
            assertTrue(status.toolkitSupported());
            assertTrue(status.runtimeReady());
            assertTrue(status.kernelSupported());
        } finally {
            cuda.close();
        }
    }

    @Test
    void sm120DecodeKernelMatchesGenericBitExactlyAcrossShapes() {
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        try {
            cuda.ensureFusedReady();
            Assumptions.assumeTrue(cuda.fnSm120GemvQ8_0SplitExact() != 0L,
                    "SM120 kernel module unavailable on this device/build");
            Random rnd = new Random(91);
            int[][] shapes = {{1280, 97}, {1120, 63}, {512, 128}, {4096, 127}, {2048, 64}};
            for (int[] sh : shapes) {
                int in = sh[0], out = sh[1];
                SplitWeight w = new SplitWeight(in, out, 1000L + in * 31L + out);
                float[] x = randomVector(rnd, in);
                long xp = cuda.uploadRawFloats(x);
                long wp = cuda.uploadRawBytes(w.combined);
                long yG = cuda.allocateDevice((long) out * 4L);
                long yS = cuda.allocateDevice((long) out * 4L);
                try {
                    long[] ptrsG = {xp, wp, wp + w.data.length, yG};
                    long[] ptrsS = {xp, wp, wp + w.data.length, yS};
                    int[] ints = {in, out};
                    int grid = (out + 7) / 8;
                    cuda.launchRaw(cuda.fnGemvQ8_0SplitExact(), ptrsG, ints, grid, 1, 256, 1, 0);
                    cuda.launchRaw(cuda.fnSm120GemvQ8_0SplitExact(), ptrsS, ints, grid, 1, 256, 1, 0);
                    cuda.syncDevice();
                    float[] ref = cuda.downloadFloats(yG, out);
                    float[] got = cuda.downloadFloats(yS, out);
                    assertArrayEquals(ref, got, 0.0f,
                            "SM120 decode kernel not bit-exact for in=" + in + " out=" + out);
                    for (int r : new int[]{0, out - 1, out / 2}) {
                        double expected = cpuDot(w, x, r);
                        assertEquals((float) expected, ref[r],
                                1e-3f * Math.max(1f, Math.abs((float) expected)),
                                "generic kernel differs from CPU row " + r);
                        assertEquals((float) expected, got[r],
                                1e-3f * Math.max(1f, Math.abs((float) expected)),
                                "SM120 kernel differs from CPU row " + r);
                    }
                    // Repeated execution must be deterministic.
                    long yS2 = cuda.allocateDevice((long) out * 4L);
                    try {
                        long[] ptrs2 = {xp, wp, wp + w.data.length, yS2};
                        cuda.launchRaw(cuda.fnSm120GemvQ8_0SplitExact(), ptrs2, ints,
                                grid, 1, 256, 1, 0);
                        cuda.syncDevice();
                        assertArrayEquals(got, cuda.downloadFloats(yS2, out), 0.0f);
                    } finally {
                        cuda.freeDevicePtr(yS2, (long) out * 4L);
                    }
                } finally {
                    cuda.freeDevicePtr(xp, (long) in * 4L);
                    cuda.freeDevicePtr(wp, w.combined.length);
                    cuda.freeDevicePtr(yG, (long) out * 4L);
                    cuda.freeDevicePtr(yS, (long) out * 4L);
                }
            }
        } finally {
            cuda.close();
        }
    }

    @Test
    void sm120BatchKernelMatchesGenericBitExactly() {
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        try {
            cuda.ensureFusedReady();
            Assumptions.assumeTrue(cuda.fnSm120GemvQ8_0BatchExactSplit() != 0L,
                    "SM120 kernel module unavailable");
            Random rnd = new Random(123);
            int[][] shapes = {{1280, 63, 9}, {2048, 97, 17}, {512, 128, 3}};
            for (int[] sh : shapes) {
                int in = sh[0], out = sh[1], seq = sh[2];
                SplitWeight w = new SplitWeight(in, out, 2000L + in + out + seq);
                float[] x = randomVector(rnd, seq * in);
                long xp = cuda.uploadRawFloats(x);
                long wp = cuda.uploadRawBytes(w.combined);
                long yG = cuda.allocateDevice((long) seq * out * 4L);
                long yS = cuda.allocateDevice((long) seq * out * 4L);
                try {
                    int[] ints = {in, out, seq};
                    int grid = (out + 7) / 8;
                    cuda.launchRaw(cuda.fnGemvQ8_0BatchExactSplit(),
                            new long[]{xp, wp, wp + w.data.length, yG}, ints, grid, 1, 256, 1, 0);
                    cuda.launchRaw(cuda.fnSm120GemvQ8_0BatchExactSplit(),
                            new long[]{xp, wp, wp + w.data.length, yS}, ints, grid, 1, 256, 1, 0);
                    cuda.syncDevice();
                    float[] ref = cuda.downloadFloats(yG, seq * out);
                    float[] got = cuda.downloadFloats(yS, seq * out);
                    assertArrayEquals(ref, got, 0.0f,
                            "SM120 batch kernel not bit-exact for in=" + in + " out=" + out
                                    + " seq=" + seq);
                    for (float v : got) {
                        assertTrue(Float.isFinite(v));
                    }
                } finally {
                    cuda.freeDevicePtr(xp, (long) x.length * 4L);
                    cuda.freeDevicePtr(wp, w.combined.length);
                    cuda.freeDevicePtr(yG, (long) seq * out * 4L);
                    cuda.freeDevicePtr(yS, (long) seq * out * 4L);
                }
            }
        } finally {
            cuda.close();
        }
    }

    @Test
    void backendMatmulQuantizedUsesSelectedKernelAndMatchesCpu() {
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        CpuBackend cpu = new CpuBackend();
        try {
            cuda.ensureFusedReady();
            Random rnd = new Random(55);
            int in = 2048, out = 1024, seq = 1;
            byte[] raw = quantizeQ8_0(randomVector(rnd, out * in), in, out);
            QuantizedWeight qw = new QuantizedWeight(Q8_0, out, in, raw);
            FloatTensor x = FloatTensor.of(randomVector(rnd, seq * in), seq, in);
            float[] expected = cpu.matmulQuantized(x, qw).data();
            float[] actual = cuda.matmulQuantized(x, qw).data();
            assertEquals(expected.length, actual.length);
            float maxDiff = 0f;
            for (int i = 0; i < expected.length; i++) {
                maxDiff = Math.max(maxDiff, Math.abs(expected[i] - actual[i]));
            }
            assertTrue(maxDiff <= 1e-3f, "Q8_0 decode differs from CPU: " + maxDiff);
            KernelSelection selection = cuda.planQuantMatvec(Q8_0, in, out);
            assertTrue(selection.available());
            if (cuda.capabilities().profile() == GpuProfile.BLACKWELL_SM120
                    && cuda.sm120ModuleAvailable()) {
                assertEquals("sm120.gemv_q8_0_split_exact", selection.kernelId());
            }
        } finally {
            cuda.close();
            cpu.close();
        }
        // Fresh backend: plain float matmul allocations are fully released.
        CudaBackend lifecycle = new CudaBackend();
        Assumptions.assumeTrue(lifecycle.deviceInfo().available(), "CUDA unavailable");
        try {
            Random rnd = new Random(56);
            FloatTensor a = FloatTensor.of(randomVector(rnd, 128 * 128), 128, 128);
            FloatTensor b = FloatTensor.of(randomVector(rnd, 128 * 128), 128, 128);
            lifecycle.matmul(a, b);
            assertEquals(0L, lifecycle.allocatedVramBytes(), "float op VRAM leak");
        } finally {
            lifecycle.close();
        }
    }

    @Test
    void concurrentQ8_0MatvecExecutionIsCorrectAndDoesNotLeak() throws Exception {
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        CpuBackend cpu = new CpuBackend();
        ExecutorService pool = Executors.newFixedThreadPool(4);
        try {
            cuda.ensureFusedReady();
            int in = 2048, out = 1024;
            Random seed = new Random(77);
            List<QuantizedWeight> weights = new ArrayList<>();
            List<FloatTensor> inputs = new ArrayList<>();
            List<float[]> expected = new ArrayList<>();
            for (int t = 0; t < 4; t++) {
                byte[] raw = quantizeQ8_0(randomVector(seed, out * in), in, out);
                QuantizedWeight qw = new QuantizedWeight(Q8_0, out, in, raw);
                FloatTensor x = FloatTensor.of(randomVector(seed, in), 1, in);
                weights.add(qw);
                inputs.add(x);
                expected.add(cpu.matmulQuantized(x, qw).data());
            }
            CountDownLatch ready = new CountDownLatch(4);
            CountDownLatch go = new CountDownLatch(1);
            List<Future<float[]>> results = new ArrayList<>();
            for (int t = 0; t < 4; t++) {
                final int idx = t;
                results.add(pool.submit(() -> {
                    ready.countDown();
                    assertTrue(go.await(10, TimeUnit.SECONDS));
                    return cuda.matmulQuantized(inputs.get(idx), weights.get(idx)).data();
                }));
            }
            assertTrue(ready.await(10, TimeUnit.SECONDS));
            go.countDown();
            for (int t = 0; t < 4; t++) {
                float[] got = results.get(t).get(30, TimeUnit.SECONDS);
                float[] exp = expected.get(t);
                float maxDiff = 0f;
                for (int i = 0; i < exp.length; i++) {
                    maxDiff = Math.max(maxDiff, Math.abs(exp[i] - got[i]));
                }
                assertTrue(maxDiff <= 1e-3f, "concurrent thread " + t + " diff " + maxDiff);
            }
        } finally {
            pool.shutdownNow();
            cuda.close();
            cpu.close();
            // Close releases all backend-owned allocations.
            assertEquals(0L, cuda.allocatedVramBytes());
        }
    }

    @Test
    void selectedKernelIsCudaGraphCompatible() throws Throwable {
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        try {
            cuda.ensureFusedReady();
            Assumptions.assumeTrue(cuda.cudaGraphsAvailable(), "CUDA graphs unavailable");
            int in = 2048, out = 1024;
            SplitWeight w = new SplitWeight(in, out, 4000L);
            float[] x = randomVector(new Random(5), in);
            long xp = cuda.uploadRawFloats(x);
            long wp = cuda.uploadRawBytes(w.combined);
            long yDirect = cuda.allocateDevice((long) out * 4L);
            long yGraph = cuda.allocateDevice((long) out * 4L);
            long exec = 0L;
            try {
                long fn = cuda.q8_0DecodeFunction(in, out);
                long[] directPtrs = {xp, wp, wp + w.data.length, yDirect};
                long[] graphPtrs = {xp, wp, wp + w.data.length, yGraph};
                int[] ints = {in, out};
                int grid = (out + 7) / 8;
                cuda.launchRaw(fn, directPtrs, ints, grid, 1, 256, 1, 0);
                cuda.syncDevice();
                cuda.beginGraphCapture();
                cuda.launchRaw(fn, graphPtrs, ints, grid, 1, 256, 1, 0);
                exec = cuda.endGraphCapture();
                cuda.syncDevice();
                CudaDriver.cuGraphLaunch(exec, 0L);
                cuda.syncDevice();
                assertArrayEquals(cuda.downloadFloats(yDirect, out),
                        cuda.downloadFloats(yGraph, out), 0.0f,
                        "CUDA graph replay output differs from direct launch");
            } finally {
                if (exec != 0L) {
                    cuda.destroyGraph(exec);
                }
                cuda.freeDevicePtr(xp, (long) in * 4L);
                cuda.freeDevicePtr(wp, w.combined.length);
                cuda.freeDevicePtr(yDirect, (long) out * 4L);
                cuda.freeDevicePtr(yGraph, (long) out * 4L);
            }
            assertEquals(0, cuda.activeGraphCount());
        } finally {
            cuda.close();
        }
    }

    private static byte[] quantizeQ8_0(float[] w, int in, int out) {
        int blocksPerRow = in / 32;
        byte[] raw = new byte[out * blocksPerRow * 34];
        int p = 0;
        for (int r = 0; r < out; r++) {
            for (int b = 0; b < blocksPerRow; b++) {
                float maxAbs = 0f;
                for (int k = 0; k < 32; k++) {
                    maxAbs = Math.max(maxAbs, Math.abs(w[r * in + b * 32 + k]));
                }
                float d = maxAbs == 0f ? 1f : maxAbs / 127f;
                short h = floatToHalf(d);
                raw[p++] = (byte) (h & 0xff);
                raw[p++] = (byte) ((h >> 8) & 0xff);
                for (int k = 0; k < 32; k++) {
                    int q = Math.round(w[r * in + b * 32 + k] / d);
                    raw[p++] = (byte) Math.max(-128, Math.min(127, q));
                }
            }
        }
        return raw;
    }
}
