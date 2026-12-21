package ai.enr.compute.cuda;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Controlled A/B microbenchmark of the isolated SM120 Q8_0 kernels against the
 * existing generic split-layout CUDA kernels. Gated by
 * {@code -Denr.gpu.benchmark=true} so normal test runs stay fast; correctness
 * (bit-exactness) is asserted on every measured shape, timing is reported for
 * the benchmark evidence and never asserted against host-scheduling jitter.
 */
@EnabledIfSystemProperty(named = "enr.gpu.benchmark", matches = "true")
class Sm120KernelBenchmarkTest {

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

    private static final class Weight {
        final int in;
        final int out;
        final byte[] combined;
        final int dataBytes;

        Weight(int in, int out, long seed) {
            this.in = in;
            this.out = out;
            int blocks = in / 32;
            byte[] data = new byte[out * in];
            byte[] scales = new byte[out * blocks * 2];
            Random rnd = new Random(seed);
            rnd.nextBytes(data);
            for (int r = 0; r < out; r++) {
                for (int b = 0; b < blocks; b++) {
                    float d = 0.001f + rnd.nextFloat() * 0.02f;
                    short hs = floatToHalf(d);
                    int p = (r * blocks + b) * 2;
                    scales[p] = (byte) (hs & 0xff);
                    scales[p + 1] = (byte) ((hs >> 8) & 0xff);
                }
            }
            dataBytes = data.length;
            combined = new byte[data.length + scales.length];
            System.arraycopy(data, 0, combined, 0, data.length);
            System.arraycopy(scales, 0, combined, data.length, scales.length);
        }
    }

    private static double timeMs(CudaBackend c, Runnable r, int warmup, int iters) throws Throwable {
        for (int i = 0; i < warmup; i++) {
            r.run();
        }
        c.syncDevice();
        long start = CudaDriver.cuEventCreate();
        long end = CudaDriver.cuEventCreate();
        try {
            CudaDriver.cuEventRecord(start, 0L);
            for (int i = 0; i < iters; i++) {
                r.run();
            }
            CudaDriver.cuEventRecord(end, 0L);
            c.syncDevice();
            return CudaDriver.cuEventElapsedTime(start, end) / iters;
        } finally {
            CudaDriver.cuEventDestroy(start);
            CudaDriver.cuEventDestroy(end);
        }
    }

    private static double median(double[] values) {
        double[] copy = values.clone();
        java.util.Arrays.sort(copy);
        return copy[copy.length / 2];
    }

    private static boolean fitsFreeMemory(CudaBackend cuda, long bytes) {
        long free = cuda.deviceInfo().freeMemoryBytes();
        return free > bytes + (256L << 20);
    }

    @Test
    void decodeKernelAbBenchmark() throws Throwable {
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        try {
            cuda.ensureFusedReady();
            Assumptions.assumeTrue(cuda.fnSm120GemvQ8_0SplitExact() != 0L,
                    "SM120 kernel module unavailable");
            int[][] shapes = {
                    {512, 128},
                    {4096, 127},
                    {4096, 4096},
                    {8192, 4096},
                    {4096, 12288},
                    {16384, 4096},
                    {248320, 4096}
            };
            Random rnd = new Random(2026);
            for (int[] sh : shapes) {
                int in = sh[0], out = sh[1];
                Weight w = new Weight(in, out, 10000L + in * 131L + out);
                if (!fitsFreeMemory(cuda, w.combined.length)) {
                    System.out.printf(java.util.Locale.ROOT,
                            "BENCH_SM120_DECODE {\"in\":%d,\"out\":%d,\"status\":\"SKIPPED_VRAM\","
                                    + "\"requiredBytes\":%d,\"freeBytes\":%d}%n",
                            in, out, w.combined.length,
                            cuda.deviceInfo().freeMemoryBytes());
                    continue;
                }
                float[] x = new float[in];
                for (int i = 0; i < in; i++) {
                    x[i] = (float) rnd.nextGaussian();
                }
                long xp = cuda.uploadRawFloats(x);
                long wp = cuda.uploadRawBytes(w.combined);
                long yG = cuda.allocateDevice((long) out * 4L);
                long yS = cuda.allocateDevice((long) out * 4L);
                try {
                    int[] ints = {in, out};
                    int grid = (out + 7) / 8;
                    long[] pG = {xp, wp, wp + w.dataBytes, yG};
                    long[] pS = {xp, wp, wp + w.dataBytes, yS};
                    Runnable launchG = () -> cuda.launchRaw(cuda.fnGemvQ8_0SplitExact(), pG, ints,
                            grid, 1, 256, 1, 0);
                    Runnable launchS = () -> cuda.launchRaw(cuda.fnSm120GemvQ8_0SplitExact(), pS, ints,
                            grid, 1, 256, 1, 0);
                    launchG.run();
                    launchS.run();
                    cuda.syncDevice();
                    float[] ref = cuda.downloadFloats(yG, out);
                    float[] got = cuda.downloadFloats(yS, out);
                    assertArrayEquals(ref, got, 0.0f,
                            "bit-exactness failed for in=" + in + " out=" + out);
                    int rounds = 5;
                    int iters = (long) out * in > 60_000_000L ? 6 : 20;
                    double[] genericMs = new double[rounds];
                    double[] sm120Ms = new double[rounds];
                    for (int r = 0; r < rounds; r++) {
                        if ((r & 1) == 0) {
                            genericMs[r] = timeMs(cuda, launchG, 2, iters);
                            sm120Ms[r] = timeMs(cuda, launchS, 2, iters);
                        } else {
                            sm120Ms[r] = timeMs(cuda, launchS, 2, iters);
                            genericMs[r] = timeMs(cuda, launchG, 2, iters);
                        }
                    }
                    double g = median(genericMs);
                    double s = median(sm120Ms);
                    double bytes = (double) w.combined.length;
                    System.out.printf(java.util.Locale.ROOT,
                            "BENCH_SM120_DECODE {\"in\":%d,\"out\":%d,\"status\":\"OK\","
                                    + "\"genericMs\":%.5f,\"sm120Ms\":%.5f,\"speedup\":%.3f,"
                                    + "\"genericGBps\":%.1f,\"sm120GBps\":%.1f,\"bitExact\":true}%n",
                            in, out, g, s, g / s, bytes / g / 1e6, bytes / s / 1e6);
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
    void batchKernelAbBenchmark() throws Throwable {
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        try {
            cuda.ensureFusedReady();
            Assumptions.assumeTrue(cuda.fnSm120GemvQ8_0BatchExactSplit() != 0L,
                    "SM120 kernel module unavailable");
            int[][] shapes = {{4096, 4096, 4}, {4096, 4096, 16}, {8192, 4096, 8}};
            Random rnd = new Random(3033);
            for (int[] sh : shapes) {
                int in = sh[0], out = sh[1], seq = sh[2];
                Weight w = new Weight(in, out, 20000L + in + out + seq);
                long activationBytes = (long) seq * in * 4L;
                long outputBytes = 2L * seq * out * 4L;
                if (!fitsFreeMemory(cuda, w.combined.length + activationBytes + outputBytes)) {
                    System.out.printf(java.util.Locale.ROOT,
                            "BENCH_SM120_BATCH {\"in\":%d,\"out\":%d,\"seq\":%d,"
                                    + "\"status\":\"SKIPPED_VRAM\"}%n", in, out, seq);
                    continue;
                }
                float[] x = new float[seq * in];
                for (int i = 0; i < x.length; i++) {
                    x[i] = (float) rnd.nextGaussian();
                }
                long xp = cuda.uploadRawFloats(x);
                long wp = cuda.uploadRawBytes(w.combined);
                long yG = cuda.allocateDevice((long) seq * out * 4L);
                long yS = cuda.allocateDevice((long) seq * out * 4L);
                try {
                    int[] ints = {in, out, seq};
                    int grid = (out + 7) / 8;
                    long[] pG = {xp, wp, wp + w.dataBytes, yG};
                    long[] pS = {xp, wp, wp + w.dataBytes, yS};
                    Runnable launchG = () -> cuda.launchRaw(cuda.fnGemvQ8_0BatchExactSplit(),
                            pG, ints, grid, 1, 256, 1, 0);
                    Runnable launchS = () -> cuda.launchRaw(cuda.fnSm120GemvQ8_0BatchExactSplit(),
                            pS, ints, grid, 1, 256, 1, 0);
                    launchG.run();
                    launchS.run();
                    cuda.syncDevice();
                    assertArrayEquals(cuda.downloadFloats(yG, seq * out),
                            cuda.downloadFloats(yS, seq * out), 0.0f,
                            "batch bit-exactness failed for " + in + "x" + out + " seq=" + seq);
                    int rounds = 5;
                    int iters = 10;
                    double[] genericMs = new double[rounds];
                    double[] sm120Ms = new double[rounds];
                    for (int r = 0; r < rounds; r++) {
                        if ((r & 1) == 0) {
                            genericMs[r] = timeMs(cuda, launchG, 2, iters);
                            sm120Ms[r] = timeMs(cuda, launchS, 2, iters);
                        } else {
                            sm120Ms[r] = timeMs(cuda, launchS, 2, iters);
                            genericMs[r] = timeMs(cuda, launchG, 2, iters);
                        }
                    }
                    double g = median(genericMs);
                    double s = median(sm120Ms);
                    double bytes = (double) w.combined.length + activationBytes;
                    System.out.printf(java.util.Locale.ROOT,
                            "BENCH_SM120_BATCH {\"in\":%d,\"out\":%d,\"seq\":%d,\"status\":\"OK\","
                                    + "\"genericMs\":%.5f,\"sm120Ms\":%.5f,\"speedup\":%.3f,"
                                    + "\"genericGBps\":%.1f,\"sm120GBps\":%.1f,\"bitExact\":true}%n",
                            in, out, seq, g, s, g / s, bytes / g / 1e6, bytes / s / 1e6);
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
}
