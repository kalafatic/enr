package ai.enr.compute.cuda;

import ai.enr.compute.ComputeBackend;
import ai.enr.compute.cpu.CpuBackend;
import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * CUDA backend tests: run against the real GPU when available (RTX 5070 Ti);
 * skipped when no CUDA device is present. CPU remains the reference.
 */
class CudaBackendTest {

    private final CudaBackend cuda = new CudaBackend();
    private final ComputeBackend cpu = new CpuBackend();

    private boolean requireCuda() {
        if (!cuda.deviceInfo().available()) {
            System.out.println("SKIP: CUDA unavailable (" + cuda.deviceInfo().name() + ")");
        }
        Assumptions.assumeTrue(cuda.deviceInfo().available());
        return true;
    }

    @Test
    void deviceDiscoveryReportsRealDevice() {
        if (!cuda.deviceInfo().available()) {
            return;
        }
        var info = cuda.deviceInfo();
        assertTrue(info.totalMemoryBytes() > 0);
        assertFalse(info.name().isBlank());
        System.out.println("CUDA device: " + info);
    }

    @Test
    void matmulMatchesCpu() {
        requireCuda();
        Random rnd = new Random(7);
        FloatTensor a = random(rnd, 64, 96);
        FloatTensor b = random(rnd, 96, 128);
        assertClose(cpu.matmul(a, b).data(), cuda.matmul(a, b).data(), 1e-3f);
    }

    @Test
    void matmulLargeMatchesCpu() {
        requireCuda();
        Random rnd = new Random(11);
        FloatTensor a = random(rnd, 512, 256);
        FloatTensor b = random(rnd, 256, 512);
        assertClose(cpu.matmul(a, b).data(), cuda.matmul(a, b).data(), 1e-3f);
    }

    @Test
    void rmsNormMatchesCpu() {
        requireCuda();
        Random rnd = new Random(3);
        FloatTensor x = random(rnd, 33, 64);
        float[] w = random(rnd, 64).data();
        assertClose(cpu.rmsNorm(x, w, 1e-5f).data(), cuda.rmsNorm(x, w, 1e-5f).data(), 1e-4f);
    }

    @Test
    void softmaxMatchesCpu() {
        requireCuda();
        Random rnd = new Random(5);
        FloatTensor x = random(rnd, 17, 40);
        assertClose(cpu.softmaxRows(x).data(), cuda.softmaxRows(x).data(), 1e-4f);
    }

    @Test
    void siluMulMatchesCpu() {
        requireCuda();
        Random rnd = new Random(9);
        FloatTensor gate = random(rnd, 8, 32);
        FloatTensor up = random(rnd, 8, 32);
        assertClose(cpu.siluMul(gate, up).data(), cuda.siluMul(gate, up).data(), 1e-4f);
    }

    @Test
    void addMulMatchCpu() {
        requireCuda();
        Random rnd = new Random(13);
        FloatTensor a = random(rnd, 7, 15);
        FloatTensor b = random(rnd, 7, 15);
        assertClose(cpu.add(a, b).data(), cuda.add(a, b).data(), 1e-6f);
        assertClose(cpu.mul(a, b).data(), cuda.mul(a, b).data(), 1e-5f);
    }

    @Test
    void attentionMatchesCpu() {
        requireCuda();
        Random rnd = new Random(21);
        int heads = 2, seqLen = 6, kvSeqLen = 10, headDim = 8;
        FloatTensor q = random(rnd, heads, seqLen, headDim);
        FloatTensor k = random(rnd, heads, kvSeqLen, headDim);
        FloatTensor v = random(rnd, heads, kvSeqLen, headDim);
        float scale = 1.0f / (float) Math.sqrt(headDim);
        float[] expected = cpu.attention(q, k, v, scale, 4).data();
        float[] actual = cuda.attention(q, k, v, scale, 4).data();
        assertClose(expected, actual, 1e-3f);
    }

    @Test
    void vramAccountingWorks() {
        requireCuda();
        Random rnd = new Random(1);
        FloatTensor a = random(rnd, 128, 128);
        FloatTensor b = random(rnd, 128, 128);
        cuda.matmul(a, b);
        assertTrue(cuda.allocatedVramBytes() == 0,
                "VRAM must be fully released after ops, allocated=" + cuda.allocatedVramBytes());
    }

    @Test
    void kernelProfilerReportsKernelAndHostTime() {
        requireCuda();
        Random rnd = new Random(31);
        FloatTensor a = random(rnd, 4, 64);
        FloatTensor b = random(rnd, 64, 32);
        cuda.beginKernelProfile();
        cuda.matmul(a, b);
        Map<String, double[]> prof = cuda.endKernelProfile();
        assertNotNull(prof.get("matmul"), "profiler must capture matmul: " + prof.keySet());
        double[] s = prof.get("matmul");
        assertTrue(s[0] >= 1, "calls");
        assertTrue(s[1] >= 0, "kernelMs");
        assertTrue(s[2] >= 0, "hostLaunchMs");
        assertTrue(cuda.kernelAttribute(4, cuda.fnRmsnorm()) > 0, "register attribute");
    }

    @Test
    void quantizedQ8_0MatmulMatchesCpu() {
        requireCuda();
        Random rnd = new Random(23);
        int in = 256, out = 64, seq = 3;
        FloatTensor wf = random(rnd, out, in);
        byte[] raw = quantizeQ8_0(wf.data(), in, out);
        QuantizedWeight qw = new QuantizedWeight(GgufQuant.GGML_TYPE_Q8_0, out, in, raw);
        FloatTensor x = random(rnd, seq, in);
        float[] cpuY = new CpuBackend().matmulQuantized(x, qw).data();
        float[] cudaY = cuda.matmulQuantized(x, qw).data();
        assertClose(cpuY, cudaY, 1e-3f);
    }

    @Test
    void quantizedQ8_0DecodeMatchesCpu() {
        requireCuda();
        Random rnd = new Random(29);
        int in = 512, out = 128, seq = 1;
        FloatTensor wf = random(rnd, out, in);
        byte[] raw = quantizeQ8_0(wf.data(), in, out);
        QuantizedWeight qw = new QuantizedWeight(GgufQuant.GGML_TYPE_Q8_0, out, in, raw);
        FloatTensor x = random(rnd, seq, in);
        float[] cpuY = new CpuBackend().matmulQuantized(x, qw).data();
        float[] cudaY = cuda.matmulQuantized(x, qw).data();
        assertClose(cpuY, cudaY, 1e-3f);
    }

    @Test
    void quantizedQ8_0MmaPrefillMatchesCpuWithBoundedDrift() {
        requireCuda();
        Random rnd = new Random(31);
        int in = 512, out = 256, seq = 64;
        FloatTensor wf = random(rnd, out, in);
        byte[] raw = quantizeQ8_0(wf.data(), in, out);
        QuantizedWeight qw = new QuantizedWeight(GgufQuant.GGML_TYPE_Q8_0, out, in, raw);
        FloatTensor x = random(rnd, seq, in);
        float[] cpuY = new CpuBackend().matmulQuantized(x, qw).data();
        float[] cudaY = cuda.matmulQuantized(x, qw).data();
        float maxAbs = 0f, maxDiff = 0f;
        for (int i = 0; i < cpuY.length; i++) {
            maxAbs = Math.max(maxAbs, Math.abs(cpuY[i]));
            maxDiff = Math.max(maxDiff, Math.abs(cpuY[i] - cudaY[i]));
        }
        System.out.println("Q8_0 MMA seq=" + seq + " maxAbs=" + maxAbs + " maxDiff=" + maxDiff);
        assertTrue(maxDiff <= 5e-3f * Math.max(maxAbs, 1f),
                "Q8_0 MMA prefill drift too large: maxDiff=" + maxDiff + " maxAbs=" + maxAbs);
    }

    /**
     * Kernel-dispatch boundaries of the Q8_0 production path: single-token
     * warp GEMV (seq=1), generic GEMV (seq&lt;32), MMA lower boundary (seq=32),
     * MMA with un-tiled sequence (seq=33, seq=129), exact batch fallback when
     * {@code in % 64 != 0} even above the MMA threshold, and odd output
     * dimensions. Every case must match the CPU reference within the tolerance
     * of its dispatch path (exact paths 1e-3, FP16/MMA path bounded drift).
     */
    @Test
    void quantizedQ8_0DispatchBoundariesMatchCpu() {
        requireCuda();
        // {seq, in, out, mmaPath}
        int[][] cases = {
                {1, 512, 127, 0},    // warp GEMV, odd out
                {2, 512, 64, 0},     // generic GEMV
                {31, 512, 96, 0},    // just below the MMA threshold
                {32, 512, 64, 1},    // MMA lower boundary (in % 64 == 0)
                {33, 512, 65, 1},    // MMA, un-tiled seq and odd out
                {33, 288, 64, 0},    // in % 32 == 0 but in % 64 != 0 -> exact batch
                {64, 288, 129, 0},   // exact batch, odd out
                {129, 512, 64, 1},   // MMA, seq spans two 128-row tiles
        };
        for (int[] c : cases) {
            int seq = c[0], in = c[1], out = c[2];
            boolean mma = c[3] == 1;
            Random rnd = new Random(1000 + seq * 31 + in);
            FloatTensor wf = random(rnd, out, in);
            byte[] raw = quantizeQ8_0(wf.data(), in, out);
            QuantizedWeight qw = new QuantizedWeight(GgufQuant.GGML_TYPE_Q8_0, out, in, raw);
            FloatTensor x = random(rnd, seq, in);
            float[] cpuY = cpu.matmulQuantized(x, qw).data();
            float[] cudaY = cuda.matmulQuantized(x, qw).data();
            float maxAbs = 0f;
            for (float v : cpuY) maxAbs = Math.max(maxAbs, Math.abs(v));
            float tol = mma ? 5e-3f * Math.max(maxAbs, 1f) : 1e-3f;
            float maxDiff = 0f;
            for (int i = 0; i < cpuY.length; i++) {
                maxDiff = Math.max(maxDiff, Math.abs(cpuY[i] - cudaY[i]));
            }
            System.out.println("Q8 dispatch seq=" + seq + " in=" + in + " out=" + out
                    + " mma=" + mma + " maxDiff=" + maxDiff + " tol=" + tol);
            assertTrue(maxDiff <= tol, "dispatch case seq=" + seq + " in=" + in + " out=" + out
                    + " maxDiff=" + maxDiff + " exceeds " + tol);
        }
    }

    /**
     * Scratch-memory guard of the MMA path: when the FP16 conversion scratch
     * would exceed 512 MiB ({@code out * in * 2}), the exact FP32 batch kernel
     * must be used even though seq and alignment qualify for MMA. The full CPU
     * reference is not computed for this ~268M-element case; output row 0 is
     * verified against an independent block-wise Q8_0 reference instead.
     */
    @Test
    void quantizedQ8_0ScratchLimitFallsBackToExactBatch() {
        requireCuda();
        int in = 4096;
        int out = 65537;         // out * in * 2 > 512 MiB -> MMA scratch denied
        int seq = 32;
        assertTrue((long) out * in * 2L > (512L << 20), "test must exceed the scratch limit");
        Random rnd = new Random(77);
        // Packed Q8_0 blocks are generated directly (no F32 weight matrix): each
        // block is a half scale followed by 32 int8 values, row-major.
        int blocksPerRow = in / 32;
        byte[] raw = new byte[out * blocksPerRow * 34];
        short scale = floatToHalf(0.01f);
        for (int i = 0; i < raw.length; i += 34) {
            raw[i] = (byte) (scale & 0xff);
            raw[i + 1] = (byte) ((scale >> 8) & 0xff);
            for (int k = 2; k < 34; k++) {
                raw[i + k] = (byte) (rnd.nextInt(255) - 127);
            }
        }
        QuantizedWeight qw = new QuantizedWeight(GgufQuant.GGML_TYPE_Q8_0, out, in, raw);
        FloatTensor x = random(rnd, seq, in);
        long t0 = System.nanoTime();
        float[] cudaY = cuda.matmulQuantized(x, qw).data();
        long ms = (System.nanoTime() - t0) / 1_000_000L;
        assertEquals((long) seq * out, cudaY.length);
        // Independent block-wise reference for row 0 across all seq tokens.
        for (int t = 0; t < seq; t++) {
            double expect = 0.0;
            int p = 0; // row 0 blocks start at the beginning of the raw array
            for (int b = 0; b < blocksPerRow; b++) {
                float d = halfToFloat((short) ((raw[p] & 0xff) | (raw[p + 1] << 8)));
                p += 2;
                double sum = 0.0;
                for (int k = 0; k < 32; k++) {
                    sum += raw[p + k] * (double) x.data()[t * in + b * 32 + k];
                }
                p += 32;
                expect += d * sum;
            }
            float actual = cudaY[t * out];
            float diff = Math.abs(actual - (float) expect);
            assertTrue(diff <= 1e-3f * Math.max(1f, Math.abs((float) expect)),
                    "scratch-limit row0 t=" + t + " diff=" + diff + " expected=" + expect
                            + " actual=" + actual);
        }
        System.out.println("Q8 scratch-limit fallback: seq=" + seq + " out=" + out
                + " took " + ms + " ms (exact batch path)");
    }

    /** Repeated execution of the same dispatch path must be bit-stable. */
    @Test
    void quantizedQ8_0RepeatedExecutionIsDeterministic() {
        requireCuda();
        Random rnd = new Random(41);
        int in = 512, out = 128;
        FloatTensor wf = random(rnd, out, in);
        byte[] raw = quantizeQ8_0(wf.data(), in, out);
        QuantizedWeight qw = new QuantizedWeight(GgufQuant.GGML_TYPE_Q8_0, out, in, raw);
        FloatTensor x = random(rnd, 32, in);
        float[] first = cuda.matmulQuantized(x, qw).data();
        for (int i = 0; i < 3; i++) {
            float[] again = cuda.matmulQuantized(x, qw).data();
            for (int j = 0; j < first.length; j++) {
                assertEquals(first[j], again[j], 0f, "run " + i + " diverged at " + j);
            }
        }
    }

    /** IEEE-754 half -> float conversion for reference computations. */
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

    /** Minimal IEEE-754 float -> half conversion (round-to-nearest). */
    private static short floatToHalf(float f) {
        int bits = Float.floatToRawIntBits(f);
        int sign = (bits >>> 16) & 0x8000;
        int exp = ((bits >>> 23) & 0xff);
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

    private static FloatTensor random(Random rnd, long... shape) {
        long size = 1;
        for (long dim : shape) {
            size *= dim;
        }
        float[] data = new float[(int) size];
        for (int i = 0; i < data.length; i++) {
            data[i] = (float) rnd.nextGaussian();
        }
        return new FloatTensor(shape, data);
    }

    private static void assertClose(float[] expected, float[] actual, float tolerance) {
        assertEquals(expected.length, actual.length);
        float maxDiff = 0f;
        for (int i = 0; i < expected.length; i++) {
            maxDiff = Math.max(maxDiff, Math.abs(expected[i] - actual[i]));
        }
        assertTrue(maxDiff <= tolerance, "max difference " + maxDiff + " exceeds tolerance " + tolerance);
    }
}
