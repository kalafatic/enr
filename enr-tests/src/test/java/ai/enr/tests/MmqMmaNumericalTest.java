package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import ai.enr.core.gguf.GgufQuant;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Numerical verification of the Q4_K / Q6_K INT8 Tensor-Core MMQ kernels.
 *
 * <p>The CUDA kernels are compared against a CPU simulation of llama.cpp's MMQ
 * math ({@code quantize_mmq_q8_1} + {@code vec_dot_q*_q8_1_*_mma}, including the
 * fp16-rounded scale/min products and the DS4/D4 activation layouts), against
 * the exact dequantized FP32 result, against ENR's FP16-MMA GEMM and (for Q4_K)
 * against the retained DP4A MMQ reference path. Shapes cover partial output
 * rows, partial token tiles and multiple K blocks.</p>
 */
class MmqMmaNumericalTest {
    private static final int Q4K = GgufQuant.GGML_TYPE_Q4_K;
    private static final int Q6K = GgufQuant.GGML_TYPE_Q6_K;
    private static final int[][] SHAPES = {
            {256, 128, 32},
            {512, 130, 48},
            {768, 192, 100},
    };

    @Test
    void q4KAndQ6KMmqMmaMatchLlamaCppMathAndExactReference() {
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        try {
            // Capability contract: Q4_K/Q6_K, K multiple of 256, batch > 1.
            assertTrue(cuda.supportsMmqMma(Q4K, 512, 32));
            assertTrue(cuda.supportsMmqMma(Q6K, 256, 2));
            assertFalse(cuda.supportsMmqMma(GgufQuant.GGML_TYPE_Q8_0, 512, 32));
            assertFalse(cuda.supportsMmqMma(Q4K, 384, 32));
            assertFalse(cuda.supportsMmqMma(Q4K, 512, 1));
            Random rnd = new Random(4242);
            for (int type : new int[]{Q4K, Q6K}) {
                String tn = type == Q4K ? "Q4_K" : "Q6_K";
                for (int[] sh : SHAPES) {
                    int in = sh[0], out = sh[1], seq = sh[2];
                    byte[] w = type == Q4K ? genQ4K(rnd, out, in) : genQ6K(rnd, out, in);
                    float[] x = genActivations(rnd, seq, in);
                    float[] exact = exactRef(type, w, out, in, x, seq);
                    float[] mmqRef = llamaCppMmqRef(type, w, out, in, x, seq);

                    float[] mma = runInt8Mma(cuda, type, w, out, in, x, seq);
                    String tag = tn + " in=" + in + " out=" + out + " seq=" + seq;
                    assertErrors(tag + " INT8-MMA vs llama.cpp MMQ", mmqRef, mma, out, seq, 1e-5, 1.0);
                    assertErrors(tag + " INT8-MMA vs exact", exact, mma, out, seq, 2e-2, 0.9);

                    // Determinism: an identical second launch must be bit-identical.
                    float[] mma2 = runInt8Mma(cuda, type, w, out, in, x, seq);
                    assertArrayEquals(mma, mma2, 0.0f, tag + " non-deterministic INT8-MMA");

                    // Stream-K MMQ (llama.cpp mmq.cuh stream-k + fixup) must match
                    // the tiled kernel and stay deterministic for split tiles.
                    int tiles = ((out + 127) / 128) * ((seq + 63) / 64);
                    for (int blocks : new int[]{Math.min(37, tiles * (in >> 8)), tiles}) {
                        float[] sk = runInt8MmaStreamK(cuda, type, w, out, in, x, seq, blocks);
                        assertErrors(tag + " INT8-MMA stream-k blocks=" + blocks
                                + " vs tiled", mma, sk, out, seq, 1e-5, 1.0);
                        float[] sk2 = runInt8MmaStreamK(cuda, type, w, out, in, x, seq, blocks);
                        assertArrayEquals(sk, sk2, 0.0f,
                                tag + " non-deterministic INT8-MMA stream-k blocks=" + blocks);
                    }

                    // Existing FP16-MMA fallback must still produce the exact result closely.
                    float[] fp16 = runFp16Mma(cuda, type, w, out, in, x, seq);
                    assertErrors(tag + " FP16-MMA vs exact", exact, fp16, out, seq, 5e-3, 0.95);

                    if (type == Q4K) {
                        float[] dp4a = runDp4a(cuda, w, out, in, x, seq);
                        assertErrors(tag + " DP4A-MMQ vs llama.cpp MMQ", mmqRef, dp4a, out, seq, 1e-3, 1.0);
                    }
                }
            }
        } finally {
            cuda.close();
        }
    }

    private static void assertErrors(String what, float[] ref, float[] got, int rows, int seq,
                                     double relRmsLimit, double argmaxFraction) {
        assertEquals(ref.length, got.length, what + " length");
        double sq = 0, refSq = 0;
        int argMatch = 0;
        for (int t = 0; t < seq; t++) {
            int bRef = 0, bGot = 0;
            for (int r = 0; r < rows; r++) {
                int idx = t * rows + r;
                assertTrue(Float.isFinite(got[idx]), what + " non-finite at " + idx);
                double d = (double) ref[idx] - got[idx];
                sq += d * d;
                refSq += (double) ref[idx] * ref[idx];
                if (ref[idx] > ref[t * rows + bRef]) bRef = r;
                if (got[idx] > got[t * rows + bGot]) bGot = r;
            }
            if (bRef == bGot) argMatch++;
        }
        double relRms = Math.sqrt(sq / Math.max(refSq, 1e-30));
        assertTrue(relRms <= relRmsLimit,
                what + " relRMS=" + relRms + " exceeds " + relRmsLimit);
        assertTrue(argMatch >= (int) Math.ceil(seq * argmaxFraction),
                what + " argmax agreement " + argMatch + "/" + seq);
    }

    // ---------- synthetic quantized weights / activations ----------
    private static int f32ToF16Bits(float f) {
        int bits = Float.floatToRawIntBits(f);
        int sign = (bits >>> 16) & 0x8000;
        int exp = (bits >>> 23) & 0xFF;
        int mant = bits & 0x7FFFFF;
        if (exp == 0xFF) return sign | 0x7C00 | (mant != 0 ? 0x200 | (mant >>> 13) : 0);
        int e = exp - 127 + 15;
        if (e >= 31) return sign | 0x7C00;
        if (e <= 0) {
            if (e < -10) return sign;
            mant |= 0x800000;
            int shift = 14 - e;
            return sign | ((mant + (1 << (shift - 1))) >>> shift);
        }
        int m = mant + (1 << 12) - 1 + ((mant >>> 13) & 1);
        int hm = m >>> 13;
        if (hm == 0x400) { hm = 0; e++; }
        if (e >= 31) return sign | 0x7C00;
        return sign | (e << 10) | (hm & 0x3FF);
    }

    private static float f16BitsToF32(int h) {
        int sign = (h & 0x8000) << 16;
        int exp = (h >>> 10) & 0x1F;
        int mant = h & 0x3FF;
        int bits;
        if (exp == 0) {
            if (mant == 0) bits = sign;
            else {
                int e = -14;
                while ((mant & 0x400) == 0) { mant <<= 1; e--; }
                mant &= 0x3FF;
                bits = sign | ((e + 127) << 23) | (mant << 13);
            }
        } else if (exp == 0x1F) {
            bits = sign | 0x7F800000 | (mant << 13);
        } else {
            bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
        }
        return Float.intBitsToFloat(bits);
    }

    private static float roundHalf(float v) {
        return f16BitsToF32(f32ToF16Bits(v));
    }

    private static int readU16(byte[] b, int off) {
        return (b[off] & 0xFF) | ((b[off + 1] & 0xFF) << 8);
    }

    private static byte[] genQ4K(Random rnd, int rows, int cols) {
        int blocks = rows * (cols / 256);
        byte[] w = new byte[blocks * 144];
        for (int b = 0; b < blocks; b++) {
            int o = b * 144;
            int d = f32ToF16Bits(0.005f + 0.03f * rnd.nextFloat());
            int dm = f32ToF16Bits(0.005f + 0.03f * rnd.nextFloat());
            w[o] = (byte) d; w[o + 1] = (byte) (d >>> 8);
            w[o + 2] = (byte) dm; w[o + 3] = (byte) (dm >>> 8);
            for (int i = 4; i < 144; i++) w[o + i] = (byte) rnd.nextInt(256);
        }
        return w;
    }

    private static byte[] genQ6K(Random rnd, int rows, int cols) {
        int blocks = rows * (cols / 256);
        byte[] w = new byte[blocks * 210];
        for (int b = 0; b < blocks; b++) {
            int o = b * 210;
            for (int i = 0; i < 208; i++) w[o + i] = (byte) rnd.nextInt(256);
            int d = f32ToF16Bits(0.005f + 0.03f * rnd.nextFloat());
            w[o + 208] = (byte) d; w[o + 209] = (byte) (d >>> 8);
        }
        return w;
    }

    private static float[] genActivations(Random rnd, int seq, int in) {
        float[] x = new float[seq * in];
        for (int i = 0; i < x.length; i++) x[i] = (float) (rnd.nextGaussian() * 0.8);
        return x;
    }

    // ---------- CPU reference: llama.cpp MMQ math ----------
    private static float[] llamaCppMmqRef(int type, byte[] rawW, int rows, int cols, float[] x, int seq) {
        boolean q4 = type == Q4K;
        int in = cols;
        int n32 = in / 32;
        byte[] qAct = new byte[seq * in];
        float[] dAct = new float[seq * n32];
        float[] sumAct = new float[seq * n32];
        for (int t = 0; t < seq; t++) {
            for (int g = 0; g < n32; g++) {
                int off = t * in + g * 32;
                float amax = 0f;
                for (int i = 0; i < 32; i++) amax = Math.max(amax, Math.abs(x[off + i]));
                float sum = 0f;
                for (int i = 0; i < 32; i++) sum += x[off + i];
                float dInv = amax == 0f ? 0f : 127.0f / amax;
                float d = amax == 0f ? 0f : 1.0f / dInv;
                for (int i = 0; i < 32; i++) {
                    float v = x[off + i] * dInv;
                    int qi = amax == 0f ? 0 : (int) Math.copySign(Math.floor(Math.abs(v) + 0.5f), v);
                    qAct[off + i] = (byte) qi;
                }
                dAct[t * n32 + g] = q4 ? roundHalf(d) : d;
                sumAct[t * n32 + g] = q4 ? roundHalf(sum) : sum;
            }
        }
        int wBlocks = in / 256;
        int[] qW = new int[rows * in];
        float[] dW = new float[rows * wBlocks];
        float[] scW = new float[rows * (q4 ? n32 : in / 16)];
        float[] mW = q4 ? new float[rows * n32] : null;
        for (int r = 0; r < rows; r++) {
            for (int kb = 0; kb < wBlocks; kb++) {
                int bo = (r * wBlocks + kb) * (q4 ? 144 : 210);
                int baseK = kb * 256;
                if (q4) {
                    float d = f16BitsToF32(readU16(rawW, bo));
                    float dmin = f16BitsToF32(readU16(rawW, bo + 2));
                    for (int g = 0; g < 8; g++) {
                        int sc, m;
                        if (g < 4) {
                            sc = rawW[bo + 4 + g] & 63;
                            m = rawW[bo + 4 + g + 4] & 63;
                        } else {
                            int qj4 = rawW[bo + 4 + g + 4] & 0xFF;
                            sc = (qj4 & 0xF) | (((rawW[bo + 4 + g - 4] & 0xFF) >> 6) << 4);
                            m = (qj4 >> 4) | (((rawW[bo + 4 + g] & 0xFF) >> 6) << 4);
                        }
                        scW[r * n32 + kb * 8 + g] = roundHalf(d * sc);
                        mW[r * n32 + kb * 8 + g] = roundHalf(-dmin * m);
                    }
                    for (int e = 0; e < 256; e++) {
                        int chunk = e >> 6, within = e & 63, q = within & 31, high = within >> 5;
                        int byteV = rawW[bo + 16 + chunk * 32 + q] & 0xFF;
                        qW[r * in + baseK + e] = high != 0 ? (byteV >> 4) : (byteV & 0xF);
                    }
                } else {
                    dW[r * wBlocks + kb] = f16BitsToF32(readU16(rawW, bo + 208));
                    for (int g = 0; g < 16; g++) {
                        scW[r * (in / 16) + kb * 16 + g] = (byte) rawW[bo + 192 + g];
                    }
                    for (int e = 0; e < 256; e++) {
                        int half = e >> 7, rem = e & 127, stream = rem >> 5, rr = rem & 31;
                        int qlIdx = half * 64 + ((stream & 1) != 0 ? 32 : 0) + rr;
                        int qhIdx = half * 32 + rr;
                        int qlByte = rawW[bo + qlIdx] & 0xFF;
                        int nib = stream >= 2 ? ((qlByte >> 4) & 0xF) : (qlByte & 0xF);
                        int qhByte = rawW[bo + 128 + qhIdx] & 0xFF;
                        qW[r * in + baseK + e] = (nib | (((qhByte >> (2 * stream)) & 3) << 4)) - 32;
                    }
                }
            }
        }
        float[] y = new float[seq * rows];
        if (q4) {
            for (int t = 0; t < seq; t++) {
                for (int r = 0; r < rows; r++) {
                    float acc = 0f;
                    for (int g32 = 0; g32 < n32; g32++) {
                        int dot = 0;
                        for (int i = 0; i < 32; i++) {
                            dot += qW[r * in + g32 * 32 + i] * qAct[t * in + g32 * 32 + i];
                        }
                        acc += scW[r * n32 + g32] * dAct[t * n32 + g32] * dot
                                + mW[r * n32 + g32] * sumAct[t * n32 + g32];
                    }
                    y[t * rows + r] = acc;
                }
            }
        } else {
            for (int t = 0; t < seq; t++) {
                for (int r = 0; r < rows; r++) {
                    // dW is constant per 256-element block (two 128-element halves).
                    float acc = 0f;
                    for (int kb = 0; kb < wBlocks; kb++) {
                        float blockAcc = 0f;
                        for (int g32 = kb * 8; g32 < kb * 8 + 8; g32++) {
                            int g16 = 2 * g32;
                            int dot0 = 0, dot1 = 0;
                            for (int i = 0; i < 16; i++) {
                                int k = g32 * 32 + i;
                                dot0 += qW[r * in + k] * qAct[t * in + k];
                            }
                            for (int i = 16; i < 32; i++) {
                                int k = g32 * 32 + i;
                                dot1 += qW[r * in + k] * qAct[t * in + k];
                            }
                            float t16 = dot0 * scW[r * (in / 16) + g16]
                                    + dot1 * scW[r * (in / 16) + g16 + 1];
                            blockAcc += t16 * dAct[t * n32 + g32];
                        }
                        acc += blockAcc * dW[r * wBlocks + kb];
                    }
                    y[t * rows + r] = acc;
                }
            }
        }
        return y;
    }

    private static float[] exactRef(int type, byte[] rawW, int rows, int cols, float[] x, int seq) {
        float[] wf = GgufQuant.dequantize(type, rawW, (long) rows * cols);
        float[] y = new float[seq * rows];
        for (int t = 0; t < seq; t++) {
            for (int r = 0; r < rows; r++) {
                double acc = 0;
                int xo = t * cols, wo = r * cols;
                for (int k = 0; k < cols; k++) acc += (double) x[xo + k] * wf[wo + k];
                y[t * rows + r] = (float) acc;
            }
        }
        return y;
    }

    // ---------- CUDA kernel launches ----------
    private static float[] runFp16Mma(CudaBackend cuda, int type, byte[] rawW, int rows, int cols,
                                      float[] x, int seq) {
        long dx = cuda.uploadRawFloats(x);
        long dw = cuda.uploadRawBytes(rawW);
        long wf16 = cuda.allocateDevice((long) rows * cols * 2L);
        long dy = cuda.allocateDevice((long) seq * rows * 4L);
        try {
            long deq = type == Q4K ? cuda.fnDequantQ4KF16() : cuda.fnDequantQ6KF16();
            cuda.launchRaw(deq, new long[]{dw, wf16}, new int[]{cols, rows}, rows, 1, 256, 1, 0);
            int gx = (rows + 63) / 64, gy = (seq + 127) / 128;
            int shared = (128 * 72 + 64 * 72) * 2;
            cuda.launchRaw(cuda.fnGemmF16Mma(), new long[]{dx, wf16, dy},
                    new int[]{cols, rows, seq}, gx, gy, 256, 1, shared);
            cuda.syncDevice();
            return cuda.downloadFloats(dy, seq * rows);
        } finally {
            cuda.freeDevicePtr(dx, (long) x.length * 4L);
            cuda.freeDevicePtr(dw, rawW.length);
            cuda.freeDevicePtr(wf16, (long) rows * cols * 2L);
            cuda.freeDevicePtr(dy, (long) seq * rows * 4L);
        }
    }

    private static float[] runDp4a(CudaBackend cuda, byte[] rawW, int rows, int cols,
                                   float[] x, int seq) {
        long dx = cuda.uploadRawFloats(x);
        long dw = cuda.uploadRawBytes(rawW);
        long yqQs = cuda.allocateDevice((long) seq * cols);
        long yqDs = cuda.allocateDevice((long) seq * (cols / 32) * 4L);
        long dy = cuda.allocateDevice((long) seq * rows * 4L);
        try {
            long n4 = (long) seq * (cols / 4);
            cuda.launchRaw(cuda.fnQuantizeXQ8_1(), new long[]{dx, yqQs, yqDs},
                    new int[]{(int) n4}, (int) ((n4 + 255) / 256), 1, 256, 1, 0);
            int gx = (rows + 127) / 128, gy = (seq + 31) / 32;
            int shared = (128 * 33 + 128 + 128 * 9 + 32 * 64 + 32 * 8) * 4;
            cuda.launchRaw(cuda.fnGemmQ4KMmq(), new long[]{yqQs, yqDs, dw, dy},
                    new int[]{cols, rows, seq}, gx, gy, 256, 1, shared);
            cuda.syncDevice();
            return cuda.downloadFloats(dy, seq * rows);
        } finally {
            cuda.freeDevicePtr(dx, (long) x.length * 4L);
            cuda.freeDevicePtr(dw, rawW.length);
            cuda.freeDevicePtr(yqQs, (long) seq * cols);
            cuda.freeDevicePtr(yqDs, (long) seq * (cols / 32) * 4L);
            cuda.freeDevicePtr(dy, (long) seq * rows * 4L);
        }
    }

    private static float[] runInt8MmaStreamK(CudaBackend cuda, int type, byte[] rawW, int rows,
                                             int cols, float[] x, int seq, int blocks) {
        long dx = cuda.uploadRawFloats(x);
        long dw = cuda.uploadRawBytes(rawW);
        long yq = cuda.allocateDevice((long) (cols / 128) * seq * 144L);
        long dy = cuda.allocateDevice((long) seq * rows * 4L);
        long fixup = cuda.allocateDevice((long) blocks * 64L * 128L * 4L);
        try {
            int ds4 = type == Q4K ? 1 : 0;
            cuda.launchRaw(cuda.fnQuantizeXMmqQ8_1(), new long[]{dx, yq},
                    new int[]{cols, seq, ds4}, seq, (cols / 4 + 127) / 128, 128, 1, 0);
            long fn = type == Q4K ? cuda.fnGemmQ4KMmqMmaStreamK() : cuda.fnGemmQ6KMmqMmaStreamK();
            int shared = (64 * 36 + 128 * 76) * 4;
            cuda.launchRaw(fn, new long[]{yq, dw, dy, fixup},
                    new int[]{cols, rows, seq}, blocks, 1, 256, 1, shared);
            int tiles = ((rows + 127) / 128) * ((seq + 63) / 64);
            if (tiles % blocks != 0) {
                cuda.launchRaw(cuda.fnGemmMmqStreamKFixup(), new long[]{fixup, dy},
                        new int[]{cols, rows, seq}, blocks, 4, 32, 4, 0);
            }
            cuda.syncDevice();
            return cuda.downloadFloats(dy, seq * rows);
        } finally {
            cuda.freeDevicePtr(dx, (long) x.length * 4L);
            cuda.freeDevicePtr(dw, rawW.length);
            cuda.freeDevicePtr(yq, (long) (cols / 128) * seq * 144L);
            cuda.freeDevicePtr(dy, (long) seq * rows * 4L);
            cuda.freeDevicePtr(fixup, (long) blocks * 64L * 128L * 4L);
        }
    }

    private static float[] runInt8Mma(CudaBackend cuda, int type, byte[] rawW, int rows, int cols,
                                      float[] x, int seq) {
        long dx = cuda.uploadRawFloats(x);
        long dw = cuda.uploadRawBytes(rawW);
        long yq = cuda.allocateDevice((long) (cols / 128) * seq * 144L);
        long dy = cuda.allocateDevice((long) seq * rows * 4L);
        try {
            int ds4 = type == Q4K ? 1 : 0;
            cuda.launchRaw(cuda.fnQuantizeXMmqQ8_1(), new long[]{dx, yq},
                    new int[]{cols, seq, ds4}, seq, (cols / 4 + 127) / 128, 128, 1, 0);
            long fn = type == Q4K ? cuda.fnGemmQ4KMmqMma() : cuda.fnGemmQ6KMmqMma();
            int gx = (rows + 127) / 128, gy = (seq + 63) / 64;
            int shared = (64 * 36 + 128 * 76) * 4;
            cuda.launchRaw(fn, new long[]{yq, dw, dy},
                    new int[]{cols, rows, seq}, gx, gy, 256, 1, shared);
            cuda.syncDevice();
            return cuda.downloadFloats(dy, seq * rows);
        } finally {
            cuda.freeDevicePtr(dx, (long) x.length * 4L);
            cuda.freeDevicePtr(dw, rawW.length);
            cuda.freeDevicePtr(yq, (long) (cols / 128) * seq * 144L);
            cuda.freeDevicePtr(dy, (long) seq * rows * 4L);
        }
    }
}
