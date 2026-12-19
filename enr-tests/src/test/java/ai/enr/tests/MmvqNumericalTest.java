package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import ai.enr.core.gguf.GgufQuant;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Numerical verification of the llama.cpp MMVQ port (Q8_1 activation
 * quantization + Q4_K/Q6_K dp4a matvec + fused gate/up+SiLU + residual add).
 *
 * <p>References are computed in Java from the GGUF weight bytes and the exact
 * upstream block_q8_1 quantization layout (half2(d, sum) + 32 int8 quants).
 * Q8_1 bytes/scales are compared bit-for-bit; matvec outputs are compared
 * against dequantized-weight dot products with the quantized activation.</p>
 */
class MmvqNumericalTest {
    private static final int Q4K = GgufQuant.GGML_TYPE_Q4_K;
    private static final int Q6K = GgufQuant.GGML_TYPE_Q6_K;
    private static final int[] IN_SIZES = {2048, 3072, 8192};
    private static final int OUT = 5;

    @Test
    void quantizeAndMmvqMatchReferenceForQ4KAndQ6K() {
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        try {
            Random rnd = new Random(9331);
            for (int type : new int[]{Q4K, Q6K}) {
                String tn = type == Q4K ? "Q4_K" : "Q6_K";
                for (int in : IN_SIZES) {
                    if (type == Q6K && in < 1024) continue;
                    byte[] w = type == Q4K ? genQ4K(rnd, OUT, in) : genQ6K(rnd, OUT, in);
                    float[] x = new float[in];
                    for (int i = 0; i < in; i++) x[i] = (float) (rnd.nextGaussian() * 0.8);
                    // Exercise the zero-block edge case (d=0, q=0, sum=0).
                    for (int i = 0; i < 32; i++) x[i] = 0.0f;
                    float[] xhat = quantizeRefAndComputeXhat(x);
                    int[] expectedQ8 = quantizeRefBytes(x);

                    int[] gotBits = runQuantizeDownloadBits(cuda, x, in);
                    assertArrayEquals(expectedQ8, gotBits, tn + " in=" + in + " Q8_1 bytes");

                    float[] wf = GgufQuant.dequantize(type, w, (long) OUT * in);
                    float[] ref = new float[OUT];
                    for (int r = 0; r < OUT; r++) {
                        double acc = 0;
                        for (int i = 0; i < in; i++) acc += (double) wf[r * in + i] * xhat[i];
                        ref[r] = (float) acc;
                    }
                    float[] got = runMmvq(cuda, type, w, x, OUT, in, false, null);
                    assertClose(tn + " in=" + in + " MMVQ vs quantized-exact ref", ref, got, 2e-4);
                    float[] got2 = runMmvq(cuda, type, w, x, OUT, in, false, null);
                    assertArrayEquals(got, got2, 0.0f, tn + " non-deterministic MMVQ");

                    // Residual-accumulating variant must add into the existing destination.
                    float[] residual = new float[OUT];
                    for (int r = 0; r < OUT; r++) residual[r] = 0.25f * (r + 1);
                    float[] gotAdd = runMmvq(cuda, type, w, x, OUT, in, true, residual);
                    float[] refAdd = new float[OUT];
                    for (int r = 0; r < OUT; r++) refAdd[r] = residual[r] + ref[r];
                    assertClose(tn + " in=" + in + " MMVQ-ADD vs ref", refAdd, gotAdd, 2e-4);
                }
            }
            testGateUpFused(cuda, rnd, Q4K, 3072, 130);
            testGateUpFused(cuda, rnd, Q6K, 3072, 130);
        } finally {
            cuda.close();
        }
    }

    private static void testGateUpFused(CudaBackend cuda, Random rnd, int type, int in, int out) {
        byte[] wg = type == Q4K ? genQ4K(rnd, out, in) : genQ6K(rnd, out, in);
        byte[] wu = type == Q4K ? genQ4K(rnd, out, in) : genQ6K(rnd, out, in);
        float[] x = new float[in];
        for (int i = 0; i < in; i++) x[i] = (float) (rnd.nextGaussian() * 0.8);
        float[] xhat = quantizeRefAndComputeXhat(x);
        float[] wfg = GgufQuant.dequantize(type, wg, (long) out * in);
        float[] wfu = GgufQuant.dequantize(type, wu, (long) out * in);
        float[] ref = new float[out];
        for (int r = 0; r < out; r++) {
            double dg = 0, du = 0;
            for (int i = 0; i < in; i++) {
                dg += (double) wfg[r * in + i] * xhat[i];
                du += (double) wfu[r * in + i] * xhat[i];
            }
            float g = (float) dg;
            float u = (float) du;
            ref[r] = (float) (g / (1.0f + Math.exp(-g)) * u);
        }
        float[] got = runGateUp(cuda, type, wg, wu, x, out, in);
        assertClose((type == Q4K ? "Q4_K" : "Q6_K") + " gate/up+SiLU vs ref", ref, got, 3e-4);
        float[] got2 = runGateUp(cuda, type, wg, wu, x, out, in);
        assertArrayEquals(got, got2, 0.0f, "gate/up non-deterministic");
    }

    private static void assertClose(String what, float[] ref, float[] got, double relRmsLimit) {
        assertEquals(ref.length, got.length, what + " length");
        double sq = 0, refSq = 0, maxAbs = 0;
        for (int i = 0; i < ref.length; i++) {
            assertTrue(Float.isFinite(got[i]), what + " non-finite at " + i);
            double d = (double) ref[i] - got[i];
            sq += d * d;
            refSq += (double) ref[i] * ref[i];
            maxAbs = Math.max(maxAbs, Math.abs(d));
        }
        double relRms = Math.sqrt(sq / Math.max(refSq, 1e-30));
        assertTrue(relRms <= relRmsLimit, what + " relRMS=" + relRms + " maxAbs=" + maxAbs);
    }

    // ---------- quantized weights ----------
    private static byte[] genQ4K(Random rnd, int rows, int cols) {
        int blocks = rows * (cols / 256);
        byte[] w = new byte[blocks * 144];
        for (int b = 0; b < blocks; b++) {
            int o = b * 144;
            int d = Float.floatToFloat16(0.005f + 0.03f * rnd.nextFloat()) & 0xffff;
            int dm = Float.floatToFloat16(0.005f + 0.03f * rnd.nextFloat()) & 0xffff;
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
            int d = Float.floatToFloat16(0.005f + 0.03f * rnd.nextFloat()) & 0xffff;
            w[o + 208] = (byte) d; w[o + 209] = (byte) (d >>> 8);
        }
        return w;
    }

    // ---------- upstream Q8_1 reference (quantize_q8_1 + block_q8_1 layout) ----------
    private static float roundf(float v) {
        return v >= 0f ? (float) Math.floor(v + 0.5f) : (float) Math.ceil(v - 0.5f);
    }

    private static float warpReduceXorSum(float[] laneValues) {
        float[] v = laneValues.clone();
        for (int off = 16; off > 0; off >>= 1) {
            float[] n = new float[32];
            for (int l = 0; l < 32; l++) n[l] = v[l] + v[l ^ off];
            v = n;
        }
        return v[0];
    }

    private static int[] quantizeRefBytes(float[] x) {
        int blocks = x.length / 32;
        int[] out = new int[blocks * 9];
        for (int b = 0; b < blocks; b++) {
            float amax = 0f;
            float[] vals = new float[32];
            for (int l = 0; l < 32; l++) {
                vals[l] = x[b * 32 + l];
                amax = Math.max(amax, Math.abs(vals[l]));
            }
            float sum = warpReduceXorSum(vals);
            float d = amax / 127.0f;
            int hd = Float.floatToFloat16(d) & 0xffff;
            int hs = Float.floatToFloat16(sum) & 0xffff;
            out[b * 9] = hd | (hs << 16);
            for (int i = 0; i < 8; i++) {
                int w = 0;
                for (int k = 0; k < 4; k++) {
                    float xi = x[b * 32 + i * 4 + k];
                    int q = amax == 0f ? 0 : (int) roundf(xi / d);
                    w |= (q & 0xff) << (8 * k);
                }
                out[b * 9 + 1 + i] = w;
            }
        }
        return out;
    }

    private static float[] quantizeRefAndComputeXhat(float[] x) {
        int[] q8 = quantizeRefBytes(x);
        float[] xhat = new float[x.length];
        for (int b = 0; b < x.length / 32; b++) {
            float d = Float.float16ToFloat((short) (q8[b * 9] & 0xffff));
            for (int i = 0; i < 32; i++) {
                int q = (q8[b * 9 + 1 + (i >> 2)] >> ((i & 3) * 8)) & 0xff;
                if (q >= 128) q -= 256;
                xhat[b * 32 + i] = d * q;
            }
        }
        return xhat;
    }

    // ---------- CUDA launches ----------
    private static int[] runQuantizeDownloadBits(CudaBackend cuda, float[] x, int in) {
        long dx = cuda.uploadRawFloats(x);
        long yq = cuda.allocateDevice((long) (in / 32) * 36L);
        try {
            cuda.launchRaw(cuda.fnQuantizeQ8_1Decode(), new long[]{dx, yq}, new int[]{in},
                    in / 256, 1, 256, 1, 0);
            cuda.syncDevice();
            float[] raw = cuda.downloadFloats(yq, (in / 32) * 9);
            int[] ints = new int[raw.length];
            for (int i = 0; i < raw.length; i++) ints[i] = Float.floatToRawIntBits(raw[i]);
            return ints;
        } finally {
            cuda.freeDevicePtr(dx, (long) x.length * 4L);
            cuda.freeDevicePtr(yq, (long) (in / 32) * 36L);
        }
    }

    private static float[] runMmvq(CudaBackend cuda, int type, byte[] rawW, float[] x,
                                   int out, int in, boolean add, float[] residual) {
        long dx = cuda.uploadRawFloats(x);
        long dw = cuda.uploadRawBytes(rawW);
        long yq = cuda.allocateDevice((long) (in / 32) * 36L);
        long dy = residual == null ? cuda.allocateDevice((long) out * 4L)
                : cuda.uploadRawFloats(residual);
        try {
            cuda.launchRaw(cuda.fnQuantizeQ8_1Decode(), new long[]{dx, yq}, new int[]{in},
                    in / 256, 1, 256, 1, 0);
            long fn;
            if (type == Q4K) fn = add ? cuda.fnMmvqQ4KAdd() : cuda.fnMmvqQ4K();
            else fn = add ? cuda.fnMmvqQ6KAdd() : cuda.fnMmvqQ6K();
            cuda.launchRaw(fn, new long[]{yq, dw, dy}, new int[]{in, out},
                    out, 1, 128, 1, 0);
            cuda.syncDevice();
            return cuda.downloadFloats(dy, out);
        } finally {
            cuda.freeDevicePtr(dx, (long) x.length * 4L);
            cuda.freeDevicePtr(dw, rawW.length);
            cuda.freeDevicePtr(yq, (long) (in / 32) * 36L);
            cuda.freeDevicePtr(dy, (long) out * 4L);
        }
    }

    private static float[] runGateUp(CudaBackend cuda, int type, byte[] wg, byte[] wu,
                                     float[] x, int out, int in) {
        long dx = cuda.uploadRawFloats(x);
        long dwg = cuda.uploadRawBytes(wg);
        long dwu = cuda.uploadRawBytes(wu);
        long yq = cuda.allocateDevice((long) (in / 32) * 36L);
        long dh = cuda.allocateDevice((long) out * 4L);
        try {
            cuda.launchRaw(cuda.fnQuantizeQ8_1Decode(), new long[]{dx, yq}, new int[]{in},
                    in / 256, 1, 256, 1, 0);
            long fn = type == Q4K ? cuda.fnMmvqGateUpSiluQ4K() : cuda.fnMmvqGateUpSiluQ6K();
            cuda.launchRaw(fn, new long[]{yq, dwg, dwu, dh}, new int[]{in, out},
                    out, 1, 128, 1, 0);
            cuda.syncDevice();
            return cuda.downloadFloats(dh, out);
        } finally {
            cuda.freeDevicePtr(dx, (long) x.length * 4L);
            cuda.freeDevicePtr(dwg, wg.length);
            cuda.freeDevicePtr(dwu, wu.length);
            cuda.freeDevicePtr(yq, (long) (in / 32) * 36L);
            cuda.freeDevicePtr(dh, (long) out * 4L);
        }
    }
}
