package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import ai.enr.core.gguf.GgufQuant;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Numerical verification of the shared dense-executor primitives added for
 * Qwen2/Qwen3: per-head Q/K RMSNorm before RoPE, batched QKV bias addition,
 * QKV projection + bias + RoPE fusion (including dynamic-parameter RoPE), and
 * output-bias addition.
 */
class QwenKernelNumericalTest {
    private static final int Q4K = GgufQuant.GGML_TYPE_Q4_K;
    private static final int Q6K = GgufQuant.GGML_TYPE_Q6_K;

    @Test
    void rmsnormHeadsBatchMatchesReferenceForQAndK() {
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        try {
            cuda.ensureFusedReady();
            Random rnd = new Random(4411);
            int seq = 5, qHeads = 3, kHeads = 2, headDim = 128;
            float[] q = random(rnd, seq * qHeads * headDim);
            float[] k = random(rnd, seq * kHeads * headDim);
            float[] qw = random(rnd, headDim);
            float[] kw = random(rnd, headDim);
            float eps = 1e-6f;
            float[] refQ = q.clone();
            float[] refK = k.clone();
            refHeadNorm(refQ, seq, qHeads, headDim, qw, eps);
            refHeadNorm(refK, seq, kHeads, headDim, kw, eps);

            long dq = cuda.uploadRawFloats(q);
            long dk = cuda.uploadRawFloats(k);
            long dqw = cuda.uploadRawFloats(qw);
            long dkw = cuda.uploadRawFloats(kw);
            try {
                int warps = seq * (qHeads + kHeads);
                int grid = (warps + 7) / 8;
                cuda.launchRaw(cuda.fnRmsnormHeadsBatch(),
                        new long[]{dq, dk, dqw, dkw},
                        new int[]{seq, qHeads, kHeads, headDim, Float.floatToIntBits(eps)},
                        grid, 1, 256, 1, 0);
                cuda.syncDevice();
                float[] gotQ = cuda.downloadFloats(dq, q.length);
                float[] gotK = cuda.downloadFloats(dk, k.length);
                assertClose("qk norm Q", refQ, gotQ, 5e-4);
                assertClose("qk norm K", refK, gotK, 5e-4);
            } finally {
                cuda.freeDevicePtr(dq, (long) q.length * 4L);
                cuda.freeDevicePtr(dk, (long) k.length * 4L);
                cuda.freeDevicePtr(dqw, (long) qw.length * 4L);
                cuda.freeDevicePtr(dkw, (long) kw.length * 4L);
            }
        } finally {
            cuda.close();
        }
    }

    @Test
    void addQkvBiasBatchAndOutputBiasMatchReference() {
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        try {
            cuda.ensureFusedReady();
            Random rnd = new Random(9921);
            int seq = 3, qDim = 64, kvDim = 32;
            float[] q = random(rnd, seq * qDim);
            float[] k = random(rnd, seq * kvDim);
            float[] v = random(rnd, seq * kvDim);
            float[] bq = random(rnd, qDim);
            float[] bk = random(rnd, kvDim);
            float[] bv = random(rnd, kvDim);
            float[] refQ = q.clone(), refK = k.clone(), refV = v.clone();
            for (int r = 0; r < seq; r++) {
                for (int j = 0; j < qDim; j++) refQ[r * qDim + j] += bq[j];
                for (int j = 0; j < kvDim; j++) {
                    refK[r * kvDim + j] += bk[j];
                    refV[r * kvDim + j] += bv[j];
                }
            }
            long dq = cuda.uploadRawFloats(q);
            long dk = cuda.uploadRawFloats(k);
            long dv = cuda.uploadRawFloats(v);
            long dbq = cuda.uploadRawFloats(bq);
            long dbk = cuda.uploadRawFloats(bk);
            long dbv = cuda.uploadRawFloats(bv);
            try {
                long total = (long) seq * (qDim + 2L * kvDim);
                int grid = (int) ((total + 255) / 256);
                cuda.launchRaw(cuda.fnAddQkvBiasBatch(),
                        new long[]{dq, dk, dv, dbq, dbk, dbv},
                        new int[]{seq, qDim, kvDim}, grid, 1, 256, 1, 0);
                cuda.syncDevice();
                assertClose("q bias", refQ, cuda.downloadFloats(dq, q.length), 1e-5);
                assertClose("k bias", refK, cuda.downloadFloats(dk, k.length), 1e-5);
                assertClose("v bias", refV, cuda.downloadFloats(dv, v.length), 1e-5);

                // Optional bias pointers: a null (0) pointer must leave that tensor unchanged.
                // Buffers currently contain one bias application; only K receives another.
                float[] kOnlyK = refK.clone();
                for (int r = 0; r < seq; r++) {
                    for (int j = 0; j < kvDim; j++) kOnlyK[r * kvDim + j] += bk[j];
                }
                cuda.launchRaw(cuda.fnAddQkvBiasBatch(),
                        new long[]{dq, dk, dv, 0L, dbk, 0L},
                        new int[]{seq, qDim, kvDim}, grid, 1, 256, 1, 0);
                cuda.syncDevice();
                assertClose("q unchanged", refQ, cuda.downloadFloats(dq, q.length), 0.0);
                assertClose("k-only bias", kOnlyK, cuda.downloadFloats(dk, k.length), 1e-5);
                assertClose("v unchanged", refV, cuda.downloadFloats(dv, v.length), 0.0);
            } finally {
                cuda.freeDevicePtr(dq, (long) q.length * 4L);
                cuda.freeDevicePtr(dk, (long) k.length * 4L);
                cuda.freeDevicePtr(dv, (long) v.length * 4L);
                cuda.freeDevicePtr(dbq, (long) bq.length * 4L);
                cuda.freeDevicePtr(dbk, (long) bk.length * 4L);
                cuda.freeDevicePtr(dbv, (long) bv.length * 4L);
            }

            int n = 1000;
            float[] y = random(rnd, n);
            float[] bias = random(rnd, n);
            float[] ref = y.clone();
            for (int i = 0; i < n; i++) ref[i] += bias[i];
            long dy = cuda.uploadRawFloats(y);
            long db = cuda.uploadRawFloats(bias);
            try {
                cuda.launchRaw(cuda.fnAddBiasVec(), new long[]{dy, db}, new int[]{n},
                        (n + 255) / 256, 1, 256, 1, 0);
                cuda.syncDevice();
                assertClose("output bias", ref, cuda.downloadFloats(dy, n), 1e-5);
            } finally {
                cuda.freeDevicePtr(dy, (long) n * 4L);
                cuda.freeDevicePtr(db, (long) n * 4L);
            }
        } finally {
            cuda.close();
        }
    }

    @Test
    void qkvFusedBiasRopeAndDynamicRopeMatchReference() {
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        try {
            cuda.ensureFusedReady();
            Random rnd = new Random(7733);
            int in = 256, heads = 2, kvHeads = 1, headDim = 128, ropeDim = 128;
            int outQ = heads * headDim, outK = kvHeads * headDim;
            byte[] wq = genQ4K(rnd, outQ, in);
            byte[] wk = genQ4K(rnd, outK, in);
            byte[] wv = genQ6K(rnd, outK, in);
            float[] x = random(rnd, in);
            float[] bq = random(rnd, outQ);
            float[] bk = random(rnd, outK);
            float[] bv = random(rnd, outK);
            int pos = 7;
            float theta = 1_000_000f, freqScale = 1f;

            float[] refQ = referenceProjection(x, wq, Q4K, outQ, in, bq);
            float[] refK = referenceProjection(x, wk, Q4K, outK, in, bk);
            float[] refV = referenceProjection(x, wv, Q6K, outK, in, bv);
            refRope(refQ, heads, headDim, ropeDim, theta, freqScale, pos, false);
            refRope(refK, kvHeads, headDim, ropeDim, theta, freqScale, pos, false);

            long dx = cuda.uploadRawFloats(x);
            long dwq = cuda.uploadRawBytes(wq);
            long dwk = cuda.uploadRawBytes(wk);
            long dwv = cuda.uploadRawBytes(wv);
            long dbq = cuda.uploadRawFloats(bq);
            long dbk = cuda.uploadRawFloats(bk);
            long dbv = cuda.uploadRawFloats(bv);
            long dyq = cuda.allocateDevice((long) outQ * 4L);
            long dyk = cuda.allocateDevice((long) outK * 4L);
            long dyv = cuda.allocateDevice((long) outK * 4L);
            try {
                int totalRows = outQ + 2 * outK;
                cuda.launchRaw(cuda.fnQkvRopeFused(),
                        new long[]{dx, dwq, dwk, dwv, dbq, dbk, dbv, dyq, dyk, dyv},
                        new int[]{in, outQ, outK, Q4K, Q4K, Q6K, headDim, ropeDim,
                                Float.floatToIntBits(theta), Float.floatToIntBits(freqScale), pos},
                        ((totalRows / 2) + 7) / 8, 1, 256, 1, 0);
                cuda.syncDevice();
                assertClose("fused qkv bias+rope Q", refQ, cuda.downloadFloats(dyq, outQ), 2e-4);
                assertClose("fused qkv bias+rope K", refK, cuda.downloadFloats(dyk, outK), 2e-4);
                assertClose("fused qkv bias+rope V", refV, cuda.downloadFloats(dyv, outK), 2e-4);

                // Projection-only mode (ropeDim = 0) with no bias (Qwen3 path).
                int newPos = 11;
                cuda.launchRaw(cuda.fnQkvRopeFused(),
                        new long[]{dx, dwq, dwk, dwv, 0L, 0L, 0L, dyq, dyk, dyv},
                        new int[]{in, outQ, outK, Q4K, Q4K, Q6K, headDim, 0,
                                Float.floatToIntBits(theta), Float.floatToIntBits(freqScale), newPos},
                        ((totalRows / 2) + 7) / 8, 1, 256, 1, 0);
                cuda.syncDevice();
                float[] rawQ = referenceProjection(x, wq, Q4K, outQ, in, null);
                float[] rawK = referenceProjection(x, wk, Q4K, outK, in, null);
                assertClose("projection-only Q", rawQ, cuda.downloadFloats(dyq, outQ), 2e-4);
                assertClose("projection-only K", rawK, cuda.downloadFloats(dyk, outK), 2e-4);

                // Dynamic-parameter NEOX RoPE reads [token, position] from the params block.
                float[] dynQ = rawQ.clone();
                float[] dynK = rawK.clone();
                refRope(dynQ, heads, headDim, ropeDim, theta, freqScale, newPos, true);
                refRope(dynK, kvHeads, headDim, ropeDim, theta, freqScale, newPos, true);
                long params = cuda.uploadRawInts(new int[]{123, newPos});
                try {
                    int pairs = (heads + kvHeads) * (ropeDim / 2);
                    cuda.launchRaw(cuda.fnRopeLlamaDualDyn(),
                            new long[]{dyq, dyk, params},
                            new int[]{outQ, outK, headDim, ropeDim,
                                    Float.floatToIntBits(theta), Float.floatToIntBits(freqScale), 1},
                            (pairs + 255) / 256, 1, 256, 1, 0);
                    cuda.syncDevice();
                    assertClose("dynamic neox rope Q", dynQ, cuda.downloadFloats(dyq, outQ), 2e-4);
                    assertClose("dynamic neox rope K", dynK, cuda.downloadFloats(dyk, outK), 2e-4);
                } finally {
                    cuda.freeDevicePtr(params, 8L);
                }

                // Batched NEOX RoPE (prefill path) over two rows.
                int seq = 2;
                float[] batchQ = new float[seq * outQ];
                float[] batchK = new float[seq * outK];
                for (int r = 0; r < seq; r++) {
                    System.arraycopy(rawQ, 0, batchQ, r * outQ, outQ);
                    System.arraycopy(rawK, 0, batchK, r * outK, outK);
                }
                float[] refBatchQ = batchQ.clone();
                float[] refBatchK = batchK.clone();
                for (int r = 0; r < seq; r++) {
                    float[] qRow = java.util.Arrays.copyOfRange(refBatchQ, r * outQ, (r + 1) * outQ);
                    float[] kRow = java.util.Arrays.copyOfRange(refBatchK, r * outK, (r + 1) * outK);
                    refRope(qRow, heads, headDim, ropeDim, theta, freqScale, newPos + r, true);
                    refRope(kRow, kvHeads, headDim, ropeDim, theta, freqScale, newPos + r, true);
                    System.arraycopy(qRow, 0, refBatchQ, r * outQ, outQ);
                    System.arraycopy(kRow, 0, refBatchK, r * outK, outK);
                }
                long dbqBatch = cuda.uploadRawFloats(batchQ);
                long dbkBatch = cuda.uploadRawFloats(batchK);
                try {
                    int pairs = seq * (heads + kvHeads) * (ropeDim / 2);
                    int grid = (pairs + 255) / 256;
                    cuda.launchRaw(cuda.fnRopeLlamaBatch(), new long[]{dbqBatch},
                            new int[]{outQ, headDim, ropeDim,
                                    Float.floatToIntBits(theta), Float.floatToIntBits(freqScale),
                                    newPos, seq, 1},
                            grid, 1, 256, 1, 0);
                    cuda.launchRaw(cuda.fnRopeLlamaBatch(), new long[]{dbkBatch},
                            new int[]{outK, headDim, ropeDim,
                                    Float.floatToIntBits(theta), Float.floatToIntBits(freqScale),
                                    newPos, seq, 1},
                            grid, 1, 256, 1, 0);
                    cuda.syncDevice();
                    assertClose("batch neox rope Q", refBatchQ,
                            cuda.downloadFloats(dbqBatch, batchQ.length), 2e-4);
                    assertClose("batch neox rope K", refBatchK,
                            cuda.downloadFloats(dbkBatch, batchK.length), 2e-4);
                } finally {
                    cuda.freeDevicePtr(dbqBatch, (long) batchQ.length * 4L);
                    cuda.freeDevicePtr(dbkBatch, (long) batchK.length * 4L);
                }
            } finally {
                cuda.freeDevicePtr(dx, (long) in * 4L);
                cuda.freeDevicePtr(dwq, wq.length);
                cuda.freeDevicePtr(dwk, wk.length);
                cuda.freeDevicePtr(dwv, wv.length);
                cuda.freeDevicePtr(dbq, (long) bq.length * 4L);
                cuda.freeDevicePtr(dbk, (long) bk.length * 4L);
                cuda.freeDevicePtr(dbv, (long) bv.length * 4L);
                cuda.freeDevicePtr(dyq, (long) outQ * 4L);
                cuda.freeDevicePtr(dyk, (long) outK * 4L);
                cuda.freeDevicePtr(dyv, (long) outK * 4L);
            }
        } finally {
            cuda.close();
        }
    }

    private static float[] referenceProjection(float[] x, byte[] rawW, int type,
                                               int out, int in, float[] bias) {
        float[] wf = GgufQuant.dequantize(type, rawW, (long) out * in);
        float[] y = new float[out];
        for (int r = 0; r < out; r++) {
            double acc = 0;
            for (int i = 0; i < in; i++) acc += (double) wf[r * in + i] * x[i];
            float v = (float) acc;
            if (bias != null) v += bias[r];
            y[r] = v;
        }
        return y;
    }

    private static void refRope(float[] data, int heads, int headDim, int ropeDim,
                                float theta, float freqScale, int pos, boolean neox) {
        int half = ropeDim / 2;
        for (int h = 0; h < heads; h++) {
            int base = h * headDim;
            for (int p = 0; p < half; p++) {
                int i = neox ? p : 2 * p;
                int j = neox ? p + half : 2 * p + 1;
                double inv = Math.pow(theta, -(double) (2 * p) / ropeDim) * freqScale;
                double angle = pos * inv;
                float c = (float) Math.cos(angle);
                float s = (float) Math.sin(angle);
                float a = data[base + i];
                float b = data[base + j];
                data[base + i] = a * c - b * s;
                data[base + j] = a * s + b * c;
            }
        }
    }

    private static void refHeadNorm(float[] data, int seq, int heads, int headDim,
                                    float[] weight, float eps) {
        for (int r = 0; r < seq; r++) {
            for (int h = 0; h < heads; h++) {
                int base = (r * heads + h) * headDim;
                double sum = 0;
                for (int d = 0; d < headDim; d++) {
                    double v = data[base + d];
                    sum += v * v;
                }
                float inv = (float) (1.0 / Math.sqrt(sum / headDim + eps));
                for (int d = 0; d < headDim; d++) {
                    data[base + d] = data[base + d] * inv * weight[d];
                }
            }
        }
    }

    private static float[] random(Random rnd, int n) {
        float[] a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float) (rnd.nextGaussian() * 0.7);
        return a;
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
        assertTrue(relRms <= relRmsLimit,
                what + " relRMS=" + relRms + " maxAbs=" + maxAbs + " limit=" + relRmsLimit);
    }

    private static byte[] genQ4K(Random rnd, int rows, int cols) {
        int blocks = rows * (cols / 256);
        byte[] w = new byte[blocks * 144];
        for (int b = 0; b < blocks; b++) {
            int o = b * 144;
            int d = Float.floatToFloat16(0.005f + 0.03f * rnd.nextFloat()) & 0xffff;
            int dm = Float.floatToFloat16(0.005f + 0.03f * rnd.nextFloat()) & 0xffff;
            w[o] = (byte) d;
            w[o + 1] = (byte) (d >>> 8);
            w[o + 2] = (byte) dm;
            w[o + 3] = (byte) (dm >>> 8);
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
            w[o + 208] = (byte) d;
            w[o + 209] = (byte) (d >>> 8);
        }
        return w;
    }
}
