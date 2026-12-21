package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.compute.cuda.CudaBackend;
import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/** Direct numerical checks of the reusable dense-extension CUDA kernels. */
class DenseExtensionKernelsTest {

    @Test
    void q5KGemvMatchesCpuQuantizedReference() {
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        CpuBackend cpu = new CpuBackend(1);
        try {
            Random r = new Random(31);
            int in = 512, out = 5, seq = 4;
            int blocksPerRow = in / 256;
            byte[] raw = new byte[out * blocksPerRow * 176];
            for (int i = 0; i < raw.length; i++) raw[i] = (byte) r.nextInt(256);
            // Keep the f16 d/dmin words finite/small in each block.
            for (int row = 0; row < out; row++) {
                for (int b = 0; b < blocksPerRow; b++) {
                    int off = (row * blocksPerRow + b) * 176;
                    short d = floatToHalf(0.01f), dm = floatToHalf(0.005f);
                    raw[off] = (byte) (d & 0xff);
                    raw[off + 1] = (byte) ((d >> 8) & 0xff);
                    raw[off + 2] = (byte) (dm & 0xff);
                    raw[off + 3] = (byte) ((dm >> 8) & 0xff);
                }
            }
            QuantizedWeight qw = new QuantizedWeight(GgufQuant.GGML_TYPE_Q5_K, out, in, raw);
            float[] x = rand(r, seq * in);
            float[] ref = cpu.matmulQuantized(FloatTensor.of(x, seq, in), qw).data();
            long dx = cuda.uploadRawFloats(x);
            long dw = cuda.quantizedWeightDevicePtr(qw);
            long dy = cuda.allocateDevice((long) seq * out * 4);
            try {
                cuda.launchRaw(cuda.fnGemvQ5KBatch(), new long[]{dx, dw, dy},
                        new int[]{in, out, seq}, (out + 7) / 8, seq, 256, 1, 0);
                cuda.syncDevice();
                float[] got = cuda.downloadFloats(dy, seq * out);
                double max = 0;
                for (int i = 0; i < got.length; i++) max = Math.max(max, Math.abs(got[i] - ref[i]));
                System.out.println("q5_k_batch maxDiff=" + max);
                assertTrue(max < 1e-3, "Q5_K batch diff " + max);
                cuda.launchRaw(cuda.fnGemvQ5KWarp(), new long[]{dx, dw, dy},
                        new int[]{in, out}, (out + 7) / 8, 1, 256, 1, 0);
                cuda.syncDevice();
                float[] one = cuda.downloadFloats(dy, out);
                double maxOne = 0;
                for (int i = 0; i < out; i++) maxOne = Math.max(maxOne, Math.abs(one[i] - ref[i]));
                System.out.println("q5_k_warp maxDiff=" + maxOne);
                assertTrue(maxOne < 1e-3, "Q5_K warp diff " + maxOne);
            } finally {
                cuda.freeDevicePtr(dx, x.length * 4L);
                cuda.freeDevicePtr(dw, raw.length);
                cuda.freeDevicePtr(dy, (long) seq * out * 4L);
            }
            // Q5_K embedding lookup vs CPU row dequantization.
            byte[] eraw = new byte[3 * blocksPerRow * 176];
            for (int i = 0; i < eraw.length; i++) eraw[i] = (byte) r.nextInt(256);
            for (int row = 0; row < 3; row++) {
                int off = row * blocksPerRow * 176;
                short d = floatToHalf(0.01f), dm = floatToHalf(0.005f);
                eraw[off] = (byte) (d & 0xff);
                eraw[off + 1] = (byte) ((d >> 8) & 0xff);
                eraw[off + 2] = (byte) (dm & 0xff);
                eraw[off + 3] = (byte) ((dm >> 8) & 0xff);
            }
            QuantizedWeight emb = new QuantizedWeight(GgufQuant.GGML_TYPE_Q5_K, 3, in, eraw);
            float[] rowRef = new float[in];
            emb.getRow(1, rowRef);
            long de = cuda.quantizedWeightDevicePtr(emb);
            long dout = cuda.allocateDevice((long) in * 4);
            try {
                cuda.launchRaw(cuda.fnEmbeddingQ5K(), new long[]{de, dout},
                        new int[]{1, in, 3}, (in + 255) / 256, 1, 256, 1, 0);
                cuda.syncDevice();
                float[] got = cuda.downloadFloats(dout, in);
                double max = 0;
                for (int i = 0; i < in; i++) max = Math.max(max, Math.abs(got[i] - rowRef[i]));
                System.out.println("q5_k_embedding maxDiff=" + max);
                assertTrue(max < 1e-4, "Q5_K embedding diff " + max);
            } finally {
                cuda.freeDevicePtr(de, eraw.length);
                cuda.freeDevicePtr(dout, (long) in * 4L);
            }
        } finally {
            cuda.close();
            cpu.close();
        }
    }

    @Test
    void q2KAndQ3KGemvMatchCpuQuantizedReference() {
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        CpuBackend cpu = new CpuBackend(1);
        try {
            Random r = new Random(41);
            int in = 512, out = 4, seq = 3;
            int blocksPerRow = in / 256;
            for (int type : new int[]{GgufQuant.GGML_TYPE_Q2_K, GgufQuant.GGML_TYPE_Q3_K}) {
                int blockBytes = type == GgufQuant.GGML_TYPE_Q2_K ? 84 : 110;
                byte[] raw = new byte[out * blocksPerRow * blockBytes];
                for (int i = 0; i < raw.length; i++) raw[i] = (byte) r.nextInt(256);
                for (int row = 0; row < out; row++) {
                    for (int b = 0; b < blocksPerRow; b++) {
                        int off = (row * blocksPerRow + b) * blockBytes;
                        short d = floatToHalf(0.01f), dm = floatToHalf(0.005f);
                        if (type == GgufQuant.GGML_TYPE_Q2_K) {
                            raw[off + 80] = (byte) (d & 0xff); raw[off + 81] = (byte) ((d >> 8) & 0xff);
                            raw[off + 82] = (byte) (dm & 0xff); raw[off + 83] = (byte) ((dm >> 8) & 0xff);
                        } else {
                            raw[off + 108] = (byte) (d & 0xff); raw[off + 109] = (byte) ((d >> 8) & 0xff);
                        }
                    }
                }
                QuantizedWeight qw = new QuantizedWeight(type, out, in, raw);
                float[] x = rand(r, seq * in);
                float[] ref = cpu.matmulQuantized(FloatTensor.of(x, seq, in), qw).data();
                long dx = cuda.uploadRawFloats(x);
                long dw = cuda.quantizedWeightDevicePtr(qw);
                long dy = cuda.allocateDevice((long) seq * out * 4);
                try {
                    cuda.launchRaw(cuda.fnGemvExtraBatch(), new long[]{dx, dw, dy},
                            new int[]{in, out, seq, type}, (out + 7) / 8, seq, 256, 1, 0);
                    cuda.syncDevice();
                    float[] got = cuda.downloadFloats(dy, seq * out);
                    double max = 0;
                    for (int i = 0; i < got.length; i++) max = Math.max(max, Math.abs(got[i] - ref[i]));
                    System.out.println("quant type=" + type + " batch maxDiff=" + max);
                    assertTrue(max < 1e-3, "type " + type + " batch diff " + max);
                    cuda.launchRaw(cuda.fnGemvExtraWarp(), new long[]{dx, dw, dy},
                            new int[]{in, out, type}, (out + 7) / 8, 1, 256, 1, 0);
                    cuda.syncDevice();
                    float[] one = cuda.downloadFloats(dy, out);
                    double maxOne = 0;
                    for (int i = 0; i < out; i++) maxOne = Math.max(maxOne, Math.abs(one[i] - ref[i]));
                    System.out.println("quant type=" + type + " warp maxDiff=" + maxOne);
                    assertTrue(maxOne < 1e-3, "type " + type + " warp diff " + maxOne);
                } finally {
                    cuda.freeDevicePtr(dx, x.length * 4L);
                    cuda.freeDevicePtr(dw, raw.length);
                    cuda.freeDevicePtr(dy, (long) seq * out * 4L);
                }
                // Embedding helper
                QuantizedWeight emb = new QuantizedWeight(type, 3, in,
                        java.util.Arrays.copyOf(raw, 3 * blocksPerRow * blockBytes));
                float[] rowRef = new float[in];
                emb.getRow(1, rowRef);
                long de = cuda.quantizedWeightDevicePtr(emb);
                long dout = cuda.allocateDevice((long) in * 4);
                try {
                    cuda.launchRaw(cuda.fnEmbeddingExtra(), new long[]{de, dout},
                            new int[]{1, in, type}, (in + 255) / 256, 1, 256, 1, 0);
                    cuda.syncDevice();
                    float[] got = cuda.downloadFloats(dout, in);
                    double max = 0;
                    for (int i = 0; i < in; i++) max = Math.max(max, Math.abs(got[i] - rowRef[i]));
                    System.out.println("quant type=" + type + " embedding maxDiff=" + max);
                    assertTrue(max < 1e-4, "type " + type + " embedding diff " + max);
                } finally {
                    cuda.freeDevicePtr(de, emb.rawSizeBytes());
                    cuda.freeDevicePtr(dout, (long) in * 4L);
                }
            }
        } finally {
            cuda.close();
            cpu.close();
        }
    }

    private static short floatToHalf(float f) {
        int bits = Float.floatToRawIntBits(f);
        int sign = (bits >>> 16) & 0x8000;
        int exp = ((bits >>> 23) & 0xff) - 127 + 15;
        int mant = bits & 0x7fffff;
        if (exp <= 0) return (short) sign;
        if (exp >= 31) return (short) (sign | 0x7c00);
        return (short) (sign | (exp << 10) | (mant >>> 13));
    }

    private static float[] rand(Random r, int n) {
        float[] a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float) (r.nextGaussian() * 0.5);
        return a;
    }

    @Test
    void rowNormRMSAndLayerNormMatchReference() {
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        try {
            Random r = new Random(11);
            int rows = 3, dim = 97;
            float[] x = rand(r, rows * dim);
            float[] w = rand(r, dim);
            float[] b = rand(r, dim);
            long dx = cuda.uploadRawFloats(x);
            long dw = cuda.uploadRawFloats(w);
            long db = cuda.uploadRawFloats(b);
            long dy = cuda.allocateDevice((long) x.length * 4);
            try {
                for (int mode = 0; mode < 2; mode++) {
                    cuda.launchRaw(cuda.fnRowNorm(), new long[]{dx, dw, db, dy},
                            new int[]{rows, dim, Float.floatToIntBits(1e-5f), mode},
                            rows, 1, 256, 1, 0);
                    cuda.syncDevice();
                    float[] got = cuda.downloadFloats(dy, x.length);
                    float[] ref = new float[x.length];
                    for (int row = 0; row < rows; row++) {
                        int off = row * dim;
                        double sum = 0;
                        for (int i = 0; i < dim; i++) sum += x[off + i];
                        double mean = mode == 1 ? sum / dim : 0.0;
                        double sq = 0;
                        for (int i = 0; i < dim; i++) {
                            double v = x[off + i] - mean;
                            sq += v * v;
                        }
                        double inv = 1.0 / Math.sqrt(sq / dim + 1e-5);
                        for (int i = 0; i < dim; i++) {
                            ref[off + i] = (float) (((x[off + i] - mean) * inv) * w[i] + b[i]);
                        }
                    }
                    double max = 0;
                    for (int i = 0; i < x.length; i++) max = Math.max(max, Math.abs(got[i] - ref[i]));
                    System.out.println("row_norm mode=" + mode + " maxDiff=" + max);
                    assertTrue(max < 1e-4, "row_norm mode " + mode + " diff " + max);
                }
            } finally {
                cuda.freeDevicePtr(dx, x.length * 4L);
                cuda.freeDevicePtr(dw, dim * 4L);
                cuda.freeDevicePtr(db, dim * 4L);
                cuda.freeDevicePtr(dy, x.length * 4L);
            }
        } finally {
            cuda.close();
        }
    }

    @Test
    void activationAndSoftcapKernelsMatchReference() {
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        try {
            Random r = new Random(17);
            int n = 513;
            float[] g = rand(r, n), u = rand(r, n);
            long dg = cuda.uploadRawFloats(g);
            long du = cuda.uploadRawFloats(u);
            long dy = cuda.allocateDevice((long) n * 4);
            try {
                for (int mode = 0; mode < 3; mode++) {
                    cuda.launchRaw(cuda.fnGatedActivation(), new long[]{dg, du, dy},
                            new int[]{n, mode}, (n + 255) / 256, 1, 256, 1, 0);
                    cuda.syncDevice();
                    float[] got = cuda.downloadFloats(dy, n);
                    double max = 0;
                    for (int i = 0; i < n; i++) {
                        double a = mode == 0 ? g[i] / (1 + Math.exp(-g[i]))
                                : mode == 1 ? 0.5 * g[i] * (1 + Math.tanh(0.7978845608028654 * (g[i] + 0.044715 * g[i] * g[i] * g[i])))
                                : (g[i] > 0 ? g[i] * g[i] : 0);
                        max = Math.max(max, Math.abs(got[i] - a * u[i]));
                    }
                    System.out.println("gated_activation mode=" + mode + " maxDiff=" + max);
                    assertTrue(max < 1e-5, "gated mode " + mode + " diff " + max);
                }
                for (int mode = 0; mode < 3; mode++) {
                    cuda.copyHostToDevice(g, dg);
                    cuda.launchRaw(cuda.fnInplaceActivation(), new long[]{dg},
                            new int[]{n, mode}, (n + 255) / 256, 1, 256, 1, 0);
                    cuda.syncDevice();
                    float[] got = cuda.downloadFloats(dg, n);
                    double max = 0;
                    for (int i = 0; i < n; i++) {
                        double a = mode == 0 ? g[i] / (1 + Math.exp(-g[i]))
                                : mode == 1 ? 0.5 * g[i] * (1 + Math.tanh(0.7978845608028654 * (g[i] + 0.044715 * g[i] * g[i] * g[i])))
                                : (g[i] > 0 ? g[i] * g[i] : 0);
                        max = Math.max(max, Math.abs(got[i] - a));
                    }
                    System.out.println("inplace_activation mode=" + mode + " maxDiff=" + max);
                    assertTrue(max < 1e-5, "inplace mode " + mode + " diff " + max);
                }
                float cap = 30f;
                cuda.copyHostToDevice(g, dg);
                cuda.launchRaw(cuda.fnLogitSoftcap(), new long[]{dg},
                        new int[]{n, Float.floatToIntBits(cap)}, (n + 255) / 256, 1, 256, 1, 0);
                cuda.syncDevice();
                float[] got = cuda.downloadFloats(dg, n);
                double max = 0;
                for (int i = 0; i < n; i++) max = Math.max(max, Math.abs(got[i] - cap * Math.tanh(g[i] / cap)));
                System.out.println("logit_softcap maxDiff=" + max);
                assertTrue(max < 1e-5);
            } finally {
                cuda.freeDevicePtr(dg, n * 4L);
                cuda.freeDevicePtr(du, n * 4L);
                cuda.freeDevicePtr(dy, n * 4L);
            }
        } finally {
            cuda.close();
        }
    }

    @Test
    void genericAttentionDecodeAndPrefillMatchReference() {
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        try {
            Random r = new Random(23);
            int heads = 4, kvHeads = 2, headDim = 80, seq = 5, capacity = 12;
            int window = 3;
            float softcap = 20f;
            float scale = 1f / (float) Math.sqrt(headDim);
            float[] q = rand(r, seq * heads * headDim);
            float[] k = new float[seq * kvHeads * headDim];
            float[] v = new float[seq * kvHeads * headDim];
            float[] kAll = new float[capacity * kvHeads * headDim];
            float[] vAll = new float[capacity * kvHeads * headDim];
            for (int t = 0; t < seq; t++) {
                for (int i = 0; i < kvHeads * headDim; i++) {
                    k[t * kvHeads * headDim + i] = (float) (r.nextGaussian() * 0.3);
                    v[t * kvHeads * headDim + i] = (float) (r.nextGaussian() * 0.3);
                    kAll[t * kvHeads * headDim + i] = k[t * kvHeads * headDim + i];
                    vAll[t * kvHeads * headDim + i] = v[t * kvHeads * headDim + i];
                }
            }
            // Reference for prefill layout [seq][heads][headDim], cache head-major.
            float[] refOut = new float[seq * heads * headDim];
            int group = heads / kvHeads;
            for (int h = 0; h < heads; h++) {
                int kh = h / group;
                for (int t = 0; t < seq; t++) {
                    int minC = Math.max(0, t - window + 1);
                    double max = -1e30;
                    double[] sc = new double[t - minC + 1];
                    for (int c = minC; c <= t; c++) {
                        double dot = 0;
                        for (int d = 0; d < headDim; d++) {
                            dot += q[(t * heads + h) * headDim + d] * kAll[(c * kvHeads + kh) * headDim + d];
                        }
                        double s = dot * scale;
                        s = softcap * Math.tanh(s / softcap);
                        sc[c - minC] = s;
                        max = Math.max(max, s);
                    }
                    double sum = 0;
                    for (int i = 0; i < sc.length; i++) { sc[i] = Math.exp(sc[i] - max); sum += sc[i]; }
                    for (int c = minC; c <= t; c++) {
                        double p = sc[c - minC] / sum;
                        for (int d = 0; d < headDim; d++) {
                            refOut[(t * heads + h) * headDim + d] += (float)
                                    (p * vAll[(c * kvHeads + kh) * headDim + d]);
                        }
                    }
                }
            }
            // Use cache layout head-major [kvHead][capacity][headDim] in kernel.
            float[] cacheK = new float[kvHeads * capacity * headDim];
            float[] cacheV = new float[kvHeads * capacity * headDim];
            for (int kh = 0; kh < kvHeads; kh++) {
                for (int t = 0; t < seq; t++) {
                    for (int d = 0; d < headDim; d++) {
                        cacheK[(kh * capacity + t) * headDim + d] = kAll[(t * kvHeads + kh) * headDim + d];
                        cacheV[(kh * capacity + t) * headDim + d] = vAll[(t * kvHeads + kh) * headDim + d];
                    }
                }
            }
            long dq = cuda.uploadRawFloats(q);
            long dck = cuda.uploadRawFloats(cacheK);
            long dcv = cuda.uploadRawFloats(cacheV);
            long dout = cuda.allocateDevice((long) refOut.length * 4);
            try {
                cuda.launchRaw(cuda.fnAttentionPrefillExt(), new long[]{dq, dck, dcv, dout},
                        new int[]{seq, heads, kvHeads, headDim, capacity, 0, window,
                                Float.floatToIntBits(scale), Float.floatToIntBits(softcap)},
                        (seq + 7) / 8, heads, 256, 1, 0);
                cuda.syncDevice();
                float[] got = cuda.downloadFloats(dout, refOut.length);
                double max = 0;
                for (int i = 0; i < got.length; i++) max = Math.max(max, Math.abs(got[i] - refOut[i]));
                System.out.println("attention_prefill_ext maxDiff=" + max);
                assertTrue(max < 2e-5, "prefill attention diff " + max);

                // Decode one token at pos=seq into a zeroed cache prefix.
                int pos = seq;
                float[] qOne = new float[heads * headDim];
                for (int h = 0; h < heads; h++) {
                    System.arraycopy(q, (0 * heads + h) * headDim, qOne, h * headDim, headDim);
                }
                // Recompute decode reference for qOne at absolute position pos over existing cache + new k/v.
                float[] kNew = k, vNew = v;
                float[] cacheKDec = cacheK.clone();
                float[] cacheVDec = cacheV.clone();
                // append new token values for layer cache from token 0 of k/v (arbitrary)
                float[] refOne = new float[heads * headDim];
                for (int h = 0; h < heads; h++) {
                    int kh = h / group;
                    int minC = Math.max(0, pos - window + 1);
                    int n = pos - minC + 1;
                    double[] sc = new double[n];
                    double maxS = -1e30;
                    for (int c = minC; c <= pos; c++) {
                        double dot = 0;
                        for (int d = 0; d < headDim; d++) {
                            float kd = c == pos ? kNew[kh * headDim + d]
                                    : cacheKDec[(kh * capacity + c) * headDim + d];
                            dot += qOne[h * headDim + d] * kd;
                        }
                        double s = dot * scale;
                        s = softcap * Math.tanh(s / softcap);
                        sc[c - minC] = s;
                        maxS = Math.max(maxS, s);
                    }
                    double sum = 0;
                    for (int i = 0; i < n; i++) { sc[i] = Math.exp(sc[i] - maxS); sum += sc[i]; }
                    for (int c = minC; c <= pos; c++) {
                        double p = sc[c - minC] / sum;
                        for (int d = 0; d < headDim; d++) {
                            float vd = c == pos ? vNew[kh * headDim + d]
                                    : cacheVDec[(kh * capacity + c) * headDim + d];
                            refOne[h * headDim + d] += (float) (p * vd);
                        }
                    }
                }
                long dq1 = cuda.uploadRawFloats(qOne);
                long dk1 = cuda.uploadRawFloats(kNew);
                long dv1 = cuda.uploadRawFloats(vNew);
                long dck1 = cuda.uploadRawFloats(cacheKDec);
                long dcv1 = cuda.uploadRawFloats(cacheVDec);
                long dout1 = cuda.allocateDevice((long) heads * headDim * 4);
                try {
                    cuda.launchRaw(cuda.fnAttentionDecodeExt(),
                            new long[]{dq1, dk1, dv1, dck1, dcv1, dout1},
                            new int[]{heads, kvHeads, headDim, pos + 1, capacity, window,
                                    Float.floatToIntBits(scale), Float.floatToIntBits(softcap), pos},
                            heads, 1, 256, 1, (8 * (headDim + 1) + 16) * 4);
                    cuda.syncDevice();
                    float[] gotOne = cuda.downloadFloats(dout1, refOne.length);
                    double maxOne = 0;
                    for (int i = 0; i < gotOne.length; i++) maxOne = Math.max(maxOne, Math.abs(gotOne[i] - refOne[i]));
                    System.out.println("attention_decode_ext maxDiff=" + maxOne);
                    assertTrue(maxOne < 2e-5, "decode attention diff " + maxOne);
                } finally {
                    cuda.freeDevicePtr(dq1, qOne.length * 4L);
                    cuda.freeDevicePtr(dk1, kNew.length * 4L);
                    cuda.freeDevicePtr(dv1, vNew.length * 4L);
                    cuda.freeDevicePtr(dck1, cacheKDec.length * 4L);
                    cuda.freeDevicePtr(dcv1, cacheVDec.length * 4L);
                    cuda.freeDevicePtr(dout1, refOne.length * 4L);
                }
            } finally {
                cuda.freeDevicePtr(dq, q.length * 4L);
                cuda.freeDevicePtr(dck, cacheK.length * 4L);
                cuda.freeDevicePtr(dcv, cacheV.length * 4L);
                cuda.freeDevicePtr(dout, refOut.length * 4L);
            }
        } finally {
            cuda.close();
        }
    }
}
