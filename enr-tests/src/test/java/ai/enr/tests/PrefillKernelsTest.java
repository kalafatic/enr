package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.compute.cuda.CudaBackend;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/** Direct numerical checks of the new batched prefill CUDA kernels against CPU references. */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class PrefillKernelsTest {

    private static float[] rand(int n, int seed) {
        Random r = new Random(seed);
        float[] a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float) (r.nextGaussian() * 0.1);
        return a;
    }

    @Test
    void batchGemvMatchesCpuForQuantizedWeights() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        CpuBackend cpu = new CpuBackend(1);
        try {
            for (String name : new String[]{"blk.0.attn_q.weight", "blk.0.ffn_gate.weight", "blk.0.attn_k.weight"}) {
                QuantizedWeight qw = model.requireTensor(name).quantizedWeight();
                int seq = 3;
                float[] x = rand(seq * qw.cols(), 7);
                long dx = cuda.uploadRawFloats(x);
                long dw = cuda.quantizedWeightDevicePtr(qw);
                long dy = cuda.allocateDevice((long) seq * qw.rows() * 4L);
                long fn = qw.ggmlType() == 0 ? 0 : (qw.ggmlType() == 12
                        ? cuda.fnGemvQ4KBatch() : cuda.fnGemvQ6KBatch());
                int shared = 16 * 256 * 4;
                cuda.launchRaw(fn, new long[]{dx, dw, dy}, new int[]{qw.cols(), qw.rows(), seq},
                        (qw.rows() + 7) / 8, (seq + 15) / 16, 256, 1, shared);
                cuda.syncDevice();
                float[] got = cuda.downloadFloats(dy, seq * qw.rows());
                float[] ref = cpu.matmulQuantized(FloatTensor.of(x, seq, qw.cols()), qw).data();
                double max = maxAbsDiff(got, ref);
                System.out.println(name + " batch maxDiff=" + max + " sample got=" + got[0] + " ref=" + ref[0]);
                assertTrue(max < 1e-3, name + " batch gemv differs: " + max);
                cuda.freeDevicePtr(dx, x.length * 4L);
                cuda.freeDevicePtr(dy, (long) seq * qw.rows() * 4L);
            }
        } finally {
            cuda.close();
            cpu.close();
        }
    }

    @Test
    void embeddingBatchMatchesRowLookup() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        try {
            QuantizedWeight emb = model.requireTensor("token_embd.weight").quantizedWeight();
            int dModel = model.architecture().dModel();
            int[] toks = {128000, 9906, 11, 358};
            long dt = cuda.uploadRawInts(toks);
            long dw = cuda.quantizedWeightDevicePtr(emb);
            long dout = cuda.allocateDevice((long) toks.length * dModel * 4L);
            long fn = emb.ggmlType() == 12 ? cuda.fnEmbeddingBatchQ4K() : cuda.fnEmbeddingBatchQ6K();
            cuda.launchRaw(fn, new long[]{dw, dw, dt, dout}, new int[]{dModel, toks.length},
                    toks.length, 1, 256, 1, 0);
            cuda.syncDevice();
            float[] got = cuda.downloadFloats(dout, toks.length * dModel);
            float[] row = new float[dModel];
            for (int r = 0; r < toks.length; r++) {
                emb.getRow(toks[r], row);
                double max = maxAbsDiff(java.util.Arrays.copyOfRange(got, r * dModel, (r + 1) * dModel), row);
                System.out.println("embedding row " + r + " maxDiff=" + max);
                assertTrue(max < 1e-5, "embedding row " + r + " differs: " + max);
            }
            cuda.freeDevicePtr(dt, toks.length * 4L);
            cuda.freeDevicePtr(dout, (long) toks.length * dModel * 4L);
        } finally {
            cuda.close();
        }
    }

    @Test
    void ropeBatchMatchesJavaReference() {
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        try {
            int seq = 3, heads = 2, headDim = 16, ropeDim = 8;
            float[] orig = rand(seq * heads * headDim, 13);
            float[] expected = orig.clone();
            float theta = 10000f;
            int pos0 = 5;
            for (int r = 0; r < seq; r++) {
                int pos = pos0 + r;
                for (int h = 0; h < heads; h++) {
                    int off = (r * heads + h) * headDim;
                    for (int i = 0; i < ropeDim; i += 2) {
                        float inv = (float) (1.0 / Math.pow(theta, (double) i / ropeDim));
                        double ang = (double) pos * inv;
                        float c = (float) Math.cos(ang), s = (float) Math.sin(ang);
                        float a = expected[off + i], b = expected[off + i + 1];
                        expected[off + i] = a * c - b * s;
                        expected[off + i + 1] = a * s + b * c;
                    }
                }
            }
            long d = cuda.uploadRawFloats(orig);
            cuda.launchRaw(cuda.fnRopeLlamaBatch(), new long[]{d},
                    new int[]{heads * headDim, headDim, ropeDim,
                            Float.floatToIntBits(theta), Float.floatToIntBits(1f), pos0, seq, 0},
                    (seq * heads * (ropeDim / 2) + 255) / 256, 1, 256, 1, 0);
            cuda.syncDevice();
            float[] got = cuda.downloadFloats(d, orig.length);
            double max = maxAbsDiff(got, expected);
            System.out.println("rope maxDiff=" + max);
            assertTrue(max < 1e-5, "rope kernel mismatch: " + max);
            cuda.freeDevicePtr(d, orig.length * 4L);
        } finally {
            cuda.close();
        }
    }

    @Test
    void kvAppendBatchMatchesDecodeLayout() {
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        try {
            int kvDim = 16, headDim = 8, capacity = 8, pos0 = 2, seq = 3;
            int kvHeads = kvDim / headDim;
            float[] k = rand(seq * kvDim, 21);
            float[] v = rand(seq * kvDim, 22);
            long ck = cuda.allocateDevice((long) kvHeads * capacity * headDim * 4L);
            long cv = cuda.allocateDevice((long) kvHeads * capacity * headDim * 4L);
            long dk = cuda.uploadRawFloats(k);
            long dv = cuda.uploadRawFloats(v);
            cuda.launchRaw(cuda.fnKvAppendBatch(), new long[]{ck, cv, dk, dv},
                    new int[]{kvDim, headDim, capacity, pos0, seq},
                    (seq * kvDim + 255) / 256, 1, 256, 1, 0);
            cuda.syncDevice();
            float[] gotK = cuda.downloadFloats(ck, kvHeads * capacity * headDim);
            float[] gotV = cuda.downloadFloats(cv, kvHeads * capacity * headDim);
            for (int r = 0; r < seq; r++) {
                for (int dim = 0; dim < kvDim; dim++) {
                    int head = dim / headDim, d = dim % headDim;
                    int dst = ((head * capacity) + pos0 + r) * headDim + d;
                    assertEquals(k[r * kvDim + dim], gotK[dst], 1e-6);
                    assertEquals(v[r * kvDim + dim], gotV[dst], 1e-6);
                }
            }
            System.out.println("kv append layout OK");
            cuda.freeDevicePtr(ck, (long) kvHeads * capacity * headDim * 4L);
            cuda.freeDevicePtr(cv, (long) kvHeads * capacity * headDim * 4L);
            cuda.freeDevicePtr(dk, k.length * 4L);
            cuda.freeDevicePtr(dv, v.length * 4L);
        } finally {
            cuda.close();
        }
    }

    @Test
    void attentionPrefillMatchesCpuAttention() {
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        CpuBackend cpu = new CpuBackend(1);
        try {
            int heads = 4, kvHeads = 2, headDim = 128, seq = 5, pos0 = 0, capacity = 16;
            float[] q = rand(seq * heads * headDim, 31);
            // Build KV cache with seq tokens.
            float[] kFlat = rand(seq * kvHeads * headDim, 32);
            float[] vFlat = rand(seq * kvHeads * headDim, 33);
            long ck = cuda.allocateDevice((long) kvHeads * capacity * headDim * 4L);
            long cv = cuda.allocateDevice((long) kvHeads * capacity * headDim * 4L);
            long dq = cuda.uploadRawFloats(q);
            long dk = cuda.uploadRawFloats(kFlat);
            long dv = cuda.uploadRawFloats(vFlat);
            long dout = cuda.allocateDevice((long) seq * heads * headDim * 4L);
            cuda.launchRaw(cuda.fnKvAppendBatch(), new long[]{ck, cv, dk, dv},
                    new int[]{kvHeads * headDim, headDim, capacity, pos0, seq},
                    (seq * kvHeads * headDim + 255) / 256, 1, 256, 1, 0);
            cuda.syncDevice();
            float scale = 1f / (float) Math.sqrt(headDim);
            cuda.launchRaw(cuda.fnAttentionPrefill(), new long[]{dq, ck, cv, dout},
                    new int[]{seq, heads, kvHeads, headDim, capacity, pos0,
                            Float.floatToIntBits(scale)},
                    (seq + 15) / 16, heads, 256, 1, headDim * 81 * 4);
            cuda.syncDevice();
            float[] got = cuda.downloadFloats(dout, seq * heads * headDim);

            // CPU reference
            float[] ref = new float[seq * heads * headDim];
            int group = heads / kvHeads;
            for (int h = 0; h < heads; h++) {
                int kh = h / group;
                for (int r = 0; r < seq; r++) {
                    double max = -1e30, sum = 0;
                    float[] sc = new float[r + 1];
                    for (int c = 0; c <= r; c++) {
                        double dot = 0;
                        for (int d = 0; d < headDim; d++) {
                            dot += q[(r * heads + h) * headDim + d]
                                    * kFlat[(c * kvHeads + kh) * headDim + d];
                        }
                        sc[c] = (float) (dot * scale);
                        max = Math.max(max, sc[c]);
                    }
                    for (int c = 0; c <= r; c++) {
                        sc[c] = (float) Math.exp(sc[c] - max);
                        sum += sc[c];
                    }
                    for (int c = 0; c <= r; c++) {
                        float p = (float) (sc[c] / sum);
                        for (int d = 0; d < headDim; d++) {
                            ref[(r * heads + h) * headDim + d] +=
                                    p * vFlat[(c * kvHeads + kh) * headDim + d];
                        }
                    }
                }
            }
            double maxd = maxAbsDiff(got, ref);
            System.out.println("attention prefill maxDiff=" + maxd);
            assertTrue(maxd < 1e-4, "attention prefill mismatch: " + maxd);
            cuda.freeDevicePtr(ck, (long) kvHeads * capacity * headDim * 4L);
            cuda.freeDevicePtr(cv, (long) kvHeads * capacity * headDim * 4L);
            cuda.freeDevicePtr(dq, q.length * 4L);
            cuda.freeDevicePtr(dk, kFlat.length * 4L);
            cuda.freeDevicePtr(dv, vFlat.length * 4L);
            cuda.freeDevicePtr(dout, (long) seq * heads * headDim * 4L);
        } finally {
            cuda.close();
            cpu.close();
        }
    }

    @Test
    void tensorCorePrefillGemmMatchesCpuWithinFp16Tolerance() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        CpuBackend cpu = new CpuBackend(1);
        try {
            QuantizedWeight w = model.requireTensor("blk.0.attn_q.weight").quantizedWeight();
            int in = w.cols(), out = w.rows(), seq = 16;
            float[] x = rand(seq * in, 61);
            FloatTensor ref = cpu.matmulQuantized(FloatTensor.of(x, seq, in), w);
            long dx = cuda.uploadRawFloats(x);
            long dw = cuda.quantizedWeightDevicePtr(w);
            long dwF16 = cuda.allocateDevice((long) out * in * 2L);
            long dy = cuda.allocateDevice((long) seq * out * 4L);
            cuda.launchRaw(cuda.fnDequantQ4KF16(), new long[]{dw, dwF16},
                    new int[]{in, out}, out, 1, 256, 1, 0);
            int shared = (128 * 72 + 64 * 72) * 2;
            cuda.launchRaw(cuda.fnGemmF16Mma(), new long[]{dx, dwF16, dy},
                    new int[]{in, out, seq}, (out + 63) / 64, (seq + 127) / 128,
                    256, 1, shared);
            cuda.syncDevice();
            float[] got = cuda.downloadFloats(dy, seq * out);
            double maxd = maxAbsDiff(ref.data(), got);
            double maxAbs = 0;
            for (float v : ref.data()) maxAbs = Math.max(maxAbs, Math.abs(v));
            double rel = maxd / Math.max(1.0, maxAbs);
            System.out.println("tensor-core prefill q4_k maxDiff=" + maxd + " rel=" + rel);
            assertTrue(rel < 2e-3, "tensor-core prefill error too large: maxDiff=" + maxd + " rel=" + rel);
            cuda.freeDevicePtr(dx, (long) x.length * 4L);
            cuda.freeDevicePtr(dwF16, (long) out * in * 2L);
            cuda.freeDevicePtr(dy, (long) seq * out * 4L);
        } finally {
            cuda.close();
            cpu.close();
        }
    }

    private static double maxAbsDiff(float[] a, float[] b) {
        double m = 0;
        for (int i = 0; i < Math.min(a.length, b.length); i++) {
            m = Math.max(m, Math.abs((double) a[i] - b[i]));
        }
        return m;
    }
}
