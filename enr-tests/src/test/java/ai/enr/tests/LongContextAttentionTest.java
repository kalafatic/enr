package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Direct verification of the fused GQA attention kernel at long context lengths,
 * including beyond the previous ~12k-token dynamic shared-memory limit (gated).
 */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class LongContextAttentionTest {

    private static final int BLOCK = 256;

    @Test
    void attentionAtLongContext() throws Exception {
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        try {
            cuda.ensureFusedReady();
            int heads = 24, kvHeads = 8, headDim = 128, dModel = heads * headDim;
            int maxSeqLen = 16384;
            float scale = 1.0f / (float) Math.sqrt(headDim);

            for (int kvLen : new int[]{128, 1024, 4096, 8192, 12288, 16384}) {
                runCase(cuda, heads, kvHeads, headDim, dModel, maxSeqLen, kvLen, scale);
            }
        } finally {
            cuda.close();
        }
    }

    private static void runCase(CudaBackend cuda, int heads, int kvHeads, int headDim, int dModel,
                                int maxSeqLen, int kvLen, float scale) {
        Random rnd = new Random(42);
        float[] q = rand(rnd, dModel);
        int kvDim = kvHeads * headDim;
        float[] k = rand(rnd, kvDim * maxSeqLen);
        float[] v = rand(rnd, kvDim * maxSeqLen);

        long qd = cuda.uploadRawFloats(q);
        long kd = cuda.uploadRawFloats(k);
        long vd = cuda.uploadRawFloats(v);
        long out = cuda.allocateDevice((long) dModel * 4);

        int shared = (BLOCK + headDim) * 4;
        cuda.launchRaw(cuda.fnAttentionDecode(), new long[]{qd, kd, vd, out},
                new int[]{heads, kvHeads, headDim, kvLen, maxSeqLen, Float.floatToIntBits(scale)},
                heads, 1, BLOCK, 1, shared);
        cuda.syncDevice();
        float[] got = cuda.downloadFloats(out, dModel);

        float[] expected = cpuAttention(q, k, v, heads, kvHeads, headDim, kvLen, maxSeqLen, scale);
        double maxDiff = 0;
        for (int i = 0; i < dModel; i++) {
            maxDiff = Math.max(maxDiff, Math.abs((double) got[i] - expected[i]));
        }
        System.out.println("kvLen=" + kvLen + " maxDiff=" + maxDiff);
        assertTrue(maxDiff < 1e-3, "attention diverged at kvLen=" + kvLen + ": " + maxDiff);

        cuda.freeDevicePtr(qd, (long) dModel * 4);
        cuda.freeDevicePtr(kd, (long) kvDim * maxSeqLen * 4);
        cuda.freeDevicePtr(vd, (long) kvDim * maxSeqLen * 4);
        cuda.freeDevicePtr(out, (long) dModel * 4);
    }

    private static float[] cpuAttention(float[] q, float[] k, float[] v, int heads, int kvHeads,
                                        int headDim, int kvLen, int maxSeqLen, float scale) {
        int dModel = heads * headDim;
        float[] out = new float[dModel];
        int qPer = heads / kvHeads;
        for (int h = 0; h < heads; h++) {
            int kh = h / qPer;
            float maxV = Float.NEGATIVE_INFINITY;
            float[] scores = new float[kvLen];
            for (int c = 0; c < kvLen; c++) {
                float dot = 0;
                for (int d = 0; d < headDim; d++) {
                    dot += q[h * headDim + d] * k[(kh * maxSeqLen + c) * headDim + d];
                }
                scores[c] = dot * scale;
                if (scores[c] > maxV) maxV = scores[c];
            }
            float sum = 0;
            for (int c = 0; c < kvLen; c++) sum += Math.exp(scores[c] - maxV);
            for (int d = 0; d < headDim; d++) {
                float acc = 0;
                for (int c = 0; c < kvLen; c++) {
                    acc += Math.exp(scores[c] - maxV) / sum * v[(kh * maxSeqLen + c) * headDim + d];
                }
                out[h * headDim + d] = acc;
            }
        }
        return out;
    }

    private static float[] rand(Random rnd, int n) {
        float[] a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float) rnd.nextGaussian();
        return a;
    }
}
