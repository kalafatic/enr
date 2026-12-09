package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.compute.cuda.CudaBackend;
import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Numerical correctness of the CUDA Q4_K/Q6_K quantized GEMV kernels against the
 * trusted CPU backend. Runs only when a CUDA device is present.
 */
class QuantizedCudaKernelTest {

    @Test
    void q4KMatchesCpu() {
        assertMatches(GgufQuant.GGML_TYPE_Q4_K);
    }

    @Test
    void q6KMatchesCpu() {
        assertMatches(GgufQuant.GGML_TYPE_Q6_K);
    }

    private static void assertMatches(int ggmlType) {
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(),
                "CUDA device not available");
        CpuBackend cpu = new CpuBackend(1);
        try {
            int[][] dims = {{1, 256}, {1, 3072}, {3, 3072}, {8, 256}, {16, 3072},
                    {1024, 3072}, {8192, 3072}, {3072, 8192}, {128256, 3072}};
            for (int[] d : dims) {
                int out = d[0];
                int in = d[1];
                QuantizedWeight w = randomWeight(ggmlType, out, in);
                float[] xData = randomVector(3 * in);
                FloatTensor x = FloatTensor.of(xData, 3, in);
                FloatTensor c = cuda.matmulQuantized(x, w);
                FloatTensor r = cpu.matmulQuantized(x, w);
                assertClose(r.data(), c.data(), ggmlType, out, in);
            }
        } finally {
            cuda.close();
            cpu.close();
        }
    }

    private static void assertClose(float[] expected, float[] actual, int ggmlType, int out, int in) {
        assertEquals(expected.length, actual.length);
        float maxAbs = 0f;
        for (float v : expected) {
            maxAbs = Math.max(maxAbs, Math.abs(v));
        }
        float maxDiff = 0f;
        for (int i = 0; i < expected.length; i++) {
            maxDiff = Math.max(maxDiff, Math.abs(expected[i] - actual[i]));
        }
        assertTrue(maxDiff <= 1e-3f * Math.max(maxAbs, 1f),
                "type " + ggmlType + " out=" + out + " in=" + in
                        + " CUDA differs from CPU: maxDiff=" + maxDiff + " maxAbs=" + maxAbs);
    }

    private static QuantizedWeight randomWeight(int ggmlType, int out, int in) {
        int blockSize = GgufQuant.blockSize(ggmlType);
        if (in % blockSize != 0) {
            throw new IllegalArgumentException("in must be a multiple of block size");
        }
        long rawBytes = GgufQuant.rowSizeBytes(ggmlType, (long) out * in);
        byte[] raw = new byte[(int) rawBytes];
        Random rnd = new Random(42);
        rnd.nextBytes(raw);
        forceFiniteScales(ggmlType, raw);
        return new QuantizedWeight(ggmlType, out, in, raw);
    }

    /** Sets fp16 scale/min fields to finite values so results are well-conditioned. */
    private static void forceFiniteScales(int ggmlType, byte[] raw) {
        int blockBytes = GgufQuant.blockBytes(ggmlType);
        int blockCount = raw.length / blockBytes;
        if (ggmlType == GgufQuant.GGML_TYPE_Q6_K) {
            for (int b = 0; b < blockCount; b++) {
                int off = b * blockBytes + 208;
                raw[off] = 0x00;
                raw[off + 1] = 0x3C; // d = 1.0
            }
            return;
        }
        for (int b = 0; b < blockCount; b++) {
            int off = b * blockBytes;
            raw[off] = 0x00;
            raw[off + 1] = 0x3C; // d / scale = 1.0
            raw[off + 2] = 0x00;
            raw[off + 3] = 0x38; // dmin = 0.5
        }
    }

    private static float[] randomVector(int n) {
        float[] v = new float[n];
        Random rnd = new Random(7);
        for (int i = 0; i < n; i++) {
            v[i] = (float) rnd.nextGaussian();
        }
        return v;
    }
}
