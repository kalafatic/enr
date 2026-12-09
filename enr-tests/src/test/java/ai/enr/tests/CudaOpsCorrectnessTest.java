package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.compute.cuda.CudaBackend;
import ai.enr.core.tensor.FloatTensor;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/** Direct CUDA-vs-CPU comparison of attention, rmsnorm, silu_mul and matmul. */
class CudaOpsCorrectnessTest {

    @Test
    void attentionMatchesCpu() {
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        CpuBackend cpu = new CpuBackend(1);
        try {
            for (int[] dim : new int[][]{{2, 2, 3, 4}, {4, 1, 5, 8}, {24, 1, 8, 128}}) {
                int heads = dim[0], seqLen = dim[1], kvLen = dim[2], headDim = dim[3];
                FloatTensor q = rand(new long[]{heads, seqLen, headDim}, 11);
                FloatTensor k = rand(new long[]{heads, kvLen, headDim}, 22);
                FloatTensor v = rand(new long[]{heads, kvLen, headDim}, 33);
                FloatTensor c = cuda.attention(q, k, v, 1.0f / (float) Math.sqrt(headDim), 0);
                FloatTensor r = cpu.attention(q, k, v, 1.0f / (float) Math.sqrt(headDim), 0);
                assertClose(r.data(), c.data(), "attention heads=" + heads + " seqLen=" + seqLen
                        + " kvLen=" + kvLen + " headDim=" + headDim);
            }
        } finally {
            cuda.close();
            cpu.close();
        }
    }

    @Test
    void rmsNormMatchesCpu() {
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        CpuBackend cpu = new CpuBackend(1);
        try {
            int rows = 3, dim = 128;
            FloatTensor x = rand(new long[]{rows, dim}, 44);
            float[] w = new float[dim];
            Random rnd = new Random(55);
            for (int i = 0; i < dim; i++) w[i] = (float) rnd.nextGaussian();
            FloatTensor c = cuda.rmsNorm(x, w, 1e-5f);
            FloatTensor r = cpu.rmsNorm(x, w, 1e-5f);
            assertClose(r.data(), c.data(), "rmsnorm");
        } finally {
            cuda.close();
            cpu.close();
        }
    }

    @Test
    void siluMulMatchesCpu() {
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        CpuBackend cpu = new CpuBackend(1);
        try {
            FloatTensor gate = rand(new long[]{2, 64}, 66);
            FloatTensor up = rand(new long[]{2, 64}, 77);
            FloatTensor c = cuda.siluMul(gate, up);
            FloatTensor r = cpu.siluMul(gate, up);
            assertClose(r.data(), c.data(), "silu_mul");
        } finally {
            cuda.close();
            cpu.close();
        }
    }

    @Test
    void matmulMatchesCpu() {
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        CpuBackend cpu = new CpuBackend(1);
        try {
            FloatTensor a = rand(new long[]{3, 64}, 88);
            FloatTensor b = rand(new long[]{64, 32}, 99);
            FloatTensor c = cuda.matmul(a, b);
            FloatTensor r = cpu.matmul(a, b);
            assertClose(r.data(), c.data(), "matmul");
        } finally {
            cuda.close();
            cpu.close();
        }
    }

    private static FloatTensor rand(long[] shape, int seed) {
        int n = 1;
        for (long d : shape) n *= (int) d;
        float[] data = new float[n];
        Random rnd = new Random(seed);
        for (int i = 0; i < n; i++) data[i] = (float) rnd.nextGaussian();
        return FloatTensor.of(data, shape);
    }

    private static void assertClose(float[] expected, float[] actual, String what) {
        assertEquals(expected.length, actual.length, what + " length");
        float maxAbs = 0f;
        for (float v : expected) maxAbs = Math.max(maxAbs, Math.abs(v));
        float maxDiff = 0f;
        for (int i = 0; i < expected.length; i++) {
            maxDiff = Math.max(maxDiff, Math.abs(expected[i] - actual[i]));
        }
        assertTrue(maxDiff <= 1e-3f * Math.max(maxAbs, 1f),
                what + " CUDA differs from CPU: maxDiff=" + maxDiff + " maxAbs=" + maxAbs);
    }
}
