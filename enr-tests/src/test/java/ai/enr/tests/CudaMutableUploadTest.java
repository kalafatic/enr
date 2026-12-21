package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.compute.cuda.CudaBackend;
import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Regression test for CUDA device upload caching: mutable activation float[]
 * instances that are reused and mutated between calls (for example the MoE
 * expert hidden vector) must be re-uploaded instead of returning a stale
 * cached device buffer. Only explicitly stable weight arrays may be cached.
 */
class CudaMutableUploadTest {

    @Test
    void matmulReuploadsMutableOperandsAndCachesStableWeight() {
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        CpuBackend cpu = new CpuBackend(1);
        try {
            int m = 2, k = 8, n = 4;
            Random rnd = new Random(41);
            float[] a = new float[m * k];
            float[] b = new float[k * n];
            for (int i = 0; i < a.length; i++) a[i] = (float) rnd.nextGaussian();
            for (int i = 0; i < b.length; i++) b[i] = (float) rnd.nextGaussian();
            FloatTensor at = FloatTensor.of(a, m, k);
            FloatTensor bt = FloatTensor.of(b, k, n);
            for (int iter = 0; iter < 5; iter++) {
                // Mutate both operands in place; old auto-cache served stale data on iter >= 2.
                for (int i = 0; i < a.length; i++) a[i] += (float) rnd.nextGaussian();
                for (int i = 0; i < b.length; i++) b[i] += (float) rnd.nextGaussian();
                float[] expected = cpu.matmul(at, bt).data();
                float[] got = cuda.matmul(at, bt).data();
                assertClose(expected, got, 1e-5f, "matmul iter " + iter);
            }
            // Stable-weight path: weight array stays unchanged while activation mutates.
            float[] stable = new float[k * n];
            for (int i = 0; i < stable.length; i++) stable[i] = (float) rnd.nextGaussian();
            FloatTensor stableT = FloatTensor.of(stable, k, n);
            for (int iter = 0; iter < 5; iter++) {
                for (int i = 0; i < a.length; i++) a[i] += (float) rnd.nextGaussian();
                float[] expected = cpu.matmul(at, stableT).data();
                float[] got = cuda.matmulStableWeight(at, stableT).data();
                assertClose(expected, got, 1e-5f, "stable-weight matmul iter " + iter);
            }
        } finally {
            cpu.close();
            cuda.close();
        }
    }

    @Test
    void matmulQuantizedReuploadsMutableActivation() {
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        CpuBackend cpu = new CpuBackend(1);
        try {
            int rows = 4, cols = 64;
            Random rnd = new Random(43);
            float[][] w = new float[rows][cols];
            for (int r = 0; r < rows; r++) {
                for (int c = 0; c < cols; c++) {
                    w[r][c] = (float) (rnd.nextGaussian() * 0.5);
                }
            }
            QuantizedWeight qw = q8_0(w);
            float[] x = new float[cols];
            for (int i = 0; i < x.length; i++) x[i] = (float) rnd.nextGaussian();
            FloatTensor xt = FloatTensor.of(x, 1, cols);
            for (int iter = 0; iter < 5; iter++) {
                for (int i = 0; i < x.length; i++) x[i] += (float) rnd.nextGaussian();
                float[] expected = cpu.matmulQuantized(xt, qw).data();
                float[] got = cuda.matmulQuantized(xt, qw).data();
                assertClose(expected, got, 1e-3f, "matmulQuantized iter " + iter);
            }
        } finally {
            cpu.close();
            cuda.close();
        }
    }

    private static void assertClose(float[] expected, float[] actual, float tol, String label) {
        assertEquals(expected.length, actual.length, label + " length");
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], actual[i], tol, label + " at " + i);
        }
    }

    private static QuantizedWeight q8_0(float[][] w) {
        int rows = w.length;
        int cols = w[0].length;
        int blockSize = GgufQuant.blockSize(GgufQuant.GGML_TYPE_Q8_0);
        int blockBytes = GgufQuant.blockBytes(GgufQuant.GGML_TYPE_Q8_0);
        int blocksPerRow = cols / blockSize;
        ByteBuffer bb = ByteBuffer.allocate(rows * blocksPerRow * blockBytes)
                .order(ByteOrder.LITTLE_ENDIAN);
        for (int r = 0; r < rows; r++) {
            for (int b = 0; b < blocksPerRow; b++) {
                int off = b * blockSize;
                float max = 0f;
                for (int i = 0; i < blockSize; i++) {
                    max = Math.max(max, Math.abs(w[r][off + i]));
                }
                float d = max > 0f ? max / 127f : 1f;
                bb.putShort(Float.floatToFloat16(d));
                for (int i = 0; i < blockSize; i++) {
                    int q = Math.round(w[r][off + i] / d);
                    bb.put((byte) Math.max(-127, Math.min(127, q)));
                }
            }
        }
        return new QuantizedWeight(GgufQuant.GGML_TYPE_Q8_0, rows, cols, bb.array());
    }
}
