package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Direct numerical test of the ported llama.cpp CUDA argmax kernel used by
 * the greedy decode fast path: random and adversarial logits (ties, negatives,
 * -0.0f/0.0f, full Llama vocabulary length) must match ENR's strict first-max
 * Java semantics.
 */
class ArgmaxKernelTest {

    @Test
    void argmaxMatchesReferenceWithDeterministicTieBreak() throws Throwable {
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        try {
            float[][] cases = {
                    {5.0f},
                    {1.0f, 9.0f, 9.0f, 9.0f, 2.0f},
                    {-5.0f, -5.0f, -3.0f, -3.0f, -3.0f},
                    {0.0f, -0.0f, 0.0f, -0.0f},
                    {-1.0e30f, -3.0e38f, -1.0f},
                    {3.0f, 1.0f, 4.0f, 1.0f, 5.0f, 9.0f, 2.0f, 6.0f},
            };
            for (float[] x : cases) {
                assertEquals(javaArgmax(x), runArgmax(cuda, x), "adversarial vector");
            }
            Random rnd = new Random(20261219L);
            for (int len : new int[]{17, 32, 33, 1024, 4096, 128256}) {
                float[] x = new float[len];
                for (int i = 0; i < len; i++) x[i] = (float) (rnd.nextGaussian() * 4.0);
                // force duplicate maxima at distinct blocks/warps
                int a = len / 5;
                int b = len * 4 / 5;
                x[a] = 40.0f;
                x[b] = 40.0f;
                if (b < a) { int t = a; a = b; b = t; }
                assertEquals(javaArgmax(x), runArgmax(cuda, x),
                        "length=" + len + " tie indices=" + a + "," + b);
            }
        } finally {
            cuda.close();
        }
    }

    private static int runArgmax(CudaBackend cuda, float[] x) throws Throwable {
        long xDev = cuda.uploadRawFloats(x);
        long outDev = cuda.allocateDevice(4L);
        try {
            int block = Math.min(1024, Math.max(32, ((x.length + 31) / 32) * 32));
            cuda.launchRaw(cuda.fnArgmax(),
                    new long[]{xDev, outDev}, new int[]{x.length},
                    1, 1, block, 1, 0);
            cuda.syncDevice();
            return cuda.downloadInt(outDev);
        } finally {
            cuda.freeDevicePtr(xDev, (long) x.length * 4L);
            cuda.freeDevicePtr(outDev, 4L);
        }
    }

    private static int javaArgmax(float[] x) {
        int best = 0;
        for (int i = 1; i < x.length; i++) {
            if (x[i] > x[best]) best = i;
        }
        return best;
    }
}
