package ai.enr.compute.cuda;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Numerical verification of the MiMo hybrid CUDA kernels (compiled from
 * hybrid_kernels.cu via NVRTC) against independent CPU references.
 */
class CudaHybridKernelTest {

    private final CudaBackend cuda = new CudaBackend();

    private void requireCuda() {
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
    }

    @Test
    void deltaRuleRecurrentMatchesCpu() {
        requireCuda();
        int H = 16, Dk = 64, Dv = 64;
        Random rnd = new Random(5);
        float[] q = rand(rnd, H * Dk);
        float[] k = rand(rnd, H * Dk);
        float[] v = rand(rnd, H * Dv);
        float[] g = new float[H];
        for (int i = 0; i < H; i++) {
            g[i] = -(float) (rnd.nextDouble() * 10.0); // log-decay must be <= 0
        }
        float[] beta = new float[H];
        for (int i = 0; i < H; i++) {
            beta[i] = 1.0f / (1.0f + (float) Math.exp(-randG(rnd)));
        }
        float[] state = rand(rnd, H * Dk * Dv);

        float[] cpuOut = new float[H * Dv];
        float[] cpuState = state.clone();
        deltaRuleCpu(q, k, v, g, beta, cpuState, cpuOut, H, Dk, Dv);

        long qp = cuda.uploadRawFloats(q);
        long kp = cuda.uploadRawFloats(k);
        long vp = cuda.uploadRawFloats(v);
        long gp = cuda.uploadRawFloats(g);
        long bp = cuda.uploadRawFloats(beta);
        long sp = cuda.uploadRawFloats(state);
        long op = cuda.allocateDevice((long) H * Dv * 4);
        try {
            cuda.launchRaw(cuda.fnDeltaRule(), new long[]{qp, kp, vp, gp, bp, sp, op},
                    new int[]{Dk, Dv}, H, 1, Dv, 1, 0);
            cuda.syncDevice();
            float[] gpuOut = cuda.downloadFloats(op, H * Dv);
            float[] gpuState = cuda.downloadFloats(sp, H * Dk * Dv);
            assertClose(cpuOut, gpuOut, 1e-4f, "delta out");
            assertClose(cpuState, gpuState, 1e-4f, "delta state");
        } finally {
            cuda.freeDevicePtr(qp, q.length * 4L);
            cuda.freeDevicePtr(kp, k.length * 4L);
            cuda.freeDevicePtr(vp, v.length * 4L);
            cuda.freeDevicePtr(gp, g.length * 4L);
            cuda.freeDevicePtr(bp, beta.length * 4L);
            cuda.freeDevicePtr(sp, state.length * 4L);
            cuda.freeDevicePtr(op, (long) H * Dv * 4);
        }
    }

    @Test
    void conv1dCausalSiluMatchesCpu() {
        requireCuda();
        int channels = 512, K = 4;
        Random rnd = new Random(9);
        float[] x = rand(rnd, channels);
        float[] state = rand(rnd, (K - 1) * channels);
        float[] kernel = rand(rnd, K * channels);

        float[] cpuOut = new float[channels];
        float[] cpuState = state.clone();
        convCpu(x, cpuState, kernel, cpuOut, channels, K);

        long xp = cuda.uploadRawFloats(x);
        long sp = cuda.uploadRawFloats(state);
        long kp = cuda.uploadRawFloats(kernel);
        long op = cuda.allocateDevice((long) channels * 4);
        try {
            cuda.launchRaw(cuda.fnConv1d(), new long[]{xp, sp, kp, op},
                    new int[]{channels, K}, (channels + 255) / 256, 1, 256, 1, 0);
            cuda.syncDevice();
            float[] gpuOut = cuda.downloadFloats(op, channels);
            float[] gpuState = cuda.downloadFloats(sp, (K - 1) * channels);
            assertClose(cpuOut, gpuOut, 1e-4f, "conv out");
            assertClose(cpuState, gpuState, 1e-4f, "conv state");
        } finally {
            cuda.freeDevicePtr(xp, x.length * 4L);
            cuda.freeDevicePtr(sp, state.length * 4L);
            cuda.freeDevicePtr(kp, kernel.length * 4L);
            cuda.freeDevicePtr(op, (long) channels * 4);
        }
    }

    @Test
    void ropeHalfMatchesCpu() {
        requireCuda();
        int heads = 8, headDim = 256, rotDim = 64, pos = 7;
        float theta = 1e7f;
        Random rnd = new Random(13);
        float[] x = rand(rnd, heads * headDim);
        float[] cpu = x.clone();
        ropeHalfCpu(cpu, heads, headDim, rotDim, pos, theta);
        long xp = cuda.uploadRawFloats(x);
        try {
            cuda.launchRaw(cuda.fnRopeHalf(), new long[]{xp},
                    new int[]{heads, headDim, rotDim, pos, Float.floatToIntBits(theta)},
                    (heads * (rotDim / 2) + 255) / 256, 1, 256, 1, 0);
            cuda.syncDevice();
            float[] gpu = cuda.downloadFloats(xp, x.length);
            assertClose(cpu, gpu, 1e-4f, "rope");
        } finally {
            cuda.freeDevicePtr(xp, x.length * 4L);
        }
    }

    @Test
    void sigmoidMulMatchesCpu() {
        requireCuda();
        int n = 4096;
        Random rnd = new Random(17);
        float[] x = rand(rnd, n);
        float[] gate = rand(rnd, n);
        float[] cpu = x.clone();
        for (int i = 0; i < n; i++) {
            cpu[i] = cpu[i] / (1.0f + (float) Math.exp(-gate[i]));
        }
        long xp = cuda.uploadRawFloats(x);
        long gp = cuda.uploadRawFloats(gate);
        try {
            cuda.launchRaw(cuda.fnSigmoidMul(), new long[]{xp, gp}, new int[]{n},
                    (n + 255) / 256, 1, 256, 1, 0);
            cuda.syncDevice();
            float[] gpu = cuda.downloadFloats(xp, n);
            assertClose(cpu, gpu, 1e-5f, "sigmoid_mul");
        } finally {
            cuda.freeDevicePtr(xp, x.length * 4L);
            cuda.freeDevicePtr(gp, gate.length * 4L);
        }
    }

    // ---- CPU references (float, matching kernel accumulation order) ----

    private static void deltaRuleCpu(float[] q, float[] k, float[] v, float[] g, float[] beta,
                                     float[] state, float[] out, int H, int Dk, int Dv) {
        for (int h = 0; h < H; h++) {
            float decay = (float) Math.exp(g[h]);
            float b = beta[h];
            float[] kv = new float[Dv];
            for (int i = 0; i < Dk; i++) {
                float ki = k[h * Dk + i];
                int row = (h * Dk + i) * Dv;
                for (int j = 0; j < Dv; j++) {
                    float s = state[row + j] * decay;
                    state[row + j] = s;
                    kv[j] += s * ki;
                }
            }
            float[] delta = new float[Dv];
            for (int j = 0; j < Dv; j++) {
                delta[j] = (v[h * Dv + j] - kv[j]) * b;
            }
            for (int i = 0; i < Dk; i++) {
                float ki = k[h * Dk + i];
                int row = (h * Dk + i) * Dv;
                for (int j = 0; j < Dv; j++) {
                    state[row + j] += ki * delta[j];
                }
            }
            for (int i = 0; i < Dk; i++) {
                float qi = q[h * Dk + i];
                int row = (h * Dk + i) * Dv;
                for (int j = 0; j < Dv; j++) {
                    out[h * Dv + j] += state[row + j] * qi;
                }
            }
        }
    }

    private static void convCpu(float[] x, float[] state, float[] kernel, float[] out, int channels, int K) {
        for (int c = 0; c < channels; c++) {
            float acc = 0f;
            for (int kk = 0; kk < K - 1; kk++) {
                acc += kernel[kk * channels + c] * state[kk * channels + c];
            }
            acc += kernel[(K - 1) * channels + c] * x[c];
            out[c] = acc / (1.0f + (float) Math.exp(-acc));
        }
        for (int kk = 0; kk < K - 2; kk++) {
            System.arraycopy(state, (kk + 1) * channels, state, kk * channels, channels);
        }
        System.arraycopy(x, 0, state, (K - 2) * channels, channels);
    }

    private static void ropeHalfCpu(float[] x, int heads, int headDim, int rotDim, int pos, float theta) {
        int half = rotDim / 2;
        for (int h = 0; h < heads; h++) {
            int base = h * headDim;
            for (int p = 0; p < half; p++) {
                double invFreq = 1.0 / Math.pow(theta, (2.0 * p) / rotDim);
                double ang = pos * invFreq;
                float c = (float) Math.cos(ang);
                float s = (float) Math.sin(ang);
                float a = x[base + p];
                float b = x[base + p + half];
                x[base + p] = a * c - b * s;
                x[base + p + half] = a * s + b * c;
            }
        }
    }

    private static float randG(Random rnd) {
        return (float) rnd.nextGaussian();
    }

    private static float[] rand(Random rnd, int n) {
        float[] a = new float[n];
        for (int i = 0; i < n; i++) {
            a[i] = (float) rnd.nextGaussian();
        }
        return a;
    }

    private static void assertClose(float[] expected, float[] actual, float tol, String label) {
        assertEquals(expected.length, actual.length, label + " length");
        float maxDiff = 0f;
        for (int i = 0; i < expected.length; i++) {
            maxDiff = Math.max(maxDiff, Math.abs(expected[i] - actual[i]));
        }
        assertTrue(maxDiff <= tol, label + " max diff " + maxDiff + " > tol " + tol);
    }
}
