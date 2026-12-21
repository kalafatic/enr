package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.Mamba2;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/** Numerical and state-carry verification of the Mamba-2 CUDA kernels. */
class Mamba2CudaTest {

    @Test
    void cudaMamba2MatchesCpuReferenceAndStateCarry() {
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        try {
            Mamba2.Config cfg = new Mamba2.Config(8, 4, 2, 2, 3, 1e-5f);
            Random rnd = new Random(42);
            float[] convKernel = rand(rnd, cfg.dConv() * cfg.convDim(), 0.4f);
            float[] convBias = rand(rnd, cfg.convDim(), 0.2f);
            float[] dtBias = rand(rnd, cfg.nHead(), 0.2f);
            float[] a = new float[cfg.nHead()];
            float[] d = new float[cfg.nHead()];
            for (int h = 0; h < cfg.nHead(); h++) {
                a[h] = -(0.5f + rnd.nextFloat());
                d[h] = (float) rnd.nextGaussian() * 0.3f;
            }
            float[] normW = new float[cfg.dInner()];
            for (int i = 0; i < normW.length; i++) normW[i] = 0.8f + 0.4f * rnd.nextFloat();
            int seq = 4;
            float[] proj = rand(rnd, seq * cfg.dInProj(), 0.5f);

            float[] cpuConv = new float[(cfg.dConv() - 1) * cfg.convDim()];
            float[] cpuSsm = new float[cfg.dInner() * cfg.dState()];
            float[] cpuOut = Mamba2.forward(cfg, proj, seq, convKernel, convBias, dtBias, a, d,
                    normW, cpuConv, cpuSsm);

            float[] gpuConv = new float[cpuConv.length];
            float[] gpuSsm = new float[cpuSsm.length];
            float[] gpuOut = cuda.mamba2Forward(proj, seq, cfg.dInner(), cfg.dState(),
                    cfg.nHead(), cfg.nGroup(), cfg.dConv(), convKernel, convBias, dtBias,
                    a, d, normW, gpuConv, gpuSsm, cfg.eps());
            assertNotNull(gpuOut);
            double max = 0;
            for (int i = 0; i < cpuOut.length; i++) {
                max = Math.max(max, Math.abs(cpuOut[i] - gpuOut[i]));
            }
            System.out.println("mamba2 cuda vs cpu maxDiff=" + max);
            assertTrue(max < 2e-5, "Mamba2 CUDA output differs: " + max);

            // Token-by-token CUDA carry must match the batched CUDA path and CPU
            // batched output, exercising persistent device residual state.
            float[] stepConv = new float[cpuConv.length];
            float[] stepSsm = new float[cpuSsm.length];
            float[] steps = new float[seq * cfg.dInner()];
            for (int r = 0; r < seq; r++) {
                float[] row = Arrays.copyOfRange(proj, r * cfg.dInProj(), (r + 1) * cfg.dInProj());
                float[] out = cuda.mamba2Forward(row, 1, cfg.dInner(), cfg.dState(),
                        cfg.nHead(), cfg.nGroup(), cfg.dConv(), convKernel, convBias, dtBias,
                        a, d, normW, stepConv, stepSsm, cfg.eps());
                System.arraycopy(out, 0, steps, r * cfg.dInner(), cfg.dInner());
            }
            double maxStep = 0;
            for (int i = 0; i < steps.length; i++) {
                maxStep = Math.max(maxStep, Math.abs(steps[i] - cpuOut[i]));
            }
            System.out.println("mamba2 cuda token-carry vs cpu maxDiff=" + maxStep);
            assertTrue(maxStep < 2e-5, "Mamba2 CUDA carry differs: " + maxStep);

            // Reset via host zero + releaseResidentBuffer must reproduce the first run.
            cuda.releaseResidentBuffer(gpuConv);
            cuda.releaseResidentBuffer(gpuSsm);
            Arrays.fill(gpuConv, 0f);
            Arrays.fill(gpuSsm, 0f);
            float[] again = cuda.mamba2Forward(proj, seq, cfg.dInner(), cfg.dState(),
                    cfg.nHead(), cfg.nGroup(), cfg.dConv(), convKernel, convBias, dtBias,
                    a, d, normW, gpuConv, gpuSsm, cfg.eps());
            assertArrayEquals(gpuOut, again, 1e-6f, "Mamba2 CUDA reset determinism");
        } finally {
            cuda.close();
        }
    }

    private static float[] rand(Random r, int n, float scale) {
        float[] a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float) (r.nextGaussian() * scale);
        return a;
    }
}
