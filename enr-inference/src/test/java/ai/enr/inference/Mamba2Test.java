package ai.enr.inference;

import org.junit.jupiter.api.Test;

import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/** Numerical and state-carry verification of the reusable Mamba-2 primitive. */
class Mamba2Test {

    @Test
    void prefillMatchesTokenByTokenAndStateCarries() {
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

        float[] convStateBatch = new float[(cfg.dConv() - 1) * cfg.convDim()];
        float[] ssmStateBatch = new float[cfg.dInner() * cfg.dState()];
        float[] batch = Mamba2.forward(cfg, proj, seq, convKernel, convBias, dtBias, a, d,
                normW, convStateBatch, ssmStateBatch);

        float[] convStateStep = new float[convStateBatch.length];
        float[] ssmStateStep = new float[ssmStateBatch.length];
        float[] steps = new float[seq * cfg.dInner()];
        for (int r = 0; r < seq; r++) {
            float[] row = Arrays.copyOfRange(proj, r * cfg.dInProj(), (r + 1) * cfg.dInProj());
            float[] out = Mamba2.forward(cfg, row, 1, convKernel, convBias, dtBias, a, d,
                    normW, convStateStep, ssmStateStep);
            System.arraycopy(out, 0, steps, r * cfg.dInner(), cfg.dInner());
        }
        assertClose(batch, steps, 1e-5f, "prefill vs token-by-token");
        assertClose(convStateBatch, convStateStep, 1e-5f, "conv carry state");
        assertClose(ssmStateBatch, ssmStateStep, 1e-5f, "ssm carry state");
    }

    @Test
    void singleTokenForwardMatchesDirectScanReference() {
        Mamba2.Config cfg = new Mamba2.Config(4, 3, 2, 1, 2, 1e-5f);
        Random rnd = new Random(7);
        float[] convKernel = rand(rnd, cfg.dConv() * cfg.convDim(), 0.4f);
        float[] convBias = rand(rnd, cfg.convDim(), 0.2f);
        float[] dtBias = rand(rnd, cfg.nHead(), 0.2f);
        float[] a = {(float) -Math.exp(0.1), (float) -Math.exp(-0.2)};
        float[] d = {0.2f, -0.1f};
        float[] normW = {0.9f, 1.1f, 0.8f, 1.05f};
        float[] proj = rand(rnd, cfg.dInProj(), 0.5f);
        float[] convState = rand(rnd, (cfg.dConv() - 1) * cfg.convDim(), 0.2f);
        float[] ssmState = rand(rnd, cfg.dInner() * cfg.dState(), 0.1f);
        float[] convBefore = convState.clone();
        float[] ssmBefore = ssmState.clone();

        float[] got = Mamba2.forward(cfg, proj, 1, convKernel, convBias, dtBias, a, d, normW,
                convState, ssmState);

        // Independent direct single-token reference.
        int convDim = cfg.convDim();
        float[] xConv = new float[convDim];
        for (int c = 0; c < convDim; c++) {
            double sum = (double) convKernel[(cfg.dConv() - 1) * convDim + c] * proj[cfg.dInner() + c];
            for (int k = 0; k < cfg.dConv() - 1; k++) {
                sum += (double) convKernel[k * convDim + c] * convBefore[k * convDim + c];
            }
            sum += convBias[c];
            xConv[c] = (float) (sum / (1.0 + Math.exp(-sum)));
        }
        float[] ref = new float[cfg.dInner()];
        int headsPerGroup = cfg.nHead() / cfg.nGroup();
        int groupSize = cfg.dInner() / cfg.nGroup();
        float[] y = new float[cfg.dInner()];
        for (int h = 0; h < cfg.nHead(); h++) {
            double dt = Mamba2.softplus(proj[cfg.dInner() + convDim + h] + dtBias[h]);
            double decay = Math.exp(dt * a[h]);
            int g = h / headsPerGroup;
            int headDim = cfg.headDim();
            for (int j = 0; j < headDim; j++) {
                int idx = h * headDim + j;
                double xv = xConv[idx];
                double sum = 0;
                for (int k = 0; k < cfg.dState(); k++) {
                    int si = idx * cfg.dState() + k;
                    double st = ssmBefore[si] * decay
                            + xConv[cfg.dInner() + g * cfg.dState() + k] * xv * dt;
                    sum += st * xConv[cfg.dInner() + cfg.nGroup() * cfg.dState()
                            + g * cfg.dState() + k];
                }
                double z = proj[idx];
                y[idx] = (float) ((sum + xv * d[h]) * (z / (1.0 + Math.exp(-z))));
            }
        }
        for (int g = 0; g < cfg.nGroup(); g++) {
            double ss = 0;
            for (int j = 0; j < groupSize; j++) {
                double v = y[g * groupSize + j];
                ss += v * v;
            }
            double inv = 1.0 / Math.sqrt(ss / groupSize + cfg.eps());
            for (int j = 0; j < groupSize; j++) {
                ref[g * groupSize + j] = (float) (y[g * groupSize + j] * inv
                        * normW[j * cfg.nGroup() + g]);
            }
        }
        assertClose(got, ref, 1e-5f, "single-token scan");
    }

    private static float[] rand(Random rnd, int n, float scale) {
        float[] a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float) (rnd.nextGaussian() * scale);
        return a;
    }

    private static void assertClose(float[] a, float[] b, float tol, String what) {
        assertEquals(a.length, b.length, what);
        float max = 0f;
        for (int i = 0; i < a.length; i++) max = Math.max(max, Math.abs(a[i] - b[i]));
        assertTrue(max <= tol, what + " maxDiff=" + max);
    }
}
