package ai.enr.tests;

import ai.enr.inference.HyperConnection;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Verifies {@link HyperConnection} against an independent inline reference that
 * follows the llama.cpp qwen4exp semantics (grouped RMSNorm → gated mix → scatter
 * combine).
 */
class HyperConnectionTest {

    @Test
    void groupedRmsNormMatchesReference() {
        Random rnd = new Random(1);
        int nEmb = 16, hc = 4, t = 5;
        float eps = 1e-6f;
        float[] x = rand(rnd, nEmb * hc * t);
        float[] wNorm = rand(rnd, nEmb * hc);
        float[] ref = x.clone();
        groupedRmsNormRef(ref, nEmb, hc, t, wNorm, eps);
        HyperConnection.groupedRmsNorm(x, nEmb, hc, t, wNorm, eps);
        assertClose(ref, x, 1e-5f, "groupedRmsNorm");
    }

    @Test
    void mixAndCombineMatchReference() {
        Random rnd = new Random(2);
        int nEmb = 16, hc = 4, t = 5, hcLr = 8;
        int hcDim = nEmb * hc;
        float eps = 1e-6f;
        float[] x = rand(rnd, hcDim * t);          // [hcDim][t], pre-normed
        float[] wNorm = rand(rnd, hcDim);
        float[] downInject = rand(rnd, hcDim * (hcLr + hc)); // [hcDim][hcLr+hc]
        float[] up = rand(rnd, hcLr * hcDim);      // [hcLr][hcDim]
        float[] res = rand(rnd, hcDim * t);        // [nEmb][hc][t]
        float[] blockOut = rand(rnd, nEmb * t);

        HyperConnection.groupedRmsNorm(x, nEmb, hc, t, wNorm, eps);
        HyperConnection.MixResult jr = HyperConnection.mix(x, nEmb, hc, t, hcLr, downInject, up);

        // reference mix (independent formulation)
        float[] xnRef = x.clone();
        float[] refMixed = mixRef(xnRef, nEmb, hc, t, hcLr, downInject, up);
        assertClose(refMixed, jr.mixed(), 1e-5f, "mix.mixed");

        // reference inject is produced inside mixRef; recompute explicitly
        float[] refInject = injectRef(xnRef, nEmb, hc, t, hcLr, downInject);
        assertClose(refInject, jr.inject(), 1e-5f, "mix.inject");

        // combine
        float[] resRef = res.clone();
        combineRef(resRef, nEmb, hc, t, blockOut, jr.inject());
        HyperConnection.combine(res, nEmb, hc, t, blockOut, jr.inject());
        assertClose(resRef, res, 1e-5f, "combine");
    }

    // ---- independent inline references ----

    private static void groupedRmsNormRef(float[] x, int nEmb, int hc, int t, float[] wNorm, float eps) {
        for (int s = 0; s < hc; s++) {
            for (int i = 0; i < t; i++) {
                double sum = 0;
                int base = (s * t + i) * nEmb;
                for (int n = 0; n < nEmb; n++) {
                    sum += (double) x[base + n] * x[base + n];
                }
                float r = (float) (1.0 / Math.sqrt(sum / nEmb + eps));
                for (int n = 0; n < nEmb; n++) {
                    x[base + n] = x[base + n] * r * wNorm[s * nEmb + n];
                }
            }
        }
    }

    private static float[] mixRef(float[] xn, int nEmb, int hc, int t, int hcLr,
                                  float[] downInject, float[] up) {
        int hcDim = nEmb * hc;
        float inv = 1f / hc;
        // lo_inject = downInject @ xn * inv
        float[] loInject = mm(downInject, hcLr + hc, hcDim, xn, t, inv);
        float[] lo = new float[hcLr * t];
        for (int r = 0; r < hcLr; r++) {
            for (int i = 0; i < t; i++) {
                float v = loInject[r * t + i];
                lo[r * t + i] = v / (1f + (float) Math.exp(-v));
            }
        }
        float[] gate = mm(up, hcDim, hcLr, lo, t, 1f);
        float[] mixed = new float[nEmb * t];
        for (int i = 0; i < t; i++) {
            for (int n = 0; n < nEmb; n++) {
                double acc = 0;
                for (int s = 0; s < hc; s++) {
                    int idx = s * nEmb + n;
                    float g = xn[idx * t + i] / (1f + (float) Math.exp(-gate[idx * t + i]));
                    acc += g;
                }
                mixed[n * t + i] = (float) (acc * inv);
            }
        }
        return mixed;
    }

    private static float[] injectRef(float[] xn, int nEmb, int hc, int t, int hcLr,
                                     float[] downInject) {
        int hcDim = nEmb * hc;
        float inv = 1f / hc;
        float[] loInject = mm(downInject, hcLr + hc, hcDim, xn, t, inv);
        float[] inject = new float[hc * t];
        for (int r = 0; r < hc; r++) {
            for (int i = 0; i < t; i++) {
                inject[r * t + i] = loInject[(hcLr + r) * t + i];
            }
        }
        return inject;
    }

    private static void combineRef(float[] res, int nEmb, int hc, int t, float[] blockOut, float[] inject) {
        for (int s = 0; s < hc; s++) {
            for (int i = 0; i < t; i++) {
                float w = 2f / (1f + (float) Math.exp(-inject[s * t + i]));
                int base = (s * t + i) * nEmb;
                for (int n = 0; n < nEmb; n++) {
                    res[base + n] += blockOut[n * t + i] * w;
                }
            }
        }
    }

    private static float[] mm(float[] a, int rows, int cols, float[] x, int t, float scale) {
        float[] y = new float[rows * t];
        for (int r = 0; r < rows; r++) {
            for (int i = 0; i < t; i++) {
                double acc = 0;
                for (int c = 0; c < cols; c++) {
                    acc += a[r * cols + c] * x[c * t + i];
                }
                y[r * t + i] = (float) (acc * scale);
            }
        }
        return y;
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
