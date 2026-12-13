package ai.enr.tests;

import ai.enr.inference.HybridOps;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Numerical tests for the shared hybrid primitives against direct reference
 * computations (RMSNorm formula, rotate_half RoPE, causal conv1d, SwiGLU).
 */
class HybridOpsTest {

    @Test
    void oneCenteredRmsNormMatchesFormula() {
        float[] x = {3f, 4f, 0f};
        float[] w = {0.5f, -0.5f, 1.0f};
        float eps = 1e-6f;
        double mean = (9 + 16 + 0) / 3.0;
        double r = 1.0 / Math.sqrt(mean + eps);
        float[] expected = {
                (float) (3 * r * (1 + 0.5)),
                (float) (4 * r * (1 - 0.5)),
                (float) (0 * r * (1 + 1.0))};
        HybridOps.rmsNormOneCentered(x, 0, 3, w, 0, eps);
        for (int i = 0; i < 3; i++) {
            assertEquals(expected[i], x[i], 1e-5f, "index " + i);
        }
    }

    @Test
    void partialRopeHalfMatchesRotateHalfAtPos0AndPos1() {
        int nHeads = 1, headDim = 4, rotDim = 4;
        float[] base = {1f, 2f, 3f, 4f};

        // pos 0 -> identity
        float[] q0 = base.clone();
        HybridOps.partialRopeHalf(q0, 1, nHeads, headDim, rotDim, 10000f, 0);
        for (int i = 0; i < 4; i++) {
            assertEquals(base[i], q0[i], 1e-6f);
        }

        // pos 1 -> rotate_half: pairs (i, i+rotDim/2)
        int half = rotDim / 2;
        float[] q1 = base.clone();
        HybridOps.partialRopeHalf(q1, 1, nHeads, headDim, rotDim, 10000f, 1);
        for (int i = 0; i < half; i++) {
            double invFreq = 1.0 / Math.pow(10000.0, (2.0 * i) / rotDim);
            double ang = 1 * invFreq;
            float c = (float) Math.cos(ang);
            float s = (float) Math.sin(ang);
            float a = base[i];
            float b = base[i + half];
            assertEquals(a * c - b * s, q1[i], 1e-6f, "lo " + i);
            assertEquals(a * s + b * c, q1[i + half], 1e-6f, "hi " + i);
        }
        // rotation preserves the pair's magnitude
        for (int i = 0; i < half; i++) {
            double before = Math.hypot(base[i], base[i + half]);
            double after = Math.hypot(q1[i], q1[i + half]);
            assertEquals(before, after, 1e-5);
        }
    }

    @Test
    void causalConv1dMatchesDirectAndDecodeWithState() {
        int channels = 2, K = 4, seq = 3;
        float[] x = {1, 2, 3, 4, 5, 6}; // 3 tokens x 2 channels
        float[] kernel = new float[K * channels];
        for (int i = 0; i < kernel.length; i++) {
            kernel[i] = (i % 5 + 1) * 0.1f;
        }
        float[] full = HybridOps.causalDepthwiseConv1d(x, seq, channels, kernel, K, null, true);

        // prefill 2 tokens (state), then decode token 3 with the carried state
        float[] state = new float[(K - 1) * channels];
        float[] first2 = new float[2 * channels];
        System.arraycopy(x, 0, first2, 0, first2.length);
        HybridOps.causalDepthwiseConv1d(first2, 2, channels, kernel, K, state, true);
        float[] token3 = new float[channels];
        System.arraycopy(x, 2 * channels, token3, 0, channels);
        float[] last = HybridOps.causalDepthwiseConv1d(token3, 1, channels, kernel, K, state, true);

        for (int c = 0; c < channels; c++) {
            assertEquals(full[2 * channels + c], last[c], 1e-5f, "channel " + c);
        }
    }

    @Test
    void swiGluMatchesFormula() {
        float[] gate = {0.5f, -1.5f, 2f};
        float[] up = {1f, 2f, 3f};
        float[] out = new float[3];
        HybridOps.swiGlu(gate, 0, up, 0, out, 0, 3);
        for (int i = 0; i < 3; i++) {
            float g = gate[i];
            float expected = (float) (g / (1.0 + Math.exp(-g))) * up[i];
            assertEquals(expected, out[i], 1e-6f, "index " + i);
        }
    }
}
