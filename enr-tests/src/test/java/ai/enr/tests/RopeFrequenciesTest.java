package ai.enr.tests;

import ai.enr.inference.RopeFrequencies;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Verifies the DeepSeek RoPE frequency construction against the closed-form
 * standard RoPE, linear interpolation scaling, and the llama.cpp YaRN
 * extrapolation/interpolation ramp.
 */
class RopeFrequenciesTest {

    private static final int ROT_DIM = 8;
    private static final float THETA = 10000f;

    @Test
    void standardMatchesClosedForm() {
        float[] f = RopeFrequencies.standard(ROT_DIM, THETA);
        assertEquals(ROT_DIM / 2, f.length);
        for (int i = 0; i < f.length; i++) {
            double expected = 1.0 / Math.pow(THETA, (2.0 * i) / ROT_DIM);
            assertEquals(expected, f[i], 1e-7, "pair " + i);
        }
    }

    @Test
    void linearDividesByFactor() {
        float[] std = RopeFrequencies.standard(ROT_DIM, THETA);
        float[] lin = RopeFrequencies.linear(ROT_DIM, THETA, 4f);
        for (int i = 0; i < std.length; i++) {
            assertEquals(std[i] / 4f, lin[i], 1e-7, "pair " + i);
        }
    }

    @Test
    void yarnWithZeroExtFactorIsPureInterpolation() {
        float[] lin = RopeFrequencies.linear(ROT_DIM, THETA, 4f);
        float[] yarn = RopeFrequencies.yarn(ROT_DIM, THETA, 4f, 0f, 64, 32f, 1f);
        for (int i = 0; i < lin.length; i++) {
            assertEquals(lin[i], yarn[i], 1e-7, "pair " + i);
        }
    }

    @Test
    void yarnExtrapolatesHighFrequencyPairs() {
        float[] std = RopeFrequencies.standard(ROT_DIM, THETA);
        float[] yarn = RopeFrequencies.yarn(ROT_DIM, THETA, 4f, 1f, 64, 32f, 1f);
        // Highest-frequency pair (index 0) is below the correction range -> unscaled.
        assertEquals(std[0], yarn[0], 1e-6, "high-frequency pair must not be interpolated");
        // Lowest-frequency pair is fully interpolated by 1/factor.
        assertEquals(std[std.length - 1] / 4f, yarn[yarn.length - 1], 1e-7,
                "low-frequency pair must be interpolated");
    }

    @Test
    void yarnIsMonotonicBetweenExtrapolationAndInterpolation() {
        float[] std = RopeFrequencies.standard(ROT_DIM, THETA);
        float[] yarn = RopeFrequencies.yarn(ROT_DIM, THETA, 4f, 1f, 64, 32f, 1f);
        for (int i = 0; i < yarn.length; i++) {
            assertTrue(yarn[i] <= std[i] + 1e-7,
                    "YaRN must never increase a frequency (pair " + i + ")");
            assertTrue(yarn[i] >= std[i] / 4f - 1e-7,
                    "YaRN must never drop below the interpolated frequency (pair " + i + ")");
        }
    }
}
