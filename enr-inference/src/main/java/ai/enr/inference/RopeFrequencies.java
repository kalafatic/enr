package ai.enr.inference;

/**
 * Rotary-position embedding frequencies for the shared {@link HybridOps}
 * partial-RoPE primitive, including the linear and YaRN scaling used by DeepSeek
 * V2/V3/R1 ({@code deepseek2}).
 *
 * <p>Only the per-pair angular frequency is scaled; the rotation itself is the
 * standard split-half (GPT-NeoX) rotation applied by
 * {@link HybridOps#partialRopeHalfFreqs}. Following llama.cpp, the YaRN
 * attention magnitude factor is applied to the attention score scale
 * ({@code kq_scale}), not to the rotation, because for DeepSeek
 * {@code mscale == mscale_all_dim} so the cos/sin magnitude cancels out.</p>
 */
public final class RopeFrequencies {

    private RopeFrequencies() {
    }

    /** Plain RoPE: {@code invFreq[i] = 1 / theta^(2i / rotDim)}. */
    public static float[] standard(int rotDim, float theta) {
        int half = rotDim / 2;
        float[] invFreq = new float[half];
        for (int i = 0; i < half; i++) {
            invFreq[i] = (float) (1.0 / Math.pow(theta, (2.0 * i) / rotDim));
        }
        return invFreq;
    }

    /**
     * Linear (position-interpolation) RoPE scaling: every frequency is divided by
     * {@code factor} (equivalently multiplied by {@code freqScale = 1/factor}).
     */
    public static float[] linear(int rotDim, float theta, float factor) {
        float[] invFreq = standard(rotDim, theta);
        float f = factor > 0f ? factor : 1f;
        for (int i = 0; i < invFreq.length; i++) {
            invFreq[i] /= f;
        }
        return invFreq;
    }

    /**
     * YaRN scaling as implemented by llama.cpp's {@code rope_yarn}: high-frequency
     * pairs (small {@code i}) are interpolated by {@code 1/factor}; low-frequency
     * pairs (large {@code i}) are left un-extrapolated, with a linear ramp between
     * the two correction dimensions derived from {@code betaFast}/{@code betaSlow}.
     */
    public static float[] yarn(int rotDim, float theta, float factor, float extFactor,
                               int nCtxOrig, float betaFast, float betaSlow) {
        float[] invFreq = standard(rotDim, theta);
        int half = invFreq.length;
        float f = factor > 0f ? factor : 1f;
        float freqScale = 1.0f / f;
        float ext = extFactor;
        int ctx = nCtxOrig > 0 ? nCtxOrig : 4096;
        double bf = betaFast > 0f ? betaFast : 32.0;
        double bs = betaSlow > 0f ? betaSlow : 1.0;
        double low = correctionDim(rotDim, ctx, bf, theta);
        double high = correctionDim(rotDim, ctx, bs, theta);
        low = Math.max(0.0, low);
        high = Math.min(rotDim - 1, high);
        for (int i = 0; i < half; i++) {
            double ramp = ramp(low, high, i) * ext;
            if (ramp < 0.0) {
                ramp = 0.0;
            } else if (ramp > 1.0) {
                ramp = 1.0;
            }
            double freq = invFreq[i] * (freqScale * (1.0 - ramp) + ramp);
            invFreq[i] = (float) freq;
        }
        return invFreq;
    }

    private static double correctionDim(int rotDim, int nCtxOrig, double numRot, double theta) {
        return rotDim * Math.log(nCtxOrig / (numRot * 2 * Math.PI)) / (2 * Math.log(theta));
    }

    private static double ramp(double low, double high, int pair) {
        double denom = Math.max(0.001, high - low);
        double y = (pair - low) / denom;
        return 1.0 - Math.min(1.0, Math.max(0.0, y));
    }
}
