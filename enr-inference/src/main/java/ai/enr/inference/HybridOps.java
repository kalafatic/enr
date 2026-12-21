package ai.enr.inference;

/**
 * Shared hybrid execution primitives for Qwen3.5 / Qwen4 families, distilled
 * from the authoritative reference (`transformers` `modeling_qwen3_next.py`).
 * These are the reusable building blocks the architecture adapters compose; they
 * contain no model-family branching and no engine/lifecycle logic.
 *
 * <p>All operators use the reference tensor layouts and double-precision internal
 * accumulation, matching the reference math.</p>
 */
public final class HybridOps {

    private HybridOps() {
    }

    /** 1-centered RMSNorm over one row: {@code x = (x·rsqrt(mean(x²)+eps)) · (1 + w)}. */
    public static void rmsNormOneCentered(float[] x, int off, int dim, float[] w, int wOff, float eps) {
        double ss = 0;
        for (int i = 0; i < dim; i++) {
            double v = x[off + i];
            ss += v * v;
        }
        double r = 1.0 / Math.sqrt(ss / dim + eps);
        for (int i = 0; i < dim; i++) {
            x[off + i] = (float) (x[off + i] * r * (1.0 + w[wOff + i]));
        }
    }

    /** Standard RMSNorm over one row: {@code x = (x·rsqrt(mean(x²)+eps)) · w}. */
    public static void rmsNorm(float[] x, int off, int dim, float[] w, int wOff, float eps) {
        double ss = 0;
        for (int i = 0; i < dim; i++) {
            double v = x[off + i];
            ss += v * v;
        }
        double r = 1.0 / Math.sqrt(ss / dim + eps);
        for (int i = 0; i < dim; i++) {
            x[off + i] = (float) (x[off + i] * r * w[wOff + i]);
        }
    }

    /**
     * LayerNorm over one row with optional affine weight/bias:
     * {@code ((x - mean) / sqrt(var + eps)) * w + b}.
     * The stored GGUF weights already include any converter-side 1+w fold.
     */
    public static void layerNorm(float[] x, int off, int dim, float[] w, int wOff,
                                 float[] b, int bOff, float eps) {
        double mean = 0.0;
        for (int i = 0; i < dim; i++) {
            mean += x[off + i];
        }
        mean /= dim;
        double var = 0.0;
        for (int i = 0; i < dim; i++) {
            double d = x[off + i] - mean;
            var += d * d;
        }
        double inv = 1.0 / Math.sqrt(var / dim + eps);
        for (int i = 0; i < dim; i++) {
            double v = (x[off + i] - mean) * inv;
            if (w != null) {
                v *= w[wOff + i];
            }
            if (b != null) {
                v += b[bOff + i];
            }
            x[off + i] = (float) v;
        }
    }

    /** Numerically stable logistic sigmoid in double precision. */
    public static double sigmoid(double x) {
        return 1.0 / (1.0 + Math.exp(-x));
    }

    /** Numerically stable softplus {@code log(1 + exp(x))}, matching llama.cpp. */
    public static double softplus(double x) {
        if (x > 20.0) {
            return x;
        }
        if (x < -20.0) {
            return Math.exp(x);
        }
        return Math.log1p(Math.exp(x));
    }

    /** SiLU / swish: {@code x * sigmoid(x)} with the reference float cast. */
    public static float silu(double x) {
        return (float) (x / (1.0 + Math.exp(-x)));
    }

    /** llama.cpp {@code ggml_gelu_f32}: tanh-approximated GELU. */
    public static float gelu(float x) {
        return (float) (0.5 * x * (1.0 + Math.tanh(
                0.7978845608028654 * (x + 0.044715 * x * x * x))));
    }

    /** GeGLU elementwise: {@code gelu[gOff+i] * up[uOff+i]}. */
    public static void geGlu(float[] gate, int gOff, float[] up, int uOff,
                             float[] out, int oOff, int n) {
        for (int i = 0; i < n; i++) {
            out[oOff + i] = gelu(gate[gOff + i]) * up[uOff + i];
        }
    }

    /** ReLU-squared activation: {@code max(0, x)^2}. */
    public static void reluSquared(float[] x, int off, int n) {
        for (int i = 0; i < n; i++) {
            float v = x[off + i];
            x[off + i] = v > 0f ? v * v : 0f;
        }
    }

    /** Applies GELU in place. */
    public static void geluInPlace(float[] x, int off, int n) {
        for (int i = 0; i < n; i++) {
            x[off + i] = gelu(x[off + i]);
        }
    }

    /** Applies SiLU in place. */
    public static void siluInPlace(float[] x, int off, int n) {
        for (int i = 0; i < n; i++) {
            x[off + i] = silu(x[off + i]);
        }
    }

    /**
     * Partial split-half RoPE ("GPT-NeoX" rotate_half) over {@code [seq][nHeads][headDim]},
     * applied to the first {@code rotDim} dims of each head. This is the reference
     * {@code apply_rotary_pos_emb} used by Qwen3.5 text (partial rotary, text-only
     * M-RoPE collapses to a single position).
     */
    public static void partialRopeHalf(float[] t, int seq, int nHeads, int headDim, int rotDim,
                                       float theta, int startPos) {
        float[] invFreq = new float[rotDim / 2];
        for (int i = 0; i < invFreq.length; i++) {
            invFreq[i] = (float) (1.0 / Math.pow(theta, (2.0 * i) / rotDim));
        }
        partialRopeHalfFreqs(t, seq, nHeads, headDim, rotDim, invFreq, startPos);
    }

    /**
     * Partial split-half RoPE using caller-supplied per-pair angular frequencies
     * ({@code invFreq[i]} for rotation pair {@code i}). This is the shared entry
     * point for scaled variants (linear / YaRN) built by {@link RopeFrequencies}.
     */
    public static void partialRopeHalfFreqs(float[] t, int seq, int nHeads, int headDim, int rotDim,
                                            float[] invFreq, int startPos) {
        int half = rotDim / 2;
        for (int s = 0; s < seq; s++) {
            int pos = startPos + s;
            for (int h = 0; h < nHeads; h++) {
                int base = (s * nHeads + h) * headDim;
                for (int i = 0; i < half; i++) {
                    double ang = (double) pos * invFreq[i];
                    float c = (float) Math.cos(ang);
                    float sn = (float) Math.sin(ang);
                    float a = t[base + i];
                    float b = t[base + i + half];
                    t[base + i] = a * c - b * sn;
                    t[base + i + half] = a * sn + b * c;
                }
            }
        }
    }

    /** SwiGLU: {@code out[i] = silu(gate[i]) · up[i]}. */
    public static void swiGlu(float[] gate, int gOff, float[] up, int uOff, float[] out, int oOff, int n) {
        for (int i = 0; i < n; i++) {
            out[oOff + i] = silu(gate[gOff + i]) * up[uOff + i];
        }
    }

    /**
     * Causal depthwise conv1d with optional carry state (Silu activation).
     * {@code x} is {@code [seq][channels]} (row-major); {@code kernel} is
     * {@code [K][channels]} (kernel[k*channels + c]); {@code state} (nullable) holds
     * the previous {@code K-1} inputs as {@code [K-1][channels]}, oldest first, and
     * is updated in place. Returns {@code [seq][channels]}.
     */
    public static float[] causalDepthwiseConv1d(float[] x, int seq, int channels, float[] kernel, int K,
                                                float[] state, boolean silu) {
        float[] out = new float[seq * channels];
        for (int s = 0; s < seq; s++) {
            for (int c = 0; c < channels; c++) {
                double acc = 0;
                for (int k = 0; k < K; k++) {
                    int t = s - (K - 1 - k);
                    float xv;
                    if (t >= 0) {
                        xv = x[t * channels + c];
                    } else if (state != null) {
                        xv = state[(K - 1 + t) * channels + c];
                    } else {
                        xv = 0f;
                    }
                    acc += kernel[k * channels + c] * xv;
                }
                if (silu) {
                    acc = acc / (1.0 + Math.exp(-acc));
                }
                out[s * channels + c] = (float) acc;
            }
        }
        if (state != null) {
            updateConvState(x, seq, channels, K, state);
        }
        return out;
    }

    private static void updateConvState(float[] x, int seq, int channels, int K, float[] state) {
        // state becomes the last (K-1) inputs, oldest first.
        int keep = K - 1;
        if (keep <= 0) {
            return;
        }
        if (seq >= keep) {
            for (int r = 0; r < keep; r++) {
                int src = seq - keep + r;
                System.arraycopy(x, src * channels, state, r * channels, channels);
            }
        } else {
            // shift state left by seq, append x
            int move = keep - seq;
            for (int r = 0; r < move; r++) {
                System.arraycopy(state, (r + seq) * channels, state, r * channels, channels);
            }
            for (int r = 0; r < seq; r++) {
                System.arraycopy(x, r * channels, state, (move + r) * channels, channels);
            }
        }
    }
}
