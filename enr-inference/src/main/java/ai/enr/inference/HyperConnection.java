package ai.enr.inference;

/**
 * Qwen4 hyper-connections (DeepSeek-V4 style), the architecture-specific op that
 * replaces every layer norm in the Qwen4 trunk. Implemented to match llama.cpp's
 * {@code qwen4exp.cpp} {@code build_hc_mix} / {@code build_hc_combine} exactly.
 *
 * <p>Hyper-connections keep {@code hc} parallel residual streams
 * {@code [n_embd][hc][T]} instead of one. Each sub-block (attention, FFN) is
 * preceded by a gated <em>mix</em> that collapses the streams into one
 * {@code [n_embd][T]} input and emits {@code hc} per-stream scatter weights, and
 * followed by a <em>combine</em> that scatters the block output back onto the
 * streams. The final "output norm" is itself a mix.</p>
 *
 * <p>All tensors are float[] with row-major layout. This class is pure math and
 * has no backend/lifecycle dependency; the {@code Qwen4Transformer} supplies the
 * projections (via the shared {@code ComputeBackend}) and calls these helpers.</p>
 */
public final class HyperConnection {

    private HyperConnection() {
    }

    /**
     * Grouped RMSNorm: normalizes {@code x} over the {@code n_embd} dimension for
     * each (stream, token) independently, then multiplies by the per-stream gamma
     * {@code wNorm}. {@code x} is {@code [n_embd][hc][T]}, {@code wNorm} is
     * {@code [n_embd][hc]} (the converter already folded gamma to {@code 1+w}).
     * Operates in place.
     */
    public static void groupedRmsNorm(float[] x, int nEmb, int hc, int t, float[] wNorm, float eps) {
        for (int s = 0; s < hc; s++) {
            for (int i = 0; i < t; i++) {
                int base = (s * t + i) * nEmb;
                double ss = 0.0;
                for (int n = 0; n < nEmb; n++) {
                    double v = x[base + n];
                    ss += v * v;
                }
                double r = 1.0 / Math.sqrt(ss / nEmb + eps);
                for (int n = 0; n < nEmb; n++) {
                    x[base + n] = (float) (x[base + n] * r * wNorm[s * nEmb + n]);
                }
            }
        }
    }

    /** Result of a hyper-connection mix: the collapsed input and the scatter weights. */
    public record MixResult(float[] mixed, float[] inject) {
    }

    /**
     * Hyper-connection mix (the gated collapse). Inputs and outputs:
     * <ul>
     *   <li>{@code xn}: grouped-RMS-normalized streams, {@code [hcDim][T]} ({@code hcDim = nEmb*hc})</li>
     *   <li>{@code downInject}: merged down + inject projection {@code [hcDim][hcLr+hc]}</li>
     *   <li>{@code up}: {@code [hcLr][hcDim]}</li>
     * </ul>
     * Returns {@code mixed} {@code [nEmb][T]} and {@code inject} {@code [hc][T]}.
     * All projections are scaled by {@code 1/hc}.
     */
    public static MixResult mix(float[] xn, int nEmb, int hc, int t, int hcLr,
                                float[] downInject, float[] up) {
        int hcDim = nEmb * hc;
        float invHc = 1.0f / hc;
        // lo_inject = downInject @ xn, then * 1/hc  -> [hcLr+hc][T]
        float[] loInject = matmul(downInject, hcLr + hc, hcDim, xn, t, invHc);
        float[] lo = new float[hcLr * t];
        float[] inject = new float[hc * t];
        for (int i = 0; i < t; i++) {
            for (int r = 0; r < hcLr; r++) {
                lo[r * t + i] = silu(loInject[(r) * t + i]);
            }
            for (int r = 0; r < hc; r++) {
                inject[r * t + i] = loInject[(hcLr + r) * t + i];
            }
        }
        // gate = up @ lo -> [hcDim][T]
        float[] gate = matmul(up, hcDim, hcLr, lo, t, 1.0f);
        // gated = xn * sigmoid(gate), then mean over hc streams
        float[] mixed = new float[nEmb * t];
        for (int i = 0; i < t; i++) {
            for (int n = 0; n < nEmb; n++) {
                double acc = 0.0;
                for (int s = 0; s < hc; s++) {
                    int idx = s * nEmb + n;
                    float g = xn[(idx) * t + i] * (1.0f / (1.0f + (float) Math.exp(-gate[(idx) * t + i])));
                    acc += g;
                }
                mixed[n * t + i] = (float) (acc * invHc);
            }
        }
        return new MixResult(mixed, inject);
    }

    /**
     * Hyper-connection combine: {@code res[s] += blockOut * 2*sigmoid(inject[s])}.
     * {@code res} is {@code [nEmb][hc][T]} (updated in place), {@code blockOut} is
     * {@code [nEmb][T]}, {@code inject} is {@code [hc][T]}.
     */
    public static void combine(float[] res, int nEmb, int hc, int t, float[] blockOut, float[] inject) {
        for (int s = 0; s < hc; s++) {
            for (int i = 0; i < t; i++) {
                float w = 2.0f / (1.0f + (float) Math.exp(-inject[s * t + i]));
                int base = (s * t + i) * nEmb;
                for (int n = 0; n < nEmb; n++) {
                    res[base + n] += blockOut[n * t + i] * w;
                }
            }
        }
    }

    private static float silu(float x) {
        return (float) (x / (1.0 + Math.exp(-x)));
    }

    /** {@code y = A @ x * scale}, A is [rows][cols] row-major, x is [cols][t]. */
    private static float[] matmul(float[] a, int rows, int cols, float[] x, int t, float scale) {
        float[] y = new float[rows * t];
        for (int r = 0; r < rows; r++) {
            for (int i = 0; i < t; i++) {
                double acc = 0.0;
                for (int c = 0; c < cols; c++) {
                    acc += a[r * cols + c] * x[c * t + i];
                }
                y[r * t + i] = (float) (acc * scale);
            }
        }
        return y;
    }
}
