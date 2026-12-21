package ai.enr.inference;

import ai.enr.compute.ComputeBackend;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;

/**
 * Mixture-of-experts block execution shared by the Qwen4 and DeepSeek native
 * executors: routed-expert SwiGLU FFNs over packed quantized slices, plus the
 * shared-expert FFN.
 *
 * <p>Expert tensors use the GGUF 3-D layout, element order {@code [expert][outer][inner]}
 * (ne0 fastest):</p>
 * <ul>
 *   <li>{@code upExps}/{@code gateExps}: {@code [nExpert][nExpFfn][nEmb]} —
 *       {@code upExps[e*nExpFfn*nEmb + j*nEmb + i]}</li>
 *   <li>{@code downExps}: {@code [nExpert][nEmb][nExpFfn]} —
 *       {@code downExps[e*nEmb*nExpFfn + i*nExpFfn + j]}</li>
 * </ul>
 * <p>The quantized helpers access one expert at a time through a
 * {@link QuantizedWeight} view, so the packed expert tensors are never expanded
 * to F32 as a whole.</p>
 */
public final class MoeBlock {

    private MoeBlock() {
    }

    /**
     * Resolves the packed quantized expert slices selected by routing. The
     * common GGUF 3-D expert layout has {@code rows * cols} elements per expert
     * for both up/gate ({@code rows=nExpFfn, cols=nEmb}) and down
     * ({@code rows=nEmb, cols=nExpFfn}), so one helper handles all three
     * tensors. Returns {@code null} when {@code tensorName} is {@code null}
     * (e.g. gate for an un-gated ReLU-squared expert).
     */
    public static QuantizedWeight[] expertSlices(ModelWeights weights, String tensorName,
                                                 int[] experts, int rows, int cols) {
        if (tensorName == null) {
            return null;
        }
        QuantizedWeight[] slices = new QuantizedWeight[experts.length];
        for (int i = 0; i < experts.length; i++) {
            slices[i] = weights.expertQuantized(tensorName, experts[i] * rows * cols,
                    rows, cols);
        }
        return slices;
    }

    /** Feed-forward nonlinearity of a routed/shared expert. */
    public enum Activation {
        /** {@code silu(gate) * up}. */
        SWIGLU,
        /** Sequential {@code max(0, up)^2} (no gate projection). */
        RELU_SQUARED
    }

    /**
     * Weighted sum of the selected experts' SwiGLU FFNs over packed quantized
     * slices. {@code x} is {@code [nEmb]}; returns {@code [nEmb]}. {@code gate},
     * {@code up} and {@code down} hold the per-expert views aligned with
     * {@code expertIdx}.
     */
    public static float[] routedExpertsQuantized(float[] x, int nEmb, int nExpFfn,
                                                 QuantizedWeight[] gate, QuantizedWeight[] up,
                                                 QuantizedWeight[] down,
                                                 int[] expertIdx, float[] weights) {
        return routedExpertsQuantized(x, nEmb, nExpFfn, gate, up, down,
                expertIdx, weights, Activation.SWIGLU);
    }

    /** Routed experts over packed quantized slices with the given activation. */
    public static float[] routedExpertsQuantized(float[] x, int nEmb, int nExpFfn,
                                                 QuantizedWeight[] gate, QuantizedWeight[] up,
                                                 QuantizedWeight[] down,
                                                 int[] expertIdx, float[] weights,
                                                 Activation activation) {
        float[] out = new float[nEmb];
        float[] g = gate == null ? null : new float[nExpFfn];
        float[] u = new float[nExpFfn];
        float[] h = new float[nExpFfn];
        float[] d = new float[nEmb];
        for (int s = 0; s < expertIdx.length; s++) {
            gemvQuantized(up[s], x, u);
            switch (activation) {
                case SWIGLU -> {
                    gemvQuantized(gate[s], x, g);
                    for (int j = 0; j < nExpFfn; j++) {
                        h[j] = HybridOps.silu(g[j]) * u[j];
                    }
                }
                case RELU_SQUARED -> {
                    for (int j = 0; j < nExpFfn; j++) {
                        float v = u[j] > 0f ? u[j] : 0f;
                        h[j] = v * v;
                    }
                }
            }
            gemvQuantized(down[s], h, d);
            float w = weights[s];
            for (int i = 0; i < nEmb; i++) {
                out[i] += w * d[i];
            }
        }
        return out;
    }

    /**
     * Backend-executing variant of {@link #routedExpertsQuantized(float, int, int,
     * QuantizedWeight[], QuantizedWeight[], QuantizedWeight[], int[], float[])}.
     * All per-expert matrix-vector products go through the shared compute backend
     * (CUDA kernels on GPU, quantized CPU kernels on CPU) instead of scalar Java
     * row loops.
     */
    public static float[] routedExpertsQuantized(ComputeBackend backend, float[] x, int nEmb,
                                                 int nExpFfn, QuantizedWeight[] gate,
                                                 QuantizedWeight[] up, QuantizedWeight[] down,
                                                 int[] expertIdx, float[] weights) {
        return routedExpertsQuantized(backend, x, nEmb, nExpFfn, gate, up, down,
                expertIdx, weights, Activation.SWIGLU);
    }

    /** Backend-executing routed experts with the given activation. */
    public static float[] routedExpertsQuantized(ComputeBackend backend, float[] x, int nEmb,
                                                 int nExpFfn, QuantizedWeight[] gate,
                                                 QuantizedWeight[] up, QuantizedWeight[] down,
                                                 int[] expertIdx, float[] weights,
                                                 Activation activation) {
        float[] out = new float[nEmb];
        float[] h = new float[nExpFfn];
        FloatTensor xt = FloatTensor.of(x, 1, nEmb);
        for (int s = 0; s < expertIdx.length; s++) {
            float[] u = backend.matmulQuantized(xt, up[s]).data();
            switch (activation) {
                case SWIGLU -> {
                    float[] g = backend.matmulQuantized(xt, gate[s]).data();
                    for (int j = 0; j < nExpFfn; j++) {
                        h[j] = HybridOps.silu(g[j]) * u[j];
                    }
                }
                case RELU_SQUARED -> {
                    for (int j = 0; j < nExpFfn; j++) {
                        float v = u[j] > 0f ? u[j] : 0f;
                        h[j] = v * v;
                    }
                }
            }
            float[] d = backend.matmulQuantized(FloatTensor.of(h, 1, nExpFfn), down[s]).data();
            float w = weights[s];
            for (int i = 0; i < nEmb; i++) {
                out[i] += w * d[i];
            }
        }
        return out;
    }

    /** {@code out[r] = sum_c w[r][c] * x[c]} using the packed quantized weight. */
    public static void gemvQuantized(QuantizedWeight w, float[] x, float[] out) {
        int rows = w.rows();
        int cols = w.cols();
        float[] row = new float[cols];
        for (int r = 0; r < rows; r++) {
            w.getRow(r, row);
            double acc = 0.0;
            for (int c = 0; c < cols; c++) {
                acc += row[c] * x[c];
            }
            out[r] = (float) acc;
        }
    }

    /**
     * Weighted sum of the selected experts' SwiGLU FFNs.
     * {@code x} is {@code [nEmb]}; returns {@code [nEmb]}.
     */
    public static float[] routedExperts(float[] x, int nEmb, int nExpFfn,
                                        float[] upExps, float[] gateExps, float[] downExps,
                                        int[] expertIdx, float[] weights) {
        return routedExperts(x, nEmb, nExpFfn, upExps, gateExps, downExps,
                expertIdx, weights, Activation.SWIGLU);
    }

    /** Weighted routed experts over flat F32 expert tensors with the given activation. */
    public static float[] routedExperts(float[] x, int nEmb, int nExpFfn,
                                        float[] upExps, float[] gateExps, float[] downExps,
                                        int[] expertIdx, float[] weights, Activation activation) {
        float[] out = new float[nEmb];
        float[] g = activation == Activation.SWIGLU ? new float[nExpFfn] : null;
        float[] u = new float[nExpFfn];
        float[] h = new float[nExpFfn];
        for (int s = 0; s < expertIdx.length; s++) {
            int e = expertIdx[s];
            float w = weights[s];
            int expBase = e * nExpFfn * nEmb;
            gemv(upExps, expBase, nExpFfn, nEmb, x, u);
            switch (activation) {
                case SWIGLU -> {
                    gemv(gateExps, expBase, nExpFfn, nEmb, x, g);
                    for (int j = 0; j < nExpFfn; j++) {
                        h[j] = HybridOps.silu(g[j]) * u[j];
                    }
                }
                case RELU_SQUARED -> {
                    for (int j = 0; j < nExpFfn; j++) {
                        float v = u[j] > 0f ? u[j] : 0f;
                        h[j] = v * v;
                    }
                }
            }
            int downBase = e * nEmb * nExpFfn;
            for (int i = 0; i < nEmb; i++) {
                double acc = 0.0;
                for (int j = 0; j < nExpFfn; j++) {
                    acc += downExps[downBase + i * nExpFfn + j] * h[j];
                }
                out[i] += (float) (acc * w);
            }
        }
        return out;
    }

    /**
     * Shared expert FFN, scaled by {@code sigmoid(sharedGateLogit)}.
     * {@code upShexp}/{@code gateShexp}: {@code [nEmb][nExpFfn]},
     * {@code downShexp}: {@code [nExpFfn][nEmb]}.
     */
    public static float[] sharedExpert(float[] x, int nEmb, int nExpFfn,
                                       float[] upShexp, float[] gateShexp, float[] downShexp,
                                       float sharedGateLogit) {
        float[] g = new float[nExpFfn];
        float[] u = new float[nExpFfn];
        float[] h = new float[nExpFfn];
        gemv(gateShexp, 0, nExpFfn, nEmb, x, g);
        gemv(upShexp, 0, nExpFfn, nEmb, x, u);
        for (int j = 0; j < nExpFfn; j++) {
            h[j] = HybridOps.silu(g[j]) * u[j];
        }
        float gate = (float) HybridOps.sigmoid(sharedGateLogit);
        float[] out = new float[nEmb];
        for (int i = 0; i < nEmb; i++) {
            double acc = 0.0;
            for (int j = 0; j < nExpFfn; j++) {
                acc += downShexp[j * nEmb + i] * h[j];
            }
            out[i] = (float) (acc * gate);
        }
        return out;
    }

    private static void gemv(float[] w, int base, int out, int in, float[] x, float[] dst) {
        for (int r = 0; r < out; r++) {
            double acc = 0.0;
            for (int c = 0; c < in; c++) {
                acc += w[base + r * in + c] * x[c];
            }
            dst[r] = (float) acc;
        }
    }
}
