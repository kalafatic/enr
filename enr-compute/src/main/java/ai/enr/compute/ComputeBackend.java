package ai.enr.compute;

import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;

/**
 * Compute backend contract. CPU and CUDA backends implement equivalent
 * inference semantics; results must agree within documented tolerance.
 */
public interface ComputeBackend extends AutoCloseable {

    String name();

    DeviceInfo deviceInfo();

    /**
     * Backend-measured runtime metrics (transfers, cache hits/misses/evictions,
     * allocations). Values are actual counters collected at the operation sites.
     */
    default java.util.Map<String, Long> metrics() {
        return java.util.Map.of();
    }

    FloatTensor matmul(FloatTensor a, FloatTensor b);

    /**
     * Matrix product where {@code b} is a stable weight tensor whose backing
     * {@code float[]} is immutable for the lifetime of the model. Backends may
     * cache its device copy; mutable activation operands must never use this
     * method. The default delegates to {@link #matmul(FloatTensor, FloatTensor)}.
     */
    default FloatTensor matmulStableWeight(FloatTensor a, FloatTensor b) {
        return matmul(a, b);
    }

    /**
     * Matrix product against a quantized weight, without expanding the weight to
     * F32. Computes {@code y = x @ W} where {@code x} is {@code [seqLen, W.cols()]}
     * and {@code W} is stored {@code [W.rows()][W.cols()]} (output-major, each
     * output row contiguous). Returns {@code [seqLen, W.rows()]}.
     *
     * <p>The default implementation dequantizes the full weight and delegates to
     * {@link #matmul}; backends that support quantized weights override it with a
     * block-wise implementation.</p>
     */
    default FloatTensor matmulQuantized(FloatTensor x, QuantizedWeight w) {
        int in = w.cols();
        int out = w.rows();
        float[] raw = w.dequantize();
        float[] b = new float[in * out];
        for (int c = 0; c < out; c++) {
            for (int j = 0; j < in; j++) {
                b[j * out + c] = raw[c * in + j];
            }
        }
        return matmul(x, new FloatTensor(new long[]{in, out}, b));
    }

    /**
     * Generic row normalization for dense/mixed architectures (mode 1 =
     * LayerNorm, mode 0 = RMSNorm with optional bias). The default implements
     * the portable double-precision reference; CUDA overrides use the shared
     * row_norm kernel.
     */
    default FloatTensor rowNorm(FloatTensor x, float[] weight, float[] bias,
                                boolean layerNorm, float eps) {
        int rows = (int) x.shape()[0];
        int dim = (int) x.shape()[1];
        float[] src = x.data();
        float[] out = new float[rows * dim];
        for (int r = 0; r < rows; r++) {
            int base = r * dim;
            double sum = 0.0;
            for (int i = 0; i < dim; i++) sum += src[base + i];
            double mean = layerNorm ? sum / dim : 0.0;
            double sq = 0.0;
            for (int i = 0; i < dim; i++) {
                double v = src[base + i] - mean;
                sq += v * v;
            }
            double inv = 1.0 / Math.sqrt(sq / dim + eps);
            for (int i = 0; i < dim; i++) {
                double v = (src[base + i] - mean) * inv;
                if (weight != null) v *= weight[i];
                if (bias != null) v += bias[i];
                out[base + i] = (float) v;
            }
        }
        return FloatTensor.of(out, rows, dim);
    }

    /** Gated activation modes: 0 SwiGLU, 1 GeGLU, 2 GELU, 3 ReLU^2, 4 SiLU. */
    default float[] gatedActivation(float[] gate, float[] up, int mode) {
        int n = gate.length;
        float[] out = new float[n];
        for (int i = 0; i < n; i++) {
            double g = gate[i];
            double a;
            switch (mode) {
                case 0, 4 -> a = g / (1.0 + Math.exp(-g));
                case 1, 2 -> a = 0.5 * g * (1.0 + Math.tanh(
                        0.7978845608028654 * (g + 0.044715 * g * g * g)));
                case 3 -> a = g > 0 ? g * g : 0.0;
                default -> throw new IllegalArgumentException("activation mode " + mode);
            }
            out[i] = (float) (a * up[i]);
        }
        return out;
    }

    /** In-place activation modes: 0 SiLU, 1 GELU, 2 ReLU^2. */
    default float[] inplaceActivation(float[] x, int mode) {
        float[] out = new float[x.length];
        for (int i = 0; i < x.length; i++) {
            double v = x[i];
            double a;
            switch (mode) {
                case 0 -> a = v / (1.0 + Math.exp(-v));
                case 1 -> a = 0.5 * v * (1.0 + Math.tanh(
                        0.7978845608028654 * (v + 0.044715 * v * v * v)));
                case 2 -> a = v > 0 ? v * v : 0.0;
                default -> throw new IllegalArgumentException("activation mode " + mode);
            }
            out[i] = (float) a;
        }
        return out;
    }

    FloatTensor rmsNorm(FloatTensor x, float[] weight, float eps);

    FloatTensor softmaxRows(FloatTensor x);

    FloatTensor silu(FloatTensor x);

    FloatTensor siluMul(FloatTensor gate, FloatTensor up);

    FloatTensor add(FloatTensor a, FloatTensor b);

    FloatTensor mul(FloatTensor a, FloatTensor b);

    /**
     * Multi-head causal attention: scores = q @ k^T per head with causal masking,
     * softmax, weighted sum over v. RoPE/sinusoidal positioning is applied by the
     * caller before this call.
     *
     * @param q        [heads, seqLen, headDim] query
     * @param k        [heads, kvSeqLen, headDim] key (kvSeqLen >= seqLen)
     * @param v        [heads, kvSeqLen, headDim] value
     * @param scale    attention scale (1/sqrt(headDim))
     * @param startPos absolute token position of the first query row
     * @return [heads, seqLen, headDim] attention output
     */
    FloatTensor attention(FloatTensor q, FloatTensor k, FloatTensor v, float scale, int startPos);

    default void close() {
    }
}
