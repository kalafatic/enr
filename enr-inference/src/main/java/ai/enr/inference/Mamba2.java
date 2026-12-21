package ai.enr.inference;

/**
 * Reusable Mamba-2 selective state-space mixer primitive, ported from the
 * authoritative llama.cpp implementation ({@code src/models/mamba-base.cpp}
 * {@code build_mamba2_layer} and {@code ggml_ssm_scan}/{@code ggml_ssm_conv}).
 *
 * <p>The primitive operates on a projected {@code [seq][d_in_proj]} buffer
 * split into {@code z | xBC | dt}, performs the causal depthwise conv1d with
 * persistent carry state, the scalar-decay selective scan with persistent SSM
 * state, SwiGLU gating and grouped RMSNorm. Projection matmuls and session
 * lifecycle stay in the caller/shared executor. All intermediates use double
 * accumulation for CPU/GPU parity.</p>
 */
public final class Mamba2 {

    private Mamba2() {
    }

    /**
     * Mamba-2 geometry. {@code dInner = nHead * headDim};
     * {@code convDim = dInner + 2*nGroup*dState}; {@code dInProj = dInner + convDim + nHead}.
     */
    public record Config(int dInner, int dState, int nHead, int nGroup, int dConv, float eps) {
        public int headDim() {
            return dInner / nHead;
        }

        public int convDim() {
            return dInner + 2 * nGroup * dState;
        }

        public int dInProj() {
            return dInner + convDim() + nHead;
        }

        public void validate() {
            if (dInner <= 0 || dState <= 0 || nHead <= 0 || nGroup <= 0 || dConv <= 1) {
                throw new IllegalArgumentException("Invalid Mamba2 dimensions: " + this);
            }
            if (dInner % nHead != 0 || dInner % nGroup != 0 || nHead % nGroup != 0) {
                throw new IllegalArgumentException("Mamba2 dimensions not divisible: " + this);
            }
        }
    }

    /**
     * Runs one Mamba-2 layer over {@code seqLen} already-projected tokens.
     *
     * @param projection {@code [seqLen][dInProj]} from {@code ssm_in}
     * @param convKernel canonical {@code [dConv][convDim]} weights
     * @param convBias   optional {@code [convDim]} bias
     * @param dtBias     {@code [nHead]} bias
     * @param a          {@code [nHead]} A values (already {@code -exp(A_log)} in GGUF)
     * @param d          {@code [nHead]} D skip weights
     * @param normWeight grouped RMSNorm weights; GGUF canonical layout
     *                   {@code [dInner/nGroup][nGroup]} (dim-major after reader transpose)
     * @param convState  {@code [(dConv-1)*convDim]} persistent carry, updated in place
     * @param ssmState   {@code [dInner*dState]} persistent state ([head][dim][state]), updated in place
     * @return {@code [seqLen][dInner]} gated/normalized mixer output before {@code ssm_out}
     */
    public static float[] forward(Config cfg, float[] projection, int seqLen,
                                  float[] convKernel, float[] convBias,
                                  float[] dtBias, float[] a, float[] d, float[] normWeight,
                                  float[] convState, float[] ssmState) {
        cfg.validate();
        int dInner = cfg.dInner();
        int dState = cfg.dState();
        int nHead = cfg.nHead();
        int nGroup = cfg.nGroup();
        int dConv = cfg.dConv();
        int convDim = cfg.convDim();
        int dProj = cfg.dInProj();
        int headDim = cfg.headDim();
        if (projection.length != seqLen * dProj) {
            throw new IllegalArgumentException("Mamba2 projection length " + projection.length
                    + " != " + seqLen + "*" + dProj);
        }
        if (convKernel.length != dConv * convDim) {
            throw new IllegalArgumentException("Mamba2 conv kernel length mismatch");
        }
        if (convState.length != (dConv - 1) * convDim) {
            throw new IllegalArgumentException("Mamba2 conv state length mismatch");
        }
        if (ssmState.length != dInner * dState) {
            throw new IllegalArgumentException("Mamba2 ssm state length mismatch");
        }

        // xBC input for the causal depthwise conv1d.
        float[] xBC = new float[seqLen * convDim];
        for (int r = 0; r < seqLen; r++) {
            System.arraycopy(projection, r * dProj + dInner, xBC, r * convDim, convDim);
        }
        float[] convOut = HybridOps.causalDepthwiseConv1d(xBC, seqLen, convDim,
                convKernel, dConv, convState, false);
        if (convBias != null) {
            for (int r = 0; r < seqLen; r++) {
                for (int c = 0; c < convDim; c++) {
                    convOut[r * convDim + c] += convBias[c];
                }
            }
        }
        // SiLU after conv bias.
        for (int i = 0; i < convOut.length; i++) {
            float x = convOut[i];
            convOut[i] = HybridOps.silu(x);
        }

        float[] out = new float[seqLen * dInner];
        float[] y = new float[dInner];
        int headsPerGroup = nHead / nGroup;
        int groupSize = dInner / nGroup;
        for (int r = 0; r < seqLen; r++) {
            int pRow = r * dProj;
            int cRow = r * convDim;
            for (int h = 0; h < nHead; h++) {
                double dt = projection[pRow + dInner + convDim + h] + dtBias[h];
                double dtSp = softplus(dt);
                double decay = Math.exp(dtSp * a[h]);
                int g = h / headsPerGroup;
                double dSkip = d[h];
                int headBase = h * headDim;
                for (int j = 0; j < headDim; j++) {
                    int idx = headBase + j;
                    double xv = convOut[cRow + idx];
                    double xDt = xv * dtSp;
                    double sum = 0.0;
                    int st = idx * dState;
                    int bBase = cRow + dInner + g * dState;
                    int cBase = cRow + dInner + nGroup * dState + g * dState;
                    for (int k = 0; k < dState; k++) {
                        double state = ssmState[st + k] * decay
                                + convOut[bBase + k] * xDt;
                        ssmState[st + k] = (float) state;
                        sum += state * convOut[cBase + k];
                    }
                    y[idx] = (float) (sum + xv * dSkip);
                    float z = projection[pRow + idx];
                    y[idx] = HybridOps.silu(z) * y[idx];
                }
            }
            // Grouped RMSNorm over groupSize dims per group. The GGUF reader's
            // canonical transpose lays the 2-D norm weight out [dim][group].
            int oRow = r * dInner;
            for (int g = 0; g < nGroup; g++) {
                int start = g * groupSize;
                double ss = 0.0;
                for (int j = 0; j < groupSize; j++) {
                    double v = y[start + j];
                    ss += v * v;
                }
                double inv = 1.0 / Math.sqrt(ss / groupSize + cfg.eps());
                for (int j = 0; j < groupSize; j++) {
                    double w = normWeight[j * nGroup + g];
                    out[oRow + start + j] = (float) (y[start + j] * inv * w);
                }
            }
        }
        return out;
    }

    /** llama.cpp {@code ggml_compute_softplus_f32}. */
    static float softplus(double x) {
        return (float) HybridOps.softplus(x);
    }
}
