package ai.enr.inference;

/**
 * Gated DeltaNet linear-attention core, ported faithfully from the reference
 * implementation (transformers {@code modeling_qwen3_next.py},
 * {@code torch_recurrent_gated_delta_rule} / {@code torch_chunk_gated_delta_rule})
 * used by Qwen3.5 ({@code qwen35}) and Qwen4 ({@code qwen4exp}) hybrid layers.
 *
 * <p>Tensor layout (all row-major flat {@code float[]}):</p>
 * <ul>
 *   <li>{@code q,k}: {@code [L][H][Dk]}, {@code v}: {@code [L][H][Dv]}</li>
 *   <li>{@code g (decay, log-space)}, {@code beta}: {@code [L][H]}</li>
 *   <li>{@code state}: {@code [H][Dk][Dv]}</li>
 *   <li>output: {@code [L][H][Dv]}</li>
 * </ul>
 *
 * <p>The recurrent form is the exact per-token update used for decoding; the
 * chunked form is the algebraically-equivalent blocked formulation used by the
 * reference for prefill. Both are provided so the equivalence can be verified
 * numerically.</p>
 */
public final class GatedDeltaNet {

    private GatedDeltaNet() {
    }

    /** Result of a delta-rule pass: output {@code [L][H][Dv]} and final state {@code [H][Dk][Dv]}. */
    public record Result(float[] out, float[] finalState) {
    }

    /**
     * Sequential (recurrent) gated delta rule — one token at a time.
     * {@code state} is read as the initial state and left unchanged; the final
     * state is returned.
     */
    public static Result recurrent(float[] q, float[] k, float[] v, float[] g, float[] beta,
                                   int L, int H, int Dk, int Dv, float[] initialState,
                                   boolean l2norm) {
        double[] state = new double[H * Dk * Dv];
        if (initialState != null) {
            for (int i = 0; i < state.length; i++) {
                state[i] = initialState[i];
            }
        }
        double[] out = new double[L * H * Dv];
        double qscale = 1.0 / Math.sqrt(Dk);
        double[] kv = new double[Dv];
        double[] delta = new double[Dv];
        for (int t = 0; t < L; t++) {
            for (int h = 0; h < H; h++) {
                int qkBase = (t * H + h) * Dk;
                int vBase = (t * H + h) * Dv;
                int sBase = h * Dk * Dv;
                double qinv = 1.0;
                double kinv = 1.0;
                if (l2norm) {
                    double qn = 0, kn = 0;
                    for (int i = 0; i < Dk; i++) {
                        qn += (double) q[qkBase + i] * q[qkBase + i];
                        kn += (double) k[qkBase + i] * k[qkBase + i];
                    }
                    qinv = 1.0 / Math.sqrt(qn + 1e-6);
                    kinv = 1.0 / Math.sqrt(kn + 1e-6);
                }
                double decay = Math.exp(g[t * H + h]);
                double b = beta[t * H + h];
                java.util.Arrays.fill(kv, 0.0);
                for (int i = 0; i < Dk; i++) {
                    double ki = k[qkBase + i] * kinv;
                    int row = sBase + i * Dv;
                    for (int j = 0; j < Dv; j++) {
                        double s = state[row + j] * decay;
                        state[row + j] = s;
                        kv[j] += s * ki;
                    }
                }
                for (int j = 0; j < Dv; j++) {
                    delta[j] = (v[vBase + j] - kv[j]) * b;
                }
                for (int i = 0; i < Dk; i++) {
                    double ki = k[qkBase + i] * kinv;
                    int row = sBase + i * Dv;
                    for (int j = 0; j < Dv; j++) {
                        state[row + j] += ki * delta[j];
                    }
                }
                for (int i = 0; i < Dk; i++) {
                    double qi = q[qkBase + i] * qinv * qscale;
                    int row = sBase + i * Dv;
                    for (int j = 0; j < Dv; j++) {
                        out[vBase + j] += state[row + j] * qi;
                    }
                }
            }
        }
        float[] outF = new float[out.length];
        for (int i = 0; i < out.length; i++) {
            outF[i] = (float) out[i];
        }
        float[] stateF = new float[state.length];
        for (int i = 0; i < state.length; i++) {
            stateF[i] = (float) state[i];
        }
        return new Result(outF, stateF);
    }

    /**
     * Chunked (blocked) gated delta rule — the reference prefill formulation.
     * Must produce the same result as {@link #recurrent} for any input.
     */
    public static Result chunked(float[] q, float[] k, float[] v, float[] g, float[] beta,
                                 int L, int H, int Dk, int Dv, int chunkSize, float[] initialState,
                                 boolean l2norm) {
        float[] finalState = initialState != null ? initialState.clone() : new float[H * Dk * Dv];
        float[] out = new float[L * H * Dv];
        float qscale = (float) (1.0 / Math.sqrt(Dk));
        // pad sequence up to a multiple of chunkSize
        int pad = (chunkSize - L % chunkSize) % chunkSize;
        int Lp = L + pad;
        int numChunks = Lp / chunkSize;
        for (int h = 0; h < H; h++) {
            int sBase = h * Dk * Dv;
            // Extract per-head slices (padded)
            double[][] qh = new double[Lp][Dk];
            double[][] kh = new double[Lp][Dk];
            double[][] vh = new double[Lp][Dv];
            double[] gh = new double[Lp];
            double[] bh = new double[Lp];
            for (int t = 0; t < L; t++) {
                int qkBase = (t * H + h) * Dk;
                int vBase = (t * H + h) * Dv;
                for (int i = 0; i < Dk; i++) {
                    qh[t][i] = q[qkBase + i];
                    kh[t][i] = k[qkBase + i];
                }
                for (int i = 0; i < Dv; i++) {
                    vh[t][i] = v[vBase + i];
                }
                gh[t] = g[t * H + h];
                bh[t] = beta[t * H + h];
            }
            if (l2norm) {
                for (int t = 0; t < L; t++) {
                    l2normRow(qh[t]);
                    l2normRow(kh[t]);
                }
            }
            for (int t = 0; t < L; t++) {
                for (int i = 0; i < Dk; i++) {
                    qh[t][i] *= qscale;
                    // k_beta applied below
                }
            }
            double[][] state = new double[Dk][Dv];
            for (int i = 0; i < Dk; i++) {
                for (int j = 0; j < Dv; j++) {
                    state[i][j] = finalState[sBase + i * Dv + j];
                }
            }
            for (int c = 0; c < numChunks; c++) {
                int t0 = c * chunkSize;
                int n = chunkSize;
                double[] cum = new double[n];
                double run = 0;
                for (int i = 0; i < n; i++) {
                    run += gh[t0 + i];
                    cum[i] = run;
                }
                // pairwise decay (i>=j), else 0
                double[][] pw = new double[n][n];
                for (int i = 0; i < n; i++) {
                    for (int j = 0; j <= i; j++) {
                        pw[i][j] = Math.exp(cum[i] - cum[j]);
                    }
                }
                // k_beta, v_beta, decayed_k_beta
                double[][] kb = new double[n][Dk];
                double[][] vb = new double[n][Dv];
                double[][] dkb = new double[n][Dk];
                for (int i = 0; i < n; i++) {
                    double b = bh[t0 + i];
                    for (int d = 0; d < Dk; d++) {
                        kb[i][d] = kh[t0 + i][d] * b;
                        dkb[i][d] = kb[i][d] * Math.exp(cum[i]);
                    }
                    for (int d = 0; d < Dv; d++) {
                        vb[i][d] = vh[t0 + i][d] * b;
                    }
                }
                // ut (strictly lower, used by the unitriangular solve) and intra attn
                // (includes the diagonal: within a chunk token i attends to j <= i).
                double[][] ut = new double[n][n];
                double[][] intra = new double[n][n];
                for (int i = 0; i < n; i++) {
                    for (int j = 0; j < i; j++) {
                        double kdot = dot(kb[i], kh[t0 + j]);
                        ut[i][j] = kdot * pw[i][j];
                    }
                    for (int j = 0; j <= i; j++) {
                        double qdot = dot(qh[t0 + i], kh[t0 + j]);
                        intra[i][j] = qdot * pw[i][j];
                    }
                }
                // solve (I + strictTril(ut)) X = RHS by forward substitution
                double[][] newValues = forwardSolve(ut, vb, n, Dv);
                double[][] kCumDecay = forwardSolve(ut, dkb, n, Dk);
                // scale q by exp(cum), k by exp(cum_last - cum)
                double cumLast = cum[n - 1];
                for (int i = 0; i < n; i++) {
                    double qs = Math.exp(cum[i]);
                    double ks = Math.exp(cumLast - cum[i]);
                    for (int d = 0; d < Dk; d++) {
                        qh[t0 + i][d] *= qs;
                        kh[t0 + i][d] *= ks;
                    }
                }
                double cd = Math.exp(cumLast);
                // v_new[i] = newValues[i] - kCumDecay[i] @ state
                double[][] vNew = new double[n][Dv];
                for (int i = 0; i < n; i++) {
                    for (int j = 0; j < Dv; j++) {
                        double acc = newValues[i][j];
                        for (int d = 0; d < Dk; d++) {
                            acc -= kCumDecay[i][d] * state[d][j];
                        }
                        vNew[i][j] = acc;
                    }
                }
                // out[i] = q[i] @ state + intra[i] @ v_new
                for (int i = 0; i < n; i++) {
                    if (t0 + i >= L) {
                        continue;
                    }
                    int outBase = ((t0 + i) * H + h) * Dv;
                    for (int j = 0; j < Dv; j++) {
                        double acc = 0;
                        for (int d = 0; d < Dk; d++) {
                            acc += (double) qh[t0 + i][d] * state[d][j];
                        }
                        for (int d = 0; d < n; d++) {
                            acc += intra[i][d] * vNew[d][j];
                        }
                        out[outBase + j] = (float) acc;
                    }
                }
                // state = state * chunk_decay + k^T @ v_new
                double[][] next = new double[Dk][Dv];
                for (int d = 0; d < Dk; d++) {
                    for (int j = 0; j < Dv; j++) {
                        double acc = state[d][j] * cd;
                        for (int i = 0; i < n; i++) {
                            acc += (double) kh[t0 + i][d] * vNew[i][j];
                        }
                        next[d][j] = acc;
                    }
                }
                state = next;
            }
            for (int i = 0; i < Dk; i++) {
                for (int j = 0; j < Dv; j++) {
                    finalState[sBase + i * Dv + j] = (float) state[i][j];
                }
            }
        }
        return new Result(out, finalState);
    }

    private static double[][] forwardSolve(double[][] ut, double[][] rhs, int n, int cols) {
        // Solve M X = RHS where M = I + strictLower(ut), forward substitution.
        double[][] x = new double[n][cols];
        for (int i = 0; i < n; i++) {
            for (int c = 0; c < cols; c++) {
                double acc = rhs[i][c];
                for (int j = 0; j < i; j++) {
                    acc -= ut[i][j] * x[j][c];
                }
                x[i][c] = acc;
            }
        }
        return x;
    }

    private static void l2normRow(double[] row) {
        double n = 0;
        for (double x : row) {
            n += x * x;
        }
        double inv = 1.0 / Math.sqrt(n + 1e-6);
        for (int i = 0; i < row.length; i++) {
            row[i] *= inv;
        }
    }

    private static double dot(double[] a, double[] b) {
        double s = 0;
        for (int i = 0; i < a.length; i++) {
            s += a[i] * b[i];
        }
        return s;
    }
}
