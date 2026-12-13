package ai.enr.inference;

/**
 * DeepSeek Multi-head Latent Attention (MLA), the shared reusable primitive for
 * DeepSeek V2/V3/R1. The KV cache holds the <em>compressed latent</em>
 * {@code kv_c} ({@code kv_lora_rank}) plus a shared decoupled RoPE key
 * {@code k_pe} ({@code qk_rope_head_dim}); the per-head {@code K_b}/{@code V_b}
 * are folded into the query ("absorption"), so no full per-head K/V is cached.
 *
 * <p>Layouts (row-major):</p>
 * <ul>
 *   <li>{@code qNope [nHead][nopeDim]}, {@code qPe [nHead][ropeDim]} (RoPE already applied)</li>
 *   <li>{@code kvC [seq][kvLora]} (latent, already normalized), {@code kPe [seq][ropeDim]} (RoPE applied)</li>
 *   <li>{@code wkB [nHead][nopeDim][kvLora]}, {@code wvB [nHead][kvLora][vDim]}</li>
 * </ul>
 * Returns {@code [nHead][vDim]} concatenated.
 */
public final class MlaAttention {

    private MlaAttention() {
    }

    public static float[] decode(float[] qNope, float[] qPe, float[] kvC, float[] kPe,
                                 float[] wkB, float[] wvB, int nHead, int nopeDim, int ropeDim,
                                 int kvLora, int vDim, int seq, float scale) {
        float[] out = new float[nHead * vDim];
        float[] qAbs = new float[kvLora];
        float[] scores = new float[seq];
        float[] latent = new float[kvLora];
        for (int h = 0; h < nHead; h++) {
            java.util.Arrays.fill(qAbs, 0f);
            int qBase = h * nopeDim;
            int wBase = h * nopeDim * kvLora;
            for (int i = 0; i < nopeDim; i++) {
                float qi = qNope[qBase + i];
                int row = wBase + i * kvLora;
                for (int j = 0; j < kvLora; j++) {
                    qAbs[j] += qi * wkB[row + j];
                }
            }
            float max = Float.NEGATIVE_INFINITY;
            int pBase = h * ropeDim;
            for (int c = 0; c < seq; c++) {
                float s = 0f;
                int cBase = c * kvLora;
                for (int j = 0; j < kvLora; j++) {
                    s += qAbs[j] * kvC[cBase + j];
                }
                int peBase = c * ropeDim;
                for (int d = 0; d < ropeDim; d++) {
                    s += qPe[pBase + d] * kPe[peBase + d];
                }
                s *= scale;
                scores[c] = s;
                max = Math.max(max, s);
            }
            float sum = 0f;
            for (int c = 0; c < seq; c++) {
                scores[c] = (float) Math.exp(scores[c] - max);
                sum += scores[c];
            }
            for (int c = 0; c < seq; c++) {
                scores[c] /= sum;
            }
            java.util.Arrays.fill(latent, 0f);
            for (int c = 0; c < seq; c++) {
                float p = scores[c];
                int cBase = c * kvLora;
                for (int j = 0; j < kvLora; j++) {
                    latent[j] += p * kvC[cBase + j];
                }
            }
            int vBase = h * kvLora * vDim;
            for (int j = 0; j < kvLora; j++) {
                float oj = latent[j];
                int row = vBase + j * vDim;
                for (int v = 0; v < vDim; v++) {
                    out[h * vDim + v] += oj * wvB[row + v];
                }
            }
        }
        return out;
    }
}
