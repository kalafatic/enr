package ai.enr.tests;

import ai.enr.inference.MlaAttention;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/** Verifies MLA latent-KV absorption against a naive materialized K/V attention. */
class MlaAttentionTest {

    @Test
    void absorbedDecodeMatchesNaiveMaterialization() {
        int nHead = 4, nopeDim = 8, ropeDim = 4, kvLora = 6, vDim = 5, seq = 3;
        Random rnd = new Random(7);
        float[] qNope = rand(rnd, nHead * nopeDim);
        float[] qPe = rand(rnd, nHead * ropeDim);
        float[] kvC = rand(rnd, seq * kvLora);
        float[] kPe = rand(rnd, seq * ropeDim);
        float[] wkB = rand(rnd, nHead * nopeDim * kvLora);
        float[] wvB = rand(rnd, nHead * kvLora * vDim);
        float scale = 0.2f;

        float[] got = MlaAttention.decode(qNope, qPe, kvC, kPe, wkB, wvB,
                nHead, nopeDim, ropeDim, kvLora, vDim, seq, scale);

        float[] ref = new float[nHead * vDim];
        for (int h = 0; h < nHead; h++) {
            float[][] knope = new float[seq][nopeDim];
            float[][] vv = new float[seq][vDim];
            for (int c = 0; c < seq; c++) {
                for (int i = 0; i < nopeDim; i++) {
                    float s = 0f;
                    for (int j = 0; j < kvLora; j++) {
                        s += wkB[h * nopeDim * kvLora + i * kvLora + j] * kvC[c * kvLora + j];
                    }
                    knope[c][i] = s;
                }
                for (int v = 0; v < vDim; v++) {
                    float s = 0f;
                    for (int j = 0; j < kvLora; j++) {
                        s += kvC[c * kvLora + j] * wvB[h * kvLora * vDim + j * vDim + v];
                    }
                    vv[c][v] = s;
                }
            }
            float[] scores = new float[seq];
            float max = Float.NEGATIVE_INFINITY;
            for (int c = 0; c < seq; c++) {
                float s = 0f;
                for (int i = 0; i < nopeDim; i++) {
                    s += qNope[h * nopeDim + i] * knope[c][i];
                }
                for (int d = 0; d < ropeDim; d++) {
                    s += qPe[h * ropeDim + d] * kPe[c * ropeDim + d];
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
            for (int c = 0; c < seq; c++) {
                for (int v = 0; v < vDim; v++) {
                    ref[h * vDim + v] += scores[c] * vv[c][v];
                }
            }
        }
        float maxDiff = 0f;
        for (int i = 0; i < ref.length; i++) {
            maxDiff = Math.max(maxDiff, Math.abs(ref[i] - got[i]));
        }
        assertTrue(maxDiff <= 1e-5f, "absorption mismatch maxDiff=" + maxDiff);
    }

    private static float[] rand(Random rnd, int n) {
        float[] a = new float[n];
        for (int i = 0; i < n; i++) {
            a[i] = (float) rnd.nextGaussian();
        }
        return a;
    }
}
