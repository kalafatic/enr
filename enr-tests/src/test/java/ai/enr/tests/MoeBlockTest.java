package ai.enr.tests;

import ai.enr.inference.MoeBlock;
import ai.enr.inference.MoeRouting;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/** Verifies Qwen4 MoE expert-FFN + shared-expert execution against a brute-force reference. */
class MoeBlockTest {

    @Test
    void routedExpertsAndSharedExpertMatchReference() {
        Random rnd = new Random(6);
        int nEmb = 8, nExpFfn = 16, nExpert = 6, k = 2;
        float[] x = rand(rnd, nEmb);

        // expert tensors: [expert][ffn][emb] for up/gate; [expert][emb][ffn] for down
        float[] upExps = rand(rnd, nExpert * nExpFfn * nEmb);
        float[] gateExps = rand(rnd, nExpert * nExpFfn * nEmb);
        float[] downExps = rand(rnd, nExpert * nEmb * nExpFfn);
        // shared
        float[] upSh = rand(rnd, nEmb * nExpFfn);
        float[] gateSh = rand(rnd, nEmb * nExpFfn);
        float[] downSh = rand(rnd, nExpFfn * nEmb);
        // router logits + shared gate
        float[] logits = rand(rnd, nExpert);
        float sharedLogit = rand1(rnd);

        MoeRouting.Selection sel = MoeRouting.topKSoftmax(logits, k, 1.0f);
        float[] routed = MoeBlock.routedExperts(x, nEmb, nExpFfn, upExps, gateExps, downExps,
                sel.indices(), sel.weights());
        float[] shared = MoeBlock.sharedExpert(x, nEmb, nExpFfn, upSh, gateSh, downSh, sharedLogit);

        // reference routed
        double max = Double.NEGATIVE_INFINITY;
        for (float v : logits) {
            max = Math.max(max, v);
        }
        double[] p = new double[nExpert];
        double sum = 0;
        for (int i = 0; i < nExpert; i++) {
            p[i] = Math.exp(logits[i] - max);
            sum += p[i];
        }
        double selSum = 0;
        for (int idx : sel.indices()) {
            selSum += p[idx];
        }
        float[] refRouted = new float[nEmb];
        for (int e = 0; e < nExpert; e++) {
            if (!contains(sel.indices(), e)) {
                continue;
            }
            float w = (float) (p[e] / selSum);
            int eb = e * nExpFfn * nEmb;
            float[] g = gemv(gateExps, eb, nExpFfn, nEmb, x);
            float[] u = gemv(upExps, eb, nExpFfn, nEmb, x);
            float[] h = new float[nExpFfn];
            for (int j = 0; j < nExpFfn; j++) {
                h[j] = (float) (g[j] / (1.0 + Math.exp(-g[j]))) * u[j];
            }
            int db = e * nEmb * nExpFfn;
            for (int i = 0; i < nEmb; i++) {
                double acc = 0;
                for (int j = 0; j < nExpFfn; j++) {
                    acc += downExps[db + i * nExpFfn + j] * h[j];
                }
                refRouted[i] += (float) (acc * w);
            }
        }
        assertClose(refRouted, routed, 1e-4f, "routedExperts");

        // reference shared
        float[] sg = gemv(gateSh, 0, nExpFfn, nEmb, x);
        float[] su = gemv(upSh, 0, nExpFfn, nEmb, x);
        float[] sh = new float[nExpFfn];
        for (int j = 0; j < nExpFfn; j++) {
            sh[j] = (float) (sg[j] / (1.0 + Math.exp(-sg[j]))) * su[j];
        }
        float gate = (float) (1.0 / (1.0 + Math.exp(-sharedLogit)));
        float[] refShared = new float[nEmb];
        for (int i = 0; i < nEmb; i++) {
            double acc = 0;
            for (int j = 0; j < nExpFfn; j++) {
                acc += downSh[j * nEmb + i] * sh[j];
            }
            refShared[i] = (float) (acc * gate);
        }
        assertClose(refShared, shared, 1e-4f, "sharedExpert");
    }

    private static boolean contains(int[] a, int v) {
        for (int x : a) {
            if (x == v) {
                return true;
            }
        }
        return false;
    }

    private static float[] gemv(float[] w, int base, int out, int in, float[] x) {
        float[] r = new float[out];
        for (int i = 0; i < out; i++) {
            double acc = 0;
            for (int j = 0; j < in; j++) {
                acc += w[base + i * in + j] * x[j];
            }
            r[i] = (float) acc;
        }
        return r;
    }

    private static float[] rand(Random rnd, int n) {
        float[] a = new float[n];
        for (int i = 0; i < n; i++) {
            a[i] = (float) rnd.nextGaussian();
        }
        return a;
    }

    private static float rand1(Random rnd) {
        return (float) rnd.nextGaussian();
    }

    private static void assertClose(float[] expected, float[] actual, float tol, String label) {
        assertEquals(expected.length, actual.length, label + " length");
        float maxDiff = 0f;
        for (int i = 0; i < expected.length; i++) {
            maxDiff = Math.max(maxDiff, Math.abs(expected[i] - actual[i]));
        }
        assertTrue(maxDiff <= tol, label + " max diff " + maxDiff + " > tol " + tol);
    }
}
