package ai.enr.tests;

import ai.enr.inference.GatedDeltaNet;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Numerical verification of the gated delta rule. The recurrent (per-token) and
 * chunked (blocked) formulations are mathematically equivalent derivations of the
 * reference; agreement on arbitrary inputs is strong evidence both are correct.
 */
class GatedDeltaNetTest {

    @Test
    void handComputedSingleToken() {
        int L = 1, H = 1, Dk = 2, Dv = 2;
        float[] q = {1f, 0f};
        float[] k = {1f, 0f};
        float[] v = {2f, 3f};
        float[] g = {0f};
        float[] beta = {1f};
        var r = GatedDeltaNet.recurrent(q, k, v, g, beta, L, H, Dk, Dv, null, false);
        float qs = (float) (1.0 / Math.sqrt(2));
        assertEquals(2f * qs, r.out()[0], 1e-5f);
        assertEquals(3f * qs, r.out()[1], 1e-5f);
        // state = k outer delta = [[2,3],[0,0]]
        assertArrayEquals(new float[]{2f, 3f, 0f, 0f}, r.finalState(), 1e-5f);
    }

    @Test
    void recurrentEqualsChunkedAcrossShapeAndChunk() {
        int[] seqLens = {1, 2, 5, 17, 64, 100};
        int[] chunks = {16, 32, 64};
        int H = 3, Dk = 8, Dv = 8;
        Random rnd = new Random(7);
        for (int L : seqLens) {
            for (int chunk : chunks) {
                for (boolean l2 : new boolean[]{true, false}) {
                    float[] q = new float[L * H * Dk];
                    float[] k = new float[L * H * Dk];
                    float[] v = new float[L * H * Dv];
                    float[] g = new float[L * H];
                    float[] beta = new float[L * H];
                    fill(rnd, q);
                    fill(rnd, k);
                    fill(rnd, v);
                    for (int i = 0; i < L * H; i++) {
                        g[i] = (float) (-rnd.nextDouble() * 0.5);           // <= 0
                        beta[i] = (float) rnd.nextDouble();                 // (0,1)
                    }
                    float[] state0 = new float[H * Dk * Dv];
                    fill(rnd, state0);
                    var rec = GatedDeltaNet.recurrent(q, k, v, g, beta, L, H, Dk, Dv, state0.clone(), l2);
                    var chk = GatedDeltaNet.chunked(q, k, v, g, beta, L, H, Dk, Dv, chunk, state0.clone(), l2);
                    double maxOut = maxAbsDiff(rec.out(), chk.out());
                    double maxState = maxAbsDiff(rec.finalState(), chk.finalState());
                    double scaleOut = Math.max(1.0, maxAbsVal(rec.out()));
                    double relOut = maxOut / scaleOut;
                    String label = "L=" + L + " chunk=" + chunk + " l2=" + l2;
                    // Relative tolerance: values are computed in double, cast to float.
                    assertTrue(relOut < 1e-5, label + " out rel diff=" + relOut);
                    assertTrue(maxState < 1e-3, label + " state diff=" + maxState);
                }
            }
        }
    }

    private static void fill(Random rnd, float[] a) {
        for (int i = 0; i < a.length; i++) {
            a[i] = (float) rnd.nextGaussian();
        }
    }

    private static double maxAbsDiff(float[] a, float[] b) {
        double m = 0;
        for (int i = 0; i < a.length; i++) {
            m = Math.max(m, Math.abs((double) a[i] - b[i]));
        }
        return m;
    }

    private static double maxAbsVal(float[] a) {
        double m = 0;
        for (float x : a) {
            m = Math.max(m, Math.abs(x));
        }
        return m;
    }

    private static void assertArrayEquals(float[] expected, float[] actual, float tol) {
        assertEquals(expected.length, actual.length);
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], actual[i], tol, "index " + i);
        }
    }
}
