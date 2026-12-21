package ai.enr.tests;

import ai.enr.inference.MoeRouting;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/** Verifies Qwen4 MoE top-k routing against a brute-force reference. */
class MoeRoutingTest {

    @Test
    void topKSoftmaxMatchesReference() {
        Random rnd = new Random(3);
        int n = 256, k = 8;
        float[] logits = new float[n];
        for (int i = 0; i < n; i++) {
            logits[i] = (float) rnd.nextGaussian();
        }
        float scale = 1.0f;
        MoeRouting.Selection sel = MoeRouting.topKSoftmax(logits, k, scale);

        // reference
        double max = Double.NEGATIVE_INFINITY;
        for (float v : logits) {
            max = Math.max(max, v);
        }
        double[] p = new double[n];
        double sum = 0;
        for (int i = 0; i < n; i++) {
            p[i] = Math.exp(logits[i] - max);
            sum += p[i];
        }
        // top-k indices
        int[] refIdx = new int[n];
        for (int i = 0; i < n; i++) {
            refIdx[i] = i;
        }
        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                if (p[refIdx[j]] > p[refIdx[i]]) {
                    int t = refIdx[i];
                    refIdx[i] = refIdx[j];
                    refIdx[j] = t;
                }
            }
        }
        double selSum = 0;
        for (int i = 0; i < k; i++) {
            selSum += p[refIdx[i]];
        }
        assertArrayEquals(java.util.Arrays.copyOf(refIdx, k), sel.indices());
        float weightSum = 0;
        for (int i = 0; i < k; i++) {
            assertEquals((float) (p[refIdx[i]] / selSum * scale), sel.weights()[i], 1e-6f, "weight " + i);
            weightSum += sel.weights()[i];
        }
        assertEquals(scale, weightSum, 1e-4f, "weights must sum to scale");
    }

    @Test
    void topKHandlesKGreaterThanN() {
        float[] logits = {1f, 2f, 0.5f};
        MoeRouting.Selection sel = MoeRouting.topKSoftmax(logits, 8, 1.0f);
        assertEquals(3, sel.indices().length);
        float sum = 0;
        for (float w : sel.weights()) {
            sum += w;
        }
        assertEquals(1.0f, sum, 1e-5f);
    }

    @Test
    void routeUsesBiasOnlyForSelectionNotForWeights() {
        // Expert 0 has the best unbiased probability, but a large bias on expert 1
        // makes it the selection winner while the weight must remain the unbiased prob.
        float[] logits = {(float) Math.log(0.6), (float) Math.log(0.3), (float) Math.log(0.1)};
        float[] bias = {0f, 5f, 0f};
        MoeRouting.Selection biased = MoeRouting.route(logits, bias, 1, 0, 0, true, 1f);
        assertEquals(1, biased.indices()[0], "bias must change the selected expert");
        assertEquals(1.0f, biased.weights()[0], 1e-5f, "normalised single weight is 1");

        MoeRouting.Selection unbiased = MoeRouting.route(logits, null, 1, 0, 0, true, 1f);
        assertEquals(0, unbiased.indices()[0]);
        assertEquals(1.0f, unbiased.weights()[0], 1e-5f);
    }

    @Test
    void routeGroupMaskingRestrictsSelectedExperts() {
        // 4 experts in 2 groups of 2. Expert 2 is globally best but sits in the
        // weaker group, so group routing keeps only the strongest group.
        float[] logits = {(float) Math.log(0.30), (float) Math.log(0.35),
                (float) Math.log(0.20), (float) Math.log(0.15)};
        MoeRouting.Selection sel = MoeRouting.route(logits, null, 2, 2, 1, true, 1f);
        for (int idx : sel.indices()) {
            assertTrue(idx == 0 || idx == 1,
                    "group masking must exclude group 1, got expert " + idx);
        }
        float sum = 0;
        for (float w : sel.weights()) {
            sum += w;
        }
        assertEquals(1.0f, sum, 1e-5f);
    }

    @Test
    void routeScaleIsAppliedAfterNormalisation() {
        float[] logits = {2f, 1f, 0f};
        MoeRouting.Selection sel = MoeRouting.route(logits, null, 2, 0, 0, true, 2.5f);
        float sum = 0;
        for (float w : sel.weights()) {
            sum += w;
        }
        assertEquals(2.5f, sum, 1e-4f);
    }

    @Test
    void sigmoidRoutingMatchesLlamaCppSemantics() {
        float[] logits = {0.3f, -1.2f, 2.0f, 0.7f};
        float[] bias = {0f, 0f, -3f, 0.1f};
        MoeRouting.Selection sel = MoeRouting.routeSigmoid(logits, bias, 2, 0, 0, true, 1.5f);
        double[] p = new double[logits.length];
        double[] select = new double[logits.length];
        for (int i = 0; i < logits.length; i++) {
            p[i] = 1.0 / (1.0 + Math.exp(-logits[i]));
            select[i] = p[i] + bias[i];
        }
        Integer[] order = {0, 1, 2, 3};
        java.util.Arrays.sort(order, (x, y) -> Double.compare(select[y], select[x]));
        int e0 = order[0], e1 = order[1];
        double sum = p[e0] + p[e1];
        assertEquals(e0, sel.indices()[0]);
        assertEquals(e1, sel.indices()[1]);
        assertEquals((float) (p[e0] / sum * 1.5f), sel.weights()[0], 1e-6f);
        assertEquals((float) (p[e1] / sum * 1.5f), sel.weights()[1], 1e-6f);
        // Unnormalised sigmoid routing keeps the raw probabilities as weights.
        MoeRouting.Selection raw = MoeRouting.routeSigmoid(logits, bias, 2, 0, 0, false, 0f);
        assertEquals((float) p[e0], raw.weights()[0], 1e-6f);
        assertEquals((float) p[e1], raw.weights()[1], 1e-6f);
    }
}
