package ai.enr.inference;

import java.util.Arrays;
import java.util.Comparator;

/**
 * Qwen4 mixture-of-experts routing: softmax gating followed by top-k selection
 * with re-normalization, matching llama.cpp's softmax expert gating.
 */
public final class MoeRouting {

    private MoeRouting() {
    }

    public record Selection(int[] indices, float[] weights) {
    }

    /**
     * Computes {@code softmax(logits)} (numerically stable), selects the top
     * {@code k} experts, re-normalizes their probabilities to sum to 1 and scales
     * by {@code expertScale}. Returns the selected expert indices and weights in
     * descending probability order.
     */
    public static Selection topKSoftmax(float[] logits, int k, float expertScale) {
        return route(logits, null, k, 0, 0, true, expertScale);
    }

    /**
     * Shared softmax-gated MoE routing, matching llama.cpp's {@code build_moe_ffn}
     * for the softmax gating function used by DeepSeek V2/V3 and Qwen4:
     * <ol>
     *   <li>{@code probs = softmax(logits)}</li>
     *   <li>{@code selection = probs + expBias} (DeepSeek V3 score-correction bias;
     *       only affects which experts are selected, never the weights)</li>
     *   <li>optional expert-group masking (DeepSeek V3 group-limited routing)</li>
     *   <li>top-{@code k} selection on {@code selection}, weights from the
     *       <em>unbiased</em> {@code probs}</li>
     *   <li>optional re-normalisation ({@code sum} clamped to the smallest F16
     *       normal) and multiplicative scale</li>
     * </ol>
     *
     * @param expBias      per-expert selection bias, or {@code null}
     * @param nGroups      number of expert groups (1 or less disables grouping)
     * @param nGroupUsed   number of groups selected per token when grouping
     * @param normalize    whether to re-normalise the selected weights
     * @param expertScale  routing-weight scale (0 and 1 both mean "no scaling")
     */
    public static Selection route(float[] logits, float[] expBias, int k,
                                  int nGroups, int nGroupUsed, boolean normalize, float expertScale) {
        return routeInternal(logits, expBias, k, nGroups, nGroupUsed, normalize, expertScale, false);
    }

    /**
     * Sigmoid-gated MoE routing matching llama.cpp's
     * {@code LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID} (MiMo2, Nemotron-H):
     * {@code probs = sigmoid(logits)}, optional selection bias, top-k on the
     * biased probabilities, weights from the unbiased sigmoid probabilities,
     * optional normalisation and multiplicative scale.
     */
    public static Selection routeSigmoid(float[] logits, float[] expBias, int k,
                                         int nGroups, int nGroupUsed, boolean normalize,
                                         float expertScale) {
        return routeInternal(logits, expBias, k, nGroups, nGroupUsed, normalize, expertScale, true);
    }

    private static Selection routeInternal(float[] logits, float[] expBias, int k,
                                           int nGroups, int nGroupUsed, boolean normalize,
                                           float expertScale, boolean sigmoid) {
        int n = logits.length;
        if (k > n) {
            k = n;
        }
        double[] prob = new double[n];
        double[] selection = new double[n];
        if (sigmoid) {
            for (int i = 0; i < n; i++) {
                double z = logits[i];
                // Numerically stable sigmoid.
                if (z >= 0.0) {
                    double e = Math.exp(-z);
                    prob[i] = 1.0 / (1.0 + e);
                } else {
                    double e = Math.exp(z);
                    prob[i] = e / (1.0 + e);
                }
                selection[i] = prob[i] + (expBias != null && i < expBias.length ? expBias[i] : 0.0);
            }
        } else {
            double max = Double.NEGATIVE_INFINITY;
            for (float v : logits) {
                max = Math.max(max, v);
            }
            double softmaxSum = 0.0;
            for (int i = 0; i < n; i++) {
                prob[i] = Math.exp(logits[i] - max);
                softmaxSum += prob[i];
            }
            if (softmaxSum <= 0.0) {
                softmaxSum = 1.0;
            }
            for (int i = 0; i < n; i++) {
                prob[i] /= softmaxSum;
                selection[i] = prob[i] + (expBias != null && i < expBias.length ? expBias[i] : 0.0);
            }
        }

        // DeepSeek V3 group-limited routing: keep only the top groups, ranked by
        // the sum of their two best experts.
        if (nGroups > 1 && nGroupUsed > 0 && n % nGroups == 0) {
            int perGroup = n / nGroups;
            double[] groupScores = new double[nGroups];
            for (int g = 0; g < nGroups; g++) {
                double best = Double.NEGATIVE_INFINITY;
                double second = Double.NEGATIVE_INFINITY;
                for (int j = 0; j < perGroup; j++) {
                    double s = selection[g * perGroup + j];
                    if (s > best) {
                        second = best;
                        best = s;
                    } else if (s > second) {
                        second = s;
                    }
                }
                groupScores[g] = best + (second == Double.NEGATIVE_INFINITY ? 0.0 : second);
            }
            Integer[] groupOrder = new Integer[nGroups];
            for (int g = 0; g < nGroups; g++) {
                groupOrder[g] = g;
            }
            Arrays.sort(groupOrder, Comparator.comparingDouble((Integer g) -> groupScores[g]).reversed());
            boolean[] keep = new boolean[nGroups];
            for (int i = 0; i < Math.min(nGroupUsed, nGroups); i++) {
                keep[groupOrder[i]] = true;
            }
            for (int g = 0; g < nGroups; g++) {
                if (!keep[g]) {
                    for (int j = 0; j < perGroup; j++) {
                        selection[g * perGroup + j] = Double.NEGATIVE_INFINITY;
                    }
                }
            }
        }

        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            order[i] = i;
        }
        Arrays.sort(order, Comparator.comparingDouble((Integer i) -> selection[i]).reversed());
        int[] indices = new int[k];
        float[] weights = new float[k];
        double selSum = 0.0;
        for (int i = 0; i < k; i++) {
            indices[i] = order[i];
            selSum += prob[order[i]];
        }
        if (normalize) {
            if (selSum < 6.103515625e-5) {
                selSum = 6.103515625e-5;
            }
        } else {
            selSum = 1.0;
        }
        float scale = (expertScale != 0.0f && expertScale != 1.0f) ? expertScale : 1.0f;
        for (int i = 0; i < k; i++) {
            weights[i] = (float) (prob[order[i]] / selSum * scale);
        }
        return new Selection(indices, weights);
    }
}
