package ai.enr.inference.sample;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/**
 * Sampling pipeline replicating the verified EVO reference semantics:
 * repeat/frequency/presence penalties, temperature scaling, softmax,
 * top-K, top-P (nucleus), categorical draw. Deterministic with a seed.
 */
public final class Sampler {

    private final SamplingConfig config;
    private final Random rng;

    // Per-request scratch, reused across the tokens of one generation (the
    // engine builds one Sampler per request). At MIMO's 248K-token vocabulary
    // each of these is ~1 MB, so allocating them per token caused most of the
    // sampler's GC and copy cost.
    private float[] logitsBuf;
    private float[] probsBuf;
    private float[] sortedBuf;
    private int[] countsBuf;

    public Sampler(SamplingConfig config) {
        this.config = config;
        this.rng = config.seed() != null ? new Random(config.seed()) : new Random();
    }

    public int sample(float[] rawLogits, List<Integer> tokenHistory) {
        int vocabSize = rawLogits.length;
        float repeatPenalty = config.repeatPenalty();
        float freqPenalty = config.frequencyPenalty();
        float presPenalty = config.presencePenalty();
        boolean penaltiesActive = repeatPenalty > 1.0f
                || freqPenalty != 0.0f || presPenalty != 0.0f;

        // Greedy with inactive penalties mutates nothing: argmax straight on
        // the caller's array, no vocab-sized copy, count buffer or scan.
        if (config.greedy() && !penaltiesActive) {
            int argmax = 0;
            float maxVal = rawLogits[0];
            for (int i = 1; i < vocabSize; i++) {
                if (rawLogits[i] > maxVal) {
                    maxVal = rawLogits[i];
                    argmax = i;
                }
            }
            return argmax;
        }

        float[] logits = ensure(logitsBuf, vocabSize);
        logitsBuf = logits;
        System.arraycopy(rawLogits, 0, logits, 0, vocabSize);

        // With inactive penalties this whole block is a numerical no-op
        // (counts are multiplied by 0 and nothing else reads them), so it is
        // skipped entirely rather than allocating and scanning the vocabulary.
        if (!tokenHistory.isEmpty() && penaltiesActive) {
            int[] counts = ensureCounts(vocabSize);
            for (int token : tokenHistory) {
                if (token >= 0 && token < vocabSize) {
                    counts[token]++;
                }
            }
            for (int i = 0; i < vocabSize; i++) {
                if (counts[i] > 0) {
                    if (repeatPenalty > 1.0f) {
                        if (logits[i] < 0) {
                            logits[i] *= repeatPenalty;
                        } else {
                            logits[i] /= repeatPenalty;
                        }
                    }
                    logits[i] -= counts[i] * freqPenalty + presPenalty;
                }
            }
        }

        if (config.greedy()) {
            int argmax = 0;
            float maxVal = logits[0];
            for (int i = 1; i < vocabSize; i++) {
                if (logits[i] > maxVal) {
                    maxVal = logits[i];
                    argmax = i;
                }
            }
            return argmax;
        }

        float temperature = config.temperature();
        float maxLogit = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < vocabSize; i++) {
            logits[i] /= temperature;
            if (logits[i] > maxLogit) {
                maxLogit = logits[i];
            }
        }

        float[] probs = ensure(probsBuf, vocabSize);
        probsBuf = probs;
        float sumExp = 0f;
        for (int i = 0; i < vocabSize; i++) {
            probs[i] = (float) Math.exp(logits[i] - maxLogit);
            sumExp += probs[i];
        }
        for (int i = 0; i < vocabSize; i++) {
            probs[i] /= sumExp;
        }

        int topK = config.topK();
        if (topK > 0 && topK < vocabSize) {
            float[] sorted = ensure(sortedBuf, vocabSize);
            sortedBuf = sorted;
            System.arraycopy(probs, 0, sorted, 0, vocabSize);
            Arrays.sort(sorted, 0, vocabSize);
            float cutoff = sorted[vocabSize - topK];
            float newSum = 0f;
            for (int i = 0; i < vocabSize; i++) {
                if (probs[i] < cutoff) {
                    probs[i] = 0f;
                } else {
                    newSum += probs[i];
                }
            }
            if (newSum > 0f) {
                for (int i = 0; i < vocabSize; i++) {
                    probs[i] /= newSum;
                }
            }
        }

        float topP = config.topP();
        if (topP < 1.0f && topP > 0.0f) {
            Integer[] indices = new Integer[vocabSize];
            for (int i = 0; i < vocabSize; i++) {
                indices[i] = i;
            }
            Arrays.sort(indices, (a, b) -> Float.compare(probs[b], probs[a]));
            float cumulative = 0f;
            boolean cutoffReached = false;
            float newSum = 0f;
            for (int idx : indices) {
                if (cutoffReached) {
                    probs[idx] = 0f;
                } else {
                    cumulative += probs[idx];
                    newSum += probs[idx];
                    if (cumulative >= topP) {
                        cutoffReached = true;
                    }
                }
            }
            if (newSum > 0f) {
                for (int i = 0; i < vocabSize; i++) {
                    probs[i] /= newSum;
                }
            }
        }

        float r = rng.nextFloat();
        float accum = 0f;
        for (int i = 0; i < vocabSize; i++) {
            accum += probs[i];
            if (r <= accum) {
                return i;
            }
        }
        return vocabSize - 1;
    }

    public static List<Integer> copyHistory(List<Integer> history) {
        return new ArrayList<>(history);
    }

    /** Reusable {@code float[n]} scratch (grown monotonically, never shrunk). */
    private static float[] ensure(float[] buf, int n) {
        return (buf != null && buf.length >= n) ? buf : new float[n];
    }

    /**
     * Reusable {@code int[n]} occurrence counter, zeroed over {@code [0,n)} —
     * every caller observes a fresh count array, exactly like the previous
     * per-call allocation.
     */
    private int[] ensureCounts(int n) {
        int[] counts = countsBuf;
        if (counts == null || counts.length < n) {
            counts = new int[n];
            countsBuf = counts;
        }
        Arrays.fill(counts, 0, n, 0);
        return counts;
    }
}
