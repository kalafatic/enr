package ai.enr.inference.sample;

import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Pins the optimised {@link Sampler} (reused vocab-sized scratch buffers, fast
 * argmax path when penalties are inactive, skipped no-op penalty scan) to the
 * original per-allocation implementation it replaced. The reference method
 * below is a verbatim copy of the previous algorithm; every configuration
 * family must produce byte-identical token sequences, including across repeated
 * calls that exercise buffer reuse.
 */
class SamplerSemanticsTest {

    /** Verbatim copy of the pre-optimisation sampling algorithm. */
    private static int referenceSample(SamplingConfig config, Random rng,
                                       float[] rawLogits, List<Integer> tokenHistory) {
        int vocabSize = rawLogits.length;
        float[] logits = rawLogits.clone();

        float repeatPenalty = config.repeatPenalty();
        float freqPenalty = config.frequencyPenalty();
        float presPenalty = config.presencePenalty();

        if (!tokenHistory.isEmpty()) {
            int[] counts = new int[vocabSize];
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

        float[] probs = new float[vocabSize];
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
            float[] sorted = probs.clone();
            java.util.Arrays.sort(sorted);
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
            java.util.Arrays.sort(indices, (a, b) -> Float.compare(probs[b], probs[a]));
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

    private static float[] logits(int vocab, long seed) {
        Random rnd = new Random(seed);
        float[] v = new float[vocab];
        for (int i = 0; i < vocab; i++) {
            v[i] = rnd.nextFloat() * 20f - 10f;
        }
        // Deliberate exact ties: tie-breaking order must not change.
        v[0] = v[1] = v[2];
        return v;
    }

    private static void assertMatchesReference(SamplingConfig config, int vocab, int steps) {
        Sampler optimised = new Sampler(config);
        Random refRng = config.seed() != null ? new Random(config.seed()) : new Random();
        List<Integer> history = new ArrayList<>();
        for (int step = 0; step < steps; step++) {
            float[] raw = logits(vocab, 1000L + step);
            int expected = referenceSample(config, refRng, raw, new ArrayList<>(history));
            int actual = optimised.sample(raw, history);
            assertEquals(expected, actual,
                    "config=" + config + " step=" + step + " vocab=" + vocab);
            history.add(actual);
        }
    }

    @Test
    void greedyWithActivePenaltiesMatchesReference() {
        // Benchmark default family: temperature 0, repeat penalty active.
        assertMatchesReference(new SamplingConfig(0.0f, 0.9f, 40, 1.1f, 0.0f, 0.0f, 42L),
                4096, 24);
        assertMatchesReference(new SamplingConfig(0.0f, 0.9f, 40, 1.1f, 0.5f, 0.25f, 7L),
                1000, 16);
    }

    @Test
    void greedyWithInactivePenaltiesMatchesReference() {
        // The fast argmax path: penalties are a numerical no-op and must give
        // exactly the reference tokens (including tie handling).
        assertMatchesReference(new SamplingConfig(0.0f, 0.9f, 40, 1.0f, 0.0f, 0.0f, 42L),
                4096, 24);
        assertMatchesReference(new SamplingConfig(0.0f, 1.0f, 0, 1.0f, 0.0f, 0.0f, null),
                512, 8);
    }

    @Test
    void stochasticTopKTopPMatchesReference() {
        assertMatchesReference(new SamplingConfig(0.8f, 0.9f, 40, 1.1f, 0.0f, 0.0f, 42L),
                4096, 16);
        assertMatchesReference(new SamplingConfig(0.7f, 0.95f, 0, 1.0f, 0.0f, 0.0f, 99L),
                2048, 12);
    }

    @Test
    void bufferGrowthAcrossVocabSizesStaysCorrect() {
        // One instance seeing a larger vocabulary must reallocate its scratch
        // without leaking state from the smaller run.
        SamplingConfig cfg = new SamplingConfig(0.0f, 0.9f, 40, 1.1f, 0.0f, 0.0f, 5L);
        Sampler optimised = new Sampler(cfg);
        Random refRng = new Random(5L);
        float[] small = logits(777, 31L);
        for (int i = 0; i < 4; i++) {
            int expected = referenceSample(cfg, refRng, small, new ArrayList<>(List.of(1, 2)));
            assertEquals(expected, optimised.sample(small, List.of(1, 2)));
        }
        float[] large = logits(6000, 32L);
        for (int i = 0; i < 4; i++) {
            int expected = referenceSample(cfg, refRng, large, new ArrayList<>(List.of(1, 2)));
            assertEquals(expected, optimised.sample(large, List.of(1, 2)));
        }
    }
}
