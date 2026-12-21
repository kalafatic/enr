package ai.enr.inference;

import org.junit.jupiter.api.Test;

import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Independent numerical verification of the shared QSA k-pool indexer:
 * raw-key buffering and block pooling, RMSNorm + partial RoPE at the block
 * first-member position, query norm/RoPE, rectified lightning scores, and
 * sparse cell selection including the budget boundary beyond top-k.
 */
class QsaIndexerTest {

    @Test
    void pooledKeysMatchIndependentMeanNormRopeReference() {
        int heads = 2, idxDim = 8, kpool = 4, ropeDim = 4, topK = 16;
        float eps = 1e-6f, theta = 10000f;
        Random rnd = new Random(7);
        float[] kNorm = rand(rnd, idxDim);
        QsaIndexer.Cache cache = new QsaIndexer.Cache(heads, idxDim, kpool, topK, eps, ropeDim, theta);

        float[][] raw = new float[8][];
        for (int t = 0; t < kpool - 1; t++) {
            raw[t] = rand(rnd, idxDim);
            cache.appendKey(raw[t], t, kNorm);
        }
        assertEquals(0, cache.pooledBlockCount());
        assertEquals(kpool - 1, cache.tailCount());

        // Completing the first block at position kpool-1.
        raw[kpool - 1] = rand(rnd, idxDim);
        cache.appendKey(raw[kpool - 1], kpool - 1, kNorm);
        assertEquals(1, cache.pooledBlockCount());
        assertEquals(0, cache.tailCount());
        float[] ref0 = pooledRef(raw, 0, kpool, idxDim, eps, kNorm, ropeDim, theta, 0);
        assertClose(ref0, cache.pooledKey(0), 2e-5f, "pooled block 0");

        // Second block rotates at its own first-member position (kpool).
        for (int t = kpool; t < 2 * kpool; t++) {
            raw[t] = rand(rnd, idxDim);
            cache.appendKey(raw[t], t, kNorm);
        }
        assertEquals(2, cache.pooledBlockCount());
        float[] ref1 = pooledRef(raw, kpool, kpool, idxDim, eps, kNorm, ropeDim, theta, kpool);
        assertClose(ref1, cache.pooledKey(1), 2e-5f, "pooled block 1");
        assertEquals(kpool, cache.blockStartPosition(1));

        cache.reset();
        assertEquals(0, cache.pooledBlockCount());
        assertEquals(0, cache.tailCount());
    }

    @Test
    void queryNormAndRopeMatchReference() {
        int heads = 2, idxDim = 8, ropeDim = 4;
        float eps = 1e-6f, theta = 1e7f;
        Random rnd = new Random(11);
        float[] qRaw = rand(rnd, heads * idxDim);
        float[] qNorm = rand(rnd, idxDim);
        int pos = 9;
        QsaIndexer.Cache cache = new QsaIndexer.Cache(heads, idxDim, 4, 16, eps, ropeDim, theta);

        float[] got = cache.query(qRaw, qNorm, pos);
        float[] ref = qRaw.clone();
        for (int h = 0; h < heads; h++) {
            rmsNormRef(ref, h * idxDim, idxDim, qNorm, eps);
        }
        ropeRef(ref, 1, heads, idxDim, ropeDim, theta, pos);
        assertClose(ref, got, 2e-5f, "indexer query");
    }

    @Test
    void lightningScoreMatchesRectifiedHeadSum() {
        int heads = 3, idxDim = 8;
        Random rnd = new Random(13);
        float[] q = rand(rnd, heads * idxDim);
        float[] k = rand(rnd, idxDim);
        float expected = 0f;
        for (int h = 0; h < heads; h++) {
            float dot = 0f;
            for (int d = 0; d < idxDim; d++) {
                dot += q[h * idxDim + d] * k[d];
            }
            expected += Math.max(dot, 0f);
        }
        expected /= (float) Math.sqrt(idxDim);
        float got = QsaIndexer.lightningScore(q, 0, k, 0, heads, idxDim);
        assertEquals(expected, got, 1e-5f, "lightning score");

        // All-negative head dots are rectified to zero.
        float[] posQ = new float[heads * idxDim];
        Arrays.fill(posQ, 1f);
        float[] negK = new float[idxDim];
        Arrays.fill(negK, -1f);
        assertEquals(0f, QsaIndexer.lightningScore(posQ, 0, negK, 0, heads, idxDim), 0f);
    }

    @Test
    void selectionKeepsAllCellsAndTailWhileVisibleBlocksFitBudget() {
        int heads = 1, idxDim = 4, kpool = 4, topK = 16; // budget 4 blocks
        Random rnd = new Random(17);
        float eps = 1e-6f, theta = 10000f;
        float[] kNorm = rand(rnd, idxDim), qNorm = rand(rnd, idxDim);
        QsaIndexer.Cache cache = new QsaIndexer.Cache(heads, idxDim, kpool, topK, eps, 4, theta);
        int tokens = 7; // 1 complete block + 3 tail cells
        for (int t = 0; t < tokens; t++) {
            cache.appendKey(rand(rnd, idxDim), t, kNorm);
        }
        float[] qRaw = rand(rnd, heads * idxDim);
        int[] cells = cache.selectCells(qRaw, qNorm, tokens - 1);
        assertArrayEquals(new int[]{0, 1, 2, 3, 4, 5, 6}, cells);
    }

    @Test
    void selectionBeyondTopKKeepsTopBudgetBlocksAndTail() {
        int heads = 1, idxDim = 2, kpool = 4, topK = 2048; // budget = 512 blocks
        int blocks = 515; // 2060 tokens > top_k
        Random rnd = new Random(19);
        float eps = 1e-6f, theta = 10000f;
        float[] kNorm = {1.0f, 1.0f};
        float[] qNorm = {1.0f, 1.0f};
        QsaIndexer.Cache cache = new QsaIndexer.Cache(heads, idxDim, kpool, topK, eps, 2, theta);

        float[][] raw = new float[blocks * kpool][];
        for (int t = 0; t < blocks * kpool; t++) {
            raw[t] = rand(rnd, idxDim);
            cache.appendKey(raw[t], t, kNorm);
        }
        assertEquals(blocks, cache.pooledBlockCount());
        float[] qRaw = {3.0f, -1.5f};
        float[] q = cache.query(qRaw, qNorm, blocks * kpool - 1);
        float[] refScores = new float[blocks];
        for (int b = 0; b < blocks; b++) {
            float[] key = pooledRef(raw, b * kpool, kpool, idxDim, eps, kNorm, 2, theta, b * kpool);
            refScores[b] = referenceScore(q, key, idxDim);
        }
        // Independent top-512 selection, ties broken by lower block index.
        Integer[] order = new Integer[blocks];
        for (int b = 0; b < blocks; b++) {
            order[b] = b;
        }
        Arrays.sort(order, (a, b) -> {
            int c = Float.compare(refScores[b], refScores[a]);
            return c != 0 ? c : Integer.compare(a, b);
        });
        boolean[] keep = new boolean[blocks];
        for (int i = 0; i < 512; i++) {
            keep[order[i]] = true;
        }
        int[] expected = new int[512 * kpool];
        int w = 0;
        for (int b = 0; b < blocks; b++) {
            if (keep[b]) {
                for (int k = 0; k < kpool; k++) {
                    expected[w++] = b * kpool + k;
                }
            }
        }
        int[] got = cache.selectCells(qRaw, qNorm, blocks * kpool - 1);
        assertArrayEquals(expected, got, "top-budget cells over " + blocks + " blocks");

        // Append two tail tokens of the next incomplete block: tail cells are always kept.
        for (int t = 0; t < 2; t++) {
            int pos = blocks * kpool + t;
            cache.appendKey(rand(rnd, idxDim), pos, kNorm);
        }
        int tailPos = blocks * kpool + 1;
        float[] qRawTail = {2.0f, 1.5f};
        float[] qTail = cache.query(qRawTail, qNorm, tailPos);
        float[] tailScores = new float[blocks];
        for (int b = 0; b < blocks; b++) {
            float[] key = pooledRef(raw, b * kpool, kpool, idxDim, eps, kNorm, 2, theta, b * kpool);
            tailScores[b] = referenceScore(qTail, key, idxDim);
        }
        Arrays.sort(order, (a, b) -> {
            int c = Float.compare(tailScores[b], tailScores[a]);
            return c != 0 ? c : Integer.compare(a, b);
        });
        keep = new boolean[blocks];
        for (int i = 0; i < 512; i++) {
            keep[order[i]] = true;
        }
        int[] expectedTail = new int[512 * kpool + 2];
        w = 0;
        for (int b = 0; b < blocks; b++) {
            if (keep[b]) {
                for (int k = 0; k < kpool; k++) {
                    expectedTail[w++] = b * kpool + k;
                }
            }
        }
        expectedTail[w++] = blocks * kpool;
        expectedTail[w] = blocks * kpool + 1;
        int[] withTail = cache.selectCells(qRawTail, qNorm, tailPos);
        assertArrayEquals(expectedTail, withTail, "top-budget cells plus incomplete tail");
    }

    // ---- independent references ----

    private static float[] pooledRef(float[][] raw, int start, int kpool, int idxDim, float eps,
                                     float[] norm, int ropeDim, float theta, int blockPos) {
        float[] pooled = new float[idxDim];
        for (int k = 0; k < kpool; k++) {
            for (int d = 0; d < idxDim; d++) {
                pooled[d] += raw[start + k][d];
            }
        }
        for (int d = 0; d < idxDim; d++) {
            pooled[d] /= kpool;
        }
        rmsNormRef(pooled, 0, idxDim, norm, eps);
        ropeRef(pooled, 1, 1, idxDim, ropeDim, theta, blockPos);
        return pooled;
    }

    private static float referenceScore(float[] q, float[] k, int idxDim) {
        int heads = q.length / idxDim;
        float sum = 0f;
        for (int h = 0; h < heads; h++) {
            float dot = 0f;
            for (int d = 0; d < idxDim; d++) {
                dot += q[h * idxDim + d] * k[d];
            }
            if (dot > 0f) {
                sum += dot;
            }
        }
        return sum / (float) Math.sqrt(idxDim);
    }

    private static void rmsNormRef(float[] x, int off, int dim, float[] w, float eps) {
        double ss = 0;
        for (int i = 0; i < dim; i++) {
            double v = x[off + i];
            ss += v * v;
        }
        double r = 1.0 / Math.sqrt(ss / dim + eps);
        for (int i = 0; i < dim; i++) {
            x[off + i] = (float) (x[off + i] * r * w[i]);
        }
    }

    private static void ropeRef(float[] t, int seq, int heads, int headDim, int rotDim,
                                float theta, int startPos) {
        int half = rotDim / 2;
        for (int s = 0; s < seq; s++) {
            int pos = startPos + s;
            for (int h = 0; h < heads; h++) {
                int base = (s * heads + h) * headDim;
                for (int i = 0; i < half; i++) {
                    double ang = (double) pos / Math.pow(theta, (2.0 * i) / rotDim);
                    float c = (float) Math.cos(ang);
                    float sn = (float) Math.sin(ang);
                    float a = t[base + i];
                    float b = t[base + i + half];
                    t[base + i] = a * c - b * sn;
                    t[base + i + half] = a * sn + b * c;
                }
            }
        }
    }

    private static float[] rand(Random rnd, int n) {
        float[] a = new float[n];
        for (int i = 0; i < n; i++) {
            a[i] = (float) rnd.nextGaussian();
        }
        return a;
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
