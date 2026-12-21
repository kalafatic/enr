package ai.enr.inference;

import java.util.Arrays;
import java.util.PriorityQueue;

/**
 * Reusable QSA (Query-Sparse Attention) k-pool indexer state and selection
 * math, matching llama.cpp {@code qwen4exp.cpp}'s lightning indexer and
 * {@code llama-memory-hybrid-idx.cpp}'s k-pool grouping:
 *
 * <ul>
 *   <li>Raw indexer keys are projected per token and buffered until
 *       {@code kpool = compress_ratio} consecutive tokens complete a block.</li>
 *   <li>A complete block's pooled key is the mean of its {@code kpool} raw
 *       keys, RMS-normalized with {@code indexer.k_norm} and rotated at the
 *       block's first-member position.</li>
 *   <li>The query is projected to {@code n_heads * index_dim}, RMS-normalized
 *       per head and rotated at the token position.</li>
 *   <li>A block is scored with the rectified lightning-indexer formula
 *       {@code sum_h max(dot(q_h, pooled_k), 0) / sqrt(index_dim)}.</li>
 *   <li>Attention keeps the top {@code indexer_top_k / kpool} complete blocks
 *       plus every cell of the incomplete tail block, in sequence order.</li>
 * </ul>
 *
 * <p>This class holds only per-layer indexer cache state and the selection
 * math; projections, attention and backend dispatch stay in the shared
 * executor. It has no model-family branching, engine or lifecycle logic.</p>
 */
public final class QsaIndexer {

    private QsaIndexer() {
    }

    /** Persistent per-layer indexer cache for one session/sequence. */
    public static final class Cache {
        private final int nHeads;
        private final int idxDim;
        private final int kpool;
        private final int budgetBlocks;
        private final float eps;
        private final int ropeDim;
        private final float ropeTheta;

        // Raw keys of the current incomplete block, [kpool][idxDim].
        private final float[] tailRaw;
        private int tailCount;
        private int tailStartPos;

        // Pooled keys of complete blocks, [blocks][idxDim], and their block start positions.
        private float[] pooled = new float[0];
        private int[] blockStart = new int[0];
        private int pooledCount;

        public Cache(int nHeads, int idxDim, int kpool, int topK, float eps,
                     int ropeDim, float ropeTheta) {
            if (nHeads <= 0 || idxDim <= 0) {
                throw new IllegalArgumentException("Invalid QSA indexer dimensions: heads="
                        + nHeads + " keyDim=" + idxDim);
            }
            if (kpool <= 0) {
                throw new IllegalArgumentException("Invalid QSA kpool: " + kpool);
            }
            if (topK <= 0 || topK % kpool != 0) {
                throw new IllegalArgumentException("QSA top_k (" + topK
                        + ") must be a positive multiple of kpool (" + kpool + ")");
            }
            this.nHeads = nHeads;
            this.idxDim = idxDim;
            this.kpool = kpool;
            this.budgetBlocks = topK / kpool;
            this.eps = eps;
            this.ropeDim = Math.min(Math.max(0, ropeDim), idxDim);
            this.ropeTheta = ropeTheta;
            this.tailRaw = new float[kpool * idxDim];
        }

        public int nHeads() {
            return nHeads;
        }

        public int indexerKeyLength() {
            return idxDim;
        }

        public int kpool() {
            return kpool;
        }

        public int budgetBlocks() {
            return budgetBlocks;
        }

        public int pooledBlockCount() {
            return pooledCount;
        }

        public int tailCount() {
            return tailCount;
        }

        public int blockStartPosition(int block) {
            return blockStart[block];
        }

        /** Returns a copy of a complete block's pooled key. */
        public float[] pooledKey(int block) {
            if (block < 0 || block >= pooledCount) {
                throw new IndexOutOfBoundsException("block " + block + " out of range [0,"
                        + pooledCount + ")");
            }
            return Arrays.copyOfRange(pooled, block * idxDim, (block + 1) * idxDim);
        }

        /** Clears all pooled blocks and the incomplete tail block. */
        public void reset() {
            pooledCount = 0;
            tailCount = 0;
            tailStartPos = 0;
        }

        /**
         * Appends one token's raw indexer key at sequence position {@code position}.
         * When the token completes a {@code kpool}-cell block, its mean is
         * RMS-normalized with {@code kNorm} and rotated at the block's first-member
         * position, then stored as a pooled key.
         */
        public void appendKey(float[] rawKey, int position, float[] kNorm) {
            if (rawKey == null || rawKey.length != idxDim) {
                throw new IllegalArgumentException("raw indexer key length "
                        + (rawKey == null ? -1 : rawKey.length) + " != " + idxDim);
            }
            if (kNorm == null || kNorm.length != idxDim) {
                throw new IllegalArgumentException("indexer k_norm length "
                        + (kNorm == null ? -1 : kNorm.length) + " != " + idxDim);
            }
            if (tailCount == 0) {
                tailStartPos = position;
            }
            System.arraycopy(rawKey, 0, tailRaw, tailCount * idxDim, idxDim);
            tailCount++;
            if (tailCount == kpool) {
                float[] pooledKey = new float[idxDim];
                for (int k = 0; k < kpool; k++) {
                    int off = k * idxDim;
                    for (int d = 0; d < idxDim; d++) {
                        pooledKey[d] += tailRaw[off + d];
                    }
                }
                float inv = 1.0f / kpool;
                for (int d = 0; d < idxDim; d++) {
                    pooledKey[d] *= inv;
                }
                HybridOps.rmsNorm(pooledKey, 0, idxDim, kNorm, 0, eps);
                if (ropeDim > 0) {
                    HybridOps.partialRopeHalf(pooledKey, 1, 1, idxDim, ropeDim, ropeTheta, tailStartPos);
                }
                ensurePooledCapacity(pooledCount + 1);
                System.arraycopy(pooledKey, 0, pooled, pooledCount * idxDim, idxDim);
                blockStart[pooledCount] = tailStartPos;
                pooledCount++;
                tailCount = 0;
            }
        }

        private void ensurePooledCapacity(int blocks) {
            if (blocks <= blockStart.length) {
                return;
            }
            int newCap = Math.max(16, blockStart.length);
            while (newCap < blocks) {
                newCap = newCap > (Integer.MAX_VALUE / 2) ? blocks : newCap * 2;
            }
            pooled = pooled == null ? new float[newCap * idxDim] : Arrays.copyOf(pooled, newCap * idxDim);
            blockStart = blockStart == null ? new int[newCap] : Arrays.copyOf(blockStart, newCap);
        }

        /**
         * Normalizes each query head with {@code qNorm} and applies partial RoPE
         * at the token position. Returns {@code [nHeads][idxDim]}.
         */
        public float[] query(float[] qRaw, float[] qNorm, int position) {
            if (qRaw == null || qRaw.length != nHeads * idxDim) {
                throw new IllegalArgumentException("indexer query length "
                        + (qRaw == null ? -1 : qRaw.length) + " != " + (nHeads * idxDim));
            }
            if (qNorm == null || qNorm.length != idxDim) {
                throw new IllegalArgumentException("indexer q_norm length "
                        + (qNorm == null ? -1 : qNorm.length) + " != " + idxDim);
            }
            float[] q = qRaw.clone();
            for (int h = 0; h < nHeads; h++) {
                HybridOps.rmsNorm(q, h * idxDim, idxDim, qNorm, 0, eps);
            }
            if (ropeDim > 0) {
                HybridOps.partialRopeHalf(q, 1, nHeads, idxDim, ropeDim, ropeTheta, position);
            }
            return q;
        }

        /** Scores every visible complete block with the rectified lightning indexer. */
        public float[] scores(float[] qRaw, float[] qNorm, int position) {
            float[] q = query(qRaw, qNorm, position);
            float[] out = new float[pooledCount];
            for (int b = 0; b < pooledCount; b++) {
                out[b] = lightningScore(q, 0, pooled, b * idxDim, nHeads, idxDim);
            }
            return out;
        }

        /**
         * Selects the KV cells visible to the current token: the top
         * {@code indexer_top_k / kpool} complete blocks plus the incomplete tail
         * cells, returned in ascending sequence order.
         */
        public int[] selectCells(float[] qRaw, float[] qNorm, int position) {
            int visible = pooledCount;
            int keepBlocks = Math.min(visible, budgetBlocks);
            int tailLen = tailCount;
            int[] selectedBlocks;
            if (visible <= budgetBlocks) {
                selectedBlocks = new int[visible];
                for (int b = 0; b < visible; b++) {
                    selectedBlocks[b] = b;
                }
            } else {
                float[] blockScores = scores(qRaw, qNorm, position);
                selectedBlocks = topBlocks(blockScores, budgetBlocks);
            }
            int nCells = keepBlocks * kpool + tailLen;
            int[] cells = new int[nCells];
            int w = 0;
            for (int i = 0; i < selectedBlocks.length; i++) {
                int b = selectedBlocks[i];
                int start = blockStart[b];
                for (int k = 0; k < kpool; k++) {
                    cells[w++] = start + k;
                }
            }
            if (tailLen > 0) {
                for (int t = 0; t < tailLen; t++) {
                    cells[w++] = tailStartPos + t;
                }
            }
            if (w != cells.length) {
                throw new IllegalStateException("QSA selection produced " + w
                        + " cells, expected " + cells.length);
            }
            return cells;
        }

        /**
         * Returns the indices of the top {@code count} blocks by score in
         * ascending block order. Ties at the boundary keep lower block indices.
         */
        private static int[] topBlocks(float[] score, int count) {
            // Min-heap whose root is the worst kept block: lower score is worse;
            // on equal score a higher block index is worse.
            PriorityQueue<Integer> heap = new PriorityQueue<>((a, b) -> {
                int c = Float.compare(score[a], score[b]);
                return c != 0 ? c : Integer.compare(b, a);
            });
            for (int b = 0; b < score.length; b++) {
                if (heap.size() < count) {
                    heap.add(b);
                } else {
                    int worst = heap.peek();
                    if (score[b] > score[worst]
                            || (score[b] == score[worst] && b < worst)) {
                        heap.poll();
                        heap.add(b);
                    }
                }
            }
            int[] out = new int[heap.size()];
            int n = 0;
            while (!heap.isEmpty()) {
                out[n++] = heap.poll();
            }
            Arrays.sort(out);
            return out;
        }
    }

    /**
     * Rectified lightning-indexer score for one query/key pair:
     * {@code sum_h max(dot(q_h, k), 0) / sqrt(idxDim)}.
     */
    public static float lightningScore(float[] q, int qOff, float[] k, int kOff,
                                       int nHeads, int idxDim) {
        double sum = 0.0;
        for (int h = 0; h < nHeads; h++) {
            int qBase = qOff + h * idxDim;
            double dot = 0.0;
            for (int d = 0; d < idxDim; d++) {
                dot += (double) q[qBase + d] * k[kOff + d];
            }
            if (dot > 0.0) {
                sum += dot;
            }
        }
        return (float) (sum / Math.sqrt(idxDim));
    }
}
