package ai.enr.runtime;

import ai.enr.compute.ComputeBackend;
import ai.enr.compute.cuda.CudaBackend;
import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.Transformer;
import ai.enr.inference.TransformerConfig;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.WeakHashMap;
import java.util.concurrent.locks.ReentrantLock;

/**
 * GPU-resident transformer: executes the complete quantized forward pass with
 * weights, activations and the KV cache resident on the device. Intermediate
 * tensors (hidden states, projections, attention output, FFN activations) never
 * round-trip through the Java heap; only the embedding row is uploaded and the
 * final logits are downloaded.
 *
 * <p>This is an evolutionary acceleration of {@link Transformer}: it subclasses
 * it, reuses its configuration and weight registry, and delegates to the
 * inherited per-operation path whenever the model is incompatible with the
 * device kernels (F32 weights, non-RoPE positioning, untied embeddings, attention
 * biases, or non-Q4_K/Q6_K quantisation).</p>
 */
public final class GpuTransformer extends Transformer {

    private static final int BLOCK = 256;

    private final CudaBackend cuda;
    private final boolean fused;
    private final String fallbackReason;
    private final int numBlocks;
    private final int dModel;
    private final int heads;
    private final int kvHeads;
    private final int headDim;
    private final int kvDim;
    private final int dff;
    private final int vocab;
    private final int ropeDim;
    private final float attentionScale;

    // Read-only device weight metadata (uploaded once, lazily).
    private volatile long[] qPtr;
    private volatile int[] qType;
    private volatile long[] normPtr;
    private volatile QuantizedWeight embWeight;
    private volatile boolean prepared;

    private final long scratchFloats;
    private final long logitsOffsetFloats;
    private final long qxOffsetFloats;
    private final long sxOffsetFloats;
    private final long offOffsetFloats;

    /**
     * Session-owned device state. Weakly keyed AND explicitly released through
     * {@link #releaseSession(KVCache)}; the explicit release is the primary path
     * (SessionManager removal / model unload), the weak map is a safety net for
     * sessions that are abandoned without removal.
     */
    private final Map<KVCache, FusedSession> sessions =
            Collections.synchronizedMap(new WeakHashMap<>());
    /** Serializes all device work on this model's CUDA context. */
    private final ReentrantLock gpuLock = new ReentrantLock();
    private final boolean useDp4aGate = Boolean.parseBoolean(
            System.getProperty("enr.dp4a.gate", System.getenv().getOrDefault("ENR_DP4A_GATE", "false")));
    private final boolean useDp4aAdd = Boolean.parseBoolean(
            System.getProperty("enr.dp4a.add", System.getenv().getOrDefault("ENR_DP4A_ADD", "false")));

    public GpuTransformer(TransformerConfig config, ModelWeights weights, ComputeBackend backend) {
        super(config, weights, backend);
        this.fallbackReason = computeFallbackReason(config, weights, backend);
        this.fused = fallbackReason == null;
        this.cuda = fused ? (CudaBackend) backend : null;
        this.numBlocks = config.numBlocks();
        this.dModel = config.dModel();
        this.heads = config.numHeads();
        this.kvHeads = config.numKvHeads();
        this.headDim = config.headDim();
        this.kvDim = kvHeads * headDim;
        this.dff = config.dff();
        this.vocab = config.vocabSize();
        this.ropeDim = config.ropeDim();
        this.attentionScale = 1.0f / (float) Math.sqrt(config.headDim());
        this.logitsOffsetFloats = 4L * dModel + 2L * kvDim + 3L * dff;
        long maxDim = Math.max(dModel, dff);
        long qxFloats = (maxDim + 3L) / 4L;
        long sxFloats = (maxDim + 3L) / 4L;
        this.qxOffsetFloats = logitsOffsetFloats + vocab;
        this.sxOffsetFloats = qxOffsetFloats + qxFloats;
        this.offOffsetFloats = sxOffsetFloats + sxFloats;
        this.scratchFloats = offOffsetFloats + sxFloats;
    }

    /** Whether this instance actually uses the fused GPU path. */
    public boolean fused() {
        return fused;
    }

    /** Human-readable reason the fused path is inactive, or {@code null} when fused. */
    public String fallbackReason() {
        return fallbackReason;
    }

    @Override
    public float[] forward(int[] ids, KVCache kvCache) {
        if (!fused) {
            return super.forward(ids, kvCache);
        }
        gpuLock.lock();
        try {
            cuda.ensureFusedReady(); // re-establish the CUDA context on this (virtual) thread
            prepare();
            FusedSession session = sessions.computeIfAbsent(kvCache, k -> newSession());
            int needed = session.pos + ids.length;
            if (needed > session.capacity) {
                grow(session, needed);
            }
            if (ids.length == 1) {
                int token = ids[0];
                if (token < 0 || token >= vocab) {
                    token = 1;
                }
                decodeOne(session, token, session.pos);
                session.pos++;
            } else {
                // Batched prompt prefill path (added below); kept behind the same
                // session/device lock so concurrent requests cannot race the context.
                prefill(session, ids);
            }
            return cuda.downloadFloats(session.scratch + logitsOffsetFloats * 4L, vocab);
        } finally {
            gpuLock.unlock();
        }
    }

    /**
     * Prompt prefill. For supported shapes the prompt is processed in token
     * chunks using the token-tiled Q4_K/Q6_K batch kernels, a tiled causal
     * attention prefill kernel, device-resident activations and a single device
     * synchronization at the end. Unsupported shapes fall back explicitly to the
     * verified token-by-token decode loop.
     */
    private void prefill(FusedSession session, int[] ids) {
        if (!supportsBatchedPrefill()) {
            prefillTokenByToken(session, ids);
            return;
        }
        prefillBatched(session, ids);
    }

    private boolean supportsBatchedPrefill() {
        return headDim <= 128 && headDim % 32 == 0 && dModel % 256 == 0
                && dff % 256 == 0 && kvDim % 256 == 0;
    }

    private void prefillTokenByToken(FusedSession session, int[] ids) {
        for (int token : ids) {
            int t = token < 0 || token >= vocab ? 1 : token;
            decodeOne(session, t, session.pos);
            session.pos++;
        }
    }

    private void prefillBatched(FusedSession session, int[] ids) {
        final int chunkCap = Math.min(2048, ids.length);
        long[] xBuf = new long[1];
        long[] tmpBuf = new long[1];
        long[] qBuf = new long[1];
        long[] attnBuf = new long[1];
        long[] kBuf = new long[1];
        long[] vBuf = new long[1];
        long[] gateBuf = new long[1];
        long[] upBuf = new long[1];
        long[] hBuf = new long[1];
        long tokensDev = 0L;
        int allocatedCount = 0;
        long[] allocs = new long[10 * 2];
        try {
            // Allocate once per prefill call for the maximum chunk size, reused by
            // every chunk and every layer. Freed deterministically in finally.
            xBuf[0] = allocTracked(allocs, allocatedCount++, (long) chunkCap * dModel * 4L);
            tmpBuf[0] = allocTracked(allocs, allocatedCount++, (long) chunkCap * dModel * 4L);
            qBuf[0] = allocTracked(allocs, allocatedCount++, (long) chunkCap * dModel * 4L);
            attnBuf[0] = allocTracked(allocs, allocatedCount++, (long) chunkCap * dModel * 4L);
            kBuf[0] = allocTracked(allocs, allocatedCount++, (long) chunkCap * kvDim * 4L);
            vBuf[0] = allocTracked(allocs, allocatedCount++, (long) chunkCap * kvDim * 4L);
            gateBuf[0] = allocTracked(allocs, allocatedCount++, (long) chunkCap * dff * 4L);
            upBuf[0] = allocTracked(allocs, allocatedCount++, (long) chunkCap * dff * 4L);
            hBuf[0] = allocTracked(allocs, allocatedCount++, (long) chunkCap * dff * 4L);
            long maxWeightElems = Math.max((long) dModel * dModel,
                    Math.max((long) dModel * kvDim, (long) dModel * dff));
            long weightF16Scratch = allocTracked(allocs, allocatedCount++, maxWeightElems * 2L);
            tokensDev = cuda.uploadRawInts(ids);
            int pos0 = session.pos;
            for (int start = 0; start < ids.length; start += chunkCap) {
                int n = Math.min(chunkCap, ids.length - start);
                int absolutePos = pos0 + start;
                long x = xBuf[0];
                long tmp = tmpBuf[0];
                long qb = qBuf[0];
                long att = attnBuf[0];
                long kb = kBuf[0];
                long vb = vBuf[0];
                long gate = gateBuf[0];
                long up = upBuf[0];
                long h = hBuf[0];
                long tokenChunkPtr = tokensDev + (long) start * 4L;

                long embFn = qType[0] == GgufQuant.GGML_TYPE_Q4_K
                        ? cuda.fnEmbeddingBatchQ4K() : cuda.fnEmbeddingBatchQ6K();
                cuda.launchRaw(embFn, new long[]{qPtr[0], qPtr[0], tokenChunkPtr, x},
                        new int[]{dModel, n}, n, 1, 256, 1, 0);

                for (int layer = 0; layer < numBlocks; layer++) {
                    int tq = 1 + layer * 7;
                    rmsnormBatch(x, normPtr[2 * layer], tmp, n);
                    gemvBatch(tmp, qPtr[tq + 0], qType[tq + 0], qb, dModel, dModel, n, weightF16Scratch);
                    gemvBatch(tmp, qPtr[tq + 1], qType[tq + 1], kb, dModel, kvDim, n, weightF16Scratch);
                    gemvBatch(tmp, qPtr[tq + 2], qType[tq + 2], vb, dModel, kvDim, n, weightF16Scratch);
                    ropeBatch(qb, dModel, absolutePos, n);
                    ropeBatch(kb, kvDim, absolutePos, n);
                    long kvKLayer = session.kvK + (long) layer * kvHeads * session.capacity * headDim * 4L;
                    long kvVLayer = session.kvV + (long) layer * kvHeads * session.capacity * headDim * 4L;
                    kvAppendBatch(kvKLayer, kvVLayer, kb, vb, session.capacity, absolutePos, n);
                    attentionPrefill(qb, kvKLayer, kvVLayer, att, n, session.capacity, absolutePos);
                    gemvBatch(att, qPtr[tq + 3], qType[tq + 3], tmp, dModel, dModel, n, weightF16Scratch);
                    addInplaceBatch(x, tmp, n * dModel);
                    rmsnormBatch(x, normPtr[2 * layer + 1], tmp, n);
                    gemvBatch(tmp, qPtr[tq + 4], qType[tq + 4], gate, dModel, dff, n, weightF16Scratch);
                    gemvBatch(tmp, qPtr[tq + 5], qType[tq + 5], up, dModel, dff, n, weightF16Scratch);
                    siluMulBatch(gate, up, h, n * dff);
                    gemvBatch(h, qPtr[tq + 6], qType[tq + 6], tmp, dff, dModel, n, weightF16Scratch);
                    addInplaceBatch(x, tmp, n * dModel);
                }
                if (start + n >= ids.length) {
                    // Final chunk: normalize the last token and project tied logits.
                    long lastRow = x + (long) (n - 1) * dModel * 4L;
                    rmsnormBatch(lastRow, normPtr[2 * numBlocks], tmp, 1);
                    long logitsPtr = session.scratch + logitsOffsetFloats * 4L;
                    gemvWarp(tmp, qPtr[0], qType[0], logitsPtr, dModel, vocab);
                }
            }
            session.pos = pos0 + ids.length;
            cuda.syncDevice();
        } finally {
            for (int i = 0; i < allocatedCount; i++) {
                long ptr = allocs[2 * i];
                long bytes = allocs[2 * i + 1];
                if (ptr != 0L) {
                    cuda.freeDevicePtr(ptr, bytes);
                }
            }
            if (tokensDev != 0L) {
                cuda.freeDevicePtr(tokensDev, (long) ids.length * 4L);
            }
        }
    }

    private long allocTracked(long[] allocs, int index, long bytes) {
        long ptr = cuda.allocateDevice(bytes);
        allocs[2 * index] = ptr;
        allocs[2 * index + 1] = bytes;
        return ptr;
    }

    private void rmsnormBatch(long xPtr, long wPtr, long yPtr, int rows) {
        cuda.launchRaw(cuda.fnRmsnorm(), new long[]{xPtr, wPtr, yPtr},
                new int[]{dModel, Float.floatToIntBits(config().normEps())},
                rows, 1, BLOCK, 1, BLOCK * 4);
    }

    private void gemvBatch(long xPtr, long wPtr, int wType, long yPtr, int in, int out,
                           int seq, long weightF16Scratch) {
        if (seq == 1) {
            gemvWarp(xPtr, wPtr, wType, yPtr, in, out);
            return;
        }
        if (supportsMmaPrefill() && (in & 255) == 0 && seq >= 2
                && weightF16Scratch != 0L
                && (wType == GgufQuant.GGML_TYPE_Q4_K || wType == GgufQuant.GGML_TYPE_Q6_K)) {
            // Convert the matrix once into the reusable FP16 buffer, then run
            // pure FP16 MMA over 128-token tiles (original quant bytes remain
            // in model memory; scratch is freed in the prefill finally block).
            long deq = wType == GgufQuant.GGML_TYPE_Q4_K
                    ? cuda.fnDequantQ4KF16() : cuda.fnDequantQ6KF16();
            cuda.launchRaw(deq, new long[]{wPtr, weightF16Scratch},
                    new int[]{in, out}, out, 1, 256, 1, 0);
            long fn = cuda.fnGemmF16Mma();
            int gridX = (out + 63) / 64;
            int gridY = (seq + 127) / 128;
            int shared = (128 * 72 + 64 * 72) * 2;
            cuda.launchRaw(fn, new long[]{xPtr, weightF16Scratch, yPtr},
                    new int[]{in, out, seq}, gridX, gridY, 256, 1, shared);
            return;
        }
        long batch = wType == GgufQuant.GGML_TYPE_Q4_K ? cuda.fnGemvQ4KBatch() : cuda.fnGemvQ6KBatch();
        int gridX = (out + 7) / 8;
        int gridY = (seq + 15) / 16;
        int shared = 16 * 256 * 4;
        cuda.launchRaw(batch, new long[]{xPtr, wPtr, yPtr},
                new int[]{in, out, seq}, gridX, gridY, 256, 1, shared);
    }

    private boolean supportsMmaPrefill() {
        return dModel % 256 == 0 && dff % 256 == 0 && kvDim % 256 == 0;
    }

    private void gemvWarp(long xPtr, long wPtr, int wType, long yPtr, int in, int out) {
        long fn = wType == GgufQuant.GGML_TYPE_Q4_K ? cuda.fnGemvQ4KWarp() : cuda.fnGemvQ6KWarp();
        int grid = (out + 7) / 8;
        cuda.launchRaw(fn, new long[]{xPtr, wPtr, yPtr}, new int[]{in, out},
                grid, 1, BLOCK, 1, 0);
    }

    private void ropeBatch(long bufPtr, int totalPerRow, int pos0, int seq) {
        if (ropeDim <= 0 || seq <= 0) {
            return;
        }
        cuda.launchRaw(cuda.fnRopeLlamaBatch(), new long[]{bufPtr},
                new int[]{totalPerRow, headDim, ropeDim,
                        Float.floatToIntBits(config().ropeTheta()),
                        Float.floatToIntBits(config().ropeFreqScale()), pos0, seq},
                (int) Math.min(Integer.MAX_VALUE,
                        ((long) seq * (totalPerRow / headDim) * (ropeDim / 2) + BLOCK - 1) / BLOCK),
                1, BLOCK, 1, 0);
    }

    private void kvAppendBatch(long cacheK, long cacheV, long kPtr, long vPtr,
                               int capacity, int pos0, int seq) {
        long total = (long) seq * kvDim;
        int grid = (int) ((total + BLOCK - 1) / BLOCK);
        cuda.launchRaw(cuda.fnKvAppendBatch(), new long[]{cacheK, cacheV, kPtr, vPtr},
                new int[]{kvDim, headDim, capacity, pos0, seq},
                grid, 1, BLOCK, 1, 0);
    }

    private void attentionPrefill(long qPtr, long kvKLayer, long kvVLayer, long outPtr,
                                  int seq, int capacity, int pos0) {
        int gridX = (seq + 15) / 16;
        int shared = headDim * 81 * 4;
        cuda.launchRaw(cuda.fnAttentionPrefill(), new long[]{qPtr, kvKLayer, kvVLayer, outPtr},
                new int[]{seq, heads, kvHeads, headDim, capacity, pos0,
                        Float.floatToIntBits(attentionScale)},
                gridX, heads, 256, 1, shared);
    }

    private void addInplaceBatch(long aPtr, long bPtr, int elements) {
        int grid = (elements + BLOCK - 1) / BLOCK;
        cuda.launchRaw(cuda.fnAddInplace(), new long[]{aPtr, bPtr}, new int[]{elements},
                grid, 1, BLOCK, 1, 0);
    }

    private void siluMulBatch(long gatePtr, long upPtr, long outPtr, int elements) {
        int grid = (elements + BLOCK - 1) / BLOCK;
        cuda.launchRaw(cuda.fnSiluMul(), new long[]{gatePtr, upPtr, outPtr}, new int[]{elements},
                grid, 1, BLOCK, 1, 0);
    }

    @Override
    public float[] forwardHidden(int[] ids, KVCache kvCache) {
        // Hidden-state extraction is not fused; use the inherited per-op path.
        return super.forwardHidden(ids, kvCache);
    }

    /**
     * Diagnostic/reference sequential forward that deliberately bypasses the
     * batched prefill kernels. Used to verify numerical equivalence between the
     * batched and token-by-token paths (not used by production requests).
     */
    public float[] forwardSequential(int[] ids, KVCache kvCache) {
        if (!fused) {
            return super.forward(ids, kvCache);
        }
        gpuLock.lock();
        try {
            cuda.ensureFusedReady();
            prepare();
            FusedSession session = sessions.computeIfAbsent(kvCache, k -> newSession());
            int needed = session.pos + ids.length;
            if (needed > session.capacity) {
                grow(session, needed);
            }
            prefillTokenByToken(session, ids);
            return cuda.downloadFloats(session.scratch + logitsOffsetFloats * 4L, vocab);
        } finally {
            gpuLock.unlock();
        }
    }

    // ---- per-token decode ----

    private void decodeOne(FusedSession s, int token, int pos) {
        long x = s.scratch;
        long xn = s.scratch + dModel * 4L;
        long q = s.scratch + 2L * dModel * 4L;
        long k = s.scratch + 3L * dModel * 4L;
        long v = s.scratch + 3L * dModel * 4L + kvDim * 4L;
        long attn = s.scratch + 3L * dModel * 4L + 2L * kvDim * 4L;
        long gate = s.scratch + 4L * dModel * 4L + 2L * kvDim * 4L;
        long up = gate + dff * 4L;
        long h = up + dff * 4L;
        long qx = s.scratch + qxOffsetFloats * 4L;
        long sx = s.scratch + sxOffsetFloats * 4L;
        long off = s.scratch + offOffsetFloats * 4L;

        // embedding (dequantized on-device from the token_embd weight)
        int grid = (dModel + BLOCK - 1) / BLOCK;
        cuda.launchRaw(cuda.fnEmbedding(), new long[]{qPtr[0], x},
                new int[]{token, dModel, qType[0]}, grid, 1, BLOCK, 1, 0);

        for (int layer = 0; layer < numBlocks; layer++) {
            int tq = 1 + layer * 7;

            // attention norm + fused QKV projection + dual Q/K RoPE
            rmsnorm(x, normPtr[2 * layer], xn);
            qkvGemv(xn, qPtr[tq + 0], qType[tq + 0], qPtr[tq + 1], qType[tq + 1],
                    qPtr[tq + 2], qType[tq + 2], q, k, v, dModel, dModel, kvDim, pos);

            long kvKLayer = s.kvK + (long) layer * kvHeads * s.capacity * headDim * 4L;
            long kvVLayer = s.kvV + (long) layer * kvHeads * s.capacity * headDim * 4L;
            attention(kvKLayer, kvVLayer, k, v, q, attn, pos, s.capacity);

            gemvAdd(attn, qPtr[tq + 3], qType[tq + 3], x, dModel, dModel, qx, sx, off);

            // ffn norm + fused gate/up/SiLU + residual-accumulating down projection
            rmsnorm(x, normPtr[2 * layer + 1], xn);
            gateUpSilu(xn, qPtr[tq + 4], qType[tq + 4], qPtr[tq + 5], qType[tq + 5],
                    h, dModel, dff, qx, sx, off);
            gemvAdd(h, qPtr[tq + 6], qType[tq + 6], x, dff, dModel, qx, sx, off);
        }

        // output norm + tied output projection
        rmsnorm(x, normPtr[2 * numBlocks], xn);
        gemv(xn, qPtr[0], qType[0], s.scratch + logitsOffsetFloats * 4L, dModel, vocab);

        cuda.syncDevice();
    }

    private void gemv(long xPtr, long wPtr, int wType, long yPtr, int in, int out) {
        gemvWarp(xPtr, wPtr, wType, yPtr, in, out);
    }

    private void gemvAdd(long xPtr, long wPtr, int wType, long yPtr, int in, int out,
                         long qxPtr, long sxPtr, long offPtr) {
        if (useDp4aAdd && wType == GgufQuant.GGML_TYPE_Q4_K) {
            quantizeQ8(xPtr, in, qxPtr, sxPtr, offPtr);
            int grid = (out + 7) / 8;
            cuda.launchRaw(cuda.fnGemvQ4KDp4aAdd(), new long[]{qxPtr, sxPtr, offPtr, wPtr, yPtr},
                    new int[]{in, out}, grid, 1, BLOCK, 1, 0);
            return;
        }
        long fn = wType == GgufQuant.GGML_TYPE_Q4_K ? cuda.fnGemvQ4KAdd() : cuda.fnGemvQ6KAdd();
        int grid = (out + 7) / 8;
        cuda.launchRaw(fn, new long[]{xPtr, wPtr, yPtr}, new int[]{in, out},
                grid, 1, BLOCK, 1, 0);
    }

    private void quantizeQ8(long xPtr, int n, long qxPtr, long sxPtr, long offPtr) {
        int chunks = n / 32;
        int grid = (chunks + 7) / 8;
        cuda.launchRaw(cuda.fnQuantizeQ8(), new long[]{xPtr, qxPtr, sxPtr, offPtr},
                new int[]{n}, grid, 1, BLOCK, 1, 0);
    }

    private void qkvGemv(long xPtr, long wq, int tq, long wk, int tk, long wv, int tv,
                         long qPtrOut, long kPtrOut, long vPtrOut,
                         int in, int outQ, int outK, int pos) {
        if ((outQ & 1) == 0 && (outK & 1) == 0 && (headDim & 1) == 0 && (ropeDim & 1) == 0) {
            int totalRows = outQ + 2 * outK;
            int grid = ((totalRows / 2) + 7) / 8;
            cuda.launchRaw(cuda.fnQkvRopeFused(),
                    new long[]{xPtr, wq, wk, wv, qPtrOut, kPtrOut, vPtrOut},
                    new int[]{in, outQ, outK, tq, tk, tv, headDim, ropeDim,
                            Float.floatToIntBits(config().ropeTheta()),
                            Float.floatToIntBits(config().ropeFreqScale()), pos},
                    grid, 1, BLOCK, 1, 0);
            return;
        }
        if (tq == tk && tk == tv && (tq == GgufQuant.GGML_TYPE_Q4_K || tq == GgufQuant.GGML_TYPE_Q6_K)) {
            long fn = tq == GgufQuant.GGML_TYPE_Q4_K ? cuda.fnGemvQ4KQkv() : cuda.fnGemvQ6KQkv();
            int totalRows = outQ + outK + outK;
            int grid = (totalRows + 7) / 8;
            cuda.launchRaw(fn, new long[]{xPtr, wq, wk, wv, qPtrOut, kPtrOut, vPtrOut},
                    new int[]{in, outQ, outK, outK}, grid, 1, BLOCK, 1, 0);
            ropeDual(qPtrOut, kPtrOut, pos);
            return;
        }
        gemvWarp(xPtr, wq, tq, qPtrOut, in, outQ);
        gemvWarp(xPtr, wk, tk, kPtrOut, in, outK);
        gemvWarp(xPtr, wv, tv, vPtrOut, in, outK);
        ropeDual(qPtrOut, kPtrOut, pos);
    }

    private void gateUpSilu(long xPtr, long wg, int tg, long wu, int tu,
                            long hPtr, int in, int out, long qxPtr, long sxPtr, long offPtr) {
        if (useDp4aGate && tg == GgufQuant.GGML_TYPE_Q4_K && tu == GgufQuant.GGML_TYPE_Q4_K) {
            quantizeQ8(xPtr, in, qxPtr, sxPtr, offPtr);
            int grid = (out + 7) / 8;
            cuda.launchRaw(cuda.fnGateUpSiluQ4KDp4a(),
                    new long[]{qxPtr, sxPtr, offPtr, wg, wu, hPtr}, new int[]{in, out},
                    grid, 1, BLOCK, 1, 0);
            return;
        }
        if (tg == tu && (tg == GgufQuant.GGML_TYPE_Q4_K || tg == GgufQuant.GGML_TYPE_Q6_K)) {
            long fn = tg == GgufQuant.GGML_TYPE_Q4_K ? cuda.fnGateUpSiluQ4K() : cuda.fnGateUpSiluQ6K();
            int grid = (out + 7) / 8;
            cuda.launchRaw(fn, new long[]{xPtr, wg, wu, hPtr},
                    new int[]{in, out}, grid, 1, BLOCK, 1, 0);
            return;
        }
        throw new IllegalStateException("Mixed gate/up quantization is not supported by fused path");
    }

    private void ropeDual(long qPtr, long kPtr, int pos) {
        if (ropeDim <= 0) {
            return;
        }
        int pairs = (heads + kvHeads) * (ropeDim / 2);
        int grid = (pairs + BLOCK - 1) / BLOCK;
        cuda.launchRaw(cuda.fnRopeLlamaDual(), new long[]{qPtr, kPtr},
                new int[]{dModel, kvDim, headDim, ropeDim,
                        Float.floatToIntBits(config().ropeTheta()),
                        Float.floatToIntBits(config().ropeFreqScale()), pos},
                grid, 1, BLOCK, 1, 0);
    }

    private void rmsnorm(long xPtr, long wPtr, long yPtr) {
        cuda.launchRaw(cuda.fnRmsnorm(), new long[]{xPtr, wPtr, yPtr},
                new int[]{dModel, Float.floatToIntBits(config().normEps())},
                1, 1, BLOCK, 1, BLOCK * 4);
    }

    private void rope(long qkvPtr, int total, int pos) {
        int grid = (total + BLOCK - 1) / BLOCK;
        cuda.launchRaw(cuda.fnRope(), new long[]{qkvPtr},
                new int[]{total, headDim, ropeDim,
                        Float.floatToIntBits(config().ropeTheta()),
                        Float.floatToIntBits(config().ropeFreqScale()), pos},
                grid, 1, BLOCK, 1, 0);
    }

    private void kvAppend(long kvKLayer, long kvVLayer, long kPtr, long vPtr, int capacity, int pos) {
        int grid = (kvDim + BLOCK - 1) / BLOCK;
        cuda.launchRaw(cuda.fnKvAppend(), new long[]{kvKLayer, kvVLayer, kPtr, vPtr},
                new int[]{kvDim, headDim, capacity, pos}, grid, 1, BLOCK, 1, 0);
    }

    private void attention(long kvKLayer, long kvVLayer, long kNewPtr, long vNewPtr,
                           long qPtr, long outPtr, int pos, int capacity) {
        int kvLen = pos + 1;
        if (headDim <= 128 && headDim % 32 == 0) {
            final int decodeBlock = 1024;
            final int warps = decodeBlock / 32;
            int shared = (warps * (headDim + 1) + 2 * warps) * 4;
            cuda.launchRaw(cuda.fnAttentionDecodeWarps(),
                    new long[]{qPtr, kNewPtr, vNewPtr, kvKLayer, kvVLayer, outPtr},
                    new int[]{heads, kvHeads, headDim, kvLen, capacity,
                            Float.floatToIntBits(attentionScale)},
                    heads, 1, decodeBlock, 1, shared);
            return;
        }
        kvAppend(kvKLayer, kvVLayer, kNewPtr, vNewPtr, capacity, pos);
        int shared = (BLOCK + headDim) * 4; // tiled flash attention: O(BLOCK+headDim), not O(kvLen)
        cuda.launchRaw(cuda.fnAttentionDecode(), new long[]{qPtr, kvKLayer, kvVLayer, outPtr},
                new int[]{heads, kvHeads, headDim, kvLen, capacity,
                        Float.floatToIntBits(attentionScale)},
                heads, 1, BLOCK, 1, shared);
    }

    private void addInplace(long aPtr, long bPtr) {
        int grid = (dModel + BLOCK - 1) / BLOCK;
        cuda.launchRaw(cuda.fnAddInplace(), new long[]{aPtr, bPtr}, new int[]{dModel},
                grid, 1, BLOCK, 1, 0);
    }

    // ---- device state ----

    private static final class FusedSession {
        long kvK;
        long kvV;
        long scratch;
        int capacity;
        int pos;
    }

    private FusedSession newSession() {
        FusedSession session = new FusedSession();
        session.capacity = Math.min(256, config().maxSeqLen());
        session.kvK = cuda.allocateDevice(kvBytes(session.capacity));
        session.kvV = cuda.allocateDevice(kvBytes(session.capacity));
        session.scratch = cuda.allocateDevice(scratchFloats * 4L);
        session.pos = 0;
        return session;
    }

    private long kvBytes(int capacity) {
        return (long) numBlocks * kvHeads * capacity * headDim * 4L;
    }

    /**
     * Computes the next KV capacity. Small decode-only growth uses 25% headroom;
     * a large prefill jump allocates the required length plus bounded 12.5%
     * decode headroom up front so the next decode token does not copy a multi-GB
     * KV cache (old+new simultaneously), which can exceed VRAM at 32K context.
     */
    static int growthCapacity(int capacity, int needed, int max) {
        int headroom;
        if (needed >= 4096) {
            headroom = Math.max(512, needed / 8);
        } else {
            headroom = Math.max(256, capacity / 4);
        }
        int newCap = Math.max(needed, capacity + headroom);
        if (needed > capacity + headroom) {
            newCap = needed + headroom;
        }
        return Math.min(newCap, max);
    }

    private void grow(FusedSession session, int needed) {
        int max = config().maxSeqLen();
        if (needed > max) {
            throw new IllegalStateException("GPU KV cache capacity exceeded: need " + needed
                    + " tokens, configured context " + max);
        }
        // Grow with bounded headroom instead of always doubling. For small
        // decode-only capacities grow by 25%; for a large prefill jump allocate
        // the required length plus modest 12.5% decode headroom up front so the
        // next token does not trigger a copy of a multi-GB KV cache (which
        // would transiently hold both old and new caches and can OOM at 32K).
        int newCap = growthCapacity(session.capacity, needed, max);
        long oldK = session.kvK;
        long oldV = session.kvV;
        long newKBytes = kvBytes(newCap);
        long newK = 0L;
        long newV = 0L;
        try {
            newK = cuda.allocateDevice(newKBytes);
            newV = cuda.allocateDevice(newKBytes);
            if (session.capacity > 0) {
                long headBlockBytes = (long) session.capacity * headDim * 4L;
                long newHeadBlockBytes = (long) newCap * headDim * 4L;
                long oldStride = (long) kvHeads * session.capacity * headDim * 4L;
                long newStride = (long) kvHeads * newCap * headDim * 4L;
                for (int layer = 0; layer < numBlocks; layer++) {
                    for (int kh = 0; kh < kvHeads; kh++) {
                        long oldOff = (long) layer * oldStride + (long) kh * headBlockBytes;
                        long newOff = (long) layer * newStride + (long) kh * newHeadBlockBytes;
                        cuda.copyDevice(newK + newOff, oldK + oldOff, headBlockBytes);
                        cuda.copyDevice(newV + newOff, oldV + oldOff, headBlockBytes);
                    }
                }
            }
        } catch (RuntimeException e) {
            if (newK != 0L) {
                cuda.freeDevicePtr(newK, newKBytes);
            }
            if (newV != 0L) {
                cuda.freeDevicePtr(newV, newKBytes);
            }
            throw e;
        }
        cuda.freeDevicePtr(oldK, kvBytes(session.capacity));
        cuda.freeDevicePtr(oldV, kvBytes(session.capacity));
        session.kvK = newK;
        session.kvV = newV;
        session.capacity = newCap;
    }

    @Override
    public void releaseSession(KVCache kvCache) {
        if (!fused || kvCache == null) {
            super.releaseSession(kvCache);
            return;
        }
        gpuLock.lock();
        try {
            FusedSession removed = sessions.remove(kvCache);
            if (removed != null) {
                freeSession(removed);
            }
        } finally {
            gpuLock.unlock();
        }
    }

    @Override
    public void releaseAllSessions() {
        if (!fused) {
            super.releaseAllSessions();
            return;
        }
        gpuLock.lock();
        try {
            List<FusedSession> all = new ArrayList<>(sessions.values());
            sessions.clear();
            for (FusedSession s : all) {
                freeSession(s);
            }
        } finally {
            gpuLock.unlock();
        }
    }

    private void freeSession(FusedSession session) {
        try {
            cuda.freeDevicePtr(session.kvK, kvBytes(session.capacity));
            cuda.freeDevicePtr(session.kvV, kvBytes(session.capacity));
            cuda.freeDevicePtr(session.scratch, scratchFloats * 4L);
        } finally {
            session.kvK = 0L;
            session.kvV = 0L;
            session.scratch = 0L;
            session.capacity = 0;
            session.pos = 0;
        }
    }

    /** Bytes currently allocated for KV/scratch across live sessions (diagnostic). */
    public long sessionDeviceBytes() {
        gpuLock.lock();
        try {
            long total = 0L;
            for (FusedSession s : sessions.values()) {
                total += 2L * kvBytes(s.capacity) + scratchFloats * 4L;
            }
            return total;
        } finally {
            gpuLock.unlock();
        }
    }

    public int liveSessionCount() {
        gpuLock.lock();
        try {
            return sessions.size();
        } finally {
            gpuLock.unlock();
        }
    }

    // ---- weight upload ----

    private void prepare() {
        if (prepared) {
            return;
        }
        synchronized (this) {
            if (prepared) {
                return;
            }
            cuda.ensureFusedReady();
            int tensors = 1 + 7 * numBlocks;
            long[] qPtr = new long[tensors];
            int[] qType = new int[tensors];
            embWeight = weights().quantizedWeight("token_embd.weight");
            qPtr[0] = cuda.quantizedWeightDevicePtr(embWeight);
            qType[0] = embWeight.ggmlType();
            for (int b = 0; b < numBlocks; b++) {
                String p = "blk." + b + ".";
                int base = 1 + b * 7;
                setTensor(qPtr, qType, base + 0, p + "attn_q.weight");
                setTensor(qPtr, qType, base + 1, p + "attn_k.weight");
                setTensor(qPtr, qType, base + 2, p + "attn_v.weight");
                setTensor(qPtr, qType, base + 3, p + "attn_output.weight");
                setTensor(qPtr, qType, base + 4, p + "ffn_gate.weight");
                setTensor(qPtr, qType, base + 5, p + "ffn_up.weight");
                setTensor(qPtr, qType, base + 6, p + "ffn_down.weight");
            }

            long[] normPtr = new long[2 * numBlocks + 1];
            for (int b = 0; b < numBlocks; b++) {
                normPtr[2 * b] = cuda.uploadRawFloats(weights().get("blk." + b + ".attn_norm.weight").data());
                normPtr[2 * b + 1] = cuda.uploadRawFloats(weights().get("blk." + b + ".ffn_norm.weight").data());
            }
            normPtr[2 * numBlocks] = cuda.uploadRawFloats(weights().get("output_norm.weight").data());

            this.qPtr = qPtr;
            this.qType = qType;
            this.normPtr = normPtr;
            this.prepared = true;
        }
    }

    private void setTensor(long[] qPtr, int[] qType, int index, String name) {
        QuantizedWeight w = weights().quantizedWeight(name);
        qPtr[index] = cuda.quantizedWeightDevicePtr(w);
        qType[index] = w.ggmlType();
    }

    // ---- compatibility ----

    /** Returns {@code null} when the fused path is usable, otherwise the reason it is not. */
    private static String computeFallbackReason(TransformerConfig config, ModelWeights weights,
                                                ComputeBackend backend) {
        if (!(backend instanceof CudaBackend cuda)) {
            return "CUDA backend not selected";
        }
        if (!cuda.deviceInfo().available()) {
            return "CUDA device unavailable";
        }
        if (!config.usesRope()) {
            return "non-RoPE positional encoding";
        }
        if (!config.embeddingTied()) {
            return "untied output embeddings";
        }
        if (config.dModel() % 256 != 0 || config.dff() % 256 != 0) {
            return "dModel/dff not a multiple of 256";
        }
        if (config.headDim() <= 0 || config.numKvHeads() <= 0
                || config.numHeads() % config.numKvHeads() != 0) {
            return "invalid grouped-query head configuration";
        }
        if ((config.numKvHeads() * config.headDim()) % 256 != 0) {
            return "KV projection width not a multiple of 256 for fused K-quant kernels";
        }
        if (!isQuantized(weights, "token_embd.weight")) {
            return "non-Q4_K/Q6_K weights";
        }
        int numBlocks = config.numBlocks();
        for (int b = 0; b < numBlocks; b++) {
            String p = "blk." + b + ".";
            for (String t : new String[]{"attn_q.weight", "attn_k.weight", "attn_v.weight",
                    "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) {
                if (!isQuantized(weights, p + t)) {
                    return "non-Q4_K/Q6_K weights (" + p + t + ")";
                }
            }
            if (weights.getOptional(p + "attn_q.bias") != null
                    || weights.getOptional(p + "attn_k.bias") != null
                    || weights.getOptional(p + "attn_v.bias") != null) {
                return "attention biases unsupported by fused path";
            }
        }
        return null;
    }

    private static boolean isQuantized(ModelWeights weights, String name) {
        try {
            QuantizedWeight w = weights.quantizedWeight(name);
            if (w == null) {
                return false;
            }
            int t = w.ggmlType();
            return t == GgufQuant.GGML_TYPE_Q4_K || t == GgufQuant.GGML_TYPE_Q6_K;
        } catch (RuntimeException e) {
            return false;
        }
    }
}
