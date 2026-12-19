package ai.enr.runtime;

import ai.enr.compute.ComputeBackend;
import ai.enr.compute.cuda.CudaBackend;
import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.inference.KVCache;
import ai.enr.inference.KvCachePrecision;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.Transformer;
import ai.enr.inference.TransformerConfig;
import ai.enr.inference.arch.DenseTransformerLayout;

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
    private static final java.util.logging.Logger LOG =
            java.util.logging.Logger.getLogger(GpuTransformer.class.getName());

    private final CudaBackend cuda;
    private final DenseTransformerLayout layout;
    private final boolean fused;
    private final String fallbackReason;
    /** Qwen3-style per-head Q/K RMSNorm before RoPE, declared by the layout. */
    private final boolean qkNorm;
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
    /** Device KV precision; fp16 halves memory/bandwidth for the verified Llama fast path. */
    private final boolean kvHalf;
    private final int kvElementBytes;
    private final int decodeMaxSplits = Math.max(1, Integer.getInteger("enr.decode.split.max", 35));
    private final long decodePartialOffsetFloats;
    private final long decodeMlOffsetFloats;
    private final int decodeSplitMinLen = Integer.getInteger("enr.decode.split.minlen", 192);
    // Split-KV parallelism follows the upstream Flash Attention occupancy/wave
    // heuristic: enough blocks to keep the SMs busy, but long contexts benefit
    // from additional blocks so a wave does not leave SMs idle. Kept tunable
    // for A/B and existing tests (targetblocks=64 still selects the old split).
    private final int decodeSplitTargetBlocks = Integer.getInteger("enr.decode.split.targetblocks", 128);
    private final int decodeSplitLongBlocks = Integer.getInteger("enr.decode.split.longblocks", 0);

    // Read-only device weight metadata (uploaded once, lazily).
    private volatile long[] qPtr;
    private volatile int[] qType;
    private volatile long[] normPtr;
    /** Optional per-layer Q/K/V bias device pointers (0 when absent), [3 * block + 0..2]. */
    private volatile long[] biasPtr;
    /** Optional per-layer Q/K per-head RMSNorm weight pointers (0 when absent), [2 * block + 0..1]. */
    private volatile long[] qkNormPtr;
    private volatile long outputPtr;
    private volatile int outputType;
    /** Optional output-projection bias device pointer (0 when absent). */
    private volatile long outputBiasPtr;
    private volatile QuantizedWeight embWeight;
    private volatile boolean prepared;

    private final long scratchFloats;
    private final long logitsOffsetFloats;
    private final long qxOffsetFloats;
    private final long sxOffsetFloats;
    private final long offOffsetFloats;
    /** Two-int device parameter block [token, position] for CUDA graph replay. */
    private final long decodeParamsOffsetFloats;
    /** block_q8_1 activation buffer for decode MMVQ (in/32 blocks * 9 ints). */
    private final long mmvqOffsetFloats;
    /** One 32-bit device slot for GPU greedy argmax output (decode fast path). */
    private final long decodeArgmaxOffsetFloats;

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
    // Decode MMVQ (llama.cpp MMVQ port: Q8_1 activation + dp4a Q4_K/Q6_K
    // matvec, generic 4-warp/1-row config, fused gate/up+SiLU).
    private final boolean useMmvq = Boolean.parseBoolean(
            System.getProperty("enr.decode.mmvq",
                    System.getenv().getOrDefault("ENR_DECODE_MMVQ", "true")));
    // Flash Attention (MMA) for prefill; fallback to the previous tiled kernel for A/B.
    private final boolean useMmaAttention = Boolean.parseBoolean(
            System.getProperty("enr.prefill.attention.mma",
                    System.getenv().getOrDefault("ENR_PREFILL_ATTENTION_MMA", "true")));
    // Multi-warp FP16-MMA prefill attention configuration (D=128 causal GQA):
    // 1 = existing one-warp kernel, 2/4/8 = warps per attention block.
    private final int attentionWarps = attentionWarpsSetting();

    private static int attentionWarpsSetting() {
        String v = System.getProperty("enr.prefill.attention.warps",
                System.getenv().getOrDefault("ENR_PREFILL_ATTENTION_WARPS", "8"));
        try {
            int w = Integer.parseInt(v.trim());
            if (w == 1 || w == 2 || w == 4 || w == 8) {
                return w;
            }
        } catch (NumberFormatException ignored) {
            // fall through to default
        }
        return 8;
    }

    // Key tile size for the multi-warp attention kernel (keys per shared tile).
    private final int attentionKeyTile = attentionKeyTileSetting();

    private static int attentionKeyTileSetting() {
        String v = System.getProperty("enr.prefill.attention.ktile",
                System.getenv().getOrDefault("ENR_PREFILL_ATTENTION_KTILE", "16"));
        try {
            int k = Integer.parseInt(v.trim());
            if (k == 16 || k == 32 || k == 64) {
                return k;
            }
        } catch (NumberFormatException ignored) {
            // fall through to default
        }
        return 32;
    }
    // Q4_K MMQ (quantized activation Q8_1 + dp4a, no FP16 dequant buffer) for prefill.
    // Opt-in: the DP4A MMQ port is numerically correct but slower than the FP16 tensor-core
    // MMA path on this GPU (llama.cpp's sm_120 fast path is the INT8 MMA variant).
    private final boolean useMmq = Boolean.parseBoolean(
            System.getProperty("enr.prefill.mmq",
                    System.getenv().getOrDefault("ENR_PREFILL_MMQ", "false")));
    // INT8 Tensor-Core MMQ (llama.cpp sm_120 path): Q8_1 activation + Q4_K/Q6_K
    // weights read directly via ldmatrix + mma.sync m16n8k32/m16n8k16 s8.
    private final boolean useMmqMma = Boolean.parseBoolean(
            System.getProperty("enr.prefill.mmq.mma",
                    System.getenv().getOrDefault("ENR_PREFILL_MMQ_MMA", "true")));
    private final int prefillChunkMax = Integer.getInteger("enr.prefill.chunk", 16384);

    public GpuTransformer(TransformerConfig config, ModelWeights weights, ComputeBackend backend) {
        this(config, weights, backend, DenseTransformerLayout.llama());
    }

    public GpuTransformer(TransformerConfig config, ModelWeights weights, ComputeBackend backend,
                          DenseTransformerLayout layout) {
        super(config, weights, backend);
        this.layout = layout == null ? DenseTransformerLayout.standard() : layout;
        String qNorm0 = this.layout.attentionQNorm(0);
        String kNorm0 = this.layout.attentionKNorm(0);
        this.qkNorm = qNorm0 != null && kNorm0 != null
                && weights.hasTensor(qNorm0) && weights.hasTensor(kNorm0);
        this.fallbackReason = computeFallbackReason(config, weights, backend, this.layout);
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
        KvCachePrecision requestedPrecision = KvCachePrecision.parse(
                System.getProperty("enr.kv.precision",
                        System.getenv().getOrDefault("ENR_KV_PRECISION", "F16")));
        this.kvHalf = requestedPrecision.isHalf()
                && this.cuda != null
                && this.headDim == 128
                && this.useMmaAttention
                && this.attentionWarps > 1
                && this.cuda.supportsMultiWarpAttention(this.headDim, this.heads, this.kvHeads);
        this.kvElementBytes = this.kvHalf ? 2 : 4;
        this.logitsOffsetFloats = 4L * dModel + 2L * kvDim + 3L * dff;
        long maxDim = Math.max(dModel, dff);
        long qxFloats = (maxDim + 3L) / 4L;
        long sxFloats = (maxDim + 3L) / 4L;
        this.qxOffsetFloats = logitsOffsetFloats + vocab;
        this.sxOffsetFloats = qxOffsetFloats + qxFloats;
        this.offOffsetFloats = sxOffsetFloats + sxFloats;
        this.decodePartialOffsetFloats = offOffsetFloats + sxFloats;
        this.decodeMlOffsetFloats = this.decodePartialOffsetFloats
                + (long) decodeMaxSplits * heads * headDim;
        this.decodeParamsOffsetFloats = this.decodeMlOffsetFloats + (long) decodeMaxSplits * heads * 2L;
        this.mmvqOffsetFloats = this.decodeParamsOffsetFloats + 2L;
        this.decodeArgmaxOffsetFloats = this.mmvqOffsetFloats + (maxDim / 32L) * 9L;
        this.scratchFloats = this.decodeArgmaxOffsetFloats + 1L;
    }

    /** Whether this instance actually uses the fused GPU path. */
    public boolean fused() {
        return fused;
    }

    /**
     * Eagerly establishes CUDA module readiness and uploads the fused model
     * weights before the model is published as ready by {@code ModelInstance}.
     * Keeps load/unload semantics explicit: a successful load means the model
     * can execute inference, and no request can observe a partially initialized
     * module/weight state. Safe to call concurrently; idempotent.
     */
    public void ensureReadyForInference() {
        if (!fused) {
            return;
        }
        gpuLock.lock();
        try {
            cuda.ensureFusedReady();
            prepare();
        } finally {
            gpuLock.unlock();
        }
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

    @Override
    public boolean supportsGreedyToken() {
        return fused;
    }

    /**
     * Shared fast greedy step: runs the normal fused forward, selects the
     * argmax with the ported llama.cpp CUDA argmax kernel (inside the decode
     * CUDA graph when capture is eligible), and copies only the 4-byte token id
     * instead of the full vocabulary logits vector. This is valid only for
     * temperature 0 with no active penalties, matching the upstream backend
     * sampling contract; all other sampling modes use forward()+Sampler.
     */
    @Override
    public int greedyToken(int[] ids, KVCache kvCache) {
        if (!fused) {
            return super.greedyToken(ids, kvCache);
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
            if (ids.length == 1) {
                int token = ids[0];
                if (token < 0 || token >= vocab) {
                    token = 1;
                }
                decodeOne(session, token, session.pos, true);
                session.pos++;
            } else {
                prefill(session, ids);
                // Prompt prefill already synchronized its logits; append the
                // sampled-token kernel and synchronize the 4-byte result.
                launchArgmax(session);
                cuda.syncDevice();
            }
            return cuda.downloadInt(session.scratch + decodeArgmaxOffsetFloats * 4L);
        } finally {
            gpuLock.unlock();
        }
    }

    @Override
    public float[] lastLogits(KVCache kvCache) {
        if (!fused) {
            return null;
        }
        gpuLock.lock();
        try {
            FusedSession session = sessions.get(kvCache);
            if (session == null) {
                return null;
            }
            cuda.ensureFusedReady();
            return cuda.downloadFloats(session.scratch + logitsOffsetFloats * 4L, vocab);
        } finally {
            gpuLock.unlock();
        }
    }

    private void launchArgmax(FusedSession s) {
        int block = Math.min(1024, Math.max(32, ((vocab + 31) / 32) * 32));
        cuda.launchRaw(cuda.fnArgmax(),
                new long[]{s.scratch + logitsOffsetFloats * 4L,
                        s.scratch + decodeArgmaxOffsetFloats * 4L},
                new int[]{vocab}, 1, 1, block, 1, 0);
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
        final int chunkCap = Math.min(Math.max(1, prefillChunkMax), ids.length);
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
        long[] allocs = new long[16 * 2];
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
            // The default verified path uses MMQ MMA for every projection and fuses
            // SwiGLU into down-projection quantization, so the raw h buffer,
            // weight-FP16 scratch and dp4a Q8 scratch are not needed. Allocate them
            // only when the MMA path is disabled by configuration.
            hBuf[0] = allocTracked(allocs, allocatedCount++, (long) chunkCap * dff * 4L);
            boolean legacyScratch = !useMmqMma;
            long maxWeightElems = Math.max((long) dModel * dModel,
                    Math.max((long) dModel * kvDim, (long) dModel * dff));
            long weightF16Scratch = legacyScratch
                    ? allocTracked(allocs, allocatedCount++, maxWeightElems * 2L) : 0L;
            long maxIn = Math.max(dModel, dff);
            long xqQs = legacyScratch
                    ? allocTracked(allocs, allocatedCount++, (long) chunkCap * maxIn) : 0L;
            long xqDs = legacyScratch
                    ? allocTracked(allocs, allocatedCount++, (long) chunkCap * (maxIn / 32) * 4L) : 0L;
            // MMQ block_q8_1_mmq layout: [in/128][seq][36 ints] (144 bytes per 128 elements).
            long xqMmq = allocTracked(allocs, allocatedCount++, (long) chunkCap * (maxIn / 128) * 144L);
            // Stream-K partial-tile accumulation: one J=64 x I=128 float slot per
            // resident MMQ block (nsm * occupancy 2 for the J=64 MMA kernel).
            int mmqBlocks = cuda.smCount() * 2;
            long mmqFixup = (useMmqMma && mmqBlocks > 0)
                    ? allocTracked(allocs, allocatedCount++, (long) mmqBlocks * 64L * 128L * 4L) : 0L;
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
                    int tQ = qType[tq + 0], tK = qType[tq + 1], tV = qType[tq + 2];
                    int tO = qType[tq + 3], tG = qType[tq + 4], tU = qType[tq + 5], tD = qType[tq + 6];
                    rmsnormBatch(x, normPtr[2 * layer], tmp, n);
                    int dsQ = tQ == GgufQuant.GGML_TYPE_Q4_K ? 1 : 0;
                    boolean shareQK = tQ == tK
                            && (tQ == GgufQuant.GGML_TYPE_Q4_K || tQ == GgufQuant.GGML_TYPE_Q6_K)
                            && useMmqMma && cuda.supportsMmqMma(tQ, dModel, n);
                    if (shareQK) {
                        quantizeMmqBatch(tmp, dModel, n, dsQ, xqMmq);
                    }
                    gemvBatchPrepared(tmp, qPtr[tq + 0], tQ, qb, dModel, dModel, n,
                            weightF16Scratch, xqQs, xqDs, xqMmq, shareQK ? dsQ : -1, mmqFixup);
                    gemvBatchPrepared(tmp, qPtr[tq + 1], tK, kb, dModel, kvDim, n,
                            weightF16Scratch, xqQs, xqDs, xqMmq, shareQK ? dsQ : -1, mmqFixup);
                    gemvBatchPrepared(tmp, qPtr[tq + 2], tV, vb, dModel, kvDim, n,
                            weightF16Scratch, xqQs, xqDs, xqMmq, -1, mmqFixup);
                    long qBias = biasPtr[3 * layer];
                    long kBias = biasPtr[3 * layer + 1];
                    long vBias = biasPtr[3 * layer + 2];
                    if (qBias != 0L || kBias != 0L || vBias != 0L) {
                        addQkvBias(qb, kb, vb, qBias, kBias, vBias, n);
                    }
                    maybeRmsnormHeads(qb, kb, layer, n);
                    ropeBatch(qb, dModel, absolutePos, n);
                    ropeBatch(kb, kvDim, absolutePos, n);
                    long kvLayerBytes = (long) kvHeads * session.capacity * headDim * kvElementBytes;
                    long kvKLayer = session.kvK + (long) layer * kvLayerBytes;
                    long kvVLayer = session.kvV + (long) layer * kvLayerBytes;
                    kvAppendBatch(kvKLayer, kvVLayer, kb, vb, session.capacity, absolutePos, n);
                    attentionPrefill(qb, kvKLayer, kvVLayer, att, n, session.capacity, absolutePos);
                    if (useMmqMma && cuda.supportsMmqMma(tO, dModel, n)) {
                        int dsO = tO == GgufQuant.GGML_TYPE_Q4_K ? 1 : 0;
                        quantizeMmqBatch(att, dModel, n, dsO, xqMmq);
                        gemvBatchMmqAdd(xqMmq, qPtr[tq + 3], tO, x, dModel, dModel, n, mmqFixup);
                    } else {
                        gemvBatch(att, qPtr[tq + 3], tO, tmp, dModel, dModel, n,
                                weightF16Scratch, xqQs, xqDs, xqMmq, mmqFixup);
                        addInplaceBatch(x, tmp, n * dModel);
                    }
                    rmsnormBatch(x, normPtr[2 * layer + 1], tmp, n);
                    int dsG = tG == GgufQuant.GGML_TYPE_Q4_K ? 1 : 0;
                    boolean shareGU = tG == tU
                            && (tG == GgufQuant.GGML_TYPE_Q4_K || tG == GgufQuant.GGML_TYPE_Q6_K)
                            && useMmqMma && cuda.supportsMmqMma(tG, dModel, n);
                    if (shareGU) {
                        quantizeMmqBatch(tmp, dModel, n, dsG, xqMmq);
                    }
                    gemvBatchPrepared(tmp, qPtr[tq + 4], tG, gate, dModel, dff, n,
                            weightF16Scratch, xqQs, xqDs, xqMmq, shareGU ? dsG : -1, mmqFixup);
                    gemvBatchPrepared(tmp, qPtr[tq + 5], tU, up, dModel, dff, n,
                            weightF16Scratch, xqQs, xqDs, xqMmq, shareGU ? dsG : -1, mmqFixup);
                    if (useMmqMma && cuda.supportsMmqMma(tD, dff, n)) {
                        // Fuse SwiGLU with down-projection activation quantization.
                        int dsD = tD == GgufQuant.GGML_TYPE_Q4_K ? 1 : 0;
                        int qGridY = (dff / 4 + 127) / 128;
                        cuda.launchRaw(cuda.fnSiluMulQuantizeMmq(),
                                new long[]{gate, up, xqMmq},
                                new int[]{dff, n, dsD}, n, qGridY, 128, 1, 0);
                        gemvBatchMmqAdd(xqMmq, qPtr[tq + 6], tD, x, dff, dModel, n, mmqFixup);
                    } else {
                        siluMulBatch(gate, up, h, n * dff);
                        gemvBatch(h, qPtr[tq + 6], tD, tmp, dff, dModel, n,
                                weightF16Scratch, xqQs, xqDs, xqMmq, mmqFixup);
                        addInplaceBatch(x, tmp, n * dModel);
                    }
                }
                if (start + n >= ids.length) {
                    // Final chunk: normalize the last token and project logits.
                    long lastRow = x + (long) (n - 1) * dModel * 4L;
                    rmsnormBatch(lastRow, normPtr[2 * numBlocks], tmp, 1);
                    long logitsPtr = session.scratch + logitsOffsetFloats * 4L;
                    gemvWarp(tmp, outputPtr, outputType, logitsPtr, dModel, vocab);
                    if (outputBiasPtr != 0L) {
                        addBiasVec(logitsPtr, outputBiasPtr, vocab);
                    }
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

    private void quantizeMmqBatch(long xPtr, int in, int seq, int ds4, long xqMmq) {
        int qGridY = (in / 4 + 127) / 128;
        cuda.launchRaw(cuda.fnQuantizeXMmqQ8_1(), new long[]{xPtr, xqMmq},
                new int[]{in, seq, ds4}, seq, qGridY, 128, 1, 0);
    }

    private static final int MMQ_MMA_J = 64;
    // Stream-K targets multi-tile prefill batches; smaller batches keep the
    // tested tiled path (upstream switches J for these sizes instead).
    private static final int MMQ_STREAM_K_MIN_SEQ = 64;

    /**
     * Stream-K launch plan (llama.cpp mmq.cuh launch_mul_mat_q): use stream-K
     * when the tiled grid leaves the device under-filled. Upstream computes the
     * tile-wave efficiency against the SM count and switches to stream-K below
     * 90%; the launch grid is the resident block capacity (nsm * occupancy 2
     * for the J=64 MMA kernel) so both resident slots per SM stay filled.
     * Returns null when the tiled grid is already efficient.
     */
    private int[] mmqStreamKPlan(int in, int out, int seq, long mmqFixup) {
        if (mmqFixup == 0L || seq < MMQ_STREAM_K_MIN_SEQ) return null;
        int sms = cuda.smCount();
        if (sms <= 0) return null;
        int capacity = sms * 2;
        int ntilesX = (out + 127) / 128;
        int ntilesY = (seq + MMQ_MMA_J - 1) / MMQ_MMA_J;
        int ntiles = ntilesX * ntilesY;
        int waves = (ntiles + sms - 1) / sms;
        int efficiency = 100 * ntiles / (sms * waves);
        if (efficiency >= 90) return null;
        int totalWork = ntiles * (in >> 8);
        int blocks = Math.max(1, Math.min(capacity, totalWork));
        return new int[]{blocks, (ntiles % blocks == 0) ? 0 : 1};
    }

    private void launchMmqStreamK(boolean add, long xqMmq, long wPtr, int wType, long yPtr,
                                  int in, int out, int seq, long mmqFixup, int blocks,
                                  boolean fixupNeeded) {
        long fn;
        if (wType == GgufQuant.GGML_TYPE_Q4_K) {
            fn = add ? cuda.fnGemmQ4KMmqMmaStreamKAdd() : cuda.fnGemmQ4KMmqMmaStreamK();
        } else {
            fn = add ? cuda.fnGemmQ6KMmqMmaStreamKAdd() : cuda.fnGemmQ6KMmqMmaStreamK();
        }
        int shared = cuda.mmqMmaSharedBytes(MMQ_MMA_J);
        cuda.launchRaw(fn, new long[]{xqMmq, wPtr, yPtr, mmqFixup},
                new int[]{in, out, seq}, blocks, 1, 256, 1, shared);
        if (fixupNeeded) {
            cuda.launchRaw(cuda.fnGemmMmqStreamKFixup(), new long[]{mmqFixup, yPtr},
                    new int[]{in, out, seq}, blocks, 4, 32, 4, 0);
        }
    }

    private void gemvBatchMmq(long xqMmq, long wPtr, int wType, long yPtr,
                              int in, int out, int seq, long mmqFixup) {
        int[] sk = mmqStreamKPlan(in, out, seq, mmqFixup);
        if (sk != null) {
            launchMmqStreamK(false, xqMmq, wPtr, wType, yPtr, in, out, seq,
                    mmqFixup, sk[0], sk[1] != 0);
            return;
        }
        long fn = wType == GgufQuant.GGML_TYPE_Q4_K
                ? cuda.fnGemmQ4KMmqMma() : cuda.fnGemmQ6KMmqMma();
        int gridX = (out + 127) / 128;
        int gridY = (seq + 63) / 64;
        int shared = (64 * 36 + 128 * 76) * 4;
        cuda.launchRaw(fn, new long[]{xqMmq, wPtr, yPtr},
                new int[]{in, out, seq}, gridX, gridY, 256, 1, shared);
    }

    private void gemvBatchMmqAdd(long xqMmq, long wPtr, int wType, long yPtr,
                                 int in, int out, int seq, long mmqFixup) {
        int[] sk = mmqStreamKPlan(in, out, seq, mmqFixup);
        if (sk != null) {
            launchMmqStreamK(true, xqMmq, wPtr, wType, yPtr, in, out, seq,
                    mmqFixup, sk[0], sk[1] != 0);
            return;
        }
        long fn = wType == GgufQuant.GGML_TYPE_Q4_K
                ? cuda.fnGemmQ4KMmqMmaAdd() : cuda.fnGemmQ6KMmqMmaAdd();
        int gridX = (out + 127) / 128;
        int gridY = (seq + 63) / 64;
        int shared = (64 * 36 + 128 * 76) * 4;
        cuda.launchRaw(fn, new long[]{xqMmq, wPtr, yPtr},
                new int[]{in, out, seq}, gridX, gridY, 256, 1, shared);
    }

    private void gemvBatchPrepared(long xPtr, long wPtr, int wType, long yPtr,
                                   int in, int out, int seq, long weightF16Scratch,
                                   long xqQs, long xqDs, long xqMmq, int prequantDs4,
                                   long mmqFixup) {
        if (prequantDs4 >= 0 && useMmqMma && cuda.supportsMmqMma(wType, in, seq)
                && xqMmq != 0L) {
            gemvBatchMmq(xqMmq, wPtr, wType, yPtr, in, out, seq, mmqFixup);
            return;
        }
        gemvBatch(xPtr, wPtr, wType, yPtr, in, out, seq, weightF16Scratch, xqQs, xqDs, xqMmq, mmqFixup);
    }

    private void gemvBatch(long xPtr, long wPtr, int wType, long yPtr, int in, int out,
                           int seq, long weightF16Scratch, long xqQs, long xqDs, long xqMmq,
                           long mmqFixup) {
        if (seq == 1) {
            gemvWarp(xPtr, wPtr, wType, yPtr, in, out);
            return;
        }
        if (useMmqMma && cuda.supportsMmqMma(wType, in, seq) && xqMmq != 0L) {
            // llama.cpp sm_120 INT8 Tensor-Core MMQ: quantize the activation to
            // block_q8_1_mmq, then run the quantized GEMM using ldmatrix + s8 MMA
            // directly on the Q4_K/Q6_K weight blocks (no FP16 dequant buffer).
            int ds4 = wType == GgufQuant.GGML_TYPE_Q4_K ? 1 : 0;
            int qGridY = (in / 4 + 127) / 128;
            cuda.launchRaw(cuda.fnQuantizeXMmqQ8_1(), new long[]{xPtr, xqMmq},
                    new int[]{in, seq, ds4}, seq, qGridY, 128, 1, 0);
            gemvBatchMmq(xqMmq, wPtr, wType, yPtr, in, out, seq, mmqFixup);
            return;
        }
        if (useMmq && wType == GgufQuant.GGML_TYPE_Q4_K && (in & 255) == 0
                && seq >= 16 && xqQs != 0L) {
            // Q4_K MMQ: quantize the activation to Q8_1, then run the dp4a quantized
            // GEMM reading the Q4_K weights directly (no FP16 dequant buffer).
            long n4 = (long) seq * (in / 4);
            int qGrid = (int) ((n4 + 255) / 256);
            cuda.launchRaw(cuda.fnQuantizeXQ8_1(), new long[]{xPtr, xqQs, xqDs},
                    new int[]{(int) n4}, qGrid, 1, 256, 1, 0);
            int gx = (out + 127) / 128;
            int gy = (seq + 31) / 32;
            int shared = (128 * 33 + 128 + 128 * 9 + 32 * 64 + 32 * 8) * 4;
            cuda.launchRaw(cuda.fnGemmQ4KMmq(), new long[]{xqQs, xqDs, wPtr, yPtr},
                    new int[]{in, out, seq}, gx, gy, 256, 1, shared);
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
        long fn = kvHalf ? cuda.fnKvAppendBatchF16() : cuda.fnKvAppendBatch();
        cuda.launchRaw(fn, new long[]{cacheK, cacheV, kPtr, vPtr},
                new int[]{kvDim, headDim, capacity, pos0, seq},
                grid, 1, BLOCK, 1, 0);
    }

    private int multiWarpWarpsPerHead(int group, int nkey) {
        int maxShared = cuda.maxMultiWarpAttentionSharedBytes();
        int maxWarps = 0;
        for (int w = 1; w <= 32; w++) {
            if (cuda.multiWarpAttentionSharedBytes(w, nkey) <= maxShared) {
                maxWarps = w;
            } else {
                break;
            }
        }
        maxWarps = Math.min(maxWarps, cuda.maxWarpsForMultiWarpAttention(nkey, kvHalf));
        if (group <= 1 && attentionWarps <= maxWarps) {
            return attentionWarps;
        }
        return Math.max(1, Math.min(8, maxWarps / Math.max(1, group)));
    }

    private void attentionPrefill(long qPtr, long kvKLayer, long kvVLayer, long outPtr,
                                  int seq, int capacity, int pos0) {
        int group = heads / kvHeads;
        if (headDim == 128 && useMmaAttention) {
            if (attentionWarps > 1 && cuda.supportsMultiWarpAttention(headDim, heads, kvHeads)) {
                // Multi-warp Flash Attention (MMA, m16n8k16) grouped by KV head:
                // all warps in a block share one staged K/V tile (reused across GQA heads).
                int warpsPerHead = multiWarpWarpsPerHead(group, attentionKeyTile);
                int totalWarps = warpsPerHead * group;
                int qTile = 16 * warpsPerHead;
                int gridX = (seq + qTile - 1) / qTile;
                long fn;
                if (kvHalf) {
                    fn = attentionKeyTile == 16 ? cuda.fnAttentionPrefillMmaMw16F16()
                            : attentionKeyTile == 64 ? cuda.fnAttentionPrefillMmaMw64F16()
                            : cuda.fnAttentionPrefillMmaMwF16();
                } else {
                    fn = attentionKeyTile == 16 ? cuda.fnAttentionPrefillMmaMw16()
                            : attentionKeyTile == 64 ? cuda.fnAttentionPrefillMmaMw64()
                            : cuda.fnAttentionPrefillMmaMw();
                }
                cuda.launchRaw(fn, new long[]{qPtr, kvKLayer, kvVLayer, outPtr},
                        new int[]{seq, heads, kvHeads, headDim, capacity, pos0,
                                Float.floatToIntBits(attentionScale)},
                        gridX, kvHeads, totalWarps * 32, 1,
                        cuda.multiWarpAttentionSharedBytes(totalWarps, attentionKeyTile));
                return;
            }
            // Flash Attention (MMA, m16n8k16), one warp per 16-query tile.
            int gridX = (seq + 15) / 16;
            cuda.launchRaw(cuda.fnAttentionPrefillMma(), new long[]{qPtr, kvKLayer, kvVLayer, outPtr},
                    new int[]{seq, heads, kvHeads, headDim, capacity, pos0,
                            Float.floatToIntBits(attentionScale)},
                    gridX, heads, 32, 1, 0);
            return;
        }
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

    /**
     * CUDA graph eligibility for the shared standard decode path. Anything not
     * covered by the captured dynamic-parameter kernels (profiling, DP4A opt-in,
     * unsupported head/quant shapes, disabled backend) explicitly falls back to
     * the existing direct launch sequence.
     */
    private boolean canUseDecodeGraph() {
        if (!cuda.cudaGraphsAvailable() || cuda.isKernelProfileEnabled()) return false;
        if (useDp4aAdd || useDp4aGate) return false;
        if (qPtr == null || qType == null || normPtr == null) return false;
        if (!(headDim > 0 && headDim <= 128 && (headDim % 32) == 0)) return false;
        if ((dModel & 1) != 0 || (kvDim & 1) != 0 || (headDim & 1) != 0 || (ropeDim & 1) != 0) return false;
        if (qType[0] != GgufQuant.GGML_TYPE_Q4_K && qType[0] != GgufQuant.GGML_TYPE_Q6_K) return false;
        int group = heads / kvHeads;
        return group >= 1 && group <= 4;
    }

    private void destroyDecodeGraphs(FusedSession s) {
        if (s.decodeGraphs.isEmpty()) return;
        for (DecodeGraph g : s.decodeGraphs.values()) {
            if (g.exec != 0L) {
                cuda.destroyGraph(g.exec);
                g.exec = 0L;
            }
        }
        s.decodeGraphs.clear();
    }

    private void decodeOne(FusedSession s, int token, int pos) {
        decodeOne(s, token, pos, false);
    }

    private void decodeOne(FusedSession s, int token, int pos, boolean withArgmax) {
        int splits = decodeSplitCount(pos + 1, heads / kvHeads);
        // Argmax mode is part of the captured graph topology: keep separate
        // executables for logits-only and sampled-token decode calls.
        int graphKey = splits | (withArgmax ? 0x1000000 : 0);
        if (canUseDecodeGraph()) {
            DecodeGraph graph = s.decodeGraphs.get(graphKey);
            if (graph == null) {
                // Upstream llama.cpp warmup: first call with new graph properties
                // executes directly; capture starts once properties are stable.
                s.decodeGraphs.put(graphKey, new DecodeGraph(splits, withArgmax));
                decodeOneLaunch(s, token, pos, false, splits, withArgmax);
                cuda.syncDevice();
                return;
            }
            if (graph.exec == 0L) {
                boolean capturing = false;
                try {
                    cuda.beginGraphCapture();
                    capturing = true;
                    decodeOneLaunch(s, token, pos, true, splits, withArgmax);
                    long exec = cuda.endGraphCapture();
                    capturing = false;
                    graph.exec = exec;
                    long paramsPtr = s.scratch + decodeParamsOffsetFloats * 4L;
                    cuda.launchDecodeGraph(exec, paramsPtr, token, pos);
                    cuda.syncDevice();
                    return;
                } catch (RuntimeException ex) {
                    if (capturing) {
                        cuda.abortGraphCapture();
                    }
                    cuda.disableCudaGraphs(ex.getMessage() == null ? ex.toString() : ex.getMessage());
                    s.decodeGraphs.remove(graphKey);
                    decodeOneLaunch(s, token, pos, false, splits, withArgmax);
                    cuda.syncDevice();
                    return;
                } catch (Error err) {
                    if (capturing) {
                        cuda.abortGraphCapture();
                    }
                    throw err;
                }
            }
            try {
                long paramsPtr = s.scratch + decodeParamsOffsetFloats * 4L;
                cuda.launchDecodeGraph(graph.exec, paramsPtr, token, pos);
                cuda.syncDevice();
                return;
            } catch (RuntimeException ex) {
                destroyDecodeGraphs(s);
                cuda.disableCudaGraphs(ex.getMessage() == null ? ex.toString() : ex.getMessage());
                decodeOneLaunch(s, token, pos, false, splits, withArgmax);
                cuda.syncDevice();
                return;
            }
        }
        decodeOneLaunch(s, token, pos, false, splits, withArgmax);
        cuda.syncDevice();
    }

    /**
     * Launches one decode token on the current stream without synchronizing.
     * When {@code dynamicParams} is true the three position-dependent kernels
     * read [token, pos] from the fixed device params block so the captured graph
     * arguments remain immutable across replays.
     */
    private void decodeOneLaunch(FusedSession s, int token, int pos,
                                 boolean dynamicParams, int splits, boolean withArgmax) {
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
        long paramsPtr = s.scratch + decodeParamsOffsetFloats * 4L;
        long yqPtr = s.scratch + mmvqOffsetFloats * 4L;

        // embedding (dequantized on-device from the token_embd weight)
        int grid = (dModel + BLOCK - 1) / BLOCK;
        if (dynamicParams) {
            cuda.launchRaw(cuda.fnEmbeddingDyn(), new long[]{qPtr[0], x, paramsPtr},
                    new int[]{dModel, qType[0]}, grid, 1, BLOCK, 1, 0);
        } else {
            cuda.launchRaw(cuda.fnEmbedding(), new long[]{qPtr[0], x},
                    new int[]{token, dModel, qType[0]}, grid, 1, BLOCK, 1, 0);
        }

        for (int layer = 0; layer < numBlocks; layer++) {
            int tq = 1 + layer * 7;

            long qBias = biasPtr[3 * layer];
            long kBias = biasPtr[3 * layer + 1];
            long vBias = biasPtr[3 * layer + 2];
            long qNorm = qkNormPtr[2 * layer];
            long kNorm = qkNormPtr[2 * layer + 1];
            boolean applyQkNorm = qkNorm && qNorm != 0L && kNorm != 0L;

            // attention norm + fused QKV projection + optional bias/QK norm/RoPE
            rmsnorm(x, normPtr[2 * layer], xn);
            if (dynamicParams) {
                qkvGemvDyn(xn, qPtr[tq + 0], qType[tq + 0], qPtr[tq + 1], qType[tq + 1],
                        qPtr[tq + 2], qType[tq + 2], q, k, v, dModel, dModel, kvDim, paramsPtr,
                        qBias, kBias, vBias, applyQkNorm, qNorm, kNorm);
            } else {
                qkvGemv(xn, qPtr[tq + 0], qType[tq + 0], qPtr[tq + 1], qType[tq + 1],
                        qPtr[tq + 2], qType[tq + 2], q, k, v, dModel, dModel, kvDim, pos,
                        qBias, kBias, vBias, applyQkNorm, qNorm, kNorm);
            }

            long kvLayerBytes = (long) kvHeads * s.capacity * headDim * kvElementBytes;
            long kvKLayer = s.kvK + (long) layer * kvLayerBytes;
            long kvVLayer = s.kvV + (long) layer * kvLayerBytes;
            if (dynamicParams) {
                attentionDyn(kvKLayer, kvVLayer, k, v, q, attn, pos, s.capacity,
                        s.scratch + decodePartialOffsetFloats * 4L,
                        s.scratch + decodeMlOffsetFloats * 4L, paramsPtr, splits);
            } else {
                attention(kvKLayer, kvVLayer, k, v, q, attn, pos, s.capacity,
                        s.scratch + decodePartialOffsetFloats * 4L,
                        s.scratch + decodeMlOffsetFloats * 4L);
            }

            int tO = qType[tq + 3];
            if (mmvqSupported(tO, dModel)) {
                quantizeMmvq(attn, dModel, yqPtr);
                launchMmvqGemv(yqPtr, qPtr[tq + 3], tO, x, dModel, dModel, true);
            } else {
                gemvAdd(attn, qPtr[tq + 3], tO, x, dModel, dModel, qx, sx, off);
            }

            // ffn norm + fused gate/up/SiLU + residual-accumulating down projection
            int tG = qType[tq + 4], tU = qType[tq + 5];
            if (tG == tU && mmvqSupported(tG, dModel)) {
                rmsnorm(x, normPtr[2 * layer + 1], xn);
                quantizeMmvq(xn, dModel, yqPtr);
                launchMmvqGateUp(yqPtr, qPtr[tq + 4], qPtr[tq + 5], tG, h, dModel, dff);
            } else {
                rmsnorm(x, normPtr[2 * layer + 1], xn);
                gateUpSilu(xn, qPtr[tq + 4], tG, qPtr[tq + 5], tU,
                        h, dModel, dff, qx, sx, off);
            }
            int tD = qType[tq + 6];
            if (mmvqSupported(tD, dff)) {
                quantizeMmvq(h, dff, yqPtr);
                launchMmvqGemv(yqPtr, qPtr[tq + 6], tD, x, dff, dModel, true);
            } else {
                gemvAdd(h, qPtr[tq + 6], tD, x, dff, dModel, qx, sx, off);
            }
        }

        // output norm + explicit (or tied fallback) output projection
        rmsnorm(x, normPtr[2 * numBlocks], xn);
        long logitsPtr = s.scratch + logitsOffsetFloats * 4L;
        if (mmvqSupported(outputType, dModel)) {
            quantizeMmvq(xn, dModel, yqPtr);
            launchMmvqGemv(yqPtr, outputPtr, outputType, logitsPtr, dModel, vocab, false);
        } else {
            gemv(xn, outputPtr, outputType, logitsPtr, dModel, vocab);
        }
        if (outputBiasPtr != 0L) {
            addBiasVec(logitsPtr, outputBiasPtr, vocab);
        }
        if (withArgmax) {
            launchArgmax(s);
        }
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

    private boolean mmvqSupported(int wType, int in) {
        if (!useMmvq || in <= 0 || (in & 255) != 0) return false;
        int blocks = in >> 8;
        if (wType == GgufQuant.GGML_TYPE_Q4_K) return blocks >= 8;
        if (wType == GgufQuant.GGML_TYPE_Q6_K) return blocks >= 4;
        return false;
    }

    private void quantizeMmvq(long xPtr, int in, long yqPtr) {
        int grid = in >> 8;
        cuda.launchRaw(cuda.fnQuantizeQ8_1Decode(), new long[]{xPtr, yqPtr},
                new int[]{in}, grid, 1, 256, 1, 0);
    }

    private void launchMmvqGemv(long yqPtr, long wPtr, int wType, long yPtr,
                                int in, int out, boolean add) {
        long fn;
        if (wType == GgufQuant.GGML_TYPE_Q4_K) {
            fn = add ? cuda.fnMmvqQ4KAdd() : cuda.fnMmvqQ4K();
        } else {
            fn = add ? cuda.fnMmvqQ6KAdd() : cuda.fnMmvqQ6K();
        }
        cuda.launchRaw(fn, new long[]{yqPtr, wPtr, yPtr},
                new int[]{in, out}, out, 1, 128, 1, 0);
    }

    private void launchMmvqGateUp(long yqPtr, long wgPtr, long wuPtr, int wType,
                                  long hPtr, int in, int out) {
        long fn = wType == GgufQuant.GGML_TYPE_Q4_K
                ? cuda.fnMmvqGateUpSiluQ4K() : cuda.fnMmvqGateUpSiluQ6K();
        cuda.launchRaw(fn, new long[]{yqPtr, wgPtr, wuPtr, hPtr},
                new int[]{in, out}, out, 1, 128, 1, 0);
    }

    private void quantizeQ8(long xPtr, int n, long qxPtr, long sxPtr, long offPtr) {
        int chunks = n / 32;
        int grid = (chunks + 7) / 8;
        cuda.launchRaw(cuda.fnQuantizeQ8(), new long[]{xPtr, qxPtr, sxPtr, offPtr},
                new int[]{n}, grid, 1, BLOCK, 1, 0);
    }

    private void qkvGemv(long xPtr, long wq, int tq, long wk, int tk, long wv, int tv,
                         long qPtrOut, long kPtrOut, long vPtrOut,
                         int in, int outQ, int outK, int pos,
                         long qBias, long kBias, long vBias,
                         boolean applyQkNorm, long qNorm, long kNorm) {
        int effectiveRopeDim = applyQkNorm ? 0 : ropeDim;
        if ((outQ & 1) == 0 && (outK & 1) == 0 && (headDim & 1) == 0 && (effectiveRopeDim & 1) == 0) {
            int totalRows = outQ + 2 * outK;
            int grid = ((totalRows / 2) + 7) / 8;
            cuda.launchRaw(cuda.fnQkvRopeFused(),
                    new long[]{xPtr, wq, wk, wv, qBias, kBias, vBias, qPtrOut, kPtrOut, vPtrOut},
                    new int[]{in, outQ, outK, tq, tk, tv, headDim, effectiveRopeDim,
                            Float.floatToIntBits(config().ropeTheta()),
                            Float.floatToIntBits(config().ropeFreqScale()), pos},
                    grid, 1, BLOCK, 1, 0);
            if (applyQkNorm) {
                rmsnormHeads(qPtrOut, kPtrOut, qNorm, kNorm, 1);
                ropeDual(qPtrOut, kPtrOut, pos);
            }
            return;
        }
        if (applyQkNorm) {
            gemvWarp(xPtr, wq, tq, qPtrOut, in, outQ);
            gemvWarp(xPtr, wk, tk, kPtrOut, in, outK);
            gemvWarp(xPtr, wv, tv, vPtrOut, in, outK);
            if (qBias != 0L || kBias != 0L || vBias != 0L) {
                addQkvBias(qPtrOut, kPtrOut, vPtrOut, qBias, kBias, vBias, 1);
            }
            rmsnormHeads(qPtrOut, kPtrOut, qNorm, kNorm, 1);
            ropeDual(qPtrOut, kPtrOut, pos);
            return;
        }
        if (tq == tk && tk == tv && (tq == GgufQuant.GGML_TYPE_Q4_K || tq == GgufQuant.GGML_TYPE_Q6_K)) {
            long fn = tq == GgufQuant.GGML_TYPE_Q4_K ? cuda.fnGemvQ4KQkv() : cuda.fnGemvQ6KQkv();
            int totalRows = outQ + outK + outK;
            int grid = (totalRows + 7) / 8;
            cuda.launchRaw(fn, new long[]{xPtr, wq, wk, wv, qPtrOut, kPtrOut, vPtrOut},
                    new int[]{in, outQ, outK, outK}, grid, 1, BLOCK, 1, 0);
            if (qBias != 0L || kBias != 0L || vBias != 0L) {
                addQkvBias(qPtrOut, kPtrOut, vPtrOut, qBias, kBias, vBias, 1);
            }
            ropeDual(qPtrOut, kPtrOut, pos);
            return;
        }
        gemvWarp(xPtr, wq, tq, qPtrOut, in, outQ);
        gemvWarp(xPtr, wk, tk, kPtrOut, in, outK);
        gemvWarp(xPtr, wv, tv, vPtrOut, in, outK);
        if (qBias != 0L || kBias != 0L || vBias != 0L) {
            addQkvBias(qPtrOut, kPtrOut, vPtrOut, qBias, kBias, vBias, 1);
        }
        ropeDual(qPtrOut, kPtrOut, pos);
    }

    private void qkvGemvDyn(long xPtr, long wq, int tq, long wk, int tk, long wv, int tv,
                            long qPtrOut, long kPtrOut, long vPtrOut,
                            int in, int outQ, int outK, long paramsPtr,
                            long qBias, long kBias, long vBias,
                            boolean applyQkNorm, long qNorm, long kNorm) {
        int effectiveRopeDim = applyQkNorm ? 0 : ropeDim;
        int totalRows = outQ + 2 * outK;
        int grid = ((totalRows / 2) + 7) / 8;
        cuda.launchRaw(cuda.fnQkvRopeFusedDyn(),
                new long[]{xPtr, wq, wk, wv, qBias, kBias, vBias,
                        qPtrOut, kPtrOut, vPtrOut, paramsPtr},
                new int[]{in, outQ, outK, tq, tk, tv, headDim, effectiveRopeDim,
                        Float.floatToIntBits(config().ropeTheta()),
                        Float.floatToIntBits(config().ropeFreqScale())},
                grid, 1, BLOCK, 1, 0);
        if (applyQkNorm) {
            rmsnormHeads(qPtrOut, kPtrOut, qNorm, kNorm, 1);
            ropeDualDyn(qPtrOut, kPtrOut, paramsPtr);
        }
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

    private void ropeDualDyn(long qPtr, long kPtr, long paramsPtr) {
        if (ropeDim <= 0) {
            return;
        }
        int pairs = (heads + kvHeads) * (ropeDim / 2);
        int grid = (pairs + BLOCK - 1) / BLOCK;
        cuda.launchRaw(cuda.fnRopeLlamaDualDyn(), new long[]{qPtr, kPtr, paramsPtr},
                new int[]{dModel, kvDim, headDim, ropeDim,
                        Float.floatToIntBits(config().ropeTheta()),
                        Float.floatToIntBits(config().ropeFreqScale())},
                grid, 1, BLOCK, 1, 0);
    }

    private void addQkvBias(long qPtr, long kPtr, long vPtr,
                            long qBias, long kBias, long vBias, int seq) {
        long total = (long) seq * (dModel + 2L * kvDim);
        int grid = (int) Math.min(Integer.MAX_VALUE, (total + BLOCK - 1) / BLOCK);
        cuda.launchRaw(cuda.fnAddQkvBiasBatch(),
                new long[]{qPtr, kPtr, vPtr, qBias, kBias, vBias},
                new int[]{seq, dModel, kvDim}, grid, 1, BLOCK, 1, 0);
    }

    private void rmsnormHeads(long qPtr, long kPtr, long qWeight, long kWeight, int seq) {
        int warps = seq * (heads + kvHeads);
        int grid = (warps + 7) / 8;
        cuda.launchRaw(cuda.fnRmsnormHeadsBatch(),
                new long[]{qPtr, kPtr, qWeight, kWeight},
                new int[]{seq, heads, kvHeads, headDim,
                        Float.floatToIntBits(config().normEps())},
                grid, 1, BLOCK, 1, 0);
    }

    private void maybeRmsnormHeads(long qPtr, long kPtr, int layer, int seq) {
        long qWeight = qkNormPtr[2 * layer];
        long kWeight = qkNormPtr[2 * layer + 1];
        if (qWeight != 0L && kWeight != 0L) {
            rmsnormHeads(qPtr, kPtr, qWeight, kWeight, seq);
        }
    }

    private void addBiasVec(long yPtr, long biasPtr, int n) {
        int grid = (n + BLOCK - 1) / BLOCK;
        cuda.launchRaw(cuda.fnAddBiasVec(), new long[]{yPtr, biasPtr}, new int[]{n},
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

    private int decodeSplitCount(int kvLen, int group) {
        if (!kvHalf || group < 1 || group > 4 || headDim > 128 || headDim % 32 != 0) {
            return 1;
        }
        if (kvLen < decodeSplitMinLen) {
            return 1;
        }
        // Upstream flash_attn_ext chooses its KV split (parallel_blocks) from
        // device occupancy and wave efficiency. On sm_120 ENR's 512-thread
        // grouped decode kernel needs ~2 waves at 4K-8K and ~4 waves at
        // 16K-32K to avoid tail/idle-SM loss; scale the target block count
        // with the runtime-reported SM count rather than a fixed GPU constant.
        int targetBlocks = decodeSplitTargetBlocks;
        if (kvLen >= 16384) {
            targetBlocks = decodeSplitLongBlocks > 0
                    ? decodeSplitLongBlocks
                    : Math.max(decodeSplitTargetBlocks, 4 * Math.max(1, cuda.smCount()));
        }
        int desired = Math.max(1, Math.min(decodeMaxSplits,
                (targetBlocks + kvHeads - 1) / Math.max(1, kvHeads)));
        int maxByKeys = Math.max(1, kvLen / 32);
        return Math.max(1, Math.min(desired, maxByKeys));
    }

    private void attention(long kvKLayer, long kvVLayer, long kNewPtr, long vNewPtr,
                           long qPtr, long outPtr, int pos, int capacity,
                           long partialPtr, long mlPtr) {
        int kvLen = pos + 1;
        int group = heads / kvHeads;
        int splits = decodeSplitCount(kvLen, group);
        if (splits > 1) {
            long fn = group == 1 ? cuda.fnAttentionDecodeSplitG1()
                    : group == 2 ? cuda.fnAttentionDecodeSplitG2()
                    : group == 3 ? cuda.fnAttentionDecodeSplitG3()
                    : cuda.fnAttentionDecodeSplitG4();
            int nwarps = 16;
            int shared = (group * nwarps * 2 + group * nwarps * (headDim + 1)) * 4;
            cuda.launchRaw(fn,
                    new long[]{qPtr, kNewPtr, vNewPtr, kvKLayer, kvVLayer, partialPtr, mlPtr},
                    new int[]{heads, kvHeads, headDim, kvLen, capacity, splits,
                            Float.floatToIntBits(attentionScale)},
                    kvHeads, splits, nwarps * 32, 1, shared);
            cuda.launchRaw(cuda.fnAttentionDecodeCombine(),
                    new long[]{partialPtr, mlPtr, outPtr},
                    new int[]{heads, headDim, splits},
                    heads, 1, 128, 1, 0);
            return;
        }
        if (headDim <= 128 && headDim % 32 == 0) {
            final int decodeBlock = 1024;
            final int warps = decodeBlock / 32;
            int shared = (warps * (headDim + 1) + 2 * warps) * 4;
            long fn = kvHalf ? cuda.fnAttentionDecodeWarpsF16() : cuda.fnAttentionDecodeWarps();
            cuda.launchRaw(fn,
                    new long[]{qPtr, kNewPtr, vNewPtr, kvKLayer, kvVLayer, outPtr},
                    new int[]{heads, kvHeads, headDim, kvLen, capacity,
                            Float.floatToIntBits(attentionScale)},
                    heads, 1, decodeBlock, 1, shared);
            return;
        }
        kvAppend(kvKLayer, kvVLayer, kNewPtr, vNewPtr, capacity, pos);
        int shared = (BLOCK + headDim) * 4;
        cuda.launchRaw(cuda.fnAttentionDecode(), new long[]{qPtr, kvKLayer, kvVLayer, outPtr},
                new int[]{heads, kvHeads, headDim, kvLen, capacity,
                        Float.floatToIntBits(attentionScale)},
                heads, 1, BLOCK, 1, shared);
    }

    private void attentionDyn(long kvKLayer, long kvVLayer, long kNewPtr, long vNewPtr,
                              long qPtr, long outPtr, int pos, int capacity,
                              long partialPtr, long mlPtr, long paramsPtr, int splits) {
        int group = heads / kvHeads;
        if (splits > 1) {
            long fn = group == 1 ? cuda.fnAttentionDecodeSplitG1Dyn()
                    : group == 2 ? cuda.fnAttentionDecodeSplitG2Dyn()
                    : group == 3 ? cuda.fnAttentionDecodeSplitG3Dyn()
                    : cuda.fnAttentionDecodeSplitG4Dyn();
            int nwarps = 16;
            int shared = (group * nwarps * 2 + group * nwarps * (headDim + 1)) * 4;
            cuda.launchRaw(fn,
                    new long[]{qPtr, kNewPtr, vNewPtr, kvKLayer, kvVLayer, partialPtr, mlPtr, paramsPtr},
                    new int[]{heads, kvHeads, headDim, capacity, splits,
                            Float.floatToIntBits(attentionScale)},
                    kvHeads, splits, nwarps * 32, 1, shared);
            cuda.launchRaw(cuda.fnAttentionDecodeCombine(),
                    new long[]{partialPtr, mlPtr, outPtr},
                    new int[]{heads, headDim, splits},
                    heads, 1, 128, 1, 0);
            return;
        }
        final int decodeBlock = 1024;
        final int warps = decodeBlock / 32;
        int shared = (warps * (headDim + 1) + 2 * warps) * 4;
        long fn = kvHalf ? cuda.fnAttentionDecodeWarpsF16Dyn() : cuda.fnAttentionDecodeWarpsDyn();
        cuda.launchRaw(fn,
                new long[]{qPtr, kNewPtr, vNewPtr, kvKLayer, kvVLayer, outPtr, paramsPtr},
                new int[]{heads, kvHeads, headDim, capacity,
                        Float.floatToIntBits(attentionScale)},
                heads, 1, decodeBlock, 1, shared);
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
        final java.util.Map<Integer, DecodeGraph> decodeGraphs = new java.util.HashMap<>();
    }

    /** One captured executable graph for a stable decode phase (splits + argmax key). */
    private static final class DecodeGraph {
        final int splits;
        final boolean withArgmax;
        long exec;
        DecodeGraph(int splits, boolean withArgmax) {
            this.splits = splits;
            this.withArgmax = withArgmax;
        }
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
        return (long) numBlocks * kvHeads * capacity * headDim * kvElementBytes;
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
        // Graphs capture KV pointers/capacity and scratch-based RVAs; any KV
        // reallocation invalidates every cached executable for this session.
        destroyDecodeGraphs(session);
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
                long headBlockBytes = (long) session.capacity * headDim * kvElementBytes;
                long newHeadBlockBytes = (long) newCap * headDim * kvElementBytes;
                long oldStride = (long) kvHeads * session.capacity * headDim * kvElementBytes;
                long newStride = (long) kvHeads * newCap * headDim * kvElementBytes;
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
            destroyDecodeGraphs(session);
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
            embWeight = weights().quantizedWeight(layout.tokenEmbedding());
            qPtr[0] = cuda.quantizedWeightDevicePtr(embWeight);
            qType[0] = embWeight.ggmlType();
            for (int b = 0; b < numBlocks; b++) {
                int base = 1 + b * 7;
                java.util.List<String> projections = layout.projectionTensors(b);
                for (int i = 0; i < projections.size(); i++) {
                    setTensor(qPtr, qType, base + i, projections.get(i));
                }
            }

            long outPtr;
            int outType;
            if (config().embeddingTied() || layout.outputWeight() == null) {
                outPtr = qPtr[0];
                outType = qType[0];
            } else {
                QuantizedWeight outWeight = weights().quantizedWeight(layout.outputWeight());
                outPtr = cuda.quantizedWeightDevicePtr(outWeight);
                outType = outWeight.ggmlType();
            }

            long[] normPtr = new long[2 * numBlocks + 1];
            long[] biasPtr = new long[3 * numBlocks];
            long[] qkNormPtr = new long[2 * numBlocks];
            for (int b = 0; b < numBlocks; b++) {
                // Stable model norm arrays: cache in the backend's device cache
                // (uploadStableFloats) so unload/close frees them with the weight
                // cache instead of leaking raw allocations per load cycle.
                normPtr[2 * b] = cuda.uploadStableFloats(weights().get(layout.attentionNorm(b)).data());
                normPtr[2 * b + 1] = cuda.uploadStableFloats(weights().get(layout.ffnNorm(b)).data());
                biasPtr[3 * b] = uploadOptionalStable(layout.attentionQBias(b));
                biasPtr[3 * b + 1] = uploadOptionalStable(layout.attentionKBias(b));
                biasPtr[3 * b + 2] = uploadOptionalStable(layout.attentionVBias(b));
                qkNormPtr[2 * b] = uploadOptionalStable(layout.attentionQNorm(b));
                qkNormPtr[2 * b + 1] = uploadOptionalStable(layout.attentionKNorm(b));
            }
            normPtr[2 * numBlocks] = cuda.uploadStableFloats(weights().get(layout.outputNorm()).data());
            long outBias = uploadOptionalStable(layout.outputBias());

            this.qPtr = qPtr;
            this.qType = qType;
            this.normPtr = normPtr;
            this.biasPtr = biasPtr;
            this.qkNormPtr = qkNormPtr;
            this.outputPtr = outPtr;
            this.outputType = outType;
            this.outputBiasPtr = outBias;
            this.prepared = true;
        }
    }

    private void setTensor(long[] qPtr, int[] qType, int index, String name) {
        QuantizedWeight w = weights().quantizedWeight(name);
        qPtr[index] = cuda.quantizedWeightDevicePtr(w);
        qType[index] = w.ggmlType();
    }

    private long uploadOptionalStable(String name) {
        if (name == null) {
            return 0L;
        }
        var tensor = weights().getOptional(name);
        return tensor == null ? 0L : cuda.uploadStableFloats(tensor.data());
    }

    // ---- compatibility ----

    /** Returns {@code null} when the fused path is usable, otherwise the reason it is not. */
    private static String computeFallbackReason(TransformerConfig config, ModelWeights weights,
                                                ComputeBackend backend, DenseTransformerLayout layout) {
        if (!(backend instanceof CudaBackend cuda)) {
            return "CUDA backend not selected";
        }
        if (!cuda.deviceInfo().available()) {
            return "CUDA device unavailable";
        }
        if (!config.usesRope()) {
            return "non-RoPE positional encoding";
        }
        if (config.dModel() % 256 != 0 || config.dff() % 256 != 0) {
            return "dModel/dff not a multiple of 256";
        }
        if (config.headDim() <= 0 || config.headDim() > 128 || config.numKvHeads() <= 0
                || config.numHeads() % config.numKvHeads() != 0) {
            return "invalid grouped-query head configuration";
        }
        if ((config.numKvHeads() * config.headDim()) % 256 != 0) {
            return "KV projection width not a multiple of 256 for fused K-quant kernels";
        }
        if (!isQuantized(weights, layout.tokenEmbedding())) {
            return "non-Q4_K/Q6_K weights";
        }
        if (!config.embeddingTied()) {
            String outputWeight = layout.outputWeight() == null ? "output.weight" : layout.outputWeight();
            if (!isQuantized(weights, outputWeight)) {
                return "non-Q4_K/Q6_K output weight (" + outputWeight + ")";
            }
        }
        int numBlocks = config.numBlocks();
        for (int b = 0; b < numBlocks; b++) {
            for (String t : layout.projectionTensors(b)) {
                if (!isQuantized(weights, t)) {
                    return "non-Q4_K/Q6_K weights (" + t + ")";
                }
            }
            boolean hasQNorm = hasOptional(weights, layout.attentionQNorm(b));
            boolean hasKNorm = hasOptional(weights, layout.attentionKNorm(b));
            if (hasQNorm != hasKNorm) {
                return "incomplete Q/K norm tensors";
            }
        }
        return null;
    }

    private static boolean hasOptional(ModelWeights weights, String name) {
        return name != null && weights.getOptional(name) != null;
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
