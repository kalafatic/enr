package ai.enr.runtime;

import ai.enr.compute.ComputeBackend;
import ai.enr.compute.cuda.CudaBackend;
import ai.enr.compute.cuda.ExecutionMode;
import ai.enr.compute.cuda.KernelOp;
import ai.enr.compute.cuda.KernelQuery;
import ai.enr.compute.cuda.KernelSelection;
import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.inference.KVCache;
import ai.enr.inference.KvCachePrecision;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.Transformer;
import ai.enr.inference.TransformerConfig;
import ai.enr.inference.arch.DenseTransformerLayout;
import ai.enr.inference.arch.DenseTransformerSpec;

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
 * device kernels (non-RoPE positioning, invalid head/dimension geometry,
 * incomplete Q/K norm tensors, non-Q4_K/Q6_K weights, or an unsupported output
 * projection weight). The layout contract supplies optional attention/output
 * biases, per-head Q/K RMSNorm, NEOX RoPE pairing, and the explicit output
 * projection weight; those differences are consumed generically rather than
 * branched by model family.</p>
 */
public final class GpuTransformer extends Transformer {

    private static final int BLOCK = 256;
    private static final java.util.logging.Logger LOG =
            java.util.logging.Logger.getLogger(GpuTransformer.class.getName());

    private final CudaBackend cuda;
    private final DenseTransformerLayout layout;
    private final DenseTransformerSpec denseSpec;
    private final boolean extended;
    private final boolean fused;
    private final String fallbackReason;
    /** Qwen3-style per-head Q/K RMSNorm before RoPE, declared by the layout. */
    private final boolean qkNorm;
    /** Qwen2/Qwen3 NEOX half-split RoPE pairing, declared by the layout. */
    private final boolean neoxRope;
    private final int numBlocks;
    private final int dModel;
    private final int heads;
    private final int kvHeads;
    private final int headDim;
    private final int kvDim;
    private final int qWidth;
    private final int dff;
    private final int vocab;
    private final int ropeDim;
    private final float attentionScale;
    private final long xOffsetFloats;
    private final long xnOffsetFloats;
    private final long qOffsetFloats;
    private final long kOffsetFloats;
    private final long vOffsetFloats;
    private final long attnOffsetFloats;
    private final long gateOffsetFloats;
    private final long upOffsetFloats;
    private final long hOffsetFloats;
    private final long auxOffsetFloats;
    // Extended dense-path device pointers (all 0 when a tensor is absent).
    private volatile long[] normBiasPtr;
    private volatile long[] attnPostNormPtr;
    private volatile long[] attnPostNormBiasPtr;
    private volatile long[] ffnPostNormPtr;
    private volatile long[] ffnPostNormBiasPtr;
    private volatile long[] attnOutBiasPtr;
    private volatile long[] ffnGateBiasPtr;
    private volatile long[] ffnUpBiasPtr;
    private volatile long[] ffnDownBiasPtr;
    private volatile boolean[] fusedQkvLayer;
    private volatile boolean[] fusedGateUpLayer;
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
    /** Diagnostic-only layer capture (guarded by gpuLock; null during production work). */
    private boolean diagnosticCaptureEnabled;
    private float[][] diagnosticBatchedLayers;
    private float[][] diagnosticSequentialLayers;
    private int diagnosticSequentialToken = -1;
    private final boolean useDp4aGate = Boolean.parseBoolean(
            System.getProperty("enr.dp4a.gate", System.getenv().getOrDefault("ENR_DP4A_GATE", "false")));
    private final boolean useDp4aAdd = Boolean.parseBoolean(
            System.getProperty("enr.dp4a.add", System.getenv().getOrDefault("ENR_DP4A_ADD", "false")));
    // Decode MMVQ (llama.cpp MMVQ port: Q8_1 activation + dp4a Q4_K/Q6_K
    // matvec, generic 4-warp/1-row config, fused gate/up+SiLU).
    private final boolean useMmvq = Boolean.parseBoolean(
            System.getProperty("enr.decode.mmvq",
                    System.getenv().getOrDefault("ENR_DECODE_MMVQ", "true")));
    // Extended path uses exact quantized GEMV output projection by default so
    // batched prefill and token-by-token decode share identical logits math.
    // Opt-in legacy A/B switch: -Denr.extended.output.mmvq=true.
    private final boolean useExtendedOutputMmvq = Boolean.parseBoolean(
            System.getProperty("enr.extended.output.mmvq", "false"));
    // Exact FP32 batch GEMV cut-in for small extended prefill steps (<=16 tokens):
    // avoids full-matrix FP16 dequantization on typical short prompts and matches
    // the exact token-by-token decode arithmetic. Reuses existing
    // gemv_q4_k_batch/q6_k_batch kernels. Set -1 to force FP16-MMA for all steps.
    private final int extendedExactBatchMaxSeq = Integer.getInteger(
            "enr.prefill.extended.exact.maxseq", 16);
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
    /**
     * Effective MMQ-MMA prefill switch for this instance. The extended dense
     * path defaults to the exact FP16-MMA prefill path to keep logits tightly
     * aligned with the CPU reference across LayerNorm/GeGLU/ReLU²/SWA
     * architectures; set {@code -Denr.prefill.mmq.mma.extended=true} to opt
     * into the INT8-activation MMQ MMA approximation there as well. Standard
     * dense models keep the existing verified MMQ-MMA behavior unchanged.
     */
    private final boolean useMmqMmaEffective;
    private final int prefillChunkMax = Integer.getInteger("enr.prefill.chunk", 16384);

    public GpuTransformer(TransformerConfig config, ModelWeights weights, ComputeBackend backend) {
        this(config, weights, backend, DenseTransformerLayout.llama(), DenseTransformerSpec.standard());
    }

    public GpuTransformer(TransformerConfig config, ModelWeights weights, ComputeBackend backend,
                          DenseTransformerLayout layout) {
        this(config, weights, backend, layout, DenseTransformerSpec.standard());
    }

    public GpuTransformer(TransformerConfig config, ModelWeights weights, ComputeBackend backend,
                          DenseTransformerLayout layout, DenseTransformerSpec spec) {
        super(config, weights, backend, layout, spec);
        this.layout = layout == null ? DenseTransformerLayout.standard() : layout;
        DenseTransformerSpec effectiveSpec = spec == null ? DenseTransformerSpec.standard() : spec;
        this.denseSpec = effectiveSpec;
        this.qkNorm = this.layout.attentionQNorm(0) != null
                && this.layout.attentionKNorm(0) != null;
        this.neoxRope = this.layout.neoxRope();
        boolean extPath = needsExtendedPath(this.layout, effectiveSpec);
        if (!extPath && config.numHeads() * config.headDim() != config.dModel()) {
            extPath = true;
        }
        if (!extPath && hasExtendedQuantWeights(weights, this.layout, config)) {
            extPath = true;
        }
        this.extended = extPath;
        this.useMmqMmaEffective = useMmqMma
                && (!extPath || Boolean.getBoolean("enr.prefill.mmq.mma.extended"));
        this.fallbackReason = computeFallbackReason(config, weights, backend, this.layout, effectiveSpec);
        this.fused = fallbackReason == null;
        this.cuda = fused ? (CudaBackend) backend : null;
        this.numBlocks = config.numBlocks();
        this.dModel = config.dModel();
        this.heads = config.numHeads();
        this.kvHeads = config.numKvHeads();
        this.headDim = config.headDim();
        this.kvDim = kvHeads * headDim;
        this.qWidth = heads * headDim;
        this.dff = config.dff();
        this.vocab = config.vocabSize();
        this.ropeDim = Math.min(config.ropeDim(), headDim);
        this.attentionScale = effectiveSpec.effectiveAttentionScale(config.headDim());
        this.xOffsetFloats = 0L;
        this.xnOffsetFloats = dModel;
        this.qOffsetFloats = 2L * dModel;
        this.kOffsetFloats = qOffsetFloats + qWidth;
        this.vOffsetFloats = kOffsetFloats + kvDim;
        this.attnOffsetFloats = vOffsetFloats + kvDim;
        this.gateOffsetFloats = attnOffsetFloats + qWidth;
        this.upOffsetFloats = gateOffsetFloats + dff;
        this.hOffsetFloats = upOffsetFloats + dff;
        KvCachePrecision requestedPrecision = KvCachePrecision.parse(
                System.getProperty("enr.kv.precision",
                        System.getenv().getOrDefault("ENR_KV_PRECISION", "F16")));
        this.kvHalf = requestedPrecision.isHalf()
                && !this.extended
                && this.cuda != null
                && this.headDim == 128
                && this.useMmaAttention
                && this.attentionWarps > 1
                && this.cuda.supportsMultiWarpAttention(this.headDim, this.heads, this.kvHeads);
        this.kvElementBytes = this.kvHalf ? 2 : 4;
        this.logitsOffsetFloats = hOffsetFloats + dff;
        long maxDim = Math.max(Math.max(dModel, dff), Math.max(qWidth, kvDim));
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
        this.auxOffsetFloats = this.decodeArgmaxOffsetFloats + 1L;
        this.scratchFloats = this.auxOffsetFloats + dModel;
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
        if (extended) {
            prefillBatchedExtended(session, ids);
            return;
        }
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
            boolean legacyScratch = !useMmqMmaEffective;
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
            long mmqFixup = (useMmqMmaEffective && mmqBlocks > 0)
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
                            && useMmqMmaEffective && cuda.supportsMmqMma(tQ, dModel, n);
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
                    if (useMmqMmaEffective && cuda.supportsMmqMma(tO, dModel, n)) {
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
                            && useMmqMmaEffective && cuda.supportsMmqMma(tG, dModel, n);
                    if (shareGU) {
                        quantizeMmqBatch(tmp, dModel, n, dsG, xqMmq);
                    }
                    gemvBatchPrepared(tmp, qPtr[tq + 4], tG, gate, dModel, dff, n,
                            weightF16Scratch, xqQs, xqDs, xqMmq, shareGU ? dsG : -1, mmqFixup);
                    gemvBatchPrepared(tmp, qPtr[tq + 5], tU, up, dModel, dff, n,
                            weightF16Scratch, xqQs, xqDs, xqMmq, shareGU ? dsG : -1, mmqFixup);
                    if (useMmqMmaEffective && cuda.supportsMmqMma(tD, dff, n)) {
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
            cuda.syncDevice();
            session.pos = pos0 + ids.length;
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
        if (prequantDs4 >= 0 && useMmqMmaEffective && cuda.supportsMmqMma(wType, in, seq)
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
        if (useMmqMmaEffective && cuda.supportsMmqMma(wType, in, seq) && xqMmq != 0L) {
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

    /** Single-token projection dispatch for the extended dense path. */
    private void gemvWarpAny(long xPtr, long wPtr, int wType, long yPtr, int in, int out) {
        if (wType == GgufQuant.GGML_TYPE_Q8_0) {
            int grid = (out + 7) / 8;
            cuda.launchRaw(cuda.q8_0DecodeFunction(in, out),
                    new long[]{xPtr, wPtr, wPtr + (long) out * in, yPtr},
                    new int[]{in, out}, grid, 1, BLOCK, 1, 0);
            return;
        }
        if (wType == GgufQuant.GGML_TYPE_Q5_K) {
            int grid = (out + 7) / 8;
            cuda.launchRaw(cuda.fnGemvQ5KWarp(),
                    new long[]{xPtr, wPtr, yPtr}, new int[]{in, out},
                    grid, 1, BLOCK, 1, 0);
            return;
        }
        if (wType == GgufQuant.GGML_TYPE_Q2_K || wType == GgufQuant.GGML_TYPE_Q3_K) {
            int grid = (out + 7) / 8;
            cuda.launchRaw(cuda.fnGemvExtraWarp(),
                    new long[]{xPtr, wPtr, yPtr}, new int[]{in, out, wType},
                    grid, 1, BLOCK, 1, 0);
            return;
        }
        gemvWarp(xPtr, wPtr, wType, yPtr, in, out);
    }

    /** Batched projection dispatch for the extended dense path (Q4_K/Q6_K/Q8_0). */
    private void gemvBatchExtended(long xPtr, long wPtr, int wType, long yPtr,
                                   int in, int out, int seq, long weightF16Scratch,
                                   long xqQs, long xqDs, long xqMmq, long mmqFixup) {
        if (wType == GgufQuant.GGML_TYPE_Q8_0) {
            if (seq == 1) {
                gemvWarpAny(xPtr, wPtr, wType, yPtr, in, out);
                return;
            }
            int grid = (out + 7) / 8;
            cuda.launchRaw(cuda.q8_0BatchFunction(in, out, seq),
                    new long[]{xPtr, wPtr, wPtr + (long) out * in, yPtr},
                    new int[]{in, out, seq}, grid, 1, BLOCK, 1, 0);
            return;
        }
        if (wType == GgufQuant.GGML_TYPE_Q5_K) {
            if (seq == 1) {
                gemvWarpAny(xPtr, wPtr, wType, yPtr, in, out);
                return;
            }
            int grid = (out + 7) / 8;
            cuda.launchRaw(cuda.fnGemvQ5KBatch(),
                    new long[]{xPtr, wPtr, yPtr}, new int[]{in, out, seq},
                    grid, seq, BLOCK, 1, 0);
            return;
        }
        if (wType == GgufQuant.GGML_TYPE_Q2_K || wType == GgufQuant.GGML_TYPE_Q3_K) {
            if (seq == 1) {
                gemvWarpAny(xPtr, wPtr, wType, yPtr, in, out);
                return;
            }
            int grid = (out + 7) / 8;
            cuda.launchRaw(cuda.fnGemvExtraBatch(),
                    new long[]{xPtr, wPtr, yPtr}, new int[]{in, out, seq, wType},
                    grid, seq, BLOCK, 1, 0);
            return;
        }
        if (extendedExactBatchMaxSeq > 0 && seq <= extendedExactBatchMaxSeq
                && (in & 255) == 0
                && (wType == GgufQuant.GGML_TYPE_Q4_K || wType == GgufQuant.GGML_TYPE_Q6_K)) {
            long batch = wType == GgufQuant.GGML_TYPE_Q4_K
                    ? cuda.fnGemvQ4KBatch() : cuda.fnGemvQ6KBatch();
            int gridX = (out + 7) / 8;
            int gridY = (seq + 15) / 16;
            int shared = 16 * 256 * 4;
            cuda.launchRaw(batch, new long[]{xPtr, wPtr, yPtr},
                    new int[]{in, out, seq}, gridX, gridY, 256, 1, shared);
            return;
        }
        gemvBatch(xPtr, wPtr, wType, yPtr, in, out, seq,
                weightF16Scratch, xqQs, xqDs, xqMmq, mmqFixup);
    }

    private void ropeBatch(long bufPtr, int totalPerRow, int pos0, int seq) {
        ropeBatch(bufPtr, totalPerRow, pos0, seq, config().ropeTheta());
    }

    private void ropeBatch(long bufPtr, int totalPerRow, int pos0, int seq, float theta) {
        if (ropeDim <= 0 || seq <= 0) {
            return;
        }
        cuda.launchRaw(cuda.fnRopeLlamaBatch(), new long[]{bufPtr},
                new int[]{totalPerRow, headDim, ropeDim,
                        Float.floatToIntBits(theta),
                        Float.floatToIntBits(config().ropeFreqScale()), pos0, seq,
                        neoxRope ? 1 : 0},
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

    /**
     * Diagnostic/reference entry point for numerical-consistency investigation.
     * Returns the extended-path residual stream after embedding and after every
     * decoder layer, shaped {@code [numBlocks + 1][ids.length * dModel]}, using
     * either the batched prefill schedule or token-by-token decode schedule.
     * This is a diagnostic API only; production inference never calls it.
     */
    public float[][] forwardLayerSnapshots(int[] ids, KVCache kvCache, boolean batched) {
        if (!fused || !extended) {
            throw new UnsupportedOperationException(
                    "Layer snapshots require the fused extended dense path");
        }
        if (ids == null || ids.length == 0) {
            throw new IllegalArgumentException("Empty token sequence");
        }
        if (batched && ids.length > prefillChunkMax) {
            throw new IllegalArgumentException("Batched snapshots require ids.length <= "
                    + prefillChunkMax + ", got " + ids.length);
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
            float[][] snapshots = new float[numBlocks + 1][ids.length * dModel];
            if (batched) {
                diagnosticBatchedLayers = snapshots;
                diagnosticCaptureEnabled = true;
                try {
                    prefillBatchedExtended(session, ids);
                } finally {
                    diagnosticCaptureEnabled = false;
                    diagnosticBatchedLayers = null;
                }
            } else {
                diagnosticSequentialLayers = snapshots;
                try {
                    for (int t = 0; t < ids.length; t++) {
                        diagnosticSequentialToken = t;
                        decodeOneExtended(session, ids[t], session.pos++, false, false);
                    }
                    cuda.syncDevice();
                } finally {
                    diagnosticSequentialToken = -1;
                    diagnosticSequentialLayers = null;
                }
            }
            return snapshots;
        } finally {
            gpuLock.unlock();
        }
    }

    private void captureSequentialLayerRow(int layer, long xPtr) {
        if (diagnosticSequentialToken < 0 || diagnosticSequentialLayers == null) {
            return;
        }
        float[] row = cuda.downloadFloats(xPtr, dModel);
        System.arraycopy(row, 0, diagnosticSequentialLayers[layer],
                diagnosticSequentialToken * dModel, dModel);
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
        if (extended) {
            if (!(headDim > 0 && headDim <= 256)) return false;
            int t = qType[0];
            boolean embSupported = t == GgufQuant.GGML_TYPE_Q4_K
                    || t == GgufQuant.GGML_TYPE_Q6_K
                    || t == GgufQuant.GGML_TYPE_Q8_0
                    || t == GgufQuant.GGML_TYPE_Q5_K
                    || t == GgufQuant.GGML_TYPE_Q2_K
                    || t == GgufQuant.GGML_TYPE_Q3_K;
            if (!embSupported) return false;
            int group = heads / kvHeads;
            return group >= 1 && heads % kvHeads == 0;
        }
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

    // ---- spec-extended dense CUDA path ----

    private void rowNormBatch(long xPtr, long wPtr, long bPtr, long yPtr,
                              int rows, int mode) {
        cuda.launchRaw(cuda.fnRowNorm(), new long[]{xPtr, wPtr, bPtr, yPtr},
                new int[]{rows, dModel, Float.floatToIntBits(config().normEps()), mode},
                rows, 1, BLOCK, 1, 0);
    }

    private void gatedActivationBatch(long gPtr, long uPtr, long yPtr, int n, int mode) {
        cuda.launchRaw(cuda.fnGatedActivation(),
                new long[]{gPtr, uPtr, yPtr}, new int[]{n, mode},
                (n + BLOCK - 1) / BLOCK, 1, BLOCK, 1, 0);
    }

    private void inplaceActivationBatch(long xPtr, int n, int mode) {
        cuda.launchRaw(cuda.fnInplaceActivation(), new long[]{xPtr}, new int[]{n, mode},
                (n + BLOCK - 1) / BLOCK, 1, BLOCK, 1, 0);
    }

    private void addBiasBatch(long yPtr, long biasPtr, int rows, int dim) {
        cuda.launchRaw(cuda.fnAddBiasBatch(), new long[]{yPtr, biasPtr},
                new int[]{rows, dim}, rows, 1, Math.min(256, Math.max(32, dim)), 1, 0);
    }

    private void logitSoftcap(long yPtr, int n, float cap) {
        cuda.launchRaw(cuda.fnLogitSoftcap(), new long[]{yPtr},
                new int[]{n, Float.floatToIntBits(cap)},
                (n + BLOCK - 1) / BLOCK, 1, BLOCK, 1, 0);
    }

    private static int gatedActivationMode(DenseTransformerSpec.Activation act) {
        return switch (act) {
            case GEGLU -> 1;
            case RELU_SQUARED -> 2;
            default -> 0; // SWIGLU (and SILU with identity up)
        };
    }

    private static int inplaceActivationMode(DenseTransformerSpec.Activation act) {
        return switch (act) {
            case GELU, GEGLU -> 1;
            case RELU_SQUARED -> 2;
            default -> 0; // SILU / SWIGLU
        };
    }

    private void attentionDecodeExtended(long q, long k, long v, long kvKLayer, long kvVLayer,
                                         long out, int pos, int capacity, int window,
                                         float softcap, boolean dynamicParams, long paramsPtr) {
        int nwarps = BLOCK / 32;
        int shared = (nwarps * (headDim + 1) + 2 * nwarps) * 4;
        long fn = kvHalf
                ? (dynamicParams ? cuda.fnAttentionDecodeExtF16Dyn() : cuda.fnAttentionDecodeExtF16())
                : (dynamicParams ? cuda.fnAttentionDecodeExtDyn() : cuda.fnAttentionDecodeExt());
        if (dynamicParams) {
            cuda.launchRaw(fn, new long[]{q, k, v, kvKLayer, kvVLayer, out, paramsPtr},
                    new int[]{heads, kvHeads, headDim, capacity, window,
                            Float.floatToIntBits(attentionScale),
                            Float.floatToIntBits(softcap)},
                    heads, 1, BLOCK, 1, shared);
        } else {
            cuda.launchRaw(fn, new long[]{q, k, v, kvKLayer, kvVLayer, out},
                    new int[]{heads, kvHeads, headDim, pos + 1, capacity, window,
                            Float.floatToIntBits(attentionScale),
                            Float.floatToIntBits(softcap), pos},
                    heads, 1, BLOCK, 1, shared);
        }
    }

    private void attentionPrefillExtended(long q, long kvKLayer, long kvVLayer, long out,
                                          int seq, int capacity, int pos0,
                                          int window, float softcap) {
        cuda.launchRaw(cuda.fnAttentionPrefillExt(),
                new long[]{q, kvKLayer, kvVLayer, out},
                new int[]{seq, heads, kvHeads, headDim, capacity, pos0, window,
                        Float.floatToIntBits(attentionScale),
                        Float.floatToIntBits(softcap)},
                (seq + 7) / 8, heads, BLOCK, 1, 0);
    }

    private void decodeOneExtended(FusedSession s, int token, int pos,
                                   boolean dynamicParams, boolean withArgmax) {
        long x = s.scratch + xOffsetFloats * 4L;
        long xn = s.scratch + xnOffsetFloats * 4L;
        long q = s.scratch + qOffsetFloats * 4L;
        long k = s.scratch + kOffsetFloats * 4L;
        long v = s.scratch + vOffsetFloats * 4L;
        long attn = s.scratch + attnOffsetFloats * 4L;
        long gate = s.scratch + gateOffsetFloats * 4L;
        long up = s.scratch + upOffsetFloats * 4L;
        long h = s.scratch + hOffsetFloats * 4L;
        long aux = s.scratch + auxOffsetFloats * 4L;
        long qx = s.scratch + qxOffsetFloats * 4L;
        long sx = s.scratch + sxOffsetFloats * 4L;
        long off = s.scratch + offOffsetFloats * 4L;
        long paramsPtr = s.scratch + decodeParamsOffsetFloats * 4L;
        int normMode = denseSpec.normKind() == DenseTransformerSpec.NormKind.LAYER_NORM ? 1 : 0;
        float eps = config().normEps();

        int grid = (dModel + BLOCK - 1) / BLOCK;
        if (qType[0] == GgufQuant.GGML_TYPE_Q8_0) {
            if (dynamicParams) {
                cuda.launchRaw(cuda.fnEmbeddingQ8_0SplitDyn(), new long[]{qPtr[0], x, paramsPtr},
                        new int[]{dModel, vocab}, grid, 1, BLOCK, 1, 0);
            } else {
                cuda.launchRaw(cuda.fnEmbeddingQ8_0Split(), new long[]{qPtr[0], x},
                        new int[]{token, dModel, vocab}, grid, 1, BLOCK, 1, 0);
            }
        } else if (qType[0] == GgufQuant.GGML_TYPE_Q5_K) {
            if (dynamicParams) {
                cuda.launchRaw(cuda.fnEmbeddingQ5KDyn(), new long[]{qPtr[0], x, paramsPtr},
                        new int[]{dModel, vocab}, grid, 1, BLOCK, 1, 0);
            } else {
                cuda.launchRaw(cuda.fnEmbeddingQ5K(), new long[]{qPtr[0], x},
                        new int[]{token, dModel, vocab}, grid, 1, BLOCK, 1, 0);
            }
        } else if (qType[0] == GgufQuant.GGML_TYPE_Q2_K || qType[0] == GgufQuant.GGML_TYPE_Q3_K) {
            if (dynamicParams) {
                cuda.launchRaw(cuda.fnEmbeddingExtraDyn(), new long[]{qPtr[0], x, paramsPtr},
                        new int[]{dModel, qType[0]}, grid, 1, BLOCK, 1, 0);
            } else {
                cuda.launchRaw(cuda.fnEmbeddingExtra(), new long[]{qPtr[0], x},
                        new int[]{token, dModel, qType[0]}, grid, 1, BLOCK, 1, 0);
            }
        } else if (dynamicParams) {
            cuda.launchRaw(cuda.fnEmbeddingDyn(), new long[]{qPtr[0], x, paramsPtr},
                    new int[]{dModel, qType[0]}, grid, 1, BLOCK, 1, 0);
        } else {
            cuda.launchRaw(cuda.fnEmbedding(), new long[]{qPtr[0], x},
                    new int[]{token, dModel, qType[0]}, grid, 1, BLOCK, 1, 0);
        }
        if (denseSpec.embeddingScale() != 1.0f) {
            cuda.scaleDeviceInPlace(x, denseSpec.embeddingScale(), dModel);
        }
        captureSequentialLayerRow(0, x);

        for (int layer = 0; layer < numBlocks; layer++) {
            int tq = 1 + layer * 7;
            float theta = denseSpec.ropeThetaForLayer(layer, config().ropeTheta());
            int window = denseSpec.isSlidingWindowLayer(layer) ? denseSpec.slidingWindow() : 0;
            float softcap = denseSpec.attentionLogitSoftcap();

            rowNormBatch(x, normPtr[2 * layer], normBiasPtr[2 * layer], xn, 1, normMode);
            gemvWarpAny(xn, qPtr[tq], qType[tq], q, dModel, qWidth);
            gemvWarpAny(xn, qPtr[tq + 1], qType[tq + 1], k, dModel, kvDim);
            gemvWarpAny(xn, qPtr[tq + 2], qType[tq + 2], v, dModel, kvDim);
            long qBias = biasPtr[3 * layer];
            long kBias = biasPtr[3 * layer + 1];
            long vBias = biasPtr[3 * layer + 2];
            if (qBias != 0L || kBias != 0L || vBias != 0L) {
                addQkvBias(q, k, v, qBias, kBias, vBias, 1);
            }
            maybeRmsnormHeads(q, k, layer, 1);
            if (dynamicParams) {
                ropeDualDyn(q, k, paramsPtr, theta);
            } else {
                ropeDual(q, k, pos, theta);
            }

            long kvLayerBytes = (long) kvHeads * s.capacity * headDim * kvElementBytes;
            long kvKLayer = s.kvK + (long) layer * kvLayerBytes;
            long kvVLayer = s.kvV + (long) layer * kvLayerBytes;
            attentionDecodeExtended(q, k, v, kvKLayer, kvVLayer, attn, pos, s.capacity,
                    window, softcap, dynamicParams, paramsPtr);

            long outBias = attnOutBiasPtr[layer];
            boolean postAttn = attnPostNormPtr[layer] != 0L;
            gemvWarpAny(attn, qPtr[tq + 3], qType[tq + 3], aux, qWidth, dModel);
            if (outBias != 0L) addBiasVec(aux, outBias, dModel);
            if (postAttn) {
                rowNormBatch(aux, attnPostNormPtr[layer], attnPostNormBiasPtr[layer],
                        aux, 1, normMode);
            }
            addInplace(x, aux);

            boolean parallel = denseSpec.residualMode()
                    == DenseTransformerSpec.ResidualMode.PARALLEL_SHARED_NORM;
            if (!parallel) {
                rowNormBatch(x, normPtr[2 * layer + 1], normBiasPtr[2 * layer + 1],
                        xn, 1, normMode);
            }
            long upBias = ffnUpBiasPtr[layer];
            long downBias = ffnDownBiasPtr[layer];
            boolean postFfn = ffnPostNormPtr[layer] != 0L;
            long hPtr;
            switch (denseSpec.ffnKind()) {
                case PARALLEL_GATED, SEQUENTIAL_FUSED_GATE_UP -> {
                    gemvWarpAny(xn, qPtr[tq + 4], qType[tq + 4], gate, dModel, dff);
                    gemvWarpAny(xn, qPtr[tq + 5], qType[tq + 5], up, dModel, dff);
                    if (ffnGateBiasPtr[layer] != 0L) {
                        addBiasVec(gate, ffnGateBiasPtr[layer], dff);
                    }
                    if (upBias != 0L) addBiasVec(up, upBias, dff);
                    gatedActivationBatch(gate, up, h, dff,
                            gatedActivationMode(denseSpec.activation()));
                    hPtr = h;
                }
                case SEQUENTIAL_UP_DOWN -> {
                    gemvWarpAny(xn, qPtr[tq + 5], qType[tq + 5], up, dModel, dff);
                    if (upBias != 0L) addBiasVec(up, upBias, dff);
                    inplaceActivationBatch(up, dff, inplaceActivationMode(denseSpec.activation()));
                    hPtr = up;
                }
                default -> throw new IllegalStateException("Unknown FFN kind: " + denseSpec.ffnKind());
            }
            gemvWarpAny(hPtr, qPtr[tq + 6], qType[tq + 6], aux, dff, dModel);
            if (downBias != 0L) addBiasVec(aux, downBias, dModel);
            if (postFfn) {
                rowNormBatch(aux, ffnPostNormPtr[layer], ffnPostNormBiasPtr[layer],
                        aux, 1, normMode);
            }
            addInplace(x, aux);
            captureSequentialLayerRow(layer + 1, x);
        }

        rowNormBatch(x, normPtr[2 * numBlocks], normBiasPtr[2 * numBlocks], xn, 1, normMode);
        long logitsPtr = s.scratch + logitsOffsetFloats * 4L;
        // Extended decode uses exact quantized GEMV projections throughout its
        // residual stream; keep the output projection exact as well instead of
        // mixing the Q8_1-activation MMVQ approximation only at the logits,
        // which otherwise made prefill and decode logits diverge (~1e-2 relRms)
        // for Q4_K/Q6_K output weights.
        if (useExtendedOutputMmvq && mmvqSupported(outputType, dModel)) {
            long yqPtr = s.scratch + mmvqOffsetFloats * 4L;
            quantizeMmvq(xn, dModel, yqPtr);
            launchMmvqGemv(yqPtr, outputPtr, outputType, logitsPtr, dModel, vocab, false);
        } else {
            gemvWarpAny(xn, outputPtr, outputType, logitsPtr, dModel, vocab);
        }
        if (outputBiasPtr != 0L) addBiasVec(logitsPtr, outputBiasPtr, vocab);
        if (denseSpec.finalLogitSoftcap() > 0f) {
            logitSoftcap(logitsPtr, vocab, denseSpec.finalLogitSoftcap());
        }
        if (withArgmax) launchArgmax(s);
    }

    private void prefillBatchedExtended(FusedSession session, int[] ids) {
        final int chunkCap = Math.min(Math.max(1, prefillChunkMax), ids.length);
        long[] xBuf = new long[1], tmpBuf = new long[1], qBuf = new long[1],
                attnBuf = new long[1], auxBuf = new long[1], kBuf = new long[1],
                vBuf = new long[1], gateBuf = new long[1], upBuf = new long[1],
                hBuf = new long[1];
        long tokensDev = 0L;
        int allocatedCount = 0;
        long[] allocs = new long[40 * 2];
        try {
            xBuf[0] = allocTracked(allocs, allocatedCount++, (long) chunkCap * dModel * 4L);
            tmpBuf[0] = allocTracked(allocs, allocatedCount++, (long) chunkCap * dModel * 4L);
            qBuf[0] = allocTracked(allocs, allocatedCount++, (long) chunkCap * qWidth * 4L);
            attnBuf[0] = allocTracked(allocs, allocatedCount++, (long) chunkCap * qWidth * 4L);
            auxBuf[0] = allocTracked(allocs, allocatedCount++, (long) chunkCap * dModel * 4L);
            kBuf[0] = allocTracked(allocs, allocatedCount++, (long) chunkCap * kvDim * 4L);
            vBuf[0] = allocTracked(allocs, allocatedCount++, (long) chunkCap * kvDim * 4L);
            gateBuf[0] = allocTracked(allocs, allocatedCount++, (long) chunkCap * dff * 4L);
            upBuf[0] = allocTracked(allocs, allocatedCount++, (long) chunkCap * dff * 4L);
            hBuf[0] = allocTracked(allocs, allocatedCount++, (long) chunkCap * dff * 4L);
            boolean legacyScratch = !useMmqMmaEffective;
            long maxWeightElems = Math.max((long) dModel * qWidth,
                    Math.max((long) dModel * dff, (long) qWidth * dModel));
            long weightF16Scratch = legacyScratch
                    ? allocTracked(allocs, allocatedCount++, maxWeightElems * 2L) : 0L;
            long maxIn = Math.max(Math.max(dModel, dff), qWidth);
            long xqQs = legacyScratch
                    ? allocTracked(allocs, allocatedCount++, (long) chunkCap * maxIn) : 0L;
            long xqDs = legacyScratch
                    ? allocTracked(allocs, allocatedCount++, (long) chunkCap * (maxIn / 32) * 4L) : 0L;
            long xqMmq = allocTracked(allocs, allocatedCount++,
                    (long) chunkCap * (maxIn / 128) * 144L);
            int mmqBlocks = cuda.smCount() * 2;
            long mmqFixup = (useMmqMmaEffective && mmqBlocks > 0)
                    ? allocTracked(allocs, allocatedCount++, (long) mmqBlocks * 64L * 128L * 4L) : 0L;
            tokensDev = cuda.uploadRawInts(ids);
            int normMode = denseSpec.normKind() == DenseTransformerSpec.NormKind.LAYER_NORM ? 1 : 0;
            int pos0 = session.pos;
            for (int start = 0; start < ids.length; start += chunkCap) {
                int n = Math.min(chunkCap, ids.length - start);
                int absolutePos = pos0 + start;
                long x = xBuf[0], tmp = tmpBuf[0], qb = qBuf[0], att = attnBuf[0],
                        aux = auxBuf[0], kb = kBuf[0], vb = vBuf[0], gate = gateBuf[0],
                        up = upBuf[0], h = hBuf[0];
                long tokenChunkPtr = tokensDev + (long) start * 4L;
                if (qType[0] == GgufQuant.GGML_TYPE_Q8_0) {
                    cuda.launchRaw(cuda.fnEmbeddingBatchQ8_0Split(),
                            new long[]{qPtr[0], tokenChunkPtr, x},
                            new int[]{dModel, n, vocab}, n, 1, 256, 1, 0);
                } else if (qType[0] == GgufQuant.GGML_TYPE_Q5_K) {
                    cuda.launchRaw(cuda.fnEmbeddingBatchQ5K(),
                            new long[]{qPtr[0], tokenChunkPtr, x},
                            new int[]{dModel, n, vocab}, n, 1, 256, 1, 0);
                } else if (qType[0] == GgufQuant.GGML_TYPE_Q2_K || qType[0] == GgufQuant.GGML_TYPE_Q3_K) {
                    cuda.launchRaw(cuda.fnEmbeddingExtraBatch(),
                            new long[]{qPtr[0], tokenChunkPtr, x},
                            new int[]{dModel, n, qType[0]}, n, 1, 256, 1, 0);
                } else {
                    long embFn = qType[0] == GgufQuant.GGML_TYPE_Q4_K
                            ? cuda.fnEmbeddingBatchQ4K() : cuda.fnEmbeddingBatchQ6K();
                    cuda.launchRaw(embFn, new long[]{qPtr[0], qPtr[0], tokenChunkPtr, x},
                            new int[]{dModel, n}, n, 1, 256, 1, 0);
                }
                if (denseSpec.embeddingScale() != 1.0f) {
                    cuda.scaleDeviceInPlace(x, denseSpec.embeddingScale(), n * dModel);
                }
                if (diagnosticCaptureEnabled && diagnosticBatchedLayers != null) {
                    diagnosticBatchedLayers[0] = cuda.downloadFloats(x, n * dModel);
                }
                for (int layer = 0; layer < numBlocks; layer++) {
                    int tq = 1 + layer * 7;
                    float theta = denseSpec.ropeThetaForLayer(layer, config().ropeTheta());
                    int window = denseSpec.isSlidingWindowLayer(layer) ? denseSpec.slidingWindow() : 0;
                    float softcap = denseSpec.attentionLogitSoftcap();
                    rowNormBatch(x, normPtr[2 * layer], normBiasPtr[2 * layer], tmp, n, normMode);
                    gemvBatchExtended(tmp, qPtr[tq], qType[tq], qb, dModel, qWidth, n,
                            weightF16Scratch, xqQs, xqDs, xqMmq, mmqFixup);
                    gemvBatchExtended(tmp, qPtr[tq + 1], qType[tq + 1], kb, dModel, kvDim, n,
                            weightF16Scratch, xqQs, xqDs, xqMmq, mmqFixup);
                    gemvBatchExtended(tmp, qPtr[tq + 2], qType[tq + 2], vb, dModel, kvDim, n,
                            weightF16Scratch, xqQs, xqDs, xqMmq, mmqFixup);
                    long qBias = biasPtr[3 * layer];
                    long kBias = biasPtr[3 * layer + 1];
                    long vBias = biasPtr[3 * layer + 2];
                    if (qBias != 0L || kBias != 0L || vBias != 0L) {
                        addQkvBias(qb, kb, vb, qBias, kBias, vBias, n);
                    }
                    maybeRmsnormHeads(qb, kb, layer, n);
                    ropeBatch(qb, qWidth, absolutePos, n, theta);
                    ropeBatch(kb, kvDim, absolutePos, n, theta);
                    long kvLayerBytes = (long) kvHeads * session.capacity * headDim * kvElementBytes;
                    long kvKLayer = session.kvK + (long) layer * kvLayerBytes;
                    long kvVLayer = session.kvV + (long) layer * kvLayerBytes;
                    kvAppendBatch(kvKLayer, kvVLayer, kb, vb, session.capacity, absolutePos, n);
                    attentionPrefillExtended(qb, kvKLayer, kvVLayer, att, n, session.capacity,
                            absolutePos, window, softcap);

                    long outBias = attnOutBiasPtr[layer];
                    boolean postAttn = attnPostNormPtr[layer] != 0L;
                    gemvBatchExtended(att, qPtr[tq + 3], qType[tq + 3], aux, qWidth, dModel, n,
                            weightF16Scratch, xqQs, xqDs, xqMmq, mmqFixup);
                    if (outBias != 0L) addBiasBatch(aux, outBias, n, dModel);
                    if (postAttn) {
                        rowNormBatch(aux, attnPostNormPtr[layer], attnPostNormBiasPtr[layer],
                                tmp, n, normMode);
                        addInplaceBatch(x, tmp, n * dModel);
                    } else {
                        addInplaceBatch(x, aux, n * dModel);
                    }

                    boolean parallel = denseSpec.residualMode()
                            == DenseTransformerSpec.ResidualMode.PARALLEL_SHARED_NORM;
                    if (!parallel) {
                        rowNormBatch(x, normPtr[2 * layer + 1], normBiasPtr[2 * layer + 1],
                                tmp, n, normMode);
                    }
                    long upBias = ffnUpBiasPtr[layer];
                    long downBias = ffnDownBiasPtr[layer];
                    boolean postFfn = ffnPostNormPtr[layer] != 0L;
                    long hPtr;
                    switch (denseSpec.ffnKind()) {
                        case PARALLEL_GATED, SEQUENTIAL_FUSED_GATE_UP -> {
                            gemvBatchExtended(tmp, qPtr[tq + 4], qType[tq + 4], gate, dModel, dff, n,
                                    weightF16Scratch, xqQs, xqDs, xqMmq, mmqFixup);
                            gemvBatchExtended(tmp, qPtr[tq + 5], qType[tq + 5], up, dModel, dff, n,
                                    weightF16Scratch, xqQs, xqDs, xqMmq, mmqFixup);
                            if (ffnGateBiasPtr[layer] != 0L) {
                                addBiasBatch(gate, ffnGateBiasPtr[layer], n, dff);
                            }
                            if (upBias != 0L) addBiasBatch(up, upBias, n, dff);
                            gatedActivationBatch(gate, up, h, n * dff,
                                    gatedActivationMode(denseSpec.activation()));
                            hPtr = h;
                        }
                        case SEQUENTIAL_UP_DOWN -> {
                            gemvBatchExtended(tmp, qPtr[tq + 5], qType[tq + 5], up, dModel, dff, n,
                                    weightF16Scratch, xqQs, xqDs, xqMmq, mmqFixup);
                            if (upBias != 0L) addBiasBatch(up, upBias, n, dff);
                            inplaceActivationBatch(up, n * dff,
                                    inplaceActivationMode(denseSpec.activation()));
                            hPtr = up;
                        }
                        default -> throw new IllegalStateException(
                                "Unknown FFN kind: " + denseSpec.ffnKind());
                    }
                    gemvBatchExtended(hPtr, qPtr[tq + 6], qType[tq + 6], aux, dff, dModel, n,
                            weightF16Scratch, xqQs, xqDs, xqMmq, mmqFixup);
                    if (downBias != 0L) addBiasBatch(aux, downBias, n, dModel);
                    if (postFfn) {
                        rowNormBatch(aux, ffnPostNormPtr[layer], ffnPostNormBiasPtr[layer],
                                tmp, n, normMode);
                        addInplaceBatch(x, tmp, n * dModel);
                    } else {
                        addInplaceBatch(x, aux, n * dModel);
                    }
                    if (diagnosticCaptureEnabled && diagnosticBatchedLayers != null) {
                        diagnosticBatchedLayers[layer + 1] = cuda.downloadFloats(x, n * dModel);
                    }
                }
                if (start + n >= ids.length) {
                    long lastRow = x + (long) (n - 1) * dModel * 4L;
                    rowNormBatch(lastRow, normPtr[2 * numBlocks], normBiasPtr[2 * numBlocks],
                            tmp, 1, normMode);
                    long logitsPtr = session.scratch + logitsOffsetFloats * 4L;
                    gemvWarpAny(tmp, outputPtr, outputType, logitsPtr, dModel, vocab);
                    if (outputBiasPtr != 0L) addBiasVec(logitsPtr, outputBiasPtr, vocab);
                    if (denseSpec.finalLogitSoftcap() > 0f) {
                        logitSoftcap(logitsPtr, vocab, denseSpec.finalLogitSoftcap());
                    }
                }
            }
            cuda.syncDevice();
            session.pos = pos0 + ids.length;
        } finally {
            for (int i = 0; i < allocatedCount; i++) {
                long ptr = allocs[2 * i];
                long bytes = allocs[2 * i + 1];
                if (ptr != 0L) cuda.freeDevicePtr(ptr, bytes);
            }
            if (tokensDev != 0L) {
                cuda.freeDevicePtr(tokensDev, (long) ids.length * 4L);
            }
        }
    }

    private void decodeOneLaunch(FusedSession s, int token, int pos,
                                 boolean dynamicParams, int splits, boolean withArgmax) {
        if (extended) {
            decodeOneExtended(s, token, pos, dynamicParams, withArgmax);
            return;
        }
        long x = s.scratch + xOffsetFloats * 4L;
        long xn = s.scratch + xnOffsetFloats * 4L;
        long q = s.scratch + qOffsetFloats * 4L;
        long k = s.scratch + kOffsetFloats * 4L;
        long v = s.scratch + vOffsetFloats * 4L;
        long attn = s.scratch + attnOffsetFloats * 4L;
        long gate = s.scratch + gateOffsetFloats * 4L;
        long up = s.scratch + upOffsetFloats * 4L;
        long h = s.scratch + hOffsetFloats * 4L;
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
        boolean separateRope = neoxRope || applyQkNorm;
        int effectiveRopeDim = separateRope ? 0 : ropeDim;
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
            }
            if (separateRope) {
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
        boolean separateRope = neoxRope || applyQkNorm;
        int effectiveRopeDim = separateRope ? 0 : ropeDim;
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
        }
        if (separateRope) {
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
        ropeDual(qPtr, kPtr, pos, config().ropeTheta());
    }

    private void ropeDual(long qPtr, long kPtr, int pos, float theta) {
        if (ropeDim <= 0) {
            return;
        }
        int pairs = (heads + kvHeads) * (ropeDim / 2);
        int grid = (pairs + BLOCK - 1) / BLOCK;
        cuda.launchRaw(cuda.fnRopeLlamaDual(), new long[]{qPtr, kPtr},
                new int[]{qWidth, kvDim, headDim, ropeDim,
                        Float.floatToIntBits(theta),
                        Float.floatToIntBits(config().ropeFreqScale()), pos,
                        neoxRope ? 1 : 0},
                grid, 1, BLOCK, 1, 0);
    }

    private void ropeDualDyn(long qPtr, long kPtr, long paramsPtr) {
        ropeDualDyn(qPtr, kPtr, paramsPtr, config().ropeTheta());
    }

    private void ropeDualDyn(long qPtr, long kPtr, long paramsPtr, float theta) {
        if (ropeDim <= 0) {
            return;
        }
        int pairs = (heads + kvHeads) * (ropeDim / 2);
        int grid = (pairs + BLOCK - 1) / BLOCK;
        cuda.launchRaw(cuda.fnRopeLlamaDualDyn(), new long[]{qPtr, kPtr, paramsPtr},
                new int[]{qWidth, kvDim, headDim, ropeDim,
                        Float.floatToIntBits(theta),
                        Float.floatToIntBits(config().ropeFreqScale()), neoxRope ? 1 : 0},
                grid, 1, BLOCK, 1, 0);
    }

    private void addQkvBias(long qPtr, long kPtr, long vPtr,
                            long qBias, long kBias, long vBias, int seq) {
        long total = (long) seq * (qWidth + 2L * kvDim);
        int grid = (int) Math.min(Integer.MAX_VALUE, (total + BLOCK - 1) / BLOCK);
        cuda.launchRaw(cuda.fnAddQkvBiasBatch(),
                new long[]{qPtr, kPtr, vPtr, qBias, kBias, vBias},
                new int[]{seq, qWidth, kvDim}, grid, 1, BLOCK, 1, 0);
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
        long kvBytes = kvBytes(session.capacity);
        long scratchBytes = scratchFloats * 4L;
        try {
            session.kvK = cuda.allocateDevice(kvBytes);
            session.kvV = cuda.allocateDevice(kvBytes);
            session.scratch = cuda.allocateDevice(scratchBytes);
            session.pos = 0;
            return session;
        } catch (Throwable t) {
            if (session.scratch != 0L) {
                cuda.freeDevicePtr(session.scratch, scratchBytes);
            }
            if (session.kvV != 0L) {
                cuda.freeDevicePtr(session.kvV, kvBytes);
            }
            if (session.kvK != 0L) {
                cuda.freeDevicePtr(session.kvK, kvBytes);
            }
            session.scratch = 0L;
            session.kvV = 0L;
            session.kvK = 0L;
            session.capacity = 0;
            if (t instanceof RuntimeException re) {
                throw re;
            }
            throw new IllegalStateException("Failed to allocate GPU session: " + t.getMessage(), t);
        }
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
            qPtr[0] = cuda.pinnedQuantizedWeightDevicePtr(embWeight);
            qType[0] = embWeight.ggmlType();

            long[] normPtr = new long[2 * numBlocks + 1];
            long[] normBias = new long[2 * numBlocks + 1];
            long[] biasPtr = new long[3 * numBlocks];
            long[] qkNormPtr = new long[2 * numBlocks];
            long[] attnPostNorm = new long[numBlocks];
            long[] attnPostNormBias = new long[numBlocks];
            long[] ffnPostNorm = new long[numBlocks];
            long[] ffnPostNormBias = new long[numBlocks];
            long[] attnOutBias = new long[numBlocks];
            long[] ffnGateBias = new long[numBlocks];
            long[] ffnUpBias = new long[numBlocks];
            long[] ffnDownBias = new long[numBlocks];
            boolean[] fusedQkv = new boolean[numBlocks];
            boolean[] fusedGateUp = new boolean[numBlocks];

            for (int b = 0; b < numBlocks; b++) {
                int base = 1 + b * 7;
                String fusedName = layout.fusedAttentionQkv(b);
                boolean useFusedQkv = fusedName != null && weights().hasTensor(fusedName);
                fusedQkv[b] = useFusedQkv;
                if (useFusedQkv) {
                    QuantizedWeight w = weights().quantizedWeight(fusedName);
                    long basePtr = cuda.pinnedQuantizedWeightDevicePtr(w);
                    int t = w.ggmlType();
                    long rb = quantRowBytes(t, dModel);
                    qPtr[base] = basePtr;
                    qPtr[base + 1] = basePtr + (long) qWidth * rb;
                    qPtr[base + 2] = basePtr + (long) (qWidth + kvDim) * rb;
                    qType[base] = qType[base + 1] = qType[base + 2] = t;
                    long fb = uploadOptionalStable(biasNameOf(fusedName));
                    if (fb != 0L) {
                        biasPtr[3 * b] = fb;
                        biasPtr[3 * b + 1] = fb + (long) qWidth * 4L;
                        biasPtr[3 * b + 2] = fb + (long) (qWidth + kvDim) * 4L;
                    }
                } else {
                    setTensor(qPtr, qType, base, layout.attentionQ(b));
                    setTensor(qPtr, qType, base + 1, layout.attentionK(b));
                    setTensor(qPtr, qType, base + 2, layout.attentionV(b));
                    biasPtr[3 * b] = uploadOptionalStable(layout.attentionQBias(b));
                    biasPtr[3 * b + 1] = uploadOptionalStable(layout.attentionKBias(b));
                    biasPtr[3 * b + 2] = uploadOptionalStable(layout.attentionVBias(b));
                }
                setTensor(qPtr, qType, base + 3, layout.attentionOutput(b));
                attnOutBias[b] = uploadOptionalStable(biasNameOf(layout.attentionOutput(b)));

                String gateName = layout.hasFfnGate() ? layout.ffnGate(b) : null;
                String upName = layout.ffnUp(b);
                String downName = layout.ffnDown(b);
                boolean fusedUp = denseSpec.ffnKind() == DenseTransformerSpec.FfnKind.SEQUENTIAL_FUSED_GATE_UP
                        && (gateName == null || !weights().hasTensor(gateName));
                fusedGateUp[b] = fusedUp;
                if (fusedUp) {
                    QuantizedWeight w = weights().quantizedWeight(upName);
                    long basePtr = cuda.pinnedQuantizedWeightDevicePtr(w);
                    int t = w.ggmlType();
                    long rb = quantRowBytes(t, dModel);
                    qPtr[base + 4] = basePtr;
                    qPtr[base + 5] = basePtr + (long) dff * rb;
                    qType[base + 4] = qType[base + 5] = t;
                    long ub = uploadOptionalStable(biasNameOf(upName));
                    if (ub != 0L) {
                        ffnGateBias[b] = ub;
                        ffnUpBias[b] = ub + (long) dff * 4L;
                    }
                } else if (gateName != null && weights().hasTensor(gateName)) {
                    setTensor(qPtr, qType, base + 4, gateName);
                    setTensor(qPtr, qType, base + 5, upName);
                    ffnGateBias[b] = uploadOptionalStable(biasNameOf(gateName));
                    ffnUpBias[b] = uploadOptionalStable(biasNameOf(upName));
                } else {
                    qPtr[base + 4] = 0L;
                    qType[base + 4] = 0;
                    setTensor(qPtr, qType, base + 5, upName);
                    ffnUpBias[b] = uploadOptionalStable(biasNameOf(upName));
                }
                setTensor(qPtr, qType, base + 6, downName);
                ffnDownBias[b] = uploadOptionalStable(biasNameOf(downName));

                // Stable model norm arrays: cache in the backend's device cache
                // (uploadStableFloats) so unload/close frees them with the weight
                // cache instead of leaking raw allocations per load cycle.
                String attnNormName = layout.attentionNorm(b);
                String ffnNormName = layout.ffnNorm(b);
                normPtr[2 * b] = cuda.uploadStableFloats(weights().get(attnNormName).data());
                normPtr[2 * b + 1] = cuda.uploadStableFloats(weights().get(ffnNormName).data());
                normBias[2 * b] = uploadOptionalStable(biasNameOf(attnNormName));
                normBias[2 * b + 1] = uploadOptionalStable(biasNameOf(ffnNormName));
                qkNormPtr[2 * b] = uploadOptionalStable(layout.attentionQNorm(b));
                qkNormPtr[2 * b + 1] = uploadOptionalStable(layout.attentionKNorm(b));
                String apn = layout.attentionPostNorm(b);
                String fpn = layout.ffnPostNorm(b);
                attnPostNorm[b] = uploadOptionalStable(apn);
                attnPostNormBias[b] = uploadOptionalStable(biasNameOf(apn));
                ffnPostNorm[b] = uploadOptionalStable(fpn);
                ffnPostNormBias[b] = uploadOptionalStable(biasNameOf(fpn));
            }
            String outNormName = layout.outputNorm();
            normPtr[2 * numBlocks] = cuda.uploadStableFloats(weights().get(outNormName).data());
            normBias[2 * numBlocks] = uploadOptionalStable(biasNameOf(outNormName));

            long outPtr;
            int outType;
            if (config().embeddingTied() || layout.outputWeight() == null) {
                outPtr = qPtr[0];
                outType = qType[0];
            } else {
                QuantizedWeight outWeight = weights().quantizedWeight(layout.outputWeight());
                outPtr = cuda.pinnedQuantizedWeightDevicePtr(outWeight);
                outType = outWeight.ggmlType();
            }
            long outBias = uploadOptionalStable(layout.outputBias());

            this.qPtr = qPtr;
            this.qType = qType;
            this.normPtr = normPtr;
            this.normBiasPtr = normBias;
            this.biasPtr = biasPtr;
            this.qkNormPtr = qkNormPtr;
            this.attnPostNormPtr = attnPostNorm;
            this.attnPostNormBiasPtr = attnPostNormBias;
            this.ffnPostNormPtr = ffnPostNorm;
            this.ffnPostNormBiasPtr = ffnPostNormBias;
            this.attnOutBiasPtr = attnOutBias;
            this.ffnGateBiasPtr = ffnGateBias;
            this.ffnUpBiasPtr = ffnUpBias;
            this.ffnDownBiasPtr = ffnDownBias;
            this.fusedQkvLayer = fusedQkv;
            this.fusedGateUpLayer = fusedGateUp;
            this.outputPtr = outPtr;
            this.outputType = outType;
            this.outputBiasPtr = outBias;
            planModelKernels(qType);
            this.prepared = true;
        }
    }

    /**
     * Plans kernel selections once per loaded model (decode and representative
     * prefill shapes) so execution dispatch reuses immutable selections instead
     * of scanning the registry per launch. This is planning-time selection over
     * the capability snapshot discovered at runtime initialization.
     */
    private void planModelKernels(int[] qType) {
        planQuantMatvec(qType[0], dModel, vocab);
        planQuantMatvec(outputType, dModel, vocab);
        planQuantMatmul(outputType, dModel, vocab, 2);
        for (int b = 0; b < numBlocks; b++) {
            int base = 1 + b * 7;
            int[] inDims = {dModel, dModel, dModel, qWidth, dModel, dModel, dff};
            int[] outDims = {qWidth, kvDim, kvDim, dModel, dff, dff, dModel};
            for (int i = 0; i < 7; i++) {
                int t = qType[base + i];
                if (t < 0) {
                    continue;
                }
                planQuantMatvec(t, inDims[i], outDims[i]);
                planQuantMatmul(t, inDims[i], outDims[i], 2);
            }
        }
        cuda.selectKernel(KernelQuery.builder(KernelOp.ATTENTION_PREFILL)
                .inDim(headDim).outDim(headDim).headDim(headDim)
                .heads(heads).kvHeads(kvHeads).seqLen(2)
                .mode(ExecutionMode.PREFILL).build());
        cuda.selectKernel(KernelQuery.builder(KernelOp.ATTENTION_DECODE)
                .inDim(headDim).outDim(headDim).headDim(headDim)
                .heads(heads).kvHeads(kvHeads).seqLen(1)
                .contextLength(Math.max(1, config().maxSeqLen()))
                .mode(ExecutionMode.DECODE).build());
        cuda.selectKernel(KernelQuery.builder(KernelOp.RMSNORM)
                .inDim(dModel).outDim(dModel).seqLen(1).build());
        cuda.selectKernel(KernelQuery.builder(KernelOp.ROPE)
                .inDim(dModel).outDim(dModel).seqLen(1).build());
        cuda.selectKernel(KernelQuery.builder(KernelOp.KV_APPEND)
                .inDim(headDim).outDim(headDim).seqLen(1).build());
    }

    private void planQuantMatvec(int type, int in, int out) {
        if (type >= 0) {
            cuda.planQuantMatvec(type, in, out);
        }
    }

    private void planQuantMatmul(int type, int in, int out, int seq) {
        if (type >= 0) {
            cuda.planQuantMatmul(type, in, out, seq);
        }
    }

    /** Planned kernel selections for diagnostics/tests (immutable snapshot). */
    public Map<KernelQuery, KernelSelection> plannedKernels() {
        return cuda.kernelPlan().snapshot();
    }

    private static long quantRowBytes(int type, int inCols) {
        int blocks = inCols / 256;
        int blockBytes = type == GgufQuant.GGML_TYPE_Q4_K ? 144
                : type == GgufQuant.GGML_TYPE_Q6_K ? 210
                : type == GgufQuant.GGML_TYPE_Q5_K ? 176
                : type == GgufQuant.GGML_TYPE_Q2_K ? 84
                : type == GgufQuant.GGML_TYPE_Q3_K ? 110 : 0;
        if (blockBytes == 0) {
            throw new IllegalStateException("Unsupported quant row type " + type);
        }
        return (long) blocks * blockBytes;
    }

    private static String biasNameOf(String weightName) {
        if (weightName == null) {
            return null;
        }
        if (weightName.endsWith(".weight")) {
            return weightName.substring(0, weightName.length() - ".weight".length()) + ".bias";
        }
        return null;
    }

    private void setTensor(long[] qPtr, int[] qType, int index, String name) {
        QuantizedWeight w = weights().quantizedWeight(name);
        qPtr[index] = cuda.pinnedQuantizedWeightDevicePtr(w);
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

    /** True when the model needs the spec-extended dense path rather than the legacy loop. */
    private static boolean needsExtendedPath(DenseTransformerLayout layout, DenseTransformerSpec spec) {
        return !spec.isStandardDense()
                || layout.attentionPostNorm() != null
                || layout.ffnPostNorm() != null
                || layout.fusedAttentionQkv() != null
                || !layout.hasFfnGate();
    }

    /** Returns {@code null} when the fused path is usable, otherwise the reason it is not. */
    private static String computeFallbackReason(TransformerConfig config, ModelWeights weights,
                                                ComputeBackend backend, DenseTransformerLayout layout,
                                                DenseTransformerSpec spec) {
        if (spec.moe() != null) {
            return "MoE dense execution is not implemented in the fused CUDA path";
        }
        if (spec.attentionSinks()) {
            return "attention sinks are not implemented in the fused CUDA path";
        }
        if (spec.attentionValueScale() != 1.0f) {
            return "attention value scaling is not implemented in the fused CUDA path";
        }
        if (spec.kvHeadsPerLayer().length > 0) {
            return "per-layer KV head schedule is not implemented in the fused CUDA path";
        }
        if (config.valueHeadDim() != config.headDim()) {
            return "distinct attention key/value head dimensions";
        }
        if (!(backend instanceof CudaBackend cuda)) {
            return "CUDA backend not selected";
        }
        if (!cuda.deviceInfo().available()) {
            return "CUDA device unavailable";
        }
        if (!config.usesRope()) {
            return "non-RoPE positional encoding";
        }
        if (config.dModel() <= 0 || config.dff() <= 0) {
            return "invalid model dimensions";
        }
        int qWidth = config.numHeads() * config.headDim();
        int kvDim = config.numKvHeads() * config.headDim();
        if (config.headDim() <= 0 || config.headDim() > 256) {
            return "head dimension outside fused CUDA range (1..256)";
        }
        if (config.numHeads() <= 0 || config.numKvHeads() <= 0
                || config.numHeads() % config.numKvHeads() != 0) {
            return "invalid grouped-query head configuration";
        }
        int effectiveRopeDim = Math.min(config.ropeDim(), config.headDim());
        if (effectiveRopeDim < 0 || effectiveRopeDim > config.headDim()
                || (effectiveRopeDim & 1) != 0) {
            return "invalid RoPE dimension";
        }
        boolean extPath = needsExtendedPath(layout, spec)
                || config.numHeads() * config.headDim() != config.dModel()
                || hasExtendedQuantWeights(weights, layout, config);
        if (!extPath) {
            if (config.dModel() % 256 != 0 || config.dff() % 256 != 0) {
                return "dModel/dff not a multiple of 256";
            }
            if ((config.numKvHeads() * config.headDim()) % 256 != 0) {
                return "KV projection width not a multiple of 256 for fused K-quant kernels";
            }
        }
        String embErr = projectionError(weights, layout.tokenEmbedding(), config.dModel());
        if (embErr != null) return embErr;
        if (!config.embeddingTied()) {
            String outputWeight = layout.outputWeight() == null ? "output.weight" : layout.outputWeight();
            String outErr = projectionError(weights, outputWeight, config.dModel());
            if (outErr != null) return outErr;
        }
        int numBlocks = config.numBlocks();
        for (int b = 0; b < numBlocks; b++) {
            String fusedQkv = layout.fusedAttentionQkv(b);
            if (fusedQkv != null && weights.hasTensor(fusedQkv)) {
                int ft = quantType(weights, fusedQkv);
                if (ft == GgufQuant.GGML_TYPE_Q8_0) {
                    return "Q8_0 fused QKV layout is not implemented in the fused CUDA path";
                }
                String err = projectionError(weights, fusedQkv, config.dModel());
                if (err != null) return err;
            } else {
                String q = layout.attentionQ(b);
                String k = layout.attentionK(b);
                String v = layout.attentionV(b);
                if (q == null || k == null || v == null) {
                    return "missing attention projection tensors";
                }
                for (String t : new String[]{q, k, v}) {
                    String err = projectionError(weights, t, config.dModel());
                    if (err != null) return err;
                }
            }
            String out = layout.attentionOutput(b);
            String err = projectionError(weights, out, qWidth);
            if (err != null) return err;
            String up = layout.ffnUp(b);
            String down = layout.ffnDown(b);
            String gate = layout.hasFfnGate() ? layout.ffnGate(b) : null;
            if (gate != null && weights.hasTensor(gate)) {
                err = projectionError(weights, gate, config.dModel());
                if (err != null) return err;
                err = projectionError(weights, up, config.dModel());
                if (err != null) return err;
                err = projectionError(weights, down, config.dff());
                if (err != null) return err;
            } else {
                switch (spec.ffnKind()) {
                    case PARALLEL_GATED -> {
                        return "missing FFN gate tensor (" + gate + ")";
                    }
                    case SEQUENTIAL_UP_DOWN -> {
                        err = projectionError(weights, up, config.dModel());
                        if (err != null) return err;
                        err = projectionError(weights, down, config.dff());
                        if (err != null) return err;
                    }
                    case SEQUENTIAL_FUSED_GATE_UP -> {
                        int ut = quantType(weights, up);
                        if (ut == GgufQuant.GGML_TYPE_Q8_0) {
                            return "Q8_0 fused gate/up layout is not implemented in the fused CUDA path";
                        }
                        err = projectionError(weights, up, config.dModel());
                        if (err != null) return err;
                        err = projectionError(weights, down, config.dff());
                        if (err != null) return err;
                    }
                    default -> throw new IllegalStateException("Unknown FFN kind: " + spec.ffnKind());
                }
            }
            String qNormName = layout.attentionQNorm(b);
            String kNormName = layout.attentionKNorm(b);
            boolean hasQNorm = qNormName != null && weights.hasTensor(qNormName);
            boolean hasKNorm = kNormName != null && weights.hasTensor(kNormName);
            if (hasQNorm != hasKNorm) {
                return "incomplete Q/K norm tensors";
            }
        }
        return null;
    }

    private static int quantType(ModelWeights weights, String name) {
        if (name == null) return -1;
        try {
            QuantizedWeight w = weights.quantizedWeight(name);
            return w == null ? -1 : w.ggmlType();
        } catch (RuntimeException e) {
            return -1;
        }
    }

    private static boolean hasExtendedQuantWeights(ModelWeights weights, DenseTransformerLayout layout,
                                        TransformerConfig config) {
        if (isExtendedQuant(quantType(weights, layout.tokenEmbedding()))) return true;
        if (!config.embeddingTied()) {
            String out = layout.outputWeight() == null ? "output.weight" : layout.outputWeight();
            if (isExtendedQuant(quantType(weights, out))) return true;
        }
        for (int b = 0; b < config.numBlocks(); b++) {
            String fused = layout.fusedAttentionQkv(b);
            if (fused != null && weights.hasTensor(fused)
                    && isExtendedQuant(quantType(weights, fused))) return true;
            if (fused == null || !weights.hasTensor(fused)) {
                for (String n : new String[]{layout.attentionQ(b), layout.attentionK(b), layout.attentionV(b)}) {
                    if (n != null && isExtendedQuant(quantType(weights, n))) return true;
                }
            }
            for (String n : new String[]{layout.attentionOutput(b),
                    layout.hasFfnGate() ? layout.ffnGate(b) : null,
                    layout.ffnUp(b), layout.ffnDown(b)}) {
                if (n != null && isExtendedQuant(quantType(weights, n))) return true;
            }
        }
        return false;
    }

    private static boolean isExtendedQuant(int t) {
        return t == GgufQuant.GGML_TYPE_Q8_0 || t == GgufQuant.GGML_TYPE_Q5_K
                || t == GgufQuant.GGML_TYPE_Q2_K || t == GgufQuant.GGML_TYPE_Q3_K;
    }

    private static String projectionError(ModelWeights weights, String name, int inCols) {
        int t = quantType(weights, name);
        if (t < 0) return "missing weight tensor (" + name + ")";
        if (t != GgufQuant.GGML_TYPE_Q4_K && t != GgufQuant.GGML_TYPE_Q6_K
                && t != GgufQuant.GGML_TYPE_Q8_0 && t != GgufQuant.GGML_TYPE_Q5_K
                && t != GgufQuant.GGML_TYPE_Q2_K && t != GgufQuant.GGML_TYPE_Q3_K) {
            return "unsupported quantized weights (" + name + ")";
        }
        int block = t == GgufQuant.GGML_TYPE_Q8_0 ? 32 : 256;
        if (inCols <= 0 || inCols % block != 0) {
            return "weight input width not aligned with quant block (" + name + ")";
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
            return t == GgufQuant.GGML_TYPE_Q4_K || t == GgufQuant.GGML_TYPE_Q6_K
                    || t == GgufQuant.GGML_TYPE_Q8_0 || t == GgufQuant.GGML_TYPE_Q5_K
                    || t == GgufQuant.GGML_TYPE_Q2_K || t == GgufQuant.GGML_TYPE_Q3_K;
        } catch (RuntimeException e) {
            return false;
        }
    }
}
