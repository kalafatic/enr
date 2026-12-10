package ai.enr.runtime;

import ai.enr.compute.ComputeBackend;
import ai.enr.compute.cuda.CudaBackend;
import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.Transformer;
import ai.enr.inference.TransformerConfig;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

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

    private final Map<KVCache, FusedSession> sessions = new ConcurrentHashMap<>();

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
        this.scratchFloats = logitsOffsetFloats + vocab;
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
        cuda.ensureFusedReady(); // re-establish the CUDA context on this (virtual) thread
        prepare();
        FusedSession session = sessions.computeIfAbsent(kvCache, k -> newSession());
        int needed = session.pos + ids.length;
        if (needed > session.capacity) {
            grow(session, needed);
        }
        for (int i = 0; i < ids.length; i++) {
            int token = ids[i];
            if (token < 0 || token >= vocab) {
                token = 1;
            }
            decodeOne(session, token, session.pos);
            session.pos++;
        }
        return cuda.downloadFloats(session.scratch + logitsOffsetFloats * 4L, vocab);
    }

    @Override
    public float[] forwardHidden(int[] ids, KVCache kvCache) {
        // Hidden-state extraction is not fused; use the inherited per-op path.
        return super.forwardHidden(ids, kvCache);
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

        // embedding (dequantized on-device from the token_embd weight)
        int grid = (dModel + BLOCK - 1) / BLOCK;
        cuda.launchRaw(cuda.fnEmbedding(), new long[]{qPtr[0], x},
                new int[]{token, dModel, qType[0]}, grid, 1, BLOCK, 1, 0);

        for (int layer = 0; layer < numBlocks; layer++) {
            int tq = 1 + layer * 7;

            // attention norm + q/k/v
            rmsnorm(x, normPtr[2 * layer], xn);
            gemv(xn, qPtr[tq + 0], qType[tq + 0], q, dModel, dModel);
            gemv(xn, qPtr[tq + 1], qType[tq + 1], k, dModel, kvDim);
            gemv(xn, qPtr[tq + 2], qType[tq + 2], v, dModel, kvDim);

            rope(q, dModel, pos);
            rope(k, kvDim, pos);

            long kvKLayer = s.kvK + (long) layer * kvHeads * s.capacity * headDim * 4L;
            long kvVLayer = s.kvV + (long) layer * kvHeads * s.capacity * headDim * 4L;
            kvAppend(kvKLayer, kvVLayer, k, v, s.capacity, pos);
            attention(kvKLayer, kvVLayer, q, attn, pos, s.capacity);

            gemv(attn, qPtr[tq + 3], qType[tq + 3], xn, dModel, dModel);
            addInplace(x, xn);

            // ffn norm + gate/up + silu + down
            rmsnorm(x, normPtr[2 * layer + 1], xn);
            gemv(xn, qPtr[tq + 4], qType[tq + 4], gate, dModel, dff);
            gemv(xn, qPtr[tq + 5], qType[tq + 5], up, dModel, dff);
            cuda.launchRaw(cuda.fnSiluMul(), new long[]{gate, up, h}, new int[]{dff},
                    (dff + BLOCK - 1) / BLOCK, 1, BLOCK, 1, 0);
            gemv(h, qPtr[tq + 6], qType[tq + 6], xn, dff, dModel);
            addInplace(x, xn);
        }

        // output norm + tied output projection
        rmsnorm(x, normPtr[2 * numBlocks], xn);
        gemv(xn, qPtr[0], qType[0], s.scratch + logitsOffsetFloats * 4L, dModel, vocab);

        cuda.syncDevice();
    }

    private void gemv(long xPtr, long wPtr, int wType, long yPtr, int in, int out) {
        long fn = wType == GgufQuant.GGML_TYPE_Q4_K ? cuda.fnGemvQ4KFast() : cuda.fnGemvQ6KFast();
        int blocksPerRow = in / 256;
        int shared = (wType == GgufQuant.GGML_TYPE_Q4_K
                ? (blocksPerRow * 16 + BLOCK)
                : (blocksPerRow + BLOCK)) * 4;
        cuda.launchRaw(fn, new long[]{xPtr, wPtr, yPtr}, new int[]{in, out, 1}, out, 1, BLOCK, 1, shared);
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

    private void attention(long kvKLayer, long kvVLayer, long qPtr, long outPtr, int pos, int capacity) {
        int kvLen = pos + 1;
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

    private void grow(FusedSession session, int needed) {
        int max = config().maxSeqLen();
        if (needed > max) {
            throw new IllegalStateException("GPU KV cache capacity exceeded: need " + needed
                    + " tokens, configured context " + max);
        }
        int newCap = Math.max(session.capacity * 2, needed);
        if (newCap > max) {
            newCap = max;
        }
        long oldK = session.kvK;
        long oldV = session.kvV;
        long newK = cuda.allocateDevice(kvBytes(newCap));
        long newV = cuda.allocateDevice(kvBytes(newCap));
        try {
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
        } catch (RuntimeException e) {
            cuda.freeDevicePtr(newK, kvBytes(newCap));
            cuda.freeDevicePtr(newV, kvBytes(newCap));
            throw e;
        }
        cuda.freeDevicePtr(oldK, kvBytes(session.capacity));
        cuda.freeDevicePtr(oldV, kvBytes(session.capacity));
        session.kvK = newK;
        session.kvV = newV;
        session.capacity = newCap;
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
