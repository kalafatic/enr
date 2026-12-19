package ai.enr.inference;

import ai.enr.compute.ComputeBackend;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.inference.arch.DenseTransformerLayout;

/**
 * Transformer executor implementing the verified EVO native semantics:
 * RMSNorm pre-norm, sinusoidal absolute PE (evo) or RoPE (gguf/llama),
 * causal multi-head attention with KV cache, SwiGLU FFN, final norm + output
 * projection. Supports grouped-query attention (numKvHeads &lt;= numHeads).
 */
public class Transformer {

    private final TransformerConfig config;
    private final ModelWeights weights;
    private final ComputeBackend backend;
    private final DenseTransformerLayout layout;
    private final float attentionScale;

    public Transformer(TransformerConfig config, ModelWeights weights, ComputeBackend backend) {
        this(config, weights, backend, DenseTransformerLayout.standard());
    }

    public Transformer(TransformerConfig config, ModelWeights weights, ComputeBackend backend,
                       DenseTransformerLayout layout) {
        this.config = config;
        this.weights = weights;
        this.backend = backend;
        this.layout = layout == null ? DenseTransformerLayout.standard() : layout;
        this.attentionScale = 1.0f / (float) Math.sqrt(config.headDim());
    }

    /** Tensor-layout contract consumed by this executor. */
    public DenseTransformerLayout layout() {
        return layout;
    }

    /**
     * Runs the model on the given token ids and returns logits for the last
     * position. Appends new keys/values to the session KV cache.
     */
    public float[] forward(int[] ids, KVCache kvCache) {
        return run(ids, kvCache, false);
    }

    /**
     * Whether this executor can return the greedy next token without
     * materializing the full vocabulary logits vector on the Java heap.
     * The reference CPU path returns false and uses {@link #forward}.
     */
    public boolean supportsGreedyToken() {
        return false;
    }

    /**
     * Runs the model on {@code ids} and returns the greedy argmax token
     * (temperature 0 with no active penalties). The default implementation
     * preserves the reference semantics by scanning {@link #forward} output;
     * GPU executors may override with the upstream llama.cpp CUDA argmax
     * kernel and copy only the 4-byte sampled token id.
     */
    public int greedyToken(int[] ids, KVCache kvCache) {
        float[] logits = forward(ids, kvCache);
        int argmax = 0;
        for (int i = 1; i < logits.length; i++) {
            if (logits[i] > logits[argmax]) {
                argmax = i;
            }
        }
        return argmax;
    }

    /**
     * Returns the logits of the most recent forward call on {@code kvCache}
     * without advancing the sequence, when the executor retains them on the
     * device. Used only to preserve {@link GenerationEngine}'s lastLogits
     * result contract after a fast greedy step; returns null when unsupported.
     */
    public float[] lastLogits(KVCache kvCache) {
        return null;
    }

    /**
     * Runs the model and returns the final normalized hidden states for every
     * position ({@code [seqLen * dModel]}, last layer, post output-norm, pre
     * output projection). Used for native embedding extraction.
     */
    public float[] forwardHidden(int[] ids, KVCache kvCache) {
        return run(ids, kvCache, true);
    }

    private float[] run(int[] ids, KVCache kvCache, boolean hiddenOnly) {
        int seqLen = ids.length;
        int dModel = config.dModel();
        int heads = config.numHeads();
        int kvHeads = config.numKvHeads();
        int headDim = config.headDim();
        int kvDim = kvHeads * headDim;
        int startPos = kvCache.size();

        float[] x = new float[seqLen * dModel];
        int vocabSize = embedTokens(ids, x);

        if (!config.usesRope()) {
            float[] pe = new float[seqLen * dModel];
            ai.enr.core.tensor.TensorMath.sinusoidalPositionalEncoding(pe, seqLen, dModel, startPos);
            for (int i = 0; i < x.length; i++) {
                x[i] += pe[i];
            }
        }

        for (int b = 0; b < config.numBlocks(); b++) {
            float[] attnNorm = weights.get(layout.attentionNorm(b)).data();
            float[] ffnNorm = weights.get(layout.ffnNorm(b)).data();

            FloatTensor xTensor = FloatTensor.of(x, seqLen, dModel);
            FloatTensor xn = backend.rmsNorm(xTensor, attnNorm, config.normEps());

            FloatTensor q = matmulWeight(xn, layout.attentionQ(b));
            FloatTensor k = matmulWeight(xn, layout.attentionK(b));
            FloatTensor v = matmulWeight(xn, layout.attentionV(b));

            float[] qd = q.data().clone();
            float[] kd = k.data().clone();
            float[] vd = v.data().clone();

            // Qwen2 adds a bias to the q/k/v projections (llama does not).
            addBias(qd, weights, layout.attentionQBias(b));
            addBias(kd, weights, layout.attentionKBias(b));
            addBias(vd, weights, layout.attentionVBias(b));

            // Qwen3 applies per-head RMSNorm to projected Q/K before RoPE.
            float[] qNorm = optionalData(layout.attentionQNorm(b));
            float[] kNorm = optionalData(layout.attentionKNorm(b));
            if (qNorm != null) {
                applyHeadRmsNorm(qd, seqLen, heads, headDim, qNorm, config.normEps());
            }
            if (kNorm != null) {
                applyHeadRmsNorm(kd, seqLen, kvHeads, headDim, kNorm, config.normEps());
            }

            if (config.usesRope()) {
                applyRope(qd, seqLen, heads, headDim, startPos);
                applyRope(kd, seqLen, kvHeads, headDim, startPos);
            }

            float[] kFlat = kvCache.keyCache(b);
            float[] vFlat = kvCache.valueCache(b);
            int kvLen = startPos + seqLen;

            float[] keys = new float[heads * kvLen * headDim];
            float[] values = new float[heads * kvLen * headDim];
            int kvHeadDivisor = heads / kvHeads;
            for (int h = 0; h < heads; h++) {
                int kvHead = h / kvHeadDivisor;
                for (int c = 0; c < kvLen; c++) {
                    int targetOff = h * kvLen * headDim + c * headDim;
                    if (c < startPos) {
                        System.arraycopy(kFlat, (c * kvHeads + kvHead) * headDim,
                                keys, targetOff, headDim);
                        System.arraycopy(vFlat, (c * kvHeads + kvHead) * headDim,
                                values, targetOff, headDim);
                    } else {
                        int row = c - startPos;
                        System.arraycopy(kd, row * kvDim + kvHead * headDim,
                                keys, targetOff, headDim);
                        System.arraycopy(vd, row * kvDim + kvHead * headDim,
                                values, targetOff, headDim);
                    }
                }
            }

            float[] qViewData = new float[heads * seqLen * headDim];
            for (int h = 0; h < heads; h++) {
                for (int r = 0; r < seqLen; r++) {
                    System.arraycopy(qd, r * dModel + h * headDim,
                            qViewData, (h * seqLen + r) * headDim, headDim);
                }
            }

            FloatTensor qView = FloatTensor.of(qViewData, heads, seqLen, headDim);
            FloatTensor kView = FloatTensor.of(keys, heads, kvLen, headDim);
            FloatTensor vView = FloatTensor.of(values, heads, kvLen, headDim);
            FloatTensor attnOut = backend.attention(qView, kView, vView, attentionScale, startPos);

            float[] attnFlat = new float[seqLen * dModel];
            float[] attnData = attnOut.data();
            for (int h = 0; h < heads; h++) {
                for (int r = 0; r < seqLen; r++) {
                    System.arraycopy(attnData, (h * seqLen + r) * headDim,
                            attnFlat, r * dModel + h * headDim, headDim);
                }
            }

            FloatTensor o = matmulWeight(FloatTensor.of(attnFlat, seqLen, dModel),
                    layout.attentionOutput(b));
            float[] xAfterAttn = new float[x.length];
            for (int i = 0; i < x.length; i++) {
                xAfterAttn[i] = x[i] + o.data()[i];
            }
            x = xAfterAttn;

            FloatTensor xn2 = backend.rmsNorm(FloatTensor.of(x, seqLen, dModel), ffnNorm, config.normEps());
            FloatTensor gate = matmulWeight(xn2, layout.ffnGate(b));
            FloatTensor up = matmulWeight(xn2, layout.ffnUp(b));
            FloatTensor h = backend.siluMul(gate, up);
            FloatTensor ffnOut = matmulWeight(h, layout.ffnDown(b));
            float[] xAfterFfn = new float[x.length];
            for (int i = 0; i < x.length; i++) {
                xAfterFfn[i] = x[i] + ffnOut.data()[i];
            }
            x = xAfterFfn;

            float[] kvKeys = new float[seqLen * kvHeads * headDim];
            float[] kvValues = new float[seqLen * kvHeads * headDim];
            for (int kvHead = 0; kvHead < kvHeads; kvHead++) {
                for (int r = 0; r < seqLen; r++) {
                    System.arraycopy(kd, r * kvDim + kvHead * headDim,
                            kvKeys, r * kvHeads * headDim + kvHead * headDim, headDim);
                    System.arraycopy(vd, r * kvDim + kvHead * headDim,
                            kvValues, r * kvHeads * headDim + kvHead * headDim, headDim);
                }
            }
            kvCache.append(b, kvKeys, kvValues, seqLen);
        }

        float[] outputNorm = weights.get(layout.outputNorm()).data();
        FloatTensor xn = backend.rmsNorm(FloatTensor.of(x, seqLen, dModel), outputNorm, config.normEps());

        if (hiddenOnly) {
            return xn.data().clone();
        }

        FloatTensor logits;
        if (config.embeddingTied()) {
            QuantizedWeight embQ = weights.quantizedWeight(layout.tokenEmbedding());
            if (embQ != null) {
                logits = backend.matmulQuantized(xn, embQ);
            } else {
                FloatTensor emb = weights.get(layout.tokenEmbedding());
                // token_embd is stored canonically as [vocab][dModel] (row-major),
                // while the output projection computes x @ W with W = [dModel][vocab].
                // Transpose the embedding table instead of reinterpreting its
                // storage with the wrong layout.
                FloatTensor embAsRows = FloatTensor.of(emb.data(), vocabSize, dModel);
                FloatTensor projection = ai.enr.core.tensor.TensorMath.transpose(embAsRows);
                logits = backend.matmul(xn, projection);
            }
        } else {
            String outputWeight = layout.outputWeight() == null ? "output.weight" : layout.outputWeight();
            logits = matmulWeight(xn, outputWeight);
        }

        float[] last = new float[vocabSize];
        System.arraycopy(logits.data(), (seqLen - 1) * vocabSize, last, 0, vocabSize);
        addBias(last, weights, layout.outputBias());
        return last;
    }

    /** Fills {@code x} with the embedding rows for {@code ids}; returns vocab size. */
    private int embedTokens(int[] ids, float[] x) {
        int dModel = config.dModel();
        QuantizedWeight embQ = weights.quantizedWeight(layout.tokenEmbedding());
        if (embQ != null) {
            int vocabSize = embQ.rows();
            float[] row = new float[dModel];
            for (int r = 0; r < ids.length; r++) {
                int id = ids[r];
                if (id < 0 || id >= vocabSize) {
                    id = 1;
                }
                embQ.getRow(id, row);
                System.arraycopy(row, 0, x, r * dModel, dModel);
            }
            return vocabSize;
        }
        FloatTensor embeddings = weights.get(layout.tokenEmbedding());
        float[] embData = embeddings.data();
        int vocabSize = (int) embeddings.shape()[0];
        for (int r = 0; r < ids.length; r++) {
            int id = ids[r];
            if (id < 0 || id >= vocabSize) {
                id = 1;
            }
            System.arraycopy(embData, id * dModel, x, r * dModel, dModel);
        }
        return vocabSize;
    }

    /** Matrix product against a weight, dispatching to the quantized path when stored quantized. */
    private FloatTensor matmulWeight(FloatTensor x, String name) {
        QuantizedWeight qw = weights.quantizedWeight(name);
        if (qw != null) {
            return backend.matmulQuantized(x, qw);
        }
        FloatTensor w = weights.get(name);
        return backend.matmul(x, FloatTensor.of(w.data(), w.shape()[0], w.shape()[1]));
    }

    /** Adds a per-row bias vector to a flat [rows, cols] projection output, when present. */
    private static void addBias(float[] out, ModelWeights weights, String name) {
        if (name == null) {
            return;
        }
        FloatTensor bias = weights.getOptional(name);
        if (bias == null) {
            return;
        }
        float[] b = bias.data();
        int d = b.length;
        for (int r = 0; r < out.length / d; r++) {
            for (int j = 0; j < d; j++) {
                out[r * d + j] += b[j];
            }
        }
    }

    private float[] optionalData(String name) {
        if (name == null) {
            return null;
        }
        FloatTensor tensor = weights.getOptional(name);
        return tensor == null ? null : tensor.data();
    }

    /**
     * Applies weight-scaled RMSNorm independently to every attention head of a
     * flat [rows, heads * headDim] tensor. Used by architectures (Qwen3) that
     * normalize Q and K per head after projection and before RoPE.
     */
    private static void applyHeadRmsNorm(float[] data, int rows, int heads, int headDim,
                                         float[] weight, float eps) {
        for (int r = 0; r < rows; r++) {
            int rowBase = r * heads * headDim;
            for (int h = 0; h < heads; h++) {
                int base = rowBase + h * headDim;
                double sum = 0.0;
                for (int d = 0; d < headDim; d++) {
                    double v = data[base + d];
                    sum += v * v;
                }
                float inv = (float) (1.0 / Math.sqrt(sum / headDim + eps));
                for (int d = 0; d < headDim; d++) {
                    data[base + d] = data[base + d] * inv * weight[d];
                }
            }
        }
    }

    private void applyRope(float[] qkv, int seqLen, int heads, int headDim, int startPos) {
        int nRot = Math.min(config.ropeDim(), headDim);
        if (nRot <= 0) {
            return;
        }
        float theta = config.ropeTheta();
        float freqScale = config.ropeFreqScale();
        for (int r = 0; r < seqLen; r++) {
            int absolutePos = startPos + r;
            for (int h = 0; h < heads; h++) {
                int off = r * heads * headDim + h * headDim;
                for (int i = 0; i + 1 < nRot; i += 2) {
                    float invFreq = 1.0f / (float) Math.pow(theta, (double) i / nRot);
                    double angle = (double) absolutePos * invFreq * freqScale;
                    float cos = (float) Math.cos(angle);
                    float sin = (float) Math.sin(angle);
                    float a = qkv[off + i];
                    float b = qkv[off + i + 1];
                    qkv[off + i] = a * cos - b * sin;
                    qkv[off + i + 1] = a * sin + b * cos;
                }
            }
        }
    }

    public TransformerConfig config() {
        return config;
    }

    public ComputeBackend backend() {
        return backend;
    }

    /**
     * Releases executor-managed per-session state (KV/recurrent buffers keyed by
     * this cache). Executors with no cached session state use this no-op.
     */
    public void releaseSession(KVCache kvCache) {
    }

    /** Releases all executor-managed session state (called on model unload/close). */
    public void releaseAllSessions() {
    }

    /** Bytes of device/session-cache allocations currently owned by live sessions (diagnostic). */
    public long sessionDeviceBytes() {
        return 0L;
    }

    public ModelWeights weights() {
        return weights;
    }
}
