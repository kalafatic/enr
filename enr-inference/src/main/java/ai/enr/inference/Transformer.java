package ai.enr.inference;

import ai.enr.compute.ComputeBackend;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.inference.arch.DenseMoeSpec;
import ai.enr.inference.arch.DenseTransformerLayout;
import ai.enr.inference.arch.DenseTransformerSpec;

import java.util.Arrays;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Shared dense decoder transformer executor.
 *
 * <p>Supports the standard verified EVO semantics (RMSNorm pre-norm, RoPE or
 * sinusoidal PE, causal GQA with KV cache, SwiGLU FFN, final norm + output
 * projection) and the reusable dense-family extensions declared by
 * {@link DenseTransformerSpec}: LayerNorm with bias, GeGLU/GELU/ReLU²/SiLU
 * FFNs, parallel-residual FFN, post-attention/post-FFN norms, embedding
 * scaling, attention/final logit soft-capping, sliding-window masks, attention
 * sinks, value scaling, fused-QKV projection, distinct key/value head
 * dimensions, per-layer KV head schedules and routed/shared MoE FFNs.
 * Behavioral differences stay in immutable specifications supplied by
 * architecture adapters; this class contains no model-family branches.</p>
 */
public class Transformer {

    private final TransformerConfig config;
    private final ModelWeights weights;
    private final ComputeBackend backend;
    private final DenseTransformerLayout layout;
    private final DenseTransformerSpec spec;
    private final float attentionScale;
    private final Map<String, AtomicLong> cpuFallbacks = new ConcurrentHashMap<>();

    public Transformer(TransformerConfig config, ModelWeights weights, ComputeBackend backend) {
        this(config, weights, backend, DenseTransformerLayout.standard(), DenseTransformerSpec.standard());
    }

    public Transformer(TransformerConfig config, ModelWeights weights, ComputeBackend backend,
                       DenseTransformerLayout layout) {
        this(config, weights, backend, layout, DenseTransformerSpec.standard());
    }

    public Transformer(TransformerConfig config, ModelWeights weights, ComputeBackend backend,
                       DenseTransformerLayout layout, DenseTransformerSpec spec) {
        this.config = config;
        this.weights = weights;
        this.backend = backend;
        this.layout = layout == null ? DenseTransformerLayout.standard() : layout;
        this.spec = spec == null ? DenseTransformerSpec.standard() : spec;
        this.attentionScale = this.spec.effectiveAttentionScale(config.headDim());
    }

    /** Tensor-layout contract consumed by this executor. */
    public DenseTransformerLayout layout() {
        return layout;
    }

    /** Behavioral contract consumed by this executor. */
    public DenseTransformerSpec spec() {
        return spec;
    }

    /**
     * Runs the model on the given token ids and returns logits for the last
     * position. Appends new keys/values to the session KV cache.
     */
    public float[] forward(int[] ids, KVCache kvCache) {
        return run(ids, kvCache, false);
    }

    public boolean supportsGreedyToken() {
        return false;
    }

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

    public float[] lastLogits(KVCache kvCache) {
        return null;
    }

    public float[] forwardHidden(int[] ids, KVCache kvCache) {
        return run(ids, kvCache, true);
    }

    private float[] run(int[] ids, KVCache kvCache, boolean hiddenOnly) {
        int seqLen = ids.length;
        int dModel = config.dModel();
        int startPos = kvCache.size();

        float[] x = new float[seqLen * dModel];
        int vocabSize = embedTokens(ids, x);

        if (spec.embeddingScale() != 1.0f) {
            float scale = spec.embeddingScale();
            for (int i = 0; i < x.length; i++) {
                x[i] *= scale;
            }
        }

        if (!config.usesRope()) {
            float[] pe = new float[seqLen * dModel];
            ai.enr.core.tensor.TensorMath.sinusoidalPositionalEncoding(pe, seqLen, dModel, startPos);
            for (int i = 0; i < x.length; i++) {
                x[i] += pe[i];
            }
        }

        for (int b = 0; b < config.numBlocks(); b++) {
            boolean parallel = spec.residualMode() == DenseTransformerSpec.ResidualMode.PARALLEL_SHARED_NORM;
            FloatTensor attnNormed = applyNorm(FloatTensor.of(x, seqLen, dModel),
                    layout.attentionNorm(b), config.normEps());
            float[] attnBlock = attentionBlock(b, attnNormed, seqLen, startPos, kvCache);

            String postAttnName = layout.attentionPostNorm(b);
            if (postAttnName != null && weights.hasTensor(postAttnName)) {
                attnBlock = applyNormArray(attnBlock, seqLen, dModel, postAttnName, config.normEps());
            }

            String postFfnName = layout.ffnPostNorm(b);
            if (postFfnName != null && !weights.hasTensor(postFfnName)) {
                postFfnName = null;
            }
            float[] residualAfterAttn;
            if (parallel) {
                residualAfterAttn = x;
            } else {
                residualAfterAttn = new float[x.length];
                for (int i = 0; i < x.length; i++) {
                    residualAfterAttn[i] = x[i] + attnBlock[i];
                }
            }

            FloatTensor ffnNormed = parallel ? attnNormed
                    : applyNorm(FloatTensor.of(residualAfterAttn, seqLen, dModel),
                    layout.ffnNorm(b), config.normEps());
            float[] ffnBlock = denseOrMoeFfn(ffnNormed, b);
            if (postFfnName != null) {
                ffnBlock = applyNormArray(ffnBlock, seqLen, dModel, postFfnName, config.normEps());
            }

            float[] xAfter = new float[x.length];
            if (parallel) {
                for (int i = 0; i < x.length; i++) {
                    xAfter[i] = x[i] + attnBlock[i] + ffnBlock[i];
                }
            } else {
                for (int i = 0; i < x.length; i++) {
                    xAfter[i] = residualAfterAttn[i] + ffnBlock[i];
                }
            }
            x = xAfter;
        }

        FloatTensor xn = applyNorm(FloatTensor.of(x, seqLen, dModel),
                layout.outputNorm(), config.normEps());

        if (hiddenOnly) {
            return xn.data().clone();
        }
        return projectLogits(xn, seqLen, vocabSize);
    }

    /**
     * Shared full-attention block for one decoder layer: Q/K/V projections
     * (fused or split), biases, per-head Q/K RMSNorm, RoPE when configured,
     * KV-cache append, sliding-window/softcap/sink-aware attention, output
     * projection, value scaling. Returns the attention block output without
     * post-norm or residual add.
     */
    protected float[] attentionBlock(int b, FloatTensor attnNormed, int seqLen,
                                     int startPos, KVCache kvCache) {
        int dModel = config.dModel();
        int heads = config.numHeads();
        int keyDim = config.headDim();
        int valueDim = config.valueHeadDim();
        int cacheKvHeads = kvCache.numKvHeads();
        boolean sliding = spec.isSlidingWindowLayer(b);
        int window = sliding ? spec.slidingWindow() : 0;
        float layerTheta = spec.ropeThetaForLayer(b, config.ropeTheta());
        int layerKvHeads = spec.kvHeadsForLayer(b, cacheKvHeads);
        if (layerKvHeads <= 0 || layerKvHeads > cacheKvHeads || heads % layerKvHeads != 0) {
            throw new IllegalStateException("Invalid KV head count " + layerKvHeads
                    + " for layer " + b + " (heads=" + heads + ", cacheKvHeads=" + cacheKvHeads + ")");
        }
        int qWidth = heads * keyDim;
        int kWidth = layerKvHeads * keyDim;
        int vWidth = layerKvHeads * valueDim;
        int attnWidth = heads * valueDim;

        String fusedQkvName = layout.fusedAttentionQkv(b);
        float[] qd;
        float[] kd;
        float[] vd;
        if (fusedQkvName != null && weights.hasTensor(fusedQkvName)) {
            float[] qkv = matmulWeight(attnNormed, fusedQkvName).data();
            addBiasForWeight(qkv, fusedQkvName);
            int fusedWidth = qWidth + kWidth + vWidth;
            if (qkv.length != seqLen * fusedWidth) {
                throw new IllegalStateException("Fused QKV width mismatch at layer " + b
                        + ": got " + (qkv.length / seqLen) + ", expected " + fusedWidth);
            }
            qd = new float[seqLen * qWidth];
            kd = new float[seqLen * kWidth];
            vd = new float[seqLen * vWidth];
            for (int r = 0; r < seqLen; r++) {
                int src = r * fusedWidth;
                System.arraycopy(qkv, src, qd, r * qWidth, qWidth);
                System.arraycopy(qkv, src + qWidth, kd, r * kWidth, kWidth);
                System.arraycopy(qkv, src + qWidth + kWidth, vd, r * vWidth, vWidth);
            }
        } else {
            qd = matmulWeight(attnNormed, layout.attentionQ(b)).data();
            kd = matmulWeight(attnNormed, layout.attentionK(b)).data();
            vd = matmulWeight(attnNormed, layout.attentionV(b)).data();
            addBias(qd, weights, layout.attentionQBias(b));
            addBias(kd, weights, layout.attentionKBias(b));
            addBias(vd, weights, layout.attentionVBias(b));
        }

        String qNormName = layout.attentionQNorm(b);
        String kNormName = layout.attentionKNorm(b);
        FloatTensor qNormT = qNormName == null ? null : weights.getOptional(qNormName);
        FloatTensor kNormT = kNormName == null ? null : weights.getOptional(kNormName);
        if (qNormT != null) {
            applyHeadRmsNorm(qd, seqLen, heads, keyDim, qNormT.data(), config.normEps());
        }
        if (kNormT != null) {
            applyHeadRmsNorm(kd, seqLen, layerKvHeads, keyDim, kNormT.data(), config.normEps());
        }

        if (config.usesRope()) {
            applyRope(qd, seqLen, heads, keyDim, startPos, layout.neoxRope(), layerTheta);
            applyRope(kd, seqLen, layerKvHeads, keyDim, startPos, layout.neoxRope(), layerTheta);
        }

        int kvLen = startPos + seqLen;
        float[] attnFlat;
        boolean deviceKv = kvCache.isDeviceLayer(b);
        boolean appendKvAtEnd = true;
        if (deviceKv) {
            if (needsCustomAttention(window, keyDim, valueDim) || layerKvHeads != cacheKvHeads) {
                throw new IllegalStateException("Device-resident KV layer " + b
                        + " requires attention features unsupported by the device KV kernel "
                        + "(window=" + window + ", keyDim=" + keyDim + ", valueDim=" + valueDim
                        + ", layerKvHeads=" + layerKvHeads + ", cacheKvHeads=" + cacheKvHeads + ")");
            }
            // Device path: upload only the new tokens and attend directly against
            // the device KV buffers (no replicated per-head host K/V materialization).
            kvCache.append(b, kd, vd, seqLen);
            attnFlat = kvCache.attentionDevice(b, qd, seqLen, heads, layerKvHeads,
                    keyDim, kvLen, startPos, attentionScale);
            appendKvAtEnd = false;
        } else {
            float[] kFlat = kvCache.keyCache(b);
            float[] vFlat = kvCache.valueCache(b);
            float[] keys = new float[heads * kvLen * keyDim];
            float[] values = new float[heads * kvLen * valueDim];
            int kvHeadDivisor = heads / layerKvHeads;
            for (int h = 0; h < heads; h++) {
                int kvHead = h / kvHeadDivisor;
                for (int c = 0; c < kvLen; c++) {
                    int kTarget = (h * kvLen + c) * keyDim;
                    int vTarget = (h * kvLen + c) * valueDim;
                    if (c < startPos) {
                        System.arraycopy(kFlat, (c * cacheKvHeads + kvHead) * keyDim,
                                keys, kTarget, keyDim);
                        System.arraycopy(vFlat, (c * cacheKvHeads + kvHead) * valueDim,
                                values, vTarget, valueDim);
                    } else {
                        int row = c - startPos;
                        System.arraycopy(kd, row * kWidth + kvHead * keyDim,
                                keys, kTarget, keyDim);
                        System.arraycopy(vd, row * vWidth + kvHead * valueDim,
                                values, vTarget, valueDim);
                    }
                }
            }

            float[] qViewData = new float[heads * seqLen * keyDim];
            for (int h = 0; h < heads; h++) {
                for (int r = 0; r < seqLen; r++) {
                    System.arraycopy(qd, r * qWidth + h * keyDim,
                            qViewData, (h * seqLen + r) * keyDim, keyDim);
                }
            }

            float[] attnData;
            if (needsCustomAttention(window, keyDim, valueDim)) {
                float[] sinks = spec.attentionSinks() ? loadAttentionSinks(b, heads) : null;
                attnData = customAttention(qViewData, keys, values, heads, seqLen, kvLen,
                        keyDim, valueDim, startPos, attentionScale, window,
                        spec.attentionLogitSoftcap(), sinks);
            } else {
                FloatTensor qView = FloatTensor.of(qViewData, heads, seqLen, keyDim);
                FloatTensor kView = FloatTensor.of(keys, heads, kvLen, keyDim);
                FloatTensor vView = FloatTensor.of(values, heads, kvLen, valueDim);
                attnData = backend.attention(qView, kView, vView, attentionScale, startPos).data();
            }

            attnFlat = new float[seqLen * attnWidth];
            for (int h = 0; h < heads; h++) {
                for (int r = 0; r < seqLen; r++) {
                    System.arraycopy(attnData, (h * seqLen + r) * valueDim,
                            attnFlat, r * attnWidth + h * valueDim, valueDim);
                }
            }
        }

        FloatTensor o = matmulWeight(FloatTensor.of(attnFlat, seqLen, attnWidth),
                layout.attentionOutput(b));
        float[] attnBlock = o.data();
        if (layout.attentionOutput(b) != null) {
            addBiasForWeight(attnBlock, layout.attentionOutput(b));
        }
        if (spec.attentionValueScale() != 1.0f) {
            for (int i = 0; i < attnBlock.length; i++) {
                attnBlock[i] *= spec.attentionValueScale();
            }
        }

        if (appendKvAtEnd) {
            float[] kvKeys = new float[seqLen * cacheKvHeads * keyDim];
            float[] kvValues = new float[seqLen * cacheKvHeads * valueDim];
            for (int r = 0; r < seqLen; r++) {
                for (int kvHead = 0; kvHead < layerKvHeads; kvHead++) {
                    System.arraycopy(kd, r * kWidth + kvHead * keyDim,
                            kvKeys, (r * cacheKvHeads + kvHead) * keyDim, keyDim);
                    System.arraycopy(vd, r * vWidth + kvHead * valueDim,
                            kvValues, (r * cacheKvHeads + kvHead) * valueDim, valueDim);
                }
            }
            kvCache.append(b, kvKeys, kvValues, seqLen);
        }
        return attnBlock;
    }

    /** Final output projection + optional output bias + final logit softcap. */
    protected float[] projectLogits(FloatTensor xn, int seqLen, int vocabSize) {
        int dModel = config.dModel();
        FloatTensor logits;
        if (config.embeddingTied()) {
            QuantizedWeight embQ = weights.quantizedWeight(layout.tokenEmbedding());
            if (embQ != null) {
                logits = backend.matmulQuantized(xn, embQ);
            } else {
                FloatTensor emb = weights.get(layout.tokenEmbedding());
                FloatTensor embAsRows = FloatTensor.of(emb.data(), vocabSize, dModel);
                FloatTensor projection = ai.enr.core.tensor.TensorMath.transpose(embAsRows);
                logits = backend.matmul(xn, projection);
            }
        } else {
            String outputWeight = layout.outputWeight() == null ? "output.weight" : layout.outputWeight();
            logits = matmulWeight(xn, outputWeight);
        }
        float[] last = new float[vocabSize];
        float[] allLogits = logits.data();
        System.arraycopy(allLogits, (seqLen - 1) * vocabSize, last, 0, vocabSize);
        addBias(last, weights, layout.outputBias());
        if (spec.finalLogitSoftcap() > 0f) {
            float cap = spec.finalLogitSoftcap();
            for (int i = 0; i < last.length; i++) {
                last[i] = (float) (cap * Math.tanh(last[i] / cap));
            }
        }
        return last;
    }

    protected float[] denseOrMoeFfn(FloatTensor xn, int b) {
        String p = layout.layerPrefix(b);
        if (spec.moe() != null && weights.hasTensor(p + "ffn_gate_inp.weight")) {
            return moeFfn(xn, b);
        }
        return ffn(xn, b);
    }

    protected float[] ffn(FloatTensor xn, int b) {
        int seqLen = (int) xn.shape()[0];
        switch (spec.ffnKind()) {
            case PARALLEL_GATED: {
                FloatTensor gate = matmulWeight(xn, layout.ffnGate(b));
                FloatTensor up = matmulWeight(xn, layout.ffnUp(b));
                float[] g = gate.data();
                float[] u = up.data();
                addBiasForWeight(g, layout.ffnGate(b));
                addBiasForWeight(u, layout.ffnUp(b));
                int n = g.length;
                float[] h;
                if (spec.activation() == DenseTransformerSpec.Activation.SWIGLU) {
                    h = backend.siluMul(gate, up).data();
                } else {
                    h = new float[n];
                    activateGated(spec.activation(), g, u, h, n);
                }
                FloatTensor down = matmulWeight(FloatTensor.of(h, seqLen, n / seqLen), layout.ffnDown(b));
                float[] out = down.data();
                addBiasForWeight(out, layout.ffnDown(b));
                return out;
            }
            case SEQUENTIAL_UP_DOWN: {
                FloatTensor up = matmulWeight(xn, layout.ffnUp(b));
                float[] h = up.data();
                addBiasForWeight(h, layout.ffnUp(b));
                activateInPlace(spec.activation(), h, h.length);
                FloatTensor down = matmulWeight(FloatTensor.of(h, seqLen, h.length / seqLen), layout.ffnDown(b));
                float[] out = down.data();
                addBiasForWeight(out, layout.ffnDown(b));
                return out;
            }
            case SEQUENTIAL_FUSED_GATE_UP: {
                FloatTensor fused = matmulWeight(xn, layout.ffnUp(b));
                float[] f = fused.data();
                addBiasForWeight(f, layout.ffnUp(b));
                int total = f.length;
                int perRow = total / seqLen;
                int nff = perRow / 2;
                float[] h = new float[seqLen * nff];
                for (int r = 0; r < seqLen; r++) {
                    int src = r * perRow;
                    int dst = r * nff;
                    switch (spec.activation()) {
                        case SWIGLU -> {
                            for (int j = 0; j < nff; j++) {
                                float g = f[src + j];
                                h[dst + j] = HybridOps.silu(g) * f[src + nff + j];
                            }
                        }
                        case GEGLU -> {
                            for (int j = 0; j < nff; j++) {
                                h[dst + j] = HybridOps.gelu(f[src + j]) * f[src + nff + j];
                            }
                        }
                        case GELU -> {
                            for (int j = 0; j < nff; j++) {
                                h[dst + j] = HybridOps.gelu(f[src + j]);
                            }
                        }
                        case RELU_SQUARED -> {
                            for (int j = 0; j < nff; j++) {
                                float v = f[src + j];
                                h[dst + j] = v > 0f ? v * v : 0f;
                            }
                        }
                        case SILU -> {
                            for (int j = 0; j < nff; j++) {
                                float g = f[src + j];
                                h[dst + j] = HybridOps.silu(g);
                            }
                        }
                    }
                }
                FloatTensor down = matmulWeight(FloatTensor.of(h, seqLen, nff), layout.ffnDown(b));
                float[] out = down.data();
                addBiasForWeight(out, layout.ffnDown(b));
                return out;
            }
            default:
                throw new IllegalStateException("Unknown FFN kind: " + spec.ffnKind());
        }
    }

    protected float[] moeFfn(FloatTensor xn, int b) {
        DenseMoeSpec moe = spec.moe();
        int seqLen = (int) xn.shape()[0];
        int nEmb = config.dModel();
        String p = layout.layerPrefix(b);
        FloatTensor routerT = matmulWeight(xn, p + "ffn_gate_inp.weight");
        float[] router = routerT.data();
        addBias(router, weights, p + "ffn_gate_inp.bias");
        int nExp = moe.expertCount() > 0 ? moe.expertCount() : router.length / Math.max(1, seqLen);
        int k = moe.expertsPerToken();
        int expFfn = moe.expertFfnLength();
        float[] bias = null;
        FloatTensor biasT = weights.getOptional(p + "exp_probs_b.bias");
        if (biasT == null) {
            biasT = weights.getOptional(p + "ffn_exp_probs_b.bias");
        }
        if (biasT != null) {
            bias = biasT.data();
        }
        String gateName = p + "ffn_gate_exps.weight";
        String upName = p + "ffn_up_exps.weight";
        String downName = p + "ffn_down_exps.weight";
        MoeBlock.Activation routedAct = moe.routedActivation() == DenseTransformerSpec.Activation.RELU_SQUARED
                ? MoeBlock.Activation.RELU_SQUARED : MoeBlock.Activation.SWIGLU;
        boolean hasGate = weights.hasTensor(gateName) && routedAct == MoeBlock.Activation.SWIGLU;
        boolean quantized = weights.supportsQuantizedSlices(upName)
                && weights.supportsQuantizedSlices(downName)
                && (!hasGate || weights.supportsQuantizedSlices(gateName));
        String latentDownName = p + "ffn_latent_down.weight";
        boolean hasLatent = weights.hasTensor(latentDownName);
        float[] routedInputData;
        int expertDim = nEmb;
        if (hasLatent) {
            float[] latent = matmulWeight(xn, latentDownName).data();
            routedInputData = latent;
            expertDim = latent.length / seqLen;
        } else {
            routedInputData = xn.data();
        }
        float[] gateFlat = !quantized && hasGate ? weights.get(gateName).data() : null;
        float[] upFlat = !quantized ? weights.get(upName).data() : null;
        float[] downFlat = !quantized ? weights.get(downName).data() : null;
        float[] out = new float[seqLen * expertDim];
        for (int r = 0; r < seqLen; r++) {
            float[] logits = Arrays.copyOfRange(router, r * nExp, (r + 1) * nExp);
            MoeRouting.Selection sel = moe.gating() == DenseMoeSpec.Gating.SIGMOID
                    ? MoeRouting.routeSigmoid(logits, bias, k, moe.groups(), moe.groupsUsed(),
                            moe.weightsNorm(), moe.weightsScale())
                    : MoeRouting.route(logits, bias, k, moe.groups(), moe.groupsUsed(),
                            moe.weightsNorm(), moe.weightsScale());
            float[] xrow = Arrays.copyOfRange(routedInputData, r * expertDim, (r + 1) * expertDim);
            float[] routed;
            if (quantized) {
                QuantizedWeight[] gate = hasGate
                        ? MoeBlock.expertSlices(weights, gateName, sel.indices(), expFfn, expertDim)
                        : null;
                QuantizedWeight[] up = MoeBlock.expertSlices(weights, upName, sel.indices(),
                        expFfn, expertDim);
                QuantizedWeight[] down = MoeBlock.expertSlices(weights, downName, sel.indices(),
                        expertDim, expFfn);
                routed = MoeBlock.routedExpertsQuantized(backend, xrow, expertDim, expFfn,
                        gate, up, down, sel.indices(), sel.weights(), routedAct);
            } else {
                routed = MoeBlock.routedExperts(xrow, expertDim, expFfn, upFlat, gateFlat, downFlat,
                        sel.indices(), sel.weights(), routedAct);
            }
            System.arraycopy(routed, 0, out, r * expertDim, expertDim);
        }
        if (hasLatent) {
            String latentUpName = p + "ffn_latent_up.weight";
            out = matmulWeight(FloatTensor.of(out, seqLen, expertDim), latentUpName).data();
        }
        boolean hasShared = moe.hasSharedExpert() || weights.hasTensor(p + "ffn_down_shexp.weight");
        if (hasShared) {
            float[] shared = sharedExpertFfn(xn, b, moe);
            for (int i = 0; i < out.length; i++) {
                out[i] += shared[i];
            }
        }
        return out;
    }

    protected float[] sharedExpertFfn(FloatTensor xn, int b, DenseMoeSpec moe) {
        int seqLen = (int) xn.shape()[0];
        String p = layout.layerPrefix(b);
        boolean hasGate = weights.hasTensor(p + "ffn_gate_shexp.weight");
        if (moe.sharedGated() && hasGate) {
            FloatTensor gate = matmulWeight(xn, p + "ffn_gate_shexp.weight");
            FloatTensor up = matmulWeight(xn, p + "ffn_up_shexp.weight");
            float[] g = gate.data();
            float[] u = up.data();
            addBiasForWeight(g, p + "ffn_gate_shexp.weight");
            addBiasForWeight(u, p + "ffn_up_shexp.weight");
            float[] h = new float[g.length];
            if (moe.sharedActivation() == DenseTransformerSpec.Activation.SWIGLU) {
                h = backend.siluMul(FloatTensor.of(g, 1, g.length),
                        FloatTensor.of(u, 1, u.length)).data();
            } else {
                activateGated(moe.sharedActivation(), g, u, h, h.length);
            }
            FloatTensor down = matmulWeight(FloatTensor.of(h, seqLen, h.length / seqLen),
                    p + "ffn_down_shexp.weight");
            float[] out = down.data();
            addBiasForWeight(out, p + "ffn_down_shexp.weight");
            return out;
        }
        FloatTensor up = matmulWeight(xn, p + "ffn_up_shexp.weight");
        float[] h = up.data();
        addBiasForWeight(h, p + "ffn_up_shexp.weight");
        activateInPlace(moe.sharedActivation(), h, h.length);
        FloatTensor down = matmulWeight(FloatTensor.of(h, seqLen, h.length / seqLen),
                p + "ffn_down_shexp.weight");
        float[] out = down.data();
        addBiasForWeight(out, p + "ffn_down_shexp.weight");
        return out;
    }

    private static int gatedMode(DenseTransformerSpec.Activation act) {
        return switch (act) {
            case SWIGLU, SILU -> 0;
            case GEGLU -> 1;
            case GELU -> 2;
            case RELU_SQUARED -> 3;
        };
    }

    private static int inplaceMode(DenseTransformerSpec.Activation act) {
        return switch (act) {
            case GELU, GEGLU -> 1;
            case RELU_SQUARED -> 2;
            default -> 0;
        };
    }

    private void activateGated(DenseTransformerSpec.Activation act,
                               float[] gate, float[] up, float[] out, int n) {
        float[] res = backend.gatedActivation(gate, up, gatedMode(act));
        System.arraycopy(res, 0, out, 0, n);
    }

    private void activateInPlace(DenseTransformerSpec.Activation act, float[] x, int n) {
        float[] res = backend.inplaceActivation(x, inplaceMode(act));
        System.arraycopy(res, 0, x, 0, n);
    }

    protected FloatTensor applyNorm(FloatTensor x, String weightName, float eps) {
        float[] w = weights.get(weightName).data();
        float[] b = optionalBiasForWeight(weightName);
        if (spec.normKind() == DenseTransformerSpec.NormKind.LAYER_NORM || b != null) {
            return backend.rowNorm(x, w, b,
                    spec.normKind() == DenseTransformerSpec.NormKind.LAYER_NORM, eps);
        }
        return backend.rmsNorm(x, w, eps);
    }

    protected float[] applyNormArray(float[] data, int rows, int dim, String weightName, float eps) {
        float[] w = weights.get(weightName).data();
        float[] b = optionalBiasForWeight(weightName);
        boolean layerNorm = spec.normKind() == DenseTransformerSpec.NormKind.LAYER_NORM;
        if (layerNorm || b != null) {
            return backend.rowNorm(FloatTensor.of(data, rows, dim), w, b, layerNorm, eps).data();
        }
        float[] out = new float[data.length];
        for (int r = 0; r < rows; r++) {
            float[] row = new float[dim];
            System.arraycopy(data, r * dim, row, 0, dim);
            float[] norm = backend.rmsNorm(FloatTensor.of(row, 1, dim), w, eps).data();
            System.arraycopy(norm, 0, out, r * dim, dim);
        }
        return out;
    }

    private boolean needsCustomAttention(int window, int keyDim, int valueDim) {
        return window > 0 || spec.attentionLogitSoftcap() > 0f || spec.attentionSinks()
                || keyDim != valueDim;
    }

    private float[] loadAttentionSinks(int block, int heads) {
        if (!spec.attentionSinks()) {
            return null;
        }
        FloatTensor t = weights.getOptional("blk." + block + ".attn_sinks.weight");
        if (t == null) {
            return null;
        }
        if (t.data().length != heads) {
            throw new IllegalStateException("Invalid attention sinks length for layer " + block
                    + ": expected " + heads + ", got " + t.data().length);
        }
        return t.data();
    }

    protected float[] customAttention(float[] q, float[] keys, float[] values,
                                    int heads, int seqLen, int kvLen, int keyDim, int valueDim,
                                    int startPos, float scale, int window,
                                    float softcap, float[] sinks) {
        cpuFallback("dense_custom_attention");
        float[] out = new float[heads * seqLen * valueDim];
        for (int h = 0; h < heads; h++) {
            int qHead = h * seqLen * keyDim;
            int kHead = h * kvLen * keyDim;
            int vHead = h * kvLen * valueDim;
            int outHead = h * seqLen * valueDim;
            for (int r = 0; r < seqLen; r++) {
                int pos = startPos + r;
                int minCell = window > 0 ? Math.max(0, pos - window + 1) : 0;
                int maxCell = Math.min(pos, kvLen - 1);
                int n = maxCell - minCell + 1;
                double[] scores = new double[n];
                double max = Double.NEGATIVE_INFINITY;
                for (int c = minCell; c <= maxCell; c++) {
                    double dot = 0.0;
                    for (int d = 0; d < keyDim; d++) {
                        dot += (double) q[qHead + r * keyDim + d]
                                * keys[kHead + c * keyDim + d];
                    }
                    double s = dot * scale;
                    if (softcap > 0f) {
                        s = softcap * Math.tanh(s / softcap);
                    }
                    scores[c - minCell] = s;
                    max = Math.max(max, s);
                }
                double sinkLogit = sinks == null ? Double.NEGATIVE_INFINITY : sinks[h];
                double maxAll = Math.max(max, sinkLogit);
                double sum = 0.0;
                for (int i = 0; i < n; i++) {
                    scores[i] = Math.exp(scores[i] - maxAll);
                    sum += scores[i];
                }
                if (sinks != null) {
                    sum += Math.exp(sinkLogit - maxAll);
                }
                int outOff = outHead + r * valueDim;
                for (int i = 0; i < n; i++) {
                    double p = scores[i] / sum;
                    int c = minCell + i;
                    for (int d = 0; d < valueDim; d++) {
                        out[outOff + d] += (float) (p * values[vHead + c * valueDim + d]);
                    }
                }
            }
        }
        return out;
    }

    protected int embedTokens(int[] ids, float[] x) {
        int dModel = config.dModel();
        float[] row = new float[dModel];
        int vocabSize = 0;
        for (int r = 0; r < ids.length; r++) {
            vocabSize = embedTokenRow(ids[r], row);
            System.arraycopy(row, 0, x, r * dModel, dModel);
        }
        return vocabSize;
    }

    /**
     * Embeds one token id into {@code dst} using the layout's token embedding
     * tensor (quantized row lookup or F32 row copy). Out-of-range ids map to
     * token 1, matching the shared executor contract.
     */
    protected int embedTokenRow(int token, float[] dst) {
        String name = layout.tokenEmbedding();
        QuantizedWeight embQ = weights.quantizedWeight(name);
        if (embQ != null) {
            int vocabSize = embQ.rows();
            int id = token >= 0 && token < vocabSize ? token : 1;
            embQ.getRow(id, dst);
            return vocabSize;
        }
        FloatTensor embeddings = weights.get(name);
        int vocabSize = (int) embeddings.shape()[0];
        int id = token >= 0 && token < vocabSize ? token : 1;
        System.arraycopy(embeddings.data(), id * dst.length, dst, 0, dst.length);
        return vocabSize;
    }

    protected FloatTensor matmulWeight(FloatTensor x, String name) {
        QuantizedWeight qw = weights.quantizedWeight(name);
        if (qw != null) {
            return backend.matmulQuantized(x, qw);
        }
        FloatTensor w = weights.get(name);
        return backend.matmulStableWeight(x,
                FloatTensor.of(w.data(), w.shape()[0], w.shape()[1]));
    }

    protected static void addBias(float[] out, ModelWeights weights, String name) {
        if (name == null) {
            return;
        }
        FloatTensor bias = weights.getOptional(name);
        if (bias == null) {
            return;
        }
        float[] b = bias.data();
        int d = b.length;
        if (d == 0 || out.length % d != 0) {
            return;
        }
        for (int r = 0; r < out.length / d; r++) {
            for (int j = 0; j < d; j++) {
                out[r * d + j] += b[j];
            }
        }
    }

    protected void addBiasForWeight(float[] out, String weightName) {
        String bName = biasNameOf(weightName);
        if (bName != null) {
            addBias(out, weights, bName);
        }
    }

    protected float[] optionalBiasForWeight(String weightName) {
        String bName = biasNameOf(weightName);
        if (bName == null) {
            return null;
        }
        FloatTensor bias = weights.getOptional(bName);
        return bias == null ? null : bias.data();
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

    protected void applyRope(float[] qkv, int seqLen, int heads, int headDim, int startPos,
                           boolean neox, float theta) {
        int nRot = Math.min(config.ropeDim(), headDim);
        if (nRot <= 0) {
            return;
        }
        float freqScale = config.ropeFreqScale();
        int half = nRot / 2;
        for (int r = 0; r < seqLen; r++) {
            int absolutePos = startPos + r;
            for (int h = 0; h < heads; h++) {
                int off = r * heads * headDim + h * headDim;
                for (int p = 0; p < half; p++) {
                    int i = neox ? p : 2 * p;
                    int j = neox ? p + half : 2 * p + 1;
                    float invFreq = 1.0f / (float) Math.pow(theta, (double) (2 * p) / nRot);
                    double angle = (double) absolutePos * invFreq * freqScale;
                    float cos = (float) Math.cos(angle);
                    float sin = (float) Math.sin(angle);
                    float a = qkv[off + i];
                    float b = qkv[off + j];
                    qkv[off + i] = a * cos - b * sin;
                    qkv[off + j] = a * sin + b * cos;
                }
            }
        }
    }

    /** Elementwise in-place residual add shared by executors. */
    protected static void addInPlace(float[] dst, float[] src) {
        for (int i = 0; i < dst.length; i++) {
            dst[i] += src[i];
        }
    }

    protected void cpuFallback(String op) {
        cpuFallbacks.computeIfAbsent(op, k -> new AtomicLong()).incrementAndGet();
    }

    /** Diagnostics: elementwise/control-path operations executed on the host. */
    public Map<String, Long> cpuFallbackCounts() {
        Map<String, Long> out = new java.util.TreeMap<>();
        for (Map.Entry<String, AtomicLong> e : cpuFallbacks.entrySet()) {
            out.put(e.getKey(), e.getValue().get());
        }
        return out;
    }

    public TransformerConfig config() {
        return config;
    }

    public ComputeBackend backend() {
        return backend;
    }

    public void releaseSession(KVCache kvCache) {
        if (kvCache != null) {
            // Release any device-resident KV buffers owned by this session.
            try {
                kvCache.clear();
            } catch (RuntimeException ignored) {
                // backend may already be closing; KVCache.clear() is best effort here
            }
        }
    }

    public void releaseAllSessions() {
    }

    public long sessionDeviceBytes() {
        return 0L;
    }

    public ModelWeights weights() {
        return weights;
    }
}
