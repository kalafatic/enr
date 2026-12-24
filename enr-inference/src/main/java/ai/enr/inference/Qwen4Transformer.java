package ai.enr.inference;

import ai.enr.compute.ComputeBackend;
import ai.enr.compute.HybridKernels;
import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.loader.api.Architecture;

/**
 * Qwen4 ({@code qwen4exp}) executor, reusing the shared engine primitives
 * ({@link GatedDeltaNet}, {@link HybridOps}, {@link HyperConnection},
 * {@link MoeRouting}, {@link MoeBlock}, {@link QsaIndexer}) and packed
 * quantized weights.
 *
 * <p>Implements the full trunk: hyper-connection mixes, Gated DeltaNet linear
 * layers (combined qkvz / beta-alpha, causal conv, tiled value heads, sigmoid
 * gated norm), QSA full-attention layers (gated GQA with the k-pool lightning
 * indexer selection), PLE n-gram embeddings, and the 256-expert top-8 MoE plus
 * gated shared expert.</p>
 *
 * <p>The MTP block is an optional auxiliary draft head and is not executed by
 * this primary next-token executor; {@link #forwardHidden(int[], KVCache)} is
 * not implemented because Qwen4's final hyper-connection output state is not a
 * single per-token residual stream.</p>
 */
public final class Qwen4Transformer extends Transformer {

    private final Architecture arch;
    private final ModelWeights weights;
    private final ComputeBackend backend;
    private final java.util.Map<KVCache, State> sessions =
            java.util.Collections.synchronizedMap(new java.util.WeakHashMap<>());
    private final java.util.concurrent.locks.ReentrantLock executionLock =
            new java.util.concurrent.locks.ReentrantLock();
    private final int nEmb;
    private final int hc;
    private final int hcDim;
    private final float eps;

    // attention / delta dims
    private final int keyDim;      // numKHeads * headKDim
    private final int valueDim;    // numVHeads * headVDim
    private final int numKHeads;
    private final int numVHeads;
    private final int headKDim;
    private final int headVDim;
    private final int convKernel;

    // MoE / dense FFN
    private final int nExpert;
    private final int nExpertUsed;
    private final int nExpFfn;
    private final int nShexpFfn;

    // attention
    private final int heads;
    private final int kvHeads;
    private final int headDim;
    private final int ropeDim;
    private final float ropeTheta;
    private final float attentionScale;
    private final int trunkLayers;
    private final boolean[] attentionLayer;

    // QSA attention indexer
    private final int indexerHeads;
    private final int indexerDim;
    private final int indexerTopK;
    private final int[] compressRatio;
    /** Non-zero => QSA k-pool indexer active for the model's full-attention layers. */
    private final boolean qsaEnabled;
    private final int qsaKpool;

    // PLE (layer 1 only)
    private final boolean[] isPle;
    private final int pleNgram;
    private final int plePerGram;
    private final int pleHeads;
    private final int pleHeadDim;
    private final int pleKernel;
    private final int[] pleOffsets;
    private final int[] pleVocab;
    private final long[] pleMult;
    private final int pleEos;
    private final int pleConvDim;
    private final HybridKernels hybridKernels;

    public Qwen4Transformer(Architecture arch, ModelWeights weights, ComputeBackend backend) {
        this(arch, TransformerConfig.from(arch), weights, backend);
    }

    public Qwen4Transformer(Architecture arch, TransformerConfig config, ModelWeights weights,
                           ComputeBackend backend) {
        super(config, weights, backend);
        this.arch = arch;
        this.weights = weights;
        this.backend = backend;
        this.hybridKernels = (backend instanceof HybridKernels hk && hk.hybridCudaAvailable())
                ? hk : null;
        this.nEmb = arch.dModel();
        this.hc = arch.hcCount();
        this.hcDim = nEmb * hc;
        this.eps = arch.normEps();
        this.numKHeads = arch.ssmGroupCount();
        this.numVHeads = arch.ssmTimeStepRank();
        this.headKDim = arch.ssmStateSize();
        this.headVDim = arch.ssmInnerSize() / arch.ssmTimeStepRank();
        this.keyDim = numKHeads * headKDim;
        this.valueDim = numVHeads * headVDim;
        this.convKernel = arch.ssmConvKernel();
        this.nExpert = arch.expertCount();
        this.nExpertUsed = arch.expertUsedCount();
        this.nExpFfn = arch.expertFfnLength() > 0
                ? arch.expertFfnLength()
                : Math.max(1, arch.dff() / Math.max(1, nExpertUsed));
        this.nShexpFfn = arch.expertSharedFfnLength() > 0
                ? arch.expertSharedFfnLength() : nExpFfn;

        this.heads = arch.numHeads();
        this.kvHeads = arch.numKvHeads();
        this.headDim = arch.keyLength();
        this.ropeDim = Math.min(Math.max(0, arch.ropeDim()), headDim);
        this.ropeTheta = arch.ropeTheta();
        this.attentionScale = 1.0f / (float) Math.sqrt(headDim);
        this.trunkLayers = arch.numBlocks() - Math.max(0, arch.nextnPredictLayers());
        this.indexerHeads = arch.indexerHeadCount();
        this.indexerDim = arch.indexerKeyLength();
        this.indexerTopK = arch.indexerTopK();
        this.compressRatio = arch.compressRatios();
        this.attentionLayer = new boolean[trunkLayers];
        int interval = arch.fullAttentionInterval() > 0 ? arch.fullAttentionInterval() : 4;
        boolean[] recurrent = arch.recurrentLayers();
        for (int i = 0; i < trunkLayers; i++) {
            attentionLayer[i] = recurrent.length > i ? !recurrent[i] : (i + 1) % interval == 0;
        }
        if (hc <= 1) {
            throw new IllegalStateException("Qwen4 hyper_connection.count must be greater than one, got " + hc);
        }
        if (heads <= 0 || kvHeads <= 0 || headDim <= 0 || heads % kvHeads != 0) {
            throw new IllegalStateException("Invalid Qwen4 attention dimensions: heads=" + heads
                    + " kvHeads=" + kvHeads + " headDim=" + headDim);
        }
        if (trunkLayers <= 0) {
            throw new IllegalStateException("Qwen4 has no trunk layers");
        }
        if (!attentionLayer[trunkLayers - 1]) {
            throw new IllegalStateException("Qwen4 executor requires the last trunk layer to be full "
                    + "attention (full_attention_interval must divide the trunk block count)");
        }
        int kpool = 0;
        for (int il = 0; il < compressRatio.length; il++) {
            int r = compressRatio[il];
            if (r == 0) {
                continue;
            }
            if (r < 1) {
                throw new IllegalStateException("Qwen4 compress_ratio must be >= 0, got " + r
                        + " at layer " + il);
            }
            if (kpool != 0 && r != kpool) {
                throw new IllegalStateException("Qwen4 QSA layers must share one compress ratio, got "
                        + kpool + " and " + r);
            }
            kpool = r;
        }
        if (kpool > 0) {
            if (indexerHeads <= 0 || indexerDim <= 0 || indexerTopK <= 0) {
                throw new IllegalStateException("Qwen4 QSA compress ratios require indexer metadata: "
                        + "head_count=" + indexerHeads + " key_length=" + indexerDim
                        + " top_k=" + indexerTopK);
            }
            if (kpool == 1 || indexerTopK % kpool != 0) {
                throw new IllegalStateException("Qwen4 QSA requires a compress ratio above 1 that "
                        + "divides indexer top_k, got ratio=" + kpool + " top_k=" + indexerTopK);
            }
            for (int il = 0; il < Math.min(trunkLayers, compressRatio.length); il++) {
                if (compressRatio[il] > 0 && attentionLayer[il]) {
                    String p = "blk." + il + ".";
                    String[] required = {p + "indexer.q_proj.weight", p + "indexer.k_proj.weight",
                            p + "indexer.q_norm.weight", p + "indexer.k_norm.weight"};
                    for (String name : required) {
                        if (!weights.hasTensor(name)) {
                            throw new IllegalStateException("Qwen4 QSA layer " + il
                                    + " is missing indexer tensor " + name);
                        }
                    }
                }
            }
        }
        this.qsaEnabled = kpool > 0;
        this.qsaKpool = kpool;

        this.isPle = new boolean[trunkLayers];
        for (int il : arch.pleLayers()) {
            if (il >= 0 && il < trunkLayers) {
                isPle[il] = true;
            }
        }
        this.pleNgram = arch.pleNgramSize();
        this.plePerGram = arch.pleHeadsPerNgram();
        this.pleHeads = (pleNgram - 1) * plePerGram;
        this.pleHeadDim = arch.embeddingLengthPerLayerInput();
        this.pleKernel = arch.pleConvKernel();
        this.pleOffsets = arch.pleHeadOffsets();
        this.pleVocab = arch.pleHeadVocabSizes();
        this.pleMult = arch.pleLayerMultipliers();
        this.pleEos = arch.pleEosTokenId();
        this.pleConvDim = hcDim;
    }

    /** Per-layer persistent state for recurrent DeltaNet, convolution and QSA indexer caches. */
    public static final class State {
        final float[][] recurrent;
        final float[][] conv;
        final float[][] pleConv;
        final QsaIndexer.Cache[] indexer;
        int prev1 = -1;
        int prev2 = -1;
        boolean hasPrev1;
        boolean hasPrev2;

        public State(int layers, int numVHeads, int headKDim, int headVDim, int convKernel, int convDim) {
            this(layers, numVHeads, headKDim, headVDim, convKernel, convDim, 0, 0);
        }

        public State(int layers, int numVHeads, int headKDim, int headVDim, int convKernel, int convDim,
                     int pleHist, int pleConvDim) {
            this.recurrent = new float[layers][];
            this.conv = new float[layers][];
            this.pleConv = new float[layers][];
            this.indexer = new QsaIndexer.Cache[layers];
            for (int i = 0; i < layers; i++) {
                this.conv[i] = new float[(convKernel - 1) * convDim];
                if (pleHist > 0) {
                    this.pleConv[i] = new float[pleHist * pleConvDim];
                }
            }
        }

        void push(int tok) {
            prev2 = prev1;
            prev1 = tok;
            hasPrev2 = hasPrev1;
            hasPrev1 = true;
        }

        void reset() {
            for (int i = 0; i < recurrent.length; i++) {
                if (recurrent[i] != null) {
                    java.util.Arrays.fill(recurrent[i], 0f);
                }
                if (conv[i] != null) {
                    java.util.Arrays.fill(conv[i], 0f);
                }
                if (pleConv[i] != null) {
                    java.util.Arrays.fill(pleConv[i], 0f);
                }
                if (indexer[i] != null) {
                    indexer[i].reset();
                }
            }
            prev1 = -1;
            prev2 = -1;
            hasPrev1 = false;
            hasPrev2 = false;
        }
    }

    /** Reshapes a token embedding into the initial hc identical residual streams. */
    public float[] initResidual(float[] embedding) {
        float[] res = new float[hcDim];
        for (int s = 0; s < hc; s++) {
            System.arraycopy(embedding, 0, res, s * nEmb, nEmb);
        }
        return res;
    }

    /**
     * Executes one Qwen4 trunk delta layer on the wide hyper-connection residual
     * {@code res} ({@code [hc][nEmb]}, one token), updating {@code state}.
     * Returns the new {@code res}.
     */
    public float[] deltaLayer(float[] res, int il, State state) {
        String p = "blk." + il + ".";
        // --- attention hyper-connection mix ---
        float[] xn = res.clone();
        HyperConnection.groupedRmsNorm(xn, nEmb, hc, 1,
                weights.get(p + "hc_attn_norm.weight").data(), eps);
        Mix attn = hcMix(xn, p + "hc_attn_down_inject.weight", p + "hc_attn_up.weight");
        // --- gated delta net on the mixed [nEmb] stream ---
        float[] deltaOut = deltaNet(p, attn.mixed, state, il);
        // --- combine attention block output into the wide residual ---
        hcCombine(res, deltaOut, attn.inject);
        // --- FFN hyper-connection mix ---
        float[] xn2 = res.clone();
        HyperConnection.groupedRmsNorm(xn2, nEmb, hc, 1,
                weights.get(p + "hc_ffn_norm.weight").data(), eps);
        Mix ffn = hcMix(xn2, p + "hc_ffn_down_inject.weight", p + "hc_ffn_up.weight");
        float[] moeOut = moe(p, ffn.mixed);
        hcCombine(res, moeOut, ffn.inject);
        return res;
    }

    private static final class Mix {
        final float[] mixed;   // [nEmb]
        final float[] inject;  // [hc]

        Mix(float[] mixed, float[] inject) {
            this.mixed = mixed;
            this.inject = inject;
        }
    }

    /** hc mix: lo = silu(down(xn)/hc); gate = up(lo); mixed = mean_hc(xn * sigmoid(gate)). */
    private Mix hcMix(float[] xn, String downName, String upName) {
        float[] loInject = matmulQ(downName, xn, hcDim); // [hcLowRank + hc]
        float inv = 1.0f / hc;
        for (int i = 0; i < loInject.length; i++) {
            loInject[i] *= inv;
        }
        int hcLr = loInject.length - hc;
        float[] lo = new float[hcLr];
        float[] inject = new float[hc];
        for (int i = 0; i < hcLr; i++) {
            float v = loInject[i];
            lo[i] = HybridOps.silu(v);
        }
        System.arraycopy(loInject, hcLr, inject, 0, hc);
        float[] gate = matmulQ(upName, lo, hcLr); // [hcDim]
        float[] mixed = new float[nEmb];
        for (int n = 0; n < nEmb; n++) {
            double acc = 0.0;
            for (int s = 0; s < hc; s++) {
                int idx = s * nEmb + n;
                acc += xn[idx] * HybridOps.sigmoid(gate[idx]);
            }
            mixed[n] = (float) (acc * inv);
        }
        return new Mix(mixed, inject);
    }

    private void hcCombine(float[] res, float[] blockOut, float[] inject) {
        for (int s = 0; s < hc; s++) {
            float w = (float) (2.0 / (1.0 + Math.exp(-inject[s])));
            for (int n = 0; n < nEmb; n++) {
                res[s * nEmb + n] += blockOut[n] * w;
            }
        }
    }

    /** One-token gated delta net (combined qkvz / beta-alpha, sigmoid gated norm). */
    private float[] deltaNet(String p, float[] x, State state, int il) {
        int convDim = keyDim * 2 + valueDim;
        float[] qkvz = matmulQ(p + "attn_qkv_gate.weight", x, nEmb); // [convDim + valueDim]
        float[] ba = matmulQ(p + "ssm_beta_alpha.weight", x, nEmb);   // [2*numVHeads]
        float[] aLog = weights.get(p + "ssm_a").data();
        float[] dtBias = weights.get(p + "ssm_dt.bias").data();

        float[] g = new float[numVHeads];
        float[] beta = new float[numVHeads];
        for (int h = 0; h < numVHeads; h++) {
            // ssm_beta_alpha layout: beta rows then alpha rows
            float b = ba[h];
            float a = ba[numVHeads + h];
            double sp = HybridOps.softplus(a + dtBias[h]);
            g[h] = (float) (aLog[h] * sp);
            beta[h] = (float) HybridOps.sigmoid(b);
        }
        // conv over qkv part (the first convDim of qkvz)
        float[] qkv = new float[convDim];
        System.arraycopy(qkvz, 0, qkv, 0, convDim);
        float[] z = new float[valueDim];
        System.arraycopy(qkvz, convDim, z, 0, valueDim);
        float[] kernel = weights.get(p + "ssm_conv1d.weight").data();
        float[] convOut;
        if (hybridKernels != null) {
            convOut = hybridKernels.causalConv1dBatch(qkv, 1, convDim, kernel,
                    convKernel, state.conv[il], true);
        } else {
            cpuFallback("conv1d_causal_silu");
            convOut = HybridOps.causalDepthwiseConv1d(qkv, 1, convDim, kernel,
                    convKernel, state.conv[il], true);
        }

        float[] qExp = new float[numVHeads * headKDim];
        float[] kExp = new float[numVHeads * headKDim];
        float[] v = new float[valueDim];
        for (int hv = 0; hv < numVHeads; hv++) {
            int kh = hv % numKHeads; // tiled value-head order
            System.arraycopy(convOut, kh * headKDim, qExp, hv * headKDim, headKDim);
            System.arraycopy(convOut, keyDim + kh * headKDim, kExp, hv * headKDim, headKDim);
            System.arraycopy(convOut, 2 * keyDim + hv * headVDim, v, hv * headVDim, headVDim);
        }
        if (state.recurrent[il] == null) {
            state.recurrent[il] = new float[numVHeads * headKDim * headVDim];
        }
        float[] core;
        if (hybridKernels != null) {
            core = hybridKernels.deltaRuleBatch(qExp, kExp, v, g, beta, 1,
                    numVHeads, headKDim, headVDim, state.recurrent[il], true);
        } else {
            cpuFallback("gated_delta_rule");
            GatedDeltaNet.Result r = GatedDeltaNet.recurrent(qExp, kExp, v, g, beta, 1,
                    numVHeads, headKDim, headVDim, state.recurrent[il], true);
            state.recurrent[il] = r.finalState();
            core = r.out(); // [numVHeads][headVDim]
        }
        float[] ssmNorm = weights.get(p + "ssm_norm.weight").data();
        if (hybridKernels != null) {
            hybridKernels.gatedRmsNormSigmoid(core, z, ssmNorm, numVHeads, headVDim, eps);
        } else {
            cpuFallback("rmsnorm_gated_sigmoid");
            for (int hv = 0; hv < numVHeads; hv++) {
                int rowOff = hv * headVDim;
                HybridOps.rmsNorm(core, rowOff, headVDim, ssmNorm, 0, eps);
                for (int d = 0; d < headVDim; d++) {
                    // Qwen4 uses a sigmoid output gate (not silu)
                    core[rowOff + d] *= (float) HybridOps.sigmoid(z[hv * headVDim + d]);
                }
            }
        }
        return matmulQ(p + "ssm_out.weight", core, valueDim);
    }

    /** 256-expert top-8 MoE + gated shared expert, using packed expert slices. */
    private float[] moe(String p, float[] x) {
        if (nExpert <= 0) {
            // Dense SwiGLU FFN path (qwen4exp supports n_expert == 0).
            float[] sg = matmulQ(p + "ffn_gate.weight", x, nEmb);
            float[] su = matmulQ(p + "ffn_up.weight", x, nEmb);
            float[] h = new float[sg.length];
            HybridOps.swiGlu(sg, 0, su, 0, h, 0, h.length);
            return matmulQ(p + "ffn_down.weight", h, h.length);
        }
        float[] router = matmulQ(p + "ffn_gate_inp.weight", x, nEmb); // [nExpert]
        MoeRouting.Selection sel = MoeRouting.topKSoftmax(router, nExpertUsed, 1.0f);

        QuantizedWeight[] gates = MoeBlock.expertSlices(weights, p + "ffn_gate_exps.weight",
                sel.indices(), nExpFfn, nEmb);
        QuantizedWeight[] ups = MoeBlock.expertSlices(weights, p + "ffn_up_exps.weight",
                sel.indices(), nExpFfn, nEmb);
        QuantizedWeight[] downs = MoeBlock.expertSlices(weights, p + "ffn_down_exps.weight",
                sel.indices(), nEmb, nExpFfn);
        float[] routed = MoeBlock.routedExpertsQuantized(backend, x, nEmb, nExpFfn,
                gates, ups, downs, sel.indices(), sel.weights());
        // shared expert (gated)
        float[] sg = matmulQ(p + "ffn_gate_shexp.weight", x, nEmb);
        float[] su = matmulQ(p + "ffn_up_shexp.weight", x, nEmb);
        float[] h;
        if (hybridKernels != null) {
            h = hybridKernels.swiGlu(sg, su);
        } else {
            h = new float[nShexpFfn];
            cpuFallback("moe_swiglu");
            HybridOps.swiGlu(sg, 0, su, 0, h, 0, h.length);
        }
        float[] shared = new float[nEmb];
        gemvRows(weights.quantizedWeight(p + "ffn_down_shexp.weight"), h, shared);
        float gateLogit = dot(weights.get(p + "ffn_gate_inp_shexp.weight").data(), x, nEmb);
        float gate = (float) HybridOps.sigmoid(gateLogit);
        for (int i = 0; i < nEmb; i++) {
            routed[i] += shared[i] * gate;
        }
        return routed;
    }

    // ---- helpers ----

    private float[] matmulQ(String name, float[] x, int inDim) {
        return matmulWeight(FloatTensor.of(x, 1, inDim), name).data();
    }

    /**
     * Indexer projections are F16/BF16 or F32 in released Qwen4 GGUFs. BF16/F16
     * weights are dequantized once into the canonical F32 layout and executed
     * through the shared GPU-capable {@code backend.matmul}, avoiding the silent
     * CUDA-to-CPU fallback of {@code matmulQuantized} for non-Q4/Q6/Q8 types.
     */
    private float[] matmulIndexer(String name, float[] x, int inDim) {
        QuantizedWeight qw = weights.quantizedWeight(name);
        if (qw != null && qw.ggmlType() != GgufQuant.GGML_TYPE_F16
                && qw.ggmlType() != GgufQuant.GGML_TYPE_BF16) {
            return backend.matmulQuantized(FloatTensor.of(x, 1, inDim), qw).data();
        }
        FloatTensor w = weights.get(name);
        return backend.matmulStableWeight(FloatTensor.of(x, 1, inDim),
                FloatTensor.of(w.data(), w.shape()[0], w.shape()[1])).data();
    }

    private void gemvRows(QuantizedWeight w, float[] x, float[] out) {
        FloatTensor y = backend.matmulQuantized(FloatTensor.of(x, 1, w.cols()), w);
        System.arraycopy(y.data(), 0, out, 0, w.rows());
    }

    private static float dot(float[] a, float[] b, int n) {
        float acc = 0f;
        for (int i = 0; i < n; i++) {
            acc += a[i] * b[i];
        }
        return acc;
    }

    // ---- full forward (prefill + decode) ----

    public int trunkLayerCount() {
        return trunkLayers;
    }

    /** Runs the whole trunk for {@code ids} and returns the last token's logits. */
    public float[] forward(int[] ids, KVCache kv, State st) {
        executionLock.lock();
        try {
            return forwardLocked(ids, kv, st);
        } finally {
            executionLock.unlock();
        }
    }

    private float[] forwardLocked(int[] ids, KVCache kv, State st) {
        float[] logits = null;
        for (int idx = 0; idx < ids.length; idx++) {
            int tok = ids[idx];
            int pos = kv.size();
            float[] emb = new float[nEmb];
            embedTokenRow(tok, emb);
            float[] res = initResidual(emb);
            for (int il = 0; il < trunkLayers; il++) {
                if (isPle[il]) {
                    res = ple(res, il, st, tok);
                }
                res = trunkBlock(res, il, pos, kv, st);
            }
            st.push(tok);
            logits = outputHead(res);
        }
        return logits;
    }

    private float[] trunkBlock(float[] res, int il, int pos, KVCache kv, State st) {
        String p = "blk." + il + ".";
        float[] xn = res.clone();
        HyperConnection.groupedRmsNorm(xn, nEmb, hc, 1, weights.get(p + "hc_attn_norm.weight").data(), eps);
        Mix attn = hcMix(xn, p + "hc_attn_down_inject.weight", p + "hc_attn_up.weight");
        float[] cur = attentionLayer[il]
                ? attention(p, il, attn.mixed, pos, kv, st)
                : deltaNet(p, attn.mixed, st, il);
        hcCombine(res, cur, attn.inject);
        float[] xn2 = res.clone();
        HyperConnection.groupedRmsNorm(xn2, nEmb, hc, 1, weights.get(p + "hc_ffn_norm.weight").data(), eps);
        Mix ffn = hcMix(xn2, p + "hc_ffn_down_inject.weight", p + "hc_ffn_up.weight");
        float[] moeOut = moe(p, ffn.mixed);
        hcCombine(res, moeOut, ffn.inject);
        return res;
    }

    private boolean qsaActive(int il) {
        return attentionLayer[il] && qsaEnabled && il < compressRatio.length
                && compressRatio[il] > 0;
    }

    private QsaIndexer.Cache indexerCache(State st, int il) {
        QsaIndexer.Cache cache = st.indexer[il];
        if (cache == null) {
            int ratio = il < compressRatio.length ? compressRatio[il] : qsaKpool;
            cache = new QsaIndexer.Cache(indexerHeads, indexerDim, ratio, indexerTopK, eps,
                    ropeDim, ropeTheta);
            st.indexer[il] = cache;
        }
        return cache;
    }

    /** Gated GQA for one token; QSA sparse selection over k-pooled indexer blocks when configured. */
    private float[] attention(String p, int il, float[] x, int pos, KVCache kv, State st) {
        int[] selected = null;
        if (qsaActive(il)) {
            QsaIndexer.Cache cache = indexerCache(st, il);
            float[] rawKey = matmulIndexer(p + "indexer.k_proj.weight", x, nEmb);
            float[] rawQuery = matmulIndexer(p + "indexer.q_proj.weight", x, nEmb);
            float[] ikNorm = weights.get(p + "indexer.k_norm.weight").data();
            float[] iqNorm = weights.get(p + "indexer.q_norm.weight").data();
            cache.appendKey(rawKey, pos, ikNorm);
            selected = cache.selectCells(rawQuery, iqNorm, pos);
        }
        int qWidth = heads * headDim;
        float[] qg = matmulQ(p + "attn_q.weight", x, nEmb);   // [2*qWidth] per-head [q|gate]
        float[] k = matmulQ(p + "attn_k.weight", x, nEmb);    // [kvHeads*headDim]
        float[] v = matmulQ(p + "attn_v.weight", x, nEmb);
        float[] qNorm = weights.get(p + "attn_q_norm.weight").data();
        float[] kNorm = weights.get(p + "attn_k_norm.weight").data();
        float[] q = new float[qWidth];
        float[] gate = new float[qWidth];
        for (int h = 0; h < heads; h++) {
            System.arraycopy(qg, h * 2 * headDim, q, h * headDim, headDim);
            System.arraycopy(qg, h * 2 * headDim + headDim, gate, h * headDim, headDim);
            HybridOps.rmsNorm(q, h * headDim, headDim, qNorm, 0, eps);
        }
        for (int kh = 0; kh < kvHeads; kh++) {
            HybridOps.rmsNorm(k, kh * headDim, headDim, kNorm, 0, eps);
        }
        if (ropeDim > 0) {
            if (hybridKernels != null) {
                hybridKernels.partialRopeHalf(q, 1, heads, headDim, ropeDim, ropeTheta, pos);
                hybridKernels.partialRopeHalf(k, 1, kvHeads, headDim, ropeDim, ropeTheta, pos);
            } else {
                cpuFallback("partial_rope_half");
                HybridOps.partialRopeHalf(q, 1, heads, headDim, ropeDim, ropeTheta, pos);
                HybridOps.partialRopeHalf(k, 1, kvHeads, headDim, ropeDim, ropeTheta, pos);
            }
        }
        int kvLen = selected != null ? selected.length : pos + 1;
        if (kv.isDeviceLayer(il)) {
            if (selected != null && !kv.supportsIndexedDeviceAttention()) {
                throw new IllegalStateException("Qwen4 QSA layer " + il
                        + " requires indexed device KV attention, which the backend does not support");
            }
            kv.append(il, k, v, 1);
            float[] out = selected == null
                    ? kv.attentionDevice(il, q, 1, heads, kvHeads, headDim, pos + 1, pos, attentionScale)
                    : kv.attentionDeviceIndexed(il, q, selected, 1, heads, kvHeads, headDim,
                            selected.length, pos, attentionScale);
            if (hybridKernels != null) {
                hybridKernels.sigmoidMul(out, gate, qWidth);
            } else {
                for (int i = 0; i < qWidth; i++) {
                    out[i] *= (float) HybridOps.sigmoid(gate[i]);
                }
            }
            return matmulQ(p + "attn_output.weight", out, qWidth);
        }
        int group = heads / kvHeads;
        float[] pastK = kv.keyCache(il);
        float[] pastV = kv.valueCache(il);
        float[] keys = new float[heads * kvLen * headDim];
        float[] values = new float[heads * kvLen * headDim];
        for (int h = 0; h < heads; h++) {
            int kh = h / group;
            for (int c = 0; c < kvLen; c++) {
                int cell = selected != null ? selected[c] : c;
                int dst = (h * kvLen + c) * headDim;
                if (cell < pos) {
                    if (pastK == null) {
                        throw new IllegalStateException("Qwen4 KV cache missing past cells at layer "
                                + il + " position " + pos);
                    }
                    System.arraycopy(pastK, (cell * kvHeads + kh) * headDim, keys, dst, headDim);
                    System.arraycopy(pastV, (cell * kvHeads + kh) * headDim, values, dst, headDim);
                } else if (cell == pos) {
                    System.arraycopy(k, kh * headDim, keys, dst, headDim);
                    System.arraycopy(v, kh * headDim, values, dst, headDim);
                } else {
                    throw new IllegalStateException("Qwen4 attention selected future cell " + cell
                            + " at position " + pos);
                }
            }
        }
        float[] out;
        if (hybridKernels != null) {
            FloatTensor attn = backend().attention(
                    FloatTensor.of(q, heads, 1, headDim),
                    FloatTensor.of(keys, heads, kvLen, headDim),
                    FloatTensor.of(values, heads, kvLen, headDim),
                    attentionScale, pos);
            out = attn.data();
            hybridKernels.sigmoidMul(out, gate, qWidth);
        } else {
            cpuFallback("attention_core");
            out = new float[qWidth];
            float[] scores = new float[kvLen];
            for (int h = 0; h < heads; h++) {
                int qOff = h * headDim;
                int kOff = h * kvLen * headDim;
                float max = Float.NEGATIVE_INFINITY;
                for (int c = 0; c < kvLen; c++) {
                    float dot = 0f;
                    for (int d = 0; d < headDim; d++) {
                        dot += q[qOff + d] * keys[kOff + c * headDim + d];
                    }
                    dot *= attentionScale;
                    scores[c] = dot;
                    max = Math.max(max, dot);
                }
                float sum = 0f;
                for (int c = 0; c < kvLen; c++) {
                    scores[c] = (float) Math.exp(scores[c] - max);
                    sum += scores[c];
                }
                for (int c = 0; c < kvLen; c++) {
                    float pv = scores[c] / sum;
                    for (int d = 0; d < headDim; d++) {
                        out[qOff + d] += pv * values[kOff + c * headDim + d];
                    }
                }
            }
            for (int i = 0; i < qWidth; i++) {
                out[i] *= (float) HybridOps.sigmoid(gate[i]);
            }
        }
        kv.append(il, k, v, 1);
        return matmulQ(p + "attn_output.weight", out, qWidth);
    }

    /** Qwen4 PLE n-gram embedding (layer 1), added to the wide residual. */
    private float[] ple(float[] res, int il, State st, int tok) {
        String p = "blk." + il + ".";
        int eos = pleEos >= 0 ? pleEos : tok;
        int prev1 = st.hasPrev1 ? st.prev1 : eos;
        boolean cut1 = !st.hasPrev1 || st.prev1 == eos;
        int prev2 = (cut1 || !st.hasPrev2 || st.prev2 == eos) ? eos : st.prev2;

        int[] idx = new int[pleHeads];
        long mixed2 = ((long) tok * pleMult[0]) ^ ((long) prev1 * pleMult[1]);
        for (int g = 0; g < plePerGram; g++) {
            int h = g;
            idx[h] = (int) (Long.remainderUnsigned(mixed2, pleVocab[h]) + pleOffsets[h]);
        }
        long mixed3 = mixed2 ^ ((long) prev2 * pleMult[2]);
        for (int g = 0; g < plePerGram; g++) {
            int h = plePerGram + g;
            idx[h] = (int) (Long.remainderUnsigned(mixed3, pleVocab[h]) + pleOffsets[h]);
        }

        float[] emb = new float[pleHeads * pleHeadDim];
        float[] row = new float[pleHeadDim];
        for (int h = 0; h < pleHeads; h++) {
            weights.getRow("per_layer_token_embd.weight", idx[h], row);
            System.arraycopy(row, 0, emb, h * pleHeadDim, pleHeadDim);
        }
        float[] key = matmulQ(p + "ple_key.weight", emb, pleHeads * pleHeadDim);
        float[] value = matmulQ(p + "ple_value.weight", emb, pleHeads * pleHeadDim);
        HyperConnection.groupedRmsNorm(key, nEmb, hc, 1, weights.get(p + "ple_norm_key.weight").data(), eps);
        float[] query = res.clone();
        HyperConnection.groupedRmsNorm(query, nEmb, hc, 1, weights.get(p + "ple_norm_query.weight").data(), eps);

        double invSqrt = 1.0 / Math.sqrt(nEmb);
        float[] g = new float[hc];
        for (int s = 0; s < hc; s++) {
            double acc = 0.0;
            for (int n = 0; n < nEmb; n++) {
                acc += key[s * nEmb + n] * query[s * nEmb + n];
            }
            double v = acc * invSqrt;
            double mag = Math.sqrt(Math.max(Math.abs(v), 1e-6));
            double sign = v > 0.0 ? 1.0 : v < 0.0 ? -1.0 : 0.0;
            g[s] = (float) HybridOps.sigmoid(sign * mag);
        }
        float[] gated = new float[hcDim];
        for (int s = 0; s < hc; s++) {
            for (int n = 0; n < nEmb; n++) {
                gated[s * nEmb + n] = value[n] * g[s];
            }
        }
        float[] normalized = gated.clone();
        HyperConnection.groupedRmsNorm(normalized, nEmb, hc, 1,
                weights.get(p + "ple_norm_conv.weight").data(), eps);

        float[] w = weights.get(p + "ple_conv1d.weight").data();
        int hist = (pleKernel - 1) * pleNgram;
        float[] cs = st.pleConv[il];
        float[] convOut = new float[hcDim];
        for (int c = 0; c < hcDim; c++) {
            float acc = 0f;
            for (int kk = 0; kk < pleKernel; kk++) {
                int tOff = -(pleKernel - 1 - kk) * pleNgram;
                float xv = tOff == 0 ? normalized[c] : cs[(hist + tOff) * hcDim + c];
                acc += w[kk * hcDim + c] * xv;
            }
            convOut[c] = HybridOps.silu(acc);
        }
        System.arraycopy(cs, hcDim, cs, 0, (hist - 1) * hcDim);
        System.arraycopy(normalized, 0, cs, (hist - 1) * hcDim, hcDim);

        float[] out = new float[hcDim];
        for (int i = 0; i < hcDim; i++) {
            out[i] = res[i] + gated[i] + convOut[i];
        }
        return out;
    }

    /** Final hyper-connection "output norm" mix followed by the output projection. */
    private float[] outputHead(float[] res) {
        float[] xn = res.clone();
        HyperConnection.groupedRmsNorm(xn, nEmb, hc, 1, weights.get("output_hc_norm.weight").data(), eps);
        float[] loInject = matmulQ("output_hc_down.weight", xn, hcDim); // [hcLowRank]
        int hcLr = loInject.length;
        for (int i = 0; i < hcLr; i++) {
            float v = loInject[i] / hc;
            loInject[i] = HybridOps.silu(v);
        }
        float[] gate = matmulQ("output_hc_up.weight", loInject, hcLr); // [hcDim]
        float[] mixed = new float[nEmb];
        for (int n = 0; n < nEmb; n++) {
            double acc = 0.0;
            for (int s = 0; s < hc; s++) {
                int id = s * nEmb + n;
                acc += xn[id] * HybridOps.sigmoid(gate[id]);
            }
            mixed[n] = (float) (acc / hc);
        }
        if (config().embeddingTied() || !weights.hasTensor("output.weight")) {
            QuantizedWeight emb = weights.quantizedWeight("token_embd.weight");
            FloatTensor xt = FloatTensor.of(mixed, 1, nEmb);
            if (emb != null) {
                return backend.matmulQuantized(xt, emb).data();
            }
            FloatTensor e = weights.get("token_embd.weight"); // [vocab][nEmb]
            int vocab = (int) e.shape()[0];
            float[] data = e.data();
            float[] logits = new float[vocab];
            for (int v = 0; v < vocab; v++) {
                double acc = 0.0;
                int off = v * nEmb;
                for (int j = 0; j < nEmb; j++) {
                    acc += data[off + j] * mixed[j];
                }
                logits[v] = (float) acc;
            }
            return logits;
        }
        return matmulQ("output.weight", mixed, nEmb); // [vocab]
    }

    // ---- shared-runtime entry points ----

    @Override
    public float[] forward(int[] ids, KVCache kvCache) {
        State st;
        synchronized (sessions) {
            st = sessions.computeIfAbsent(kvCache, k -> newState());
        }
        executionLock.lock();
        try {
            if (kvCache.size() == 0) {
                // Device-resident recurrent/conv buffers must be dropped before
                // host arrays are zeroed; otherwise reuse of a cleared KV cache
                // would resume from the previous sequence's GPU state.
                releaseResidentState(st);
                st.reset();
            }
            return forwardLocked(ids, kvCache, st);
        } finally {
            executionLock.unlock();
        }
    }

    @Override
    public float[] forwardHidden(int[] ids, KVCache kvCache) {
        throw new UnsupportedOperationException("Qwen4 hidden-state extraction is not implemented: "
                + "the trunk carries hc parallel hyper-connection streams combined by the final "
                + "output mix, and the optional MTP draft block is not executed by this executor");
    }

    @Override
    public void releaseSession(KVCache kvCache) {
        if (kvCache == null) {
            return;
        }
        executionLock.lock();
        try {
            State removed;
            synchronized (sessions) {
                removed = sessions.remove(kvCache);
            }
            releaseResidentState(removed);
            kvCache.clear();
        } finally {
            executionLock.unlock();
        }
    }

    @Override
    public void releaseAllSessions() {
        executionLock.lock();
        try {
            java.util.List<State> removed;
            java.util.List<KVCache> caches;
            synchronized (sessions) {
                removed = new java.util.ArrayList<>(sessions.values());
                caches = new java.util.ArrayList<>(sessions.keySet());
                sessions.clear();
            }
            for (State st : removed) {
                releaseResidentState(st);
            }
            for (KVCache kv : caches) {
                kv.clear();
            }
        } finally {
            executionLock.unlock();
        }
    }

    private void releaseResidentState(State st) {
        if (st == null || hybridKernels == null) {
            return;
        }
        for (int i = 0; i < st.recurrent.length; i++) {
            if (st.recurrent[i] != null) {
                hybridKernels.releaseResidentBuffer(st.recurrent[i]);
            }
            if (st.conv[i] != null) {
                hybridKernels.releaseResidentBuffer(st.conv[i]);
            }
        }
    }

    private State newState() {
        int ssmConvDim = numKHeads * headKDim * 2 + valueDim;
        int pleHist = (pleKernel - 1) * pleNgram;
        return new State(trunkLayers, numVHeads, headKDim, headVDim, convKernel, ssmConvDim, pleHist, hcDim);
    }
}
