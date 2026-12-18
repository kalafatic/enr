package ai.enr.inference;

import ai.enr.compute.ComputeBackend;
import ai.enr.compute.MlaKernels;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.loader.api.Architecture;
import ai.enr.loader.api.TensorEntry;

import java.util.Collections;
import java.util.Map;
import java.util.WeakHashMap;

/**
 * Native DeepSeek V2 / V2-Lite / V3 / V3.1 / R1 ({@code deepseek2}) executor:
 * a decoder stack of Multi-head Latent Attention (MLA) layers with a leading run
 * of dense SwiGLU blocks followed by routed MoE (with optional shared experts and
 * group-limited routing).
 *
 * <p>Reuses the shared engine infrastructure: {@link MlaAttention} for the
 * latent-KV absorption attention, {@link MoeRouting} for expert selection,
 * {@link MoeBlock} for the routed/shared expert FFNs, {@link RopeFrequencies} +
 * {@link HybridOps} for the decoupled RoPE, {@link ModelWeights} for packed
 * quantized weights, and the {@link Transformer} base class for the runtime,
 * generation and lifecycle contracts. It does not own a second engine.</p>
 *
 * <p>The MLA KV cache stores only the compressed latent {@code kv_c}
 * ({@code kv_lora_rank}) plus the shared decoupled RoPE key {@code k_pe}
 * ({@code qk_rope_head_dim}) per layer and token; full per-head K/V is never
 * materialized. The cache lives in a per-session {@link State} keyed by the
 * session's {@link KVCache} identity, and the authoritative sequence position is
 * {@link KVCache#size()} (advanced by a one-token sentinel append), so the shared
 * session lifecycle (create / reset) works unchanged.</p>
 */
public final class DeepSeekTransformer extends Transformer {

    private final Architecture arch;
    private final ModelWeights weights;
    private final ComputeBackend backend;

    private final int nEmb;
    private final int nHead;
    private final int keyMla;
    private final int vHeadDim;
    private final int ropeDim;
    private final int nopeDim;
    private final int kvLora;
    private final int qLora;
    private final float eps;

    private final int trunkLayers;
    private final int denseLead;
    private final int nExpert;
    private final int nExpertUsed;
    private final int nExpertFfn;
    private final int nShared;
    private final int nGroup;
    private final int nGroupUsed;
    private final float expertScale;
    private final boolean expertNorm;

    private final float kqScale;
    private final float attnTempScale;
    private final int attnTempLength;
    private final float[] ropeInvFreq;

    private final boolean useQLora;
    private final boolean quantizedExperts;
    /** MLA per-head projections are model constants; materialize once per layer/name. */
    private final Map<String, float[]> headProjectionCache = new java.util.concurrent.ConcurrentHashMap<>();
    private final MlaKernels mlaKernels;
    private final java.util.Map<String, java.util.concurrent.atomic.AtomicLong> cpuFallbacks =
            new java.util.concurrent.ConcurrentHashMap<>();

    /** Per-session latent MLA cache, weakly keyed so released sessions are reclaimed. */
    private final Map<KVCache, State> sessions =
            Collections.synchronizedMap(new WeakHashMap<>());
    private final java.util.concurrent.locks.ReentrantLock executionLock =
            new java.util.concurrent.locks.ReentrantLock();

    public DeepSeekTransformer(Architecture arch, TransformerConfig config,
                               ModelWeights weights, ComputeBackend backend) {
        super(config, weights, backend);
        this.arch = arch;
        this.weights = weights;
        this.backend = backend;
        this.mlaKernels = (backend instanceof MlaKernels mk && mk.mlaCudaAvailable()) ? mk : null;

        this.nEmb = arch.dModel();
        this.nHead = arch.numHeads();
        this.keyMla = arch.keyLength();
        this.ropeDim = arch.ropeDim();
        this.nopeDim = keyMla - ropeDim;
        this.vHeadDim = arch.valueLength();
        this.kvLora = arch.kvLoraRank();
        this.qLora = arch.qLoraRank();
        this.eps = arch.normEps();
        if (kvLora <= 0 || nopeDim <= 0 || ropeDim <= 0 || vHeadDim <= 0) {
            throw new IllegalStateException("DeepSeek MLA metadata incomplete: kv_lora_rank="
                    + kvLora + " key_length_mla=" + keyMla + " rope_dim=" + ropeDim
                    + " value_length_mla=" + vHeadDim);
        }

        this.trunkLayers = config.numBlocks();
        this.denseLead = Math.max(0, arch.leadingDenseBlockCount());
        this.nExpert = arch.expertCount();
        this.nExpertUsed = arch.expertUsedCount();
        this.nExpertFfn = arch.expertFfnLength();
        this.nShared = Math.max(1, arch.expertSharedCount());
        this.nGroup = arch.expertGroupCount();
        this.nGroupUsed = arch.expertGroupUsedCount();
        this.expertScale = arch.expertWeightsScale();
        this.expertNorm = arch.expertWeightsNorm();

        this.useQLora = qLora > 0 && weights.hasTensor("blk.0.attn_q_a.weight");
        this.quantizedExperts = nExpert > 0
                && weights.supportsQuantizedSlices("blk." + denseLead + ".ffn_gate_exps.weight");

        float factor = arch.ropeFreqScale() > 0f ? 1.0f / arch.ropeFreqScale() : 1.0f;
        boolean yarn = "yarn".equalsIgnoreCase(arch.ropeScalingType()) && factor > 1.0f;
        float logFactor = (float) Math.log(factor);
        float logMul = arch.ropeYarnLogMul() / 0.1f;
        float attnFactorOrg;
        if (yarn && arch.ropeYarnExtFactor() != 0f && logMul != 0f && logMul != 1f) {
            attnFactorOrg = 1.0f;
        } else {
            attnFactorOrg = 1.0f + 0.1f * logFactor;
        }
        float mscale = attnFactorOrg * (1.0f + 0.1f * logMul * logFactor);
        this.kqScale = mscale * mscale / (float) Math.sqrt(keyMla);
        this.attnTempScale = arch.attentionTempScale();
        this.attnTempLength = arch.attentionTempLength();

        float theta = arch.ropeTheta();
        if (yarn) {
            float extFactor = arch.ropeYarnExtFactor() > 0f ? arch.ropeYarnExtFactor() : 1.0f;
            this.ropeInvFreq = RopeFrequencies.yarn(ropeDim, theta, factor, extFactor,
                    arch.maxSeqLen(), arch.ropeYarnBetaFast(), arch.ropeYarnBetaSlow());
        } else if (factor > 1.0f) {
            this.ropeInvFreq = RopeFrequencies.linear(ropeDim, theta, factor);
        } else {
            this.ropeInvFreq = RopeFrequencies.standard(ropeDim, theta);
        }
    }

    public int trunkLayerCount() {
        return trunkLayers;
    }

    public float attentionScoreScale() {
        return kqScale;
    }

    /** Per-session MLA latent cache. */
    public static final class State {
        float[][] kvC;
        float[][] kPe;
        int capacity;

        State(int layers) {
            this.kvC = new float[layers][];
            this.kPe = new float[layers][];
            this.capacity = 0;
        }

        void ensureCapacity(int layers, int kvLora, int ropeDim, int needed) {
            if (needed <= capacity) {
                return;
            }
            int next = Math.max(256, capacity);
            while (next < needed) {
                next <<= 1;
            }
            try {
                for (int i = 0; i < layers; i++) {
                    float[] oldC = kvC[i];
                    float[] nc = new float[next * kvLora];
                    if (oldC != null) {
                        System.arraycopy(oldC, 0, nc, 0, Math.min(oldC.length, nc.length));
                    }
                    kvC[i] = nc;
                    float[] oldP = kPe[i];
                    float[] np = new float[next * ropeDim];
                    if (oldP != null) {
                        System.arraycopy(oldP, 0, np, 0, Math.min(oldP.length, np.length));
                    }
                    kPe[i] = np;
                }
            } catch (OutOfMemoryError e) {
                throw new IllegalStateException("DeepSeek latent KV growth to " + next
                        + " tokens failed (out of memory)", e);
            }
            capacity = next;
        }

        void clear() {
            for (int i = 0; i < kvC.length; i++) {
                if (kvC[i] != null) {
                    java.util.Arrays.fill(kvC[i], 0f);
                }
                if (kPe[i] != null) {
                    java.util.Arrays.fill(kPe[i], 0f);
                }
            }
        }

        public long allocatedBytes() {
            long total = 0;
            for (float[] a : kvC) {
                total += a == null ? 0 : (long) a.length * 4L;
            }
            for (float[] a : kPe) {
                total += a == null ? 0 : (long) a.length * 4L;
            }
            return total;
        }
    }

    /** Latent-cache bytes for a session (0 when unknown); used for diagnostics. */
    public long latentCacheBytes(KVCache kv) {
        State st;
        synchronized (sessions) {
            st = sessions.get(kv);
        }
        return st == null ? 0 : st.allocatedBytes();
    }

    @Override
    public float[] forward(int[] ids, KVCache kvCache) {
        executionLock.lock();
        try {
            return forwardLocked(ids, kvCache);
        } finally {
            executionLock.unlock();
        }
    }

    private float[] forwardLocked(int[] ids, KVCache kvCache) {
        State st;
        synchronized (sessions) {
            st = sessions.get(kvCache);
            if (st == null) {
                st = new State(trunkLayers);
                sessions.put(kvCache, st);
            }
        }
        // A cleared KV cache marks a new sequence (session reset): drop stale latent state.
        if (kvCache.size() == 0 && st.capacity > 0) {
            st.clear();
        }
        return forward(ids, kvCache, st);
    }

    private float[] forward(int[] ids, KVCache kv, State st) {
        float[] logits = null;
        for (int tok : ids) {
            int pos = kv.size();
            st.ensureCapacity(trunkLayers, kvLora, ropeDim, pos + 1);

            float[] x = new float[nEmb];
            embedRow(tok, x);

            for (int il = 0; il < trunkLayers; il++) {
                x = layer(il, x, pos, st);
            }
            // Advance the shared session position (one sentinel token per layer count).
            kv.append(trunkLayers - 1, new float[sentinelSize()], new float[sentinelSize()], 1);
            logits = outputHead(x);
        }
        return logits;
    }

    private int sentinelSize() {
        return config().numKvHeads() * config().headDim();
    }

    private float[] layer(int il, float[] x, int pos, State st) {
        String p = "blk." + il + ".";
        float[] xn = x.clone();
        HybridOps.rmsNorm(xn, 0, nEmb, weights.get(p + "attn_norm.weight").data(), 0, eps);

        float[] attn = attention(p, il, xn, pos, st);
        float[] ffnIn = new float[nEmb];
        for (int i = 0; i < nEmb; i++) {
            ffnIn[i] = x[i] + attn[i];
        }

        float[] xn2 = ffnIn.clone();
        HybridOps.rmsNorm(xn2, 0, nEmb, weights.get(p + "ffn_norm.weight").data(), 0, eps);
        float[] ffn = (il < denseLead || nExpert == 0) ? denseFfn(p, xn2) : moeFfn(p, xn2);

        float[] out = new float[nEmb];
        for (int i = 0; i < nEmb; i++) {
            out[i] = ffnIn[i] + ffn[i];
        }
        return out;
    }

    /** MLA forward for one token. */
    private float[] attention(String p, int il, float[] x, int pos, State st) {
        float[] q;
        if (useQLora) {
            float[] qa = linear(p + "attn_q_a.weight", x, nEmb); // [qLora]
            HybridOps.rmsNorm(qa, 0, qLora, weights.get(p + "attn_q_a_norm.weight").data(), 0, eps);
            q = linear(p + "attn_q_b.weight", qa, qLora);        // [nHead*keyMla]
        } else {
            q = linear(p + "attn_q.weight", x, nEmb);            // [nHead*keyMla]
        }

        float[] kvCp = linear(p + "attn_kv_a_mqa.weight", x, nEmb); // [kvLora + rope]
        float[] kvC = new float[kvLora];
        float[] kPe = new float[ropeDim];
        System.arraycopy(kvCp, 0, kvC, 0, kvLora);
        System.arraycopy(kvCp, kvLora, kPe, 0, ropeDim);
        HybridOps.partialRopeHalfFreqs(kPe, 1, 1, ropeDim, ropeDim, ropeInvFreq, pos);
        HybridOps.rmsNorm(kvC, 0, kvLora, weights.get(p + "attn_kv_a_norm.weight").data(), 0, eps);

        float[] qNope = new float[nHead * nopeDim];
        float[] qPe = new float[nHead * ropeDim];
        for (int h = 0; h < nHead; h++) {
            System.arraycopy(q, h * keyMla, qNope, h * nopeDim, nopeDim);
            System.arraycopy(q, h * keyMla + nopeDim, qPe, h * ropeDim, ropeDim);
        }
        HybridOps.partialRopeHalfFreqs(qPe, 1, nHead, ropeDim, ropeDim, ropeInvFreq, pos);

        int seq = pos + 1;
        float[] kvCSeq = new float[seq * kvLora];
        float[] kPeSeq = new float[seq * ropeDim];
        float[] pastC = st.kvC[il];
        float[] pastP = st.kPe[il];
        if (pos > 0) {
            System.arraycopy(pastC, 0, kvCSeq, 0, pos * kvLora);
            System.arraycopy(pastP, 0, kPeSeq, 0, pos * ropeDim);
        }
        System.arraycopy(kvC, 0, kvCSeq, pos * kvLora, kvLora);
        System.arraycopy(kPe, 0, kPeSeq, pos * ropeDim, ropeDim);
        System.arraycopy(kvC, 0, pastC, pos * kvLora, kvLora);
        System.arraycopy(kPe, 0, pastP, pos * ropeDim, ropeDim);

        float[] wkB;
        float[] wvB;
        if (weights.hasTensor(p + "attn_kv_b.weight") && !weights.hasTensor(p + "attn_k_b.weight")) {
            // Legacy DeepSeek V2 GGUF: the per-head K_nope and V up-projections are
            // folded into one combined attn_kv_b [kvLora -> nHead*(nopeDim+vDim)].
            LegacyKvB combined = layerHeadsLegacy(p + "attn_kv_b.weight", nopeDim, vHeadDim, kvLora);
            wkB = combined.wkB();
            wvB = combined.wvB();
        } else {
            wkB = layerHeads(p + "attn_k_b.weight", nopeDim, kvLora);
            wvB = layerHeads(p + "attn_v_b.weight", kvLora, vHeadDim);
        }

        float scale = kqScale;
        if (attnTempScale != 0f && attnTempLength > 0) {
            scale *= 1.0f + attnTempScale
                    * (float) Math.log1p(Math.floor((double) pos / attnTempLength));
        }
        float[] core;
        if (mlaKernels != null) {
            core = mlaKernels.mlaDecode(qNope, qPe, kvCSeq, kPeSeq, wkB, wvB,
                    nHead, nopeDim, ropeDim, kvLora, vHeadDim, seq, scale);
        } else {
            cpuFallbacks.computeIfAbsent("mla_decode",
                    k -> new java.util.concurrent.atomic.AtomicLong()).incrementAndGet();
            core = MlaAttention.decode(qNope, qPe, kvCSeq, kPeSeq, wkB, wvB,
                    nHead, nopeDim, ropeDim, kvLora, vHeadDim, seq, scale);
        }

        return linear(p + "attn_output.weight", core, nHead * vHeadDim);
    }

    private float[] denseFfn(String p, float[] x) {
        int ff = arch.dff();
        float[] g = linear(p + "ffn_gate.weight", x, nEmb);
        float[] u = linear(p + "ffn_up.weight", x, nEmb);
        float[] h = new float[g.length];
        HybridOps.swiGlu(g, 0, u, 0, h, 0, h.length);
        return linear(p + "ffn_down.weight", h, ff);
    }

    private float[] moeFfn(String p, float[] x) {
        float[] logits = linear(p + "ffn_gate_inp.weight", x, nEmb); // [nExpert]
        float[] bias = null;
        FloatTensor biasTensor = weights.getOptional(p + "ffn_exp_probs_b.bias");
        if (biasTensor != null) {
            bias = biasTensor.data();
        }
        MoeRouting.Selection sel = MoeRouting.route(logits, bias, nExpertUsed,
                nGroup, nGroupUsed, expertNorm, expertScale);

        float[] routed;
        if (quantizedExperts) {
            int k = sel.indices().length;
            QuantizedWeight[] gate = new QuantizedWeight[k];
            QuantizedWeight[] up = new QuantizedWeight[k];
            QuantizedWeight[] down = new QuantizedWeight[k];
            for (int s = 0; s < k; s++) {
                int e = sel.indices()[s];
                int guOff = e * nExpertFfn * nEmb;
                gate[s] = weights.expertQuantized(p + "ffn_gate_exps.weight", guOff, nExpertFfn, nEmb);
                up[s] = weights.expertQuantized(p + "ffn_up_exps.weight", guOff, nExpertFfn, nEmb);
                down[s] = weights.expertQuantized(p + "ffn_down_exps.weight",
                        e * nEmb * nExpertFfn, nEmb, nExpertFfn);
            }
            routed = MoeBlock.routedExpertsQuantized(backend, x, nEmb, nExpertFfn, gate, up, down,
                    sel.indices(), sel.weights());
        } else {
            float[] gateExps = weights.get(p + "ffn_gate_exps.weight").data();
            float[] upExps = weights.get(p + "ffn_up_exps.weight").data();
            float[] downExps = weights.get(p + "ffn_down_exps.weight").data();
            routed = MoeBlock.routedExperts(x, nEmb, nExpertFfn, upExps, gateExps, downExps,
                    sel.indices(), sel.weights());
        }

        int width = nExpertFfn * nShared;
        float[] out = new float[nEmb];
        System.arraycopy(routed, 0, out, 0, nEmb);
        if (weights.hasTensor(p + "ffn_gate_shexp.weight")) {
            float[] sg = linear(p + "ffn_gate_shexp.weight", x, nEmb);
            float[] su = linear(p + "ffn_up_shexp.weight", x, nEmb);
            float[] sh = new float[sg.length];
            HybridOps.swiGlu(sg, 0, su, 0, sh, 0, sh.length);
            float[] shared = linear(p + "ffn_down_shexp.weight", sh, width);
            for (int i = 0; i < nEmb; i++) {
                out[i] += shared[i];
            }
        }
        return out;
    }

    private float[] outputHead(float[] x) {
        float[] xn = x.clone();
        HybridOps.rmsNorm(xn, 0, nEmb, weights.get("output_norm.weight").data(), 0, eps);
        if (config().embeddingTied() || !weights.hasTensor("output.weight")) {
            QuantizedWeight emb = weights.quantizedWeight("token_embd.weight");
            if (emb != null) {
                return backend.matmulQuantized(FloatTensor.of(xn, 1, nEmb), emb).data();
            }
            FloatTensor t = weights.get("token_embd.weight"); // [vocab][nEmb]
            int vocab = (int) t.shape()[0];
            float[] embData = t.data();
            float[] logits = new float[vocab];
            for (int v = 0; v < vocab; v++) {
                double acc = 0.0;
                int off = v * nEmb;
                for (int i = 0; i < nEmb; i++) {
                    acc += embData[off + i] * xn[i];
                }
                logits[v] = (float) acc;
            }
            return logits;
        }
        return linear("output.weight", xn, nEmb);
    }

    private void embedRow(int tok, float[] dst) {
        QuantizedWeight emb = weights.quantizedWeight("token_embd.weight");
        if (emb != null) {
            int id = tok >= 0 && tok < emb.rows() ? tok : 1;
            emb.getRow(id, dst);
            return;
        }
        FloatTensor t = weights.get("token_embd.weight"); // [vocab][nEmb]
        int vocab = (int) t.shape()[0];
        int id = tok >= 0 && tok < vocab ? tok : 1;
        System.arraycopy(t.data(), id * nEmb, dst, 0, nEmb);
    }

    /** {@code y = W x} for a 2-D weight, dispatching to the quantized path when packed. */
    private float[] linear(String name, float[] x, int inDim) {
        QuantizedWeight qw = weights.quantizedWeight(name);
        FloatTensor xt = FloatTensor.of(x, 1, inDim);
        if (qw != null) {
            return backend.matmulQuantized(xt, qw).data();
        }
        FloatTensor w = weights.get(name);
        return backend.matmul(xt, FloatTensor.of(w.data(), w.shape()[0], w.shape()[1])).data();
    }

    /**
     * Materializes a per-head MLA projection ({@code [heads][dims0][dims1]}) from a
     * GGUF 3-D tensor whose contiguous per-head block is {@code [dims1][dims0]}
     * (ne0 fastest). Packed quantized experts are read slice by slice.
     */
    private float[] layerHeads(String name, int dims0, int dims1) {
        float[] cached = headProjectionCache.get(name);
        if (cached != null) {
            return cached;
        }
        float[] computed = layerHeadsUncached(name, dims0, dims1);
        float[] raced = headProjectionCache.putIfAbsent(name, computed);
        return raced != null ? raced : computed;
    }

    /** Combined per-head K_nope + V projections from the legacy {@code attn_kv_b} tensor. */
    private record LegacyKvB(float[] wkB, float[] wvB) {
    }

    private final java.util.Map<String, LegacyKvB> legacyKvCache = new java.util.concurrent.ConcurrentHashMap<>();

    private LegacyKvB layerHeadsLegacy(String name, int nopeDim, int vDim, int kvLora) {
        LegacyKvB cached = legacyKvCache.get(name);
        if (cached != null) {
            return cached;
        }
        LegacyKvB computed = layerHeadsLegacyUncached(name, nopeDim, vDim, kvLora);
        LegacyKvB raced = legacyKvCache.putIfAbsent(name, computed);
        return raced != null ? raced : computed;
    }

    private LegacyKvB layerHeadsLegacyUncached(String name, int nopeDim, int vDim, int kvLora) {
        TensorEntry entry = weights.model().tensor(name).orElseThrow(
                () -> new IllegalStateException("Missing tensor: " + name));
        float[] src = entry.quantizedWeight() != null
                ? entry.quantizedWeight().dequantize()
                : entry.loadFloats();
        // attn_kv_b is 2-D: out rows = nHead*(nopeDim+vDim), in cols = kvLora
        // (ne0 fastest = kvLora), per-head block [k_nope(0..nopeDim) | v(nopeDim..)].
        int headBlock = nopeDim + vDim;
        int in = kvLora;
        float[] wkB = new float[nHead * nopeDim * kvLora]; // [h][nopeDim][kvLora]
        float[] wvB = new float[nHead * kvLora * vDim];    // [h][kvLora][vDim]
        for (int h = 0; h < nHead; h++) {
            int block = h * headBlock;
            for (int i = 0; i < nopeDim; i++) {
                int row = (block + i) * in;
                int dstBase = (h * nopeDim + i) * kvLora;
                for (int j = 0; j < kvLora; j++) {
                    wkB[dstBase + j] = src[row + j];
                }
            }
            for (int v = 0; v < vDim; v++) {
                int row = (block + nopeDim + v) * in;
                for (int j = 0; j < kvLora; j++) {
                    wvB[(h * kvLora + j) * vDim + v] = src[row + j];
                }
            }
        }
        return new LegacyKvB(wkB, wvB);
    }

    private float[] layerHeadsUncached(String name, int dims0, int dims1) {
        TensorEntry entry = weights.model().tensor(name).orElseThrow(
                () -> new IllegalStateException("Missing tensor: " + name));
        int heads = nHead;
        long perHead = (long) dims0 * dims1;
        float[] src;
        QuantizedWeight whole = entry.quantizedWeight();
        if (whole != null) {
            src = whole.dequantize();
        } else if (entry.quantizedWeightSlice(0, dims1, dims0) != null) {
            if (perHead * heads > Integer.MAX_VALUE) {
                throw new IllegalStateException("MLA projection too large to materialize: " + name);
            }
            src = new float[(int) (perHead * heads)];
            for (int h = 0; h < heads; h++) {
                QuantizedWeight slice = entry.quantizedWeightSlice(h * (int) perHead, dims1, dims0);
                float[] block = slice.dequantize();
                System.arraycopy(block, 0, src, h * (int) perHead, (int) perHead);
            }
        } else {
            src = entry.loadFloats();
        }
        float[] out = new float[src.length];
        int block = (int) perHead;
        for (int h = 0; h < heads; h++) {
            int base = h * block;
            for (int i = 0; i < dims0; i++) {
                for (int j = 0; j < dims1; j++) {
                    out[base + i * dims1 + j] = src[base + j * dims0 + i];
                }
            }
        }
        return out;
    }

    @Override
    public float[] forwardHidden(int[] ids, KVCache kvCache) {
        throw new UnsupportedOperationException(
                "DeepSeek hidden-state extraction is not implemented");
    }

    /** Diagnostics: CPU-fallback operation counters (e.g. mla_decode on non-CUDA). */
    public Map<String, Long> cpuFallbackCounts() {
        Map<String, Long> out = new java.util.TreeMap<>();
        for (Map.Entry<String, java.util.concurrent.atomic.AtomicLong> e : cpuFallbacks.entrySet()) {
            out.put(e.getKey(), e.getValue().get());
        }
        return out;
    }

    @Override
    public void releaseSession(KVCache kvCache) {
        if (kvCache != null) {
            synchronized (sessions) {
                sessions.remove(kvCache);
            }
        }
    }

    @Override
    public void releaseAllSessions() {
        synchronized (sessions) {
            sessions.clear();
        }
        headProjectionCache.clear();
    }
}
