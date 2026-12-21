package ai.enr.loader.api;

import java.util.LinkedHashMap;
import java.util.Map;

public final class Architecture {

    private String family = "evo_llm";
    private int vocabSize;
    private int dModel;
    private int numHeads;
    private int numKvHeads;
    private int numBlocks;
    private int dff;
    private int maxSeqLen;
    private String normType = "rms_norm";
    private float normEps = 1e-5f;
    private String activationType = "swiglu";
    private String positionalEncoding = "sinusoidal";
    private float ropeTheta = 10000.0f;
    private int ropeDim;
    private boolean embeddingTied;
    private float ropeFreqScale = 1.0f;

    // ---- Hybrid (Qwen3.5 / Qwen4) metadata ----
    /** Per-head attention key/value dimension (0 = derive from dModel/numHeads). */
    private int keyLength;
    private int valueLength;
    /** 1 => every layer is full attention; N => one full-attention layer every N. */
    private int fullAttentionInterval;
    private int ssmConvKernel;
    private int ssmStateSize;
    private int ssmGroupCount;
    private int ssmInnerSize;
    private int ssmTimeStepRank;
    private int[] ropeSections = new int[0];
    private boolean[] recurrentLayers = new boolean[0];

    // ---- Qwen4 (qwen4exp) metadata ----
    private int expertCount;
    private int expertUsedCount;
    private int expertFfnLength;
    private int expertSharedFfnLength;
    private int hcCount;
    private int hcLowRank;
    private int indexerHeadCount;
    private int indexerKeyLength;
    private int indexerTopK;
    private int nextnPredictLayers;
    private int embeddingLengthPerLayerInput;
    private int pleNgramSize;
    private int pleHeadsPerNgram;
    private int pleConvKernel;
    private int[] pleLayers = new int[0];
    private int[] pleHeadOffsets = new int[0];
    private int[] pleHeadVocabSizes = new int[0];
    private long[] pleLayerMultipliers = new long[0];
    private int pleEosTokenId = -1;
    private int[] compressRatios = new int[0];
    // DeepSeek V2/V3/R1 (deepseek2) metadata
    private int qLoraRank;
    private int kvLoraRank;
    private int vHeadDim;
    private int leadingDenseBlockCount;
    private int expertSharedCount;
    private int expertGroupCount;
    private int expertGroupUsedCount;
    private float expertWeightsScale;
    private boolean expertWeightsNorm;
    private String ropeScalingType = "";
    private float ropeYarnLogMul;
    private float ropeYarnExtFactor;
    private float ropeYarnBetaFast;
    private float ropeYarnBetaSlow;
    private float attentionTempScale;
    private int attentionTempLength;

    // ---- Dense / hybrid family metadata ----
    private float attentionValueScale = 1.0f;
    private float attentionLogitSoftcap;
    private float finalLogitSoftcap;
    private int slidingWindow;
    private int slidingWindowPattern;
    private boolean[] slidingWindowLayers = new boolean[0];
    private float slidingWindowRopeTheta;
    private int moeLatentSize;
    private int expertGatingFunc = -1; // raw GGUF enum: 0 softmax, 1 sigmoid, 2 sqrt-softplus
    private int[] headCountLayers = new int[0];
    private int[] headCountKvLayers = new int[0];
    private int[] feedForwardLayers = new int[0];

    public String family() {
        return family;
    }

    public Architecture family(String family) {
        this.family = family;
        return this;
    }

    public int vocabSize() {
        return vocabSize;
    }

    public Architecture vocabSize(int vocabSize) {
        this.vocabSize = vocabSize;
        return this;
    }

    public int dModel() {
        return dModel;
    }

    public Architecture dModel(int dModel) {
        this.dModel = dModel;
        return this;
    }

    public int numHeads() {
        return numHeads;
    }

    public Architecture numHeads(int numHeads) {
        this.numHeads = numHeads;
        return this;
    }

    public int numKvHeads() {
        return numKvHeads > 0 ? numKvHeads : numHeads;
    }

    public Architecture numKvHeads(int numKvHeads) {
        this.numKvHeads = numKvHeads;
        return this;
    }

    public int numBlocks() {
        return numBlocks;
    }

    public Architecture numBlocks(int numBlocks) {
        this.numBlocks = numBlocks;
        return this;
    }

    public int dff() {
        return dff;
    }

    public Architecture dff(int dff) {
        this.dff = dff;
        return this;
    }

    public int maxSeqLen() {
        return maxSeqLen;
    }

    public Architecture maxSeqLen(int maxSeqLen) {
        this.maxSeqLen = maxSeqLen;
        return this;
    }

    public String normType() {
        return normType;
    }

    public Architecture normType(String normType) {
        this.normType = normType;
        return this;
    }

    public float normEps() {
        return normEps;
    }

    public Architecture normEps(float normEps) {
        this.normEps = normEps;
        return this;
    }

    public String activationType() {
        return activationType;
    }

    public Architecture activationType(String activationType) {
        this.activationType = activationType;
        return this;
    }

    public String positionalEncoding() {
        return positionalEncoding;
    }

    public Architecture positionalEncoding(String positionalEncoding) {
        this.positionalEncoding = positionalEncoding;
        return this;
    }

    public float ropeTheta() {
        return ropeTheta;
    }

    public Architecture ropeTheta(float ropeTheta) {
        this.ropeTheta = ropeTheta;
        return this;
    }

    public int ropeDim() {
        // llama.cpp defaults n_rot_full to n_embd_head_k_full (key length), not
        // the residual-derived head dimension (dModel/numHeads). They differ for
        // architectures such as Qwen3-0.6B and Gemma3-270M where key_length is
        // explicitly larger than dModel/numHeads.
        return ropeDim > 0 ? ropeDim : keyLength();
    }

    public Architecture ropeDim(int ropeDim) {
        this.ropeDim = ropeDim;
        return this;
    }

    public boolean embeddingTied() {
        return embeddingTied;
    }

    public Architecture embeddingTied(boolean embeddingTied) {
        this.embeddingTied = embeddingTied;
        return this;
    }

    /** RoPE frequency scale (1/factor for linear rope scaling); 1.0 when unscaled. */
    public float ropeFreqScale() {
        return ropeFreqScale;
    }

    public Architecture ropeFreqScale(float ropeFreqScale) {
        this.ropeFreqScale = ropeFreqScale;
        return this;
    }

    /**
     * Attention head dimension ({@code attention.key_length} when present).
     * Differs from {@code dModel/numHeads} for architectures whose attention
     * width is not tied to the residual width (e.g. Qwen4).
     */
    public int keyLength() {
        return keyLength > 0 ? keyLength : headDim();
    }

    public Architecture keyLength(int keyLength) {
        this.keyLength = keyLength;
        return this;
    }

    public int valueLength() {
        return valueLength > 0 ? valueLength : keyLength();
    }

    public Architecture valueLength(int valueLength) {
        this.valueLength = valueLength;
        return this;
    }

    /** One full-attention layer every {@code fullAttentionInterval} layers (0 = not hybrid). */
    public int fullAttentionInterval() {
        return fullAttentionInterval;
    }

    public Architecture fullAttentionInterval(int fullAttentionInterval) {
        this.fullAttentionInterval = fullAttentionInterval;
        return this;
    }

    public int ssmConvKernel() {
        return ssmConvKernel;
    }

    public Architecture ssmConvKernel(int ssmConvKernel) {
        this.ssmConvKernel = ssmConvKernel;
        return this;
    }

    public int ssmStateSize() {
        return ssmStateSize;
    }

    public Architecture ssmStateSize(int ssmStateSize) {
        this.ssmStateSize = ssmStateSize;
        return this;
    }

    public int ssmGroupCount() {
        return ssmGroupCount;
    }

    public Architecture ssmGroupCount(int ssmGroupCount) {
        this.ssmGroupCount = ssmGroupCount;
        return this;
    }

    public int ssmInnerSize() {
        return ssmInnerSize;
    }

    public Architecture ssmInnerSize(int ssmInnerSize) {
        this.ssmInnerSize = ssmInnerSize;
        return this;
    }

    public int ssmTimeStepRank() {
        return ssmTimeStepRank;
    }

    public Architecture ssmTimeStepRank(int ssmTimeStepRank) {
        this.ssmTimeStepRank = ssmTimeStepRank;
        return this;
    }

    public int[] ropeSections() {
        return ropeSections.clone();
    }

    public Architecture ropeSections(int[] ropeSections) {
        this.ropeSections = ropeSections == null ? new int[0] : ropeSections.clone();
        return this;
    }

    /**
     * Explicit per-layer linear-attention schedule ({@code attention.recurrent_layers})
     * when present in the metadata; empty means derive from {@code full_attention_interval}.
     */
    public boolean[] recurrentLayers() {
        return recurrentLayers.clone();
    }

    public Architecture recurrentLayers(boolean[] recurrentLayers) {
        this.recurrentLayers = recurrentLayers == null ? new boolean[0] : recurrentLayers.clone();
        return this;
    }

    /** Whether the model interleaves linear-attention (SSM) and full-attention layers. */
    public boolean isHybrid() {
        return ssmInnerSize > 0 && ssmTimeStepRank > 0
                && (fullAttentionInterval > 0 || headCountKvLayers.length > 0);
    }

    public int headDim() {
        return dModel / numHeads;
    }

    // ---- Qwen4 (qwen4exp) accessors ----
    public int expertCount() { return expertCount; }
    public Architecture expertCount(int v) { this.expertCount = v; return this; }
    public int expertUsedCount() { return expertUsedCount; }
    public Architecture expertUsedCount(int v) { this.expertUsedCount = v; return this; }
    public int expertFfnLength() { return expertFfnLength; }
    public Architecture expertFfnLength(int v) { this.expertFfnLength = v; return this; }
    public int expertSharedFfnLength() { return expertSharedFfnLength; }
    public Architecture expertSharedFfnLength(int v) { this.expertSharedFfnLength = v; return this; }
    public int hcCount() { return hcCount; }
    public Architecture hcCount(int v) { this.hcCount = v; return this; }
    public int hcLowRank() { return hcLowRank; }
    public Architecture hcLowRank(int v) { this.hcLowRank = v; return this; }
    public int indexerHeadCount() { return indexerHeadCount; }
    public Architecture indexerHeadCount(int v) { this.indexerHeadCount = v; return this; }
    public int indexerKeyLength() { return indexerKeyLength; }
    public Architecture indexerKeyLength(int v) { this.indexerKeyLength = v; return this; }
    public int indexerTopK() { return indexerTopK; }
    public Architecture indexerTopK(int v) { this.indexerTopK = v; return this; }
    public int nextnPredictLayers() { return nextnPredictLayers; }
    public Architecture nextnPredictLayers(int v) { this.nextnPredictLayers = v; return this; }
    public int embeddingLengthPerLayerInput() { return embeddingLengthPerLayerInput; }
    public Architecture embeddingLengthPerLayerInput(int v) { this.embeddingLengthPerLayerInput = v; return this; }
    public int pleNgramSize() { return pleNgramSize; }
    public Architecture pleNgramSize(int v) { this.pleNgramSize = v; return this; }
    public int pleHeadsPerNgram() { return pleHeadsPerNgram; }
    public Architecture pleHeadsPerNgram(int v) { this.pleHeadsPerNgram = v; return this; }
    public int pleConvKernel() { return pleConvKernel; }
    public Architecture pleConvKernel(int v) { this.pleConvKernel = v; return this; }
    public int[] pleLayers() { return pleLayers.clone(); }
    public Architecture pleLayers(int[] v) { this.pleLayers = v == null ? new int[0] : v.clone(); return this; }
    public int[] pleHeadOffsets() { return pleHeadOffsets.clone(); }
    public Architecture pleHeadOffsets(int[] v) { this.pleHeadOffsets = v == null ? new int[0] : v.clone(); return this; }
    public int[] pleHeadVocabSizes() { return pleHeadVocabSizes.clone(); }
    public Architecture pleHeadVocabSizes(int[] v) { this.pleHeadVocabSizes = v == null ? new int[0] : v.clone(); return this; }
    public long[] pleLayerMultipliers() { return pleLayerMultipliers.clone(); }
    public Architecture pleLayerMultipliers(long[] v) { this.pleLayerMultipliers = v == null ? new long[0] : v.clone(); return this; }
    public int pleEosTokenId() { return pleEosTokenId; }
    public Architecture pleEosTokenId(int v) { this.pleEosTokenId = v; return this; }
    public int[] compressRatios() { return compressRatios.clone(); }
    public Architecture compressRatios(int[] v) { this.compressRatios = v == null ? new int[0] : v.clone(); return this; }
    public boolean isMoe() { return expertCount > 0; }

    // ---- DeepSeek V2/V3/R1 (deepseek2) accessors ----
    /** Query low-rank rank ({@code attention.q_lora_rank}); 0 means a direct query projection. */
    public int qLoraRank() { return qLoraRank; }
    public Architecture qLoraRank(int v) { this.qLoraRank = v; return this; }
    /** Compressed latent KV rank ({@code attention.kv_lora_rank}). */
    public int kvLoraRank() { return kvLoraRank; }
    public Architecture kvLoraRank(int v) { this.kvLoraRank = v; return this; }
    /** MLA value head dimension ({@code attention.value_length_mla}). */
    public int vHeadDim() { return vHeadDim; }
    public Architecture vHeadDim(int v) { this.vHeadDim = v; return this; }
    /** Number of leading dense-FFN layers before the routed MoE layers begin. */
    public int leadingDenseBlockCount() { return leadingDenseBlockCount; }
    public Architecture leadingDenseBlockCount(int v) { this.leadingDenseBlockCount = v; return this; }
    /** Number of shared experts (their FFN width is {@code expertSharedCount * expertFfnLength}). */
    public int expertSharedCount() { return expertSharedCount; }
    public Architecture expertSharedCount(int v) { this.expertSharedCount = v; return this; }
    /** Expert-group routing: number of groups (0/1 disables group routing). */
    public int expertGroupCount() { return expertGroupCount; }
    public Architecture expertGroupCount(int v) { this.expertGroupCount = v; return this; }
    /** Expert-group routing: number of groups selected per token. */
    public int expertGroupUsedCount() { return expertGroupUsedCount; }
    public Architecture expertGroupUsedCount(int v) { this.expertGroupUsedCount = v; return this; }
    /** Multiplicative routing-weight scale (0 disables scaling, matching llama.cpp). */
    public float expertWeightsScale() { return expertWeightsScale; }
    public Architecture expertWeightsScale(float v) { this.expertWeightsScale = v; return this; }
    /** Whether the selected routing weights are re-normalised to sum to one. */
    public boolean expertWeightsNorm() { return expertWeightsNorm; }
    public Architecture expertWeightsNorm(boolean v) { this.expertWeightsNorm = v; return this; }
    /** RoPE scaling type from metadata ({@code ""}, {@code "linear"} or {@code "yarn"}). */
    public String ropeScalingType() { return ropeScalingType; }
    public Architecture ropeScalingType(String v) { this.ropeScalingType = v == null ? "" : v; return this; }
    public float ropeYarnLogMul() { return ropeYarnLogMul; }
    public Architecture ropeYarnLogMul(float v) { this.ropeYarnLogMul = v; return this; }
    public float ropeYarnExtFactor() { return ropeYarnExtFactor; }
    public Architecture ropeYarnExtFactor(float v) { this.ropeYarnExtFactor = v; return this; }
    public float ropeYarnBetaFast() { return ropeYarnBetaFast; }
    public Architecture ropeYarnBetaFast(float v) { this.ropeYarnBetaFast = v; return this; }
    public float ropeYarnBetaSlow() { return ropeYarnBetaSlow; }
    public Architecture ropeYarnBetaSlow(float v) { this.ropeYarnBetaSlow = v; return this; }
    /** Optional attention temperature tuning ({@code attention.temperature_scale}), 0 when unset. */
    public float attentionTempScale() { return attentionTempScale; }
    public Architecture attentionTempScale(float v) { this.attentionTempScale = v; return this; }
    /** Attention temperature position floor ({@code attention.temperature_length}). */
    public int attentionTempLength() { return attentionTempLength; }
    public Architecture attentionTempLength(int v) { this.attentionTempLength = v; return this; }

    // ---- Dense / hybrid family accessors ----
    /** Optional attention value/output scale ({@code attention.value_scale}); 1.0 when unset. */
    public float attentionValueScale() { return attentionValueScale; }
    public Architecture attentionValueScale(float v) { this.attentionValueScale = v > 0f ? v : 1.0f; return this; }
    /** Gemma2 attention-logit softcapping constant; 0 when disabled. */
    public float attentionLogitSoftcap() { return attentionLogitSoftcap; }
    public Architecture attentionLogitSoftcap(float v) { this.attentionLogitSoftcap = v; return this; }
    /** Optional final logit softcapping constant; 0 when disabled. */
    public float finalLogitSoftcap() { return finalLogitSoftcap; }
    public Architecture finalLogitSoftcap(float v) { this.finalLogitSoftcap = v; return this; }
    /** Sliding-window size for SWA layers; 0 when full attention. */
    public int slidingWindow() { return slidingWindow; }
    public Architecture slidingWindow(int v) { this.slidingWindow = v; return this; }
    /**
     * Scalar SWA pattern period (llama.cpp {@code set_swa_pattern}, dense-first=false),
     * or 0 when the pattern is absent/array-derived.
     */
    public int slidingWindowPattern() { return slidingWindowPattern; }
    public Architecture slidingWindowPattern(int v) { this.slidingWindowPattern = v; return this; }
    /** Explicit per-layer SWA schedule when GGUF stores {@code attention.sliding_window_pattern} as an array. */
    public boolean[] slidingWindowLayers() { return slidingWindowLayers.clone(); }
    public Architecture slidingWindowLayers(boolean[] v) {
        this.slidingWindowLayers = v == null ? new boolean[0] : v.clone();
        return this;
    }
    /** RoPE theta override for SWA layers ({@code rope.freq_base_swa}); 0 when unset. */
    public float slidingWindowRopeTheta() { return slidingWindowRopeTheta; }
    public Architecture slidingWindowRopeTheta(float v) { this.slidingWindowRopeTheta = v; return this; }
    /** MoE latent projection width ({@code moe_latent_size}); 0 disables latent projections. */
    public int moeLatentSize() { return moeLatentSize; }
    public Architecture moeLatentSize(int v) { this.moeLatentSize = v; return this; }
    /** Raw GGUF {@code expert_gating_func} enum, or -1 when absent. */
    public int expertGatingFunc() { return expertGatingFunc; }
    public Architecture expertGatingFunc(int v) { this.expertGatingFunc = v; return this; }
    /** Explicit per-layer attention head counts when GGUF stores an array. */
    public int[] headCountLayers() { return headCountLayers.clone(); }
    public Architecture headCountLayers(int[] v) { this.headCountLayers = v == null ? new int[0] : v.clone(); return this; }
    /** Explicit per-layer KV head counts when GGUF stores an array (0 marks non-attention/recurrent layers). */
    public int[] headCountKvLayers() { return headCountKvLayers.clone(); }
    public Architecture headCountKvLayers(int[] v) { this.headCountKvLayers = v == null ? new int[0] : v.clone(); return this; }
    /** Explicit per-layer FFN widths when GGUF stores an array. */
    public int[] feedForwardLayers() { return feedForwardLayers.clone(); }
    public Architecture feedForwardLayers(int[] v) { this.feedForwardLayers = v == null ? new int[0] : v.clone(); return this; }
    /** Head count for a specific layer, falling back to the scalar/global value. */
    public int numHeadsForLayer(int layer) {
        return layer >= 0 && layer < headCountLayers.length && headCountLayers[layer] > 0
                ? headCountLayers[layer] : numHeads;
    }
    /** KV head count for a specific layer; zero is meaningful for recurrent layers. */
    public int numKvHeadsForLayer(int layer) {
        return layer >= 0 && layer < headCountKvLayers.length
                ? headCountKvLayers[layer] : numKvHeads();
    }
    /** FFN width for a specific layer; zero is meaningful for non-FFN layers in hybrid models. */
    public int feedForwardForLayer(int layer) {
        return layer >= 0 && layer < feedForwardLayers.length
                ? feedForwardLayers[layer] : dff;
    }
    /**
     * Whether a non-attention recurrent mixer is active on this layer. Explicit
     * {@code recurrent_layers} takes precedence; otherwise hybrid models with
     * per-layer metadata mark recurrent layers as those with no attention heads
     * and no dense FFN, matching llama.cpp's nemotron_h classification.
     */
    public boolean isRecurrentLayer(int layer) {
        if (layer >= 0 && layer < recurrentLayers.length) {
            return recurrentLayers[layer];
        }
        return layer >= 0 && layer < headCountKvLayers.length && headCountKvLayers.length > 1
                && numKvHeadsForLayer(layer) == 0
                && layer < feedForwardLayers.length && feedForwardLayers[layer] == 0;
    }

    public void validate() throws LoadException {
        if (vocabSize <= 0) throw new LoadException("Invalid vocab_size: " + vocabSize);
        if (dModel <= 0) throw new LoadException("Invalid d_model: " + dModel);
        if (numHeads <= 0) throw new LoadException("Invalid num_heads: " + numHeads);
        if (numKvHeads < 0) throw new LoadException("Invalid num_kv_heads: " + numKvHeads);
        int kvHeads = numKvHeads();
        if (kvHeads <= 0 || kvHeads > numHeads || numHeads % kvHeads != 0) {
            throw new LoadException("Invalid num_kv_heads: " + kvHeads
                    + " (must be positive, <= num_heads " + numHeads
                    + ", and divide num_heads)");
        }
        if (numBlocks <= 0) throw new LoadException("Invalid num_blocks: " + numBlocks);
        if (dff <= 0 && expertFfnLength > 0) {
            dff = expertFfnLength; // MoE models have no dense feed_forward_length
        }
        if (dff <= 0) throw new LoadException("Invalid dff: " + dff);
        if (maxSeqLen <= 0) throw new LoadException("Invalid max_seq_len: " + maxSeqLen);
        if (dModel % numHeads != 0 && headCountLayers.length == 0) {
            throw new LoadException("d_model (" + dModel + ") not divisible by num_heads (" + numHeads + ")");
        }
    }

    public long parameterCount() {
        long params = (long) vocabSize * dModel;
        params += (long) numBlocks * (4L * dModel * dModel + 3L * dModel * dff + 2L * dModel);
        params += dModel;
        if (!embeddingTied) {
            params += (long) dModel * vocabSize;
        }
        return params;
    }

    public Map<String, Object> toMap() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("architecture_family", family);
        m.put("vocab_size", vocabSize);
        m.put("d_model", dModel);
        m.put("num_heads", numHeads);
        m.put("num_kv_heads", numKvHeads());
        m.put("num_blocks", numBlocks);
        m.put("dff", dff);
        m.put("max_seq_len", maxSeqLen);
        m.put("norm_type", normType);
        m.put("norm_eps", normEps);
        m.put("activation_type", activationType);
        m.put("positional_encoding", positionalEncoding);
        m.put("rope_theta", ropeTheta);
        if (ropeFreqScale != 1.0f) {
            m.put("rope_freq_scale", ropeFreqScale);
        }
        if (ropeDim > 0) {
            m.put("rope_dim", ropeDim);
        }
        if (keyLength > 0) {
            m.put("key_length", keyLength);
        }
        if (valueLength > 0) {
            m.put("value_length", valueLength);
        }
        if (fullAttentionInterval > 0) {
            m.put("full_attention_interval", fullAttentionInterval);
        }
        if (ssmInnerSize > 0) {
            m.put("ssm_inner_size", ssmInnerSize);
            m.put("ssm_state_size", ssmStateSize);
            m.put("ssm_group_count", ssmGroupCount);
            m.put("ssm_time_step_rank", ssmTimeStepRank);
            m.put("ssm_conv_kernel", ssmConvKernel);
        }
        if (ropeSections.length > 0) {
            m.put("rope_sections", java.util.Arrays.toString(ropeSections));
        }
        if (slidingWindow > 0) {
            m.put("sliding_window", slidingWindow);
        }
        if (slidingWindowPattern > 0) {
            m.put("sliding_window_pattern", slidingWindowPattern);
        }
        if (slidingWindowLayers.length > 0) {
            m.put("sliding_window_layers", java.util.Arrays.toString(slidingWindowLayers));
        }
        if (attentionLogitSoftcap > 0f) {
            m.put("attention_logit_softcap", attentionLogitSoftcap);
        }
        if (finalLogitSoftcap > 0f) {
            m.put("final_logit_softcap", finalLogitSoftcap);
        }
        if (attentionValueScale != 1.0f) {
            m.put("attention_value_scale", attentionValueScale);
        }
        if (moeLatentSize > 0) {
            m.put("moe_latent_size", moeLatentSize);
        }
        m.put("embedding_tied", embeddingTied);
        return m;
    }

    @Override
    public String toString() {
        return "Architecture[vocab=" + vocabSize + ", d_model=" + dModel + ", heads=" + numHeads
                + ", kv_heads=" + numKvHeads() + ", blocks=" + numBlocks + ", dff=" + dff
                + ", max_seq_len=" + maxSeqLen + ", norm=" + normType + ", act=" + activationType
                + ", pe=" + positionalEncoding
                + (isHybrid() ? ", hybrid[full_interval=" + fullAttentionInterval
                        + ", ssm_inner=" + ssmInnerSize + ", ssm_state=" + ssmStateSize
                        + ", ssm_groups=" + ssmGroupCount + ", dt_rank=" + ssmTimeStepRank + "]" : "")
                + "]";
    }
}
