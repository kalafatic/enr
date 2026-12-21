package ai.enr.inference.arch;

/**
 * Immutable, typed behavioral contract for the shared dense decoder executor.
 * Tensor names remain in {@link DenseTransformerLayout}; this record describes
 * the operations that differ between dense architecture families without
 * adding model-family branches to the runtime.
 */
public record DenseTransformerSpec(
        NormKind normKind,
        Activation activation,
        FfnKind ffnKind,
        ResidualMode residualMode,
        float embeddingScale,
        float attentionScale,
        float attentionLogitSoftcap,
        float finalLogitSoftcap,
        int slidingWindow,
        int slidingWindowPattern,
        float slidingWindowRopeTheta,
        float attentionValueScale,
        boolean attentionSinks,
        boolean[] slidingWindowLayers,
        DenseMoeSpec moe,
        int[] kvHeadsPerLayer) {

    public DenseTransformerSpec {
        slidingWindowLayers = slidingWindowLayers == null ? new boolean[0] : slidingWindowLayers.clone();
        kvHeadsPerLayer = kvHeadsPerLayer == null ? new int[0] : kvHeadsPerLayer.clone();
    }

    /** Backward-compatible constructor with MoE spec and uniform per-layer KV heads. */
    public DenseTransformerSpec(
            NormKind normKind, Activation activation, FfnKind ffnKind,
            ResidualMode residualMode, float embeddingScale, float attentionScale,
            float attentionLogitSoftcap, float finalLogitSoftcap,
            int slidingWindow, int slidingWindowPattern, float slidingWindowRopeTheta,
            float attentionValueScale, boolean attentionSinks, boolean[] slidingWindowLayers,
            DenseMoeSpec moe) {
        this(normKind, activation, ffnKind, residualMode, embeddingScale, attentionScale,
                attentionLogitSoftcap, finalLogitSoftcap, slidingWindow, slidingWindowPattern,
                slidingWindowRopeTheta, attentionValueScale, attentionSinks,
                slidingWindowLayers, moe, null);
    }

    /** Backward-compatible constructor without a MoE specification. */
    public DenseTransformerSpec(
            NormKind normKind, Activation activation, FfnKind ffnKind,
            ResidualMode residualMode, float embeddingScale, float attentionScale,
            float attentionLogitSoftcap, float finalLogitSoftcap,
            int slidingWindow, int slidingWindowPattern, float slidingWindowRopeTheta,
            float attentionValueScale, boolean attentionSinks, boolean[] slidingWindowLayers) {
        this(normKind, activation, ffnKind, residualMode, embeddingScale, attentionScale,
                attentionLogitSoftcap, finalLogitSoftcap, slidingWindow, slidingWindowPattern,
                slidingWindowRopeTheta, attentionValueScale, attentionSinks,
                slidingWindowLayers, null, null);
    }

    /** Backward-compatible constructor without an explicit per-layer SWA schedule. */
    public DenseTransformerSpec(
            NormKind normKind, Activation activation, FfnKind ffnKind,
            ResidualMode residualMode, float embeddingScale, float attentionScale,
            float attentionLogitSoftcap, float finalLogitSoftcap,
            int slidingWindow, int slidingWindowPattern, float slidingWindowRopeTheta,
            float attentionValueScale, boolean attentionSinks) {
        this(normKind, activation, ffnKind, residualMode, embeddingScale, attentionScale,
                attentionLogitSoftcap, finalLogitSoftcap, slidingWindow, slidingWindowPattern,
                slidingWindowRopeTheta, attentionValueScale, attentionSinks, null, null, null);
    }

    /** Input/output normalization function. Weight and optional bias names come from the layout. */
    public enum NormKind {
        /** x * rsqrt(mean(x^2)+eps) * weight (+ bias). */
        RMS_NORM,
        /** (x-mean) * rsqrt(var+eps) * weight (+ bias). */
        LAYER_NORM
    }

    /** Feed-forward elementwise nonlinearity. */
    public enum Activation {
        SWIGLU,
        GEGLU,
        GELU,
        RELU_SQUARED,
        SILU
    }

    /** Feed-forward projection topology. */
    public enum FfnKind {
        /** Separate up and gate projections: activation(gate) * up -> down. */
        PARALLEL_GATED,
        /** Single up projection -> activation -> down (no gate tensor). */
        SEQUENTIAL_UP_DOWN,
        /** Single 2*nff projection split into gate/up halves, e.g. Phi-3. */
        SEQUENTIAL_FUSED_GATE_UP
    }

    /** Residual topology. */
    public enum ResidualMode {
        /** Standard pre-norm attention, residual, pre-norm FFN, residual. */
        SEQUENTIAL,
        /** One shared pre-norm output feeds both attention and FFN; residuals add both (Phi-2). */
        PARALLEL_SHARED_NORM
    }

    public static DenseTransformerSpec standard() {
        return new DenseTransformerSpec(
                NormKind.RMS_NORM, Activation.SWIGLU, FfnKind.PARALLEL_GATED,
                ResidualMode.SEQUENTIAL,
                1.0f, 0.0f, 0.0f, 0.0f,
                0, 0, 0.0f, 1.0f, false, null, null, null);
    }

    /** Fluent builder initialized with the standard dense defaults. */
    public static Builder builder() {
        return new Builder();
    }

    public static final class Builder {
        private NormKind normKind = NormKind.RMS_NORM;
        private Activation activation = Activation.SWIGLU;
        private FfnKind ffnKind = FfnKind.PARALLEL_GATED;
        private ResidualMode residualMode = ResidualMode.SEQUENTIAL;
        private float embeddingScale = 1.0f;
        private float attentionScale;
        private float attentionLogitSoftcap;
        private float finalLogitSoftcap;
        private int slidingWindow;
        private int slidingWindowPattern;
        private float slidingWindowRopeTheta;
        private float attentionValueScale = 1.0f;
        private boolean attentionSinks;
        private boolean[] slidingWindowLayers;
        private DenseMoeSpec moe;
        private int[] kvHeadsPerLayer;

        public Builder normKind(NormKind value) { normKind = value; return this; }
        public Builder activation(Activation value) { activation = value; return this; }
        public Builder ffnKind(FfnKind value) { ffnKind = value; return this; }
        public Builder residualMode(ResidualMode value) { residualMode = value; return this; }
        public Builder embeddingScale(float value) { embeddingScale = value; return this; }
        public Builder attentionScale(float value) { attentionScale = value; return this; }
        public Builder attentionLogitSoftcap(float value) { attentionLogitSoftcap = value; return this; }
        public Builder finalLogitSoftcap(float value) { finalLogitSoftcap = value; return this; }
        public Builder slidingWindow(int window, int pattern, float ropeTheta, boolean[] layers) {
            slidingWindow = window;
            slidingWindowPattern = pattern;
            slidingWindowRopeTheta = ropeTheta;
            slidingWindowLayers = layers;
            return this;
        }
        public Builder attentionValueScale(float value) { attentionValueScale = value; return this; }
        public Builder attentionSinks(boolean value) { attentionSinks = value; return this; }
        public Builder moe(DenseMoeSpec value) { moe = value; return this; }
        public Builder kvHeadsPerLayer(int[] value) { kvHeadsPerLayer = value; return this; }

        public DenseTransformerSpec build() {
            return new DenseTransformerSpec(normKind, activation, ffnKind, residualMode,
                    embeddingScale, attentionScale, attentionLogitSoftcap, finalLogitSoftcap,
                    slidingWindow, slidingWindowPattern, slidingWindowRopeTheta,
                    attentionValueScale, attentionSinks, slidingWindowLayers, moe,
                    kvHeadsPerLayer);
        }
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (!(o instanceof DenseTransformerSpec other)) return false;
        return normKind == other.normKind
                && activation == other.activation
                && ffnKind == other.ffnKind
                && residualMode == other.residualMode
                && Float.compare(embeddingScale, other.embeddingScale) == 0
                && Float.compare(attentionScale, other.attentionScale) == 0
                && Float.compare(attentionLogitSoftcap, other.attentionLogitSoftcap) == 0
                && Float.compare(finalLogitSoftcap, other.finalLogitSoftcap) == 0
                && slidingWindow == other.slidingWindow
                && slidingWindowPattern == other.slidingWindowPattern
                && Float.compare(slidingWindowRopeTheta, other.slidingWindowRopeTheta) == 0
                && Float.compare(attentionValueScale, other.attentionValueScale) == 0
                && attentionSinks == other.attentionSinks
                && java.util.Arrays.equals(slidingWindowLayers, other.slidingWindowLayers)
                && java.util.Objects.equals(moe, other.moe)
                && java.util.Arrays.equals(kvHeadsPerLayer, other.kvHeadsPerLayer);
    }

    @Override
    public int hashCode() {
        int h = java.util.Objects.hash(normKind, activation, ffnKind, residualMode,
                embeddingScale, attentionScale, attentionLogitSoftcap, finalLogitSoftcap,
                slidingWindow, slidingWindowPattern, slidingWindowRopeTheta,
                attentionValueScale, attentionSinks, moe);
        h = 31 * h + java.util.Arrays.hashCode(slidingWindowLayers);
        return 31 * h + java.util.Arrays.hashCode(kvHeadsPerLayer);
    }

    /** Whether layer {@code il} uses the sliding-window mask (llama.cpp set_swa_pattern default). */
    public boolean isSlidingWindowLayer(int il) {
        if (slidingWindow <= 0) {
            return false;
        }
        if (slidingWindowLayers.length > il) {
            return slidingWindowLayers[il];
        }
        if (slidingWindowPattern <= 0) {
            return true;
        }
        return il % slidingWindowPattern < (slidingWindowPattern - 1);
    }

    /** Effective RoPE theta for layer {@code il}, accounting for SWA theta override. */
    public float ropeThetaForLayer(int il, float globalTheta) {
        return isSlidingWindowLayer(il) && slidingWindowRopeTheta > 0f
                ? slidingWindowRopeTheta : globalTheta;
    }

    /** Effective attention scale for the configured head dimension. */
    public float effectiveAttentionScale(int headDim) {
        return attentionScale > 0f ? attentionScale : 1.0f / (float) Math.sqrt(headDim);
    }

    /** Defensive copy of the explicit per-layer SWA schedule (empty when derived). */
    public boolean[] slidingWindowLayers() {
        return slidingWindowLayers.clone();
    }

    /** Defensive copy of explicit per-layer KV head counts (empty when uniform). */
    public int[] kvHeadsPerLayer() {
        return kvHeadsPerLayer.clone();
    }

    /** KV head count for layer {@code il}, falling back to the model-wide value. */
    public int kvHeadsForLayer(int il, int globalKvHeads) {
        return il >= 0 && il < kvHeadsPerLayer.length ? kvHeadsPerLayer[il] : globalKvHeads;
    }

    /** True when this contract needs none of the accelerated standard dense extensions. */
    public boolean isStandardDense() {
        return normKind == NormKind.RMS_NORM
                && activation == Activation.SWIGLU
                && ffnKind == FfnKind.PARALLEL_GATED
                && residualMode == ResidualMode.SEQUENTIAL
                && embeddingScale == 1.0f
                && attentionScale == 0.0f
                && attentionLogitSoftcap == 0.0f
                && finalLogitSoftcap == 0.0f
                && slidingWindow <= 0
                && slidingWindowLayers.length == 0
                && attentionValueScale == 1.0f
                && !attentionSinks
                && moe == null;
    }
}
