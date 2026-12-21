package ai.enr.inference;

import ai.enr.loader.api.Architecture;

public record TransformerConfig(
        int vocabSize,
        int dModel,
        int numHeads,
        int numKvHeads,
        int numBlocks,
        int dff,
        int maxSeqLen,
        float normEps,
        String positionalEncoding,
        float ropeTheta,
        int ropeDim,
        boolean embeddingTied,
        float ropeFreqScale,
        int attentionHeadDim,
        int valueHeadDim) {

    /** Backward-compatible constructor when key/value head dimensions are equal. */
    public TransformerConfig(
            int vocabSize, int dModel, int numHeads, int numKvHeads, int numBlocks, int dff,
            int maxSeqLen, float normEps, String positionalEncoding, float ropeTheta,
            int ropeDim, boolean embeddingTied, float ropeFreqScale, int attentionHeadDim) {
        this(vocabSize, dModel, numHeads, numKvHeads, numBlocks, dff, maxSeqLen, normEps,
                positionalEncoding, ropeTheta, ropeDim, embeddingTied, ropeFreqScale,
                attentionHeadDim, 0);
    }

    /** Backward-compatible constructor when attention head dimension equals dModel/numHeads. */
    public TransformerConfig(
            int vocabSize, int dModel, int numHeads, int numKvHeads, int numBlocks, int dff,
            int maxSeqLen, float normEps, String positionalEncoding, float ropeTheta,
            int ropeDim, boolean embeddingTied, float ropeFreqScale) {
        this(vocabSize, dModel, numHeads, numKvHeads, numBlocks, dff, maxSeqLen, normEps,
                positionalEncoding, ropeTheta, ropeDim, embeddingTied, ropeFreqScale, 0, 0);
    }

    public static TransformerConfig from(Architecture arch) {
        // The MTP/NextN blocks are extra decoder layers that are not executed in
        // the primary next-token pass; size the KV cache to the trunk only.
        int trunkBlocks = arch.numBlocks() - Math.max(0, arch.nextnPredictLayers());
        int headDim = arch.keyLength() > 0 ? arch.keyLength()
                : (arch.numHeads() > 0 ? arch.dModel() / arch.numHeads() : 0);
        int valueDim = arch.valueLength() > 0 ? arch.valueLength() : headDim;
        return new TransformerConfig(
                arch.vocabSize(),
                arch.dModel(),
                arch.numHeads(),
                arch.numKvHeads(),
                trunkBlocks,
                arch.dff(),
                arch.maxSeqLen(),
                arch.normEps(),
                arch.positionalEncoding(),
                arch.ropeTheta(),
                arch.ropeDim(),
                arch.embeddingTied(),
                arch.ropeFreqScale(),
                headDim,
                valueDim);
    }

    public int headDim() {
        if (attentionHeadDim > 0) {
            return attentionHeadDim;
        }
        return numHeads > 0 ? dModel / numHeads : 0;
    }

    /** Value-head dimension; equals {@link #headDim()} unless explicitly distinct. */
    public int valueHeadDim() {
        if (valueHeadDim > 0) {
            return valueHeadDim;
        }
        return headDim();
    }

    public boolean usesRope() {
        return "rope".equalsIgnoreCase(positionalEncoding);
    }
}
