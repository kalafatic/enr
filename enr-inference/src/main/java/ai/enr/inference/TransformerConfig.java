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
        float ropeFreqScale) {

    public static TransformerConfig from(Architecture arch) {
        // The MTP/NextN blocks are extra decoder layers that are not executed in
        // the primary next-token pass; size the KV cache to the trunk only.
        int trunkBlocks = arch.numBlocks() - Math.max(0, arch.nextnPredictLayers());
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
                arch.ropeFreqScale());
    }

    public int headDim() {
        return dModel / numHeads;
    }

    public boolean usesRope() {
        return "rope".equalsIgnoreCase(positionalEncoding);
    }
}
