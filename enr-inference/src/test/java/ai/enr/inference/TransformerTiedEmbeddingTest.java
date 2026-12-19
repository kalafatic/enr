package ai.enr.inference;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.api.TensorEntry;
import org.junit.jupiter.api.Test;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * F32 tied-embedding output projection: token_embd is canonical [vocab][dModel]
 * and must be transposed for the output projection x @ W where W=[dModel][vocab].
 * This is exercised on a real F32 GGUF fixture with output.weight removed, the
 * exact model shape representing a tied-embedding F32 model.
 */
class TransformerTiedEmbeddingTest {

    private static final Path TINY = Path.of("../enr-model-loader/src/test/resources/models/tiny-evo.gguf");

    @Test
    void tiedF32OutputProjectionMatchesEmbeddingTranspose() throws Exception {
        LoadedModel original = ModelSources.open(TINY);
        List<TensorEntry> tensors = new ArrayList<>();
        for (TensorEntry t : original.tensors()) {
            if (!"output.weight".equals(t.name())) {
                tensors.add(t);
            }
        }
        LoadedModel tied = new LoadedModel(original.format(), original.formatVersion(),
                original.name(), original.createdAt(), original.contentHash(),
                original.architecture().embeddingTied(true), original.tokenizer(),
                original.metadata(), tensors);
        TransformerConfig config = TransformerConfig.from(tied.architecture());
        assertTrue(config.embeddingTied(), "model must be tied");

        Transformer transformer = new Transformer(config, new ModelWeights(tied), new CpuBackend());
        Transformer hiddenTransformer = new Transformer(config, new ModelWeights(tied), new CpuBackend());
        int[] prompt = {4, 3, 5, 3, 6};

        float[] actual = transformer.forward(prompt, new KVCache(config.numBlocks(),
                config.numKvHeads(), config.headDim(), config.maxSeqLen()));
        float[] hidden = hiddenTransformer.forwardHidden(prompt, new KVCache(config.numBlocks(),
                config.numKvHeads(), config.headDim(), config.maxSeqLen()));
        assertEqualsCounts(config.vocabSize(), actual.length);

        FloatTensor emb = new ModelWeights(tied).get("token_embd.weight");
        assertArrayEquals(new long[]{config.vocabSize(), config.dModel()}, emb.shape());
        float[] embData = emb.data();
        int lastRow = (prompt.length - 1) * config.dModel();
        float[] expected = new float[config.vocabSize()];
        for (int v = 0; v < config.vocabSize(); v++) {
            double acc = 0.0;
            for (int j = 0; j < config.dModel(); j++) {
                acc += hidden[lastRow + j] * embData[v * config.dModel() + j];
            }
            expected[v] = (float) acc;
        }

        float maxDiff = 0f;
        for (int i = 0; i < expected.length; i++) {
            maxDiff = Math.max(maxDiff, Math.abs(expected[i] - actual[i]));
        }
        assertTrue(maxDiff <= 1e-5f,
                "tied F32 logits differ from transposed embedding projection by " + maxDiff);
    }

    private static void assertEqualsCounts(int expected, int actual) {
        if (expected != actual) {
            throw new AssertionError("expected " + expected + " logits, got " + actual);
        }
    }
}
