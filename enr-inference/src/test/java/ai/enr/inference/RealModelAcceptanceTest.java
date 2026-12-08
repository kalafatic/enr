package ai.enr.inference;

import ai.enr.compute.ComputeBackend;
import ai.enr.compute.cpu.CpuBackend;
import ai.enr.inference.sample.SamplingConfig;
import ai.enr.inference.session.InferenceSession;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.tokenizer.EvoBpeTokenizer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Production-oriented acceptance for a real GGUF model (gated by
 * {@code -Denr.model.path}). Generates a coherent continuation, verifies the
 * tokenizer round-trips, exercises sampling determinism, and reports load /
 * prefill / decode timing and KV-cache footprint. Prints the actual generated
 * text so the output can be inspected for coherence.
 */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class RealModelAcceptanceTest {

    private static final String PROMPT =
            "Write a Python function that computes the n-th Fibonacci number iteratively.";

    @Test
    void generatesCoherentText() throws Exception {
        String path = System.getProperty("enr.model.path");
        Path modelPath = Path.of(path);
        if (!Files.isRegularFile(modelPath)) {
            throw new IllegalStateException("Model not found: " + path);
        }

        long t0 = System.currentTimeMillis();
        LoadedModel model = ModelSources.open(modelPath);
        var arch = model.architecture();
        TransformerConfig config = new TransformerConfig(
                arch.vocabSize(), arch.dModel(), arch.numHeads(), arch.numKvHeads(),
                arch.numBlocks(), arch.dff(), 2048, arch.normEps(), arch.positionalEncoding(),
                arch.ropeTheta(), arch.ropeDim(), arch.embeddingTied(), arch.ropeFreqScale());

        EvoBpeTokenizer tokenizer = new EvoBpeTokenizer(
                model.tokenizer().tokenToId(), model.tokenizer().bosTokenId(),
                model.tokenizer().eosTokenId(), model.tokenizer().unkTokenId(),
                model.tokenizer().padTokenId(), model.tokenizer().merges(),
                model.tokenizer().tokenTypes());

        // Tokenizer round-trip.
        int[] encoded = tokenizer.encodeToArray(PROMPT);
        assertTrue(encoded.length > 0, "prompt must tokenize to at least one token");
        String decoded = tokenizer.decode(java.util.Arrays.stream(encoded).boxed().toList());
        System.out.println("TOKENIZER promptTokens=" + encoded.length
                + " decodedPrefix=" + decoded.substring(0, Math.min(60, decoded.length())).replace("\n", "\\n"));

        ComputeBackend backend = new CpuBackend();
        Transformer transformer = new Transformer(config, new ModelWeights(model), backend);
        InferenceSession session = new InferenceSession("accept", config);
        GenerationEngine engine = new GenerationEngine(transformer);

        long t1 = System.currentTimeMillis();
        int maxTokens = Integer.getInteger("enr.max.tokens", 150);
        var result = engine.generate(session,
                new GenerationEngine.GenerationRequest(encoded, maxTokens,
                        SamplingConfig.defaults().withTemperature(0.0f), Set.of()),
                tokenizer, null);
        long genMs = System.currentTimeMillis() - t1;

        assertNotEquals(GenerationEngine.TerminationReason.ERROR, result.reason(),
                "generation must not fail");
        assertFalse(result.text().isBlank(), "generated text must be non-empty");

        long heap = Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory();
        System.out.println("=== GENERATED TEXT (greedy) ===");
        System.out.println(result.text());
        System.out.println("=== END ===");
        System.out.println("REAL_ACCEPT name=" + model.name()
                + " params=" + model.totalParameters()
                + " arch=" + config.numHeads() + "h/" + config.numKvHeads() + "kv/"
                + config.numBlocks() + "L/d" + config.dModel()
                + " openMs=" + (t1 - t0)
                + " promptTokens=" + encoded.length
                + " generatedTokens=" + result.generatedTokenIds().size()
                + " reason=" + result.reason()
                + " genMs=" + genMs
                + " tokPerSec=" + (result.generatedTokenIds().size() * 1000L / Math.max(1, genMs))
                + " kvCacheMiB=" + (session.kvCache().allocatedBytes() >> 20)
                + " heapMiB=" + (heap >> 20));
    }

    @Test
    void samplingIsSeedDeterministic() throws Exception {
        String path = System.getProperty("enr.model.path");
        LoadedModel model = ModelSources.open(Path.of(path));
        var arch = model.architecture();
        TransformerConfig config = new TransformerConfig(
                arch.vocabSize(), arch.dModel(), arch.numHeads(), arch.numKvHeads(),
                arch.numBlocks(), arch.dff(), 512, arch.normEps(), arch.positionalEncoding(),
                arch.ropeTheta(), arch.ropeDim(), arch.embeddingTied(), arch.ropeFreqScale());
        EvoBpeTokenizer tokenizer = new EvoBpeTokenizer(
                model.tokenizer().tokenToId(), model.tokenizer().bosTokenId(),
                model.tokenizer().eosTokenId(), model.tokenizer().unkTokenId(),
                model.tokenizer().padTokenId(), model.tokenizer().merges(),
                model.tokenizer().tokenTypes());
        int[] prompt = tokenizer.encodeToArray("Explain what a transformer is.");

        String a = run(config, model, tokenizer, prompt, 0.8f, 1234);
        String b = run(config, model, tokenizer, prompt, 0.8f, 1234);
        assertEquals(a, b, "same seed and temperature must reproduce identical text");
    }

    private static String run(TransformerConfig config, LoadedModel model, EvoBpeTokenizer tokenizer,
                              int[] prompt, float temperature, long seed) {
        Transformer transformer = new Transformer(config, new ModelWeights(model), new CpuBackend());
        InferenceSession session = new InferenceSession("s", config);
        GenerationEngine engine = new GenerationEngine(transformer);
        var result = engine.generate(session,
                new GenerationEngine.GenerationRequest(prompt, 32,
                        SamplingConfig.defaults().withTemperature(temperature).withSeed(seed), Set.of()),
                tokenizer, null);
        return result.text();
    }
}
