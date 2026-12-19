package ai.enr.inference;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.inference.sample.SamplingConfig;
import ai.enr.inference.session.InferenceSession;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import org.junit.jupiter.api.Test;

import java.nio.file.Path;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Verifies GenerationEngine's greedy fast-path dispatch: only temperature 0
 * with no active penalties uses Transformer.greedyToken/lastLogits; all other
 * sampling configurations continue to use forward()+Sampler; the public
 * lastLogits result and generated tokens remain identical.
 */
class GenerationGreedyFastPathTest {

    private static final Path TINY = Path.of("../enr-model-loader/src/test/resources/models/tiny-evo.gguf");

    private static final class FastFakeTransformer extends Transformer {
        int greedyCalls;
        float[] retainedLogits;

        FastFakeTransformer(LoadedModel model, TransformerConfig config) {
            super(config, new ModelWeights(model), new CpuBackend());
        }

        @Override
        public boolean supportsGreedyToken() {
            return true;
        }

        @Override
        public int greedyToken(int[] ids, KVCache kvCache) {
            greedyCalls++;
            retainedLogits = super.forward(ids, kvCache);
            return argmax(retainedLogits);
        }

        @Override
        public float[] lastLogits(KVCache kvCache) {
            return retainedLogits == null ? null : retainedLogits.clone();
        }

        private static int argmax(float[] v) {
            int best = 0;
            for (int i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
            return best;
        }
    }

    @Test
    void greedyFastPathOnlyForGreedyWithoutPenaltiesAndPreservesOutput() throws Exception {
        LoadedModel model = ModelSources.open(TINY);
        TransformerConfig config = TransformerConfig.from(model.architecture());
        Transformer reference = new Transformer(config, new ModelWeights(model), new CpuBackend());
        FastFakeTransformer fast = new FastFakeTransformer(model, config);
        var tokenizer = new ai.enr.tokenizer.EvoBpeTokenizer(
                model.tokenizer().tokenToId(), model.tokenizer().bosTokenId(),
                model.tokenizer().eosTokenId(), model.tokenizer().unkTokenId(),
                model.tokenizer().padTokenId());
        SamplingConfig greedy = new SamplingConfig(0f, 1f, 0, 1f, 0f, 0f, 42L);
        int[] prompt = {4, 3, 5};

        var baseline = new GenerationEngine(reference).generate(
                new InferenceSession("base", config),
                new GenerationEngine.GenerationRequest(prompt, 4, greedy, Set.of()),
                tokenizer, null);
        var fastResult = new GenerationEngine(fast).generate(
                new InferenceSession("fast", config),
                new GenerationEngine.GenerationRequest(prompt, 4, greedy, Set.of()),
                tokenizer, null);
        assertTrue(fast.greedyCalls > 0, "greedy fast path was not used");
        assertEquals(baseline.generatedTokenIds(), fastResult.generatedTokenIds());
        assertEquals(baseline.text(), fastResult.text());
        assertEquals(baseline.reason(), fastResult.reason());
        assertNotNull(fastResult.lastLogits(), "lastLogits must be preserved");
        assertArrayEquals(baseline.lastLogits(), fastResult.lastLogits(), 0.0f);

        // Greedy with an active repetition penalty must use the host Sampler
        // path because penalties need the full logits vector.
        SamplingConfig penalized = greedy.withRepeatPenalty(1.2f);
        fast.greedyCalls = 0;
        var penalizedResult = new GenerationEngine(fast).generate(
                new InferenceSession("pen", config),
                new GenerationEngine.GenerationRequest(prompt, 4, penalized, Set.of()),
                tokenizer, null);
        assertEquals(0, fast.greedyCalls, "penalized greedy must not use fast path");
        assertFalse(penalizedResult.generatedTokenIds().isEmpty());

        // Non-greedy sampling must use the host Sampler path unchanged.
        SamplingConfig sampled = greedy.withTemperature(0.8f).withSeed(7L);
        fast.greedyCalls = 0;
        var sampledResult = new GenerationEngine(fast).generate(
                new InferenceSession("sample", config),
                new GenerationEngine.GenerationRequest(prompt, 4, sampled, Set.of()),
                tokenizer, null);
        assertEquals(0, fast.greedyCalls, "non-greedy sampling must not use fast path");
        assertFalse(sampledResult.generatedTokenIds().isEmpty());
    }
}
