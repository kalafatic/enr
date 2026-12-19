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

/** Request-level stop token ids terminate with STOP_TOKEN (not EOS_REACHED). */
class GenerationStopTokenTest {

    private static final Path TINY = Path.of("../enr-model-loader/src/test/resources/models/tiny-evo.gguf");

    @Test
    void stopTokenIdReportsStopTokenTermination() throws Exception {
        LoadedModel model = ModelSources.open(TINY);
        TransformerConfig config = TransformerConfig.from(model.architecture());
        Transformer transformer = new Transformer(config, new ModelWeights(model), new CpuBackend());
        var tokenizer = new ai.enr.tokenizer.EvoBpeTokenizer(
                model.tokenizer().tokenToId(), model.tokenizer().bosTokenId(),
                model.tokenizer().eosTokenId(), model.tokenizer().unkTokenId(),
                model.tokenizer().padTokenId());
        SamplingConfig greedy = new SamplingConfig(0f, 1f, 0, 1f, 0f, 0f, 42L);
        int[] prompt = {4, 3, 5};

        var baseline = new GenerationEngine(transformer).generate(
                new InferenceSession("baseline", config),
                new GenerationEngine.GenerationRequest(prompt, 1, greedy, Set.of()),
                tokenizer, null);
        assertNotEquals(GenerationEngine.TerminationReason.ERROR, baseline.reason());
        assertFalse(baseline.generatedTokenIds().isEmpty());
        int firstToken = baseline.generatedTokenIds().get(0);
        assertNotEquals(tokenizer.eosTokenId(), firstToken,
                "fixture must not emit EOS first for this test");

        java.util.List<Integer> emitted = new java.util.ArrayList<>();
        var stopped = new GenerationEngine(transformer).generate(
                new InferenceSession("stopped", config),
                new GenerationEngine.GenerationRequest(prompt, 8, greedy, Set.of(firstToken)),
                tokenizer, (tokenId, piece) -> emitted.add(tokenId));
        assertEquals(GenerationEngine.TerminationReason.STOP_TOKEN, stopped.reason());
        assertEquals(1, stopped.generatedTokenIds().size());
        assertEquals(firstToken, stopped.generatedTokenIds().get(0));
        assertTrue(emitted.isEmpty(),
                "stop token must terminate before its text is emitted: " + emitted);
        String stopText = tokenizer.tokenText(firstToken);
        if (!stopText.isEmpty()) {
            assertFalse(stopped.text().contains(stopText),
                    "stop token text leaked into output: " + stopped.text());
        }
    }
}
