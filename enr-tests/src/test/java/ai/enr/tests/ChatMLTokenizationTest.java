package ai.enr.tests;

import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.tokenizer.EvoBpeTokenizer;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Verifies that ChatML control tokens encode to their single special-token ids
 * on a real, loadable model. Skips when the model is an unsupported architecture
 * or has no ChatML template (e.g. Qwen3.5/MiMo hybrids, which ENR does not run).
 */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class ChatMLTokenizationTest {

    @Test
    void chatMlControlTokensEncodeAsSingleIds() throws Exception {
        LoadedModel model;
        try {
            model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        } catch (Exception e) {
            Assumptions.assumeTrue(false, "model not loadable (unsupported architecture?): " + e.getMessage());
            return;
        }
        Integer imStartId = model.tokenizer().tokenToId().get("<|im_start|>");
        Assumptions.assumeTrue(imStartId != null, "model has no ChatML <|im_start|> token");
        EvoBpeTokenizer t = new EvoBpeTokenizer(
                model.tokenizer().tokenToId(), model.tokenizer().bosTokenId(),
                model.tokenizer().eosTokenId(), model.tokenizer().unkTokenId(),
                model.tokenizer().padTokenId(), model.tokenizer().merges(),
                model.tokenizer().tokenTypes(),
                model.tokenizer().preTokenizer());
        int[] ids = t.encodeToArray("<|im_start|>");
        assertEquals(1, ids.length, "control token must encode to a single token");
        assertEquals((int) imStartId, ids[0], "must map to the special <|im_start|> id");
    }
}
