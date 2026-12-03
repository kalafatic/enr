package ai.enr.inference;

import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.tokenizer.EvoBpeTokenizer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tokenizer correctness for real llama/gpt2 byte-level BPE models (gated by
 * {@code -Denr.model.path}). Verifies lossless encode/decode round-trips and
 * that spaces are represented via the bytes_to_unicode space marker rather
 * than being dropped to the unknown token.
 */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class TokenizerDebugTest {

    @Test
    void bpeRoundTripsRealVocab() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        var tok = model.tokenizer();
        EvoBpeTokenizer t = new EvoBpeTokenizer(
                tok.tokenToId(), tok.bosTokenId(), tok.eosTokenId(), tok.unkTokenId(),
                tok.padTokenId(), tok.merges(), tok.tokenTypes());

        String prompt = "Write a Python function that computes the n-th Fibonacci number iteratively.";
        int[] ids = t.encodeToArray(prompt);
        String decoded = t.decode(java.util.Arrays.stream(ids).boxed().toList());
        assertEquals(prompt, decoded, "byte-level BPE must round-trip losslessly");
        // No token should be the unknown token for plain ASCII input.
        for (int id : ids) {
            assertNotEquals(tok.unkTokenId(), id, "ASCII prompt must not produce unknown tokens");
        }
    }
}
