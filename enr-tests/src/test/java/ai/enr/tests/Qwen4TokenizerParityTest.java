package ai.enr.tests;

import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.gguf.GgufReader;
import ai.enr.tokenizer.EvoBpeTokenizer;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tokenizer parity for the real Qwen4 GGUF ({@code tokenizer.ggml.pre=qwen4})
 * against llama.cpp {@code llama-tokenize}: qwen35 pre-tokenizer split,
 * ignore_merges exact-word emission, single-digit numbers, combining marks,
 * punctuation/whitespace runs and ChatML control tokens.
 */
@EnabledIfSystemProperty(named = "enr.qwen4.path", matches = ".+")
class Qwen4TokenizerParityTest {

    @Test
    void matchesUpstreamLlamaTokenize() throws Exception {
        Path path = Path.of(System.getProperty("enr.qwen4.path"));
        Assumptions.assumeTrue(Files.exists(path), "Qwen4 GGUF not present");
        LoadedModel model = new GgufReader().read(path, false);
        EvoBpeTokenizer tok = new EvoBpeTokenizer(
                model.tokenizer().tokenToId(), model.tokenizer().bosTokenId(),
                model.tokenizer().eosTokenId(), model.tokenizer().unkTokenId(),
                model.tokenizer().padTokenId(), model.tokenizer().merges(),
                model.tokenizer().tokenTypes(), model.tokenizer().preTokenizer());
        assertEquals("qwen4", model.tokenizer().preTokenizer());

        assertTokens(tok, "The capital of France is",
                List.of(760, 6511, 314, 9338, 369));
        assertTokens(tok, "  leading  and   multiple spaces",
                List.of(220, 6187, 220, 321, 256, 5081, 12258));
        assertTokens(tok, "don't I'm we'll they've you're I'd",
                List.of(14572, 914, 353, 2688, 567, 3172, 781, 2908, 488, 2224, 353, 4035));
        assertTokens(tok, "A1B2C3 x86_64 42",
                List.of(32, 16, 33, 17, 34, 18, 830, 23, 21, 62, 21, 19, 220, 19, 17));
        assertTokens(tok, "e\u0301 combining", List.of(68, 52033, 33041));
        assertTokens(tok, "你好，世界！", List.of(109266, 3709, 96748, 6115));
        assertTokens(tok, "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
                List.of(248045, 846, 198, 12675, 248046, 198, 248045, 74455, 198));
    }

    private static void assertTokens(EvoBpeTokenizer tok, String text, List<Integer> expected) {
        List<Integer> got = tok.encode(text);
        assertEquals(expected, got, "tokens for " + text + " got=" + Arrays.toString(got.toArray()));
    }
}
