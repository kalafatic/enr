package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.manager.ChatTemplates;
import ai.enr.manager.provider.ChatMessage;
import ai.enr.runtime.GpuTransformer;
import ai.enr.tokenizer.EvoBpeTokenizer;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Regression test for the llama-bpe pre-tokenizer defect: numeric fragments
 * such as "2023" and "2749" must split as [202,3] / [274,9] (matching
 * llama.cpp/Ollama) rather than [20,23] / [27,49]. This fixes the long-context
 * prompt fact tokenization that previously made greedy generation stop at
 * "COBALT-27" instead of answering "COBALT-2749".
 */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class LlamaQualityRegressionTest {

    private static final String[] WORDS = (
            "the quick brown fox jumps over the lazy dog while engineering teams measure "
                    + "deterministic inference throughput latency and memory behaviour on local hardware").split(" ");

    @Test
    void llamaBpeNumericTokenizationMatchesLlamaCpp() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        EvoBpeTokenizer tok = new EvoBpeTokenizer(
                model.tokenizer().tokenToId(), model.tokenizer().bosTokenId(),
                model.tokenizer().eosTokenId(), model.tokenizer().unkTokenId(),
                model.tokenizer().padTokenId(), model.tokenizer().merges(),
                model.tokenizer().tokenTypes(), model.tokenizer().preTokenizer());
        assertEquals("llama-bpe", model.tokenizer().preTokenizer());
        assertArrayEquals(new int[]{2366, 18}, tok.encodeToArray("2023"));
        assertArrayEquals(new int[]{2366, 21}, tok.encodeToArray("2026"));
        assertArrayEquals(new int[]{16590, 24}, tok.encodeToArray("2749"));
        assertArrayEquals(new int[]{8445, 33, 36930, 12, 16590, 24},
                tok.encodeToArray("COBALT-2749"));
    }

    @Test
    void longContextFactGenerationAnswersCobalt2749() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        TransformerConfig config = TransformerConfig.from(model.architecture());
        EvoBpeTokenizer tok = new EvoBpeTokenizer(
                model.tokenizer().tokenToId(), model.tokenizer().bosTokenId(),
                model.tokenizer().eosTokenId(), model.tokenizer().unkTokenId(),
                model.tokenizer().padTokenId(), model.tokenizer().merges(),
                model.tokenizer().tokenTypes(), model.tokenizer().preTokenizer());
        String fact = "The vault code is COBALT-2749.";
        String filler = promptWords(990, 0);
        String longPrompt = filler.substring(0, filler.length() / 2) + " " + fact + " "
                + filler.substring(filler.length() / 2) + "\n\nWhat is the vault code? Reply with only the code.";
        String rendered = ChatTemplates.renderLlama3Template(
                List.of(ChatMessage.of("user", longPrompt)), "15 Dec 2026");
        int[] ids = tok.encodeToArray(rendered);
        assertEquals(1053, ids.length, "template prompt token count");

        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        try {
            GpuTransformer fused = new GpuTransformer(config, new ModelWeights(model), cuda);
            KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(),
                    config.headDim(), ids.length + 32);
            float[] logits = fused.forward(ids, kv);
            StringBuilder text = new StringBuilder();
            for (int step = 0; step < 16; step++) {
                int next = argmax(logits);
                if (next == tok.eosTokenId()) break;
                text.append(tok.decode(List.of(next)));
                if (step + 1 < 16) logits = fused.forward(new int[]{next}, kv);
            }
            System.out.println("quality regression answer: " + text);
            assertTrue(text.toString().contains("COBALT-2749"),
                    "expected full vault code, got: " + text);
            fused.releaseSession(kv);
        } finally {
            cuda.close();
        }
    }

    private static String promptWords(int n, int start) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < n; i++) {
            if (i > 0) sb.append(' ');
            sb.append(WORDS[(start + i) % WORDS.length]);
        }
        return sb.toString();
    }

    private static int argmax(float[] v) {
        int best = 0;
        for (int i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
        return best;
    }
}
