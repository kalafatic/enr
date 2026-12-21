package ai.enr.tests;

import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.gguf.GgufReader;
import ai.enr.tokenizer.EvoBpeTokenizer;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tokenizer parity checks against llama.cpp for the real verification models
 * (gated by the same artifact properties as the real-model inference tests).
 */
class RealModelTokenizerParityTest {

    @Test
    void allConfiguredRealModelsTokenizePromptLikeLlamaCpp() throws Exception {
        record Case(String prop, int[] expected, String decoded) {
        }
        List<Case> cases = List.of(
                new Case("enr.gemma3.path", new int[]{818, 5279, 529, 7001, 563},
                        "The capital of France is"),
                new Case("enr.gemma.path", new int[]{714, 6037, 576, 6081, 603},
                        " The capital of France is"),
                new Case("enr.gemma2.path", new int[]{651, 6037, 576, 6081, 603},
                        "The capital of France is"),
                new Case("enr.phi2.path", new int[]{464, 3139, 286, 4881, 318},
                        "The capital of France is"),
                new Case("enr.phi3.path", new int[]{450, 7483, 310, 3444, 338},
                        " The capital of France is"),
                new Case("enr.nemotron.path", new int[]{1401, 5614, 1299, 6451, 1336},
                        " The capital of France is"),
                new Case("enr.nemotronh.path", new int[]{1784, 8961, 1307, 5498, 1395},
                        "The capital of France is"),
                new Case("enr.deepseekv1.path", new int[]{549, 6077, 280, 7239, 317},
                        "The capital of France is"),
                new Case("enr.llama.path", new int[]{791, 6864, 315, 9822, 374},
                        "The capital of France is"),
                new Case("enr.qwen2.path", new int[]{785, 6722, 315, 9625, 374},
                        "The capital of France is"),
                new Case("enr.qwen3.path", new int[]{785, 6722, 315, 9625, 374},
                        "The capital of France is"));
        int executed = 0;
        for (Case c : cases) {
            String value = System.getProperty(c.prop());
            if (value == null || value.isBlank()) continue;
            Path path = Path.of(value);
            if (!Files.exists(path)) continue;
            LoadedModel model = new GgufReader().read(path, false);
            EvoBpeTokenizer tok = new EvoBpeTokenizer(
                    model.tokenizer().tokenToId(), model.tokenizer().bosTokenId(),
                    model.tokenizer().eosTokenId(), model.tokenizer().unkTokenId(),
                    model.tokenizer().padTokenId(), model.tokenizer().merges(),
                    model.tokenizer().tokenTypes(), model.tokenizer().preTokenizer(),
                    model.tokenizer().addSpacePrefix());
            int[] encoded = tok.encodeToArray("The capital of France is");
            assertArrayEquals(c.expected(), encoded, model.architecture().family() + " tokens");
            List<Integer> ids = new java.util.ArrayList<>();
            for (int id : encoded) ids.add(id);
            assertEquals(c.decoded(), tok.decode(ids), model.architecture().family() + " decode");
            executed++;
        }
        Assumptions.assumeTrue(executed > 0, "no real-model paths configured");
    }
}
