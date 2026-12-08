package ai.enr.inference;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.inference.sample.SamplingConfig;
import ai.enr.inference.session.InferenceSession;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.tokenizer.EvoBpeTokenizer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

/** Qwen3 real-model generation with the Qwen3 chat template (gated). */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class Qwen3TemplateTest {

    private static final String TEMPLATE =
            "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
            + "<|im_start|>user\nWrite a haiku about winter.<|im_end|>\n"
            + "<|im_start|>assistant\n";

    @Test
    void qwen3GeneratesWithChatTemplate() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        var arch = model.architecture();
        assertEquals("qwen3", arch.family(), "expected a Qwen3 model");
        TransformerConfig config = new TransformerConfig(
                arch.vocabSize(), arch.dModel(), arch.numHeads(), arch.numKvHeads(),
                arch.numBlocks(), arch.dff(), 256, arch.normEps(), arch.positionalEncoding(),
                arch.ropeTheta(), arch.ropeDim(), arch.embeddingTied(), arch.ropeFreqScale());
        EvoBpeTokenizer t = new EvoBpeTokenizer(
                model.tokenizer().tokenToId(), model.tokenizer().bosTokenId(),
                model.tokenizer().eosTokenId(), model.tokenizer().unkTokenId(),
                model.tokenizer().padTokenId(), model.tokenizer().merges(),
                model.tokenizer().tokenTypes());
        int[] prompt = t.encodeToArray(TEMPLATE);
        int bos = t.bosTokenId() >= 0 ? t.bosTokenId() : 1;
        int[] withBos = new int[prompt.length + 1];
        withBos[0] = bos;
        System.arraycopy(prompt, 0, withBos, 1, prompt.length);
        prompt = withBos;
        Transformer tr = new Transformer(config, new ModelWeights(model), new CpuBackend());
        var session = new InferenceSession("q3", config);
        var result = new GenerationEngine(tr).generate(session,
                new GenerationEngine.GenerationRequest(prompt, Integer.getInteger("enr.max.tokens", 24),
                        SamplingConfig.defaults().withTemperature(0.0f), Set.of()), t, null);
        assertNotEquals(GenerationEngine.TerminationReason.ERROR, result.reason());
        System.out.println("=== QWEN3 OUTPUT ===");
        System.out.println(result.text());
        System.out.println("=== END ===");
        assertFalse(result.text().isBlank(), "expected non-empty output");
    }
}
