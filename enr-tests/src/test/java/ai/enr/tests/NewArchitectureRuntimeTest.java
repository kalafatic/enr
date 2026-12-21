package ai.enr.tests;

import ai.enr.inference.NemotronHTransformer;
import ai.enr.inference.Transformer;
import ai.enr.inference.sample.SamplingConfig;
import ai.enr.runtime.EnrRuntime;
import ai.enr.runtime.ModelInstance;
import ai.enr.runtime.RuntimeConfig;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Production-runtime integration for the new executor/adapter paths:
 * adapter-driven executor selection, SentencePiece/GPT2 tokenization, and
 * generation through {@link EnrRuntime}.
 */
class NewArchitectureRuntimeTest {

    @Test
    void gemma3GeneratesThroughEnrRuntime() throws Exception {
        verify("enr.gemma3.path", "<bos>The capital of France is", 9079, Transformer.class);
    }

    @Test
    void phi2GeneratesThroughEnrRuntime() throws Exception {
        verify("enr.phi2.path", "The capital of France is", 6342, Transformer.class);
    }

    @Test
    void nemotronHGeneratesThroughEnrRuntime() throws Exception {
        verify("enr.nemotronh.path", "<s>The capital of France is", 6993, NemotronHTransformer.class);
    }

    private static void verify(String property, String prompt, int expectedToken,
                               Class<? extends Transformer> executor) throws Exception {
        String value = System.getProperty(property);
        Assumptions.assumeTrue(value != null && !value.isBlank(), property + " not configured");
        Path path = Path.of(value);
        Assumptions.assumeTrue(Files.exists(path), "missing model " + path);
        RuntimeConfig config = RuntimeConfig.builder()
                .preferredBackend("cpu")
                .defaultMaxTokens(1)
                .requestTimeoutSeconds(900)
                .build();
        EnrRuntime runtime = new EnrRuntime(config);
        try {
            ModelInstance model = runtime.loadModel(path, "cpu");
            assertTrue(executor.isInstance(model.transformer()),
                    "unexpected executor: " + model.transformer().getClass());
            var options = new EnrRuntime.InferenceOptions(1, SamplingConfig.defaults(),
                    Set.of(), null, 900);
            var result = runtime.infer(model.id(), prompt, options, null);
            System.out.printf("runtime %s token=%s text=%s reason=%s%n",
                    model.loadedModel().architecture().family(), result.tokenIds(),
                    result.text(), result.reason());
            assertFalse(result.failed(), "runtime inference failed: " + result.error());
            assertEquals(1, result.tokenIds().size());
            assertEquals(expectedToken, result.tokenIds().get(0).intValue());
            assertEquals(0L, model.vramBytes());
        } finally {
            runtime.shutdown();
        }
    }
}
