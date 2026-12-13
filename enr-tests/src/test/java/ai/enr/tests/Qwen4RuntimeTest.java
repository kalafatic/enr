package ai.enr.tests;

import ai.enr.inference.sample.SamplingConfig;
import ai.enr.runtime.EnrRuntime;
import ai.enr.runtime.ModelInstance;
import ai.enr.runtime.RuntimeConfig;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Qwen4 generation through the standard production runtime path:
 * EnrRuntime → ModelInstance → Qwen4Transformer → generation.
 */
@EnabledIfSystemProperty(named = "enr.qwen4.path", matches = ".+")
class Qwen4RuntimeTest {

    @Test
    void generatesThroughEnrRuntime() throws Exception {
        Path path = Path.of(System.getProperty("enr.qwen4.path"));
        Assumptions.assumeTrue(Files.exists(path), "Qwen4 GGUF not present");

        RuntimeConfig config = RuntimeConfig.builder()
                .preferredBackend("cpu")
                .defaultMaxTokens(4)
                .requestTimeoutSeconds(900)
                .build();
        EnrRuntime runtime = new EnrRuntime(config);
        try {
            ModelInstance model = runtime.loadModel(path, "cpu");
            assertTrue(model.transformer() instanceof ai.enr.inference.Qwen4Transformer,
                    "Qwen4 executor not selected: " + model.transformer().getClass());

            var options = new EnrRuntime.InferenceOptions(4, SamplingConfig.defaults(), Set.of(), null, 900);
            var result = runtime.infer(model.id(), "The capital of France is", options, null);
            System.out.println("qwen4 runtime text=" + result.text() + " tokens=" + result.tokenIds()
                    + " reason=" + result.reason() + " error=" + result.error());
            assertFalse(result.failed(), "runtime inference failed: " + result.error());
            assertEquals(4, result.tokenIds().size());
        } finally {
            runtime.shutdown();
        }
    }
}
