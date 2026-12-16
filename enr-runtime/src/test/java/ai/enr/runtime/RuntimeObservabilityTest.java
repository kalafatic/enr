package ai.enr.runtime;

import ai.enr.inference.GenerationEngine;
import ai.enr.inference.sample.SamplingConfig;
import org.junit.jupiter.api.Test;

import java.nio.file.Path;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

/** Verifies the observable tokenization/prefill/decode/TTFT metrics contract. */
class RuntimeObservabilityTest {

    private static final Path TINY = Path.of("../enr-model-loader/src/test/resources/models/tiny-evo.gguf");

    @Test
    void reportsTimingBreakdownAndRuntimeMetrics() throws Exception {
        RuntimeConfig config = RuntimeConfig.builder()
                .preferredBackend("cpu")
                .defaultMaxTokens(8)
                .requestTimeoutSeconds(60)
                .build();
        EnrRuntime runtime = new EnrRuntime(config);
        try {
            ModelInstance model = runtime.loadModel(TINY, "cpu");
            assertTrue(model.loadDurationMs() >= 0);
            var options = new EnrRuntime.InferenceOptions(8, SamplingConfig.defaults(),
                    Set.of(), null, 60);

            final int[] streamed = {0};
            var stream = runtime.inferStream(model.id(), "hello world", options,
                    (id, text) -> streamed[0]++);
            var result = stream.future().join();
            assertFalse(result.failed(), "stream failed: " + result.error());
            assertTrue(streamed[0] > 0);
            assertTrue(result.tokenizationMs() >= 0.0);
            assertTrue(result.prefillMs() >= 0.0);
            assertTrue(result.decodeMs() >= 0.0);
            assertTrue(result.ttftMs() >= result.tokenizationMs());

            var text = runtime.infer(model.id(), "hello again", options, null);
            assertFalse(text.failed());

            var metrics = runtime.metrics().toJson();
            assertTrue(metrics.getLong("total_requests", 0) >= 2);
            assertTrue(metrics.has("total_tokenization_ms"));
            assertTrue(metrics.has("total_prefill_ms"));
            assertTrue(metrics.has("total_decode_ms"));
            assertTrue(metrics.has("prefill_tokens_per_second"));
            assertTrue(metrics.has("decode_tokens_per_second"));
            assertTrue(metrics.has("tokenization_tokens_per_second"));

            var modelInfo = runtime.models().list().get(0);
            assertEquals(0L, modelInfo.transformer().sessionDeviceBytes());
        } finally {
            runtime.shutdown();
        }
    }
}
