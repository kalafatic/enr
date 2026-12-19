package ai.enr.tests;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonValue;
import ai.enr.inference.sample.Sampler;
import ai.enr.inference.sample.SamplingConfig;
import ai.enr.manager.ChatTemplates;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.EnrConfigLoader;
import ai.enr.manager.provider.ChatMessage;
import ai.enr.runtime.EnrRuntime;
import org.junit.jupiter.api.Test;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * CPU-level unit tests for remediation behaviors that do not require the
 * Llama CUDA model: chat-template date policy, config parsing, raw API sampling
 * option propagation/validation, and sampler behavior for each parameter.
 */
class RemediationUnitTest {

    @Test
    void llama3DefaultTemplateOmitsClockDependentTodayDate() {
        String prompt = ChatTemplates.renderLlama3Template(
                List.of(ChatMessage.of("user", "What is 2+2?")), null);
        assertEquals(
                "<|begin_of_text|>"
                        + "<|start_header_id|>system<|end_header_id|>\n\n"
                        + "Cutting Knowledge Date: December 2023\n\n"
                        + "<|eot_id|>"
                        + "<|start_header_id|>user<|end_header_id|>\n\nWhat is 2+2?<|eot_id|>"
                        + "<|start_header_id|>assistant<|end_header_id|>\n\n",
                prompt);
        assertFalse(prompt.contains("Today Date:"), "default template must not inject Today Date");
        String explicit = ChatTemplates.renderLlama3Template(
                List.of(ChatMessage.of("user", "What is 2+2?")), "18 Dec 2026");
        assertTrue(explicit.contains("Today Date: 18 Dec 2026\n\n"),
                "explicit date remains supported");
    }

    @Test
    void llama3DatePolicyIsConfigurableAndDefaultsOff() throws Exception {
        EnrConfig defaults = EnrConfig.defaults();
        assertEquals("off", defaults.llama3ChatDate());
        assertEquals("auto", EnrConfig.builder().llama3ChatDate("auto").build().llama3ChatDate());
        assertEquals("18 Dec 2026",
                EnrConfig.builder().llama3ChatDate("18 Dec 2026").build().llama3ChatDate());
        EnrConfig loaded = EnrConfigLoader.load(
                Json.parseObject("{\"runtime\":{\"llama3_chat_date\":\"auto\"}}"));
        assertEquals("auto", loaded.llama3ChatDate());
        EnrConfig loadedDefault = EnrConfigLoader.load(Json.parseObject("{\"runtime\":{}}"));
        assertEquals("off", loadedDefault.llama3ChatDate());
    }

    @Test
    void rawApiSamplingParametersPropagateToSamplingConfig() throws Exception {
        Method parse = Class.forName("ai.enr.server.ApiHandlers")
                .getDeclaredMethod("parseOptions", JsonValue.class);
        parse.setAccessible(true);
        JsonValue body = Json.parse(
                "{\"model\":\"m\",\"prompt\":\"p\",\"max_tokens\":32,"
                        + "\"temperature\":0.7,\"top_p\":0.8,\"top_k\":17,"
                        + "\"repeat_penalty\":1.2,\"frequency_penalty\":0.15,"
                        + "\"presence_penalty\":0.25,\"seed\":42,"
                        + "\"stop_token_ids\":[7,9],\"session_id\":\"s1\","
                        + "\"timeout_seconds\":90}");
        EnrRuntime.InferenceOptions opts = (EnrRuntime.InferenceOptions) parse.invoke(null, body);
        assertEquals(32, opts.maxTokens());
        SamplingConfig s = opts.sampling();
        assertEquals(0.7f, s.temperature(), 1e-6f);
        assertEquals(0.8f, s.topP(), 1e-6f);
        assertEquals(17, s.topK());
        assertEquals(1.2f, s.repeatPenalty(), 1e-6f);
        assertEquals(0.15f, s.frequencyPenalty(), 1e-6f);
        assertEquals(0.25f, s.presencePenalty(), 1e-6f);
        assertEquals(42L, s.seed());
        assertEquals(java.util.Set.of(7, 9), opts.stopTokenIds());
        assertEquals("s1", opts.sessionId());
        assertEquals(90, opts.timeoutSeconds());
    }

    @Test
    void rawApiRejectsUnsupportedAndMalformedSamplingParameters() throws Exception {
        Method parse = Class.forName("ai.enr.server.ApiHandlers")
                .getDeclaredMethod("parseOptions", JsonValue.class);
        parse.setAccessible(true);
        String[] invalid = {
                "{\"typical_p\":0.9}",
                "{\"stop\":[\"END\"]}",
                "{\"top_p\":1.5}",
                "{\"top_k\":-1}",
                "{\"repeat_penalty\":0}",
                "{\"temperature\":-0.1}",
                "{\"top_p\":\"high\"}",
                "{\"seed\":\"abc\"}",
                "{\"stop_token_ids\":\"1\"}",
                "{\"frequency_penalty\":\"x\"}"
        };
        for (String json : invalid) {
            InvocationTargetException ex = assertThrows(InvocationTargetException.class,
                    () -> parse.invoke(null, Json.parse(json)), "should reject: " + json);
            assertInstanceOf(IllegalArgumentException.class, ex.getCause(),
                    "wrong error type for " + json + ": " + ex.getCause());
        }
    }

    @Test
    void samplerAppliesRepeatPenalty() {
        float[] logits = {10f, 9f, 1f};
        Sampler plain = new Sampler(new SamplingConfig(0f, 1f, 0, 1f, 0f, 0f, 42L));
        assertEquals(0, plain.sample(logits, List.of(0)));
        Sampler penalized = new Sampler(new SamplingConfig(0f, 1f, 0, 2f, 0f, 0f, 42L));
        assertEquals(1, penalized.sample(logits, List.of(0)),
                "repeat penalty must change greedy selection");
    }

    @Test
    void samplerAppliesFrequencyAndPresencePenalties() {
        float[] logits = {10f, 9f, 1f};
        Sampler pred = new Sampler(new SamplingConfig(0f, 1f, 0, 1f, 0.5f, 0.2f, 42L));
        assertEquals(1, pred.sample(logits, List.of(0, 0)));
        Sampler plain = new Sampler(new SamplingConfig(0f, 1f, 0, 1f, 0f, 0f, 42L));
        assertEquals(0, plain.sample(logits, List.of(0, 0)));
    }

    @Test
    void samplerAppliesTopKAndTopPToDistribution() {
        float[] logits = {5f, 4f, 0f};
        // top_k=1 always selects the highest-logit token.
        for (long seed = 0; seed < 20; seed++) {
            Sampler top1 = new Sampler(new SamplingConfig(1f, 1f, 1, 1f, 0f, 0f, seed));
            assertEquals(0, top1.sample(logits, List.of()), "top_k=1 seed=" + seed);
        }
        boolean topKChanges = false;
        boolean topPChanges = false;
        for (long seed = 0; seed < 100 && !(topKChanges && topPChanges); seed++) {
            int topK1 = new Sampler(new SamplingConfig(1f, 1f, 1, 1f, 0f, 0f, seed))
                    .sample(logits, List.of());
            int topK3 = new Sampler(new SamplingConfig(1f, 1f, 3, 1f, 0f, 0f, seed))
                    .sample(logits, List.of());
            int unrestricted = new Sampler(new SamplingConfig(1f, 1f, 0, 1f, 0f, 0f, seed))
                    .sample(logits, List.of());
            int topP01 = new Sampler(new SamplingConfig(1f, 0.1f, 0, 1f, 0f, 0f, seed))
                    .sample(logits, List.of());
            if (topK1 != topK3) topKChanges = true;
            if (unrestricted != 0 && topP01 == 0) topPChanges = true;
            if (topP01 != 0) fail("top_p=0.1 should keep only the dominant token");
        }
        assertTrue(topKChanges, "top_k=0 distribution must be able to select non-top token");
        assertTrue(topPChanges, "top_p cutoff must change selection versus unrestricted distribution");
    }
}
