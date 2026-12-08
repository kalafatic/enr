package ai.enr.tests;

import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Web "Test model" action: exercises the exact {@code POST /api/v1/chat}
 * request the control-center UI sends — a system message plus a user message,
 * with temperature/top_p/top_k/max_tokens — and confirms native generation.
 */
class ModelTestActionTest extends ManagerTestBase {

    @Test
    void chatAcceptsSystemPromptAndSamplingParams() throws Exception {
        importTinyEvo("tiny-evo");

        JsonObject request = new JsonObject();
        request.put("model", "tiny-evo");
        request.put("stream", false);
        JsonArray messages = new JsonArray();
        JsonObject system = new JsonObject();
        system.put("role", "system");
        system.put("content", "You are a helpful assistant.");
        JsonObject user = new JsonObject();
        user.put("role", "user");
        user.put("content", "hi");
        messages.add(system);
        messages.add(user);
        request.put("messages", messages);
        request.put("temperature", 0.0);
        request.put("max_tokens", 8);
        request.put("top_p", 0.9);
        request.put("top_k", 40);

        JsonObject response = client.postJson("/api/v1/chat", request);
        assertFalse(response.has("error"), "unexpected error response: " + response);
        assertEquals("tiny-evo", response.getString("model", ""));
        assertTrue(response.has("content"), "expected a content field in: " + response);
        assertTrue(response.getInt("prompt_tokens", 0) > 0, "prompt must be tokenized");
    }

    @Test
    void chatGeneratesContentNatively() throws Exception {
        importTinyEvo("tiny-evo");

        JsonObject request = new JsonObject();
        request.put("model", "tiny-evo");
        request.put("stream", false);
        JsonArray messages = new JsonArray();
        JsonObject user = new JsonObject();
        user.put("role", "user");
        user.put("content", "hi");
        messages.add(user);
        request.put("messages", messages);
        request.put("temperature", 0.0);
        request.put("max_tokens", 8);

        JsonObject response = client.postJson("/api/v1/chat", request);
        assertFalse(response.has("error"), "unexpected error response: " + response);
        assertTrue(response.getString("content", "").length() > 0,
                "expected generated content in: " + response);
    }
}
