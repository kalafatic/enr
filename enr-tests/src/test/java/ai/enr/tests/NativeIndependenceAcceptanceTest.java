package ai.enr.tests;

import ai.enr.core.json.JsonObject;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.EnrManager;
import ai.enr.server.EnrServer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Real end-to-end native-independence acceptance: proves ENR generates
 * meaningful text through the packaged HTTP runtime with Ollama and any
 * external inference process completely absent.
 *
 * <p>Gated by {@code -Denr.model.path} (an existing supported GGUF, e.g. a
 * Llama/Qwen GGUF). The test uses an isolated home with an empty Ollama models
 * directory and an unreachable Ollama endpoint, so it fails if ENR silently
 * falls back to Ollama, llama.cpp or any other external runtime.</p>
 */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class NativeIndependenceAcceptanceTest {

    private static final HttpClient http = HttpClient.newBuilder().build();

    private static final String ARITHMETIC_PROMPT =
            "What is 2 + 2? Answer with the number and one short explanatory sentence.";

    @Test
    void nativeInferenceIndependentOfOllama() throws Exception {
        Path modelBlob = Path.of(System.getProperty("enr.model.path"));
        assertTrue(Files.isRegularFile(modelBlob), "model not found: " + modelBlob);

        Path home = Files.createTempDirectory("enr-native-accept");
        Path modelsDir = home.resolve("models");
        Path dataDir = home.resolve("data");
        Files.createDirectories(modelsDir);
        Files.createDirectories(dataDir);

        // Expose the model as a native model file without copying multi-GB bytes.
        Path modelFile = modelsDir.resolve("accept.gguf");
        try {
            Files.createSymbolicLink(modelFile, modelBlob.toAbsolutePath());
        } catch (Exception e) {
            Files.copy(modelBlob, modelFile);
        }

        EnrConfig config = EnrConfig.builder()
                .host("127.0.0.1")
                .port(0)
                .dataDir(dataDir)
                .modelsDir(modelsDir)
                .modelDirectories(List.of(modelsDir))
                .logDir(dataDir.resolve("logs"))
                // Ollama is absent: empty models dir + unreachable endpoint.
                .ollamaModelsDir(home.resolve("no-ollama"))
                .modelProviders(ai.enr.core.json.Json.parseObject(
                        "{\"ollama.endpoint\":\"http://127.0.0.1:1\"}"))
                .preferredBackend("cpu")
                .defaultMaxTokens(64)
                .build();

        EnrManager manager = new EnrManager(config);
        EnrServer server = null;
        try {
            // Load the model through the native runtime.
            manager.runtime().loadModel(modelFile);
            server = new EnrServer(manager, "127.0.0.1", 0);
            server.start();
            String base = "http://127.0.0.1:" + server.port();

            // The native runtime must be the backend; Ollama must be unavailable.
            assertFalse(manager.backendManager().ollamaAvailable(),
                    "Ollama must be absent during this test");

            // 1. Non-streaming /api/generate.
            JsonObject gen = postJson(base + "/api/generate",
                    "{\"model\":\"accept\",\"prompt\":\"" + ARITHMETIC_PROMPT + "\","
                            + "\"stream\":false,\"options\":{\"num_predict\":24,\"temperature\":0}}");
            String genText = gen.getString("response", "");
            assertFalse(genText.isBlank(), "/api/generate returned empty content");
            assertTrue(gen.getInt("eval_count", 0) > 0, "no completion tokens generated");
            assertTrue(genText.contains("4"), "arithmetic answer must contain the number 4: " + genText);

            // 2. /api/chat non-streaming.
            JsonObject chat = postJson(base + "/api/chat",
                    "{\"model\":\"accept\",\"messages\":[{\"role\":\"user\",\"content\":\""
                            + ARITHMETIC_PROMPT + "\"}],\"stream\":false,"
                            + "\"options\":{\"num_predict\":24,\"temperature\":0}}");
            String chatText = chat.getObject("message").getString("content", "");
            assertFalse(chatText.isBlank(), "/api/chat returned empty content");

            // 3. /v1/completions.
            JsonObject completions = postJson(base + "/v1/completions",
                    "{\"model\":\"accept\",\"prompt\":\"" + ARITHMETIC_PROMPT + "\","
                            + "\"max_tokens\":24,\"temperature\":0}");
            String cmpText = completions.getArray("choices").getObject(0).getString("text", "");
            assertFalse(cmpText.isBlank(), "/v1/completions returned empty content");

            // 4. /v1/chat/completions.
            JsonObject openai = postJson(base + "/v1/chat/completions",
                    "{\"model\":\"accept\",\"messages\":[{\"role\":\"user\",\"content\":\""
                            + ARITHMETIC_PROMPT + "\"}],\"max_tokens\":24,\"temperature\":0}");
            String oaiText = openai.getArray("choices").getObject(0).getObject("message")
                    .getString("content", "");
            assertFalse(oaiText.isBlank(), "/v1/chat/completions returned empty content");

            // Native backend verification.
            JsonObject details = getJson(base + "/api/v1/catalog/models/accept");
            String backend = details.getString("backend", "");
            assertTrue("cpu".equals(backend) || "cuda".equals(backend),
                    "expected native backend, got: " + backend);

            System.out.println("NATIVE_ACCEPT backend=" + backend
                    + " promptTokens=" + gen.getInt("prompt_eval_count", -1)
                    + " completionTokens=" + gen.getInt("eval_count", -1)
                    + " response=[" + genText.substring(0, Math.min(80, genText.length())) + "]");
        } finally {
            if (server != null) {
                server.close();
            }
            manager.close();
        }
    }

    /**
     * Proves native streaming: the family SSE surface must deliver incremental
     * token events, a positive completion token count and a distinct finish
     * reason — never an empty response — with Ollama absent.
     */
    @Test
    void nativeStreamingIndependentOfOllama() throws Exception {
        Path modelBlob = Path.of(System.getProperty("enr.model.path"));
        assertTrue(Files.isRegularFile(modelBlob), "model not found: " + modelBlob);

        Path home = Files.createTempDirectory("enr-native-stream");
        Path modelsDir = home.resolve("models");
        Path dataDir = home.resolve("data");
        Files.createDirectories(modelsDir);
        Files.createDirectories(dataDir);
        Path modelFile = modelsDir.resolve("stream.gguf");
        try {
            Files.createSymbolicLink(modelFile, modelBlob.toAbsolutePath());
        } catch (Exception e) {
            Files.copy(modelBlob, modelFile);
        }

        EnrConfig config = EnrConfig.builder()
                .host("127.0.0.1")
                .port(0)
                .dataDir(dataDir)
                .modelsDir(modelsDir)
                .modelDirectories(List.of(modelsDir))
                .logDir(dataDir.resolve("logs"))
                .ollamaModelsDir(home.resolve("no-ollama"))
                .modelProviders(ai.enr.core.json.Json.parseObject(
                        "{\"ollama.endpoint\":\"http://127.0.0.1:1\"}"))
                .preferredBackend("cpu")
                .defaultMaxTokens(32)
                .build();

        EnrManager manager = new EnrManager(config);
        EnrServer server = null;
        try {
            manager.runtime().loadModel(modelFile);
            server = new EnrServer(manager, "127.0.0.1", 0);
            server.start();
            String base = "http://127.0.0.1:" + server.port();

            String body = "{\"model\":\"stream\",\"messages\":[{\"role\":\"user\",\"content\":\""
                    + ARITHMETIC_PROMPT + "\"}],\"maxTokens\":16,\"temperature\":0}";
            HttpResponse<String> response = http.send(HttpRequest.newBuilder()
                            .uri(URI.create(base + "/enr/v1/chat/stream"))
                            .header("Content-Type", "application/json")
                            .POST(HttpRequest.BodyPublishers.ofString(body)).build(),
                    HttpResponse.BodyHandlers.ofString());
            assertEquals(200, response.statusCode(), response.body());

            java.util.List<String> tokens = new java.util.ArrayList<>();
            int completionTokens = -1;
            String finish = "";
            boolean sawTerminalDone = false;
            for (String line : response.body().split("\n")) {
                String trimmed = line.trim();
                if (trimmed.startsWith("data: ")) {
                    String json = trimmed.substring(6).trim();
                    ai.enr.core.json.JsonObject obj = ai.enr.core.json.Json.parseObject(json);
                    String chunk = obj.getString("chunk", "");
                    if (!chunk.isEmpty()) {
                        tokens.add(chunk);
                    }
                    if (obj.getBoolean("done", false)) {
                        sawTerminalDone = true;
                    }
                    // Terminal summary frame carries the counts and finish reason.
                    if (obj.has("completionTokens") && obj.has("finishReason")) {
                        completionTokens = obj.getInt("completionTokens", -1);
                        finish = obj.getString("finishReason", "");
                    }
                }
            }
            assertFalse(tokens.isEmpty(), "stream must deliver incremental token events");
            assertTrue(sawTerminalDone, "stream must emit the terminal done event");
            assertTrue(completionTokens > 0, "stream must report a positive completion token count");
            assertEquals("length", finish,
                    "maxTokens truncation must report finish reason 'length', got '" + finish + "'");
            System.out.println("NATIVE_STREAM completionTokens=" + completionTokens
                    + " eventCount=" + tokens.size() + " finish=" + finish);
        } finally {
            if (server != null) {
                server.close();
            }
            manager.close();
        }
    }

    private static JsonObject postJson(String url, String body) throws Exception {
        HttpResponse<String> response = http.send(HttpRequest.newBuilder()
                        .uri(URI.create(url))
                        .header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString(body)).build(),
                HttpResponse.BodyHandlers.ofString());
        assertEquals(200, response.statusCode(), "HTTP error: " + response.body());
        return ai.enr.core.json.Json.parseObject(response.body());
    }

    private static JsonObject getJson(String url) throws Exception {
        HttpResponse<String> response = http.send(HttpRequest.newBuilder()
                        .uri(URI.create(url)).GET().build(),
                HttpResponse.BodyHandlers.ofString());
        assertEquals(200, response.statusCode(), "HTTP error: " + response.body());
        return ai.enr.core.json.Json.parseObject(response.body());
    }
}
