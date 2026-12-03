package ai.enr.tests;

import ai.enr.client.EnrClient;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.EnrManager;
import ai.enr.manager.backend.BackendManager;
import ai.enr.server.EnrServer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Dual inference runtime scenarios (A–D) plus native embeddings and sampling.
 * Uses a real local GGUF (tiny-evo) for native inference and a mock Ollama
 * server for backend discovery/failover — no external inference runtime.
 */
class DualBackendTest {

    private static final Path FIXTURES =
            Path.of("../enr-model-loader/src/test/resources/models").toAbsolutePath();

    @TempDir
    Path tempDir;

    private final List<AutoCloseable> closables = new ArrayList<>();

    /** Fixture: an Ollama mock, an EnrManager and an HTTP server for one scenario. */
    private record Boot(MockServers.OllamaMock ollama, EnrManager manager, EnrServer server,
                        EnrClient client) {
    }

    @BeforeEach
    void reset() {
        closables.clear();
    }

    @AfterEach
    void tearDown() {
        for (int i = closables.size() - 1; i >= 0; i--) {
            try {
                closables.get(i).close();
            } catch (Exception ignored) {
            }
        }
    }

    private Boot boot(boolean ollamaAvailable, String... ollamaModels) throws Exception {
        MockServers.OllamaMock ollama = new MockServers.OllamaMock();
        ollama.available = ollamaAvailable;
        for (String model : ollamaModels) {
            ollama.installed.add(model);
        }
        closables.add(ollama);

        JsonObject providers = new JsonObject();
        providers.put("ollama.endpoint", ollama.baseUrl());
        String sub = "d" + closables.size();
        EnrConfig config = EnrConfig.builder()
                .host("127.0.0.1")
                .port(0)
                .dataDir(tempDir.resolve(sub).resolve("data"))
                .modelsDir(tempDir.resolve(sub).resolve("models"))
                .logDir(tempDir.resolve(sub).resolve("logs"))
                .ollamaModelsDir(tempDir.resolve(sub).resolve("ollama-models"))
                .modelProviders(providers)
                .defaultMaxTokens(8)
                .build();
        EnrManager manager = new EnrManager(config);
        closables.add(manager);
        manager.store().importModel(FIXTURES.resolve("tiny-evo.gguf"), "tiny-evo");
        // Probe synchronously for deterministic assertions.
        manager.backendManager().probe();

        EnrServer server = new EnrServer(manager, "127.0.0.1", 0);
        server.start();
        closables.add(server);
        EnrClient client = new EnrClient("http://127.0.0.1:" + server.port());
        return new Boot(ollama, manager, server, client);
    }

    private static List<ai.enr.manager.provider.ChatMessage> hi() {
        return List.of(ai.enr.manager.provider.ChatMessage.of("user", "hi"));
    }

    @Test
    void scenarioA_ollamaAvailableActivatesOllamaBackend() throws Exception {
        Boot boot = boot(true, "llama3:8b");

        assertEquals(BackendManager.State.OLLAMA_ACTIVE, boot.manager().backendManager().state());
        assertTrue(boot.manager().backendManager().ollamaAvailable());
        assertEquals("ollama", boot.manager().backendManager().activeBackend());
        assertTrue(boot.manager().backendManager().ollamaModels().contains("llama3:8b"));

        JsonObject unified = boot.manager().unifiedModels();
        assertTrue(unified.getArray("models").size() >= 2); // tiny-evo + llama3:8b
    }

    @Test
    void scenarioB_ollamaUnavailableActivatesNativeAndRunsLocally() throws Exception {
        Boot boot = boot(false);

        assertEquals(BackendManager.State.NATIVE_ACTIVE, boot.manager().backendManager().state());
        assertEquals("native", boot.manager().backendManager().activeBackend());

        JsonObject result = boot.manager().chat("tiny-evo", hi(), EnrManager.ChatOptions.defaults());
        assertFalse(result.has("error"), "native chat must not error: " + result);
        assertTrue(result.getString("content", "").length() > 0);
    }

    @Test
    void scenarioC_failoverToNativeKeepsServing() throws Exception {
        Boot boot = boot(true, "llama3:8b");
        assertEquals(BackendManager.State.OLLAMA_ACTIVE, boot.manager().backendManager().state());

        boot.ollama().available = false;
        boot.manager().backendManager().probe();
        assertEquals(BackendManager.State.DEGRADED, boot.manager().backendManager().state());
        assertEquals("native", boot.manager().backendManager().activeBackend());

        JsonObject result = boot.manager().chat("tiny-evo", hi(), EnrManager.ChatOptions.defaults());
        assertFalse(result.has("error"));
        assertTrue(result.getString("content", "").length() > 0);
    }

    @Test
    void scenarioD_recoveryReturnsToOllama() throws Exception {
        Boot boot = boot(true, "llama3:8b");
        assertEquals(BackendManager.State.OLLAMA_ACTIVE, boot.manager().backendManager().state());

        boot.ollama().available = false;
        boot.manager().backendManager().probe();
        assertEquals(BackendManager.State.DEGRADED, boot.manager().backendManager().state());

        boot.ollama().available = true;
        boot.manager().backendManager().probe();
        assertEquals(BackendManager.State.OLLAMA_ACTIVE, boot.manager().backendManager().state());
        assertEquals("ollama", boot.manager().backendManager().activeBackend());
    }

    @Test
    void nativeEmbeddingsProduceVectors() throws Exception {
        Boot boot = boot(false);
        JsonObject result = boot.manager().embedLocal("tiny-evo", List.of("hello world"));
        var embeddings = result.getArray("embeddings");
        assertNotNull(embeddings);
        assertEquals(1, embeddings.size());
        var vector = (ai.enr.core.json.JsonArray) embeddings.get(0);
        assertNotNull(vector);
        assertTrue(vector.size() > 0);
        assertEquals(ai.enr.core.json.JsonValue.Type.NUMBER, vector.get(0).type());
    }

    @Test
    void nativeSamplingIsDeterministicWithSeed() throws Exception {
        Boot boot = boot(false);
        var options = new EnrManager.ChatOptions(8, 0.8f, 0.9f, 40, 1.1f, 42L,
                List.of(), false, null);
        JsonObject a = boot.manager().chat("tiny-evo", hi(), options);
        JsonObject b = boot.manager().chat("tiny-evo", hi(), options);
        assertEquals(a.getString("content"), b.getString("content"),
                "same seed must reproduce the same output");
    }

    @Test
    void backendStatusExposedViaHttp() throws Exception {
        Boot boot = boot(false);
        JsonObject status = boot.client().getJson("/api/v1/backends");
        assertEquals("native", status.getString("active_backend", ""));
        assertEquals("native_active", status.getString("state", ""));
    }

    @Test
    void ollamaCompatibleChatAndEmbedWorkInNativeMode() throws Exception {
        Boot boot = boot(false);

        JsonObject chatReq = new JsonObject();
        chatReq.put("model", "tiny-evo");
        chatReq.put("stream", false);
        JsonArray messages = new JsonArray();
        JsonObject message = new JsonObject();
        message.put("role", "user");
        message.put("content", "hi");
        messages.add(message);
        chatReq.put("messages", messages);
        JsonObject chat = boot.client().postJson("/api/chat", chatReq);
        assertEquals("tiny-evo", chat.getString("model", ""));
        assertTrue(chat.getObject("message").getString("content", "").length() > 0);

        JsonObject embedReq = new JsonObject();
        embedReq.put("model", "tiny-evo");
        embedReq.put("input", "hi");
        JsonObject embed = boot.client().postJson("/api/embed", embedReq);
        var embeddings = embed.getArray("embeddings");
        assertNotNull(embeddings);
        assertEquals(1, embeddings.size());
    }
}
