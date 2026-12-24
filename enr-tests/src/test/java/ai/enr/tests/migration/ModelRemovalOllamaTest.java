package ai.enr.tests.migration;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.EnrManager;
import ai.enr.server.EnrServer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.net.URI;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Removal of Ollama-registered models (including running models) through the
 * real manager/server removal paths: unload, delete via Ollama, refresh the
 * model catalog, and leave other models untouched.
 */
class ModelRemovalOllamaTest {

    private static final Path FIXTURES =
            Path.of("../enr-model-loader/src/test/resources/models").toAbsolutePath();

    @TempDir
    Path tempDir;

    private FakeOllamaServer ollama;
    private EnrManager manager;
    private EnrServer server;
    private HttpClient http;

    private void start(boolean includeSingle) throws Exception {
        Path fakeDir = tempDir.resolve("fake-ollama-storage");
        ollama = new FakeOllamaServer(fakeDir);
        byte[] tiny = Files.readAllBytes(FIXTURES.resolve("tiny-evo.gguf"));
        ollama.addModel("remove-me:latest", tiny, true);
        ollama.addModel("keep-me:latest", tiny, false);
        if (includeSingle) {
            ollama.addModel("single-remove:latest", tiny, true);
        }
        EnrConfig config = EnrConfig.builder()
                .host("127.0.0.1")
                .port(0)
                .dataDir(tempDir.resolve("enr").resolve("data"))
                .modelsDir(tempDir.resolve("enr").resolve("models"))
                .logDir(tempDir.resolve("enr").resolve("logs"))
                .ollamaModelsDir(tempDir.resolve("enr-empty-ollama"))
                .modelProviders(new JsonObject().put("ollama.endpoint", ollama.baseUrl()))
                .preferredBackend("cpu")
                .allowCudaFallback(true)
                .defaultMaxTokens(16)
                .build();
        manager = new EnrManager(config);
        manager.backendManager().probe();
        server = new EnrServer(manager, "127.0.0.1", 0);
        server.start();
        http = HttpClient.newHttpClient();
    }

    @AfterEach
    void tearDown() {
        if (server != null) server.close();
        if (manager != null) manager.close();
        if (ollama != null) ollama.close();
    }

    private JsonObject bulkDelete(String... ids) throws Exception {
        StringBuilder body = new StringBuilder("{\"operation\":\"delete\",\"models\":[");
        for (int i = 0; i < ids.length; i++) {
            if (i > 0) body.append(',');
            body.append('"').append(ids[i]).append('"');
        }
        body.append("],\"force\":true}");
        HttpResponse<String> response = http.send(HttpRequest.newBuilder(
                        URI.create("http://127.0.0.1:" + server.port() + "/api/v1/models/bulk"))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(body.toString()))
                .build(), HttpResponse.BodyHandlers.ofString());
        return Json.parseObject(response.body());
    }

    @Test
    void bulkDeleteUnloadsDeletesAndRefreshesRunningOllamaModel() throws Exception {
        start(false);
        FakeOllamaServer.FakeModel target = ollama.model("remove-me:latest");
        assertNotNull(target);
        assertTrue(ollama.isRunning("remove-me:latest"));
        assertTrue(catalogIds().contains("remove-me:latest"),
                "running Ollama model must be listed as available for removal");

        JsonObject result = bulkDelete("remove-me:latest");
        assertEquals(1, result.getInt("successful", 0), result.toString());
        assertEquals(0, result.getInt("failed", 0), result.toString());
        assertEquals(0, result.getInt("skipped", 0), result.toString());
        assertEquals("remove-me:latest", String.join(",", ollama.unloadCalls));
        assertEquals("remove-me:latest", String.join(",", ollama.deleteCalls));
        assertFalse(ollama.isRunning("remove-me:latest"),
                "running Ollama model must be unloaded before deletion");
        assertNull(ollama.model("remove-me:latest"), "model must be deleted through Ollama");
        assertFalse(Files.exists(target.manifestPath));
        assertNotNull(ollama.model("keep-me:latest"), "unselected Ollama model must remain");
        assertFalse(catalogIds().contains("remove-me:latest"),
                "deleted model must disappear from the catalog immediately");
        assertTrue(catalogIds().contains("keep-me:latest"));
        assertNull(manager.store().find("remove-me:latest"),
                "model must not be registered in the ENR model store");
    }

    @Test
    void singleForceRemoveWorksForOllamaModel() throws Exception {
        start(true);
        FakeOllamaServer.FakeModel target = ollama.model("single-remove:latest");
        assertNotNull(target);
        String encoded = URLEncoder.encode("single-remove:latest", StandardCharsets.UTF_8);
        HttpResponse<String> response = http.send(HttpRequest.newBuilder(
                        URI.create("http://127.0.0.1:" + server.port()
                                + "/api/v1/catalog/models/" + encoded + "?force=true"))
                .DELETE().build(), HttpResponse.BodyHandlers.ofString());
        assertEquals(200, response.statusCode(), response.body());
        assertTrue(ollama.deleteCalls.contains("single-remove:latest"));
        assertTrue(ollama.unloadCalls.contains("single-remove:latest"));
        assertNull(ollama.model("single-remove:latest"));
        assertFalse(Files.exists(target.manifestPath));
        assertFalse(catalogIds().contains("single-remove:latest"));
        assertNotNull(ollama.model("keep-me:latest"));
    }

    private java.util.Set<String> catalogIds() throws Exception {
        HttpResponse<String> response = http.send(HttpRequest.newBuilder(
                        URI.create("http://127.0.0.1:" + server.port() + "/api/v1/catalog/models"))
                .GET().build(), HttpResponse.BodyHandlers.ofString());
        assertEquals(200, response.statusCode(), response.body());
        JsonArray models = Json.parseObject(response.body()).getArray("models");
        java.util.Set<String> ids = new java.util.LinkedHashSet<>();
        for (int i = 0; i < models.size(); i++) {
            ids.add(models.getObject(i).getString("id", ""));
        }
        return ids;
    }
}
