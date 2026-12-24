package ai.enr.tests.migration;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.EnrManager;
import ai.enr.server.EnrServer;
import ai.enr.server.EnrWebServer;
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
import java.time.Duration;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Real HTTP API + Web delivery test for Ollama model adoption. Uses a fake
 * Ollama HTTP API server and isolated ENR data/storage; never touches the
 * production Ollama service or production ENR runtime.
 */
class OllamaMigrationApiAndWebTest {

    private static final Path FIXTURES =
            Path.of("../enr-model-loader/src/test/resources/models").toAbsolutePath();

    @TempDir
    Path tempDir;

    private FakeOllamaServer ollama;
    private EnrManager manager;
    private EnrServer api;
    private EnrWebServer web;

    @AfterEach
    void tearDown() {
        if (web != null) web.close();
        if (api != null) api.close();
        if (manager != null) manager.close();
        if (ollama != null) ollama.close();
    }

    private static JsonObject json(HttpResponse<String> response) {
        return Json.parseObject(response.body());
    }

    @Test
    void discoveryImportProgressRecoveryAndWebUiOverRealHttp() throws Exception {
        Path ollamaDir = tempDir.resolve("ollama-models");
        ollama = new FakeOllamaServer(ollamaDir);
        byte[] tiny = Files.readAllBytes(FIXTURES.resolve("tiny-evo.gguf"));
        ollama.addModel("api-model:latest", tiny, true);
        ollama.addModel("other-api:latest", tiny, false);

        EnrConfig config = EnrConfig.builder()
                .host("127.0.0.1")
                .port(0)
                .webPort(0)
                .webUiEnabled(true)
                .webUiAutoStart(false)
                .dataDir(tempDir.resolve("enr").resolve("data"))
                .modelsDir(tempDir.resolve("enr").resolve("models"))
                .logDir(tempDir.resolve("enr").resolve("logs"))
                .ollamaModelsDir(ollamaDir)
                .modelProviders(new JsonObject().put("ollama.endpoint", ollama.baseUrl()))
                .preferredBackend("cpu")
                .allowCudaFallback(true)
                .defaultMaxTokens(16)
                .build();
        manager = new EnrManager(config);
        api = new EnrServer(manager, "127.0.0.1", 0);
        web = new EnrWebServer(manager, "127.0.0.1", 0, "127.0.0.1", 0);
        api.start();
        web.start();
        HttpClient client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build();
        String base = "http://127.0.0.1:" + api.port();

        // Discovery through the real API route (not shadowed by /api/v1/models/).
        HttpResponse<String> disc = client.send(HttpRequest.newBuilder(
                                URI.create(base + "/api/v1/models/ollama")).GET().build(),
                HttpResponse.BodyHandlers.ofString());
        assertEquals(200, disc.statusCode(), disc.body());
        JsonObject discovery = json(disc);
        assertTrue(discovery.getBoolean("available", false));
        assertEquals(2, discovery.getArray("models").size());

        // Start migration with default mode omitted -> MOVE_AFTER_VERIFICATION.
        HttpResponse<String> start = client.send(HttpRequest.newBuilder(
                                URI.create(base + "/api/v1/models/ollama/import"))
                        .header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString(
                                "{\"model\":\"api-model:latest\"}"))
                        .build(), HttpResponse.BodyHandlers.ofString());
        assertEquals(202, start.statusCode(), start.body());
        String migrationId = json(start).getString("id", "");
        assertFalse(migrationId.isBlank());
        assertEquals("MOVE_AFTER_VERIFICATION", json(start).getString("mode", ""));

        JsonObject journal = null;
        long deadline = System.currentTimeMillis() + 30_000;
        while (System.currentTimeMillis() < deadline) {
            HttpResponse<String> poll = client.send(HttpRequest.newBuilder(
                                    URI.create(base + "/api/v1/models/ollama/migrations/"
                                            + URLEncoder.encode(migrationId, StandardCharsets.UTF_8))).GET().build(),
                    HttpResponse.BodyHandlers.ofString());
            assertEquals(200, poll.statusCode(), poll.body());
            journal = json(poll);
            String state = journal.getString("state", "");
            if ("COMPLETED".equals(state) || state.startsWith("FAILED_")) break;
            Thread.sleep(100);
        }
        assertNotNull(journal);
        assertEquals("COMPLETED", journal.getString("state", ""), journal.toString());
        assertTrue(journal.getObject("runtime_validation").getBoolean("passed", false));
        assertTrue(journal.getBoolean("ollama_deleted", false));
        assertNull(ollama.model("api-model:latest"));
        assertNotNull(ollama.model("other-api:latest"));
        assertEquals(1, manager.migrations().listMigrations().size());

        // Recovery API is available and idempotent on a completed migration.
        HttpResponse<String> recover = client.send(HttpRequest.newBuilder(
                                URI.create(base + "/api/v1/models/ollama/migrations/"
                                        + URLEncoder.encode(migrationId, StandardCharsets.UTF_8) + "/recover"))
                        .header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString("{}")).build(),
                HttpResponse.BodyHandlers.ofString());
        assertEquals(202, recover.statusCode(), recover.body());
        JsonObject recovered = null;
        deadline = System.currentTimeMillis() + 10_000;
        while (System.currentTimeMillis() < deadline) {
            HttpResponse<String> poll = client.send(HttpRequest.newBuilder(
                                    URI.create(base + "/api/v1/models/ollama/migrations/"
                                            + URLEncoder.encode(migrationId, StandardCharsets.UTF_8))).GET().build(),
                    HttpResponse.BodyHandlers.ofString());
            recovered = json(poll);
            if ("COMPLETED".equals(recovered.getString("state", ""))) break;
            Thread.sleep(50);
        }
        assertNotNull(recovered);
        assertEquals("COMPLETED", recovered.getString("state", ""));
        assertEquals(1, manager.store().managedModels().size());

        // Catalog reflects ENR native registration.
        HttpResponse<String> catalog = client.send(HttpRequest.newBuilder(
                                URI.create(base + "/api/v1/catalog/models")).GET().build(),
                HttpResponse.BodyHandlers.ofString());
        assertEquals(200, catalog.statusCode());
        JsonObject catalogJson = json(catalog);
        boolean foundNative = false;
        var models = catalogJson.getArray("models");
        for (int i = 0; i < models.size(); i++) {
            JsonObject item = models.getObject(i);
            if ("api-model:latest".equals(item.getString("id", ""))) {
                assertTrue(item.getBoolean("enr_registered", false), item.toString());
                foundNative = true;
            }
        }
        assertTrue(foundNative, "migrated model must be listed as ENR registered");

        // Web UI static assets include the Import from Ollama workflow.
        String webBase = "http://127.0.0.1:" + web.port();
        HttpResponse<String> appJs = client.send(HttpRequest.newBuilder(
                                URI.create(webBase + "/app.js")).GET().build(),
                HttpResponse.BodyHandlers.ofString());
        assertEquals(200, appJs.statusCode());
        assertTrue(appJs.body().contains("Import from Ollama"));
        assertTrue(appJs.body().contains("/api/v1/models/ollama/import"));
        assertTrue(appJs.body().contains("MOVE_AFTER_VERIFICATION"));
        assertTrue(appJs.body().contains("COPY_ONLY"));
        assertTrue(appJs.body().contains("/recover"));
        HttpResponse<String> index = client.send(HttpRequest.newBuilder(
                                URI.create(webBase + "/index.html")).GET().build(),
                HttpResponse.BodyHandlers.ofString());
        assertEquals(200, index.statusCode());
        assertTrue(index.body().contains("Models"));
    }
}
