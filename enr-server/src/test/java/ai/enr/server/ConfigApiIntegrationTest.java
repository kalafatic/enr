package ai.enr.server;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.EnrManager;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

/** Real HTTP integration of ENR config API and Web Configuration UI. */
class ConfigApiIntegrationTest {

    @Test
    void configApiAndWebConfigurationUiWorkOverRealHttp(@TempDir Path tmp) throws Exception {
        EnrConfig cfg = EnrConfig.builder()
                .dataDir(tmp)
                .modelsDir(tmp.resolve("models"))
                .logDir(tmp.resolve("logs"))
                .host("127.0.0.1")
                .port(0)
                .webUiEnabled(true)
                .preferredBackend("cpu")
                .build();
        EnrManager manager = new EnrManager(cfg);
        EnrServer server = new EnrServer(manager, "127.0.0.1", 0);
        EnrWebServer web = new EnrWebServer(manager, "127.0.0.1", 0, "127.0.0.1", 0);
        try {
            server.start();
            web.start();
            int port = server.port();
            HttpClient client = HttpClient.newHttpClient();
            String base = "http://127.0.0.1:" + port;

            // Existing legacy routes still present.
            HttpResponse<String> health = get(client, base + "/api/v1/health");
            assertEquals(200, health.statusCode());

            // Independent config snapshot.
            HttpResponse<String> snapshot = get(client, base + "/api/v1/config");
            assertEquals(200, snapshot.statusCode());
            JsonObject snap = Json.parseObject(snapshot.body());
            assertEquals("ENR", snap.getString("owner"));
            assertEquals("DEFAULT", snap.getString("activeProfile"));
            assertTrue(snap.has("configDirectory"));

            // Validation endpoint.
            JsonObject imported = Json.parseObject(Json.write(snap, false));
            imported.remove("defaults"); imported.remove("effective"); imported.remove("diagnostics");
            imported.remove("validation"); imported.remove("configDirectory"); imported.remove("configFile");
            imported.getObject("context").put("defaultContextTokens", 16384);
            HttpResponse<String> validate = post(client, base + "/api/v1/config/validate",
                    new JsonObject().put("configuration", imported).toString());
            assertEquals(200, validate.statusCode());
            assertTrue(Json.parseObject(validate.body()).getBoolean("valid", false));

            // Save via API and persist.
            HttpResponse<String> saved = post(client, base + "/api/v1/config/save",
                    new JsonObject().put("configuration", imported)
                            .put("expectedRevision", snap.getLong("revision", 1)).toString());
            assertEquals(200, saved.statusCode(), saved.body());
            assertTrue(Json.parseObject(saved.body()).getBoolean("saved", false));

            // Negotiation endpoint resolves MiMo context disagreement explicitly.
            HttpResponse<String> neg = post(client, base + "/api/v1/config/negotiate",
                    new JsonObject().put("model", "mimo-oracle").put("requiredContext", 32768)
                            .put("reservedOutput", 4096).toString());
            assertEquals(200, neg.statusCode());
            JsonObject n = Json.parseObject(neg.body());
            assertEquals("READY", n.getString("status"));
            assertEquals(32768, n.getInt("effectiveContext", 0));
            assertEquals(28672, n.getInt("availableInputContext", 0));

            // Qwen3-Coder 128K becomes ready only after the ENR owner raises runtimeMaxContextTokens.
            HttpResponse<String> qwenDefault = post(client, base + "/api/v1/config/negotiate",
                    new JsonObject().put("model", "qwen3-coder").put("requiredContext", 131072)
                            .put("reservedOutput", 4096).toString());
            assertEquals(200, qwenDefault.statusCode());
            assertEquals("CONFLICT", Json.parseObject(qwenDefault.body()).getString("status"));
            // Build the raised-context configuration explicitly from the imported payload.
            imported.getObject("context").put("runtimeMaxContextTokens", 131072);
            HttpResponse<String> raisedSave = post(client, base + "/api/v1/config/save",
                    new JsonObject().put("configuration", imported)
                            .put("expectedRevision", snap.getLong("revision", 1) + 1).toString());
            assertEquals(200, raisedSave.statusCode(), raisedSave.body());
            HttpResponse<String> qwenRaised = post(client, base + "/api/v1/config/negotiate",
                    new JsonObject().put("model", "qwen3-coder").put("requiredContext", 131072)
                            .put("reservedOutput", 4096).toString());
            assertEquals(200, qwenRaised.statusCode());
            JsonObject qwenRaisedBody = Json.parseObject(qwenRaised.body());
            assertEquals("READY", qwenRaisedBody.getString("status"));
            assertEquals(131072, qwenRaisedBody.getInt("effectiveContext", 0));

            // Stale revision is rejected with 409 CONFLICT and does not overwrite the saved config.
            HttpResponse<String> stale = post(client, base + "/api/v1/config/save",
                    new JsonObject().put("configuration", imported)
                            .put("expectedRevision", 1).toString());
            assertEquals(409, stale.statusCode(), stale.body());
            assertTrue(stale.body().contains("CONFLICT"), stale.body());
            assertTrue(stale.body().contains("owned by ENR"), stale.body());

            // Export/import/backups/rollback.
            HttpResponse<String> exported = get(client, base + "/api/v1/config/export");
            assertEquals(200, exported.statusCode());
            assertTrue(Json.parseObject(exported.body()).has("exportMetadata"));
            HttpResponse<String> backups = get(client, base + "/api/v1/config/backups");
            assertEquals(200, backups.statusCode());
            assertTrue(Json.parseObject(backups.body()).getArray("backups").size() >= 1);

            // Web configuration UI served independently.
            String webBase = "http://127.0.0.1:" + web.port();
            HttpResponse<String> ui = get(client, webBase + "/config.html");
            assertEquals(200, ui.statusCode());
            assertTrue(ui.body().contains("ENR Configuration"));
            assertTrue(ui.body().contains("Context &amp; Memory"));
            HttpResponse<String> js = get(client, webBase + "/config.js");
            assertEquals(200, js.statusCode());
            assertTrue(js.body().contains("/api/v1/config/negotiate"));
            HttpResponse<String> index = get(client, webBase + "/index.html");
            assertEquals(200, index.statusCode());
            assertTrue(index.body().contains("config.html"));
        } finally {
            web.close();
            server.close();
            manager.close();
        }
    }

    private static HttpResponse<String> get(HttpClient c, String url) throws Exception {
        return c.send(HttpRequest.newBuilder(URI.create(url)).GET().build(),
                HttpResponse.BodyHandlers.ofString());
    }

    private static HttpResponse<String> post(HttpClient c, String url, String body) throws Exception {
        return c.send(HttpRequest.newBuilder(URI.create(url))
                        .header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString(body)).build(),
                HttpResponse.BodyHandlers.ofString());
    }
}
