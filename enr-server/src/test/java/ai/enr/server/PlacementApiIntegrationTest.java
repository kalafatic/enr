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

/**
 * Real HTTP integration for placement/KV observability and placement
 * configuration exposed through the native ENR API and Control Center assets.
 */
class PlacementApiIntegrationTest {

    @Test
    void placementMetricsAndConfigurationAreExposedOverHttp(@TempDir Path tmp) throws Exception {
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
            String base = "http://127.0.0.1:" + server.port();
            String webBase = "http://127.0.0.1:" + web.port();
            HttpClient client = HttpClient.newHttpClient();

            Path tiny = Path.of("../enr-runtime/src/test/resources/models/tiny-evo.gguf")
                    .toAbsolutePath().normalize();
            manager.runtime().loadModel(tiny, "tiny-placement", "hybrid");

            HttpResponse<String> models = get(client, base + "/api/v1/models");
            assertEquals(200, models.statusCode());
            JsonObject model = Json.parseObject(models.body()).getArray("models").getObject(0);
            assertTrue(model.has("planned"), models.body());
            assertTrue(model.has("actual"), models.body());
            JsonObject planned = model.getObject("planned");
            assertTrue(planned.has("kv_placement"));
            assertEquals("tiny-placement", model.getString("id"));
            JsonObject actual = model.getObject("actual");
            assertTrue(actual.has("backend_metrics"));

            var session = manager.runtime().createSession("tiny-placement");
            JsonObject inferBody = new JsonObject();
            inferBody.put("model", "tiny-placement");
            inferBody.put("prompt", "token_4 token_5");
            inferBody.put("max_tokens", 2);
            inferBody.put("session_id", session.id());
            HttpResponse<String> infer = post(client, base + "/api/v1/inference", inferBody.toString());
            assertEquals(200, infer.statusCode(), infer.body());

            HttpResponse<String> sessions = get(client, base + "/api/v1/sessions");
            assertEquals(200, sessions.statusCode());
            JsonObject sessionEntry = Json.parseObject(sessions.body()).getArray("sessions").getObject(0);
            assertTrue(sessionEntry.has("kv"), sessions.body());
            JsonObject kv = sessionEntry.getObject("kv");
            assertTrue(kv.has("placement"));
            assertTrue(kv.has("gpu_bytes"));
            assertTrue(kv.has("host_bytes"));
            assertTrue(kv.has("allocated_bytes"));

            HttpResponse<String> metrics = get(client, base + "/api/v1/metrics");
            assertEquals(200, metrics.statusCode());
            JsonObject kvAgg = Json.parseObject(metrics.body()).getObject("kv");
            assertNotNull(kvAgg);
            assertTrue(kvAgg.getInt("session_count", 0) >= 1);

            // Expose placement settings through the configuration authority.
            HttpResponse<String> snapshotRes = get(client, base + "/api/v1/config");
            assertEquals(200, snapshotRes.statusCode());
            JsonObject snap = Json.parseObject(snapshotRes.body());
            JsonObject proposed = Json.parseObject(Json.write(snap, false));
            for (String k : new String[]{"defaults", "effective", "diagnostics", "validation",
                    "configDirectory", "configFile"}) {
                proposed.remove(k);
            }
            JsonObject rt = proposed.getObject("runtime");
            assertEquals("cpu", rt.getString("placementPolicy", ""));
            rt.put("placementPolicy", "hybrid");
            rt.put("kvPlacement", "host");
            rt.put("gpuReserveBytes", 256L << 20);
            rt.put("gpuBudgetBytes", 2L << 30);
            rt.put("expertCacheBytes", 0L);
            rt.put("hybridContextTokens", 1024);
            rt.put("hybridBatchSize", 2);
            HttpResponse<String> saved = post(client, base + "/api/v1/config/save",
                    new JsonObject().put("configuration", proposed)
                            .put("expectedRevision", snap.getLong("revision", 1)).toString());
            assertEquals(200, saved.statusCode(), saved.body());
            assertTrue(Json.parseObject(saved.body()).getBoolean("saved", false));
            assertEquals("hybrid", manager.runtime().config().placementPolicy());
            assertEquals("host", manager.runtime().config().kvPlacement());
            assertEquals(2L << 30, manager.runtime().config().gpuBudgetBytes());
            assertEquals(1024, manager.runtime().config().hybridContextTokens());

            // The inline Control Center and standalone configuration UI expose these controls.
            HttpResponse<String> appJs = get(client, webBase + "/app.js");
            assertEquals(200, appJs.statusCode());
            assertTrue(appJs.body().contains("Hybrid placement configuration"));
            assertTrue(appJs.body().contains("Planned placement"));
            assertTrue(appJs.body().contains("placementPolicy"));
            HttpResponse<String> configJs = get(client, webBase + "/config.js");
            assertEquals(200, configJs.statusCode());
            assertTrue(configJs.body().contains("Runtime & Placement"));
            assertTrue(configJs.body().contains("placementPolicy"));
            manager.runtime().deleteSession(session.id());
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
