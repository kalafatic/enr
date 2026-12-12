package ai.enr.tests;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.EnrManager;
import ai.enr.server.EnrServer;
import com.sun.net.httpserver.HttpServer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.*;

/**
 * End-to-end: the management pull API resolves a plain {@code OWNER/REPO} — it
 * auto-starts a pull when there is one GGUF and returns a structured selection
 * when there are several, never guessing a quantization.
 */
class HuggingFacePullApiTest {

    private static final byte[] BYTES = "GGUF-mock".getBytes(java.nio.charset.StandardCharsets.UTF_8);

    @TempDir
    Path tempDir;

    @Test
    void plainRepoWithMultipleGgufReturnsSelection() throws Exception {
        HttpServer hf = MockServers.huggingFaceServer(
                List.of("m-F16.gguf", "m-Q4_K_M.gguf"),
                Map.of("m-F16.gguf", BYTES, "m-Q4_K_M.gguf", BYTES), new AtomicReference<>());
        EnrServer server = null;
        try (EnrManager manager = managerFor(hf)) {
            server = new EnrServer(manager, "127.0.0.1", 0);
            server.start();
            JsonObject response = post(server, "{\"name\":\"hf:owner/repo\"}");
            assertEquals(Boolean.TRUE, response.getBoolean("requires_selection", false),
                    response.toString());
            assertEquals("owner/repo", response.getString("model"));
            var variants = response.getArray("variants");
            assertNotNull(variants);
            assertEquals(2, variants.size());
            boolean hasQ4 = false;
            for (int i = 0; i < variants.size(); i++) {
                JsonObject v = variants.getObject(i);
                if ("Q4_K_M".equals(v.getString("quant"))) {
                    hasQ4 = true;
                    assertEquals("m-Q4_K_M.gguf", v.getString("file"));
                    assertEquals((long) BYTES.length, v.getLong("size_bytes", 0));
                }
            }
            assertTrue(hasQ4, "Q4_K_M variant must be offered");
        } finally {
            if (server != null) {
                server.close();
            }
            hf.stop(0);
        }
    }

    @Test
    void plainRepoWithSingleGgufStartsPull() throws Exception {
        HttpServer hf = MockServers.huggingFaceServer(
                List.of("m-Q4_K_M.gguf"), Map.of("m-Q4_K_M.gguf", BYTES), new AtomicReference<>());
        EnrServer server = null;
        try (EnrManager manager = managerFor(hf)) {
            server = new EnrServer(manager, "127.0.0.1", 0);
            server.start();
            JsonObject response = post(server, "{\"name\":\"hf:owner/repo\"}");
            assertFalse(response.getBoolean("requires_selection", false), response.toString());
            assertFalse(response.getString("download_id", "").isBlank(),
                    "a single GGUF must start a download: " + response);
        } finally {
            if (server != null) {
                server.close();
            }
            hf.stop(0);
        }
    }

    @Test
    void noGgufReturnsClearError() throws Exception {
        HttpServer hf = MockServers.huggingFaceServer(
                List.of("README.md"), Map.of(), new AtomicReference<>());
        EnrServer server = null;
        try (EnrManager manager = managerFor(hf)) {
            server = new EnrServer(manager, "127.0.0.1", 0);
            server.start();
            HttpResponse<String> resp = postRaw(server, "{\"name\":\"hf:owner/readme-only\"}");
            assertEquals(422, resp.statusCode(), resp.body());
            assertTrue(resp.body().contains("no GGUF"), resp.body());
        } finally {
            if (server != null) {
                server.close();
            }
            hf.stop(0);
        }
    }

    @Test
    void selectionThenExplicitFileStartsPull() throws Exception {
        HttpServer hf = MockServers.huggingFaceServer(
                List.of("m-F16.gguf", "m-Q4_K_M.gguf"),
                Map.of("m-F16.gguf", BYTES, "m-Q4_K_M.gguf", BYTES), new AtomicReference<>());
        EnrServer server = null;
        try (EnrManager manager = managerFor(hf)) {
            server = new EnrServer(manager, "127.0.0.1", 0);
            server.start();
            JsonObject selection = post(server, "{\"name\":\"hf:owner/repo\"}");
            assertTrue(selection.getBoolean("requires_selection", false), selection.toString());
            String file = selection.getArray("variants").getObject(1).getString("file");
            // the UI re-pulls with hf:OWNER/REPO/FILE.gguf
            JsonObject pulled = post(server, "{\"name\":\"hf:owner/repo/" + file + "\"}");
            assertFalse(pulled.getString("download_id", "").isBlank(), pulled.toString());
        } finally {
            if (server != null) {
                server.close();
            }
            hf.stop(0);
        }
    }

    @Test
    void quantSyntaxResolvesToConcreteFile() throws Exception {
        HttpServer hf = MockServers.huggingFaceServer(
                List.of("m-F16.gguf", "m-Q4_K_M.gguf"),
                Map.of("m-F16.gguf", BYTES, "m-Q4_K_M.gguf", BYTES), new AtomicReference<>());
        EnrServer server = null;
        try (EnrManager manager = managerFor(hf)) {
            server = new EnrServer(manager, "127.0.0.1", 0);
            server.start();
            JsonObject pulled = post(server, "{\"name\":\"hf:owner/repo:Q4_K_M\"}");
            assertFalse(pulled.getString("download_id", "").isBlank(), pulled.toString());
        } finally {
            if (server != null) {
                server.close();
            }
            hf.stop(0);
        }
    }

    private EnrManager managerFor(HttpServer hf) {
        EnrConfig config = EnrConfig.builder()
                .host("127.0.0.1")
                .port(0)
                .dataDir(tempDir.resolve("data"))
                .modelsDir(tempDir.resolve("models"))
                .logDir(tempDir.resolve("logs"))
                .ollamaModelsDir(tempDir.resolve("ollama-models"))
                .huggingFaceApiUrl("http://127.0.0.1:" + hf.getAddress().getPort())
                .huggingFaceToken("")
                .build();
        return new EnrManager(config);
    }

    private static JsonObject post(EnrServer server, String body) throws Exception {
        HttpResponse<String> resp = postRaw(server, body);
        assertTrue(resp.statusCode() == 200 || resp.statusCode() == 202,
                resp.statusCode() + ": " + resp.body());
        return Json.parseObject(resp.body());
    }

    private static HttpResponse<String> postRaw(EnrServer server, String body) throws Exception {
        HttpClient client = HttpClient.newHttpClient();
        HttpRequest request = HttpRequest.newBuilder()
                .uri(URI.create("http://127.0.0.1:" + server.port() + "/api/v1/catalog/pull"))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(body))
                .build();
        return client.send(request, HttpResponse.BodyHandlers.ofString());
    }
}
