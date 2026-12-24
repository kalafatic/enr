package ai.enr.tests;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.EnrManager;
import ai.enr.server.EnrServer;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.URI;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.Executors;

import static org.junit.jupiter.api.Assertions.*;

/** Download retry and incomplete-download removal actions over the real HTTP API. */
class ModelDownloadActionsHttpTest {

    private static final Path FIXTURES =
            Path.of("../enr-model-loader/src/test/resources/models").toAbsolutePath();

    @TempDir
    Path tempDir;

    HttpServer fileServer;
    String fileBase;
    volatile boolean serveOk = false;
    byte[] tiny;
    EnrManager manager;
    EnrServer server;
    HttpClient http;
    String base;

    @BeforeEach
    void setUp() throws Exception {
        tiny = Files.readAllBytes(FIXTURES.resolve("tiny-evo.gguf"));
        fileServer = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        fileServer.createContext("/", exchange -> {
            String path = exchange.getRequestURI().getPath();
            boolean corrupt = path.endsWith("/corrupt.gguf");
            if ("HEAD".equalsIgnoreCase(exchange.getRequestMethod())) {
                byte[] payload = corrupt ? "not a gguf".getBytes(StandardCharsets.UTF_8) : tiny;
                exchange.getResponseHeaders().set("Content-Length", String.valueOf(payload.length));
                exchange.sendResponseHeaders(200, -1);
                exchange.close();
                return;
            }
            if (corrupt) {
                byte[] payload = "not a gguf".getBytes(StandardCharsets.UTF_8);
                exchange.getResponseHeaders().set("Content-Type", "application/octet-stream");
                exchange.sendResponseHeaders(200, payload.length);
                try (OutputStream out = exchange.getResponseBody()) {
                    out.write(payload);
                }
                return;
            }
            if (!serveOk) {
                exchange.sendResponseHeaders(503, -1);
                exchange.close();
                return;
            }
            exchange.getResponseHeaders().set("Content-Type", "application/octet-stream");
            exchange.sendResponseHeaders(200, tiny.length);
            try (OutputStream out = exchange.getResponseBody()) {
                out.write(tiny);
            }
        });
        fileServer.setExecutor(Executors.newVirtualThreadPerTaskExecutor());
        fileServer.start();
        fileBase = "http://127.0.0.1:" + fileServer.getAddress().getPort();
        EnrConfig config = EnrConfig.builder()
                .host("127.0.0.1").port(0)
                .dataDir(tempDir.resolve("data"))
                .modelsDir(tempDir.resolve("models"))
                .logDir(tempDir.resolve("logs"))
                .ollamaModelsDir(tempDir.resolve("ollama-models"))
                .downloadConcurrency(2)
                .build();
        manager = new EnrManager(config);
        server = new EnrServer(manager, "127.0.0.1", 0);
        server.start();
        base = "http://127.0.0.1:" + server.port();
        http = HttpClient.newHttpClient();
    }

    @AfterEach
    void tearDown() {
        if (server != null) server.close();
        if (manager != null) manager.close();
        if (fileServer != null) fileServer.stop(0);
    }

    private HttpResponse<String> request(String method, String path, String body) throws Exception {
        HttpRequest.Builder b = HttpRequest.newBuilder(URI.create(base + path));
        if (body != null) {
            b.header("Content-Type", "application/json");
            b.method(method, HttpRequest.BodyPublishers.ofString(body));
        } else {
            b.method(method, HttpRequest.BodyPublishers.noBody());
        }
        return http.send(b.build(), HttpResponse.BodyHandlers.ofString());
    }

    private JsonObject startDownload(String url, String destination) throws Exception {
        JsonObject body = new JsonObject();
        body.put("source", "direct");
        body.put("uri", url);
        body.put("format", "gguf");
        body.put("targetProvider", "enr");
        body.put("targetDirectory", "models/" + destination);
        HttpResponse<String> res = request("POST", "/api/v1/models/download", body.toString());
        assertEquals(202, res.statusCode(), res.body());
        return Json.parseObject(res.body());
    }

    private JsonObject awaitTerminal(String jobId, long timeoutMs) throws Exception {
        long deadline = System.currentTimeMillis() + timeoutMs;
        JsonObject status = null;
        while (System.currentTimeMillis() < deadline) {
            HttpResponse<String> res = request("GET", "/api/v1/models/downloads/"
                    + URLEncoder.encode(jobId, StandardCharsets.UTF_8), null);
            if (res.statusCode() != 200) {
                fail("status request failed: " + res.statusCode() + " " + res.body());
            }
            status = Json.parseObject(res.body());
            String state = status.getString("status", "");
            if ("COMPLETED".equals(state) || "FAILED".equals(state) || "CANCELLED".equals(state)) {
                return status;
            }
            Thread.sleep(40);
        }
        return status;
    }

    @Test
    void failedDownloadCanBeRetriedToCompletion() throws Exception {
        serveOk = false;
        JsonObject started = startDownload(fileBase + "/files/retry.gguf", "retry-target");
        String firstJob = started.getString("jobId", started.getString("job_id", ""));
        JsonObject failed = awaitTerminal(firstJob, 15000);
        assertEquals("FAILED", failed.getString("status", ""), failed.toString());
        assertEquals("INCOMPLETE", failed.getObject("details").getString("lifecycle_status", ""),
                failed.toString());
        assertNull(manager.store().findManaged("retry-target"));

        serveOk = true;
        HttpResponse<String> retried = request("POST", "/api/v1/models/downloads/"
                + URLEncoder.encode(firstJob, StandardCharsets.UTF_8) + "/retry", "{}");
        assertEquals(202, retried.statusCode(), retried.body());
        JsonObject retryBody = Json.parseObject(retried.body());
        String secondJob = retryBody.getString("jobId", retryBody.getString("job_id", ""));
        assertNotEquals(firstJob, secondJob);
        assertEquals(firstJob, retryBody.getString("retried_from", ""));
        JsonObject completed = awaitTerminal(secondJob, 15000);
        assertEquals("COMPLETED", completed.getString("status", ""), completed.toString());
        JsonObject details = completed.getObject("details");
        assertEquals("INSTALLED", details.getString("lifecycle_status", ""), details.toString());
        assertEquals("REGISTERED", details.getString("registration_status", ""));
        assertNotNull(manager.store().findManaged("retry-target"));
        assertTrue(Files.isRegularFile(tempDir.resolve("models").resolve("retry-target")
                .resolve("retry.gguf")));

        // Completed downloads cannot be retried.
        HttpResponse<String> retryCompleted = request("POST", "/api/v1/models/downloads/"
                + URLEncoder.encode(secondJob, StandardCharsets.UTF_8) + "/retry", "{}");
        assertEquals(409, retryCompleted.statusCode(), retryCompleted.body());
    }

    @Test
    void incompleteFailedDownloadCanBeRemovedWithStagingCleanup() throws Exception {
        JsonObject started = startDownload(fileBase + "/files/corrupt.gguf", "incomplete-target");
        String jobId = started.getString("jobId", started.getString("job_id", ""));
        JsonObject failed = awaitTerminal(jobId, 15000);
        assertEquals("FAILED", failed.getString("status", ""), failed.toString());
        assertNull(manager.store().findManaged("incomplete-target"));
        Path stagingRoot = tempDir.resolve("models").resolve(".acquisitions");
        assertTrue(Files.isDirectory(stagingRoot), "failed download must retain staging for inspection");
        try (var stream = Files.walk(stagingRoot)) {
            assertTrue(stream.anyMatch(Files::isRegularFile), "staged incomplete file must exist");
        }

        HttpResponse<String> removed = request("POST", "/api/v1/models/downloads/"
                + URLEncoder.encode(jobId, StandardCharsets.UTF_8) + "/remove", "{}");
        assertEquals(200, removed.statusCode(), removed.body());
        JsonObject body = Json.parseObject(removed.body());
        assertTrue(body.getBoolean("removed", false));
        assertTrue(body.getBoolean("staging_removed", false), removed.body());
        assertEquals(404, request("GET", "/api/v1/models/downloads/"
                + URLEncoder.encode(jobId, StandardCharsets.UTF_8), null).statusCode());
        try (var stream = Files.walk(stagingRoot)) {
            assertTrue(stream.noneMatch(Files::isRegularFile),
                    "incomplete staged file must be cleaned after remove");
        }
        assertNull(manager.store().findManaged("incomplete-target"));
    }
}
