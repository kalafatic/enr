package ai.enr.tests;

import ai.enr.manager.EnrConfig;
import ai.enr.manager.EnrManager;
import ai.enr.server.EnrServer;
import ai.enr.server.EnrWebServer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Path;
import java.time.Duration;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Web Control Center wiring: the UI is served by the independent web listener
 * (port 28880) but calls the independent API listener (port 28780), which is a
 * different browser origin. These tests pin the loopback-only CORS contract
 * that makes those calls possible.
 */
class WebControlCenterCorsTest {

    private static final String WEB_ORIGIN = "http://localhost:28880";

    @TempDir
    Path tempDir;

    EnrManager manager;
    EnrServer api;
    EnrWebServer web;
    HttpClient http;

    @BeforeEach
    void setUp() throws Exception {
        EnrConfig config = EnrConfig.builder()
                .host("127.0.0.1")
                .port(0)
                .webPort(0)
                .dataDir(tempDir.resolve("data"))
                .modelsDir(tempDir.resolve("models"))
                .logDir(tempDir.resolve("logs"))
                .ollamaModelsDir(tempDir.resolve("ollama-models"))
                .build();
        manager = new EnrManager(config);
        api = new EnrServer(manager, "127.0.0.1", 0);
        api.start();
        web = new EnrWebServer(manager, "127.0.0.1", 0, "127.0.0.1", api.port());
        web.start();
        http = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build();
    }

    @AfterEach
    void tearDown() {
        if (web != null) {
            web.close();
        }
        if (api != null) {
            api.close();
        }
        if (manager != null) {
            manager.close();
        }
    }

    @Test
    void preflightFromWebControlCenterIsAllowed() throws Exception {
        HttpResponse<String> response = send(HttpRequest.newBuilder(uri("/api/v1/catalog/models"))
                .method("OPTIONS", HttpRequest.BodyPublishers.noBody())
                .header("Origin", WEB_ORIGIN)
                .header("Access-Control-Request-Method", "GET")
                .header("Access-Control-Request-Headers", "content-type, authorization")
                .build());

        assertEquals(204, response.statusCode());
        assertEquals(WEB_ORIGIN, header(response, "Access-Control-Allow-Origin"));
        assertTrue(header(response, "Access-Control-Allow-Methods").contains("POST"));
        String allowedHeaders = header(response, "Access-Control-Allow-Headers").toLowerCase();
        assertTrue(allowedHeaders.contains("content-type"));
        assertTrue(allowedHeaders.contains("authorization"));
    }

    @Test
    void actualApiResponseCarriesCorsHeaders() throws Exception {
        HttpResponse<String> response = send(HttpRequest.newBuilder(uri("/api/v1/status"))
                .header("Origin", WEB_ORIGIN)
                .GET()
                .build());

        assertEquals(200, response.statusCode());
        assertEquals(WEB_ORIGIN, header(response, "Access-Control-Allow-Origin"));
        assertTrue(header(response, "Vary").contains("Origin"));
    }

    @Test
    void nonBrowserRequestGetsNoCorsHeaders() throws Exception {
        HttpResponse<String> response = send(HttpRequest.newBuilder(uri("/api/v1/status")).GET().build());

        assertEquals(200, response.statusCode());
        assertTrue(response.headers().firstValue("Access-Control-Allow-Origin").isEmpty());
    }

    @Test
    void foreignOriginIsNotGrantedCrossOriginAccess() throws Exception {
        HttpResponse<String> response = send(HttpRequest.newBuilder(uri("/api/v1/status"))
                .header("Origin", "http://malicious.example")
                .GET()
                .build());

        assertEquals(200, response.statusCode());
        assertTrue(response.headers().firstValue("Access-Control-Allow-Origin").isEmpty());
    }

    @Test
    void webListenerServesUiAndAdvertisesApiBase() throws Exception {
        HttpResponse<String> index = send(HttpRequest.newBuilder(webUri("/")).GET().build());
        assertEquals(200, index.statusCode());
        assertTrue(index.body().contains("ENR Control Center"));

        HttpResponse<String> app = send(HttpRequest.newBuilder(webUri("/app.js")).GET().build());
        assertEquals(200, app.statusCode());

        HttpResponse<String> info = send(HttpRequest.newBuilder(webUri("/api/wcc/info")).GET().build());
        assertEquals(200, info.statusCode());
        assertTrue(info.body().contains("\"api_base_url\":\"http://127.0.0.1:" + api.port() + "\""));
    }

    private URI uri(String path) {
        return URI.create("http://127.0.0.1:" + api.port() + path);
    }

    private URI webUri(String path) {
        return URI.create("http://127.0.0.1:" + web.port() + path);
    }

    private HttpResponse<String> send(HttpRequest request) throws Exception {
        return http.send(request, HttpResponse.BodyHandlers.ofString());
    }

    private static String header(HttpResponse<String> response, String name) {
        return response.headers().firstValue(name).orElse("");
    }
}
