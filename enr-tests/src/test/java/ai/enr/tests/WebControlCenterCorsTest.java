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
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Web Control Center wiring: the UI is served by the independent web listener
 * (port 28880) but calls the independent API listener (port 28780), which is a
 * different browser origin. These tests pin the loopback-only CORS contract
 * that makes those calls possible.
 */
class WebControlCenterCorsTest {

    private static final String WEB_ORIGIN = "http://localhost:28880";

    private static final Path FIXTURES =
            Path.of("../enr-model-loader/src/test/resources/models").toAbsolutePath();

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
        assertTrue(index.body().contains("/evo.css"), "global EVO family stylesheet linked first");
        assertTrue(index.body().contains("/style.css"), "ENR application stylesheet linked");

        HttpResponse<String> app = send(HttpRequest.newBuilder(webUri("/app.js")).GET().build());
        assertEquals(200, app.statusCode());

        HttpResponse<String> info = send(HttpRequest.newBuilder(webUri("/api/wcc/info")).GET().build());
        assertEquals(200, info.statusCode());
        assertTrue(info.body().contains("\"api_base_url\":\"http://127.0.0.1:" + api.port() + "\""));
    }

    @Test
    void globalEvoStylesheetServesFamilyDesignSystem() throws Exception {
        HttpResponse<String> css = send(HttpRequest.newBuilder(webUri("/evo.css")).GET().build());
        assertEquals(200, css.statusCode());
        assertTrue(css.headers().firstValue("Content-Type").orElse("").contains("text/css"));
        String body = css.body();
        assertTrue(body.contains("EVO FAMILY"), "family design system header");
        assertTrue(body.contains("--evo-bg"), "EVO family token aliases");
        assertTrue(body.contains("[data-theme=\"dark\"]"), "dark theme token set");
        assertTrue(body.contains(".app-header"), "global app shell styles");
        assertTrue(body.contains(".panel"), "global panel styles");
        assertTrue(body.contains(".data-table"), "global data table styles");
        assertTrue(body.contains(".context-menu"), "global context menu styles");
        assertTrue(body.contains(".btn.primary"), "global button styles");
    }

    @Test
    void spaDeepLinkRedirectsToHashRoute() throws Exception {
        // The SPA is hash-routed; a browser refresh on a deep-link path (e.g.
        // /models) must load the app shell rather than 404, so the corrected
        // UI can be re-fetched after a redeploy.
        HttpResponse<String> response = send(HttpRequest.newBuilder(webUri("/models")).GET().build());
        assertEquals(302, response.statusCode());
        assertEquals("/#models", response.headers().firstValue("Location").orElse(""));
    }

    @Test
    void chatStreamFromWebOriginReachesApiWithCors() throws Exception {        // The "Test model" and Playground streaming chat POST to /api/v1/chat from
        // the WCC origin. It must reach the API listener (not the web listener,
        // which 405s any non-GET) and carry CORS headers so the browser can read
        // the stream.
        manager.store().importModel(FIXTURES.resolve("tiny-evo.gguf"), "tiny-evo");
        HttpResponse<String> response = send(HttpRequest.newBuilder(uri("/api/v1/chat"))
                .header("Origin", WEB_ORIGIN)
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(
                        "{\"model\":\"tiny-evo\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                                + "\"stream\":true,\"max_tokens\":4}"))
                .build());
        assertNotEquals(405, response.statusCode(), "API listener must accept POST /api/v1/chat");
        assertEquals(200, response.statusCode(), response.body());
        assertEquals(WEB_ORIGIN, header(response, "Access-Control-Allow-Origin"));
        assertTrue(response.body().contains("data:"), "expected SSE frames: " + response.body());
    }

    @Test
    void modelsTableProvidesColumnResizeHandles() throws Exception {
        HttpResponse<String> app = send(HttpRequest.newBuilder(webUri("/app.js")).GET().build());
        assertEquals(200, app.statusCode());
        String js = app.body();
        assertTrue(js.contains("MODEL_COLUMNS"), "column definitions must be present");
        assertTrue(js.contains("col-resizer"), "resize sash handles must be rendered");
        assertTrue(js.contains("startColumnResize"), "column drag handler must be present");

        HttpResponse<String> css = send(HttpRequest.newBuilder(webUri("/evo.css")).GET().build());
        assertEquals(200, css.statusCode());
        assertTrue(css.body().contains("table-layout: fixed"), "fixed layout required for column widths");
        assertTrue(css.body().contains(".col-resizer"), "resize handle styles required");
    }

    @Test
    void modelsTableProvidesContextMenuActions() throws Exception {
        HttpResponse<String> app = send(HttpRequest.newBuilder(webUri("/app.js")).GET().build());
        assertEquals(200, app.statusCode());
        String js = app.body();
        assertTrue(js.contains("openContextMenu"), "generic context menu component required");
        assertTrue(js.contains("openModelContextMenu"), "model row context menu required");
        assertTrue(js.contains("Stop / Unload"), "standard stop/unload action required");
        assertTrue(js.contains("Add to Ollama"), "standard add/export action required");
        assertTrue(js.contains("Remove…"), "standard remove action required");
        assertTrue(js.contains("reloadModel"), "reload action required");

        HttpResponse<String> css = send(HttpRequest.newBuilder(webUri("/evo.css")).GET().build());
        assertEquals(200, css.statusCode());
        assertTrue(css.body().contains(".context-menu"), "context menu styles required");
        assertTrue(css.body().contains(".context-menu-item"), "context menu item styles required");
    }

    @Test
    void uiRoutesStreamingChatThroughApiBase() throws Exception {
        // Regression guard: the browser must call the API listener for chat. A
        // relative fetch("/api/v1/chat") would hit the WCC listener and 405.
        HttpResponse<String> app = send(HttpRequest.newBuilder(webUri("/app.js")).GET().build());
        assertEquals(200, app.statusCode());
        String js = app.body();
        assertTrue(js.contains("API_BASE + \"/api/v1/chat\""),
                "streaming chat must target API_BASE");
        assertFalse(js.contains("fetch(\"/api/v1/chat\""),
                "no relative /api/v1/chat fetch may remain");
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
