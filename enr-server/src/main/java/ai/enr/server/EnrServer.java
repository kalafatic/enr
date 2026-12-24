package ai.enr.server;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.EnrManager;
import ai.enr.runtime.EnrRuntime;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;
import com.sun.net.httpserver.HttpServer;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.logging.Logger;

/**
 * Standalone HTTP server for ENR (JDK HttpServer + virtual threads).
 * With an {@link EnrManager}, it serves the full surface: native /api/v1,
 * family /enr/v1, management REST, Ollama-compatible /api and
 * OpenAI-compatible /v1 plus the Web Control Center at /.
 */
public final class EnrServer implements AutoCloseable {

    private static final Logger LOG = Logger.getLogger(EnrServer.class.getName());

    private final EnrRuntime runtime;
    private final EnrManager manager;
    private final HttpServer server;
    private final ExecutorService executor;

    public EnrServer(EnrRuntime runtime, String host, int port) throws IOException {
        this(runtime, null, host, port);
    }

    public EnrServer(EnrManager manager, String host, int port) throws IOException {
        this(manager.runtime(), manager, host, port);
    }

    private EnrServer(EnrRuntime runtime, EnrManager manager, String host, int port) throws IOException {
        this.runtime = runtime;
        this.manager = manager;
        this.server = HttpServer.create(new InetSocketAddress(host, port), 64);
        this.executor = Executors.newVirtualThreadPerTaskExecutor();
        registerRoutes();
    }

    private void registerRoutes() {
        apiContext("/api/v1/health", ApiHandlers.health(runtime));
        apiContext("/api/v1/status", ApiHandlers.status(runtime));
        apiContext("/api/v1/models", ApiHandlers.listModels(runtime));
        apiContext("/api/v1/models/load", ApiHandlers.loadModel(runtime));
        apiContext("/api/v1/models/unload", ApiHandlers.unloadModel(runtime));
        apiContext("/api/v1/models/", ApiHandlers.getModel(runtime));
        apiContext("/api/v1/inference", ApiHandlers.infer(runtime));
        apiContext("/api/v1/inference/stream", ApiHandlers.inferStream(runtime));
        apiContext("/api/v1/inference/cancel", ApiHandlers.cancel(runtime));
        apiContext("/api/v1/sessions", ApiHandlers.sessions(runtime));
        apiContext("/api/v1/metrics", ApiHandlers.metrics(runtime));
        apiContext("/api/v1/devices", ApiHandlers.devices(runtime));
        registerFamilyRoutes();
        if (manager != null) {
            registerManagerRoutes();
            apiContext("/", new RootHandler(manager.config().webUiEnabled()));
        } else {
            apiContext("/", new RootHandler(false));
        }
        server.setExecutor(executor);
    }

    private void registerManagerRoutes() {
        // Ollama-compatible surface
        apiContext("/api/tags", OllamaApiHandlers.tags(manager));
        apiContext("/api/show", OllamaApiHandlers.show(manager));
        apiContext("/api/pull", OllamaApiHandlers.pull(manager));
        apiContext("/api/delete", OllamaApiHandlers.delete(manager));
        apiContext("/api/copy", OllamaApiHandlers.copy(manager));
        apiContext("/api/create", OllamaApiHandlers.create(manager));
        apiContext("/api/chat", OllamaApiHandlers.chat(manager));
        apiContext("/api/generate", OllamaApiHandlers.generate(manager));
        apiContext("/api/embed", OllamaApiHandlers.embed(manager));
        apiContext("/api/embeddings", OllamaApiHandlers.embeddings(manager));
        apiContext("/api/ps", OllamaApiHandlers.ps(manager));
        apiContext("/api/version", OllamaApiHandlers.version(manager));

        // OpenAI-compatible surface
        apiContext("/v1/models", OpenAiApiHandlers.models(manager));
        apiContext("/v1/chat/completions", OpenAiApiHandlers.chatCompletions(manager));
        apiContext("/v1/completions", OpenAiApiHandlers.completions(manager));
        apiContext("/v1/embeddings", OpenAiApiHandlers.embeddings(manager));

        // Management REST
        apiContext("/api/v1/catalog/models", ManagerApiHandlers.catalogModels(manager));
        apiContext("/api/v1/catalog/models/", ManagerApiHandlers.catalogModelRoute(manager));
        apiContext("/api/v1/catalog/search", ManagerApiHandlers.catalogSearch(manager));
        apiContext("/api/v1/catalog/pull", ManagerApiHandlers.catalogPull(manager));
        apiContext("/api/v1/catalog/ensure", ManagerApiHandlers.catalogEnsure(manager));
        apiContext("/api/v1/catalog/copy", ManagerApiHandlers.catalogCopy(manager));
        apiContext("/api/v1/catalog/import", ManagerApiHandlers.catalogImport(manager));
        apiContext("/api/v1/catalog/verify", ManagerApiHandlers.catalogVerify(manager));
        apiContext("/api/v1/catalog/export", ManagerApiHandlers.catalogExport(manager));
        apiContext("/api/v1/models/start", ManagerApiHandlers.modelStart(manager));
        apiContext("/api/v1/models/stop", ManagerApiHandlers.modelStop(manager));
        apiContext("/api/v1/models/bulk", ManagerApiHandlers.bulkModels(manager));
        apiContext("/api/v1/hf/discover", ManagerApiHandlers.hfDiscover(manager));
        apiContext("/api/v1/hf/download", ManagerApiHandlers.hfDownload(manager));
        apiContext("/api/v1/hf/downloads", ManagerApiHandlers.hfDownloads(manager));
        apiContext("/api/v1/hf/downloads/", ManagerApiHandlers.hfDownloadRoute(manager));
        apiContext("/api/v1/downloads", ManagerApiHandlers.downloads(manager));
        apiContext("/api/v1/downloads/cancel", ManagerApiHandlers.downloadCancel(manager));
        apiContext("/api/v1/models/discover", ManagerApiHandlers.modelDiscover(manager));
        apiContext("/api/v1/models/download", ManagerApiHandlers.modelDownload(manager));
        apiContext("/api/v1/models/providers", ManagerApiHandlers.modelProviders(manager));
        apiContext("/api/v1/models/providers/", ManagerApiHandlers.modelProviderRoute(manager));
        apiContext("/api/v1/models/downloads", ManagerApiHandlers.modelDownloads(manager));
        apiContext("/api/v1/models/downloads/", ManagerApiHandlers.modelDownloadRoute(manager));
        apiContext("/api/v1/providers", ManagerApiHandlers.providers(manager));
        apiContext("/api/v1/providers/", ManagerApiHandlers.providerRoute(manager));
        apiContext("/api/v1/chat", ManagerApiHandlers.chat(manager));
        apiContext("/api/v1/routing", ManagerApiHandlers.routing(manager));
        apiContext("/api/v1/dashboard", ManagerApiHandlers.dashboard(manager));
        apiContext("/api/v1/backends", ManagerApiHandlers.backends(manager));
        apiContext("/api/v1/models/unified", ManagerApiHandlers.unifiedModels(manager));
        apiContext("/api/v1/diagnostics", ManagerApiHandlers.diagnostics(manager));
        apiContext("/api/v1/logs", ManagerApiHandlers.logs(manager));
        apiContext("/api/v1/hardware", ManagerApiHandlers.hardware(manager));
        apiContext("/api/v1/config", ConfigApiHandlers.route(manager));
        apiContext("/api/v1/clean", CleanApiHandlers.route(manager));
        apiContext("/api/v1/models/ollama", ModelMigrationApiHandlers.route(manager));
    }

    /**
     * Family ENR 1.0 surface ({@code /enr/v1}) consumed by DCode, TRYST and
     * DStudio. The root context keeps serving the native {@code /api/v1}
     * surface unchanged.
     */
    private void registerFamilyRoutes() {
        apiContext("/enr/v1/health", FamilyApiHandlers.familyHealth(runtime));
        apiContext("/enr/v1/models", FamilyApiHandlers.familyListModels(runtime));
        apiContext("/enr/v1/models/", FamilyApiHandlers.familyModelRoute(runtime));
        apiContext("/enr/v1/chat", FamilyApiHandlers.familyChat(runtime));
        apiContext("/enr/v1/chat/stream", FamilyApiHandlers.familyChatStream(runtime));
        apiContext("/enr/v1/runtime", FamilyApiHandlers.familyRuntime(runtime));
        apiContext("/enr/v1/providers", FamilyApiHandlers.familyProviders(runtime));
        apiContext("/enr/v1/capabilities", FamilyApiHandlers.familyCapabilities(runtime));
    }

    /**
     * Registers one API context. Every API surface is wrapped with
     * {@link HttpSupport#cors} so the Web Control Center origin can call it.
     */
    private void apiContext(String path, HttpHandler handler) {
        server.createContext(path, HttpSupport.cors(handler));
    }

    public void start() {
        server.start();
        LOG.info(() -> "ENR HTTP server listening on " + server.getAddress());
    }

    public InetSocketAddress address() {
        return server.getAddress();
    }

    public int port() {
        return server.getAddress().getPort();
    }

    @Override
    public void close() {
        server.stop(1);
        executor.shutdown();
    }

    private static final class RootHandler implements HttpHandler {
        private final boolean webUiEnabled;

        RootHandler(boolean webUiEnabled) {
            this.webUiEnabled = webUiEnabled;
        }

        @Override
        public void handle(HttpExchange exchange) throws IOException {
            JsonObject body = new JsonObject();
            body.put("name", "EVO Native Runtime (ENR)");
            body.put("version", "2.6.12");
            body.put("api", "/api/v1");
            body.put("familyApi", "/enr/v1");
            body.put("webUiEnabled", webUiEnabled);
            byte[] bytes = Json.write(body, false).getBytes(StandardCharsets.UTF_8);
            exchange.getResponseHeaders().set("Content-Type", "application/json; charset=utf-8");
            exchange.sendResponseHeaders(200, bytes.length);
            try (OutputStream out = exchange.getResponseBody()) {
                out.write(bytes);
            }
        }
    }
}
