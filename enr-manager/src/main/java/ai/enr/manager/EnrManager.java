package ai.enr.manager;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.inference.GenerationEngine;
import ai.enr.manager.backend.BackendManager;
import ai.enr.manager.catalog.Catalogs;
import ai.enr.manager.download.DownloadManager;
import ai.enr.manager.logs.LogBuffer;
import ai.enr.manager.models.DownloadState;
import ai.enr.manager.models.DownloadStatus;
import ai.enr.manager.models.ModelManagementService;
import ai.enr.manager.monitor.HardwareMonitor;
import ai.enr.manager.provider.ChatMessage;
import ai.enr.manager.provider.Provider;
import ai.enr.manager.provider.ProviderClient;
import ai.enr.manager.provider.ProviderRegistry;
import ai.enr.manager.provider.ProviderType;
import ai.enr.manager.router.ModelRouter;
import ai.enr.manager.store.GgufInspector;
import ai.enr.manager.store.ModelManifest;
import ai.enr.manager.store.ModelStore;
import ai.enr.runtime.EnrRuntime;
import ai.enr.runtime.ModelInstance;
import ai.enr.runtime.RuntimeConfig;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Consumer;
import java.util.logging.FileHandler;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * ENR Manager: the single authoritative facade for model management, provider
 * management, downloads, routing and diagnostics. The web UI, the CLI, the
 * REST API and the system service all delegate to this class — there is no
 * second registry, router or lifecycle implementation.
 */
public final class EnrManager implements AutoCloseable {

    public record ChatOptions(int maxTokens, Float temperature, Float topP, Integer topK,
                              Float repeatPenalty, Long seed, List<String> stop, boolean stream,
                              JsonArray tools) {

        public static ChatOptions defaults() {
            return new ChatOptions(256, null, null, null, null, null, List.of(), false, null);
        }
    }

    /**
     * Raised when a chat request carries tool definitions but the resolved
     * route cannot produce structured tool calls (text-only local models or
     * providers whose tool protocol is not translated). Handlers map this to
     * HTTP 400, mirroring real Ollama behavior.
     */
    public static final class ToolCallingUnsupportedException extends IllegalArgumentException {
        public ToolCallingUnsupportedException(String message) {
            super(message);
        }
    }

    private final EnrConfig config;
    private final LogBuffer log = new LogBuffer(2000);
    private final EnrRuntime runtime;
    private final ModelStore store;
    private final DownloadManager downloads = new DownloadManager();
    private final ProviderRegistry providers;
    private final ProviderClient providerClient = new ProviderClient();
    private final Catalogs catalogs;
    private final ModelRouter router;
    private final ModelManagementService modelManagement;
    private final HardwareMonitor hardware = new HardwareMonitor();
    private final BackendManager backendManager;
    private final long startedAt = System.currentTimeMillis();
    private final AtomicReference<FileHandler> logFileHandler = new AtomicReference<>();
    private volatile boolean closed = false;

    public EnrManager(EnrConfig config) {
        this.config = config;
        try {
            Files.createDirectories(config.dataDir());
            Files.createDirectories(config.modelsDir());
            Files.createDirectories(config.logDir());
        } catch (IOException e) {
            throw new IllegalStateException("Failed to create ENR directories under "
                    + config.dataDir() + ": " + e.getMessage(), e);
        }
        installLogHandlers();
        this.store = new ModelStore(config, log);
        this.providers = new ProviderRegistry(config.dataDir(), log);
        this.catalogs = new Catalogs(config, log);
        this.router = new ModelRouter(store, providers, log);
        RuntimeConfig runtimeConfig = RuntimeConfig.builder()
                .host(config.host())
                .port(config.port())
                .modelDirectories(config.modelDirectories())
                .preferredBackend(config.preferredBackend())
                .allowCudaFallback(config.allowCudaFallback())
                .maxConcurrentSessions(config.maxConcurrentSessions())
                .defaultMaxTokens(config.defaultMaxTokens())
                .sessionIdleTimeoutSeconds(config.sessionIdleTimeoutSeconds())
                .requestTimeoutSeconds(config.requestTimeoutSeconds())
                .enableMetrics(config.enableMetrics())
                .build();
        this.runtime = new EnrRuntime(runtimeConfig);
        this.backendManager = new BackendManager(
                config.modelProviders().getString("ollama.endpoint", BackendManager.DEFAULT_OLLAMA_ENDPOINT),
                providerClient, store, log);
        this.backendManager.initialize();
        downloads.addListener(new DownloadManager.Listener() {
            @Override
            public void onChanged(DownloadManager.Job job) {
                log.info("downloads", "Download " + job.name() + ": " + job.status().name().toLowerCase()
                        + progress(job));
            }

            @Override
            public void onCompleted(DownloadManager.Job job) {
                log.info("downloads", "Download finished: " + job.name() + " -> " + job.targetFile());
            }
        });
        this.modelManagement = new ModelManagementService(
                ModelManagementService.configsFromJson(config.modelProviders()),
                config.dataDir().resolve("model-download-jobs.json"), log);
        modelManagement.addListener(new ModelManagementService.Listener() {
            private final java.util.Map<String, DownloadState> lastStates = new java.util.concurrent.ConcurrentHashMap<>();

            @Override
            public void onChanged(DownloadStatus status) {
                DownloadState previous = lastStates.put(status.jobId(), status.state());
                if (previous != status.state()) {
                    log.info("models", "Model pull " + status.state().name().toLowerCase()
                            + ": " + status.providerId() + "/" + status.modelId()
                            + progress(status.totalBytes(), status.completedBytes()));
                }
            }

            @Override
            public void onTerminal(DownloadStatus status) {
                lastStates.put(status.jobId(), status.state());
                log.info("models", "Model pull finished (" + status.state().name().toLowerCase()
                        + "): " + status.providerId() + "/" + status.modelId()
                        + (status.error().isBlank() ? "" : " - " + status.error()));
            }
        });
        log.info("enr", "ENR Manager started (data dir " + config.dataDir() + ", models dir "
                + config.modelsDir() + ")");
    }

    private static String progress(DownloadManager.Job job) {
        if (job.totalBytes() > 0) {
            long percent = job.completedBytes() * 100 / job.totalBytes();
            return " (" + percent + "%, " + job.completedBytes() + "/" + job.totalBytes() + " bytes)";
        }
        return " (" + job.completedBytes() + " bytes)";
    }

    private static String progress(long totalBytes, long completedBytes) {
        if (totalBytes > 0) {
            long percent = completedBytes * 100 / totalBytes;
            return " (" + percent + "%, " + completedBytes + "/" + totalBytes + " bytes)";
        }
        return " (" + completedBytes + " bytes)";
    }

    private void installLogHandlers() {
        Logger root = Logger.getLogger("");
        root.addHandler(log.handler());
        try {
            FileHandler handler = new FileHandler(config.logDir().resolve("enr.log").toString(),
                    5 * 1024 * 1024, 3, true);
            handler.setFormatter(new java.util.logging.SimpleFormatter());
            handler.setLevel(Level.INFO);
            root.addHandler(handler);
            logFileHandler.set(handler);
        } catch (IOException e) {
            log.warn("enr", "Failed to open log file in " + config.logDir() + ": " + e.getMessage());
        }
    }

    // ------------------------------------------------------------ accessors

    public EnrConfig config() {
        return config;
    }

    public EnrRuntime runtime() {
        return runtime;
    }

    public ModelStore store() {
        return store;
    }

    public DownloadManager downloads() {
        return downloads;
    }

    public ModelManagementService modelManagement() {
        return modelManagement;
    }

    public ProviderRegistry providers() {
        return providers;
    }

    public ModelRouter router() {
        return router;
    }

    public BackendManager backendManager() {
        return backendManager;
    }

    public LogBuffer logBuffer() {
        return log;
    }

    public long startedAt() {
        return startedAt;
    }

    // ------------------------------------------------------------ models

    /** Installed models merged with live runtime state (loaded/backend). */
    public JsonObject listModels() {
        JsonObject root = new JsonObject();
        JsonArray arr = new JsonArray();
        for (ModelStore.StoredModel stored : store.list()) {
            JsonObject obj = stored.manifest().toJson();
            obj.put("artifact_present", stored.artifactPresent());
            ModelInstance loaded = runtime.models().get(stored.id());
            obj.put("loaded", loaded != null);
            obj.put("state", loaded == null ? "not_loaded" : loaded.state().name().toLowerCase());
            obj.put("backend", loaded == null ? "" : loaded.backend().name());
            obj.put("execution_path", loaded == null ? "" : loaded.executionPath());
            obj.put("fused", loaded != null && loaded.fused());
            obj.put("active_sessions", loaded == null ? 0 : loaded.activeSessions());
            arr.add(obj);
        }
        root.put("models", arr);
        root.put("models_dir", config.modelsDir().toString());
        return root;
    }

    public JsonObject modelDetails(String id) {
        ModelStore.StoredModel stored = store.find(id);
        if (stored == null) {
            throw new IllegalArgumentException("Model not installed: " + id);
        }
        JsonObject obj = stored.manifest().toJson();
        obj.put("artifact_present", stored.artifactPresent());
        JsonObject meta = ggufMetadata(stored);
        if (meta != null) {
            obj.put("architecture", meta.getString("architecture", ""));
            obj.put("parameters", meta.getLong("parameter_count", 0));
            obj.put("max_seq_len", meta.getLong("context_length", 0));
            obj.put("quantization", meta.getString("file_type", ""));
        }
        ModelInstance loaded = runtime.models().get(id);
        obj.put("loaded", loaded != null);
        if (loaded != null) {
            obj.put("state", loaded.state().name().toLowerCase());
            obj.put("backend", loaded.backend().name());
            obj.put("execution_path", loaded.executionPath());
            obj.put("fused", loaded.fused());
            if (!loaded.fused()) {
                obj.put("fused_fallback_reason", loaded.fusedFallbackReason());
            }
            obj.put("vram_bytes", loaded.vramBytes());
            obj.put("active_sessions", loaded.activeSessions());
            obj.put("total_requests", loaded.totalRequests());
            obj.put("parameters", loaded.loadedModel().totalParameters());
            obj.put("architecture", loaded.loadedModel().architecture().family());
            obj.put("max_seq_len", loaded.loadedModel().architecture().maxSeqLen());
        }
        return obj;
    }

    /** Loads (starts) an installed model; verifies the real runtime state. */
    public JsonObject startModel(String id, String backend) throws Exception {
        Path file = store.modelFile(id);
        if (file == null) {
            throw new IllegalArgumentException("Model not installed: " + id);
        }
        if (!Files.isRegularFile(file)) {
            throw new IllegalStateException("Model artifact missing for " + id + ": " + file);
        }
        ModelInstance model = runtime.loadModel(file, id,
                backend == null || backend.isBlank() ? null : backend);
        if (model.state() != ModelInstance.State.READY) {
            throw new IllegalStateException("Model " + id + " did not reach READY state: " + model.state());
        }
        log.info("enr", "Model started: " + id + " (backend " + model.backend().name() + ")");
        return modelDetails(id);
    }

    public void stopModel(String id, boolean force) {
        if (runtime.models().get(id) == null) {
            throw new IllegalArgumentException("Model not loaded: " + id);
        }
        runtime.unloadModel(id, force);
        if (runtime.models().get(id) != null) {
            throw new IllegalStateException("Model " + id + " still loaded after unload");
        }
        log.info("enr", "Model stopped: " + id);
    }

    public JsonObject removeModel(String id) throws IOException {
        return removeModel(id, false);
    }

    /**
     * Removes a model. Always unloads it from the runtime first. With
     * {@code force}, externally discovered models are deleted from their source
     * (Ollama-discovered models are removed through Ollama when it is available;
     * otherwise the artifact file is deleted directly).
     */
    public JsonObject removeModel(String id, boolean force) throws IOException {
        if (runtime.models().get(id) != null) {
            runtime.unloadModel(id, true);
        }
        ModelStore.StoredModel stored = store.find(id);
        boolean ollamaDiscovered = stored != null && stored.manifest().source() != null
                && stored.manifest().source().startsWith("ollama");
        if (force && ollamaDiscovered) {
            String error = deleteFromOllama(id);
            if (error == null) {
                log.info("ollama", "Removed " + id + " through Ollama");
                if (store.find(id) == null) {
                    return listModels();
                }
            } else {
                log.warn("ollama", "Could not remove " + id + " through Ollama ("
                        + error + "); deleting the discovered artifact directly");
            }
        }
        store.remove(id, force);
        return listModels();
    }

    /** Best-effort Ollama model deletion; returns null on success. */
    private String deleteFromOllama(String id) {
        if (backendManager == null || !backendManager.ollamaAvailable()) {
            return "Ollama is not available";
        }
        try {
            JsonObject body = new JsonObject();
            body.put("model", id);
            HttpRequest request = HttpRequest.newBuilder()
                    .uri(URI.create(backendManager.endpoint() + "/api/delete"))
                    .header("Content-Type", "application/json")
                    .timeout(java.time.Duration.ofSeconds(30))
                    .method("DELETE", HttpRequest.BodyPublishers.ofString(Json.write(body, false)))
                    .build();
            HttpResponse<String> response = HttpClient.newHttpClient()
                    .send(request, HttpResponse.BodyHandlers.ofString());
            if (response.statusCode() >= 200 && response.statusCode() < 300) {
                return null;
            }
            return "HTTP " + response.statusCode() + " " + response.body();
        } catch (Exception e) {
            return e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage();
        }
    }

    public JsonObject importModel(Path source, String id) throws IOException {
        ModelManifest manifest = store.importModel(source, id);
        return modelDetails(manifest.id());
    }

    /**
     * Copies an installed local model under a new identifier (Ollama
     * {@code /api/copy}). The artifact is duplicated and a fresh manifest is
     * written; the source model is left untouched.
     */
    public void copyModel(String source, String destination) throws IOException {
        ModelStore.StoredModel src = store.find(source);
        if (src == null) {
            throw new IllegalArgumentException("Model not installed: " + source);
        }
        Path file = src.manifest().modelFile();
        if (file == null || !Files.isRegularFile(file)) {
            throw new IllegalArgumentException("Source model artifact is missing: " + source);
        }
        store.importModel(file, destination);
        log.info("enr", "Copied model " + source + " -> " + destination);
    }

    public JsonObject verifyModel(String id) {
        boolean ok = store.verify(id);
        log.info("enr", "Verification for " + id + ": " + (ok ? "OK" : "FAILED"));
        JsonObject response = new JsonObject();
        response.put("id", id);
        response.put("verified", ok);
        return response;
    }

    /**
     * Makes an installed, ENR-managed GGUF model available to a running Ollama
     * as an optional secondary consumer, via Ollama's Modelfile import
     * mechanism ({@code POST /api/create} with {@code FROM <absolute path>}).
     * The canonical ENR copy is never moved; Ollama imports the artifact into
     * its own storage and ENR remains the primary owner and default inference
     * provider.
     */
    public JsonObject exportToOllama(String id) throws IOException {
        ModelStore.StoredModel stored = store.find(id);
        if (stored == null) {
            throw new IllegalArgumentException("Model not installed: " + id);
        }
        if (!"gguf".equals(stored.manifest().format())) {
            throw new IllegalArgumentException("Only GGUF models can be made available to Ollama: " + id);
        }
        Path file = stored.manifest().modelFile();
        if (file == null || !Files.isRegularFile(file)) {
            throw new IllegalStateException("Model artifact missing for " + id + ": " + file);
        }
        if (!backendManager.ollamaAvailable()) {
            throw new IllegalStateException("Ollama backend is not available at "
                    + backendManager.endpoint());
        }
        String modelfile = "FROM " + file.toAbsolutePath() + "\n";
        JsonObject body = new JsonObject();
        body.put("name", id);
        body.put("modelfile", modelfile);
        HttpRequest request = HttpRequest.newBuilder()
                .uri(URI.create(backendManager.endpoint() + "/api/create"))
                .header("Content-Type", "application/json")
                .timeout(java.time.Duration.ofSeconds(120))
                .POST(HttpRequest.BodyPublishers.ofString(Json.write(body, false)))
                .build();
        HttpResponse<String> response;
        try {
            response = HttpClient.newHttpClient().send(request, HttpResponse.BodyHandlers.ofString());
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IOException("Interrupted while exporting model " + id + " to Ollama", e);
        }
        if (response.statusCode() != 200) {
            throw new IOException("Ollama create failed with HTTP " + response.statusCode()
                    + ": " + response.body());
        }
        JsonObject result = new JsonObject();
        result.put("id", id);
        result.put("provider", "ollama");
        result.put("available", true);
        log.info("enr", "Model " + id + " made available to Ollama (" + backendManager.endpoint() + ")");
        return result;
    }

    /** Resolves and starts a catalog download; returns the download job id. */
    public String pullModel(String ref) throws IOException {
        Catalogs.ResolvedDownload resolved = catalogs.resolveDownload(ref);
        String name = ModelStore.sanitizeId(modelName(ref));
        Path targetDir = config.modelsDir().resolve(name);
        String targetFile = targetDir.resolve(name + ".gguf").toString();
        log.info("enr", "Pull requested: " + ref + " -> " + resolved.url()
                + (resolved.sizeBytes() > 0 ? " (" + humanBytes(resolved.sizeBytes()) + ")" : "")
                + (resolved.digest().isBlank() ? " (no digest)" : " (digest " + resolved.digest() + ")"));
        Map<String, String> headers = Map.of();
        if (!config.huggingFaceToken().isBlank()
                && resolved.url().startsWith(stripSlash(config.huggingFaceApiUrl()))) {
            headers = Map.of("Authorization", "Bearer " + config.huggingFaceToken());
        }
        Map<String, String> finalHeaders = headers;
        return downloads.start(resolved.name(), resolved.url(), Path.of(targetFile), resolved.digest(),
                finalHeaders, job -> {
            try {
                store.registerDownload(name, Path.of(job.targetFile()), job.digest(),
                        job.totalBytes(), "catalog:" + resolved.name());
                log.info("enr", "Pull completed and registered: " + name);
            } catch (Exception e) {
                log.error("enr", "Pull completed but registration failed for " + name + ": " + e.getMessage());
            }
        });
    }

    private static String stripSlash(String url) {
        return url == null ? "" : url.replaceAll("/+$", "");
    }

    /** Renders a byte count for operator-facing logs (e.g. "5.6 GB"). */
    private static String humanBytes(long bytes) {
        if (bytes < 1024) {
            return bytes + " B";
        }
        String[] units = {"KB", "MB", "GB", "TB"};
        double value = bytes;
        int unit = -1;
        while (value >= 1024 && unit < units.length - 1) {
            value /= 1024;
            unit++;
        }
        return String.format("%.1f %s", value, units[unit]);
    }

    /**
     * Ensures a model reference is downloaded and registered, returning its
     * local id. When the model is already installed it returns immediately
     * without downloading; otherwise it starts a pull and returns the download
     * job id for progress monitoring.
     */
    public JsonObject ensureAvailable(String ref) throws IOException {
        String name = ModelStore.sanitizeId(modelName(ref));
        // A reference that already matches an installed model id (exact or
        // derived) must not be re-resolved or re-downloaded.
        ModelStore.StoredModel installed = store.find(ref);
        if (installed == null) {
            installed = store.find(name);
        }
        if (installed != null) {
            JsonObject response = new JsonObject();
            response.put("id", installed.id());
            response.put("installed", true);
            response.put("download_id", "");
            return response;
        }
        String jobId = pullModel(ref);
        JsonObject response = new JsonObject();
        response.put("id", name);
        response.put("installed", false);
        response.put("download_id", jobId);
        return response;
    }

    private static String modelName(String ref) {
        String name = ref;
        boolean hf = false;
        if (name.startsWith("hf:")) {
            name = name.substring(3);
            hf = true;
        } else if (name.startsWith("hf.co/") || name.startsWith("huggingface.co/")) {
            name = name.substring(name.indexOf('/') + 1);
            hf = true;
        } else if (name.startsWith("ollama:")) {
            name = name.substring("ollama:".length());
        }
        name = name.strip();
        if (hf) {
            int colon = name.lastIndexOf(':');
            String quant = "";
            String path = name;
            if (colon > 0 && name.indexOf('/', colon) < 0) {
                quant = name.substring(colon + 1);
                path = name.substring(0, colon);
            }
            String basename = path.substring(path.lastIndexOf('/') + 1);
            basename = basename.replaceAll("(?i)-gguf$", "");
            basename = basename.replaceAll("(?i)\\.gguf$", "");
            return quant.isBlank() ? basename : basename + ":" + quant;
        }
        int colon = name.lastIndexOf(':');
        if (colon > 0) {
            name = name.substring(0, colon);
        }
        int slash = name.lastIndexOf('/');
        if (slash >= 0) {
            name = name.substring(slash + 1);
        }
        return name;
    }

    public JsonObject searchCatalog(String query, int limit) {
        Catalogs.SearchResult result = catalogs.search(query, limit);
        JsonObject root = new JsonObject();
        JsonArray models = new JsonArray();
        for (Catalogs.CatalogModel model : result.models()) {
            JsonObject entry = new JsonObject();
            entry.put("id", model.id());
            entry.put("source", model.source());
            entry.put("description", model.description());
            entry.put("size_bytes", model.sizeBytes());
            models.add(entry);
        }
        root.put("models", models);
        JsonArray errors = new JsonArray();
        for (String error : result.errors()) {
            errors.add(error);
        }
        root.put("errors", errors);
        return root;
    }

    // ------------------------------------------------------------ providers

    public JsonObject addProvider(String id, String typeId, String name, String baseUrl,
                                  String apiKey, boolean enabled) {
        ProviderType type = ProviderType.fromId(typeId);
        Provider provider = new Provider(id == null || id.isBlank() ? type.id() : id,
                type, name, baseUrl == null || baseUrl.isBlank() ? ProviderType.defaultBaseUrl(type) : baseUrl,
                apiKey, enabled);
        providers.put(provider);
        return provider.toJson();
    }

    public JsonObject updateProvider(String id, String name, String baseUrl, String apiKey,
                                     Boolean enabled) {
        Provider existing = providers.require(id);
        Provider updated = existing.withConfig(name, baseUrl, apiKey,
                enabled == null ? existing.enabled() : enabled);
        providers.put(updated);
        return updated.toJson();
    }

    public JsonObject deleteProvider(String id) {
        providers.remove(id);
        return providers.toJson();
    }

    public JsonObject testProvider(String id) {
        Provider provider = providers.require(id);
        ProviderClient.TestResult result = providers.test(provider);
        JsonObject response = new JsonObject();
        response.put("provider", id);
        response.put("ok", result.ok());
        response.put("message", result.message());
        response.put("elapsed_ms", result.elapsedMs());
        JsonArray models = new JsonArray();
        for (String model : result.models()) {
            models.add(model);
        }
        response.put("models", models);
        return response;
    }

    public JsonObject providerModels(String id) {
        Provider provider = providers.require(id);
        JsonObject response = new JsonObject();
        response.put("provider", id);
        JsonArray models = new JsonArray();
        for (String model : providers.models(provider)) {
            models.add(model);
        }
        response.put("models", models);
        return response;
    }

    public JsonObject providerHealth(String id) {
        Provider provider = providers.require(id);
        JsonObject response = new JsonObject();
        response.put("provider", id);
        response.put("enabled", provider.enabled());
        response.put("last_test_ok", provider.lastTestOk());
        response.put("last_test_at", provider.lastTestAt());
        response.put("last_test_message", provider.lastTestMessage());
        response.put("connected", provider.lastTestOk()
                && System.currentTimeMillis() - provider.lastTestAt() < 300_000);
        return response;
    }

    // ------------------------------------------------------------ chat

    public JsonObject chat(String modelName, List<ChatMessage> messages, ChatOptions options) {
        long started = System.currentTimeMillis();
        validateTools(modelName, options);
        ModelRouter.Route route = resolve(modelName);
        logRequest(modelName, route, messages, options);
        if (route.target() == ModelRouter.Route.Target.LOCAL) {
            return chatLocal(route.modelId(), messages, options, started);
        }
        return chatProvider(route, messages, options, started, null);
    }

    /**
     * Resolves a model name, falling back to the automatically discovered
     * Ollama backend when the name is not installed locally and not exposed by
     * a configured provider. The implicit Ollama provider is not persisted and
     * only exists while the Ollama backend is actually available.
     */
    private ModelRouter.Route resolve(String modelName) {
        try {
            return router.resolve(modelName);
        } catch (IllegalArgumentException e) {
            if (backendManager.ollamaAvailable()
                    && backendManager.ollamaModels().contains(modelName)) {
                return new ModelRouter.Route(ModelRouter.Route.Target.PROVIDER, modelName,
                        new Provider("ollama", ProviderType.OLLAMA, "Ollama",
                                backendManager.endpoint(), "", true));
            }
            throw e;
        }
    }

    private void logRequest(String modelName, ModelRouter.Route route,
                            List<ChatMessage> messages, ChatOptions options) {
        log.info("chat", "request model=" + modelName
                + " target=" + route.target().name().toLowerCase()
                + (route.provider() != null ? " provider=" + route.provider().id() : "")
                + " messages=" + messages.size()
                + " tools=" + (options.tools() == null ? 0 : options.tools().size())
                + " stream=" + options.stream());
    }

    /** Streams chat output; final chunk has done=true. */
    public void chatStream(String modelName, List<ChatMessage> messages, ChatOptions options,
                           Consumer<JsonObject> onChunk) throws IOException {
        long started = System.currentTimeMillis();
        validateTools(modelName, options);
        ModelRouter.Route route = resolve(modelName);
        logRequest(modelName, route, messages, options);
        if (route.target() == ModelRouter.Route.Target.LOCAL) {
            chatLocalStream(route.modelId(), messages, options, started, onChunk);
        } else {
            try {
                providerClient.chatStream(route.provider(), route.modelId(), messages,
                        new ProviderClient.ChatOptions(options.maxTokens(), options.temperature(),
                                options.topP(), options.topK(), options.seed(), options.stop(),
                                options.stream(), options.tools()), chunk -> {
                            JsonObject obj = new JsonObject();
                            obj.put("content", chunk.content());
                            obj.put("done", chunk.done());
                            String finish = chunk.finishReason();
                            if ((finish == null || finish.isBlank()) && chunk.toolCalls() != null) {
                                finish = "tool_calls";
                            }
                            obj.put("finish_reason", finish == null ? "" : finish);
                            if (chunk.toolCalls() != null) {
                                obj.put("tool_calls", chunk.toolCalls());
                            }
                            if (chunk.reasoningContent() != null) {
                                obj.put("reasoning_content", chunk.reasoningContent());
                            }
                            obj.put("prompt_tokens", chunk.promptTokens());
                            obj.put("completion_tokens", chunk.completionTokens());
                            obj.put("elapsed_ms", System.currentTimeMillis() - started);
                            onChunk.accept(obj);
                        });
            } catch (Exception e) {
                String message = e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage();
                JsonObject obj = new JsonObject();
                obj.put("content", "");
                obj.put("done", true);
                obj.put("finish_reason", "error");
                obj.put("error", message);
                onChunk.accept(obj);
            }
        }
    }

    private JsonObject chatLocal(String modelId, List<ChatMessage> messages, ChatOptions options,
                                 long started) {
        ensureLoaded(modelId);
        String prompt = buildPromptFor(modelId, messages);
        EnrRuntime.InferenceOptions inferenceOptions = new EnrRuntime.InferenceOptions(
                options.maxTokens() > 0 ? options.maxTokens() : config.defaultMaxTokens(),
                samplingFrom(options), stopTokensFrom(modelId, options), null, null);
        EnrRuntime.TextResult result = runtime.infer(modelId, prompt, inferenceOptions, null);
        JsonObject response = new JsonObject();
        response.put("content", result.text());
        response.put("model", modelId);
        response.put("local", true);
        response.put("finish_reason", finishReason(result.reason()));
        response.put("prompt_tokens", result.promptTokens());
        response.put("completion_tokens", result.generatedTokens());
        response.put("elapsed_ms", System.currentTimeMillis() - started);
        if (result.failed()) {
            response.put("error", result.error() == null ? "native inference failed" : result.error());
            response.put("error_status", 500);
        }
        return response;
    }

    private void chatLocalStream(String modelId, List<ChatMessage> messages, ChatOptions options,
                                 long started, Consumer<JsonObject> onChunk) {
        ensureLoaded(modelId);
        String prompt = buildPromptFor(modelId, messages);
        EnrRuntime.InferenceOptions inferenceOptions = new EnrRuntime.InferenceOptions(
                options.maxTokens() > 0 ? options.maxTokens() : config.defaultMaxTokens(),
                samplingFrom(options), stopTokensFrom(modelId, options), null, null);
        EnrRuntime.TextResult result = runtime.inferStream(modelId, prompt, inferenceOptions,
                (tokenId, piece) -> {
                    JsonObject obj = new JsonObject();
                    obj.put("content", piece);
                    obj.put("done", false);
                    obj.put("finish_reason", "");
                    obj.put("elapsed_ms", System.currentTimeMillis() - started);
                    onChunk.accept(obj);
                }).future().join();
        JsonObject obj = new JsonObject();
        obj.put("content", "");
        obj.put("done", true);
        obj.put("finish_reason", finishReason(result.reason()));
        obj.put("prompt_tokens", result.promptTokens());
        obj.put("completion_tokens", result.generatedTokens());
        obj.put("elapsed_ms", System.currentTimeMillis() - started);
        if (result.failed()) {
            obj.put("error", result.error() == null ? "native inference failed" : result.error());
        }
        onChunk.accept(obj);
    }

    private JsonObject chatProvider(ModelRouter.Route route, List<ChatMessage> messages,
                                    ChatOptions options, long started, Object unused) {
        ProviderClient.ChatResult result = providerClient.chat(route.provider(), route.modelId(),
                messages, new ProviderClient.ChatOptions(options.maxTokens(), options.temperature(),
                        options.topP(), options.topK(), options.seed(), options.stop(), options.stream(),
                        options.tools()));
        JsonObject response = new JsonObject();
        response.put("content", result.content());
        response.put("model", route.modelId());
        response.put("provider", route.provider().id());
        response.put("local", false);
        response.put("finish_reason", result.finishReason());
        if (result.toolCalls() != null) {
            response.put("tool_calls", result.toolCalls());
        }
        if (result.reasoningContent() != null) {
            response.put("reasoning_content", result.reasoningContent());
        }
        response.put("prompt_tokens", result.promptTokens());
        response.put("completion_tokens", result.completionTokens());
        response.put("elapsed_ms", System.currentTimeMillis() - started);
        if (!result.ok()) {
            response.put("error", result.error());
            response.put("error_status", result.status());
        }
        return response;
    }

    /**
     * Tool calling is only relayed for OpenAI-compatible provider routes and
     * explicitly rejected everywhere else — never silently dropped. Local
     * native models are text-only and cannot emit structured tool calls.
     * Called by chat/chatStream and pre-flight by streaming handlers before
     * response headers are committed.
     */
    public void validateTools(String modelName, ChatOptions options) {
        if (options.tools() == null || options.tools().size() == 0) {
            return;
        }
        ModelRouter.Route route = resolve(modelName);
        if (route.target() == ModelRouter.Route.Target.LOCAL) {
            throw new ToolCallingUnsupportedException("Model '" + modelName
                    + "' does not support tools (local ENR models are text-only)");
        }
        ProviderType type = route.provider().type();
        if (type == ProviderType.ANTHROPIC || type == ProviderType.GEMINI || type == ProviderType.NATIVE) {
            throw new ToolCallingUnsupportedException("Tool calling is not supported for provider type "
                    + type.id());
        }
    }

    static String buildPrompt(List<ChatMessage> messages) {
        return ChatTemplates.renderPlain(messages);
    }

    /** Renders the chat prompt for a model, applying its chat template when recognised. */
    private String buildPromptFor(String modelId, List<ChatMessage> messages) {
        ModelInstance model = runtime.models().get(modelId);
        String chatTemplate = model == null || model.loadedModel().tokenizer() == null
                ? "" : model.loadedModel().tokenizer().chatTemplate();
        if (ChatTemplates.isLlama3(chatTemplate)) {
            return ChatTemplates.renderLlama3(messages);
        }
        if (ChatTemplates.isChatML(chatTemplate)) {
            return ChatTemplates.renderChatML(messages);
        }
        return ChatTemplates.renderPlain(messages);
    }

    /** Lazily loads a local model when a chat request targets it. */
    private void ensureLoaded(String modelId) {
        if (runtime.models().get(modelId) != null) {
            return;
        }
        Path file = store.modelFile(modelId);
        if (file == null) {
            throw new IllegalArgumentException("Model not installed: " + modelId);
        }
        try {
            runtime.loadModel(file, modelId, null);
        } catch (Exception e) {
            throw new IllegalStateException("Failed to auto-load model " + modelId + ": " + e.getMessage(), e);
        }
        if (runtime.models().get(modelId) == null) {
            throw new IllegalStateException("Model " + modelId + " failed to load");
        }
    }

    /**
     * Native embedding extraction for a local model: mean-pooled final hidden
     * states per input. Produced directly by the ENR runtime, never proxied.
     */
    public JsonObject embedLocal(String modelId, List<String> inputs) {
        ensureLoaded(modelId);
        ModelInstance model = runtime.models().get(modelId);
        JsonArray embeddings = new JsonArray();
        int promptTokens = 0;
        for (String input : inputs) {
            float[] vector = runtime.embed(modelId, input == null ? "" : input);
            JsonArray values = new JsonArray();
            for (float v : vector) {
                values.add(v);
            }
            embeddings.add(values);
            promptTokens += model.tokenizer().encodeToArray(input == null ? "" : input).length;
        }
        JsonObject response = new JsonObject();
        response.put("embeddings", embeddings);
        response.put("prompt_eval_count", promptTokens);
        return response;
    }

    private static ai.enr.inference.sample.SamplingConfig samplingFrom(ChatOptions options) {
        var sampling = ai.enr.inference.sample.SamplingConfig.defaults();
        if (options.temperature() != null) {
            sampling = sampling.withTemperature(options.temperature());
        }
        if (options.topP() != null) {
            sampling = sampling.withTopP(options.topP());
        }
        if (options.topK() != null) {
            sampling = sampling.withTopK(options.topK());
        }
        if (options.repeatPenalty() != null) {
            sampling = sampling.withRepeatPenalty(options.repeatPenalty());
        }
        if (options.seed() != null) {
            sampling = sampling.withSeed(options.seed());
        }
        return sampling;
    }

    /**
     * Maps Ollama/OpenAI stop strings to native stop token ids. Only strings
     * that tokenize to a single token can be honored by the token-id-based
     * generation loop; multi-token stop strings are ignored rather than
     * silently mis-applied.
     */
    private java.util.Set<Integer> stopTokensFrom(String modelId, ChatOptions options) {
        if (options.stop() == null || options.stop().isEmpty()) {
            return java.util.Set.of();
        }
        ModelInstance model = runtime.models().get(modelId);
        if (model == null) {
            return java.util.Set.of();
        }
        java.util.Set<Integer> ids = new java.util.LinkedHashSet<>();
        for (String stop : options.stop()) {
            if (stop == null || stop.isBlank()) {
                continue;
            }
            int[] tokens = model.tokenizer().encodeToArray(stop);
            if (tokens.length == 1) {
                ids.add(tokens[0]);
            }
        }
        return ids;
    }

    /**
     * Native termination reason → wire finish reason. {@code length} (the OpenAI
     * convention) marks truncation by the output or context limit;
     * {@code MAX_SEQ_LEN_REACHED} means the prompt already exceeded the model's
     * context window and zero completion tokens were generated — never reported
     * as a clean {@code stop}.
     */
    private static String finishReason(GenerationEngine.TerminationReason reason) {
        return switch (reason) {
            case EOS_REACHED, STOP_TOKEN -> "stop";
            case MAX_TOKENS_REACHED, MAX_SEQ_LEN_REACHED -> "length";
            case CANCELLED -> "cancelled";
            case ERROR -> "error";
        };
    }

    // ------------------------------------------------------------ diagnostics

    public JsonObject dashboard() {
        JsonObject root = new JsonObject();
        root.put("server", serverInfo());
        root.put("hardware", hardware.toJson(runtime));
        root.put("active_requests", activeRequestsJson());
        root.put("models_installed", store.list().size());
        root.put("models_loaded", runtime.models().list().size());
        root.put("providers", providers.list().size());
        root.put("downloads_active", downloads.list().stream()
                .filter(j -> j.status() == DownloadManager.Status.RUNNING).count());
        root.put("backend", backendManager.status());
        return root;
    }

    private JsonObject serverInfo() {
        JsonObject server = new JsonObject();
        server.put("name", "ENR");
        server.put("version", "2.6.12");
        server.put("host", config.host());
        server.put("port", config.port());
        server.put("uptime_ms", System.currentTimeMillis() - startedAt);
        server.put("status", runtime.isRunning() && runtime.healthChecks().isEmpty() ? "healthy" : "degraded");
        server.put("api", "http://" + config.host() + ":" + config.port() + "/api/v1");
        server.put("ollama_api", "http://" + config.host() + ":" + config.port() + "/api");
        server.put("openai_api", "http://" + config.host() + ":" + config.port() + "/v1");
        server.put("web_ui_enabled", config.webUiEnabled() && config.webUiAutoStart());
        if (config.webUiEnabled() && config.webUiAutoStart()) {
            server.put("web_ui", "http://" + config.host() + ":" + config.port() + "/");
        }
        return server;
    }

    private JsonArray activeRequestsJson() {
        JsonArray arr = new JsonArray();
        for (EnrRuntime.ActiveStreamInfo stream : runtime.activeStreams()) {
            JsonObject entry = new JsonObject();
            entry.put("request_id", stream.requestId());
            entry.put("model", stream.modelId());
            entry.put("started_at", stream.startedAt());
            entry.put("elapsed_ms", System.currentTimeMillis() - stream.startedAt());
            entry.put("max_tokens", stream.maxTokens());
            arr.add(entry);
        }
        return arr;
    }

    public JsonObject diagnostics() {
        JsonObject root = new JsonObject();
        root.put("status", runtime.status());
        root.put("health", healthJson());
        root.put("hardware", hardware.toJson(runtime));
        root.put("metrics", runtime.metrics().toJson());
        root.put("active_requests", activeRequestsJson());
        root.put("backend", backendManager.status());
        JsonArray checks = new JsonArray();
        for (String failure : runtime.healthChecks()) {
            checks.add(failure);
        }
        root.put("health_checks", checks);
        return root;
    }

    /** Unified model catalog: native + Ollama models with backend availability. */
    public JsonObject unifiedModels() {
        return backendManager.unifiedModels();
    }

    private JsonObject healthJson() {
        boolean healthy = runtime.isRunning() && runtime.healthChecks().isEmpty();
        JsonObject health = new JsonObject();
        health.put("status", healthy ? "healthy" : "unhealthy");
        health.put("uptime_ms", System.currentTimeMillis() - startedAt);
        return health;
    }

    public JsonObject logs(String source, int tail) {
        List<LogBuffer.Entry> entries = log.recent(tail);
        JsonObject root = new JsonObject();
        JsonArray arr = new JsonArray();
        for (LogBuffer.Entry entry : entries) {
            if (source != null && !source.isBlank() && !"all".equals(source)
                    && !entry.logger().startsWith(source)) {
                continue;
            }
            JsonObject obj = new JsonObject();
            obj.put("timestamp_ms", entry.timestampMs());
            obj.put("level", entry.level());
            obj.put("logger", entry.logger());
            obj.put("message", entry.message());
            arr.add(obj);
        }
        root.put("logs", arr);
        root.put("total", log.size());
        return root;
    }

    /** Pulls all local artifacts into one view for UI + Ollama /api/tags. */
    public JsonArray ollamaTags() {
        JsonArray models = new JsonArray();
        for (ModelStore.StoredModel stored : store.list()) {
            JsonObject entry = new JsonObject();
            entry.put("name", stored.id());
            entry.put("model", stored.id());
            entry.put("modified_at", stored.manifest().installedAt() == 0
                    ? java.time.Instant.now().toString() : java.time.Instant.ofEpochMilli(
                    stored.manifest().installedAt()).toString());
            entry.put("size", Math.max(stored.manifest().sizeBytes(), 0));
            entry.put("digest", "sha256:" + stored.manifest().digest());
            JsonObject details = new JsonObject();
            details.put("format", stored.manifest().format());
            details.put("family", "gguf");
            details.put("parameter_size", "");
            details.put("quantization_level", "");
            entry.put("details", details);
            JsonArray capabilities = new JsonArray();
            capabilities.add("completion");
            entry.put("capabilities", capabilities);
            models.add(entry);
        }
        return models;
    }

    public JsonObject ollamaShow(String name) {
        ModelStore.StoredModel stored = store.find(name);
        if (stored == null) {
            throw new IllegalArgumentException("Model not installed: " + name);
        }
        JsonObject response = new JsonObject();
        response.put("license", "");
        response.put("modelfile", "# ENR model " + name + "\nFROM " + stored.manifest().fileName());
        response.put("parameters", "");
        response.put("template", "");

        JsonObject meta = ggufMetadata(stored);
        JsonObject details = new JsonObject();
        details.put("format", stored.manifest().format());
        details.put("family", meta == null ? "gguf" : meta.getString("architecture", "gguf"));
        details.put("parameter_size", meta != null && meta.getLong("parameter_count", 0) > 0
                ? meta.getLong("parameter_count", 0) + " parameters" : "");
        details.put("quantization_level", meta == null ? "" : meta.getString("file_type", ""));
        if (meta != null && meta.getLong("context_length", 0) > 0) {
            details.put("context_length", meta.getLong("context_length", 0));
        }
        response.put("details", details);

        JsonObject modelInfo = new JsonObject();
        if (meta != null) {
            modelInfo.put("general.architecture", meta.getString("architecture", ""));
            modelInfo.put("general.parameter_count", meta.getLong("parameter_count", 0));
            modelInfo.put("general.context_length", meta.getLong("context_length", 0));
            modelInfo.put("general.file_type", meta.getString("file_type", ""));
        }
        ModelInstance loaded = runtime.models().get(name);
        if (loaded != null) {
            details.put("parameter_size", loaded.loadedModel().totalParameters() + " parameters");
            details.put("context_length", loaded.loadedModel().architecture().maxSeqLen());
            modelInfo.put("general.parameter_count", loaded.loadedModel().totalParameters());
            modelInfo.put("general.context_length", loaded.loadedModel().architecture().maxSeqLen());
            modelInfo.put("general.architecture", loaded.loadedModel().architecture().family());
        }
        if (modelInfo.size() > 0) {
            response.put("model_info", modelInfo);
        }

        JsonArray capabilities = new JsonArray();
        capabilities.add("completion");
        response.put("capabilities", capabilities);
        return response;
    }

    /** GGUF header metadata for a model: cached manifest metadata or on-demand inspection. */
    private JsonObject ggufMetadata(ModelStore.StoredModel stored) {
        JsonObject meta = stored.manifest().metadata();
        if (meta != null) {
            return meta;
        }
        if ("gguf".equals(stored.manifest().format())) {
            Path file = stored.manifest().modelFile();
            if (file != null && Files.isRegularFile(file)) {
                try {
                    return GgufInspector.inspect(file);
                } catch (IOException ignored) {
                    return null;
                }
            }
        }
        return null;
    }

    public JsonObject ollamaPs() {
        JsonObject root = new JsonObject();
        JsonArray models = new JsonArray();
        for (ModelInstance model : runtime.models().list()) {
            JsonObject entry = new JsonObject();
            entry.put("name", model.id());
            entry.put("model", model.id());
            entry.put("size", model.totalWeightBytes());
            entry.put("digest", "");
            JsonObject details = new JsonObject();
            details.put("format", "gguf");
            details.put("family", "gguf");
            details.put("parameter_size", model.loadedModel().totalParameters() + " parameters");
            details.put("quantization_level", "");
            entry.put("details", details);
            entry.put("expires_at", java.time.Instant.now().plusSeconds(300).toString());
            entry.put("size_vram", model.backend().deviceInfo().type()
                    == ai.enr.compute.DeviceType.CUDA ? model.totalWeightBytes() : 0);
            models.add(entry);
        }
        root.put("models", models);
        return root;
    }

    public JsonObject version() {
        JsonObject response = new JsonObject();
        response.put("version", "2.6.12");
        response.put("name", "ENR");
        return response;
    }

    public boolean isClosed() {
        return closed;
    }

    @Override
    public void close() {
        closed = true;
        modelManagement.close();
        downloads.close();
        backendManager.close();
        providerClient.close();
        catalogs.close();
        runtime.shutdown();
        log.info("enr", "ENR Manager shut down");
        FileHandler handler = logFileHandler.get();
        if (handler != null) {
            handler.close();
        }
    }
}
