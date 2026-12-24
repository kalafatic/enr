package ai.enr.manager;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.inference.GenerationEngine;
import ai.enr.inference.hybrid.HybridComputeBackend;
import ai.enr.manager.backend.BackendManager;
import ai.enr.manager.config.EnrConfigurationService;
import ai.enr.manager.catalog.Catalogs;
import ai.enr.manager.clean.CleanupService;
import ai.enr.manager.download.ArtifactManifest;
import ai.enr.manager.download.DownloadManager;
import ai.enr.manager.download.ModelAcquisitionRequest;
import ai.enr.manager.download.ModelArtifactResolver;
import ai.enr.manager.download.ShardedModelDownloader;
import ai.enr.manager.logs.LogBuffer;
import ai.enr.manager.models.DownloadJob;
import ai.enr.manager.models.DownloadState;
import ai.enr.manager.models.DownloadStatus;
import ai.enr.manager.models.ModelManagementService;
import ai.enr.manager.models.ModelProviderContext;
import ai.enr.manager.migration.ModelMigrationCoordinator;
import ai.enr.manager.migration.OllamaApiClient;
import ai.enr.manager.migration.OllamaArtifactResolver;
import ai.enr.manager.monitor.HardwareMonitor;
import ai.enr.manager.provider.ChatMessage;
import ai.enr.manager.provider.Provider;
import ai.enr.manager.provider.ProviderClient;
import ai.enr.manager.provider.ProviderRegistry;
import ai.enr.manager.provider.ProviderType;
import ai.enr.manager.router.ModelRouteException;
import ai.enr.manager.router.ModelRouter;
import ai.enr.manager.router.NativeCapabilityException;
import ai.enr.manager.router.RoutingDecision;
import ai.enr.manager.store.GgufInspector;
import ai.enr.manager.store.ModelManifest;
import ai.enr.manager.store.ModelStore;
import ai.enr.manager.store.NativeReadiness;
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
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.Deque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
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
                              JsonArray tools, Integer numCtx, String providerMode) {

        /** Backwards-compatible constructor without explicit context/provider configuration. */
        public ChatOptions(int maxTokens, Float temperature, Float topP, Integer topK,
                           Float repeatPenalty, Long seed, List<String> stop, boolean stream,
                           JsonArray tools) {
            this(maxTokens, temperature, topP, topK, repeatPenalty, seed, stop, stream, tools, null, null);
        }

        /** Backwards-compatible constructor without explicit provider mode. */
        public ChatOptions(int maxTokens, Float temperature, Float topP, Integer topK,
                           Float repeatPenalty, Long seed, List<String> stop, boolean stream,
                           JsonArray tools, Integer numCtx) {
            this(maxTokens, temperature, topP, topK, repeatPenalty, seed, stop, stream, tools, numCtx, null);
        }

        public static ChatOptions defaults() {
            return new ChatOptions(256, null, null, null, null, null, List.of(), false, null, null, null);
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
    private final DownloadManager downloads;
    private final ShardedModelDownloader shardedDownloads;
    private final ModelArtifactResolver acquisitionResolver;
    private final ProviderRegistry providers;
    private final ProviderClient providerClient = new ProviderClient();
    private final Catalogs catalogs;
    private final ModelRouter router;
    private final ModelManagementService modelManagement;
    private final HardwareMonitor hardware = new HardwareMonitor();
    private final BackendManager backendManager;
    private final EnrConfigurationService configurationService;
    private final ModelMigrationCoordinator migrationCoordinator;
    private final CleanupService cleanup;
    private final long startedAt = System.currentTimeMillis();
    private final AtomicReference<FileHandler> logFileHandler = new AtomicReference<>();
    /** Bounded observability history of routing decisions (most recent last). */
    private final Deque<JsonObject> recentRouting = new ArrayDeque<>();
    private static final int MAX_ROUTING_HISTORY = 200;
    /** Native readiness cache keyed by model file path. */
    private final Map<String, CachedReadiness> readinessCache = new ConcurrentHashMap<>();
    /** GGUF header metadata cache keyed by model file path. */
    private final Map<String, CachedMetadata> metadataCache = new ConcurrentHashMap<>();
    private volatile boolean closed = false;

    private record CachedReadiness(long size, long mtime, NativeReadiness readiness) {
    }

    private record CachedMetadata(long size, long mtime, JsonObject metadata) {
    }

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
        this.downloads = new DownloadManager(config.downloadConcurrency());
        this.store = new ModelStore(config, log);
        this.providers = new ProviderRegistry(config.dataDir(), log);
        this.catalogs = new Catalogs(config, log);
        this.shardedDownloads = new ShardedModelDownloader(config, catalogs, downloads, store, log);
        this.acquisitionResolver = new ModelArtifactResolver(config, catalogs, log);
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
                .placementPolicy(config.placementPolicy())
                .gpuReserveBytes(config.gpuReserveBytes())
                .gpuBudgetBytes(config.gpuBudgetBytes())
                .expertCacheBytes(config.expertCacheBytes())
                .kvPlacement(config.kvPlacement())
                .hybridContextTokens(config.hybridContextTokens())
                .hybridBatchSize(config.hybridBatchSize())
                .build();
        this.runtime = new EnrRuntime(runtimeConfig);
        this.configurationService = new EnrConfigurationService(
                config.dataDir(), config, runtime);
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
        ModelProviderContext providerContext = new ModelProviderContext(
                config, store, catalogs, downloads, shardedDownloads, acquisitionResolver, log,
                modelId -> {
                    if (runtime.models().get(modelId) != null) {
                        runtime.unloadModel(modelId, true);
                    }
                });
        this.modelManagement = new ModelManagementService(
                ModelManagementService.configsFromJson(config.modelProviders()),
                config.dataDir().resolve("model-download-jobs.json"), log,
                ModelManagementService.class.getClassLoader(), providerContext);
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
        this.migrationCoordinator = new ModelMigrationCoordinator(this);
        this.cleanup = new CleanupService(this);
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

    /** Independent ENR configuration subsystem (versioned profiles, diagnostics, negotiation). */
    public EnrConfigurationService configuration() {
        return configurationService;
    }

    /** Transactional Ollama → ENR model adoption coordinator and journal. */
    public ModelMigrationCoordinator migrations() {
        return migrationCoordinator;
    }

    /** Unified CLEAN preview/execute/manifest service for ENR-owned data. */
    public CleanupService cleanup() {
        return cleanup;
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

    /** Sharded GGUF download orchestration (Hugging Face repositories). */
    public ShardedModelDownloader shardedDownloads() {
        return shardedDownloads;
    }

    /** Discovers the GGUF quantizations (shard sets) of a Hugging Face repository. */
    public List<Catalogs.GgufShardSet> discoverHuggingFaceShards(String repo) throws IOException {
        return catalogs.discoverHuggingFaceShards(repo);
    }

    /** Starts a sharded Hugging Face download; returns the sharded-download job id. */
    public String pullShardedModel(String repo, String quant, String requestedId) throws IOException {
        return shardedDownloads.start(repo, quant, requestedId);
    }

    /** Source-independent artifact resolver used by ENR native acquisition. */
    public ModelArtifactResolver acquisitionResolver() {
        return acquisitionResolver;
    }

    /**
     * Discovery/preview for a logical acquisition request without downloading.
     * For an Ollama source/provider request, returns an explicit Ollama-routing
     * preview instead of resolving it as an ENR artifact.
     */
    public JsonObject discoverAcquisition(JsonObject body) throws IOException {
        ModelAcquisitionRequest request = ModelAcquisitionRequest.fromJson(body);
        validateAcquisitionRouting(request);
        if (request.targetOllama()) {
            JsonObject out = new JsonObject();
            out.put("target_provider", "ollama");
            out.put("source", ModelAcquisitionRequest.SOURCE_OLLAMA);
            out.put("uri", request.uri());
            out.put("provider", "ollama");
            out.put("requires_selection", false);
            out.put("warnings", new JsonArray());
            out.put("variants", new JsonArray());
            out.put("message", "Ollama models are resolved and pulled by the Ollama provider");
            return out;
        }
        ModelArtifactResolver.DiscoveryResult discovery = acquisitionResolver.discover(request);
        JsonObject out = discovery.toJson();
        out.put("target_provider", "enr");
        out.put("request", request.toJson());
        out.put("destination_directory", config.modelsDir().resolve(
                discovery.resolved() != null ? discovery.resolved().destinationId()
                        : (request.destinationId().isBlank() ? "" : request.destinationId()))
                .toAbsolutePath().normalize().toString());
        out.put("target_workspace", workspaceRoot().toString());
        out.put("models_root", config.modelsDir().toAbsolutePath().normalize().toString());
        return out;
    }

    /**
     * Validates and starts one logical acquisition operation. ENR targets use
     * the native provider resolver/downloader/store; Ollama targets use the
     * existing Ollama provider pull path. Hugging Face/direct artifacts are
     * never routed to Ollama.
     */
    public JsonObject startAcquisition(JsonObject body) throws IOException {
        ModelAcquisitionRequest request = ModelAcquisitionRequest.fromJson(body);
        validateAcquisitionRouting(request);
        if (request.targetOllama()) {
            DownloadJob job = modelManagement.pullModel("ollama", request.toJson());
            JsonObject out = job.toJson();
            out.put("target_provider", "ollama");
            out.put("resolved", new JsonObject());
            return out;
        }
        ArtifactManifest resolved = acquisitionResolver.resolve(request);
        JsonObject requestJson = request.toJson();
        // Preserve the server-resolved destination id; URL/request fields stay identical.
        requestJson.put("name", resolved.destinationId());
        DownloadJob job = modelManagement.pullModel("enr", requestJson);
        JsonObject out = job.toJson();
        out.put("target_provider", "enr");
        out.put("resolved", ModelArtifactResolver.previewJson(resolved));
        out.put("destination_directory", config.modelsDir().resolve(resolved.destinationId())
                .toAbsolutePath().normalize().toString());
        out.put("target_workspace", workspaceRoot().toString());
        out.put("models_root", config.modelsDir().toAbsolutePath().normalize().toString());
        return out;
    }

    private Path workspaceRoot() {
        Path models = config.modelsDir().toAbsolutePath().normalize();
        return models.getParent() == null ? models : models.getParent();
    }

    private void validateAcquisitionRouting(ModelAcquisitionRequest request) {
        if (request.uri().isBlank()) {
            throw new IllegalArgumentException("Missing model 'uri'");
        }
        if (request.targetOllama()) {
            if (!ModelAcquisitionRequest.SOURCE_OLLAMA.equals(request.source())) {
                throw new IllegalArgumentException("Hugging Face/direct/local artifacts are not routed "
                        + "through Ollama; set targetProvider='enr' for ENR Native download");
            }
        } else if (ModelAcquisitionRequest.SOURCE_OLLAMA.equals(request.source())) {
            throw new IllegalArgumentException("Ollama models must use targetProvider='ollama' or "
                    + "the explicit Ollama migration/import workflow; ENR native acquisition does "
                    + "not pull from Ollama");
        }
    }

    /** Resolves an acquisition request synchronously to its complete manifest. */
    public ArtifactManifest resolveAcquisition(JsonObject body) throws IOException {
        ModelAcquisitionRequest request = ModelAcquisitionRequest.fromJson(body);
        validateAcquisitionRouting(request);
        if (request.targetOllama()) {
            throw new IllegalArgumentException("Ollama target is resolved by the Ollama provider");
        }
        return acquisitionResolver.resolve(request);
    }

    /** Public native readiness probe for an installed ENR-managed model. */
    public NativeReadiness nativeReadiness(String id) {
        ModelStore.StoredModel stored = store.findManaged(id);
        if (stored == null) {
            throw new IllegalArgumentException("ENR native model not installed: " + id);
        }
        return readiness(stored);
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

    /** Installed models merged with live runtime state and authoritative routing metadata. */
    public JsonObject listModels() {
        JsonObject root = new JsonObject();
        Map<String, JsonObject> byId = new LinkedHashMap<>();
        List<ModelStore.StoredModel> storedList = store.list();
        for (ModelStore.StoredModel stored : storedList) {
            byId.put(stored.id(), buildListingEntry(stored));
        }
        // Ollama models known only through the explicitly configured live Ollama
        // catalog (/api/tags). Locally discovered Ollama artifacts are already in
        // the model store above; this adds models exposed only by the endpoint.
        if (ollamaCatalogListingEnabled()) {
            for (ProviderClient.OllamaModelInfo info : backendManager.ollamaModelInfos()) {
                if (byId.containsKey(info.name())) {
                    continue;
                }
                if (matchesStoredIdentity(info, storedList)) {
                    continue;
                }
                byId.put(info.name(), syntheticOllamaEntry(info));
            }
        }
        List<String> ids = new ArrayList<>(byId.keySet());
        ids.sort(Comparator.naturalOrder());
        JsonArray arr = new JsonArray();
        for (String id : ids) {
            arr.add(byId.get(id));
        }
        root.put("models", arr);
        root.put("models_dir", config.modelsDir().toString());
        return root;
    }

    private record OllamaListingMatch(String providerId, String name, String digest,
                                      long sizeBytes, String family, String quantization) {
    }

    /** Implicit Ollama identity match by normalized name or artifact digest. */
    private OllamaListingMatch implicitOllamaMatch(String requested, String digest) {
        Map<String, ProviderClient.OllamaModelInfo> infoByName = new LinkedHashMap<>();
        for (ProviderClient.OllamaModelInfo info : backendManager.ollamaModelInfos()) {
            infoByName.put(info.name(), info);
        }
        Set<String> names = new LinkedHashSet<>(infoByName.keySet());
        for (ModelStore.StoredModel stored : store.list()) {
            if (isOllamaSource(stored.manifest().source())) {
                names.add(stored.id());
            }
        }
        names.addAll(backendManager.ollamaModels());

        String wantedDigest = normalizeDigest(digest);
        String bestName = null;
        int bestRank = Integer.MAX_VALUE;
        for (String name : names) {
            int rank = ollamaRank(requested, name);
            if (rank >= 0 && rank < bestRank) {
                bestRank = rank;
                bestName = name;
            }
        }
        if (bestName == null && !wantedDigest.isEmpty()) {
            for (String name : names) {
                ProviderClient.OllamaModelInfo info = infoByName.get(name);
                if (info != null && normalizeDigest(info.digest()).equals(wantedDigest)) {
                    bestName = name;
                    break;
                }
            }
            if (bestName == null) {
                for (ModelStore.StoredModel stored : store.list()) {
                    if (isOllamaSource(stored.manifest().source())
                            && normalizeDigest(stored.manifest().digest()).equals(wantedDigest)) {
                        bestName = stored.id();
                        break;
                    }
                }
            }
        }
        if (bestName == null) {
            return null;
        }
        ProviderClient.OllamaModelInfo info = infoByName.get(bestName);
        ModelStore.StoredModel stored = store.find(bestName);
        String matchDigest = info != null && info.digest() != null && !info.digest().isBlank()
                ? info.digest()
                : stored != null ? stored.manifest().digest() : "";
        long size = info != null ? info.sizeBytes()
                : stored != null ? stored.manifest().sizeBytes() : -1;
        return new OllamaListingMatch("ollama", bestName, matchDigest, size,
                info != null ? info.family() : "",
                info != null ? info.quantization() : "");
    }

    /** Deterministic ENR native registration matching an artifact digest (alias). */
    private ModelStore.StoredModel nativeAliasFor(String digest, String excludeId) {
        String wanted = normalizeDigest(digest);
        if (wanted.isEmpty()) {
            return null;
        }
        for (ModelStore.StoredModel stored : store.list()) {
            if (isOllamaSource(stored.manifest().source()) || !stored.artifactPresent()) {
                continue;
            }
            if (stored.id().equals(excludeId)) {
                continue;
            }
            String candidate = normalizeDigest(stored.manifest().digest());
            if (!candidate.isEmpty() && candidate.equals(wanted)) {
                return stored;
            }
        }
        return null;
    }

    private static String canonicalTagName(String name) {
        return name.indexOf(':') < 0 ? name + ":latest" : name;
    }

    private static boolean matchesStoredIdentity(ProviderClient.OllamaModelInfo info,
                                                 List<ModelStore.StoredModel> storedList) {
        String wantedName = canonicalTagName(info.name());
        String wantedDigest = normalizeDigest(info.digest());
        for (ModelStore.StoredModel stored : storedList) {
            if (stored.id().equals(info.name())
                    || canonicalTagName(stored.id()).equals(wantedName)) {
                return true;
            }
            String digest = normalizeDigest(stored.manifest().digest());
            if (!wantedDigest.isEmpty() && digest.equals(wantedDigest)) {
                return true;
            }
        }
        return false;
    }

    private JsonObject syntheticOllamaEntry(ProviderClient.OllamaModelInfo info) {
        JsonObject obj = new JsonObject();
        obj.put("id", info.name());
        obj.put("canonical_model", info.name());
        obj.put("file_name", "");
        obj.put("format", "gguf");
        obj.put("digest", info.digest() == null ? "" : info.digest());
        obj.put("size_bytes", info.sizeBytes());
        obj.put("source", "ollama");
        obj.put("installed_at", 0);
        obj.put("verified", false);
        obj.put("metadata", (ai.enr.core.json.JsonValue) null);
        obj.put("artifact_present", false);
        obj.put("local_available", false);
        obj.put("loaded", false);
        obj.put("state", "not_loaded");
        obj.put("backend", "");
        obj.put("execution_path", "");
        obj.put("fused", false);
        obj.put("active_sessions", 0);
        obj.put("registration", "ollama");
        obj.put("enr_registered", false);
        obj.put("enr_id", "");
        obj.put("ollama_registered", true);
        obj.put("ollama_model", info.name());
        obj.put("ollama_available", backendManager.ollamaAvailable());
        obj.put("duplicate_in_ollama", false);
        obj.put("native_ready", false);
        obj.put("native_capable", false);
        obj.put("native_executable", false);
        JsonArray missing = new JsonArray();
        obj.put("native_missing", missing);
        obj.put("native_readiness_reason", "registered in Ollama only; no local ENR native registration");
        obj.put("architecture", info.family() == null ? "" : info.family());
        obj.put("quantization", info.quantization() == null ? "" : info.quantization());
        obj.put("selected_backend", RoutingDecision.Backend.OLLAMA_PROXY.name());
        obj.put("routing_backend", RoutingDecision.Backend.OLLAMA_PROXY.name());
        obj.put("routing_reason", "registered in Ollama ('" + info.name()
                + "'); not registered as a usable local native ENR model");
        obj.put("native_priority", false);
        return obj;
    }

    /** Builds one enriched catalog entry (registration, routing, readiness, runtime state). */
    private JsonObject buildListingEntry(ModelStore.StoredModel stored) {
        JsonObject obj = stored.manifest().toJson();
        boolean artifactPresent = stored.artifactPresent();
        boolean ollamaSource = isOllamaSource(stored.manifest().source());
        boolean nativeSource = !ollamaSource;
        obj.put("artifact_present", artifactPresent);

        OllamaListingMatch match = implicitOllamaMatch(stored.id(), stored.manifest().digest());
        boolean ollamaRegistered = ollamaSource || match != null;
        String ollamaModel = match != null ? match.name() : (ollamaSource ? stored.id() : "");
        ModelStore.StoredModel nativeAlias = ollamaSource
                ? nativeAliasFor(stored.manifest().digest(), stored.id()) : null;
        boolean nativeRegistered = nativeSource || nativeAlias != null;
        String effectiveNativeId = nativeSource ? stored.id()
                : nativeAlias != null ? nativeAlias.id() : "";
        boolean both = nativeRegistered && ollamaRegistered;

        obj.put("registration", both ? "both" : nativeSource ? "enr-native" : "ollama");
        obj.put("enr_registered", nativeRegistered);
        obj.put("enr_id", effectiveNativeId);
        obj.put("ollama_registered", ollamaRegistered);
        obj.put("ollama_model", ollamaModel);
        obj.put("duplicate_in_ollama", both);
        obj.put("local_available", artifactPresent);
        obj.put("ollama_available", ollamaRegistered && backendManager.ollamaAvailable());

        ModelInstance loaded = runtime.models().get(stored.id());
        obj.put("loaded", loaded != null);
        obj.put("state", loaded == null ? "not_loaded" : loaded.state().name().toLowerCase());
        obj.put("backend", loaded == null ? "" : loaded.backend().name());
        obj.put("execution_path", loaded == null ? "" : loaded.executionPath());
        obj.put("fused", loaded != null && loaded.fused());
        obj.put("active_sessions", loaded == null ? 0 : loaded.activeSessions());
        obj.put("load_ms", loaded == null ? 0 : loaded.loadDurationMs());
        obj.put("vram_bytes", loaded == null ? 0 : loaded.vramBytes());
        obj.put("peak_vram_bytes", loaded == null ? 0 : loaded.peakVramBytes());
        obj.put("session_device_bytes", loaded == null ? 0 : loaded.transformer().sessionDeviceBytes());
        if (loaded != null) {
            obj.put("placement_kv", loaded.kvPlacement().name());
            obj.put("execution_class", loaded.memoryPlan() == null ? ""
                    : loaded.memoryPlan().executionClass());
        }

        ModelStore.StoredModel readinessSource = nativeSource ? stored
                : nativeAlias != null ? nativeAlias : stored;
        boolean readinessPresent = nativeSource ? artifactPresent
                : nativeAlias != null || artifactPresent;
        Path readinessFile = readinessPresent ? readinessSource.manifest().modelFile() : null;
        NativeReadiness readiness = readinessPresent
                ? readinessFor(readinessFile, readinessSource.manifest().format())
                : NativeReadiness.missingArtifact();

        String architecture = readiness.architecture() == null ? "" : readiness.architecture();
        String quantization = "";
        JsonObject meta = stored.manifest().metadata();
        if (meta == null && artifactPresent && "gguf".equalsIgnoreCase(stored.manifest().format())) {
            meta = cachedGgufMetadata(stored);
        }
        if (meta != null) {
            if (architecture.isBlank()) {
                architecture = meta.getString("architecture", "");
            }
            quantization = meta.getString("file_type", "");
        }
        if (architecture.isBlank() && match != null) {
            architecture = match.family() == null ? "" : match.family();
        }
        if (quantization.isBlank() && match != null && match.quantization() != null) {
            quantization = match.quantization();
        }
        obj.put("architecture", architecture);
        obj.put("quantization", quantization);

        boolean nativeUsable = nativeRegistered && artifactPresent && readiness.executable();
        obj.put("native_ready", nativeUsable);
        obj.put("native_capable", readiness.executable());
        obj.put("native_executable", readiness.executable());
        JsonArray missing = new JsonArray();
        for (String gap : readiness.missing()) {
            missing.add(gap);
        }
        obj.put("native_missing", missing);
        obj.put("native_readiness_reason", readiness.reason());

        String selected;
        String reason;
        String routingError = null;
        if (loaded != null) {
            selected = RoutingDecision.Backend.ENR_NATIVE.name();
            reason = "model is loaded in the ENR native runtime";
        } else if (nativeRegistered && artifactPresent) {
            if (readiness.executable()) {
                selected = RoutingDecision.Backend.ENR_NATIVE.name();
                reason = both
                        ? "ENR native registration takes precedence over the Ollama registration"
                        : "registered locally in the ENR native store";
            } else {
                selected = RoutingDecision.Backend.ENR_NATIVE.name();
                reason = "ENR native registration selected but not executable by the native engine";
                routingError = readiness.reason();
            }
        } else if (nativeRegistered && !artifactPresent) {
            if (ollamaRegistered) {
                selected = RoutingDecision.Backend.OLLAMA_PROXY.name();
                reason = "ENR native registration artifact is missing; Ollama registration selected";
            } else {
                selected = RoutingDecision.Backend.UNAVAILABLE.name();
                reason = "ENR native registration artifact is missing";
                routingError = "artifact missing: " + stored.manifest().modelFile();
            }
        } else if (ollamaRegistered) {
            selected = RoutingDecision.Backend.OLLAMA_PROXY.name();
            reason = "registered in Ollama ('" + ollamaModel
                    + "'); not registered as a usable local native ENR model";
        } else {
            selected = RoutingDecision.Backend.UNAVAILABLE.name();
            reason = "no usable registration";
            routingError = "no usable registration";
        }
        obj.put("selected_backend", selected);
        obj.put("routing_backend", selected);
        obj.put("routing_reason", reason);
        if (routingError != null) {
            obj.put("routing_error", routingError);
        }
        obj.put("native_priority", both && RoutingDecision.Backend.ENR_NATIVE.name().equals(selected));
        obj.put("canonical_model", nativeRegistered && RoutingDecision.Backend.ENR_NATIVE.name().equals(selected)
                ? effectiveNativeId : ollamaRegistered ? ollamaModel : stored.id());
        return obj;
    }

    /**
     * Executes one bulk lifecycle operation across a list of model ids with
     * per-model results, failure isolation and partial-success reporting. This
     * is a single backend operation (not a client-side loop of individual
     * requests).
     *
     * <p>Supported operations:
     * <ul>
     *   <li>{@code unload} — force-unload the model from the runtime (if loaded)
     *       and verify the runtime instance was released; reports released VRAM.</li>
     *   <li>{@code unregister} — remove the ENR registry entry but preserve the
     *       model files on disk. Externally discovered models (Ollama/local-scan)
     *       have no ENR registry entry and are reported SKIPPED.</li>
     *   <li>{@code delete} — permanently delete ENR-managed model files. External
     *       and Ollama-discovered models are never deleted here and are reported
     *       SKIPPED (use the owning provider's removal instead).</li>
     * </ul>
     */
    public JsonObject bulkManageModels(String operation, List<String> ids, boolean force) {
        JsonObject result = new JsonObject();
        result.put("operation", operation);
        result.put("selected", ids.size());
        JsonArray models = new JsonArray();
        int successful = 0;
        int failed = 0;
        int skipped = 0;
        long releasedVramBytes = 0L;
        long releasedWeightBytes = 0L;
        for (String id : ids) {
            JsonObject entry = new JsonObject();
            entry.put("model", id);
            try {
                switch (operation == null ? "" : operation) {
                    case "unload" -> {
                        ModelInstance instance = runtime.models().get(id);
                        boolean nativeUnloaded = false;
                        long vram = 0L;
                        long weight = 0L;
                        if (instance != null) {
                            vram = instance.vramBytes();
                            weight = instance.weightBytesLoaded();
                            runtime.unloadModel(id, force);
                            if (runtime.models().get(id) != null) {
                                entry.put("status", "FAILED");
                                entry.put("reason", "model still loaded after unload");
                                failed++;
                                break;
                            }
                            nativeUnloaded = true;
                            releasedVramBytes += vram;
                            releasedWeightBytes += weight;
                        }
                        boolean ollamaUnloaded = false;
                        boolean ollamaWasRunning = false;
                        String ollamaError = "";
                        String ollamaName = ollamaNameForRemoval(id, store.find(id));
                        if (!ollamaName.isBlank() && ollamaRemovalAvailable()) {
                            try {
                                OllamaApiClient ollama = migrationCoordinator.ollamaClient();
                                ollamaWasRunning = ollama.isRunning(ollamaName);
                                if (ollamaWasRunning) {
                                    ollama.unload(ollamaName);
                                    ollamaUnloaded = true;
                                }
                            } catch (Exception e) {
                                if (ollamaWasRunning) {
                                    ollamaError = message(e);
                                } else {
                                    log.info("ollama", "Loaded-state probe unavailable for " + id
                                            + " during unload: " + message(e));
                                }
                            }
                        }
                        if (!ollamaError.isBlank() && !nativeUnloaded) {
                            entry.put("status", "FAILED");
                            entry.put("reason", "Ollama unload failed: " + ollamaError);
                            failed++;
                        } else if (!nativeUnloaded && !ollamaUnloaded) {
                            entry.put("status", "SKIPPED");
                            entry.put("reason", "model not loaded");
                            skipped++;
                        } else {
                            entry.put("status", "SUCCESS");
                            entry.put("unloaded", true);
                            entry.put("native_unloaded", nativeUnloaded);
                            entry.put("ollama_unloaded", ollamaUnloaded);
                            if (nativeUnloaded) {
                                entry.put("released_vram_bytes", vram);
                            }
                            successful++;
                        }
                    }
                    case "unregister" -> {
                        if (runtime.models().get(id) != null) {
                            runtime.unloadModel(id, force);
                            if (runtime.models().get(id) != null) {
                                throw new IllegalStateException(
                                        "Model " + id + " still loaded after forced unload");
                            }
                        }
                        store.unregister(id);
                        entry.put("status", "SUCCESS");
                        successful++;
                    }
                    case "delete", "remove" -> {
                        ModelInstance before = runtime.models().get(id);
                        long vram = before == null ? 0L : before.vramBytes();
                        long weight = before == null ? 0L : before.weightBytesLoaded();
                        RemovalOutcome removed = removeModelInternal(id, true);
                        if (removed.unloaded()) {
                            releasedVramBytes += vram;
                            releasedWeightBytes += weight;
                        }
                        entry.put("status", "SUCCESS");
                        entry.put("unloaded", removed.unloaded());
                        entry.put("ollama_removed", removed.ollamaRemoved());
                        entry.put("deleted", removed.storeRemoved());
                        entry.put("source", removed.source());
                        successful++;
                    }
                    default -> {
                        entry.put("status", "FAILED");
                        entry.put("reason", "unknown operation: " + operation);
                        failed++;
                    }
                }
            } catch (Exception e) {
                entry.put("status", "FAILED");
                entry.put("reason", e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage());
                failed++;
            }
            models.add(entry);
        }
        result.put("models", models);
        result.put("successful", successful);
        result.put("failed", failed);
        result.put("skipped", skipped);
        result.put("released_vram_bytes", releasedVramBytes);
        result.put("released_weight_bytes", releasedWeightBytes);
        return result;
    }

    public JsonObject modelDetails(String id) {
        ModelStore.StoredModel stored = store.find(id);
        if (stored == null && ollamaCatalogListingEnabled()) {
            // Ollama-only models are addressable through the same details surface
            // when the live Ollama endpoint is explicitly configured.
            for (ProviderClient.OllamaModelInfo info : backendManager.ollamaModelInfos()) {
                if (info.name().equals(id) || canonicalTagName(info.name()).equals(canonicalTagName(id))) {
                    JsonObject synthetic = syntheticOllamaEntry(info);
                    synthetic.put("parameters", 0);
                    synthetic.put("max_seq_len", info.contextLength());
                    return synthetic;
                }
            }
            OllamaListingMatch match = implicitOllamaMatch(id, null);
            if (match != null) {
                JsonObject synthetic = syntheticOllamaEntry(new ProviderClient.OllamaModelInfo(
                        match.name(), match.digest(), match.sizeBytes(), match.family(),
                        match.quantization(), 0));
                return synthetic;
            }
            throw new IllegalArgumentException("Model not installed: " + id);
        }
        JsonObject obj = buildListingEntry(stored);
        JsonObject meta = ggufMetadata(stored);
        if (meta != null) {
            if (obj.getString("architecture", "").isBlank()) {
                obj.put("architecture", meta.getString("architecture", ""));
            }
            obj.put("parameters", meta.getLong("parameter_count", 0));
            obj.put("max_seq_len", meta.getLong("context_length", 0));
            if (obj.getString("quantization", "").isBlank()) {
                obj.put("quantization", meta.getString("file_type", ""));
            }
        }
        ModelInstance loaded = runtime.models().get(id);
        if (loaded != null) {
            obj.put("fused_fallback_reason", loaded.fused() ? null : loaded.fusedFallbackReason());
            obj.put("vram_bytes", loaded.vramBytes());
            obj.put("total_requests", loaded.totalRequests());
            obj.put("parameters", loaded.loadedModel().totalParameters());
            obj.put("architecture", loaded.loadedModel().architecture().family());
            obj.put("max_seq_len", loaded.loadedModel().architecture().maxSeqLen());
            obj.put("placement", placementState(loaded, id));
        }
        return obj;
    }

    /**
     * Planned vs actual placement, backend metrics and live KV-cache metrics for
     * a loaded model. Planned values come from the retained memory plan; actual
     * values come from backend/session counters (never estimated from the plan).
     */
    private JsonObject placementState(ModelInstance loaded, String id) {
        JsonObject placement = new JsonObject();
        JsonObject planned = new JsonObject();
        planned.put("kv_placement", loaded.kvPlacement().name());
        planned.put("kv_gpu_layers", loaded.kvGpuLayers());
        if (loaded.memoryPlan() != null) {
            var plan = loaded.memoryPlan();
            planned.put("feasible", plan.feasible());
            planned.put("error", plan.error() == null ? "" : plan.error());
            planned.put("policy", plan.policy().name());
            planned.put("execution_class", plan.executionClass());
            planned.put("context_length", plan.contextLength());
            planned.put("batch_size", plan.batchSize());
            planned.put("total_weight_bytes", plan.totalWeightBytes());
            planned.put("gpu_weight_bytes", plan.gpuWeightBytes());
            planned.put("host_weight_bytes", plan.hostWeightBytes());
            planned.put("expert_tensor_bytes", plan.expertTensorBytes());
            planned.put("expert_cache_bytes", plan.expertCacheBytes());
            planned.put("kv_bytes", plan.kvBytes());
            planned.put("kv_placement", plan.kvPlacement().name());
            planned.put("kv_gpu_bytes", plan.kvGpuBytes());
            planned.put("kv_host_bytes", plan.kvHostBytes());
            planned.put("kv_gpu_layers", plan.kvGpuLayers());
            planned.put("kv_host_layers", plan.kvHostLayers());
            planned.put("workspace_bytes", plan.workspaceBytes());
            planned.put("reserve_bytes", plan.reserveBytes());
            planned.put("estimated_peak_gpu_bytes", plan.estimatedPeakGpuBytes());
            planned.put("estimated_peak_host_bytes", plan.estimatedPeakHostBytes());
        }
        placement.put("planned", planned);

        JsonObject actual = new JsonObject();
        actual.put("backend", loaded.backend().name());
        actual.put("execution_path", loaded.executionPath());
        actual.put("vram_bytes", loaded.vramBytes());
        actual.put("peak_vram_bytes", loaded.peakVramBytes());
        actual.put("weight_bytes_loaded", loaded.weightBytesLoaded());
        if (loaded.backend() instanceof HybridComputeBackend hybrid) {
            actual.put("backend_metrics", hybrid.metricsJson());
        } else if (!loaded.backend().metrics().isEmpty()) {
            JsonObject bm = new JsonObject();
            for (var e : loaded.backend().metrics().entrySet()) {
                bm.put(e.getKey(), e.getValue());
            }
            actual.put("backend_metrics", bm);
        }
        placement.put("actual", actual);
        placement.put("sessions_kv", runtime.sessions().kvMetricsForModel(id));
        return placement;
    }

    /** Loads (starts) an installed model; verifies the real runtime state. */
    public JsonObject startModel(String id, String backend) throws Exception {
        ModelStore.StoredModel stored = store.find(id);
        Path file = stored == null ? store.modelFile(id) : stored.manifest().modelFile();
        if (file == null) {
            throw new IllegalArgumentException("Model not installed: " + id);
        }
        if (!Files.isRegularFile(file)) {
            throw new NativeCapabilityException("ENR native model '" + id
                    + "' artifact is missing: " + file);
        }
        if (stored != null) {
            NativeReadiness readiness = readiness(stored);
            if (!readiness.executable()) {
                throw new NativeCapabilityException("ENR native model '" + id
                        + "' is not executable by the native engine: " + readiness.reason());
            }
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

    private static String message(Throwable e) {
        return e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage();
    }

    /** Result of removing one model across the runtime, ENR store and owning provider. */
    private record RemovalOutcome(boolean unloaded, boolean ollamaRemoved,
                                  boolean storeRemoved, String source) {
    }

    private boolean isManagedModel(ModelStore.StoredModel stored) {
        Path dir = stored == null ? null : stored.manifest().directory();
        return dir != null && dir.toAbsolutePath().normalize()
                .startsWith(config.modelsDir().toAbsolutePath().normalize());
    }

    /** Owning Ollama name for a model, or empty when the model is ENR-native only. */
    private String ollamaNameForRemoval(String id, ModelStore.StoredModel stored) {
        if (stored != null) {
            return isOllamaSource(stored.manifest().source()) ? stored.id() : "";
        }
        if (id == null || id.isBlank() || backendManager == null) {
            return "";
        }
        for (ProviderClient.OllamaModelInfo info : backendManager.ollamaModelInfos()) {
            if (info != null && info.name() != null
                    && (info.name().equals(id)
                        || canonicalTagName(info.name()).equals(canonicalTagName(id)))) {
                return info.name();
            }
        }
        for (String name : backendManager.ollamaModels()) {
            if (name != null && ollamaRank(id, name) >= 0) {
                return name;
            }
        }
        return "";
    }

    private boolean ollamaRemovalAvailable() {
        if (config.modelProviders() != null && config.modelProviders().has("ollama.endpoint")) {
            return true;
        }
        return backendManager != null && backendManager.ollamaAvailable();
    }

    private void refreshBackendState() {
        if (backendManager != null) {
            try {
                backendManager.probe();
            } catch (RuntimeException e) {
                log.warn("backend", "Backend refresh after model removal failed: " + message(e));
            }
        }
    }

    private boolean ollamaStillLists(String id) {
        if (backendManager == null) {
            return false;
        }
        for (ProviderClient.OllamaModelInfo info : backendManager.ollamaModelInfos()) {
            if (info != null && info.name() != null
                    && (info.name().equals(id)
                        || canonicalTagName(info.name()).equals(canonicalTagName(id)))) {
                return true;
            }
        }
        for (String name : backendManager.ollamaModels()) {
            if (name != null && canonicalTagName(name).equals(canonicalTagName(id))) {
                return true;
            }
        }
        return false;
    }

    /**
     * Removes one model across every layer that can keep it selected: ENR runtime
     * unload, owner-provider (Ollama) unregister/delete, ENR registry removal and
     * artifact deletion. Managed native models delete their owned directory;
     * escaped/external artifacts are deleted only when {@code force} is set.
     */
    private RemovalOutcome removeModelInternal(String id, boolean force) throws IOException {
        if (id == null || id.isBlank()) {
            throw new IllegalArgumentException("Model id is required");
        }
        ModelStore.StoredModel stored = store.find(id);
        String ollamaName = ollamaNameForRemoval(id, stored);
        if (stored == null && ollamaName.isBlank()) {
            throw new IllegalArgumentException("Model not installed: " + id);
        }
        boolean unloaded = false;
        if (runtime.models().get(id) != null) {
            runtime.unloadModel(id, true);
            if (runtime.models().get(id) != null) {
                throw new IllegalStateException("Model " + id
                        + " is still loaded after forced unload");
            }
            unloaded = true;
        }
        boolean ollamaRemoved = false;
        String ollamaError = "";
        if (!ollamaName.isBlank() && force) {
            ollamaError = deleteFromOllama(ollamaName);
            if (ollamaError == null) {
                ollamaRemoved = true;
                refreshBackendState();
                log.info("ollama", "Removed " + ollamaName + " through Ollama");
            } else {
                log.warn("ollama", "Could not remove " + ollamaName + " through Ollama ("
                        + ollamaError + "); " + (stored != null
                        ? "falling back to local artifact removal"
                        : "refreshing Ollama state"));
            }
        }
        if (stored == null) {
            if (!force) {
                throw new IllegalStateException("Refusing to remove externally managed model: "
                        + id + " (use force to delete the source artifact)");
            }
            if (!ollamaRemoved) {
                refreshBackendState();
                if (ollamaStillLists(id)) {
                    throw new IOException("Failed to remove Ollama model '" + id + "': "
                            + (ollamaError.isBlank() ? "model still listed" : ollamaError));
                }
                ollamaRemoved = true;
            }
            return new RemovalOutcome(unloaded, ollamaRemoved, false, "ollama");
        }
        String source = stored.manifest().source() == null ? "" : stored.manifest().source();
        ModelStore.StoredModel afterOllama = ollamaRemoved ? store.find(id) : stored;
        boolean storeRemoved = false;
        if (afterOllama != null) {
            store.remove(id, force);
            storeRemoved = true;
        }
        if (!ollamaRemoved && source.startsWith("ollama-registry")) {
            deleteLocalOllamaManifest(stored, id);
        }
        if (storeRemoved && !isManagedModel(stored) && !ollamaRemoved) {
            refreshBackendState();
        }
        return new RemovalOutcome(unloaded, ollamaRemoved, storeRemoved, source);
    }

    private void deleteLocalOllamaManifest(ModelStore.StoredModel stored, String id) {
        try {
            Path blobsDir = stored.manifest().directory();
            Path root = blobsDir == null ? null : blobsDir.getParent();
            if (root == null) {
                return;
            }
            Path manifest = root.resolve("manifests")
                    .resolve(OllamaArtifactResolver.manifestRelativePath(id));
            if (Files.isRegularFile(manifest)) {
                Files.deleteIfExists(manifest);
                log.info("ollama", "Removed local Ollama manifest for " + id);
            }
        } catch (Exception e) {
            log.warn("ollama", "Could not remove local Ollama manifest for " + id
                    + ": " + message(e));
        }
    }

    public JsonObject removeModel(String id) throws IOException {
        return removeModel(id, false);
    }

    /**
     * Removes a model: unloads it from the ENR runtime, removes it from its owning
     * registry (Ollama when registered there) and deletes its artifact. With
     * {@code force}, externally discovered models are deleted from their source
     * (Ollama models through Ollama when available, otherwise the local artifact;
     * unrelated files are not touched).
     */
    public JsonObject removeModel(String id, boolean force) throws IOException {
        removeModelInternal(id, force);
        return listModels();
    }

    /** Best-effort Ollama model unload+deletion; returns null on success. */
    private String deleteFromOllama(String id) {
        if (id == null || id.isBlank()) {
            return "missing Ollama model id";
        }
        if (!ollamaRemovalAvailable()) {
            return "Ollama is not available";
        }
        if (migrationCoordinator == null) {
            return "Ollama client is unavailable";
        }
        try {
            OllamaApiClient ollama = migrationCoordinator.ollamaClient();
            try {
                if (ollama.isRunning(id)) {
                    ollama.unload(id);
                }
            } catch (IOException e) {
                // Endpoints without /api/ps still accept delete; Ollama releases the model.
                log.info("ollama", "Loaded-state probe before removal failed for " + id
                        + ": " + message(e));
            }
            ollama.delete(id);
            return null;
        } catch (Exception e) {
            return message(e);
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

    // ------------------------------------------------------------ routing

    /**
     * Resolves a model name to the authoritative routing decision, records it
     * for observability and returns it. Throws {@link ModelRouteException} with
     * the decision attached when no route exists or a native registration is
     * not executable. Native ENR registrations always take precedence and are
     * never silently delegated to Ollama.
     */
    public RoutingDecision resolveRouting(String modelName) {
        return resolveRouting(modelName, null);
    }

    /** Resolves routing with an explicit provider mode override (ENR_NATIVE/OLLAMA/AUTO/FALLBACK). */
    public RoutingDecision resolveRouting(String modelName, String providerMode) {
        RoutingDecision decision;
        try {
            decision = computeRoute(modelName, providerMode);
        } catch (ModelRouteException e) {
            recordRouting(e.decision());
            throw e;
        }
        recordRouting(decision);
        return decision;
    }

    /** Computes the routing decision without recording or throwing the route error. */
    public RoutingDecision previewRouting(String modelName) {
        return previewRouting(modelName, null);
    }

    public RoutingDecision previewRouting(String modelName, String providerMode) {
        try {
            return computeRoute(modelName, providerMode);
        } catch (ModelRouteException e) {
            return e.decision();
        }
    }

    private String normalizeProviderMode(String requested) {
        String raw = requested == null || requested.isBlank() ? config.providerMode() : requested;
        String m = raw == null ? "AUTO" : raw.strip().toUpperCase(java.util.Locale.ROOT);
        if (m.equals("NATIVE") || m.equals("ENR-NATIVE") || m.equals("ENR_NATIVE")) return "ENR_NATIVE";
        if (m.equals("OLLAMA") || m.equals("OLLAMA_PROXY")) return "OLLAMA";
        if (m.equals("AUTO")) return "AUTO";
        if (m.equals("FALLBACK")) return "FALLBACK";
        return null;
    }

    private String requestedProviderMode(ChatOptions options) {
        String requested = options == null ? null : options.providerMode();
        String mode = normalizeProviderMode(requested);
        if (mode == null) {
            String msg = "Invalid provider mode '" + requested
                    + "'; expected AUTO, ENR_NATIVE, OLLAMA or FALLBACK";
            RoutingDecision d = RoutingDecision.of("", "", RoutingDecision.Backend.UNAVAILABLE,
                    "invalid provider mode").withError(msg);
            throw new ModelRouteException(d, 400, msg);
        }
        return mode;
    }

    private boolean fallbackAllowed(String mode) {
        return "FALLBACK".equals(mode) || ("AUTO".equals(mode) && config.allowProviderFallback());
    }

    private RoutingDecision fallbackDecision(String requested, String originalReason, String originalError) {
        OllamaCandidate candidate = findOllamaCandidate(requested);
        if (candidate == null) {
            return null;
        }
        return RoutingDecision.of(requested, candidate.name(),
                        RoutingDecision.Backend.OLLAMA_PROXY,
                        "fallback to Ollama after native route/execution failure: " + originalReason)
                .withProvider(candidate.providerId())
                .withOllama(candidate.name(), candidate.providerId())
                .withFallback("native-failure-fallback-to-ollama", originalError);
    }

    private RoutingDecision computeRoute(String modelName, String providerMode) {
        String requested = modelName == null ? "" : modelName.strip();
        String mode = normalizeProviderMode(providerMode);
        if (mode == null) {
            String msg = "Invalid provider mode '" + providerMode
                    + "'; expected AUTO, ENR_NATIVE, OLLAMA or FALLBACK";
            RoutingDecision d = RoutingDecision.of(requested, requested,
                    RoutingDecision.Backend.UNAVAILABLE, "invalid provider mode").withError(msg);
            throw new ModelRouteException(d, 400, msg);
        }
        if ("OLLAMA".equals(mode)) {
            String target = requested;
            if (target.startsWith("ollama:") || target.startsWith("ollama/")) {
                target = target.substring(7).strip();
            }
            if (target.isEmpty()) {
                String msg = "Missing model name for provider mode OLLAMA";
                RoutingDecision d = RoutingDecision.of(requested, "", RoutingDecision.Backend.OLLAMA_PROXY,
                        msg).withError(msg);
                throw new ModelRouteException(d, 400, msg);
            }
            OllamaCandidate candidate = findOllamaCandidate(target);
            if (candidate == null) {
                String msg = "Provider mode OLLAMA requested but model '" + target
                        + "' is not available from the configured Ollama endpoint";
                RoutingDecision d = RoutingDecision.of(requested, target, RoutingDecision.Backend.OLLAMA_PROXY,
                        "model unavailable in Ollama").withError(msg);
                throw new ModelRouteException(d, 404, msg);
            }
            return RoutingDecision.of(requested, candidate.name(), RoutingDecision.Backend.OLLAMA_PROXY,
                            "explicit provider mode OLLAMA")
                    .withProvider(candidate.providerId())
                    .withOllama(candidate.name(), candidate.providerId());
        }
        if ("ENR_NATIVE".equals(mode)) {
            try {
                RoutingDecision base = computeBaseRoute(requested, false);
                if (base.backend() == RoutingDecision.Backend.ENR_NATIVE) {
                    return base;
                }
            } catch (ModelRouteException e) {
                throw e;
            }
            String msg = "Provider mode ENR_NATIVE requested but model '" + requested
                    + "' is not available from the ENR native runtime";
            RoutingDecision d = RoutingDecision.of(requested, requested, RoutingDecision.Backend.ENR_NATIVE,
                    "native model unavailable").withError(msg);
            throw new ModelRouteException(d, 404, msg);
        }
        boolean allowFallback = fallbackAllowed(mode);
        try {
            return computeBaseRoute(modelName, allowFallback);
        } catch (ModelRouteException e) {
            RoutingDecision failed = e.decision();
            if (allowFallback && failed != null && failed.enrRegistered()) {
                String err = e.getMessage() == null ? failed.originalError() : e.getMessage();
                RoutingDecision fb = fallbackDecision(requested, failed.reason(), err);
                if (fb != null) {
                    return fb;
                }
            }
            throw e;
        }
    }

    private RoutingDecision computeRoute(String modelName) {
        return computeRoute(modelName, null);
    }

    private RoutingDecision computeBaseRoute(String modelName, boolean allowFallback) {
        String requested = modelName == null ? "" : modelName.strip();
        if (requested.isEmpty()) {
            String msg = "Missing model name";
            RoutingDecision d = RoutingDecision.of("", "", RoutingDecision.Backend.UNAVAILABLE,
                    "missing model name").withError(msg);
            throw new ModelRouteException(d, 400, msg);
        }

        // Explicit provider prefix: <provider>:<model> or <provider>/<model>.
        String[] rest = {null};
        Provider explicit = explicitProvider(requested, rest);
        if (explicit != null) {
            String target = rest[0] == null ? "" : rest[0].strip();
            boolean ollama = explicit.type() == ProviderType.OLLAMA;
            RoutingDecision.Backend backend = ollama
                    ? RoutingDecision.Backend.OLLAMA_PROXY
                    : RoutingDecision.Backend.OTHER_PROVIDER;
            if (target.isEmpty()) {
                String msg = "Missing model name after provider prefix in '" + requested + "'";
                RoutingDecision d = RoutingDecision.of(requested, "", backend, msg)
                        .withProvider(explicit.id()).withError(msg);
                throw new ModelRouteException(d, 400, msg);
            }
            if (!explicit.enabled()) {
                String msg = "Provider '" + explicit.id()
                        + "' is disabled; enable it before using model '" + requested + "'";
                RoutingDecision d = RoutingDecision.of(requested, target, backend, msg)
                        .withProvider(explicit.id()).withError(msg);
                if (ollama) {
                    d = d.withOllama(target, explicit.id());
                }
                throw new ModelRouteException(d, 404, msg);
            }
            String reason = (ollama ? "explicit Ollama provider selection" : "explicit provider selection")
                    + " ('" + explicit.id() + ":" + target + "')";
            RoutingDecision d = RoutingDecision.of(requested, target, backend, reason)
                    .withProvider(explicit.id());
            if (ollama) {
                d = d.withOllama(target, explicit.id());
            }
            return d;
        }

        // Priority 1a: explicitly loaded in the ENR native runtime. This covers
        // models started through ENR (including Ollama-discovered artifacts
        // explicitly loaded by the user) — a usable native instance always wins.
        ModelInstance loaded = runtime.models().get(requested);
        if (loaded != null) {
            ModelStore.StoredModel stored = store.find(requested);
            String source = stored == null || stored.manifest().source() == null
                    ? "" : stored.manifest().source();
            String arch = loaded.loadedModel().architecture().family();
            return RoutingDecision.of(requested, requested, RoutingDecision.Backend.ENR_NATIVE,
                            "model is loaded in the ENR native runtime")
                    .withNativeRegistration(requested, source, true)
                    .withNativeExecution(arch, true, List.of());
        }

        // Priority 1b: exact ENR native registration with a present artifact.
        ModelStore.StoredModel stored = store.find(requested);
        ModelStore.StoredModel staleNative = null;
        if (stored != null && !isOllamaSource(stored.manifest().source())) {
            if (stored.artifactPresent()) {
                return nativeDecision(requested, stored,
                        "registered locally in ENR native store (source=" + sourceOf(stored) + ")");
            }
            staleNative = stored;
        }

        // Ollama registration: implicit endpoint catalog + Ollama-discovered
        // store entries + explicitly configured Ollama-type providers.
        OllamaCandidate ollama = findOllamaCandidate(requested);

        // Deterministic alias resolution: an ENR native registration whose
        // artifact digest equals the requested Ollama model's digest is the same
        // model under a different name — ENR native takes precedence.
        if (staleNative == null && ollama != null && ollama.digest() != null
                && !ollama.digest().isBlank()) {
            String wanted = normalizeDigest(ollama.digest());
            for (ModelStore.StoredModel candidate : store.list()) {
                if (isOllamaSource(candidate.manifest().source()) || !candidate.artifactPresent()) {
                    continue;
                }
                String digest = normalizeDigest(candidate.manifest().digest());
                if (!digest.isEmpty() && digest.equals(wanted)) {
                    return nativeDecision(requested, candidate,
                            "ENR native registration '" + candidate.id()
                                    + "' matches the requested Ollama artifact digest (alias)");
                }
            }
        }

        // Priority 2: Ollama proxy for models registered only in Ollama.
        if (ollama != null) {
            if (staleNative != null && !allowFallback) {
                String msg = "ENR native model '" + staleNative.id()
                        + "' is registered but its artifact is missing ("
                        + staleNative.manifest().modelFile()
                        + "); provider fallback is disabled";
                RoutingDecision d = RoutingDecision.of(requested, staleNative.id(),
                                RoutingDecision.Backend.UNAVAILABLE,
                                "ENR native registration artifact missing; fallback disabled")
                        .withNativeRegistration(staleNative.id(), sourceOf(staleNative), false)
                        .withError(msg);
                throw new ModelRouteException(d, 404, msg);
            }
            String reason;
            RoutingDecision d;
            if (staleNative != null) {
                String original = "ENR native registration '" + staleNative.id()
                        + "' has a missing artifact (" + staleNative.manifest().modelFile() + ")";
                reason = "ENR native registration '" + staleNative.id()
                        + "' has a missing artifact; fallback to Ollama registration '"
                        + ollama.name() + "'";
                d = RoutingDecision.of(requested, ollama.name(),
                                RoutingDecision.Backend.OLLAMA_PROXY, reason)
                        .withProvider(ollama.providerId())
                        .withOllama(ollama.name(), ollama.providerId())
                        .withNativeRegistration(staleNative.id(), sourceOf(staleNative), false)
                        .withFallback("stale-enr-artifact-fallback-to-ollama", original);
            } else {
                reason = "registered in Ollama ('" + ollama.name()
                        + "'); not registered as a usable local native ENR model";
                d = RoutingDecision.of(requested, ollama.name(),
                                RoutingDecision.Backend.OLLAMA_PROXY, reason)
                        .withProvider(ollama.providerId())
                        .withOllama(ollama.name(), ollama.providerId());
            }
            return d;
        }

        if (staleNative != null) {
            String msg = "ENR native model '" + staleNative.id()
                    + "' is registered but its artifact is missing ("
                    + staleNative.manifest().modelFile()
                    + "); refusing to substitute another provider";
            RoutingDecision d = RoutingDecision.of(requested, staleNative.id(),
                            RoutingDecision.Backend.UNAVAILABLE,
                            "ENR native registration artifact missing")
                    .withNativeRegistration(staleNative.id(), sourceOf(staleNative), false)
                    .withError(msg);
            throw new ModelRouteException(d, 404, msg);
        }

        // Priority 3: other configured (non-Ollama) providers.
        List<Provider> matches = new ArrayList<>();
        for (Provider provider : providers.enabled()) {
            if (provider.type() == ProviderType.OLLAMA || provider.type() == ProviderType.NATIVE) {
                continue;
            }
            try {
                if (providers.models(provider).contains(requested)) {
                    matches.add(provider);
                }
            } catch (Exception e) {
                log.warn("router", "Could not enumerate models of provider " + provider.id()
                        + ": " + e.getMessage());
            }
        }
        if (matches.size() == 1) {
            Provider provider = matches.get(0);
            return RoutingDecision.of(requested, requested, RoutingDecision.Backend.OTHER_PROVIDER,
                            "exposed by configured provider '" + provider.id() + "'")
                    .withProvider(provider.id());
        }
        if (matches.size() > 1) {
            List<String> ids = matches.stream().map(Provider::id).sorted().toList();
            String msg = "Model '" + requested + "' is ambiguous across providers " + ids
                    + "; use <provider>:" + requested + " to disambiguate";
            RoutingDecision d = RoutingDecision.of(requested, requested,
                    RoutingDecision.Backend.UNAVAILABLE, msg).withError(msg);
            throw new ModelRouteException(d, 409, msg);
        }

        // Priority 4: unavailable.
        String msg = "Model '" + requested + "' is not registered in the ENR native store, in Ollama, "
                + "or by any configured provider. Import or pull it (enr pull " + requested
                + ") or configure a provider (enr provider add).";
        RoutingDecision d = RoutingDecision.of(requested, requested,
                RoutingDecision.Backend.UNAVAILABLE,
                "no ENR native, Ollama or provider registration").withError(msg);
        throw new ModelRouteException(d, 404, msg);
    }

    private RoutingDecision nativeDecision(String requested, ModelStore.StoredModel stored,
                                           String reason) {
        NativeReadiness readiness = readiness(stored);
        RoutingDecision decision = RoutingDecision.of(requested, stored.id(),
                        RoutingDecision.Backend.ENR_NATIVE, reason)
                .withNativeRegistration(stored.id(), sourceOf(stored), stored.artifactPresent())
                .withNativeExecution(readiness.architecture(), readiness.executable(),
                        readiness.missing());
        if (!readiness.executable()) {
            String msg = "ENR native model '" + stored.id()
                    + "' is not executable by the native engine: " + readiness.reason();
            RoutingDecision error = decision.withError(msg);
            throw new ModelRouteException(error, 422, msg);
        }
        return decision;
    }

    /**
     * Returns an explicit provider for a {@code provider:model} or
     * {@code provider/model} request. The {@code ollama:} prefix targets the
     * configured Ollama endpoint even when it is not persisted as a provider.
     */
    private Provider explicitProvider(String requested, String[] restOut) {
        int colon = requested.indexOf(':');
        int slash = requested.indexOf('/');
        int prefixEnd = -1;
        if (colon > 0 && slash > 0) {
            prefixEnd = Math.min(colon, slash);
        } else if (colon > 0) {
            prefixEnd = colon;
        } else if (slash > 0) {
            prefixEnd = slash;
        }
        if (prefixEnd <= 0) {
            return null;
        }
        String prefix = requested.substring(0, prefixEnd);
        String target = requested.substring(prefixEnd + 1);
        Provider configured = providers.get(prefix);
        if (configured != null) {
            restOut[0] = target;
            return configured;
        }
        if ("ollama".equalsIgnoreCase(prefix) && !target.isBlank()) {
            restOut[0] = target;
            return backendManager.ollamaProvider();
        }
        return null;
    }

    private record OllamaCandidate(String providerId, Provider provider, String name, String digest,
                                   long sizeBytes, String family, String quantization, int rank) {
    }

    /** Finds the Ollama registration matching a requested model name deterministically. */
    private OllamaCandidate findOllamaCandidate(String requested) {
        List<OllamaCandidate> candidates = new ArrayList<>();

        Map<String, ProviderClient.OllamaModelInfo> infoByName = new LinkedHashMap<>();
        for (ProviderClient.OllamaModelInfo info : backendManager.ollamaModelInfos()) {
            infoByName.put(info.name(), info);
        }
        Map<String, ModelStore.StoredModel> storeOllama = new LinkedHashMap<>();
        for (ModelStore.StoredModel stored : store.list()) {
            if (isOllamaSource(stored.manifest().source())) {
                storeOllama.putIfAbsent(stored.id(), stored);
            }
        }
        Set<String> implicitNames = new LinkedHashSet<>();
        implicitNames.addAll(infoByName.keySet());
        implicitNames.addAll(storeOllama.keySet());
        implicitNames.addAll(backendManager.ollamaModels());
        Provider implicit = backendManager.ollamaProvider();
        for (String name : implicitNames) {
            int rank = ollamaRank(requested, name);
            if (rank < 0) {
                continue;
            }
            ProviderClient.OllamaModelInfo info = infoByName.get(name);
            ModelStore.StoredModel stored = storeOllama.get(name);
            String digest = info != null && info.digest() != null && !info.digest().isBlank()
                    ? info.digest()
                    : stored != null ? stored.manifest().digest() : "";
            long size = info != null ? info.sizeBytes()
                    : stored != null ? stored.manifest().sizeBytes() : -1;
            String family = info != null ? info.family() : "";
            String quantization = info != null ? info.quantization() : "";
            candidates.add(new OllamaCandidate("ollama", implicit, name, digest, size, family,
                    quantization, rank));
        }

        for (Provider provider : providers.enabled()) {
            if (provider.type() != ProviderType.OLLAMA) {
                continue;
            }
            List<String> models;
            try {
                models = providers.models(provider);
            } catch (Exception e) {
                log.warn("router", "Could not enumerate Ollama provider " + provider.id()
                        + ": " + e.getMessage());
                continue;
            }
            for (String name : models) {
                int rank = ollamaRank(requested, name);
                if (rank >= 0) {
                    candidates.add(new OllamaCandidate(provider.id(), provider, name, "", -1, "", "",
                            rank));
                }
            }
        }

        if (candidates.isEmpty()) {
            return null;
        }
        candidates.sort(Comparator.comparingInt(OllamaCandidate::rank)
                .thenComparing(OllamaCandidate::providerId)
                .thenComparing(OllamaCandidate::name));
        OllamaCandidate best = candidates.get(0);
        List<String> tiedProviders = candidates.stream()
                .filter(c -> c.rank() == best.rank())
                .map(OllamaCandidate::providerId)
                .distinct()
                .toList();
        if (tiedProviders.size() > 1) {
            String msg = "Model '" + requested + "' is ambiguous across Ollama providers "
                    + tiedProviders + "; use <provider>:" + requested + " to disambiguate";
            RoutingDecision d = RoutingDecision.of(requested, requested,
                    RoutingDecision.Backend.UNAVAILABLE, msg).withError(msg);
            throw new ModelRouteException(d, 409, msg);
        }
        return best;
    }

    /**
     * Ollama name matching: exact name, a missing {@code :latest} tag on the
     * request, or the request carrying {@code :latest} while Ollama lists the
     * bare name.
     */
    private static int ollamaRank(String requested, String candidate) {
        if (candidate.equals(requested)) {
            return 0;
        }
        if (requested.indexOf(':') < 0 && candidate.equals(requested + ":latest")) {
            return 1;
        }
        if (requested.endsWith(":latest")) {
            String bare = requested.substring(0, requested.length() - ":latest".length());
            if (candidate.equals(bare)) {
                return 2;
            }
        }
        return -1;
    }

    private boolean ollamaCatalogListingEnabled() {
        return config.modelProviders() != null && config.modelProviders().has("ollama.endpoint");
    }

    private static boolean isOllamaSource(String source) {
        return source != null && source.startsWith("ollama");
    }

    private static String sourceOf(ModelStore.StoredModel stored) {
        String source = stored.manifest().source();
        return source == null ? "" : source;
    }

    private static String normalizeDigest(String digest) {
        if (digest == null) {
            return "";
        }
        String d = digest.strip().toLowerCase(java.util.Locale.ROOT);
        return d.startsWith("sha256:") ? d.substring("sha256:".length()) : d;
    }

    private Provider providerFor(RoutingDecision decision) {
        if (decision.providerId() != null && !decision.providerId().isBlank()) {
            Provider configured = providers.get(decision.providerId());
            if (configured != null) {
                return configured;
            }
            if ("ollama".equals(decision.providerId())) {
                return backendManager.ollamaProvider();
            }
        }
        if (decision.backend() == RoutingDecision.Backend.OLLAMA_PROXY) {
            return backendManager.ollamaProvider();
        }
        throw new IllegalStateException("No provider available for routing decision: "
                + decision.toJson());
    }

    private void recordRouting(RoutingDecision decision) {
        JsonObject record = decision.toJson();
        record.put("timestamp_ms", System.currentTimeMillis());
        synchronized (recentRouting) {
            recentRouting.addLast(record);
            while (recentRouting.size() > MAX_ROUTING_HISTORY) {
                recentRouting.removeFirst();
            }
        }
        log.info("routing", "requested=" + decision.requestedModel()
                + " canonical=" + decision.canonicalModelId()
                + " backend=" + decision.backend().name()
                + " reason=" + decision.reason()
                + (decision.providerId() == null ? "" : " provider=" + decision.providerId())
                + (decision.architecture() == null || decision.architecture().isBlank()
                        ? "" : " architecture=" + decision.architecture())
                + (decision.nativeExecutable() ? " native_executable=true" : "")
                + (decision.error() == null ? "" : " error=" + decision.error()));
    }

    private JsonArray recentRoutingJson() {
        JsonArray arr = new JsonArray();
        synchronized (recentRouting) {
            for (JsonObject entry : recentRouting) {
                arr.add(entry);
            }
        }
        return arr;
    }

    private NativeReadiness readiness(ModelStore.StoredModel stored) {
        return readinessFor(stored.manifest().modelFile(), stored.manifest().format());
    }

    private NativeReadiness readinessFor(Path file, String format) {
        if (file == null) {
            return NativeReadiness.missingArtifact();
        }
        String key = file.toAbsolutePath().normalize().toString();
        long size = -1;
        long mtime = 0;
        try {
            if (Files.isRegularFile(file)) {
                size = Files.size(file);
                mtime = Files.getLastModifiedTime(file).toMillis();
            }
        } catch (IOException ignored) {
            // treat as missing/unchanged metadata
        }
        CachedReadiness cached = readinessCache.get(key);
        if (cached != null && cached.size() == size && cached.mtime() == mtime) {
            return cached.readiness();
        }
        NativeReadiness readiness = NativeReadiness.evaluate(file, format);
        readinessCache.put(key, new CachedReadiness(size, mtime, readiness));
        return readiness;
    }

    // ------------------------------------------------------------ chat

    public JsonObject chat(String modelName, List<ChatMessage> messages, ChatOptions options) {
        long started = System.currentTimeMillis();
        String mode = requestedProviderMode(options);
        RoutingDecision decision = resolveRouting(modelName, mode);
        validateTools(decision, options);
        logRequest(decision, messages, options);
        JsonObject response;
        if (decision.backend() == RoutingDecision.Backend.ENR_NATIVE) {
            response = chatLocal(decision, messages, options, started);
            if (response.has("error") && fallbackAllowed(mode)) {
                String original = response.getString("error", "native inference failed");
                RoutingDecision fallback = fallbackDecision(modelName, decision.reason(), original);
                if (fallback != null) {
                    response = chatProvider(fallback, messages, options, started);
                    response.put("fallback", true);
                    response.put("fallback_reason", fallback.fallbackReason());
                    response.put("original_error", original);
                    response.put("fallback_executed", true);
                }
            }
        } else if (decision.backend() == RoutingDecision.Backend.OLLAMA_PROXY
                || decision.backend() == RoutingDecision.Backend.OTHER_PROVIDER) {
            response = chatProvider(decision, messages, options, started);
        } else {
            String msg = decision.error() == null ? "Model unavailable" : decision.error();
            throw new ModelRouteException(decision, 404, msg);
        }
        response.put("requested_provider_mode", mode);
        return response;
    }

    private void logRequest(RoutingDecision decision, List<ChatMessage> messages,
                            ChatOptions options) {
        log.info("chat", "request model=" + decision.requestedModel()
                + " canonical=" + decision.canonicalModelId()
                + " backend=" + decision.backend().name()
                + (decision.providerId() == null ? "" : " provider=" + decision.providerId())
                + " messages=" + messages.size()
                + " tools=" + (options.tools() == null ? 0 : options.tools().size())
                + " stream=" + options.stream());
    }

    /** Streams chat output; final chunk has done=true and carries the routing decision. */
    public void chatStream(String modelName, List<ChatMessage> messages, ChatOptions options,
                           Consumer<JsonObject> onChunk) {
        long started = System.currentTimeMillis();
        RoutingDecision decision = null;
        String mode = null;
        try {
            mode = requestedProviderMode(options);
            decision = resolveRouting(modelName, mode);
            validateTools(decision, options);
            logRequest(decision, messages, options);
            if (decision.backend() == RoutingDecision.Backend.ENR_NATIVE) {
                java.util.concurrent.atomic.AtomicBoolean emittedOutput =
                        new java.util.concurrent.atomic.AtomicBoolean(false);
                EnrRuntime.TextResult result;
                StringBuilder reasoningAcc = new StringBuilder();
                try {
                    result = runLocalStream(decision, messages, options, started, reasoningAcc, chunk -> {
                        // Any chunk delivered to the caller has begun the stream —
                        // content, reasoning/thinking, tool calls or an empty delta.
                        // Provider fallback must never start after streaming began.
                        emittedOutput.set(true);
                        onChunk.accept(chunk);
                    });
                } catch (RuntimeException e) {
                    if (!emittedOutput.get() && fallbackAllowed(mode)) {
                        String original = e.getMessage() == null
                                ? e.getClass().getSimpleName() : e.getMessage();
                        RoutingDecision fallback = fallbackDecision(modelName, decision.reason(), original);
                        if (fallback != null) {
                            streamProvider(fallback, messages, options, started, onChunk);
                            return;
                        }
                    }
                    throw e;
                }
                if (result.failed() && !emittedOutput.get() && fallbackAllowed(mode)) {
                    String original = result.error() == null ? "native inference failed" : result.error();
                    RoutingDecision fallback = fallbackDecision(modelName, decision.reason(), original);
                    if (fallback != null) {
                        streamProvider(fallback, messages, options, started, onChunk);
                        return;
                    }
                }
                emitLocalFinal(decision, result, reasoningAcc.toString(), started, mode, onChunk);
            } else if (decision.backend() == RoutingDecision.Backend.OLLAMA_PROXY
                    || decision.backend() == RoutingDecision.Backend.OTHER_PROVIDER) {
                streamProvider(decision, messages, options, started, onChunk);
            } else {
                String msg = decision.error() == null ? "Model unavailable" : decision.error();
                throw new ModelRouteException(decision, 404, msg);
            }
        } catch (ModelRouteException e) {
            String msg = e.getMessage() == null ? "Model unavailable" : e.getMessage();
            emitStreamError(onChunk, e.decision().withError(msg), msg);
        } catch (RuntimeException e) {
            String msg = e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage();
            RoutingDecision base = decision != null ? decision
                    : RoutingDecision.of(modelName == null ? "" : modelName, "",
                    RoutingDecision.Backend.UNAVAILABLE, "routing failed");
            emitStreamError(onChunk, base.withError(msg), msg);
        }
    }

    private void emitStreamError(Consumer<JsonObject> onChunk, RoutingDecision decision,
                                 String message) {
        JsonObject obj = new JsonObject();
        obj.put("content", "");
        obj.put("done", true);
        obj.put("finish_reason", "error");
        obj.put("error", message);
        decision.applyTo(obj);
        onChunk.accept(obj);
    }

    /** Adds native runtime timing breakdown fields (additive, API-compatible). */
    private static void putNativeTimings(JsonObject response, EnrRuntime.TextResult result) {
        response.put("tokenization_ms", result.tokenizationMs());
        response.put("prefill_ms", result.prefillMs());
        response.put("decode_ms", result.decodeMs());
        response.put("ttft_ms", result.ttftMs());
        response.put("prefill_tokens_per_second", result.prefillMs() > 0.0
                ? result.promptTokens() * 1000.0 / result.prefillMs() : 0.0);
        int decodeTokens = Math.max(0, result.generatedTokens() - 1);
        response.put("decode_tokens_per_second", result.decodeMs() > 0.0
                ? decodeTokens * 1000.0 / result.decodeMs() : 0.0);
        response.put("tokenization_tokens_per_second", result.tokenizationMs() > 0.0
                ? result.promptTokens() * 1000.0 / result.tokenizationMs() : 0.0);
    }

    private JsonObject chatLocal(RoutingDecision decision, List<ChatMessage> messages,
                                 ChatOptions options, long started) {
        String modelId = decision.canonicalModelId();
        try {
            ensureLoaded(modelId);
            String prompt = buildPromptFor(modelId, messages);
            EnrRuntime.InferenceOptions inferenceOptions = new EnrRuntime.InferenceOptions(
                    options.maxTokens() > 0 ? options.maxTokens() : configuredOutputBudget(modelId),
                    samplingFrom(options), stopTokensFrom(modelId, options), null, null);
            EnrRuntime.TextResult result = runtime.infer(modelId, prompt, inferenceOptions, null);
            ReasoningContent.Split reasoning = ReasoningContent.split(result.text());
            JsonObject response = new JsonObject();
            response.put("content", reasoning.content());
            if (reasoning.hasReasoning()) {
                response.put("reasoning_content", reasoning.reasoning());
                response.put("thinking", reasoning.reasoning());
            }
            response.put("model", modelId);
            response.put("local", true);
            response.put("finish_reason", finishReason(result.reason()));
            response.put("prompt_tokens", result.promptTokens());
            response.put("completion_tokens", result.generatedTokens());
            long elapsed = System.currentTimeMillis() - started;
            response.put("elapsed_ms", elapsed);
            response.put("provider_latency_ms", elapsed);
            putNativeTimings(response, result);
            if (result.failed()) {
                String error = result.error() == null ? "native inference failed" : result.error();
                response.put("error", error);
                response.put("error_status", 500);
                decision.withError(error).applyTo(response);
            } else {
                decision.applyTo(response);
            }
            return response;
        } catch (RuntimeException e) {
            String msg = e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage();
            int status = e instanceof NativeCapabilityException || e instanceof ModelRouteException
                    ? 422 : 500;
            JsonObject response = new JsonObject();
            response.put("content", "");
            response.put("model", modelId);
            response.put("local", true);
            response.put("finish_reason", "error");
            response.put("error", msg);
            response.put("error_status", status);
            response.put("elapsed_ms", System.currentTimeMillis() - started);
            decision.withError(msg).applyTo(response);
            return response;
        }
    }

    private EnrRuntime.TextResult runLocalStream(RoutingDecision decision, List<ChatMessage> messages,
                                                 ChatOptions options, long started,
                                                 StringBuilder reasoningAcc,
                                                 Consumer<JsonObject> onChunk) {
        String modelId = decision.canonicalModelId();
        ensureLoaded(modelId);
        String prompt = buildPromptFor(modelId, messages);
        EnrRuntime.InferenceOptions inferenceOptions = new EnrRuntime.InferenceOptions(
                options.maxTokens() > 0 ? options.maxTokens() : configuredOutputBudget(modelId),
                samplingFrom(options), stopTokensFrom(modelId, options), null, null);
        ReasoningContent.Streaming splitter = ReasoningContent.streaming();
        ReasoningContent.Streaming.Sink emit = (isReasoning, segment) -> {
            JsonObject obj = new JsonObject();
            if (isReasoning) {
                obj.put("reasoning_content", segment);
                obj.put("thinking", segment);
                obj.put("content", "");
                reasoningAcc.append(segment);
            } else {
                obj.put("content", segment);
            }
            obj.put("done", false);
            obj.put("finish_reason", "");
            obj.put("backend", decision.backend().name());
            obj.put("canonical_model", modelId);
            obj.put("routing_reason", decision.reason());
            obj.put("elapsed_ms", System.currentTimeMillis() - started);
            onChunk.accept(obj);
        };
        EnrRuntime.TextResult result = runtime.inferStream(modelId, prompt, inferenceOptions,
                (tokenId, piece) -> splitter.feed(piece, emit)).future().join();
        // Flush any trailing partial marker buffered across the final chunk.
        splitter.finish(emit);
        return result;
    }

    private void emitLocalFinal(RoutingDecision decision, EnrRuntime.TextResult result,
                                String reasoning, long started, String mode,
                                Consumer<JsonObject> onChunk) {
        JsonObject obj = new JsonObject();
        obj.put("content", "");
        if (reasoning != null && !reasoning.isBlank()) {
            obj.put("reasoning_content", reasoning);
            obj.put("thinking", reasoning);
        }
        obj.put("done", true);
        obj.put("finish_reason", finishReason(result.reason()));
        obj.put("prompt_tokens", result.promptTokens());
        obj.put("completion_tokens", result.generatedTokens());
        obj.put("elapsed_ms", System.currentTimeMillis() - started);
        obj.put("provider_latency_ms", System.currentTimeMillis() - started);
        obj.put("requested_provider_mode", mode);
        putNativeTimings(obj, result);
        if (result.failed()) {
            String error = result.error() == null ? "native inference failed" : result.error();
            obj.put("error", error);
            decision.withError(error).applyTo(obj);
        } else {
            decision.applyTo(obj);
        }
        onChunk.accept(obj);
    }

    private void streamProvider(RoutingDecision decision, List<ChatMessage> messages,
                                ChatOptions options, long started, Consumer<JsonObject> onChunk) {
        Provider provider = providerFor(decision);
        try {
            providerClient.chatStream(provider, decision.canonicalModelId(), messages,
                    providerOptions(options, true), chunk -> {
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
                        obj.put("requested_provider_mode", modeForResponse(options));
                        if (chunk.done()) {
                            decision.applyTo(obj);
                        } else {
                            obj.put("backend", decision.backend().name());
                            obj.put("canonical_model", decision.canonicalModelId());
                            obj.put("routing_reason", decision.reason());
                        }
                        onChunk.accept(obj);
                    });
        } catch (Exception e) {
            String message = e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage();
            emitStreamError(onChunk, decision.withError(message), message);
        }
    }

    private JsonObject chatProvider(RoutingDecision decision, List<ChatMessage> messages,
                                    ChatOptions options, long started) {
        Provider provider = providerFor(decision);
        long call0 = System.nanoTime();
        ProviderClient.ChatResult result = providerClient.chat(provider,
                decision.canonicalModelId(), messages, providerOptions(options, false));
        long providerMs = (System.nanoTime() - call0) / 1_000_000L;
        JsonObject response = new JsonObject();
        response.put("content", result.content());
        response.put("model", decision.canonicalModelId());
        response.put("provider", provider.id());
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
        response.put("provider_latency_ms", providerMs);
        response.put("requested_provider_mode", modeForResponse(options));
        RoutingDecision effective = result.ok() ? decision : decision.withError(result.error());
        effective.applyTo(response);
        if (!result.ok()) {
            response.put("error", result.error());
            response.put("error_status", result.status());
        }
        return response;
    }

    private String modeForResponse(ChatOptions options) {
        String m = normalizeProviderMode(options == null ? null : options.providerMode());
        return m == null ? "AUTO" : m;
    }

    private ProviderClient.ChatOptions providerOptions(ChatOptions options, boolean stream) {
        Integer timeout = config.requestTimeoutSeconds() > 0
                ? config.requestTimeoutSeconds() : null;
        return new ProviderClient.ChatOptions(options.maxTokens(), options.temperature(),
                options.topP(), options.topK(), options.repeatPenalty(), options.seed(),
                options.stop(), stream, options.tools(), options.numCtx(), timeout);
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
        validateTools(previewRouting(modelName, options == null ? null : options.providerMode()), options);
    }

    private void validateTools(RoutingDecision decision, ChatOptions options) {
        if (options.tools() == null || options.tools().size() == 0) {
            return;
        }
        if (decision.backend() == RoutingDecision.Backend.ENR_NATIVE) {
            throw new ToolCallingUnsupportedException("Model '" + decision.requestedModel()
                    + "' does not support tools (local ENR models are text-only)");
        }
        ProviderType type = providerFor(decision).type();
        if (type == ProviderType.ANTHROPIC || type == ProviderType.GEMINI
                || type == ProviderType.NATIVE) {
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
            return ChatTemplates.renderLlama3Template(messages, llama3DateString());
        }
        if (ChatTemplates.isQwen4(chatTemplate)) {
            return ChatTemplates.renderQwen4(messages);
        }
        if (ChatTemplates.isChatML(chatTemplate)) {
            return ChatTemplates.renderChatML(messages);
        }
        return ChatTemplates.renderPlain(messages);
    }

    /**
     * Resolves the configurable Llama 3 chat-date injection policy. The default
     * path ("off") emits the static Cutting Knowledge Date header only so the
     * prompt matches the reference template without extra clock-dependent text.
     * "auto" injects today's date, and any other value is treated as an explicit
     * date string (e.g. "18 Dec 2026") for intentional date-aware behavior.
     */
    private String llama3DateString() {
        String mode = config == null ? null : config.llama3ChatDate();
        if (mode == null || mode.isBlank()) {
            return null;
        }
        String trimmed = mode.strip();
        if ("off".equalsIgnoreCase(trimmed) || "none".equalsIgnoreCase(trimmed)
                || "false".equalsIgnoreCase(trimmed)) {
            return null;
        }
        if ("auto".equalsIgnoreCase(trimmed) || "true".equalsIgnoreCase(trimmed)) {
            return ChatTemplates.defaultLlamaDate();
        }
        return trimmed;
    }

    /**
     * Lazily loads a native model after consulting the shared execution planner.
     * A native registration that is not executable yields an explicit
     * {@link NativeCapabilityException} — never an Ollama fallback.
     */
    private void ensureLoaded(String modelId) {
        if (runtime.models().get(modelId) != null) {
            return;
        }
        ModelStore.StoredModel stored = store.find(modelId);
        Path file = stored == null ? null : stored.manifest().modelFile();
        if (file == null || !Files.isRegularFile(file)) {
            throw new NativeCapabilityException("ENR native model '" + modelId
                    + "' artifact is missing" + (file == null ? "" : ": " + file));
        }
        NativeReadiness readiness = readiness(stored);
        if (!readiness.executable()) {
            throw new NativeCapabilityException("ENR native model '" + modelId
                    + "' is not executable by the native engine: " + readiness.reason());
        }
        try {
            runtime.loadModel(file, modelId, null);
        } catch (Exception e) {
            throw new NativeCapabilityException("Failed to load ENR native model " + modelId
                    + ": " + e.getMessage(), e);
        }
        if (runtime.models().get(modelId) == null) {
            throw new NativeCapabilityException("ENR native model " + modelId + " failed to load");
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

    private int configuredOutputBudget(String modelId) {
        try {
            return configurationService.outputBudgetForModel(modelId);
        } catch (RuntimeException e) {
            return config.defaultMaxTokens();
        }
    }

    private ai.enr.inference.sample.SamplingConfig samplingFrom(ChatOptions options) {
        var sampling = ai.enr.inference.sample.SamplingConfig.defaults();
        JsonObject gen = configurationService.effectiveGeneration();
        sampling = sampling.withTemperature((float) gen.getDouble("temperature", sampling.temperature()));
        sampling = sampling.withTopP((float) gen.getDouble("topP", sampling.topP()));
        sampling = sampling.withTopK(gen.getInt("topK", sampling.topK()));
        sampling = sampling.withRepeatPenalty((float) gen.getDouble("repetitionPenalty", sampling.repeatPenalty()));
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
        root.put("routing", recentRoutingJson());
        JsonObject routingCounts = new JsonObject();
        synchronized (recentRouting) {
            for (RoutingDecision.Backend backend : RoutingDecision.Backend.values()) {
                int count = 0;
                for (JsonObject entry : recentRouting) {
                    if (backend.name().equals(entry.getString("backend", ""))) {
                        count++;
                    }
                }
                routingCounts.put(backend.name(), count);
            }
        }
        root.put("routing_counts", routingCounts);
        return root;
    }

    /** Unified model catalog: native + Ollama models with backend availability. */
    public JsonObject unifiedModels() {
        return backendManager.unifiedModels();
    }

    /**
     * All routable model names for OpenAI-style listing: ENR native ids,
     * Ollama model names (implicit endpoint + discovered registrations) and
     * configured provider-prefixed models, deduplicated and deterministically
     * sorted.
     */
    public List<String> routableModelNames() {
        Set<String> names = new LinkedHashSet<>();
        for (ModelStore.StoredModel stored : store.list()) {
            if (!isOllamaSource(stored.manifest().source())) {
                if (stored.artifactPresent()) {
                    names.add(stored.id());
                }
            } else {
                names.add(stored.id());
            }
        }
        for (ModelInstance model : runtime.models().list()) {
            names.add(model.id());
        }
        for (String name : backendManager.ollamaModels()) {
            names.add(name);
        }
        for (ProviderClient.OllamaModelInfo info : backendManager.ollamaModelInfos()) {
            names.add(info.name());
        }
        for (Provider provider : providers.enabled()) {
            try {
                for (String model : providers.models(provider)) {
                    if (provider.type() == ProviderType.OLLAMA && "ollama".equals(provider.id())) {
                        names.add(model);
                    } else {
                        names.add(provider.id() + ":" + model);
                    }
                }
            } catch (Exception e) {
                log.warn("router", "Could not enumerate models of provider " + provider.id()
                        + ": " + e.getMessage());
            }
        }
        List<String> sorted = new ArrayList<>(names);
        sorted.sort(Comparator.naturalOrder());
        return sorted;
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
        List<ModelStore.StoredModel> storedList = store.list();
        for (ModelStore.StoredModel stored : storedList) {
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
            entry.put("backend", isOllamaSource(stored.manifest().source())
                    ? RoutingDecision.Backend.OLLAMA_PROXY.name()
                    : RoutingDecision.Backend.ENR_NATIVE.name());
            JsonArray capabilities = new JsonArray();
            capabilities.add("completion");
            entry.put("capabilities", capabilities);
            models.add(entry);
        }
        if (ollamaCatalogListingEnabled()) {
            for (ProviderClient.OllamaModelInfo info : backendManager.ollamaModelInfos()) {
                if (matchesStoredIdentity(info, storedList)) {
                    continue;
                }
            JsonObject entry = new JsonObject();
            entry.put("name", info.name());
            entry.put("model", info.name());
            entry.put("modified_at", java.time.Instant.now().toString());
            entry.put("size", Math.max(info.sizeBytes(), 0));
            entry.put("digest", info.digest() == null ? "" : info.digest());
            JsonObject details = new JsonObject();
            details.put("format", "gguf");
            details.put("family", info.family() == null ? "" : info.family());
            details.put("parameter_size", "");
            details.put("quantization_level", info.quantization() == null ? "" : info.quantization());
            entry.put("details", details);
            entry.put("backend", RoutingDecision.Backend.OLLAMA_PROXY.name());
            JsonArray capabilities = new JsonArray();
            capabilities.add("completion");
                entry.put("capabilities", capabilities);
                models.add(entry);
            }
        }
        return models;
    }

    public JsonObject ollamaShow(String name) {
        ModelStore.StoredModel stored = store.find(name);
        if (stored == null) {
            // Ollama-only model: forward the metadata request to Ollama when it owns it.
            OllamaListingMatch match = implicitOllamaMatch(name, null);
            if (match == null && !backendManager.ollamaModels().isEmpty()) {
                for (String candidate : backendManager.ollamaModels()) {
                    if (ollamaRank(name, candidate) >= 0) {
                        match = new OllamaListingMatch("ollama", candidate, "", -1, "", "");
                        break;
                    }
                }
            }
            if (match != null) {
                try {
                    return providerClient.ollamaShow(backendManager.ollamaProvider(), match.name());
                } catch (Exception e) {
                    String error = e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage();
                    throw new IllegalArgumentException("Model not installed: " + name
                            + " (Ollama metadata request failed: " + error + ")");
                }
            }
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

    /** GGUF header metadata for a model: cached manifest metadata or cached inspection. */
    private JsonObject ggufMetadata(ModelStore.StoredModel stored) {
        JsonObject meta = stored.manifest().metadata();
        if (meta != null) {
            return meta;
        }
        return cachedGgufMetadata(stored);
    }

    private JsonObject cachedGgufMetadata(ModelStore.StoredModel stored) {
        if (!"gguf".equalsIgnoreCase(stored.manifest().format())) {
            return null;
        }
        Path file = stored.manifest().modelFile();
        if (file == null || !Files.isRegularFile(file)) {
            return null;
        }
        String key = file.toAbsolutePath().normalize().toString();
        long size = -1;
        long mtime = 0;
        try {
            size = Files.size(file);
            mtime = Files.getLastModifiedTime(file).toMillis();
        } catch (IOException ignored) {
            // treat as unchanged
        }
        CachedMetadata cached = metadataCache.get(key);
        if (cached != null && cached.size() == size && cached.mtime() == mtime) {
            return cached.metadata();
        }
        try {
            JsonObject inspected = GgufInspector.inspect(file);
            metadataCache.put(key, new CachedMetadata(size, mtime, inspected));
            return inspected;
        } catch (IOException ignored) {
            return null;
        }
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
        if (migrationCoordinator != null) {
            migrationCoordinator.close();
        }
        modelManagement.close();
        shardedDownloads.close();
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
