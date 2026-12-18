package ai.enr.manager.backend;

import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.logs.LogBuffer;
import ai.enr.manager.provider.Provider;
import ai.enr.manager.provider.ProviderClient;
import ai.enr.manager.provider.ProviderType;
import ai.enr.manager.store.ModelStore;

import java.util.List;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Backend discovery, monitoring and failover for the dual inference runtime.
 *
 * <p>ENR has two execution backends:</p>
 * <ul>
 *   <li><b>Native</b> — always available; runs installed {@code .evo}/{@code .gguf}
 *       models on the built-in CPU/CUDA engine.</li>
 *   <li><b>Ollama</b> — optional; used when a local Ollama server is reachable,
 *       so Ollama models are exposed and forwarded through ENR.</li>
 * </ul>
 *
 * <p>The manager probes the configured Ollama endpoint at startup and then on a
 * fixed interval. State transitions are thread-safe; switching only affects the
 * resolution of <em>new</em> requests and never interrupts an in-flight request.
 * The native backend is never disabled by Ollama's absence, so ENR remains fully
 * operational as a standalone runtime when Ollama is stopped.</p>
 */
public final class BackendManager implements AutoCloseable {

    /** Default Ollama HTTP endpoint, mirrored from the Ollama model provider. */
    public static final String DEFAULT_OLLAMA_ENDPOINT = "http://localhost:11434";

    /** Runtime backend state. */
    public enum State {
        INITIALIZING,
        OLLAMA_AVAILABLE,
        NATIVE_AVAILABLE,
        OLLAMA_ACTIVE,
        NATIVE_ACTIVE,
        SWITCHING_BACKEND,
        DEGRADED,
        ERROR
    }

    private static final long PROBE_INTERVAL_SECONDS = 15;

    private final String endpoint;
    private final ProviderClient client;
    private final ModelStore store;
    private final LogBuffer log;
    private final ScheduledExecutorService monitor;

    private final AtomicReference<State> state = new AtomicReference<>(State.INITIALIZING);
    private volatile boolean ollamaAvailable;
    private volatile boolean ollamaEverAvailable;
    private volatile List<String> ollamaModels = List.of();
    private volatile List<ProviderClient.OllamaModelInfo> ollamaInfos = List.of();
    private volatile long lastProbeAt;
    private volatile String lastProbeError = "";
    private volatile boolean closed;
    /** Guards the one-shot initial probe scheduled by {@link #initialize()}. */
    private boolean initialProbePending;

    public BackendManager(String endpoint, ProviderClient client, ModelStore store, LogBuffer log) {
        this.endpoint = endpoint == null || endpoint.isBlank() ? DEFAULT_OLLAMA_ENDPOINT : endpoint.strip();
        this.client = client;
        this.store = store;
        this.log = log;
        this.monitor = Executors.newSingleThreadScheduledExecutor(r -> {
            Thread thread = new Thread(r, "enr-backend-monitor");
            thread.setDaemon(true);
            return thread;
        });
    }

    /** Probes Ollama on the monitor thread and starts the periodic monitor. */
    public void initialize() {
        synchronized (this) {
            initialProbePending = true;
        }
        monitor.execute(this::runInitialProbe);
        monitor.scheduleWithFixedDelay(this::safeProbe, PROBE_INTERVAL_SECONDS, PROBE_INTERVAL_SECONDS,
                TimeUnit.SECONDS);
    }

    /**
     * Runs the one-shot startup probe unless an explicit {@link #probe()} has
     * already supplied a fresh result, avoiding a redundant background probe
     * overwriting the state observed right after the explicit probe.
     */
    private void runInitialProbe() {
        synchronized (this) {
            if (!initialProbePending) {
                return;
            }
            initialProbePending = false;
        }
        safeProbe();
    }

    private void safeProbe() {
        try {
            probe();
        } catch (RuntimeException e) {
            lastProbeError = e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage();
            state.set(State.ERROR);
            log.warn("backend", "Backend monitor probe failed: " + lastProbeError);
        }
    }

    /** Performs one Ollama availability probe and updates state. */
    public synchronized void probe() {
        initialProbePending = false;
        if (closed) {
            return;
        }
        boolean wasAvailable = ollamaAvailable;
        state.set(wasAvailable || ollamaEverAvailable ? State.SWITCHING_BACKEND : State.INITIALIZING);

        boolean available = false;
        List<String> models = List.of();
        List<ProviderClient.OllamaModelInfo> infos = List.of();
        String error = "";
        try {
            infos = client.ollamaModelInfos(implicitProvider());
            models = infos.stream().map(ProviderClient.OllamaModelInfo::name).toList();
            available = true;
        } catch (Exception e) {
            error = e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage();
        }

        lastProbeAt = System.currentTimeMillis();
        lastProbeError = available ? "" : error;
        ollamaAvailable = available;
        ollamaModels = available ? List.copyOf(models) : List.of();
        ollamaInfos = available ? List.copyOf(infos) : List.of();
        if (available) {
            ollamaEverAvailable = true;
        }

        State next = computeState(wasAvailable);
        state.set(next);
        if (available && !wasAvailable) {
            log.info("backend", "Ollama backend available at " + endpoint
                    + " (" + models.size() + " models); activating Ollama backend");
        } else if (!available && wasAvailable) {
            log.warn("backend", "Ollama backend lost at " + endpoint
                    + "; native backend remains active for local models");
        }
    }

    private State computeState(boolean wasAvailable) {
        if (ollamaAvailable) {
            return State.OLLAMA_ACTIVE;
        }
        if (ollamaEverAvailable || wasAvailable) {
            return State.DEGRADED;
        }
        return State.NATIVE_ACTIVE;
    }

    private Provider implicitProvider() {
        return new Provider("ollama", ProviderType.OLLAMA, "Ollama", endpoint, "", true);
    }

    public State state() {
        return state.get();
    }

    public boolean ollamaAvailable() {
        return ollamaAvailable;
    }

    public boolean nativeAvailable() {
        // The native runtime is always available while ENR runs.
        return true;
    }

    /** Model names currently exposed by the Ollama backend. */
    public List<String> ollamaModels() {
        return ollamaModels;
    }

    /** Full metadata (digest/size/architecture/quantization) of the Ollama catalog. */
    public List<ProviderClient.OllamaModelInfo> ollamaModelInfos() {
        return ollamaInfos;
    }

    /** The implicit Ollama provider pointing at the configured endpoint. */
    public Provider ollamaProvider() {
        return implicitProvider();
    }

    public long lastProbeAt() {
        return lastProbeAt;
    }

    public String lastProbeError() {
        return lastProbeError;
    }

    public String endpoint() {
        return endpoint;
    }

    /** Active backend id: {@code "ollama"} or {@code "native"}. */
    public String activeBackend() {
        return ollamaAvailable ? "ollama" : "native";
    }

    /** Observability payload for health/diagnostics endpoints. */
    public JsonObject status() {
        JsonObject backend = new JsonObject();
        backend.put("state", state().name().toLowerCase());
        backend.put("active_backend", activeBackend());
        backend.put("native_available", nativeAvailable());
        backend.put("ollama_available", ollamaAvailable);
        backend.put("ollama_endpoint", endpoint);
        backend.put("ollama_models", ollamaModels.size());
        backend.put("last_probe_at", lastProbeAt);
        backend.put("last_probe_error", lastProbeError == null ? "" : lastProbeError);

        JsonArray available = new JsonArray();
        available.add("native");
        if (ollamaAvailable) {
            available.add("ollama");
        }
        backend.put("available_backends", available);
        return backend;
    }

    /**
     * Unified model catalog: native installed models plus Ollama models when the
     * Ollama backend is available. Each entry carries its backend and a
     * {@code runnable} flag that is true only when a functional backend can
     * actually execute it.
     */
    public JsonObject unifiedModels() {
        JsonArray models = new JsonArray();
        java.util.Set<String> seen = new java.util.HashSet<>();
        for (ModelStore.StoredModel stored : store.list()) {
            boolean ollamaSource = stored.manifest().source() != null
                    && stored.manifest().source().startsWith("ollama");
            JsonObject entry = new JsonObject();
            entry.put("id", stored.id());
            entry.put("backend", ollamaSource ? "ollama" : "native");
            entry.put("registration", ollamaSource ? "ollama" : "enr-native");
            entry.put("selected_backend", ollamaSource ? "OLLAMA_PROXY" : "ENR_NATIVE");
            entry.put("format", stored.manifest().format());
            entry.put("size_bytes", stored.manifest().sizeBytes());
            entry.put("runnable", ollamaSource
                    ? stored.artifactPresent() && ollamaAvailable
                    : stored.artifactPresent());
            models.add(entry);
            seen.add(stored.id());
        }
        for (ProviderClient.OllamaModelInfo info : ollamaInfos) {
            String name = info.name();
            if (!seen.add(name)) {
                continue;
            }
            JsonObject entry = new JsonObject();
            entry.put("id", name);
            entry.put("backend", "ollama");
            entry.put("registration", "ollama");
            entry.put("selected_backend", "OLLAMA_PROXY");
            entry.put("format", "gguf");
            entry.put("size_bytes", info.sizeBytes());
            entry.put("family", info.family());
            entry.put("quantization", info.quantization());
            entry.put("runnable", ollamaAvailable);
            models.add(entry);
        }
        JsonObject root = new JsonObject();
        root.put("models", models);
        root.put("active_backend", activeBackend());
        return root;
    }

    @Override
    public synchronized void close() {
        closed = true;
        monitor.shutdownNow();
    }
}
