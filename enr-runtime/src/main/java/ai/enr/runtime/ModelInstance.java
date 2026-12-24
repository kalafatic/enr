package ai.enr.runtime;

import ai.enr.compute.ComputeBackend;
import ai.enr.compute.DeviceInfo;
import ai.enr.core.json.JsonObject;
import ai.enr.inference.hybrid.HybridComputeBackend;
import ai.enr.inference.GenerationEngine;
import ai.enr.inference.HybridTransformer;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.Qwen4Transformer;
import ai.enr.inference.DeepSeekTransformer;
import ai.enr.inference.Transformer;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.api.LoadedModel;
import ai.enr.tokenizer.EvoBpeTokenizer;

import java.nio.file.Path;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

/**
 * A loaded model instance bound to a compute backend. Weights are lazily
 * materialized; the instance owns its residency and execution permits.
 */
public final class ModelInstance implements AutoCloseable {

    public enum State {
        LOADING, READY, UNLOADING, UNLOADED, ERROR
    }

    private final String id;
    private final Path path;
    private final LoadedModel loadedModel;
    private final Transformer transformer;
    private final EvoBpeTokenizer tokenizer;
    private final ComputeBackend backend;
    private volatile State state = State.READY;
    private volatile String error;
    private final AtomicLong activeSessions = new AtomicLong();
    private final AtomicLong activeGenerations = new AtomicLong();
    private final AtomicLong totalRequests = new AtomicLong();
    private final AtomicBoolean closed = new AtomicBoolean();
    private final AtomicBoolean closeRequested = new AtomicBoolean();
    /** Serializes generation leases against forced close/closeNow deferral. */
    private final Object lifecycleLock = new Object();
    private final long loadedAt = System.currentTimeMillis();
    private volatile long loadDurationMs;
    private volatile ai.enr.loader.plan.ModelMemoryPlanner.Plan memoryPlan;
    private volatile ai.enr.loader.plan.ModelMemoryPlanner.KvPlacement kvPlacement =
            ai.enr.loader.plan.ModelMemoryPlanner.KvPlacement.HOST_RESIDENT;
    private volatile int kvGpuLayers;

    public ModelInstance(String id, Path path, LoadedModel loadedModel, ComputeBackend backend) {
        this(id, path, loadedModel, backend, null);
    }

    /**
     * @param weightsInitializer optional hook invoked with the freshly created
     *        {@link ModelWeights} before executor construction (used to bind the
     *        hybrid placement context so weight materialization is observed).
     */
    public ModelInstance(String id, Path path, LoadedModel loadedModel, ComputeBackend backend,
                         java.util.function.Consumer<ModelWeights> weightsInitializer) {
        this.id = id;
        this.path = path;
        this.loadedModel = loadedModel;
        this.backend = backend;
        TransformerConfig config = TransformerConfig.from(loadedModel.architecture());
        ModelWeights weights = new ModelWeights(loadedModel);
        if (weightsInitializer != null) {
            weightsInitializer.accept(weights);
        }
        // Adapter-driven executor selection from the shared architecture registry.
        Transformer created;
        try {
            created = ArchitectureExecutors.create(
                    loadedModel.architecture(), config, weights, backend);
            // A successful model load must mean the CUDA module/kernel state (and for
            // the fused path the device weights) is ready for inference. Initializing
            // here also surfaces any CUDA initialization error at load time instead of
            // leaving a "ready" model that fails its first request.
            if (created instanceof GpuTransformer gpu && gpu.fused()) {
                gpu.ensureReadyForInference();
            }
        } catch (RuntimeException | Error e) {
            try { backend.close(); } catch (RuntimeException ignored) {}
            try { loadedModel.releaseHostCaches(); } catch (RuntimeException ignored) {}
            throw e;
        }
        this.transformer = created;
        this.tokenizer = new EvoBpeTokenizer(
                loadedModel.tokenizer().tokenToId(),
                loadedModel.tokenizer().bosTokenId(),
                loadedModel.tokenizer().eosTokenId(),
                loadedModel.tokenizer().unkTokenId(),
                loadedModel.tokenizer().padTokenId(),
                loadedModel.tokenizer().merges(),
                loadedModel.tokenizer().tokenTypes(),
                loadedModel.tokenizer().preTokenizer(),
                loadedModel.tokenizer().addSpacePrefix());
    }

    public String id() {
        return id;
    }

    public Path path() {
        return path;
    }

    public LoadedModel loadedModel() {
        return loadedModel;
    }

    public Transformer transformer() {
        return transformer;
    }

    public EvoBpeTokenizer tokenizer() {
        return tokenizer;
    }

    public ComputeBackend backend() {
        return backend;
    }

    /**
     * The concrete inference execution path in use: {@code fused_cuda} (device-resident
     * fused transformer), {@code cuda} (native CUDA, per-operation), or {@code cpu}.
     */
    public String executionPath() {
        if (transformer instanceof GpuTransformer g) {
            return g.fused() ? "fused_cuda" : backend.name();
        }
        return backend.name();
    }

    /** Whether the device-resident fused CUDA transformer is active for this model. */
    public boolean fused() {
        return transformer instanceof GpuTransformer g && g.fused();
    }

    /** Reason the fused CUDA path is inactive, or {@code null} when it is active. */
    public String fusedFallbackReason() {
        return transformer instanceof GpuTransformer g ? g.fallbackReason() : null;
    }

    /** Device VRAM bytes currently allocated for this model's backend (0 on CPU). */
    public long vramBytes() {
        if (backend instanceof ai.enr.compute.cuda.CudaBackend c) {
            return c.allocatedVramBytes();
        }
        if (backend instanceof HybridComputeBackend h) {
            JsonObject g = h.metricsJson().getObject("gpu_backend_metrics");
            return g == null ? 0L : g.getLong("allocated_vram_bytes", 0L);
        }
        return 0;
    }

    public long peakVramBytes() {
        if (backend instanceof ai.enr.compute.cuda.CudaBackend c) {
            return c.peakAllocatedVramBytes();
        }
        if (backend instanceof HybridComputeBackend h) {
            JsonObject g = h.metricsJson().getObject("gpu_backend_metrics");
            return g == null ? 0L : g.getLong("peak_allocated_vram_bytes", 0L);
        }
        return 0;
    }

    public long loadDurationMs() {
        return loadDurationMs;
    }

    /** Effective memory plan used for this loaded instance (null for non-planned loads). */
    public ai.enr.loader.plan.ModelMemoryPlanner.Plan memoryPlan() {
        return memoryPlan;
    }

    public void memoryPlan(ai.enr.loader.plan.ModelMemoryPlanner.Plan memoryPlan) {
        this.memoryPlan = memoryPlan;
        if (memoryPlan != null) {
            this.kvPlacement = memoryPlan.kvPlacement();
            this.kvGpuLayers = memoryPlan.kvGpuLayers();
        }
    }

    /** Planned KV-cache placement for sessions created on this model. */
    public ai.enr.loader.plan.ModelMemoryPlanner.KvPlacement kvPlacement() {
        return kvPlacement;
    }

    /** Number of attention layers assigned to device KV for HYBRID placement. */
    public int kvGpuLayers() {
        return kvGpuLayers;
    }

    void loadDurationMs(long loadDurationMs) {
        this.loadDurationMs = loadDurationMs;
    }

    public State state() {
        return state;
    }

    public void state(State state) {
        this.state = state;
    }

    public String error() {
        return error;
    }

    public void error(String error) {
        this.error = error;
    }

    public long activeSessions() {
        return activeSessions.get();
    }

    public void beginSession() {
        activeSessions.incrementAndGet();
        totalRequests.incrementAndGet();
    }

    public void endSession() {
        activeSessions.decrementAndGet();
    }

    public long totalRequests() {
        return totalRequests.get();
    }

    /** Marks the start of an in-flight generation (used for safe unload draining). */
    public void beginGeneration() {
        synchronized (lifecycleLock) {
            if (closed.get() || closeRequested.get()) {
                throw new IllegalStateException("Model " + id + " is closing or unloaded");
            }
            activeGenerations.incrementAndGet();
        }
    }

    /** Marks the end of an in-flight generation. */
    public void endGeneration() {
        boolean shouldClose;
        synchronized (lifecycleLock) {
            long remaining = activeGenerations.decrementAndGet();
            shouldClose = remaining <= 0 && closeRequested.get();
        }
        if (shouldClose) {
            closeNow();
        }
    }

    /** Number of generations currently executing against this model. */
    public long activeGenerations() {
        return activeGenerations.get();
    }

    /** Waits (up to {@code timeoutMs}) for in-flight generations to drain. */
    public void drainGenerations(long timeoutMs) {
        long deadline = System.currentTimeMillis() + timeoutMs;
        while (activeGenerations.get() > 0 && System.currentTimeMillis() < deadline) {
            try {
                Thread.sleep(5);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return;
            }
        }
    }

    public long loadedAt() {
        return loadedAt;
    }

    public long weightBytesLoaded() {
        return transformer.weights().loadedBytes();
    }

    public long totalWeightBytes() {
        return loadedModel.weightBytes();
    }

    public DeviceInfo deviceInfo() {
        return backend.deviceInfo();
    }

    public GenerationEngine newGenerationEngine() {
        synchronized (lifecycleLock) {
            // A call that already owns a beginGeneration() lease remains valid even
            // when a forced unload has marked the model UNLOADING: closeNow() is
            // deferred until activeGenerations reaches zero, so the backend is
            // still live for that request. Calls without any active lease are
            // rejected once close has been requested.
            if (closed.get() || (state == State.UNLOADED)
                    || (closeRequested.get() && activeGenerations.get() <= 0)) {
                throw new IllegalStateException("Model " + id + " is closing or unloaded");
            }
            return new GenerationEngine(transformer);
        }
    }

    /**
     * Request release of everything this instance owns. If a generation is still
     * in flight (forced unload), the backend close is deferred until the last
     * generation completes so native device pointers are never freed while in use.
     */
    @Override
    public void close() {
        boolean shouldClose;
        synchronized (lifecycleLock) {
            closeRequested.set(true);
            state(State.UNLOADING);
            shouldClose = activeGenerations.get() <= 0;
        }
        if (shouldClose) {
            closeNow();
        }
    }

    /** Returns true when no generation is active and close is complete. */
    public boolean isClosed() {
        return closed.get();
    }

    /** Waits up to {@code timeoutMs} for a requested close (including deferred close) to complete. */
    public boolean awaitClosed(long timeoutMs) {
        long deadline = System.currentTimeMillis() + timeoutMs;
        while (!closed.get() && System.currentTimeMillis() < deadline) {
            try {
                Thread.sleep(5);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return closed.get();
            }
        }
        return closed.get();
    }

    /** Immediately closes only when the backend is idle; safe to call repeatedly. */
    public void closeIfIdle() {
        close();
    }

    private void closeNow() {
        if (!closed.compareAndSet(false, true)) {
            return;
        }
        state = State.UNLOADED;
        try {
            transformer.releaseAllSessions();
        } catch (RuntimeException ignored) {
            // session cleanup must not prevent backend release
        }
        try {
            transformer.weights().clearCache();
            loadedModel.releaseHostCaches();
        } catch (RuntimeException ignored) {
            // best-effort host cache release
        }
        try {
            backend.close();
        } catch (RuntimeException e) {
            error = "Backend close failed: " + e.getMessage();
        }
        // Model host tensors are now unreachable from the runtime registry; nudge
        // the JVM to reclaim large packed weight arrays promptly after unload so
        // idle RSS does not stay pinned by uncollected old-generation objects.
        System.gc();
    }

    @Override
    public String toString() {
        return "ModelInstance[" + id + " state=" + state + " active=" + activeSessions.get()
                + " " + loadedModel.architecture() + "]";
    }
}
