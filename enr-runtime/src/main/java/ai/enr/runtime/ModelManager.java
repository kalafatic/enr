package ai.enr.runtime;

import ai.enr.compute.Backends;
import ai.enr.compute.ComputeBackend;
import ai.enr.compute.DeviceInfo;
import ai.enr.compute.DeviceKvBackend;
import ai.enr.inference.hybrid.HybridComputeBackend;
import ai.enr.inference.hybrid.HybridPlacementContext;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.plan.ModelMemoryPlanner;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.logging.Logger;
import java.util.stream.Stream;

/**
 * Multi-model registry and lifecycle manager: discovery, load, unload,
 * residency tracking, backend selection and controlled eviction.
 * A model is never unloaded while it has active sessions.
 */
public final class ModelManager {

    private static final Logger LOG = Logger.getLogger(ModelManager.class.getName());

    private volatile RuntimeConfig config;
    private final ConcurrentHashMap<String, ModelInstance> instances = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, String> pathToId = new ConcurrentHashMap<>();

    public ModelManager(RuntimeConfig config) {
        this.config = config;
    }

    /** Applies updated runtime configuration (used by the ENR configuration authority). */
    public void updateConfig(RuntimeConfig config) {
        if (config != null) {
            this.config = config;
        }
    }

    public RuntimeConfig config() {
        return config;
    }

    public List<Path> discoverModelFiles() throws IOException {
        List<Path> found = new ArrayList<>();
        for (Path dir : config.modelDirectories()) {
            if (!Files.isDirectory(dir)) {
                continue;
            }
            try (Stream<Path> stream = Files.list(dir)) {
                stream.filter(Files::isRegularFile)
                        .filter(p -> {
                            String name = p.getFileName().toString().toLowerCase();
                            return name.endsWith(".evo") || name.endsWith(".gguf");
                        })
                        .sorted()
                        .forEach(found::add);
            }
        }
        return found;
    }

    public ModelInstance load(Path path, String preferredBackend) throws Exception {
        return load(path, null, preferredBackend);
    }

    /**
     * Loads a model under an explicit catalog identity. The runtime registration
     * id is {@code id} when supplied (the canonical catalog id), otherwise the
     * file-name-derived id. A blob already loaded under another alias is not
     * re-registered: the canonical-path → id map de-duplicates shared storage so
     * aliases of the same GGUF do not create duplicate model instances.
     */
    public ModelInstance load(Path path, String id, String preferredBackend) throws Exception {
        Path absolute = path.toAbsolutePath();
        String resolvedId = id == null || id.isBlank() ? modelIdFromPath(absolute) : id;
        if (Thread.currentThread().isInterrupted()) {
            throw new java.util.concurrent.CancellationException(
                    "Model load cancelled before opening: " + resolvedId);
        }
        String canonicalPath = canonicalPathOf(absolute);

        String existingId = pathToId.get(canonicalPath);
        if (existingId != null) {
            ModelInstance existing = instances.get(existingId);
            if (existing != null) {
                return existing;
            }
            pathToId.remove(canonicalPath, existingId);
        }
        ModelInstance existing = instances.get(resolvedId);
        if (existing != null) {
            return existing;
        }

        long loadStart = System.nanoTime();
        LoadedModel loadedModel = ModelSources.open(absolute);
        if (Thread.currentThread().isInterrupted()) {
            try { loadedModel.releaseHostCaches(); } catch (RuntimeException ignored) {}
            throw new java.util.concurrent.CancellationException(
                    "Model load cancelled after opening metadata: " + resolvedId);
        }

        RuntimeConfig cfg = config;
        String preference = preferredBackend != null && !preferredBackend.isBlank()
                ? preferredBackend
                : (cfg.placementPolicy() != null && !cfg.placementPolicy().isBlank()
                        ? cfg.placementPolicy() : cfg.preferredBackend());
        String normalizedPreference = preference == null ? "" : preference.trim().toLowerCase(java.util.Locale.ROOT);
        boolean hybridRequested = switch (normalizedPreference) {
            case "hybrid", "auto", "gpu_first", "gpu-first", "cpu_first", "cpu-first" -> true;
            default -> false;
        };
        ComputeBackend backend;
        ModelMemoryPlanner.Plan memoryPlan = null;
        HybridPlacementContext placement = null;
        if (hybridRequested) {
            ModelMemoryPlanner.PlacementPolicy policy = switch (normalizedPreference) {
                case "auto" -> ModelMemoryPlanner.PlacementPolicy.AUTO;
                case "gpu_first", "gpu-first" -> ModelMemoryPlanner.PlacementPolicy.GPU_FIRST;
                case "cpu_first", "cpu-first" -> ModelMemoryPlanner.PlacementPolicy.CPU_FIRST;
                default -> ModelMemoryPlanner.PlacementPolicy.HYBRID;
            };
            // CPU_FIRST is strictly host-only: do not probe or initialize CUDA.
            java.util.Optional<ComputeBackend> cuda = policy == ModelMemoryPlanner.PlacementPolicy.CPU_FIRST
                    ? java.util.Optional.empty() : Backends.cuda();
            long freeGpu = cuda.map(ModelManager::availableGpuBytes).orElse(0L);
            long gpuBudgetCap = parseLongProperty("enr.hybrid.gpuBudgetBytes", cfg.gpuBudgetBytes());
            if (gpuBudgetCap > 0) {
                freeGpu = Math.min(freeGpu, gpuBudgetCap);
            }
            long hostAvail = cfg.cpuMemoryLimitBytes() > 0
                    ? cfg.cpuMemoryLimitBytes()
                    : Math.max(0L, DeviceInfo.cpu().freeMemoryBytes());
            int defaultContext = Math.min(loadedModel.architecture().maxSeqLen(), 4096);
            if (defaultContext <= 0) {
                defaultContext = 4096;
            }
            int configuredContext = cfg.hybridContextTokens() > 0
                    ? cfg.hybridContextTokens() : defaultContext;
            int context = parseIntProperty("enr.hybrid.context", configuredContext);
            int configuredBatch = cfg.hybridBatchSize() > 0 ? cfg.hybridBatchSize() : 1;
            int batch = parseIntProperty("enr.hybrid.batch", configuredBatch);
            long reserve = parseLongProperty("enr.hybrid.gpuReserveBytes",
                    cfg.gpuReserveBytes() > 0 ? cfg.gpuReserveBytes() : (512L << 20));
            long configExpertCache = cfg.expertCacheBytes() >= 0 ? cfg.expertCacheBytes() : (4L << 30);
            long expertCache = parseLongProperty("enr.hybrid.expertCacheBytes", configExpertCache);
            String configKv = cfg.kvPlacement() == null || cfg.kvPlacement().isBlank()
                    ? "auto" : cfg.kvPlacement();
            ModelMemoryPlanner.KvPlacementPolicy kvPolicy =
                    parseKvPlacementPolicy(System.getProperty("enr.hybrid.kvPlacement", configKv));
            memoryPlan = ModelMemoryPlanner.plan(loadedModel, context, batch, freeGpu, hostAvail,
                    reserve, expertCache, policy, kvPolicy);
            if (!memoryPlan.feasible()) {
                cuda.ifPresent(b -> {
                    try { b.close(); } catch (RuntimeException ignored) {}
                });
                try { loadedModel.releaseHostCaches(); } catch (RuntimeException ignored) {}
                throw new IllegalStateException("Model '" + resolvedId
                        + "' cannot be loaded under hybrid placement: " + memoryPlan.error());
            }
            if (Thread.currentThread().isInterrupted()) {
                cuda.ifPresent(b -> {
                    try { b.close(); } catch (RuntimeException ignored) {}
                });
                try { loadedModel.releaseHostCaches(); } catch (RuntimeException ignored) {}
                throw new java.util.concurrent.CancellationException(
                        "Model load cancelled before backend creation: " + resolvedId);
            }
            ComputeBackend gpu = policy == ModelMemoryPlanner.PlacementPolicy.CPU_FIRST
                    ? null : cuda.orElse(null);
            if (gpu == null && policy != ModelMemoryPlanner.PlacementPolicy.CPU_FIRST
                    && (memoryPlan.gpuWeightBytes() > 0 || memoryPlan.expertCacheBytes() > 0
                        || memoryPlan.kvGpuBytes() > 0)) {
                throw new IllegalStateException("Hybrid placement for '" + resolvedId
                        + "' requires CUDA execution but the CUDA backend is unavailable");
            }
            ComputeBackend cpu = Backends.cpu().orElseThrow(
                    () -> new IllegalStateException("CPU backend unavailable"));
            placement = HybridPlacementContext.fromPlan(memoryPlan);
            backend = new HybridComputeBackend(gpu, cpu, placement);
            if (memoryPlan.kvGpuBytes() > 0
                    && !(backend instanceof DeviceKvBackend dkv && dkv.deviceKvAvailable())) {
                throw new IllegalStateException("Hybrid placement for '" + resolvedId
                        + "' requires device KV execution but the CUDA device KV backend is unavailable");
            }
            final ModelMemoryPlanner.Plan planForLog = memoryPlan;
            LOG.info(() -> "Hybrid plan for " + resolvedId + ": " + planForLog.executionClass()
                    + " policy=" + planForLog.policy()
                    + " gpuWeights=" + planForLog.gpuWeightBytes() + " hostWeights="
                    + planForLog.hostWeightBytes() + " expertCache=" + planForLog.expertCacheBytes()
                    + " kv=" + planForLog.kvBytes() + " kvPlacement=" + planForLog.kvPlacement()
                    + " kvGpu=" + planForLog.kvGpuBytes() + " kvHost=" + planForLog.kvHostBytes()
                    + " kvGpuLayers=" + planForLog.kvGpuLayers()
                    + " workspace=" + planForLog.workspaceBytes());
        } else {
            backend = selectBackend(preference);
        }

        final HybridPlacementContext boundPlacement = placement;
        ModelInstance instance = new ModelInstance(resolvedId, absolute, loadedModel, backend,
                boundPlacement == null ? null : weights -> weights.bindPlacement(boundPlacement));
        instance.memoryPlan(memoryPlan);
        instance.loadDurationMs((System.nanoTime() - loadStart) / 1_000_000L);
        ModelInstance raced = instances.putIfAbsent(resolvedId, instance);
        if (raced != null) {
            // Another caller won the registration race; release the duplicate
            // instance's CUDA modules/weights instead of leaking them.
            try { instance.close(); } catch (RuntimeException ignored) {}
            return raced;
        }
        pathToId.put(canonicalPath, resolvedId);
        LOG.info(() -> "Loaded model " + resolvedId + " from " + absolute + " on backend " + backend.name()
                + " (" + loadedModel.totalParameters() + " params, " + (loadedModel.weightBytes() >> 20) + " MB)");
        return instance;
    }

    /**
     * Actual free device memory. The CUDA backend only reports free memory once
     * its context is initialized, so a tiny probe allocation initializes it when
     * the first query returns zero (prevents a silent first-load CPU-only plan).
     */
    private static long availableGpuBytes(ComputeBackend gpu) {
        if (gpu == null) {
            return 0L;
        }
        DeviceInfo info = gpu.deviceInfo();
        long free = info.freeMemoryBytes();
        if (free <= 0 && gpu instanceof ai.enr.compute.cuda.CudaBackend cuda) {
            try {
                long probe = cuda.allocateDevice(16L);
                cuda.freeDevicePtr(probe, 16L);
                free = cuda.deviceInfo().freeMemoryBytes();
            } catch (RuntimeException ignored) {
                // fall through to total-memory fallback
            }
        }
        if (free <= 0) {
            free = Math.max(0L, gpu.deviceInfo().totalMemoryBytes());
        }
        return free;
    }

    private static ModelMemoryPlanner.KvPlacementPolicy parseKvPlacementPolicy(String value) {
        if (value == null || value.isBlank()) {
            return ModelMemoryPlanner.KvPlacementPolicy.AUTO;
        }
        return switch (value.trim().toLowerCase(java.util.Locale.ROOT)) {
            case "host", "cpu", "host_resident" -> ModelMemoryPlanner.KvPlacementPolicy.HOST;
            case "gpu", "device", "gpu_resident" -> ModelMemoryPlanner.KvPlacementPolicy.GPU;
            case "hybrid" -> ModelMemoryPlanner.KvPlacementPolicy.HYBRID;
            case "auto" -> ModelMemoryPlanner.KvPlacementPolicy.AUTO;
            default -> throw new IllegalArgumentException(
                    "Invalid enr.hybrid.kvPlacement value '" + value
                            + "' (expected auto|host|gpu|hybrid)");
        };
    }

    private static int parseIntProperty(String key, int defaultValue) {
        try {
            String v = System.getProperty(key);
            return v == null || v.isBlank() ? defaultValue : Integer.parseInt(v.trim());
        } catch (RuntimeException e) {
            return defaultValue;
        }
    }

    private static long parseLongProperty(String key, long defaultValue) {
        try {
            String v = System.getProperty(key);
            return v == null || v.isBlank() ? defaultValue : Long.parseLong(v.trim());
        } catch (RuntimeException e) {
            return defaultValue;
        }
    }

    public ComputeBackend selectBackend(String preferred) {
        String preference = preferred != null ? preferred : config.preferredBackend();
        if ("cuda".equalsIgnoreCase(preference)) {
            var cuda = Backends.cuda();
            if (cuda.isPresent()) {
                return cuda.get();
            }
            if (!config.allowCudaFallback()) {
                throw new IllegalStateException("CUDA backend requested but unavailable");
            }
            LOG.warning("CUDA backend unavailable, falling back to CPU");
        }
        return Backends.cpu().orElseGet(() -> {
            for (ComputeBackend backend : Backends.discover()) {
                return backend;
            }
            throw new IllegalStateException("No compute backend available");
        });
    }

    public void unload(String id, boolean force) {
        ModelInstance instance = instances.get(id);
        if (instance == null) {
            throw new IllegalArgumentException("Model not loaded: " + id);
        }
        if (instance.activeSessions() > 0 && !force) {
            throw new IllegalStateException("Model " + id + " has " + instance.activeSessions()
                    + " active session(s); cannot unload without force");
        }
        instance.state(ModelInstance.State.UNLOADING);
        instances.remove(id);
        pathToId.entrySet().removeIf(e -> id.equals(e.getValue()));
        // If generations are still in flight (forced unload), wait for them to drain.
        // If a long prefill/tokenization is still active after the grace period, the
        // close is deferred to ModelInstance.endGeneration() instead of destroying
        // the CUDA context underneath live kernels.
        if (instance.activeGenerations() > 0) {
            instance.drainGenerations(30_000);
        }
        try {
            instance.close();
        } catch (RuntimeException e) {
            LOG.warning(() -> "Releasing resources of model " + id + " failed: "
                    + e.getMessage());
        }
        LOG.info(() -> "Unloaded model " + id
                + (instance.isClosed() ? " (compute backend released)" : " (backend close deferred to active generation)"));
    }

    public ModelInstance require(String id) {
        ModelInstance instance = instances.get(id);
        if (instance == null) {
            throw new IllegalArgumentException("Model not loaded: " + id);
        }
        return instance;
    }

    /**
     * Resolves a model id (file name without extension, as used by the family
     * {@code /enr/v1} surface) to a model file in the configured model
     * directories. Returns {@code null} when no matching file exists.
     */
    public Path resolveModelPath(String id) throws IOException {
        for (Path candidate : discoverModelFiles()) {
            if (id.equalsIgnoreCase(modelIdFromPath(candidate))) {
                return candidate;
            }
        }
        return null;
    }

    public ModelInstance get(String id) {
        return instances.get(id);
    }

    public List<ModelInstance> list() {
        return instances.values().stream()
                .sorted(Comparator.comparing(ModelInstance::id))
                .toList();
    }

    public Map<String, ModelInstance> instances() {
        return new LinkedHashMap<>(instances);
    }

    /**
     * Evicts idle models until at most {@code maxResident} remain or until
     * free weight bytes reaches {@code targetFreeBytes}. Only idle models
     * (no active sessions) are candidates.
     */
    public List<String> evictIdle(int maxResident, long targetFreeBytes) {
        List<String> evicted = new ArrayList<>();
        List<ModelInstance> candidates = list().stream()
                .filter(m -> m.activeSessions() == 0)
                .sorted(Comparator.comparingLong(ModelInstance::loadedAt).reversed())
                .toList();
        long totalBytes = totalWeightBytes();
        for (ModelInstance candidate : candidates) {
            if (instances.size() - evicted.size() <= maxResident && totalBytes <= targetFreeBytes) {
                break;
            }
            unload(candidate.id(), false);
            totalBytes -= candidate.totalWeightBytes();
            evicted.add(candidate.id());
        }
        return evicted;
    }

    public long totalWeightBytes() {
        long total = 0;
        for (ModelInstance instance : instances.values()) {
            total += instance.totalWeightBytes();
        }
        return total;
    }

    public long totalLoadedWeightBytes() {
        long total = 0;
        for (ModelInstance instance : instances.values()) {
            total += instance.weightBytesLoaded();
        }
        return total;
    }

    public void shutdown() {
        for (ModelInstance instance : instances.values()) {
            try {
                instance.close();
            } catch (RuntimeException ignored) {
                // best effort shutdown
            }
            try {
                instance.awaitClosed(30_000);
            } catch (RuntimeException ignored) {
                // best effort shutdown
            }
        }
        boolean allClosed = true;
        for (ModelInstance instance : instances.values()) {
            if (!instance.isClosed()) {
                allClosed = false;
                LOG.warning(() -> "Model " + instance.id()
                        + " still has active generations during shutdown; shared CUDA context will be retained");
            }
        }
        instances.clear();
        pathToId.clear();
        // Release the runtime-owned CUDA context only at full shutdown, after every
        // model instance has released its weights and sessions. Never destroy the
        // context underneath an in-flight generation.
        if (allClosed) {
            ai.enr.compute.cuda.CudaBackend.destroySharedContext();
        }
    }

    private static String modelIdFromPath(Path path) {
        String fileName = path.getFileName().toString();
        int dot = fileName.lastIndexOf('.');
        return dot > 0 ? fileName.substring(0, dot) : fileName;
    }

    /** Canonical filesystem identity of a model file (symlink-resolved). */
    private static String canonicalPathOf(Path path) {
        try {
            return path.toRealPath().toString();
        } catch (IOException e) {
            return path.toAbsolutePath().normalize().toString();
        }
    }
}
