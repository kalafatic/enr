package ai.enr.manager.models.enr;

import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.download.ArtifactManifest;
import ai.enr.manager.download.ModelAcquisitionRequest;
import ai.enr.manager.download.ModelArtifactResolver;
import ai.enr.manager.download.ShardedModelDownloader;
import ai.enr.manager.models.DownloadLayer;
import ai.enr.manager.models.DownloadProgress;
import ai.enr.manager.models.DownloadState;
import ai.enr.manager.models.ModelDescriptor;
import ai.enr.manager.models.ModelProvider;
import ai.enr.manager.models.ModelProviderConfig;
import ai.enr.manager.models.ModelProviderContext;
import ai.enr.manager.models.ProviderCapability;
import ai.enr.manager.store.ModelManifest;
import ai.enr.manager.store.ModelStore;

import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * ENR native model provider. Acquisition is handled exclusively by ENR's own
 * resolver, {@link ShardedModelDownloader}, {@link ai.enr.manager.download.DownloadManager}
 * and {@link ModelStore} into the configured ENR workspace models root. It never
 * calls Ollama APIs, never writes Ollama storage and never registers models in
 * Ollama. Ollama inventory is served only by {@code OllamaModelProvider}.
 */
public final class EnrModelProvider implements ModelProvider {

    public static final String PROVIDER_TYPE = "enr";
    public static final String DISPLAY_NAME = "ENR Native";

    private static final Set<ProviderCapability> CAPABILITIES = Set.of(
            ProviderCapability.MODEL_PULL,
            ProviderCapability.MODEL_LIST,
            ProviderCapability.MODEL_REMOVE,
            ProviderCapability.DOWNLOAD_PROGRESS,
            ProviderCapability.MODEL_METADATA,
            ProviderCapability.MODEL_DISCOVERY);

    private final String id;
    private final ModelProviderContext context;
    private final Map<String, String> activeAcquisitions = new ConcurrentHashMap<>();

    public EnrModelProvider(ModelProviderConfig config) {
        this(config == null ? PROVIDER_TYPE : config.providerId(), null);
    }

    public EnrModelProvider(ModelProviderConfig config, ModelProviderContext context) {
        this(config == null || config.providerId() == null || config.providerId().isBlank()
                ? PROVIDER_TYPE : config.providerId(), context);
    }

    public EnrModelProvider(String id, ModelProviderContext context) {
        this.id = id == null || id.isBlank() ? PROVIDER_TYPE : id;
        this.context = context;
    }

    public ModelProviderContext context() {
        return context;
    }

    private ModelProviderContext requireContext() throws IOException {
        if (context == null || context.store() == null || context.resolver() == null
                || context.acquisition() == null) {
            throw new IOException("ENR native provider is not attached to an ENR runtime context");
        }
        return context;
    }

    @Override
    public String id() {
        return id;
    }

    @Override
    public String displayName() {
        return DISPLAY_NAME;
    }

    @Override
    public Set<ProviderCapability> capabilities() {
        return CAPABILITIES;
    }

    @Override
    public boolean ping() {
        return context != null;
    }

    @Override
    public List<ModelDescriptor> listInstalled() throws Exception {
        ModelProviderContext ctx = requireContext();
        List<ModelDescriptor> out = new ArrayList<>();
        for (ModelStore.StoredModel stored : ctx.store().managedModels()) {
            out.add(descriptorOf(stored));
        }
        return out;
    }

    private ModelDescriptor descriptorOf(ModelStore.StoredModel stored) {
        ModelManifest m = stored.manifest();
        Map<String, String> details = new LinkedHashMap<>();
        details.put("directory", m.directory() == null ? "" : m.directory().toString());
        details.put("file_name", m.fileName());
        details.put("format", m.format());
        details.put("source", m.source() == null ? "" : m.source());
        details.put("owner", m.owner() == null ? "" : m.owner());
        details.put("verified", String.valueOf(m.verified()));
        JsonObject meta = m.metadata();
        if (meta != null) {
            details.put("architecture", meta.getString("architecture", ""));
            details.put("quantization", meta.getString("file_type", ""));
            details.put("shard_count", String.valueOf(meta.getInt("shard_count", 1)));
            details.put("parameters", String.valueOf(meta.getLong("parameter_count", 0)));
            details.put("context_length", String.valueOf(meta.getLong("context_length", 0)));
        }
        return new ModelDescriptor(id, m.id(), m.id(), m.digest(), m.sizeBytes(),
                m.updatedAt() > 0 ? m.updatedAt() : m.installedAt(), stored.artifactPresent(),
                details);
    }

    @Override
    public List<ModelDescriptor> listAvailable() {
        // ENR native has no global catalog list; repositories are resolved on demand
        // through the discovery API / ModelArtifactResolver.
        return List.of();
    }

    @Override
    public ModelDescriptor describe(String modelId) throws Exception {
        ModelProviderContext ctx = requireContext();
        ModelStore.StoredModel stored = ctx.store().findManaged(modelId);
        if (stored == null) {
            throw new IllegalArgumentException("ENR native model not installed: " + modelId);
        }
        return descriptorOf(stored);
    }

    @Override
    public void remove(String modelId) throws Exception {
        ModelProviderContext ctx = requireContext();
        ModelStore.StoredModel stored = ctx.store().findManaged(modelId);
        if (stored == null) {
            throw new IllegalArgumentException("ENR native model not installed: " + modelId);
        }
        if (ctx.unloader() != null) {
            ctx.unloader().accept(modelId);
        }
        ctx.store().remove(modelId, false);
    }

    @Override
    public void pull(String modelId, BooleanSupplier cancellationRequested,
                     Consumer<DownloadProgress> progress) throws Exception {
        JsonObject request = new JsonObject();
        request.put("uri", modelId);
        request.put("targetProvider", "enr");
        pull(request, cancellationRequested, progress);
    }

    @Override
    public void pull(JsonObject request, BooleanSupplier cancellationRequested,
                     Consumer<DownloadProgress> progress) throws Exception {
        ModelProviderContext ctx = requireContext();
        ModelAcquisitionRequest acquisition = ModelAcquisitionRequest.fromJson(request);
        if (!acquisition.targetEnr()) {
            throw new IOException("ENR native provider cannot accept targetProvider '"
                    + acquisition.targetProvider() + "'");
        }
        if (ModelAcquisitionRequest.SOURCE_OLLAMA.equals(acquisition.source())) {
            throw new IOException("Ollama models must be pulled through the Ollama provider or "
                    + "imported through the explicit Ollama import workflow; ENR native acquisition "
                    + "does not pull from Ollama");
        }
        String modelKey = firstNonBlank(request.getString("model", ""),
                request.getString("uri", acquisition.uri()),
                acquisition.destinationId());
        initialProgress(acquisition, progress);
        ArtifactManifest manifest = ctx.resolver().resolve(acquisition);
        String shardedJobId = ctx.acquisition().start(manifest);
        activeAcquisitions.put(modelKey, shardedJobId);
        activeAcquisitions.put(manifest.destinationId(), shardedJobId);
        try {
            while (true) {
                if (cancellationRequested != null && cancellationRequested.getAsBoolean()) {
                    ctx.acquisition().cancel(shardedJobId);
                    progress.accept(new DownloadProgress(DownloadState.CANCEL_REQUESTED, -1, 0,
                            "cancelled by user", List.of(), details(ctx, manifest, null)));
                    return;
                }
                ShardedModelDownloader.Snapshot snap = ctx.acquisition().get(shardedJobId)
                        .orElseThrow(() -> new IOException("Acquisition job disappeared: " + shardedJobId));
                if (snap.status().equals("DOWNLOADING") || snap.status().equals("REGISTERING")) {
                    progress.accept(toProgress(ctx, manifest, snap, null));
                    Thread.sleep(100);
                    continue;
                }
                if (snap.status().equals("REGISTERED")) {
                    JsonObject details = details(ctx, manifest, snap);
                    progress.accept(new DownloadProgress(DownloadState.COMPLETED,
                            snap.totalBytes() > 0 ? snap.totalBytes() : snap.downloadedBytes(),
                            snap.totalBytes() > 0 ? snap.totalBytes() : snap.downloadedBytes(),
                            "", layers(snap), details));
                    return;
                }
                if (snap.status().equals("CANCELLED")) {
                    progress.accept(new DownloadProgress(DownloadState.CANCELLED, snap.totalBytes(),
                            snap.downloadedBytes(), "cancelled by user", layers(snap),
                            details(ctx, manifest, snap)));
                    return;
                }
                JsonObject details = details(ctx, manifest, snap);
                progress.accept(new DownloadProgress(DownloadState.FAILED, snap.totalBytes(),
                        snap.downloadedBytes(), snap.error() == null || snap.error().isBlank()
                        ? "ENR acquisition failed" : snap.error(), layers(snap), details));
                return;
            }
        } finally {
            activeAcquisitions.remove(modelKey);
            activeAcquisitions.remove(manifest.destinationId());
        }
    }

    private void initialProgress(ModelAcquisitionRequest req, Consumer<DownloadProgress> progress) {
        JsonObject details = new JsonObject();
        details.put("source", req.source());
        details.put("uri", req.uri());
        details.put("destination_id", req.destinationId());
        details.put("quantization", req.quantization());
        details.put("format", req.format());
        details.put("revision", req.revision());
        details.put("target_provider", "enr");
        details.put("registration_status", "RESOLVING");
        if (progress != null) {
            progress.accept(new DownloadProgress(DownloadState.CONNECTING, -1, 0, "", List.of(),
                    details));
        }
    }

    private DownloadProgress toProgress(ModelProviderContext ctx, ArtifactManifest manifest,
                                        ShardedModelDownloader.Snapshot snap, String error) {
        DownloadState state = switch (snap.status()) {
            case "REGISTERING" -> DownloadState.VERIFYING;
            case "REGISTERED" -> DownloadState.COMPLETED;
            case "FAILED" -> DownloadState.FAILED;
            case "CANCELLED" -> DownloadState.CANCELLED;
            default -> DownloadState.DOWNLOADING;
        };
        return new DownloadProgress(state, snap.totalBytes(), snap.downloadedBytes(),
                error == null ? "" : error, layers(snap), details(ctx, manifest, snap));
    }

    private List<DownloadLayer> layers(ShardedModelDownloader.Snapshot snap) {
        List<DownloadLayer> out = new ArrayList<>();
        if (snap.manifest() == null) {
            return out;
        }
        for (ArtifactManifest.ArtifactFile f : snap.manifest().files()) {
            String status = snap.shardStatus().getOrDefault(f.fileName(), "PENDING");
            long completed = "VERIFIED".equals(status) ? Math.max(0L, f.sizeBytes()) : 0L;
            out.add(new DownloadLayer(f.digest(), f.sizeBytes(), completed, status, f.fileName()));
        }
        return out;
    }

    private JsonObject details(ModelProviderContext ctx, ArtifactManifest manifest,
                               ShardedModelDownloader.Snapshot snap) {
        JsonObject d = new JsonObject();
        d.put("source", manifest.source());
        d.put("source_id", manifest.sourceId());
        d.put("revision", manifest.revision());
        d.put("format", manifest.format());
        d.put("quantization", manifest.quantization());
        d.put("destination_id", manifest.destinationId());
        d.put("destination_directory", ctx.config().modelsDir().resolve(manifest.destinationId())
                .toAbsolutePath().normalize().toString());
        d.put("target_provider", "enr");
        d.put("target_workspace", ctx.config().modelsDir().toAbsolutePath().normalize()
                .getParent() == null ? ctx.config().modelsDir().toString()
                : ctx.config().modelsDir().toAbsolutePath().normalize().getParent().toString());
        d.put("models_root", ctx.config().modelsDir().toAbsolutePath().normalize().toString());
        d.put("lifecycle_status", lifecycleStatus(snap));
        d.put("total_files", manifest.files().size());
        d.put("file_count", manifest.files().size());
        d.put("total_bytes", manifest.totalBytes());
        JsonArray files = new JsonArray();
        int completedFiles = 0;
        for (ArtifactManifest.ArtifactFile f : manifest.files()) {
            String status = snap == null ? "PENDING"
                    : snap.shardStatus().getOrDefault(f.fileName(), "PENDING");
            if ("VERIFIED".equals(status)) {
                completedFiles++;
            }
            JsonObject fo = new JsonObject();
            fo.put("file_name", f.fileName());
            fo.put("digest", f.digest());
            fo.put("size_bytes", f.sizeBytes());
            fo.put("shard_index", f.shardIndex());
            fo.put("shard_count", f.shardCount());
            fo.put("status", status);
            files.add(fo);
        }
        d.put("completed_files", snap == null ? 0 : snap.completedFiles());
        d.put("files", files);
        if (snap != null) {
            d.put("current_file", snap.currentFile() == null ? "" : snap.currentFile());
            d.put("total_bytes", snap.totalBytes());
            d.put("downloaded_bytes", snap.downloadedBytes());
            d.put("speed_bytes_per_second", snap.speedBytesPerSecond());
            d.put("eta_seconds", snap.etaSeconds());
            d.put("verification_status", snap.status().equals("REGISTERED") ? "VERIFIED"
                    : snap.status().equals("REGISTERING") ? "VERIFYING" : "PENDING");
            d.put("registration_status", snap.status().equals("REGISTERED") ? "REGISTERED"
                    : snap.status().equals("REGISTERING") ? "REGISTERING"
                    : snap.status().equals("FAILED") ? "FAILED" : "PENDING");
            d.put("lifecycle_status", lifecycleStatus(snap));
            d.put("architecture", snap.architecture() == null ? "" : snap.architecture());
            d.put("adapter_id", snap.adapterId() == null ? "" : snap.adapterId());
            d.put("native_ready", snap.nativeReady());
            d.put("inference_ready", snap.nativeReady());
            d.put("native_readiness_reason", snap.nativeReadinessReason() == null ? ""
                    : snap.nativeReadinessReason());
            d.put("registered_id", snap.registeredId() == null ? "" : snap.registeredId());
            JsonArray warnings = new JsonArray();
            for (String w : snap.warnings()) {
                warnings.add(w);
            }
            d.put("warnings", warnings);
        } else {
            d.put("completed_files", 0);
            d.put("verification_status", "PENDING");
            d.put("registration_status", "PENDING");
            d.put("lifecycle_status", "DOWNLOAD_PENDING");
        }
        return d;
    }

    private static String lifecycleStatus(ShardedModelDownloader.Snapshot snap) {
        if (snap == null) {
            return "DOWNLOAD_PENDING";
        }
        return switch (snap.status()) {
            case "DISCOVERING" -> "DISCOVERED";
            case "DOWNLOADING" -> "DOWNLOADING";
            case "REGISTERING" -> "INSTALLING";
            case "REGISTERED" -> "INSTALLED";
            case "CANCELLED" -> "CANCELLED";
            case "FAILED" -> "INCOMPLETE";
            default -> snap.status();
        };
    }

    @Override
    public boolean discardIncomplete(JsonObject request, JsonObject details) {
        if (context == null || context.acquisition() == null) {
            return false;
        }
        JsonObject d = details == null ? new JsonObject() : details;
        JsonObject req = request == null ? new JsonObject() : request;
        String destination = firstNonBlank(d.getString("destination_id", ""),
                req.getString("name", ""), req.getString("targetDirectory", ""));
        if (destination.isBlank() || destination.contains("/")) {
            try {
                destination = ModelAcquisitionRequest.fromJson(req).destinationId();
            } catch (RuntimeException ignored) {
                // fall back to the stored value below
            }
        }
        if (destination.isBlank()) {
            return false;
        }
        String source = firstNonBlank(d.getString("source", ""), req.getString("source", ""));
        String sourceId = firstNonBlank(d.getString("source_id", ""), req.getString("uri", ""));
        String revision = firstNonBlank(d.getString("revision", ""), req.getString("revision", ""),
                "main");
        return context.acquisition().discardIncomplete(destination, source, sourceId, revision);
    }

    @Override
    public void cancel(String modelId) {
        if (modelId == null) {
            return;
        }
        String shardedJobId = activeAcquisitions.get(modelId);
        if (shardedJobId != null && context != null && context.acquisition() != null) {
            context.acquisition().cancel(shardedJobId);
        }
    }

    private static String firstNonBlank(String... values) {
        for (String v : values) {
            if (v != null && !v.isBlank()) {
                return v;
            }
        }
        return "";
    }
}
