package ai.enr.manager.download;

import ai.enr.core.io.Hashing;
import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.core.json.JsonValue;
import ai.enr.inference.arch.ArchitectureAdapter;
import ai.enr.inference.arch.ArchitectureRegistry;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.gguf.GgufReader;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.catalog.Catalogs;
import ai.enr.manager.logs.LogBuffer;
import ai.enr.manager.store.ModelManifest;
import ai.enr.manager.store.ModelStore;
import ai.enr.manager.store.NativeReadiness;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Model artifact acquisition orchestrator. Resolves complete artifact manifests
 * (single-file, sharded GGUF, direct URL or local source through
 * {@link ModelArtifactResolver}) and transfers every required file through the
 * shared {@link DownloadManager} (HTTP Range resume, SHA-256 verification,
 * cancellation, bounded retry). Verified files are imported into the
 * {@link ModelStore} only after every required file is present, verification
 * succeeds and the logical model validates through the split-aware
 * {@link GgufReader}. Shards are never concatenated; verified shards remain in
 * staging on partial failure so a retry resumes/reuses them.
 */
public final class ShardedModelDownloader implements AutoCloseable {

    public enum Status {
        DISCOVERING, DOWNLOADING, REGISTERING, REGISTERED, FAILED, CANCELLED
    }

    /** One shard/file of a download retained for existing API compatibility. */
    public record Shard(String fileName, String url, String digest, long sizeBytes) {
        JsonObject toJson() {
            JsonObject o = new JsonObject();
            o.put("file_name", fileName);
            o.put("url", url);
            o.put("digest", digest == null ? "" : digest);
            o.put("size_bytes", sizeBytes);
            return o;
        }
    }

    /** Immutable snapshot of one acquisition/download job. */
    public record Snapshot(
            String jobId, String repo, String quant, String requestedId,
            String status, List<Shard> shards, Map<String, String> shardStatus,
            long totalBytes, long downloadedBytes, int completedShards,
            String error, String registeredId,
            ArtifactManifest manifest, String source, String revision, String format,
            String architecture, String adapterId, boolean nativeReady,
            String nativeReadinessReason, String currentFile, int totalFiles,
            int completedFiles, long startedAt, long updatedAt,
            double speedBytesPerSecond, long etaSeconds, List<String> warnings) {
    }

    public interface Listener {
        void onChanged(Snapshot snapshot);

        default void onTerminal(Snapshot snapshot) {
        }
    }

    private static final Pattern SHARD_SUFFIX =
            Pattern.compile("-([0-9]{5})-of-([0-9]{5})\\.gguf$", Pattern.CASE_INSENSITIVE);

    private final EnrConfig config;
    private final Catalogs catalogs;
    private final DownloadManager downloads;
    private final ModelStore store;
    private final LogBuffer log;
    private final ArchitectureRegistry architectureRegistry;
    private final Path persistenceFile;
    private final Map<String, JobState> jobs = new ConcurrentHashMap<>();
    private final Map<String, String> activeByKey = new ConcurrentHashMap<>();
    private final Map<String, JobState> downloadOwner = new ConcurrentHashMap<>();
    private final Map<String, String> downloadFile = new ConcurrentHashMap<>();
    private final List<Listener> listeners = new ArrayList<>();
    private final ExecutorService localExecutor = Executors.newVirtualThreadPerTaskExecutor();

    private static final class JobState {
        final String jobId;
        volatile ArtifactManifest manifest;
        volatile String repo;
        volatile String quant;
        volatile String requestedId;
        volatile Status status = Status.DISCOVERING;
        volatile List<Shard> shards = List.of();
        final Map<String, String> shardStatus = new ConcurrentHashMap<>();
        final Map<String, Long> fileBytes = new ConcurrentHashMap<>();
        final Map<String, String> actualDigests = new ConcurrentHashMap<>();
        final Map<String, String> shardJobs = new ConcurrentHashMap<>();
        final Set<String> startedLocal = ConcurrentHashMap.newKeySet();
        volatile long totalBytes;
        volatile long downloadedBytes;
        volatile int completedShards;
        volatile String error;
        volatile String registeredId;
        volatile String architecture = "";
        volatile String adapterId = "";
        volatile boolean nativeReady;
        volatile String nativeReason = "";
        volatile String currentFile = "";
        volatile long startedAt;
        volatile long updatedAt;
        volatile List<String> warnings = List.of();

        JobState(String jobId, ArtifactManifest manifest) {
            this.jobId = jobId;
            this.manifest = manifest;
            this.repo = manifest.sourceId();
            this.quant = manifest.quantization();
            this.requestedId = manifest.destinationId();
            this.totalBytes = manifest.totalBytes();
            this.startedAt = System.currentTimeMillis();
            this.updatedAt = this.startedAt;
            this.warnings = manifest.warnings();
            List<Shard> mapped = new ArrayList<>();
            for (ArtifactManifest.ArtifactFile f : manifest.files()) {
                mapped.add(new Shard(f.fileName(), f.url(), f.digest(), f.sizeBytes()));
                shardStatus.put(f.fileName(), "PENDING");
            }
            this.shards = List.copyOf(mapped);
        }
    }

    public ShardedModelDownloader(EnrConfig config, Catalogs catalogs, DownloadManager downloads,
                                  ModelStore store, LogBuffer log) {
        this(config, catalogs, downloads, store, log, ArchitectureRegistry.withBuiltins());
    }

    /** Test seam allowing an explicit adapter registry (production uses built-ins). */
    ShardedModelDownloader(EnrConfig config, Catalogs catalogs, DownloadManager downloads,
                           ModelStore store, LogBuffer log, ArchitectureRegistry registry) {
        this.config = config;
        this.catalogs = catalogs;
        this.downloads = downloads;
        this.store = store;
        this.log = log;
        this.architectureRegistry = registry == null
                ? ArchitectureRegistry.withBuiltins() : registry;
        this.persistenceFile = config.dataDir().resolve("sharded-downloads.json");
        downloads.addListener(new DownloadManager.Listener() {
            @Override
            public void onChanged(DownloadManager.Job job) {
                if (job.status() == DownloadManager.Status.COMPLETED
                        || job.status() == DownloadManager.Status.FAILED
                        || job.status() == DownloadManager.Status.CANCELLED) {
                    completeShard(job);
                } else {
                    updateProgress(job);
                }
            }

            @Override
            public void onCompleted(DownloadManager.Job job) {
                completeShard(job);
            }
        });
        recover();
    }

    public synchronized void addListener(Listener listener) {
        if (listener != null) {
            listeners.add(listener);
        }
    }

    // ------------------------------------------------------------ public API

    /**
     * Backward-compatible Hugging Face sharded download entry point. Resolves
     * the quantization into a manifest and delegates to
     * {@link #start(ArtifactManifest)}.
     */
    public String start(String repo, String quant, String requestedId) throws IOException {
        Optional<Catalogs.ResolvedShardedDownload> resolved =
                catalogs.resolveHuggingFaceSharded(repo, quant, "main");
        if (resolved.isEmpty()) {
            throw new IOException("Quantization '" + quant + "' not found in repo '" + repo + "'");
        }
        Catalogs.ResolvedShardedDownload d = resolved.get();
        String id = requestedId == null || requestedId.isBlank()
                ? ModelStore.sanitizeId(repo.substring(repo.lastIndexOf('/') + 1)
                        + (quant == null || quant.isBlank() ? "" : "-" + quant))
                : ModelStore.sanitizeId(requestedId);
        List<ArtifactManifest.ArtifactFile> files = new ArrayList<>(d.shardCount());
        long total = 0;
        for (int i = 0; i < d.shards().size(); i++) {
            Catalogs.ResolvedDownload rd = d.shards().get(i);
            String name = fileNameOf(rd.url());
            int shardIndex = 1;
            int shardCount = d.shardCount();
            Matcher m = SHARD_SUFFIX.matcher(name);
            if (m.find()) {
                shardIndex = Integer.parseInt(m.group(1));
            }
            files.add(new ArtifactManifest.ArtifactFile(name, "", rd.url(), rd.digest(),
                    rd.sizeBytes(), i + 1, shardIndex, shardCount));
            total += Math.max(0L, rd.sizeBytes());
        }
        Map<String, String> meta = new LinkedHashMap<>();
        meta.put("repo", repo);
        meta.put("revision", "main");
        meta.put("selected_quantization", d.quant());
        meta.put("file_count", String.valueOf(files.size()));
        ArtifactManifest manifest = new ArtifactManifest(
                id, ModelAcquisitionRequest.SOURCE_HUGGINGFACE, repo, "main", "", "gguf",
                d.quant(), total, files, id, "", List.of("huggingface:" + repo + "@main"),
                List.of(), meta);
        return start(manifest);
    }

    /**
     * Starts acquisition of a complete resolved artifact manifest. Duplicate
     * active jobs for the same source/destination return the existing job id.
     */
    public String start(ArtifactManifest manifest) throws IOException {
        validateManifest(manifest);
        String key = activeKey(manifest);
        String existing = activeByKey.get(key);
        if (existing != null) {
            JobState current = jobs.get(existing);
            if (current != null && current.status != Status.FAILED && current.status != Status.CANCELLED
                    && current.status != Status.REGISTERED) {
                return existing;
            }
            activeByKey.remove(key, existing);
        }
        String destination = manifest.destinationId();
        Path modelsRoot = config.modelsDir().toAbsolutePath().normalize();
        Path targetDir = modelsRoot.resolve(destination).normalize();
        if (!targetDir.startsWith(modelsRoot) || targetDir.equals(modelsRoot)) {
            throw new IllegalArgumentException("Invalid model destination: " + destination);
        }
        boolean replace = ModelAcquisitionRequest.OVERWRITE_REPLACE.equals(
                manifest.metadata().getOrDefault("overwrite_policy",
                        ModelAcquisitionRequest.OVERWRITE_FAIL));
        ModelStore.StoredModel existingModel = store.findManaged(destination);
        boolean targetHasManifest = Files.exists(targetDir.resolve("manifest.json"));
        if ((existingModel != null || targetHasManifest) && !replace) {
            throw new IllegalStateException("Model already installed: " + destination
                    + " (use overwritePolicy='replace' or remove it explicitly)");
        }
        if (Files.isDirectory(targetDir)) {
            boolean nonEmpty;
            try (var stream = Files.list(targetDir)) {
                nonEmpty = stream.findAny().isPresent();
            }
            if (nonEmpty && !replace) {
                throw new IllegalStateException("Model directory is not empty: " + targetDir);
            }
            if (nonEmpty && existingModel == null && !targetHasManifest) {
                throw new IllegalStateException("Model directory is not ENR-managed; refusing overwrite: "
                        + targetDir);
            }
        }
        validateDiskSpace(manifest);
        String jobId = UUID.randomUUID().toString();
        JobState state = new JobState(jobId, manifest);
        jobs.put(jobId, state);
        activeByKey.put(key, jobId);
        if (ModelAcquisitionRequest.RESUME_RESTART.equals(
                manifest.metadata().getOrDefault("resume_policy",
                        ModelAcquisitionRequest.RESUME_RESUME))) {
            deleteRecursively(stagingDir(state));
        }
        state.status = Status.DOWNLOADING;
        persist(state);
        notifyChanged(state);
        log.info("enr", "Model acquisition started: " + manifest.destinationId()
                + " from " + manifest.source() + ":" + manifest.sourceId() + "@" + manifest.revision()
                + " (" + manifest.files().size() + " file(s), " + manifest.totalBytes() + " bytes, "
                + "overwrite=" + manifest.metadata().getOrDefault("overwrite_policy", "fail")
                + ", resume=" + manifest.metadata().getOrDefault("resume_policy", "resume") + ")");
        enqueue(state);
        return jobId;
    }

    private void validateManifest(ArtifactManifest manifest) {
        if (manifest == null || manifest.files().isEmpty()) {
            throw new IllegalArgumentException("Artifact manifest has no files");
        }
        if (manifest.destinationId() == null || manifest.destinationId().isBlank()) {
            throw new IllegalArgumentException("Artifact manifest is missing destination id");
        }
        Set<String> names = new LinkedHashSet<>();
        for (ArtifactManifest.ArtifactFile f : manifest.files()) {
            if (f.fileName().isBlank() || f.fileName().contains("..") || f.fileName().contains("/")
                    || f.fileName().contains("\\")) {
                throw new IllegalArgumentException("Unsafe artifact file name: " + f.fileName());
            }
            if (!names.add(f.fileName())) {
                throw new IllegalArgumentException("Duplicate artifact file name: " + f.fileName());
            }
            if (f.url().isBlank() && f.sourcePath().isBlank()) {
                throw new IllegalArgumentException("Artifact file has no url or local source: "
                        + f.fileName());
            }
        }
    }

    private void validateDiskSpace(ArtifactManifest manifest) throws IOException {
        if (manifest.totalBytes() <= 0) {
            return;
        }
        Files.createDirectories(config.modelsDir());
        long usable;
        try {
            usable = Files.getFileStore(config.modelsDir()).getUsableSpace();
        } catch (IOException e) {
            log.warn("enr", "Disk-space check unavailable for " + config.modelsDir() + ": "
                    + e.getMessage());
            return;
        }
        long margin = Math.max(64L << 20, manifest.totalBytes() / 100);
        if (usable < manifest.totalBytes() + margin) {
            throw new IOException("Insufficient disk space for " + manifest.destinationId()
                    + ": need " + manifest.totalBytes() + " bytes (+" + margin
                    + " margin), available " + usable + " bytes");
        }
    }

    private String activeKey(ArtifactManifest manifest) {
        return manifest.source() + "|" + manifest.sourceId() + "|" + manifest.revision()
                + "|" + manifest.destinationId();
    }

    private void enqueue(JobState state) {
        Path staging = stagingDir(state);
        try {
            Files.createDirectories(staging);
        } catch (IOException e) {
            failStatus(state, "Cannot create staging directory: " + e.getMessage());
            return;
        }
        ArtifactManifest manifest = state.manifest;
        Map<String, String> headers = Map.of();
        if (!config.huggingFaceToken().isBlank()) {
            headers = Map.of("Authorization", "Bearer " + config.huggingFaceToken());
        }
        for (ArtifactManifest.ArtifactFile file : manifest.files()) {
            if (state.status == Status.FAILED || state.status == Status.CANCELLED) {
                return;
            }
            Path target = staging.resolve(file.fileName());
            String targetName = file.fileName();
            if (isVerifiedExisting(target, file)) {
                boolean alreadyVerified;
                synchronized (state) {
                    alreadyVerified = "VERIFIED".equals(state.shardStatus.get(targetName));
                    if (!alreadyVerified) {
                        state.fileBytes.put(targetName, file.sizeBytes() > 0
                                ? file.sizeBytes() : safeSize(target));
                        state.shardStatus.put(targetName, "VERIFIED");
                        state.completedShards++;
                    }
                }
                state.downloadedBytes = downloadedTotal(state);
                continue;
            }
            if (Files.isRegularFile(target) && !isVerifiedExisting(target, file)) {
                try {
                    Files.deleteIfExists(target);
                } catch (IOException ignored) {
                    // overwritten by downloader
                }
            }
            if (file.local()) {
                state.startedLocal.add(targetName);
                state.shardStatus.put(targetName, "COPYING");
                localExecutor.submit(() -> copyLocalFile(state, file, target));
            } else {
                state.shardStatus.put(targetName, "DOWNLOADING");
                String did = downloads.start(file.fileName(), file.url(), target, file.digest(),
                        headers, job -> {
                        });
                state.shardJobs.put(did, targetName);
                downloadOwner.put(did, state);
                downloadFile.put(did, targetName);
                // A tiny/localhost transfer may finish before the mapping is
                // registered; settle already-terminal jobs deterministically.
                DownloadManager.Job settled = downloads.get(did).orElse(null);
                if (settled != null && (settled.status() == DownloadManager.Status.COMPLETED
                        || settled.status() == DownloadManager.Status.FAILED
                        || settled.status() == DownloadManager.Status.CANCELLED)) {
                    completeShard(settled);
                }
            }
        }
        state.downloadedBytes = downloadedTotal(state);
        state.updatedAt = System.currentTimeMillis();
        if (state.completedShards == manifest.files().size()) {
            finish(state);
        } else {
            persist(state);
            notifyChanged(state);
        }
    }

    private boolean isVerifiedExisting(Path target, ArtifactManifest.ArtifactFile expected) {
        if (!Files.isRegularFile(target)) {
            return false;
        }
        try {
            long size = Files.size(target);
            if (expected.sizeBytes() > 0 && size != expected.sizeBytes()) {
                return false;
            }
            if (!expected.digest().isBlank()) {
                return expected.digest().equalsIgnoreCase(Hashing.sha256Hex(target));
            }
            return size > 0;
        } catch (IOException e) {
            return false;
        }
    }

    private void copyLocalFile(JobState state, ArtifactManifest.ArtifactFile file, Path target) {
        String name = file.fileName();
        Path source = Path.of(file.sourcePath());
        Path part = Path.of(target + ".part");
        try {
            if (state.status == Status.CANCELLED || state.status == Status.FAILED) {
                return;
            }
            if (!Files.isRegularFile(source)) {
                failFile(state, name, "Local source missing: " + source);
                return;
            }
            Files.createDirectories(target.getParent());
            long existing = Files.isRegularFile(part) ? Files.size(part) : 0L;
            if (file.sizeBytes() > 0 && existing > file.sizeBytes()) {
                Files.deleteIfExists(part);
                existing = 0L;
            }
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            long written = existing;
            try (InputStream in = Files.newInputStream(source);
                 OutputStream out = Files.newOutputStream(part,
                         java.nio.file.StandardOpenOption.CREATE,
                         java.nio.file.StandardOpenOption.WRITE,
                         java.nio.file.StandardOpenOption.APPEND)) {
                long skip = existing;
                while (skip > 0) {
                    long skipped = in.skip(skip);
                    if (skipped <= 0) {
                        break;
                    }
                    skip -= skipped;
                }
                byte[] buf = new byte[1 << 20];
                int read;
                while ((read = in.read(buf)) >= 0) {
                    if (state.status == Status.CANCELLED || state.status == Status.FAILED) {
                        return;
                    }
                    out.write(buf, 0, read);
                    written += read;
                    state.fileBytes.put(name, written);
                    state.currentFile = name;
                    state.downloadedBytes = downloadedTotal(state);
                    state.updatedAt = System.currentTimeMillis();
                }
            }
            // Compute actual digest of completed local staged file.
            String actual = Hashing.sha256Hex(part);
            if (!file.digest().isBlank() && !file.digest().equalsIgnoreCase(actual)) {
                failFile(state, name, "SHA-256 mismatch for " + name + ": expected "
                        + file.digest() + ", got " + actual);
                return;
            }
            if (file.sizeBytes() > 0 && Files.size(part) != file.sizeBytes()) {
                failFile(state, name, "Size mismatch for " + name + ": expected "
                        + file.sizeBytes() + ", got " + Files.size(part));
                return;
            }
            Files.move(part, target, StandardCopyOption.REPLACE_EXISTING);
            state.actualDigests.put(name, actual);
            markVerified(state, name, Files.size(target));
        } catch (Exception e) {
            failFile(state, name, e.getMessage() == null ? e.getClass().getSimpleName()
                    : e.getMessage());
        }
    }

    // ------------------------------------------------------------ progress

    private void updateProgress(DownloadManager.Job job) {
        JobState state = downloadOwner.get(job.id());
        if (state == null) {
            return;
        }
        String fileName = downloadFile.get(job.id());
        if (fileName == null) {
            return;
        }
        state.fileBytes.put(fileName, Math.max(0L, job.completedBytes()));
        state.currentFile = fileName;
        state.downloadedBytes = downloadedTotal(state);
        state.updatedAt = System.currentTimeMillis();
    }

    private void completeShard(DownloadManager.Job job) {
        JobState state = downloadOwner.remove(job.id());
        String fileName = downloadFile.remove(job.id());
        if (state == null || fileName == null) {
            return;
        }
        if (job.status() == DownloadManager.Status.COMPLETED) {
            Path target = stagingDir(state).resolve(fileName);
            long size = safeSize(target);
            state.fileBytes.put(fileName, size > 0 ? size : Math.max(0L, job.completedBytes()));
            if (!job.digest().isBlank()) {
                state.actualDigests.put(fileName, job.digest());
            }
            markVerified(state, fileName, size);
        } else {
            String status = job.status() == DownloadManager.Status.CANCELLED ? "CANCELLED" : "FAILED";
            state.shardStatus.put(fileName, status);
            if (state.status != Status.CANCELLED) {
                failStatus(state, fileName + ": " + (job.error() == null || job.error().isBlank()
                        ? job.status() : job.error()));
            }
        }
    }

    private void markVerified(JobState state, String fileName, long bytes) {
        synchronized (state) {
            if (state.status == Status.FAILED || state.status == Status.CANCELLED
                    || state.status == Status.REGISTERED) {
                return;
            }
            if ("VERIFIED".equals(state.shardStatus.get(fileName))) {
                return;
            }
            state.shardStatus.put(fileName, "VERIFIED");
            state.fileBytes.put(fileName, Math.max(0L, bytes));
            state.completedShards++;
            state.downloadedBytes = downloadedTotal(state);
            if (!state.currentFile.isBlank() && state.currentFile.equals(fileName)) {
                state.currentFile = "";
            }
            state.updatedAt = System.currentTimeMillis();
        }
        int totalFiles = state.manifest.files().size();
        if (state.completedShards == totalFiles) {
            finish(state);
        } else {
            persist(state);
            notifyChanged(state);
        }
    }

    private void failFile(JobState state, String fileName, String error) {
        state.shardStatus.put(fileName, "FAILED");
        failStatus(state, fileName + ": " + error);
    }

    private void failStatus(JobState state, String error) {
        synchronized (state) {
            if (state.status == Status.FAILED || state.status == Status.REGISTERED
                    || state.status == Status.CANCELLED) {
                return;
            }
            state.status = Status.FAILED;
            state.error = error;
            state.updatedAt = System.currentTimeMillis();
        }
        // Stop sibling transfers; verified shards and .part files are preserved.
        for (String did : new ArrayList<>(state.shardJobs.keySet())) {
            downloads.cancel(did);
        }
        if (state.manifest != null) {
            activeByKey.remove(activeKey(state.manifest), state.jobId);
        }
        persist(state);
        notifyTerminal(state);
    }

    private long downloadedTotal(JobState state) {
        long total = 0;
        for (Long v : state.fileBytes.values()) {
            total += v == null ? 0L : v;
        }
        return total;
    }

    // ------------------------------------------------------------ validation / registration

    private void finish(JobState state) {
        ArtifactManifest manifest = state.manifest;
        synchronized (state) {
            if (state.status == Status.REGISTERED || state.status == Status.FAILED
                    || state.status == Status.CANCELLED || state.status == Status.REGISTERING) {
                return;
            }
            state.status = Status.REGISTERING;
            state.updatedAt = System.currentTimeMillis();
        }
        persist(state);
        notifyChanged(state);
        try {
            Path staging = stagingDir(state);
            List<Path> ordered = new ArrayList<>();
            for (ArtifactManifest.ArtifactFile f : manifest.files()) {
                Path p = staging.resolve(f.fileName());
                if (!Files.isRegularFile(p)) {
                    throw new IOException("Missing verified artifact file: " + p);
                }
                ordered.add(p);
            }
            // Full split-aware logical model validation through the existing reader.
            String architecture = manifest.architecture();
            boolean evo = "evo".equalsIgnoreCase(manifest.format());
            if ("gguf".equalsIgnoreCase(manifest.format())) {
                LoadedModel loaded = new GgufReader().read(ordered.get(0), false);
                String detected = loaded.architecture() == null ? "" : loaded.architecture().family();
                if (!detected.isBlank()) {
                    architecture = detected;
                }
                if (!manifest.architecture().isBlank()
                        && !manifest.architecture().equalsIgnoreCase(architecture)) {
                    throw new IOException("Architecture constraint mismatch: requested '"
                            + manifest.architecture() + "', artifact is '" + architecture + "'");
                }
            } else if (evo) {
                if (ordered.size() != 1) {
                    throw new IOException("EVO format supports a single file only (found "
                            + ordered.size() + ")");
                }
            } else {
                throw new IOException("Unsupported acquisition format: " + manifest.format());
            }
            JsonObject acquisition = manifest.toJson();
            acquisition.put("verified_at", System.currentTimeMillis());
            acquisition.put("architecture", architecture);
            if (!state.actualDigests.isEmpty()) {
                JsonObject actual = new JsonObject();
                for (Map.Entry<String, String> e : state.actualDigests.entrySet()) {
                    actual.put(e.getKey(), e.getValue());
                }
                acquisition.put("computed_digests", actual);
            }
            String sourceDescription = "acquisition:" + manifest.source() + ":" + manifest.sourceId()
                    + "@" + manifest.revision()
                    + (manifest.quantization().isBlank() ? "" : ":" + manifest.quantization());
            boolean replace = ModelAcquisitionRequest.OVERWRITE_REPLACE.equals(
                    manifest.metadata().getOrDefault("overwrite_policy",
                            ModelAcquisitionRequest.OVERWRITE_FAIL));
            Path targetDir = config.modelsDir().toAbsolutePath().normalize()
                    .resolve(manifest.destinationId()).normalize();
            Path backup = null;
            if (replace && Files.isDirectory(targetDir)) {
                boolean nonEmpty;
                try (var stream = Files.list(targetDir)) {
                    nonEmpty = stream.findAny().isPresent();
                }
                if (nonEmpty) {
                    backup = config.modelsDir().toAbsolutePath().normalize()
                            .resolve(".replace-backups")
                            .resolve(manifest.destinationId() + "-" + UUID.randomUUID());
                    Files.createDirectories(backup.getParent());
                    moveDirectory(targetDir, backup);
                    log.info("enr", "Preserved existing model installation for safe replacement: "
                            + manifest.destinationId() + " -> " + backup.getFileName());
                }
            }
            ModelManifest stored;
            try {
                if (evo) {
                    ArtifactManifest.ArtifactFile only = manifest.files().get(0);
                    stored = store.registerImportedArtifact(ordered.get(0), manifest.destinationId(),
                            "evo", only.digest(), only.sizeBytes(), sourceDescription, acquisition);
                } else {
                    stored = store.importGgufShards(ordered, manifest.destinationId(),
                            sourceDescription, true, acquisition);
                }
            } catch (Exception importFailure) {
                if (backup != null) {
                    try {
                        if (Files.exists(targetDir)) {
                            deleteRecursively(targetDir);
                        }
                        moveDirectory(backup, targetDir);
                        log.info("enr", "Restored previous model installation after failed replacement: "
                                + manifest.destinationId());
                    } catch (IOException restoreFailure) {
                        log.warn("enr", "Could not restore previous installation for "
                                + manifest.destinationId() + " from " + backup + ": "
                                + restoreFailure.getMessage());
                    }
                }
                throw importFailure;
            }
            if (backup != null) {
                deleteRecursively(backup);
                Path backupRoot = backup.getParent();
                try {
                    if (backupRoot != null && Files.isDirectory(backupRoot)) {
                        try (var stream = Files.list(backupRoot)) {
                            if (stream.findAny().isEmpty()) {
                                Files.deleteIfExists(backupRoot);
                            }
                        }
                    }
                } catch (IOException ignored) {
                    // best effort cleanup
                }
            }
            state.registeredId = stored.id();
            state.architecture = architecture;
            // Adapter resolution and native readiness; artifact is kept even if not inference-ready.
            String adapterId = "";
            NativeReadiness readiness;
            try {
                adapterId = architectureRegistry.find(architecture)
                        .map(ArchitectureAdapter::id).orElse("");
                readiness = NativeReadiness.evaluate(stored.modelFile(), stored.format());
            } catch (RuntimeException e) {
                readiness = new NativeReadiness(architecture, false, List.of(),
                        "readiness evaluation failed: " + e.getMessage());
            }
            if (!architecture.isBlank() && adapterId.isBlank()) {
                state.adapterId = "";
                state.nativeReady = false;
                state.nativeReason = "no native architecture adapter is registered for '"
                        + architecture + "'";
            } else {
                state.adapterId = adapterId;
                state.nativeReady = readiness.executable();
                state.nativeReason = readiness.reason();
            }
            cleanupEmptyStaging(staging);
            synchronized (state) {
                state.status = Status.REGISTERED;
                state.updatedAt = System.currentTimeMillis();
                state.currentFile = "";
                state.downloadedBytes = state.totalBytes > 0 ? state.totalBytes
                        : downloadedTotal(state);
            }
            activeByKey.remove(activeKey(manifest), state.jobId);
            persist(state);
            notifyTerminal(state);
            log.info("enr", "Model acquisition registered: " + stored.id()
                    + " (" + manifest.files().size() + " file(s), architecture=" + architecture
                    + ", adapter=" + state.adapterId + ", nativeReady=" + state.nativeReady + ")");
        } catch (Exception e) {
            String message = e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage();
            synchronized (state) {
                state.status = Status.FAILED;
                state.error = message;
                state.updatedAt = System.currentTimeMillis();
            }
            activeByKey.remove(activeKey(manifest), state.jobId);
            persist(state);
            notifyTerminal(state);
            log.warn("enr", "Model acquisition failed for " + manifest.destinationId() + ": " + message);
        }
    }

    private void cleanupEmptyStaging(Path staging) {
        try {
            if (Files.isDirectory(staging)) {
                try (var stream = Files.list(staging)) {
                    if (stream.findAny().isEmpty()) {
                        Files.deleteIfExists(staging);
                    }
                }
            }
        } catch (IOException ignored) {
            // best effort cleanup of empty staging directory
        }
    }

    // ------------------------------------------------------------ staging / persistence

    private Path stagingRoot() {
        // Temporary acquisition files live under the configured models root (the
        // parent of each target model directory) so atomic moves stay on the same
        // filesystem and partial files never appear as installed models.
        return config.modelsDir().toAbsolutePath().normalize().resolve(".acquisitions");
    }

    private Path stagingDir(JobState state) {
        return stagingRoot().resolve(stagingKey(state.manifest));
    }

    private static String stagingKey(ArtifactManifest manifest) {
        return stagingKey(manifest.destinationId(), manifest.source(), manifest.sourceId(),
                manifest.revision());
    }

    private static String stagingKey(String destinationId, String source, String sourceId,
                                     String revision) {
        String identity = (source == null ? "" : source) + "|"
                + (sourceId == null ? "" : sourceId) + "|"
                + (revision == null || revision.isBlank() ? "main" : revision) + "|"
                + (destinationId == null ? "" : destinationId);
        String hash;
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            hash = HexFormat.of().formatHex(md.digest(identity.getBytes(
                    java.nio.charset.StandardCharsets.UTF_8))).substring(0, 16);
        } catch (Exception e) {
            hash = Integer.toHexString(identity.hashCode());
        }
        return ModelStore.sanitizeId(destinationId == null ? "model" : destinationId)
                + "-" + hash;
    }

    private void persist(JobState state) {
        persistAll();
    }

    private void persistAll() {
        JsonArray arr = new JsonArray();
        for (JobState s : jobs.values()) {
            arr.add(snapshotToJson(snapshot(s)));
        }
        try {
            Files.createDirectories(persistenceFile.getParent());
            Path tmp = persistenceFile.resolveSibling(persistenceFile.getFileName() + ".tmp");
            Files.writeString(tmp, Json.write(arr, true));
            Files.move(tmp, persistenceFile, StandardCopyOption.REPLACE_EXISTING,
                    StandardCopyOption.ATOMIC_MOVE);
        } catch (Exception e) {
            log.warn("enr", "Failed to persist downloads: " + e.getMessage());
        }
    }

    private void recover() {
        if (!Files.isRegularFile(persistenceFile)) {
            return;
        }
        try {
            JsonValue v = Json.parse(Files.readString(persistenceFile));
            if (!(v instanceof JsonArray arr)) {
                return;
            }
            for (int i = 0; i < arr.size(); i++) {
                JsonObject o = arr.getObject(i);
                if (o == null) {
                    continue;
                }
                String status = o.getString("status", "");
                if (status.equals("REGISTERED") || status.equals("CANCELLED")
                        || status.equals("FAILED")) {
                    continue;
                }
                ArtifactManifest manifest = ArtifactManifest.fromJson(o.getObject("manifest"));
                if (manifest == null) {
                    manifest = legacyManifest(o);
                }
                if (manifest == null || manifest.files().isEmpty()) {
                    continue;
                }
                String jobId = o.getString("job_id", UUID.randomUUID().toString());
                String requestedId = manifest.destinationId();
                if (o.has("registered_id") && !o.getString("registered_id", "").isBlank()
                        && store.findManaged(requestedId) != null) {
                    continue;
                }
                JobState state = new JobState(jobId, manifest);
                state.status = Status.DOWNLOADING;
                state.downloadedBytes = o.getLong("downloaded_bytes", 0L);
                state.startedAt = o.getLong("started_at", System.currentTimeMillis());
                state.updatedAt = System.currentTimeMillis();
                jobs.put(jobId, state);
                activeByKey.put(activeKey(manifest), jobId);
                log.info("enr", "Recovering acquisition job " + jobId + " for " + requestedId);
                enqueue(state);
            }
        } catch (Exception e) {
            log.warn("enr", "Failed to recover acquisition jobs: " + e.getMessage());
        }
    }

    @SuppressWarnings("unchecked")
    private ArtifactManifest legacyManifest(JsonObject o) {
        String repo = o.getString("repo", "");
        String quant = o.getString("quant", "");
        String requestedId = o.getString("requested_id", "");
        if (repo.isBlank() || quant.isBlank()) {
            return null;
        }
        List<ArtifactManifest.ArtifactFile> files = new ArrayList<>();
        JsonArray shardArr = o.getArray("shards");
        if (shardArr != null) {
            for (int k = 0; k < shardArr.size(); k++) {
                JsonObject so = shardArr.getObject(k);
                files.add(new ArtifactManifest.ArtifactFile(
                        so.getString("file_name", ""), "", so.getString("url", ""),
                        so.getString("digest", ""), so.getLong("size_bytes", 0),
                        k + 1, 1, 1));
            }
        }
        String id = requestedId.isBlank() ? ModelStore.sanitizeId(repo.substring(repo.lastIndexOf('/') + 1))
                : requestedId;
        return new ArtifactManifest(id, ModelAcquisitionRequest.SOURCE_HUGGINGFACE, repo, "main",
                "", "gguf", quant, o.getLong("total_bytes", 0L), files, id, "",
                List.of(), List.of(), Map.of("repo", repo, "revision", "main"));
    }

    public boolean cancel(String jobId) {
        JobState state = jobs.get(jobId);
        if (state == null) {
            return false;
        }
        if (state.status == Status.REGISTERED || state.status == Status.FAILED
                || state.status == Status.CANCELLED) {
            return false;
        }
        state.status = Status.CANCELLED;
        state.updatedAt = System.currentTimeMillis();
        for (String did : new ArrayList<>(state.shardJobs.keySet())) {
            downloads.cancel(did);
        }
        activeByKey.remove(activeKey(state.manifest), state.jobId);
        persist(state);
        notifyTerminal(state);
        return true;
    }

    /**
     * Removes terminal incomplete jobs and staged files for one destination.
     * Completed installations are never touched. Returns true when any staged
     * artifact or incomplete job record was discarded.
     */
    public boolean discardIncomplete(ArtifactManifest manifest) {
        return manifest != null && discardIncomplete(manifest.destinationId(), manifest.source(),
                manifest.sourceId(), manifest.revision());
    }

    public boolean discardIncomplete(String destinationId, String source, String sourceId,
                                     String revision) {
        if (destinationId == null || destinationId.isBlank()) {
            return false;
        }
        boolean removed = false;
        for (JobState state : new ArrayList<>(jobs.values())) {
            if (state.manifest == null || !destinationId.equals(state.manifest.destinationId())) {
                continue;
            }
            if (state.status == Status.FAILED || state.status == Status.CANCELLED) {
                jobs.remove(state.jobId);
                if (state.manifest != null) {
                    activeByKey.remove(activeKey(state.manifest), state.jobId);
                }
                deleteRecursively(stagingDir(state));
                removed = true;
            }
        }
        if (source != null && !source.isBlank() && sourceId != null && !sourceId.isBlank()) {
            Path staging = stagingRoot().resolve(stagingKey(destinationId, source, sourceId,
                    revision));
            if (Files.exists(staging)) {
                deleteRecursively(staging);
                removed = true;
            }
        }
        if (removed) {
            persistAll();
        }
        return removed;
    }

    private static void deleteRecursively(Path path) {
        if (path == null || !Files.exists(path)) {
            return;
        }
        try (var walk = Files.walk(path)) {
            for (Path p : walk.sorted(Comparator.reverseOrder()).toList()) {
                Files.deleteIfExists(p);
            }
        } catch (IOException ignored) {
            // best-effort cleanup; caller reports installation state from the store
        }
    }

    private static void moveDirectory(Path source, Path target) throws IOException {
        try {
            Files.move(source, target, StandardCopyOption.ATOMIC_MOVE);
        } catch (java.nio.file.AtomicMoveNotSupportedException e) {
            Files.move(source, target, StandardCopyOption.REPLACE_EXISTING);
        }
    }

    public Optional<Snapshot> get(String jobId) {
        JobState state = jobs.get(jobId);
        return state == null ? Optional.empty() : Optional.of(snapshot(state));
    }

    public List<Snapshot> list() {
        List<Snapshot> out = new ArrayList<>();
        for (JobState state : jobs.values()) {
            out.add(snapshot(state));
        }
        out.sort(Comparator.comparing(Snapshot::jobId));
        return out;
    }

    private Snapshot snapshot(JobState state) {
        long now = state.status == Status.REGISTERED || state.status == Status.FAILED
                || state.status == Status.CANCELLED
                ? state.updatedAt : System.currentTimeMillis();
        long elapsedMs = Math.max(1L, now - state.startedAt);
        double speed = state.downloadedBytes > 0
                ? state.downloadedBytes * 1000.0 / elapsedMs : 0.0;
        long remaining = state.totalBytes > 0
                ? Math.max(0L, state.totalBytes - state.downloadedBytes) : 0L;
        long eta = (state.totalBytes > 0 && speed > 0.1)
                ? Math.round(remaining / speed) : -1L;
        String current = "";
        if (state.status == Status.DOWNLOADING || state.status == Status.REGISTERING) {
            if (!state.currentFile.isBlank()) {
                current = state.currentFile;
            } else {
                for (ArtifactManifest.ArtifactFile f : state.manifest.files()) {
                    if (!"VERIFIED".equals(state.shardStatus.get(f.fileName()))) {
                        current = f.fileName();
                        break;
                    }
                }
            }
        }
        return new Snapshot(state.jobId, state.repo, state.quant, state.requestedId,
                state.status.name(), state.shards, Map.copyOf(state.shardStatus),
                state.totalBytes, state.downloadedBytes, state.completedShards,
                state.error, state.registeredId, state.manifest, state.manifest.source(),
                state.manifest.revision(), state.manifest.format(), state.architecture,
                state.adapterId, state.nativeReady, state.nativeReason, current,
                state.manifest.files().size(), state.completedShards, state.startedAt,
                state.updatedAt, speed, eta, state.warnings);
    }

    public JsonObject toJson(String jobId) {
        Optional<Snapshot> s = get(jobId);
        if (s.isEmpty()) {
            return null;
        }
        return snapshotToJson(s.get());
    }

    private JsonObject snapshotToJson(Snapshot s) {
        JsonObject o = new JsonObject();
        o.put("job_id", s.jobId());
        o.put("repo", s.repo());
        o.put("quant", s.quant());
        o.put("requested_id", s.requestedId() == null ? "" : s.requestedId());
        o.put("status", s.status());
        o.put("shard_count", s.shards().size());
        o.put("completed_shards", s.completedShards());
        o.put("file_count", s.totalFiles());
        o.put("completed_files", s.completedFiles());
        o.put("total_bytes", s.totalBytes());
        o.put("downloaded_bytes", s.downloadedBytes());
        o.put("current_file", s.currentFile() == null ? "" : s.currentFile());
        o.put("speed_bytes_per_second", s.speedBytesPerSecond());
        o.put("eta_seconds", s.etaSeconds());
        o.put("started_at", s.startedAt());
        o.put("updated_at", s.updatedAt());
        o.put("error", s.error() == null ? "" : s.error());
        o.put("registered_id", s.registeredId() == null ? "" : s.registeredId());
        o.put("source", s.source() == null ? "" : s.source());
        o.put("revision", s.revision() == null ? "" : s.revision());
        o.put("format", s.format() == null ? "" : s.format());
        o.put("architecture", s.architecture() == null ? "" : s.architecture());
        o.put("adapter_id", s.adapterId() == null ? "" : s.adapterId());
        o.put("native_ready", s.nativeReady());
        o.put("native_readiness_reason", s.nativeReadinessReason() == null ? ""
                : s.nativeReadinessReason());
        o.put("manifest", s.manifest() == null ? new JsonObject() : s.manifest().toJson());
        JsonArray warn = new JsonArray();
        for (String w : s.warnings()) {
            warn.add(w);
        }
        o.put("warnings", warn);
        JsonArray shards = new JsonArray();
        for (int i = 0; i < s.shards().size(); i++) {
            Shard shard = s.shards().get(i);
            JsonObject so = shard.toJson();
            so.put("status", s.shardStatus().getOrDefault(shard.fileName(), ""));
            shards.add(so);
        }
        o.put("shards", shards);
        JsonArray files = new JsonArray();
        if (s.manifest() != null) {
            for (ArtifactManifest.ArtifactFile file : s.manifest().files()) {
                JsonObject fo = new JsonObject();
                fo.put("file_name", file.fileName());
                fo.put("digest", file.digest());
                fo.put("size_bytes", file.sizeBytes());
                fo.put("shard_index", file.shardIndex());
                fo.put("shard_count", file.shardCount());
                fo.put("status", s.shardStatus().getOrDefault(file.fileName(), ""));
                files.add(fo);
            }
        }
        o.put("files", files);
        return o;
    }

    private static String fileNameOf(String url) {
        int slash = url.lastIndexOf('/');
        String name = slash >= 0 ? url.substring(slash + 1) : url;
        int q = name.indexOf('?');
        return q >= 0 ? name.substring(0, q) : name;
    }

    private static long safeSize(Path p) {
        try {
            return Files.size(p);
        } catch (IOException e) {
            return 0L;
        }
    }

    private void notifyChanged(JobState state) {
        Snapshot snap = snapshot(state);
        for (Listener listener : listenerSnapshot()) {
            try { listener.onChanged(snap); } catch (RuntimeException ignored) {}
        }
    }

    private void notifyTerminal(JobState state) {
        Snapshot snap = snapshot(state);
        for (Listener listener : listenerSnapshot()) {
            try { listener.onTerminal(snap); } catch (RuntimeException ignored) {}
        }
    }

    private List<Listener> listenerSnapshot() {
        synchronized (listeners) {
            return List.copyOf(listeners);
        }
    }

    @Override
    public void close() {
        localExecutor.shutdownNow();
    }
}
