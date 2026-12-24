package ai.enr.manager.store;

import ai.enr.core.io.Hashing;
import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.logs.LogBuffer;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.stream.Stream;

/**
 * Persistent installed-model registry. Each installed model lives in
 * {@code <modelsDir>/<id>/} with its artifact file and {@code manifest.json}.
 * Files present in the configured model directories (bare .gguf/.evo) are
 * discovered as installed models as well. This is the single source of truth
 * for what is installed locally; runtime load state is merged by EnrManager.
 */
public final class ModelStore {

    public record StoredModel(ModelManifest manifest, boolean artifactPresent) {

        public String id() {
            return manifest.id();
        }
    }

    private final EnrConfig config;
    private final LogBuffer log;

    public ModelStore(EnrConfig config, LogBuffer log) {
        this.config = config;
        this.log = log;
    }

    /** Models registered by ENR itself under {@code modelsDir} (excluding Ollama/external discovery). */
    public List<StoredModel> managedModels() {
        List<StoredModel> models = new ArrayList<>();
        Path modelsDir = config.modelsDir();
        if (Files.isDirectory(modelsDir)) {
            try (Stream<Path> dirs = Files.list(modelsDir)) {
                for (Path dir : dirs.filter(Files::isDirectory).sorted().toList()) {
                    ModelManifest manifest = ModelManifest.read(dir);
                    if (manifest == null) {
                        continue;
                    }
                    models.add(new StoredModel(manifest, Files.isRegularFile(manifest.modelFile())));
                }
            } catch (IOException e) {
                log.warn("model-store", "Failed to list model directory " + modelsDir + ": " + e.getMessage());
            }
        }
        return models;
    }

    public StoredModel findManaged(String id) {
        if (id == null) {
            return null;
        }
        for (StoredModel model : managedModels()) {
            if (model.id().equals(id)) {
                return model;
            }
        }
        return null;
    }

    public StoredModel findManagedByDigest(String digest) {
        if (digest == null || digest.isBlank()) {
            return null;
        }
        for (StoredModel model : managedModels()) {
            if (digest.equalsIgnoreCase(model.manifest().digest())) {
                return model;
            }
        }
        return null;
    }

    /** All installed models: managed model directories plus discovered bare files. */
    public List<StoredModel> list() {
        List<StoredModel> models = new ArrayList<>(managedModels());
        for (Path file : discoverBareFiles()) {
            String id = idFromFileName(file.getFileName().toString());
            if (models.stream().anyMatch(m -> m.id().equals(id))) {
                continue;
            }
            ModelManifest manifest = new ModelManifest(id, file.getFileName().toString(),
                    formatOf(file), "", safeSize(file), "local-scan", safeMtime(file), false,
                    file.getParent(), null);
            models.add(new StoredModel(manifest, Files.isRegularFile(file)));
        }
        // Ollama installation models: manifest-registered models plus any bare
        // .gguf/.evo artifacts placed directly in the Ollama models directory.
        // They are referenced in place (never copied) and share the same
        // registry, so ENR and Ollama see the same model identifiers.
        for (StoredModel ollama : discoverOllamaModels()) {
            if (models.stream().noneMatch(m -> m.id().equals(ollama.id()))) {
                models.add(ollama);
            }
        }
        models.sort(Comparator.comparing(StoredModel::id));
        return models;
    }

    /**
     * Discovers the models installed by the local Ollama installation from the
     * configured Ollama models directory: manifest-registered models
     * ({@code manifests/<registry>/<namespace>/<model>/<tag>} → model blob) plus
     * bare {@code .gguf}/{@code .evo} artifacts at the directory root. Both the
     * user-level ({@code ~/.ollama/models}) and the standard system-level
     * ({@code /usr/share/ollama/.ollama/models}, Debian/Ubuntu Ollama package)
     * locations are scanned so ENR sees the same models as the configured Ollama.
     */
    private List<StoredModel> discoverOllamaModels() {
        List<StoredModel> models = new ArrayList<>();
        for (Path ollamaDir : candidateOllamaDirs()) {
            collectOllamaDir(ollamaDir, models);
        }
        return models;
    }

    /** Candidate Ollama model-storage directories: configured + standard system location. */
    private List<Path> candidateOllamaDirs() {
        List<Path> dirs = new ArrayList<>();
        Path configured = config.ollamaModelsDir();
        if (configured != null) {
            dirs.add(configured);
        }
        // The Debian/Ubuntu Ollama package stores models under /usr/share/ollama;
        // include that location as a fallback only when the configured directory
        // is the default user location, so an explicit custom configuration (for
        // example test isolation) is honoured exactly.
        if (configured != null && configured.equals(defaultUserOllamaDir())) {
            Path system = Path.of("/usr/share/ollama/.ollama/models");
            if (Files.isDirectory(system) && !dirs.contains(system)) {
                dirs.add(system);
            }
        }
        return dirs;
    }

    private static Path defaultUserOllamaDir() {
        return Path.of(System.getProperty("user.home"), ".ollama", "models");
    }

    private void collectOllamaDir(Path ollamaDir, List<StoredModel> models) {
        if (ollamaDir == null || !Files.isDirectory(ollamaDir)) {
            return;
        }
        Path manifestsDir = ollamaDir.resolve("manifests");
        if (Files.isDirectory(manifestsDir)) {
            try (Stream<Path> walk = Files.walk(manifestsDir)) {
                for (Path manifest : walk.filter(Files::isRegularFile).toList()) {
                    StoredModel model = ollamaManifestModel(manifestsDir, manifest, ollamaDir);
                    if (model != null && models.stream().noneMatch(m -> m.id().equals(model.id()))) {
                        models.add(model);
                    }
                }
            } catch (IOException e) {
                log.warn("model-store", "Failed to scan Ollama manifests " + manifestsDir + ": "
                        + e.getMessage());
            }
        }
        try (Stream<Path> stream = Files.list(ollamaDir)) {
            stream.filter(Files::isRegularFile)
                    .filter(p -> {
                        String name = p.getFileName().toString().toLowerCase(Locale.ROOT);
                        return name.endsWith(".gguf") || name.endsWith(".evo");
                    })
                    .sorted()
                    .forEach(file -> {
                        String id = idFromFileName(file.getFileName().toString());
                        if (models.stream().anyMatch(m -> m.id().equals(id))) {
                            return;
                        }
                        models.add(new StoredModel(ModelManifest.of(id,
                                file.getFileName().toString(), formatOf(file), "", safeSize(file),
                                "ollama-local", safeMtime(file), file.getParent()),
                                Files.isRegularFile(file)));
                    });
        } catch (IOException e) {
            log.warn("model-store", "Failed to scan Ollama models directory " + ollamaDir + ": "
                    + e.getMessage());
        }
    }

    /** Resolves one Ollama manifest file into a model entry pointing at its model blob. */
    private static StoredModel ollamaManifestModel(Path manifestsDir, Path manifest, Path ollamaDir) {
        Path relative = manifestsDir.relativize(manifest);
        int count = relative.getNameCount();
        if (count < 3) {
            return null;
        }
        String namespace = relative.getName(1).toString();
        String model = relative.getName(count - 2).toString();
        String tag = relative.getName(count - 1).toString();
        String modelName = "library".equals(namespace)
                ? model + ":" + tag
                : namespace + "/" + model + ":" + tag;
        String digest = modelLayerDigest(manifest);
        if (digest == null || digest.isBlank()) {
            return null;
        }
        Path blob = ollamaDir.resolve("blobs").resolve("sha256-" + digest);
        if (!Files.isRegularFile(blob)) {
            return null;
        }
        String id = sanitizeId(modelName);
        ModelManifest manifestObj = ModelManifest.of(id, blob.getFileName().toString(), "gguf",
                digest, safeSize(blob), "ollama-registry", safeMtime(blob), blob.getParent());
        return new StoredModel(manifestObj, true);
    }

    /** The SHA-256 hex digest of a manifest's model layer (GGUF blob). */
    private static String modelLayerDigest(Path manifestFile) {
        try {
            JsonObject obj = Json.parseObject(Files.readString(manifestFile));
            JsonArray layers = obj.getArray("layers");
            if (layers == null) {
                return null;
            }
            for (int i = 0; i < layers.size(); i++) {
                JsonObject layer = layers.getObject(i);
                if (layer == null) {
                    continue;
                }
                if (layer.getString("mediaType", "").contains("model")) {
                    String digest = layer.getString("digest", "");
                    return digest.startsWith("sha256:") ? digest.substring("sha256:".length())
                            : digest;
                }
            }
        } catch (Exception ignored) {
            // unreadable or malformed manifest: skip this model
        }
        return null;
    }

    public StoredModel find(String id) {
        return list().stream().filter(m -> m.id().equals(id)).findFirst().orElse(null);
    }

    public Path modelFile(String id) {
        StoredModel model = find(id);
        return model == null ? null : model.manifest().modelFile();
    }

    /**
     * Imports an existing local GGUF/EVO file into the model store. The file
     * is copied under the models directory and a manifest with a recorded
     * SHA-256 digest is written.
     */
    public ModelManifest importModel(Path source, String requestedId) throws IOException {
        if (source == null || !Files.isRegularFile(source)) {
            throw new IllegalArgumentException("Import source is not a regular file: " + source);
        }
        String fileName = source.getFileName().toString();
        String format = formatOf(source);
        if (!("gguf".equals(format) || "evo".equals(format))) {
            throw new IllegalArgumentException("Unsupported model format: " + fileName
                    + " (expected .gguf or .evo)");
        }
        String id = requestedId != null && !requestedId.isBlank()
                ? requestedId : idFromFileName(fileName);
        id = sanitizeId(id);
        Path targetDir = config.modelsDir().resolve(id);
        Path targetFile = targetDir.resolve(id + "." + format);
        if (Files.exists(targetFile)) {
            throw new IllegalStateException("Model already installed: " + id);
        }
        Files.createDirectories(targetDir);
        Files.copy(source, targetFile, StandardCopyOption.REPLACE_EXISTING);
        String digest = Hashing.sha256Hex(targetFile);
        JsonObject metadata = inspectIfGguf(format, targetFile);
        long now = System.currentTimeMillis();
        ModelManifest manifest = ModelManifest.owned(id, targetFile.getFileName().toString(),
                format, digest, Files.size(targetFile), "import", now, targetDir, metadata,
                "ENR", now);
        manifest.write();
        log.info("model-store", "Imported model " + id + " (" + digest + ", "
                + manifest.sizeBytes() + " bytes)");
        return manifest;
    }

    /**
     * Imports a sharded GGUF model: copies every shard into an ENR-managed
     * directory preserving the original file names and order, writes a manifest
     * whose {@code fileName} is the first shard (the GGUF entry file that
     * {@link ai.enr.loader.gguf.GgufReader} uses to discover the remaining
     * shards), and records per-shard digests/sizes in the manifest metadata.
     * The identity digest is the SHA-256 of the first shard. Shards are never
     * concatenated.
     */
    public ModelManifest importGgufShards(List<Path> shards, String requestedId, String source)
            throws IOException {
        return importGgufShards(shards, requestedId, source, false, null);
    }

    /**
     * Imports a verified sharded GGUF model, optionally moving staged files into
     * ENR-owned storage (avoiding a second large copy). When {@code moveSource}
     * is true the source files are moved atomically when supported; a failure
     * restores moved files to their source paths and removes only the target
     * directory created by this call. {@code acquisitionMetadata} is persisted
     * under {@code metadata.acquisition} for traceability.
     */
    public ModelManifest importGgufShards(List<Path> shards, String requestedId, String source,
                                          boolean moveSource, JsonObject acquisitionMetadata)
            throws IOException {
        if (shards == null || shards.isEmpty()) {
            throw new IllegalArgumentException("No shards supplied");
        }
        for (Path shard : shards) {
            if (shard == null || !Files.isRegularFile(shard)) {
                throw new IllegalArgumentException("Shard is not a regular file: " + shard);
            }
        }
        String id = requestedId != null && !requestedId.isBlank()
                ? requestedId : idFromFileName(shards.get(0).getFileName().toString());
        id = sanitizeId(id);
        Path modelsRoot = config.modelsDir().toAbsolutePath().normalize();
        Path targetDir = modelsRoot.resolve(id).normalize();
        if (!targetDir.startsWith(modelsRoot) || targetDir.equals(modelsRoot)) {
            throw new IllegalArgumentException("Invalid model destination id: " + id);
        }
        if (Files.exists(targetDir.resolve("manifest.json"))) {
            throw new IllegalStateException("Model already installed: " + id);
        }
        if (Files.isDirectory(targetDir)) {
            try (Stream<Path> existing = Files.list(targetDir)) {
                if (existing.findAny().isPresent()) {
                    throw new IllegalStateException("Model directory already has files: " + targetDir);
                }
            }
        }
        // Validate the first shard header before moving any bytes into the final store.
        JsonObject metadata = inspectIfGguf("gguf", shards.get(0));
        if (metadata == null) {
            metadata = new JsonObject();
        }
        Files.createDirectories(targetDir);
        List<Path[]> moved = new ArrayList<>();
        List<Path> created = new ArrayList<>();
        try {
            JsonArray shardMeta = new JsonArray();
            long totalBytes = 0;
            java.util.Set<String> names = new java.util.HashSet<>();
            for (int i = 0; i < shards.size(); i++) {
                Path shard = shards.get(i);
                String fileName = shard.getFileName().toString();
                if (fileName.contains("..") || fileName.contains("/") || fileName.contains("\\")
                        || !names.add(fileName)) {
                    throw new IOException("Unsafe or duplicate shard file name: " + fileName);
                }
                Path target = targetDir.resolve(fileName);
                if (Files.exists(target)) {
                    throw new IllegalStateException("Model already installed: " + id);
                }
                if (moveSource) {
                    try {
                        Files.move(shard, target, StandardCopyOption.ATOMIC_MOVE);
                    } catch (java.nio.file.AtomicMoveNotSupportedException e) {
                        Files.move(shard, target, StandardCopyOption.REPLACE_EXISTING);
                    }
                    moved.add(new Path[]{shard, target});
                } else {
                    Files.copy(shard, target, StandardCopyOption.REPLACE_EXISTING);
                }
                created.add(target);
                String digest = Hashing.sha256Hex(target);
                long size = Files.size(target);
                totalBytes += size;
                JsonObject m = new JsonObject();
                m.put("file", target.getFileName().toString());
                m.put("digest", digest);
                m.put("size_bytes", size);
                m.put("index", i + 1);
                shardMeta.add(m);
            }
            metadata.put("shard_count", shards.size());
            metadata.put("shards", shardMeta);
            if (acquisitionMetadata != null) {
                metadata.put("acquisition", acquisitionMetadata);
            }
            long now = System.currentTimeMillis();
            ModelManifest manifest = ModelManifest.owned(id,
                    shards.get(0).getFileName().toString(), "gguf",
                    Hashing.sha256Hex(targetDir.resolve(shards.get(0).getFileName().toString())),
                    totalBytes, source, now, targetDir, metadata, "ENR", now);
            manifest.write();
            log.info("model-store", "Imported sharded model " + id + " (" + shards.size()
                    + " shards, " + totalBytes + " bytes)");
            return manifest;
        } catch (Exception e) {
            // Restore moved staging files first so verified shards remain recoverable.
            for (Path[] pair : moved) {
                try {
                    if (Files.isRegularFile(pair[1]) && !Files.exists(pair[0])) {
                        Files.move(pair[1], pair[0], StandardCopyOption.REPLACE_EXISTING);
                    }
                } catch (IOException ignored) {
                    // best effort restoration
                }
            }
            for (Path p : created) {
                try { Files.deleteIfExists(p); } catch (IOException ignored) {}
            }
            try (java.util.stream.Stream<Path> walk = Files.walk(targetDir)) {
                for (Path p : walk.sorted(java.util.Comparator.reverseOrder()).toList()) {
                    Files.deleteIfExists(p);
                }
            } catch (IOException ignored) {
                // best-effort rollback of artifacts created by this call
            }
            throw e instanceof IOException io ? io : new IOException(e.getMessage(), e);
        }
    }

    /**
     * Registers an already staged, hash-verified GGUF/EVO artifact under
     * ENR-owned storage. The staged file is moved into
     * {@code modelsDir/<id>/<id>.<format>} only when the destination does not
     * already exist; an existing ENR registration is never overwritten. The
     * existing GGUF inspection and manifest format are reused, and a failed
     * registration cleans up only the artifacts created by this call.
     */
    public ModelManifest registerImportedArtifact(Path stagedFile, String requestedId, String format,
                                                  String expectedDigest, long expectedSizeBytes,
                                                  String source) throws IOException {
        return registerImportedArtifact(stagedFile, requestedId, format, expectedDigest,
                expectedSizeBytes, source, null);
    }

    /**
     * Registers an already staged, hash-verified GGUF/EVO artifact and persists
     * acquisition traceability metadata under {@code metadata.acquisition}.
     */
    public ModelManifest registerImportedArtifact(Path stagedFile, String requestedId, String format,
                                                  String expectedDigest, long expectedSizeBytes,
                                                  String source, JsonObject acquisitionMetadata)
            throws IOException {
        if (stagedFile == null || !Files.isRegularFile(stagedFile)) {
            throw new IllegalArgumentException("Staged artifact is not a regular file: " + stagedFile);
        }
        if (!"gguf".equals(format) && !"evo".equals(format)) {
            throw new IllegalArgumentException("Unsupported model format: " + format);
        }
        String id = sanitizeId(requestedId);
        if (id.isBlank()) {
            throw new IllegalArgumentException("Model id is required");
        }
        long size = Files.size(stagedFile);
        if (expectedSizeBytes > 0 && size != expectedSizeBytes) {
            throw new IOException("Staged artifact size mismatch for " + id + ": expected "
                    + expectedSizeBytes + ", actual " + size);
        }
        String actualDigest = Hashing.sha256Hex(stagedFile);
        if (expectedDigest != null && !expectedDigest.isBlank()
                && !actualDigest.equalsIgnoreCase(expectedDigest)) {
            throw new IOException("Staged artifact SHA-256 mismatch for " + id
                    + ": expected " + expectedDigest + ", actual " + actualDigest);
        }
        Path targetDir = config.modelsDir().resolve(id);
        Path targetFile = targetDir.resolve(id + "." + format);
        if (Files.exists(targetDir) || Files.exists(targetFile)) {
            throw new IllegalStateException("Model already installed: " + id);
        }
        Files.createDirectories(config.modelsDir());
        Files.createDirectories(targetDir);
        boolean manifestWritten = false;
        boolean targetCreated = false;
        try {
            try {
                Files.move(stagedFile, targetFile, StandardCopyOption.ATOMIC_MOVE);
                targetCreated = true;
            } catch (java.nio.file.AtomicMoveNotSupportedException e) {
                Files.copy(stagedFile, targetFile);
                targetCreated = true;
                Files.deleteIfExists(stagedFile);
            }
            JsonObject metadata = inspectIfGguf(format, targetFile);
            if (metadata == null) {
                metadata = new JsonObject();
            }
            if (acquisitionMetadata != null) {
                metadata.put("acquisition", acquisitionMetadata);
            }
            long now = System.currentTimeMillis();
            ModelManifest manifest = ModelManifest.owned(id, targetFile.getFileName().toString(),
                    format, actualDigest, size, source, now, targetDir, metadata, "ENR", now);
            manifest.write();
            manifestWritten = true;
            log.info("model-store", "Registered imported model " + id + " (" + actualDigest
                    + ", " + size + " bytes)");
            return manifest;
        } catch (IOException | RuntimeException e) {
            if (!manifestWritten) {
                try {
                    if (targetCreated && Files.isRegularFile(targetFile)
                            && !Files.isRegularFile(targetDir.resolve("manifest.json"))) {
                        Files.deleteIfExists(targetFile);
                    }
                    if (Files.isDirectory(targetDir)) {
                        try (Stream<Path> remaining = Files.list(targetDir)) {
                            if (remaining.findAny().isEmpty()) {
                                Files.deleteIfExists(targetDir);
                            }
                        } catch (IOException ignored) {
                            // preserve unexpected files; only our empty directory is removed
                        }
                    }
                } catch (IOException ignored) {
                    // best-effort cleanup of artifacts created by this call
                }
            }
            throw e;
        }
    }

    /** Finalizes a catalog download that landed in {@code finalFile}. */
    public ModelManifest registerDownload(String id, Path finalFile, String digest, long sizeBytes,
                                          String source) throws IOException {
        id = sanitizeId(id);
        Path targetDir = config.modelsDir().resolve(id);
        String fileName = id + "." + formatOf(finalFile);
        Path targetFile = targetDir.resolve(fileName);
        Files.createDirectories(targetDir);
        if (!Files.isSameFile(finalFile, targetFile)) {
            Files.move(finalFile, targetFile, StandardCopyOption.REPLACE_EXISTING);
        }
        String format = formatOf(finalFile);
        JsonObject metadata = inspectIfGguf(format, targetFile);
        long now = System.currentTimeMillis();
        ModelManifest manifest = ModelManifest.owned(id, fileName, format, digest,
                sizeBytes > 0 ? sizeBytes : Files.size(targetFile), source,
                now, targetDir, metadata, "ENR", now);
        manifest.write();
        log.info("model-store", "Registered downloaded model " + id + " (" + digest + ")");
        return manifest;
    }

    /**
     * Validates a newly registered GGUF artifact and extracts its metadata.
     * Non-GGUF formats (the native {@code .evo} container) carry no GGUF header
     * and are skipped. A corrupt or truncated GGUF fails the registration and
     * removes the orphaned artifact so it is never surfaced as an installed
     * model.
     */
    private static JsonObject inspectIfGguf(String format, Path targetFile) throws IOException {
        if (!"gguf".equals(format)) {
            return null;
        }
        try {
            return GgufInspector.inspect(targetFile);
        } catch (IOException e) {
            Files.deleteIfExists(targetFile);
            throw new IOException("Downloaded/imported file is not a valid GGUF: "
                    + e.getMessage(), e);
        }
    }

    /** Removes an installed model (files + manifest). */
    public void remove(String id) throws IOException {
        remove(id, false);
    }

    /**
     * Removes a model. Managed models (under {@code modelsDir}) delete their
     * directory. Externally discovered models require {@code force}: only the
     * model artifact (and a co-located manifest for this id) is deleted, never
     * the whole source directory, so unrelated files remain untouched.
     */
    public void remove(String id, boolean force) throws IOException {
        StoredModel model = find(id);
        if (model == null) {
            throw new IllegalArgumentException("Model not installed: " + id);
        }
        Path modelsDir = config.modelsDir().toAbsolutePath().normalize();
        Path dir = model.manifest().directory();
        boolean managed = dir != null
                && dir.toAbsolutePath().normalize().startsWith(modelsDir);
        if (managed) {
            try (Stream<Path> walk = Files.walk(dir)) {
                for (Path path : walk.sorted(Comparator.reverseOrder()).toList()) {
                    Files.deleteIfExists(path);
                }
            }
            log.info("model-store", "Removed model " + id);
            return;
        }
        if (!force) {
            throw new IllegalStateException("Refusing to remove externally discovered model: " + id
                    + " (use force to delete the source artifact)");
        }
        boolean deleted = false;
        Path file = model.manifest().modelFile();
        if (file != null && Files.isRegularFile(file)) {
            Files.delete(file);
            deleted = true;
        }
        if (dir != null) {
            Path manifestFile = dir.resolve("manifest.json");
            if (Files.isRegularFile(manifestFile)) {
                ModelManifest externalManifest = ModelManifest.read(dir);
                if (externalManifest != null && id.equals(externalManifest.id())) {
                    Files.deleteIfExists(manifestFile);
                    deleted = true;
                }
            }
        }
        log.info("model-store", "Removed external model " + id
                + (deleted ? " (source artifact deleted)" : " (artifact already absent)"));
    }

    /**
     * Removes the ENR registry entry (the {@code manifest.json}) for a managed
     * model while preserving the model files on disk. Externally discovered
     * models (Ollama/local-scan) have no ENR registry entry and are rejected.
     */
    public void unregister(String id) throws IOException {
        StoredModel model = find(id);
        if (model == null) {
            throw new IllegalArgumentException("Model not installed: " + id);
        }
        Path modelsDir = config.modelsDir().toAbsolutePath().normalize();
        Path dir = model.manifest().directory();
        boolean managed = dir != null
                && dir.toAbsolutePath().normalize().startsWith(modelsDir);
        if (!managed) {
            throw new IllegalStateException("Model is externally discovered and has no ENR registry entry: "
                    + id);
        }
        Path manifestFile = dir.resolve("manifest.json");
        if (!Files.isRegularFile(manifestFile)) {
            throw new IllegalStateException("No ENR registry entry for model: " + id);
        }
        Files.delete(manifestFile);
        log.info("model-store", "Unregistered model " + id + " (files preserved)");
    }

    /** Verifies the artifact against the recorded digest. */
    public boolean verify(String id) {
        StoredModel model = find(id);
        if (model == null) {
            throw new IllegalArgumentException("Model not installed: " + id);
        }
        Path file = model.manifest().modelFile();
        if (!Files.isRegularFile(file)) {
            return false;
        }
        String digest = model.manifest().digest();
        if (digest == null || digest.isBlank()) {
            return false;
        }
        try {
            JsonObject meta = model.manifest().metadata();
            JsonArray shards = meta == null ? null : meta.getArray("shards");
            if (shards != null) {
                Path dir = model.manifest().directory();
                for (int i = 0; i < shards.size(); i++) {
                    JsonObject shard = shards.getObject(i);
                    if (shard == null) {
                        continue;
                    }
                    String name = shard.getString("file", "");
                    if (name.isBlank() || name.contains("..") || name.contains("/")
                            || name.contains("\\")) {
                        return false;
                    }
                    Path shardFile = dir.resolve(name);
                    if (!Files.isRegularFile(shardFile)) {
                        return false;
                    }
                    String expected = shard.getString("digest", "");
                    if (!expected.isBlank()
                            && !expected.equalsIgnoreCase(Hashing.sha256Hex(shardFile))) {
                        return false;
                    }
                    long expectedSize = shard.getLong("size_bytes", -1);
                    if (expectedSize >= 0 && Files.size(shardFile) != expectedSize) {
                        return false;
                    }
                }
                return true;
            }
            return digest.equals(Hashing.sha256Hex(file));
        } catch (IOException e) {
            log.warn("model-store", "Verification read failed for " + id + ": " + e.getMessage());
            return false;
        }
    }

    public JsonObject toJson() {
        JsonObject root = new JsonObject();
        JsonArray models = new JsonArray();
        for (StoredModel model : list()) {
            JsonObject obj = model.manifest().toJson();
            obj.put("artifact_present", model.artifactPresent());
            models.add(obj);
        }
        root.put("models", models);
        root.put("models_dir", config.modelsDir().toString());
        return root;
    }

    private List<Path> discoverBareFiles() {
        List<Path> found = new ArrayList<>();
        for (Path dir : config.modelDirectories()) {
            if (!Files.isDirectory(dir)) {
                continue;
            }
            try (Stream<Path> stream = Files.list(dir)) {
                stream.filter(Files::isRegularFile)
                        .filter(p -> {
                            String name = p.getFileName().toString().toLowerCase(Locale.ROOT);
                            return name.endsWith(".evo") || name.endsWith(".gguf");
                        })
                        .sorted()
                        .forEach(found::add);
            } catch (IOException e) {
                log.warn("model-store", "Failed to scan model directory " + dir + ": " + e.getMessage());
            }
        }
        return found;
    }

    public static String idFromFileName(String fileName) {
        int dot = fileName.lastIndexOf('.');
        return dot > 0 ? fileName.substring(0, dot) : fileName;
    }

    public static String formatOf(Path path) {
        String name = path.getFileName().toString().toLowerCase(Locale.ROOT);
        if (name.endsWith(".gguf")) {
            return "gguf";
        }
        if (name.endsWith(".evo")) {
            return "evo";
        }
        return "";
    }

    public static String sanitizeId(String id) {
        String clean = id.replaceAll("[^A-Za-z0-9._:-]", "-");
        return clean.isBlank() ? "model" : clean;
    }

    private static long safeSize(Path file) {
        try {
            return Files.size(file);
        } catch (IOException e) {
            return -1;
        }
    }

    private static long safeMtime(Path file) {
        try {
            return Files.getLastModifiedTime(file).toMillis();
        } catch (IOException e) {
            return 0;
        }
    }
}
