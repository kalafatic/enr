package ai.enr.manager.migration;

import ai.enr.compute.DeviceInfo;
import ai.enr.compute.DeviceType;
import ai.enr.core.io.Hashing;
import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.inference.sample.SamplingConfig;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.EnrManager;
import ai.enr.manager.logs.LogBuffer;
import ai.enr.manager.store.ModelManifest;
import ai.enr.manager.store.ModelStore;
import ai.enr.runtime.EnrRuntime;
import ai.enr.runtime.ModelInstance;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.FileStore;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.attribute.PosixFilePermission;
import java.security.MessageDigest;
import java.time.Instant;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * Transactional coordinator for adopting locally installed Ollama models into
 * ENR: Discover → Unload Ollama → Import into ENR → Register → Validate → Delete
 * from Ollama (MOVE_AFTER_VERIFICATION) or retain Ollama (COPY_ONLY).
 *
 * <p>All persistent state lives in {@link ModelMigrationJournal}; every step is
 * idempotent enough to resume after an ENR restart. The original Ollama model is
 * never deleted until the imported ENR model has passed compatibility checks,
 * deterministic native inference, clean unload and ENR registration/hash
 * verification. Failed imports roll back only artifacts created by the failed
 * migration and never overwrite an existing ENR model.</p>
 */
public final class ModelMigrationCoordinator implements AutoCloseable {

    /**
     * Optional lifecycle observation points. The production coordinator uses a
     * no-op hook; tests use it to simulate interrupted or failed stages without
     * altering the production state machine.
     */
    public interface Hook {
        default void beforeUnload(ModelMigrationJournalEntry entry) {}
        default void beforeImport(ModelMigrationJournalEntry entry) {}
        default void beforeRegister(ModelMigrationJournalEntry entry) {}
        default void beforeValidation(ModelMigrationJournalEntry entry) {}
        default void beforeInference(ModelMigrationJournalEntry entry, ModelInstance instance) {}
        default void beforeOllamaDelete(ModelMigrationJournalEntry entry) {}
    }

    private static final Hook NOOP_HOOK = new Hook() { };

    private static final int COPY_BUFFER = 8 << 20;
    private static final String IMPORT_SOURCE_PREFIX = "import:ollama:";
    private static final String STAGING_DIR = ".imports";

    private final EnrManager manager;
    private final EnrConfig config;
    private final ModelStore store;
    private final EnrRuntime runtime;
    private final LogBuffer log;
    private final OllamaApiClient ollama;
    private final OllamaArtifactResolver resolver;
    private final ModelCompatibilityValidator validator;
    private final ModelMigrationJournal journal;
    private final Hook hook;
    private final ExecutorService executor = Executors.newVirtualThreadPerTaskExecutor();
    private final Map<String, Future<?>> running = new ConcurrentHashMap<>();
    private final Object startLock = new Object();

    public ModelMigrationCoordinator(EnrManager manager) {
        this(manager,
                new OllamaApiClient(ollamaEndpoint(manager)),
                new OllamaArtifactResolver(manager.config()),
                new ModelCompatibilityValidator(),
                new ModelMigrationJournal(manager.config().dataDir(), manager.logBuffer()));
    }

    /** Injectable constructor used by deterministic tests (e.g. fixed CUDA availability). */
    public ModelMigrationCoordinator(EnrManager manager, OllamaApiClient ollama,
                                     OllamaArtifactResolver resolver,
                                     ModelCompatibilityValidator validator,
                                     ModelMigrationJournal journal) {
        this(manager, ollama, resolver, validator, journal, NOOP_HOOK);
    }

    public ModelMigrationCoordinator(EnrManager manager, OllamaApiClient ollama,
                                     OllamaArtifactResolver resolver,
                                     ModelCompatibilityValidator validator,
                                     ModelMigrationJournal journal, Hook hook) {
        this.manager = manager;
        this.config = manager.config();
        this.store = manager.store();
        this.runtime = manager.runtime();
        this.log = manager.logBuffer();
        this.ollama = ollama;
        this.resolver = resolver;
        this.validator = validator;
        this.journal = journal;
        this.hook = hook == null ? NOOP_HOOK : hook;
    }

    private static String ollamaEndpoint(EnrManager manager) {
        JsonObject providers = manager.config().modelProviders();
        if (providers != null) {
            String endpoint = providers.getString("ollama.endpoint", "");
            if (!endpoint.isBlank()) {
                return endpoint;
            }
        }
        return manager.backendManager().endpoint();
    }

    public OllamaApiClient ollamaClient() {
        return ollama;
    }

    public OllamaArtifactResolver artifactResolver() {
        return resolver;
    }

    public ModelCompatibilityValidator compatibilityValidator() {
        return validator;
    }

    public ModelMigrationJournal journal() {
        return journal;
    }

    public EnrConfig config() {
        return config;
    }

    public Path stagingDirectory() {
        return config.modelsDir().resolve(STAGING_DIR).toAbsolutePath().normalize();
    }

    /** Read-only discovery of local Ollama models for the Web/RCP UI. */
    public JsonObject discover() {
        OllamaModelDiscoveryService discovery = new OllamaModelDiscoveryService(
                ollama, resolver, validator, config, store);
        return discovery.discover();
    }

    public List<JsonObject> listMigrations() {
        List<JsonObject> out = new ArrayList<>();
        for (ModelMigrationJournalEntry entry : journal.list()) {
            out.add(entry.toJson());
        }
        return out;
    }

    public JsonObject getMigration(String id) {
        return journal.require(id).toJson();
    }

    public List<JsonObject> resumableMigrations() {
        List<JsonObject> out = new ArrayList<>();
        for (ModelMigrationJournalEntry entry : journal.resumable()) {
            out.add(entry.toJson());
        }
        return out;
    }

    // ------------------------------------------------------------ public operations

    /**
     * Starts an asynchronous migration and returns its journal snapshot. If a
     * completed migration already exists for the same tag and mode it is returned
     * unchanged (idempotent retry). If an in-progress migration exists for the same
     * tag it is returned and resumed instead of starting a duplicate.
     */
    public JsonObject startMigration(String modelName, String mode) {
        String migrationMode = normalizeMode(mode);
        String model = requireModel(modelName);
        synchronized (startLock) {
            Optional<ModelMigrationJournalEntry> completed = journal.completedFor(model, migrationMode);
            if (completed.isPresent()
                    && (completed.get().enrModelId == null || completed.get().enrModelId.isBlank()
                    || store.findManaged(completed.get().enrModelId) != null)) {
                return completed.get().toJson();
            }
            Optional<ModelMigrationJournalEntry> active = journal.activeFor(model);
            if (active.isPresent()) {
                ModelMigrationJournalEntry entry = active.get();
                submit(entry.id);
                return entry.toJson();
            }
            String id = UUID.randomUUID().toString();
            ModelMigrationJournalEntry entry = ModelMigrationJournalEntry.create(id, model, migrationMode);
            entry.enrModelId = ModelStore.sanitizeId(model);
            entry.enrTargetPath = finalModelPath(entry.enrModelId).toString();
            journal.save(entry);
            submit(id);
            return entry.toJson();
        }
    }

    /** Synchronous helper (used by tests and CLI-style callers). */
    public JsonObject migrateSync(String modelName, String mode) {
        String migrationMode = normalizeMode(mode);
        String model = requireModel(modelName);
        synchronized (startLock) {
            Optional<ModelMigrationJournalEntry> completed = journal.completedFor(model, migrationMode);
            if (completed.isPresent()
                    && (completed.get().enrModelId == null || completed.get().enrModelId.isBlank()
                    || store.findManaged(completed.get().enrModelId) != null)) {
                return completed.get().toJson();
            }
            Optional<ModelMigrationJournalEntry> active = journal.activeFor(model);
            String id;
            if (active.isPresent()) {
                id = active.get().id;
            } else {
                id = UUID.randomUUID().toString();
                ModelMigrationJournalEntry entry = ModelMigrationJournalEntry.create(id, model, migrationMode);
                entry.enrModelId = ModelStore.sanitizeId(model);
                entry.enrTargetPath = finalModelPath(entry.enrModelId).toString();
                journal.save(entry);
            }
            runMigration(id);
            return journal.require(id).toJson();
        }
    }

    public JsonObject recover(String id) {
        ModelMigrationJournalEntry entry = journal.require(id);
        submit(id);
        return entry.toJson();
    }

    public JsonObject recoverSync(String id) {
        ModelMigrationJournalEntry entry = journal.require(id);
        if (entry.state != MigrationState.COMPLETED) {
            runMigration(id);
        }
        return journal.require(id).toJson();
    }

    public List<JsonObject> recoverPendingSync() {
        for (ModelMigrationJournalEntry entry : journal.resumable()) {
            runMigration(entry.id);
        }
        return listMigrations();
    }

    public List<JsonObject> recoverPending() {
        for (ModelMigrationJournalEntry entry : journal.resumable()) {
            submit(entry.id);
        }
        return listMigrations();
    }

    private void submit(String id) {
        Future<?> existing = running.get(id);
        if (existing != null && !existing.isDone()) {
            return;
        }
        Future<?> future = executor.submit(() -> {
            try {
                runMigration(id);
            } finally {
                running.remove(id);
            }
        });
        running.put(id, future);
    }

    private static String normalizeMode(String mode) {
        if (mode == null || mode.isBlank()) {
            return ModelMigrationJournalEntry.MODE_MOVE;
        }
        String m = mode.strip().toUpperCase(java.util.Locale.ROOT);
        if (!ModelMigrationJournalEntry.MODE_MOVE.equals(m)
                && !ModelMigrationJournalEntry.MODE_COPY.equals(m)) {
            throw new IllegalArgumentException("Unsupported migration mode: " + mode
                    + " (expected MOVE_AFTER_VERIFICATION or COPY_ONLY)");
        }
        return m;
    }

    private static String requireModel(String modelName) {
        if (modelName == null || modelName.isBlank()) {
            throw new IllegalArgumentException("Model name/tag is required");
        }
        return modelName.strip();
    }

    private Path finalModelPath(String id) {
        return config.modelsDir().resolve(id).resolve(id + ".gguf");
    }

    // ------------------------------------------------------------ state machine

    private void runMigration(String id) {
        ModelMigrationJournalEntry entry = journal.require(id);
        try {
            switch (entry.state) {
                case DISCOVERING, DISCOVERED -> discoveryStep(entry, true);
                case UNLOADING_OLLAMA, OLLAMA_UNLOADED -> unloadStep(entry, true);
                case IMPORTING, IMPORTED -> importStep(entry, true);
                case REGISTERING -> registerStep(entry, true);
                case REGISTERED, VALIDATING -> validateStep(entry, true);
                case VALIDATED, DELETING_OLLAMA -> deleteOrCompleteStep(entry, true);
                case ROLLBACK_REQUIRED -> completeRollback(entry);
                case COMPLETED -> {
                    // idempotent no-op
                }
                default -> {
                    // failure state: never automatically retry destructive steps
                }
            }
        } catch (MigrationAbort abort) {
            // failure state already persisted by the failing step
        } catch (Exception e) {
            String message = e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage();
            log.error("migrations", "Unexpected migration failure for " + entry.id + ": " + message);
            try {
                if (entry.createdEnrRegistration && entry.state != MigrationState.VALIDATED
                        && entry.state != MigrationState.DELETING_OLLAMA
                        && entry.state != MigrationState.COMPLETED) {
                    rollbackCreatedArtifacts(entry, MigrationState.FAILED_VALIDATION,
                            "Unexpected migration failure: " + message, message);
                } else {
                    entry.fail(failureStateFor(entry.state), "Unexpected migration failure", message);
                    persist(entry);
                }
            } catch (Exception rollbackError) {
                entry.fail(MigrationState.ROLLBACK_REQUIRED,
                        "Migration failed and rollback cleanup failed: " + rollbackError.getMessage(),
                        message);
                persist(entry);
            }
        }
    }

    private MigrationState failureStateFor(MigrationState state) {
        if (state == null) {
            return MigrationState.FAILED_DISCOVERY;
        }
        return switch (state) {
            case DISCOVERING, DISCOVERED -> MigrationState.FAILED_DISCOVERY;
            case UNLOADING_OLLAMA, OLLAMA_UNLOADED -> MigrationState.FAILED_UNLOAD;
            case IMPORTING, IMPORTED -> MigrationState.FAILED_IMPORT;
            case REGISTERING, REGISTERED -> MigrationState.FAILED_REGISTRATION;
            case VALIDATING, VALIDATED -> MigrationState.FAILED_VALIDATION;
            case DELETING_OLLAMA -> MigrationState.FAILED_OLLAMA_DELETE;
            default -> MigrationState.FAILED_VALIDATION;
        };
    }

    private void persist(ModelMigrationJournalEntry entry) {
        entry.touch();
        journal.save(entry);
    }

    private static final class MigrationAbort extends RuntimeException {
        MigrationAbort(String message) {
            super(message);
        }
    }

    // ------------------------------------------------------------ step 1: discovery

    private void discoveryStep(ModelMigrationJournalEntry entry, boolean continueFlow) {
        if (entry.state == MigrationState.DISCOVERING) {
            entry.detail = "Discovering Ollama model and manifest/blob layout";
            persist(entry);
            List<OllamaApiClient.InstalledModel> installed;
            try {
                installed = ollama.listInstalled();
            } catch (Exception e) {
                failWithRollback(entry, MigrationState.FAILED_DISCOVERY,
                        "Cannot list installed Ollama models", message(e));
                throw new MigrationAbort("discovery failed");
            }
            OllamaApiClient.InstalledModel model = null;
            for (OllamaApiClient.InstalledModel m : installed) {
                if (OllamaApiClient.sameModel(m.name(), entry.ollamaModel)) {
                    model = m;
                    break;
                }
            }
            if (model == null) {
                failWithRollback(entry, MigrationState.FAILED_DISCOVERY,
                        "Selected Ollama model is not installed",
                        "Model '" + entry.ollamaModel + "' is not present in Ollama /api/tags");
                throw new MigrationAbort("model not installed");
            }
            // Use the authoritative installed tag name from /api/tags for exact-tag
            // deletion and identity checks (e.g. "model" resolves to "model:latest").
            entry.ollamaModel = model.name();
            OllamaArtifactResolver.Resolution resolution = resolver.resolve(entry.ollamaModel);
            if (!resolution.supportedLayout()) {
                entry.sourceArtifact = resolution.toJson();
                failWithRollback(entry, MigrationState.FAILED_DISCOVERY,
                        resolution.status(), resolution.reason());
                throw new MigrationAbort("artifact layout unsupported");
            }
            String expectedDigest = resolution.weightDigest();
            String actualSha;
            try {
                actualSha = Hashing.sha256Hex(resolution.weightBlob());
            } catch (IOException e) {
                failWithRollback(entry, MigrationState.FAILED_DISCOVERY,
                        "Cannot calculate source artifact SHA-256", message(e));
                throw new MigrationAbort("source hash failed");
            }
            if (!expectedDigest.isBlank() && !expectedDigest.equalsIgnoreCase(actualSha)) {
                entry.sourceSha256 = actualSha;
                entry.sourceSizeBytes = resolution.weightSizeBytes();
                failWithRollback(entry, MigrationState.FAILED_INTEGRITY,
                        "Source artifact SHA-256 does not match Ollama manifest digest",
                        "manifest_digest=" + expectedDigest + " actual_sha256=" + actualSha);
                throw new MigrationAbort("source digest mismatch");
            }
            entry.sourceSha256 = actualSha;
            entry.sourceSizeBytes = resolution.weightSizeBytes();
            JsonObject source = resolution.toJson();
            source.put("ollama_digest", model.digest());
            source.put("ollama_size_bytes", model.sizeBytes());
            source.put("ollama_modified_at", model.modifiedAt());
            source.put("ollama_family", model.family());
            source.put("ollama_quantization", model.quantization());
            source.put("ollama_tag_digest", model.digest());
            try {
                source.put("manifest_sha256", Hashing.sha256Hex(resolution.manifestPath()));
            } catch (IOException ignored) {
                source.put("manifest_sha256", "");
            }
            entry.sourceArtifact = source;

            String id = entry.enrModelId == null || entry.enrModelId.isBlank()
                    ? ModelStore.sanitizeId(entry.ollamaModel) : entry.enrModelId;
            entry.enrModelId = id;
            entry.enrTargetPath = finalModelPath(id).toString();

            // Never overwrite an existing ENR registration.
            ModelStore.StoredModel byId = store.findManaged(id);
            if (byId != null) {
                failWithRollback(entry, MigrationState.FAILED_REGISTRATION,
                        "Model id already registered in ENR",
                        "Existing ENR registration '" + id + "' at "
                                + byId.manifest().modelFile() + " will not be overwritten");
                throw new MigrationAbort("existing ENR id");
            }
            ModelStore.StoredModel byDigest = store.findManagedByDigest(entry.sourceSha256);
            if (byDigest != null) {
                failWithRollback(entry, MigrationState.FAILED_REGISTRATION,
                        "Model artifact already registered in ENR",
                        "Same SHA-256 is already registered under ENR id '" + byDigest.id()
                                + "'; refusing duplicate import");
                throw new MigrationAbort("existing ENR digest");
            }
            Path targetDir = config.modelsDir().resolve(id);
            if (Files.exists(targetDir)) {
                failWithRollback(entry, MigrationState.FAILED_REGISTRATION,
                        "ENR target directory already exists",
                        "Refusing to overwrite " + targetDir);
                throw new MigrationAbort("target exists");
            }
            String storageProblem = checkStoragePreflight(entry.sourceSizeBytes);
            if (storageProblem != null) {
                failWithRollback(entry, MigrationState.FAILED_IMPORT,
                        "Import storage preflight failed", storageProblem);
                throw new MigrationAbort("storage preflight failed");
            }
            entry.transition(MigrationState.DISCOVERED,
                    "Discovered standalone GGUF artifact (" + entry.sourceSizeBytes
                            + " bytes, sha256 " + entry.sourceSha256 + ")");
            persist(entry);
        }
        if (!continueFlow) {
            return;
        }
        unloadStep(entry, true);
    }

    private String checkStoragePreflight(long sourceSize) {
        Path modelsDir = config.modelsDir().toAbsolutePath().normalize();
        Path probe = modelsDir;
        while (probe != null && !Files.exists(probe)) {
            probe = probe.getParent();
        }
        if (probe == null) {
            return "Cannot resolve filesystem for models directory " + modelsDir;
        }
        try {
            FileStore store = Files.getFileStore(probe);
            long usable = store.getUsableSpace();
            long required = sourceSize + (1L << 20);
            if (usable > 0 && usable < required) {
                return "Insufficient disk space in " + modelsDir + ": usable=" + usable
                        + " bytes, required>=" + required + " bytes";
            }
        } catch (IOException e) {
            return "Cannot query free space for " + modelsDir + ": " + e.getMessage();
        }
        try {
            Files.createDirectories(modelsDir);
        } catch (IOException e) {
            return "Cannot create ENR models directory " + modelsDir + ": " + e.getMessage();
        }
        if (!Files.isDirectory(modelsDir) || !Files.isWritable(modelsDir)) {
            return "ENR models directory is not writable: " + modelsDir;
        }
        try {
            Set<PosixFilePermission> perms = Files.getPosixFilePermissions(modelsDir);
            if (!perms.contains(PosixFilePermission.OWNER_WRITE)) {
                return "ENR models directory lacks owner write permission: " + modelsDir;
            }
        } catch (UnsupportedOperationException | IOException ignored) {
            // non-POSIX filesystem: Files.isWritable check above is authoritative
        }
        return null;
    }

    // ------------------------------------------------------------ step 2: Ollama unload

    private void unloadStep(ModelMigrationJournalEntry entry, boolean continueFlow) {
        if (entry.state == MigrationState.OLLAMA_UNLOADED) {
            if (continueFlow) {
                importStep(entry, true);
            }
            return;
        }
        entry.transition(MigrationState.UNLOADING_OLLAMA,
                "Unloading selected Ollama model '" + entry.ollamaModel + "' only");
        persist(entry);
        try {
            hook.beforeUnload(entry);
            List<OllamaApiClient.RunningModel> before = ollama.listRunning();
            List<String> otherRunning = new ArrayList<>();
            boolean selectedRunning = false;
            for (OllamaApiClient.RunningModel r : before) {
                if (OllamaApiClient.sameModel(r.name(), entry.ollamaModel)
                        || OllamaApiClient.sameModel(r.model(), entry.ollamaModel)) {
                    selectedRunning = true;
                } else {
                    otherRunning.add(r.name());
                }
            }
            ollama.unload(entry.ollamaModel);
            if (ollama.isRunning(entry.ollamaModel)) {
                throw new IOException("Selected Ollama model is still running after unload");
            }
            entry.ollamaUnloaded = true;
            entry.sourceArtifact.put("ollama_was_running", selectedRunning);
            JsonArray other = new JsonArray();
            for (String name : otherRunning) {
                other.add(name);
            }
            entry.sourceArtifact.put("other_running_models", other);
            entry.transition(MigrationState.OLLAMA_UNLOADED,
                    "Ollama model unloaded and verified via /api/ps"
                            + (otherRunning.isEmpty() ? "" : "; other running models untouched: "
                            + String.join(", ", otherRunning)));
            persist(entry);
        } catch (Exception e) {
            failWithRollback(entry, MigrationState.FAILED_UNLOAD,
                    "Failed to unload selected Ollama model", message(e));
            throw new MigrationAbort("unload failed");
        }
        if (continueFlow) {
            importStep(entry, true);
        }
    }

    // ------------------------------------------------------------ step 3: copy import

    private void importStep(ModelMigrationJournalEntry entry, boolean continueFlow) {
        if (entry.state == MigrationState.IMPORTED) {
            String verification = verifyStagedCopy(entry);
            if (verification == null) {
                if (continueFlow) {
                    registerStep(entry, true);
                }
                return;
            }
            // Recovery can rebuild an absent/mismatched staging file from the
            // still-present original Ollama blob; never guesses or overwrites.
            if (Files.exists(stagedPath(entry.id))) {
                deleteStagedQuietly(entry);
            }
            entry.transition(MigrationState.IMPORTING,
                    "Re-importing staged artifact after recovery verification: " + verification);
            persist(entry);
        } else {
            entry.transition(MigrationState.IMPORTING,
                    "Copying Ollama blob into ENR-owned staging storage");
            persist(entry);
        }
        Path staged = stagedPath(entry.id);
        try {
            hook.beforeImport(entry);
            // Verify source identity has not changed since discovery.
            OllamaApiClient.InstalledModel current = null;
            for (OllamaApiClient.InstalledModel m : ollama.listInstalled()) {
                if (OllamaApiClient.sameModel(m.name(), entry.ollamaModel)) {
                    current = m;
                    break;
                }
            }
            String expectedTagDigest = entry.sourceArtifact.getString("ollama_digest", "");
            if (current == null) {
                failWithRollback(entry, MigrationState.FAILED_IMPORT,
                        "Source Ollama model disappeared before import",
                        "Selected model '" + entry.ollamaModel + "' is no longer listed");
                throw new MigrationAbort("source absent");
            }
            if (!expectedTagDigest.isBlank() && !expectedTagDigest.equalsIgnoreCase(current.digest())) {
                failWithRollback(entry, MigrationState.FAILED_INTEGRITY,
                        "Source Ollama model identity changed before import",
                        "Expected digest " + expectedTagDigest + ", now " + current.digest());
                throw new MigrationAbort("source identity changed");
            }
            OllamaArtifactResolver.Resolution resolution = resolver.resolve(entry.ollamaModel);
            if (!resolution.supportedLayout()) {
                failWithRollback(entry, MigrationState.FAILED_IMPORT,
                        resolution.status(), resolution.reason());
                throw new MigrationAbort("layout changed");
            }
            if (!resolution.weightDigest().equalsIgnoreCase(entry.sourceArtifact.getString("weight_digest", ""))
                    || resolution.weightSizeBytes() != entry.sourceSizeBytes) {
                failWithRollback(entry, MigrationState.FAILED_INTEGRITY,
                        "Source artifact identity changed before import",
                        "Manifest weight digest/size no longer matches discovery journal");
                throw new MigrationAbort("artifact identity changed");
            }
            String storageProblem = checkStoragePreflight(entry.sourceSizeBytes);
            if (storageProblem != null) {
                failWithRollback(entry, MigrationState.FAILED_IMPORT,
                        "Import storage preflight failed", storageProblem);
                throw new MigrationAbort("storage preflight failed");
            }
            Files.createDirectories(stagingDirectory());
            Files.deleteIfExists(staged);
            entry.stagedPath = staged.toString();
            persist(entry);
            String copiedSha = copyWithHash(resolution.weightBlob(), staged, entry);
            long copiedSize = Files.size(staged);
            if (copiedSize != entry.sourceSizeBytes) {
                deleteStagedQuietly(entry);
                failWithRollback(entry, MigrationState.FAILED_INTEGRITY,
                        "Copied artifact size mismatch",
                        "Expected " + entry.sourceSizeBytes + " bytes, copied " + copiedSize);
                throw new MigrationAbort("size mismatch");
            }
            // Verify destination SHA-256 against source SHA-256 from a fresh read.
            String destinationSha = Hashing.sha256Hex(staged);
            if (!copiedSha.equalsIgnoreCase(entry.sourceSha256)
                    || !destinationSha.equalsIgnoreCase(entry.sourceSha256)) {
                deleteStagedQuietly(entry);
                failWithRollback(entry, MigrationState.FAILED_INTEGRITY,
                        "Destination SHA-256 mismatch",
                        "source_sha256=" + entry.sourceSha256 + " copy_stream_sha=" + copiedSha
                                + " destination_sha256=" + destinationSha);
                throw new MigrationAbort("hash mismatch");
            }
            entry.destinationSha256 = destinationSha;
            entry.destinationSizeBytes = copiedSize;
            entry.progress(50);
            entry.transition(MigrationState.IMPORTED,
                    "Copied and verified staged artifact SHA-256=" + destinationSha);
            persist(entry);
        } catch (MigrationAbort abort) {
            throw abort;
        } catch (Exception e) {
            deleteStagedQuietly(entry);
            failWithRollback(entry, MigrationState.FAILED_IMPORT,
                    "Failed to copy model artifact into ENR storage", message(e));
            throw new MigrationAbort("copy failed");
        }
        if (continueFlow) {
            registerStep(entry, true);
        }
    }

    private String verifyStagedCopy(ModelMigrationJournalEntry entry) {
        Path staged = stagedPath(entry.id);
        if (!Files.isRegularFile(staged)) {
            return "staged file is missing";
        }
        try {
            long size = Files.size(staged);
            if (size != entry.sourceSizeBytes) {
                return "staged size mismatch: " + size + " vs " + entry.sourceSizeBytes;
            }
            String sha = Hashing.sha256Hex(staged);
            if (!sha.equalsIgnoreCase(entry.sourceSha256)) {
                return "staged SHA-256 mismatch: " + sha;
            }
            return null;
        } catch (IOException e) {
            return "cannot hash staged file: " + e.getMessage();
        }
    }

    private String copyWithHash(Path source, Path destination, ModelMigrationJournalEntry entry)
            throws IOException {
        MessageDigest digest = sha256();
        long total = Files.size(source);
        long copied = 0;
        long lastReported = -1;
        byte[] buffer = new byte[COPY_BUFFER];
        try (InputStream in = Files.newInputStream(source);
             OutputStream out = Files.newOutputStream(destination)) {
            int read;
            while ((read = in.read(buffer)) >= 0) {
                if (read == 0) {
                    continue;
                }
                out.write(buffer, 0, read);
                digest.update(buffer, 0, read);
                copied += read;
                int percent = total > 0 ? (int) Math.min(45, copied * 45 / total) : 0;
                if (percent != lastReported) {
                    lastReported = percent;
                    entry.progress(percent);
                    persist(entry);
                }
            }
            out.flush();
        } catch (IOException e) {
            Files.deleteIfExists(destination);
            throw e;
        }
        if (copied != total) {
            Files.deleteIfExists(destination);
            throw new IOException("Source read ended early: copied " + copied + " of " + total);
        }
        return hex(digest.digest());
    }

    // ------------------------------------------------------------ step 4: registration

    private void registerStep(ModelMigrationJournalEntry entry, boolean continueFlow) {
        hook.beforeRegister(entry);
        ModelStore.StoredModel existing = store.findManaged(entry.enrModelId);
        if (existing != null) {
            boolean ours = entry.createdEnrRegistration
                    || (existing.manifest().source() != null
                    && existing.manifest().source().equals(IMPORT_SOURCE_PREFIX + entry.ollamaModel));
            boolean digestMatches = entry.sourceSha256.equalsIgnoreCase(existing.manifest().digest());
            if (ours && digestMatches) {
                entry.createdEnrRegistration = true;
                entry.enrTargetPath = existing.manifest().modelFile().toString();
                entry.destinationSha256 = existing.manifest().digest();
                entry.destinationSizeBytes = existing.manifest().sizeBytes();
                if (entry.state != MigrationState.REGISTERED) {
                    entry.transition(MigrationState.REGISTERED,
                            "Recovered existing ENR registration for this migration");
                    persist(entry);
                }
                if (continueFlow) {
                    validateStep(entry, true);
                }
                return;
            }
            failWithRollback(entry, MigrationState.FAILED_REGISTRATION,
                    "ENR registration already exists", "Refusing to overwrite existing ENR model '"
                            + entry.enrModelId + "' at " + existing.manifest().modelFile());
            throw new MigrationAbort("existing registration");
        }
        Path staged = stagedPath(entry.id);
        if (!Files.isRegularFile(staged)) {
            failWithRollback(entry, MigrationState.FAILED_REGISTRATION,
                    "Staged artifact is missing before registration",
                    "Expected staged file " + staged);
            throw new MigrationAbort("staged missing");
        }
        String stagedProblem = verifyStagedCopy(entry);
        if (stagedProblem != null) {
            failWithRollback(entry, MigrationState.FAILED_INTEGRITY,
                    "Staged artifact failed integrity check before registration", stagedProblem);
            throw new MigrationAbort("staged integrity");
        }
        if (entry.state != MigrationState.REGISTERING) {
            entry.transition(MigrationState.REGISTERING,
                    "Registering staged artifact through ENR ModelStore");
            persist(entry);
        }
        try {
            ModelManifest manifest = store.registerImportedArtifact(staged, entry.enrModelId,
                    "gguf", entry.sourceSha256, entry.sourceSizeBytes,
                    IMPORT_SOURCE_PREFIX + entry.ollamaModel);
            entry.createdEnrRegistration = true;
            entry.enrModelId = manifest.id();
            entry.enrTargetPath = manifest.modelFile().toString();
            entry.destinationSha256 = manifest.digest();
            entry.destinationSizeBytes = manifest.sizeBytes();
            entry.stagedPath = "";
            String finalSha = Hashing.sha256Hex(manifest.modelFile());
            if (!finalSha.equalsIgnoreCase(entry.sourceSha256)) {
                rollbackCreatedArtifacts(entry, MigrationState.FAILED_INTEGRITY,
                        "Destination artifact SHA-256 changed after registration",
                        "expected=" + entry.sourceSha256 + " actual=" + finalSha);
                throw new MigrationAbort("final hash mismatch");
            }
            entry.destinationSha256 = finalSha;
            entry.progress(60);
            entry.transition(MigrationState.REGISTERED,
                    "Registered ENR model '" + entry.enrModelId + "' at "
                            + entry.enrTargetPath + " (sha256 " + finalSha + ")");
            persist(entry);
        } catch (MigrationAbort abort) {
            throw abort;
        } catch (Exception e) {
            deleteStagedQuietly(entry);
            failWithRollback(entry, MigrationState.FAILED_REGISTRATION,
                    "Failed to register imported artifact in ENR", message(e));
            throw new MigrationAbort("registration failed");
        }
        if (continueFlow) {
            validateStep(entry, true);
        }
    }

    // ------------------------------------------------------------ step 5: compatibility + runtime validation

    private void validateStep(ModelMigrationJournalEntry entry, boolean continueFlow) {
        if (entry.state == MigrationState.VALIDATED) {
            if (continueFlow) {
                deleteOrCompleteStep(entry, true);
            }
            return;
        }
        if (entry.state != MigrationState.VALIDATING) {
            entry.transition(MigrationState.VALIDATING,
                    "Validating architecture, tensor types, CUDA quantization, native inference and unload");
            persist(entry);
        }
        hook.beforeValidation(entry);
        ModelStore.StoredModel managed = store.findManaged(entry.enrModelId);
        if (managed == null || !managed.artifactPresent()) {
            rollbackCreatedArtifacts(entry, MigrationState.FAILED_VALIDATION,
                    "ENR registration/artifact missing during validation",
                    "Managed model not found or artifact missing for " + entry.enrModelId);
            throw new MigrationAbort("registration missing");
        }
        Path finalPath = managed.manifest().modelFile();
        entry.enrTargetPath = finalPath.toString();
        try {
            String sha = Hashing.sha256Hex(finalPath);
            if (!sha.equalsIgnoreCase(entry.sourceSha256)) {
                rollbackCreatedArtifacts(entry, MigrationState.FAILED_INTEGRITY,
                        "Imported ENR artifact SHA-256 mismatch during validation",
                        "expected=" + entry.sourceSha256 + " actual=" + sha);
                throw new MigrationAbort("hash mismatch validation");
            }
            entry.destinationSha256 = sha;
            entry.destinationSizeBytes = Files.size(finalPath);
        } catch (IOException e) {
            rollbackCreatedArtifacts(entry, MigrationState.FAILED_VALIDATION,
                    "Cannot verify imported ENR artifact", message(e));
            throw new MigrationAbort("hash read failed");
        }

        ModelCompatibilityValidator.Compatibility compatibility = validator.validate(
                finalPath, "gguf", config.preferredBackend(), config.allowCudaFallback());
        entry.compatibility = compatibility.toJson();
        persist(entry);
        if (!compatibility.supported()) {
            rollbackCreatedArtifacts(entry, MigrationState.FAILED_VALIDATION,
                    "Model compatibility validation failed: " + compatibility.status(),
                    compatibility.reason());
            throw new MigrationAbort("compatibility rejected");
        }

        JsonObject runtimeResult = new JsonObject();
        boolean requiresCuda = ModelCompatibilityValidator.CLASS_FULL_GPU.equals(compatibility.executionClass())
                || ModelCompatibilityValidator.CLASS_PARTIAL_GPU.equals(compatibility.executionClass());
        String backend = requiresCuda ? "cuda" : "cpu";
        ModelInstance instance = null;
        boolean inferencePassed = false;
        try {
            ModelInstance prior = runtime.models().get(entry.enrModelId);
            if (prior != null) {
                if (prior.path().toAbsolutePath().normalize().equals(finalPath.toAbsolutePath().normalize())) {
                    runtime.unloadModel(entry.enrModelId, false);
                } else {
                    throw new IllegalStateException("Model id '" + entry.enrModelId
                            + "' is already loaded from a different artifact: " + prior.path());
                }
            }
            instance = runtime.loadModel(finalPath, entry.enrModelId, backend);
            if (instance.state() != ModelInstance.State.READY) {
                throw new IllegalStateException("Loaded model state is " + instance.state());
            }
            DeviceInfo device = instance.backend().deviceInfo();
            boolean actualCuda = device.type() == DeviceType.CUDA && device.available();
            String executionPath = instance.executionPath();
            if (requiresCuda && !actualCuda) {
                throw new IllegalStateException("CUDA backend required by compatibility classification "
                        + compatibility.executionClass() + " but ENR loaded backend '"
                        + instance.backend().name() + "'; refusing silent CPU fallback");
            }
            if (requiresCuda && "cpu".equalsIgnoreCase(executionPath)) {
                throw new IllegalStateException("CUDA classification but execution path is cpu");
            }
            String actualClass;
            if (actualCuda) {
                actualClass = instance.fused() || "fused_cuda".equals(executionPath)
                        ? ModelCompatibilityValidator.CLASS_FULL_GPU
                        : ModelCompatibilityValidator.CLASS_PARTIAL_GPU;
            } else {
                actualClass = ModelCompatibilityValidator.CLASS_CPU_FALLBACK;
            }
            if (requiresCuda && ModelCompatibilityValidator.CLASS_CPU_FALLBACK.equals(actualClass)) {
                throw new IllegalStateException("CUDA verification failed (silent CPU fallback rejected)");
            }
            if (!requiresCuda && !ModelCompatibilityValidator.CLASS_CPU_FALLBACK.equals(actualClass)) {
                // Explicit CPU was requested; report actual backend honestly rather than fail.
                actualClass = actualCuda
                        ? (instance.fused() ? ModelCompatibilityValidator.CLASS_FULL_GPU
                        : ModelCompatibilityValidator.CLASS_PARTIAL_GPU)
                        : ModelCompatibilityValidator.CLASS_CPU_FALLBACK;
            }
            entry.compatibility.put("planned_execution_class", compatibility.executionClass());
            entry.compatibility.put("execution_class", actualClass);
            if (!actualClass.equals(compatibility.executionClass())) {
                entry.compatibility.put("classification_adjusted",
                        true);
                entry.compatibility.put("classification_adjustment_reason",
                        "Actual loaded execution path '" + executionPath + "' classified as "
                                + actualClass + " (not merely by loadability)");
            }

            ai.enr.loader.api.Architecture arch = instance.loadedModel().architecture();
            if (arch == null || arch.maxSeqLen() <= 0 || arch.vocabSize() <= 0
                    || arch.dModel() <= 0 || arch.numHeads() <= 0) {
                throw new IllegalStateException("Loaded model architecture/context configuration is invalid");
            }
            if (instance.tokenizer() == null) {
                throw new IllegalStateException("Loaded model tokenizer is unavailable");
            }
            runtimeResult.put("backend", instance.backend().name());
            runtimeResult.put("device_type", device.type().name());
            runtimeResult.put("device_name", device.name());
            runtimeResult.put("device_available", device.available());
            runtimeResult.put("execution_path", executionPath);
            runtimeResult.put("fused", instance.fused());
            runtimeResult.put("fallback_reason", instance.fusedFallbackReason() == null
                    ? "" : instance.fusedFallbackReason());
            runtimeResult.put("cuda_initialized", actualCuda);
            runtimeResult.put("architecture_family", arch.family());
            runtimeResult.put("context_length", arch.maxSeqLen());
            runtimeResult.put("vocab_size", arch.vocabSize());
            runtimeResult.put("num_blocks", arch.numBlocks());
            runtimeResult.put("num_heads", arch.numHeads());
            runtimeResult.put("planned_execution_class", compatibility.executionClass());
            runtimeResult.put("actual_execution_class", actualClass);

            // Deterministic native inference (greedy, fixed prompt/token budget).
            SamplingConfig deterministic = new SamplingConfig(0.0f, 1.0f, 1, 1.0f,
                    0.0f, 0.0f, 0L);
            String prompt = "token_4 token_5 token_6";
            EnrRuntime.InferenceOptions options = new EnrRuntime.InferenceOptions(
                    8, deterministic, Set.of(), null, 120);
            hook.beforeInference(entry, instance);
            long inferStart = System.currentTimeMillis();
            EnrRuntime.TextResult result = runtime.infer(entry.enrModelId, prompt, options, null);
            long inferMs = System.currentTimeMillis() - inferStart;
            runtimeResult.put("deterministic_prompt", prompt);
            runtimeResult.put("inference_ms", inferMs);
            runtimeResult.put("inference_reason", result.reason() == null ? "" : result.reason().name());
            runtimeResult.put("generated_tokens", result.generatedTokens());
            runtimeResult.put("prompt_tokens", result.promptTokens());
            runtimeResult.put("output_text", result.text() == null ? "" : result.text());
            runtimeResult.put("inference_failed", result.failed());
            if (result.error() != null) {
                runtimeResult.put("inference_error", result.error());
            }
            if (result.failed()) {
                throw new IllegalStateException("Deterministic native inference failed: "
                        + (result.error() == null ? result.reason() : result.error()));
            }
            if (result.generatedTokens() <= 0) {
                throw new IllegalStateException("Deterministic inference produced no tokens");
            }
            if (result.text() == null || result.text().strip().isEmpty()) {
                throw new IllegalStateException("Deterministic inference produced empty output");
            }
            inferencePassed = true;

            // Clean unload + VRAM reclamation verification.
            long vramBefore = instance.vramBytes();
            runtimeResult.put("vram_before_bytes", vramBefore);
            runtime.unloadModel(entry.enrModelId, false);
            if (runtime.models().get(entry.enrModelId) != null) {
                throw new IllegalStateException("Model still registered in ENR runtime after unload");
            }
            boolean closed = instance.awaitClosed(15_000);
            long vramAfter = instance.vramBytes();
            runtimeResult.put("unloaded", true);
            runtimeResult.put("closed", closed);
            runtimeResult.put("vram_after_bytes", vramAfter);
            if (!closed) {
                throw new IllegalStateException("Model backend did not close cleanly after unload");
            }
            if (vramAfter > 0) {
                throw new IllegalStateException("VRAM was not reclaimed after unload: "
                        + vramAfter + " bytes remain allocated");
            }
            runtimeResult.put("vram_reclaimed", true);

            // ENR registration remains valid and accessible after validation unload.
            ModelStore.StoredModel after = store.findManaged(entry.enrModelId);
            boolean registered = after != null && after.artifactPresent()
                    && entry.sourceSha256.equalsIgnoreCase(after.manifest().digest());
            runtimeResult.put("enr_registered", registered);
            JsonObject details;
            try {
                details = manager.modelDetails(entry.enrModelId);
                runtimeResult.put("enr_accessible", details != null
                        && entry.enrModelId.equals(details.getString("id", "")));
            } catch (Exception e) {
                runtimeResult.put("enr_accessible", false);
                runtimeResult.put("enr_access_error", message(e));
            }
            if (!registered || !runtimeResult.getBoolean("enr_accessible", false)) {
                throw new IllegalStateException("ENR registration/accessibility check failed after validation");
            }
            runtimeResult.put("inference_passed", inferencePassed);
            runtimeResult.put("passed", inferencePassed);
            runtimeResult.put("error", "");
            entry.runtimeValidation = runtimeResult;
            entry.progress(85);
            entry.transition(MigrationState.VALIDATED,
                    "Compatibility + runtime validation passed (" + actualClass + ", "
                            + result.generatedTokens() + " tokens, VRAM reclaimed)");
            persist(entry);
        } catch (Exception e) {
            runtimeResult.put("inference_passed", false);
            runtimeResult.put("passed", false);
            runtimeResult.put("error", message(e));
            entry.runtimeValidation = runtimeResult;
            // Ensure loaded model is released before rollback.
            try {
                if (runtime.models().get(entry.enrModelId) != null) {
                    runtime.unloadModel(entry.enrModelId, true);
                }
            } catch (Exception unloadError) {
                runtimeResult.put("cleanup_unload_error", message(unloadError));
            }
            persist(entry);
            if (instance != null && !instance.isClosed()) {
                try {
                    runtime.unloadModel(entry.enrModelId, true);
                    instance.awaitClosed(5_000);
                } catch (Exception ignored) {
                    // recorded in runtimeValidation cleanup below
                }
            }
            rollbackCreatedArtifacts(entry, MigrationState.FAILED_VALIDATION,
                    "Runtime validation failed: " + message(e), message(e));
            throw new MigrationAbort("runtime validation failed");
        }
        if (continueFlow) {
            deleteOrCompleteStep(entry, true);
        }
    }

    // ------------------------------------------------------------ step 6: delete or complete

    private void deleteOrCompleteStep(ModelMigrationJournalEntry entry, boolean continueFlow) {
        if (ModelMigrationJournalEntry.MODE_COPY.equals(entry.mode)) {
            completeCopyOnly(entry);
            return;
        }
        // MOVE_AFTER_VERIFICATION
        ModelStore.StoredModel managed = store.findManaged(entry.enrModelId);
        if (managed == null || !managed.artifactPresent()) {
            failKeepingEnr(entry, MigrationState.FAILED_VALIDATION,
                    "ENR registration missing before Ollama deletion",
                    "Refusing to delete Ollama model without a valid ENR registration");
            throw new MigrationAbort("registration missing before delete");
        }
        try {
            String finalSha = Hashing.sha256Hex(managed.manifest().modelFile());
            if (!finalSha.equalsIgnoreCase(entry.sourceSha256)) {
                failKeepingEnr(entry, MigrationState.FAILED_INTEGRITY,
                        "ENR artifact SHA-256 mismatch before Ollama deletion",
                        "expected=" + entry.sourceSha256 + " actual=" + finalSha);
                throw new MigrationAbort("hash mismatch before delete");
            }
        } catch (IOException e) {
            failKeepingEnr(entry, MigrationState.FAILED_VALIDATION,
                    "Cannot verify ENR artifact before Ollama deletion", message(e));
            throw new MigrationAbort("hash read before delete");
        }
        if (!entry.runtimeValidation.getBoolean("inference_passed",
                entry.runtimeValidation.getBoolean("passed", false))) {
            failKeepingEnr(entry, MigrationState.FAILED_VALIDATION,
                    "ENR inference validation is not recorded as passed",
                    "Refusing to delete Ollama model before successful ENR inference validation");
            throw new MigrationAbort("inference not validated");
        }

        List<OllamaApiClient.InstalledModel> installed;
        try {
            installed = ollama.listInstalled();
        } catch (Exception e) {
            failKeepingEnr(entry, MigrationState.FAILED_OLLAMA_DELETE,
                    "Cannot verify Ollama models before deletion", message(e));
            throw new MigrationAbort("ollama unavailable before delete");
        }
        OllamaApiClient.InstalledModel selected = null;
        List<String> othersBefore = new ArrayList<>();
        Map<String, String> otherDigests = new LinkedHashMap<>();
        for (OllamaApiClient.InstalledModel m : installed) {
            if (OllamaApiClient.sameModel(m.name(), entry.ollamaModel)) {
                selected = m;
            } else {
                othersBefore.add(m.name());
                otherDigests.put(m.name(), m.digest());
            }
        }
        String expectedOllamaDigest = entry.sourceArtifact.getString("ollama_digest", "");
        boolean alreadyDeleted = selected == null;
        if (!alreadyDeleted) {
            if (!expectedOllamaDigest.isBlank()
                    && !expectedOllamaDigest.equalsIgnoreCase(selected.digest())) {
                failKeepingEnr(entry, MigrationState.FAILED_INTEGRITY,
                        "Selected Ollama model identity changed during migration",
                        "Original digest " + expectedOllamaDigest + ", current " + selected.digest()
                                + "; ENR model preserved and Ollama model not deleted");
                throw new MigrationAbort("ollama identity changed");
            }
            OllamaArtifactResolver.Resolution currentResolution = resolver.resolve(entry.ollamaModel);
            if (!currentResolution.supportedLayout()
                    || !currentResolution.weightDigest().equalsIgnoreCase(
                    entry.sourceArtifact.getString("weight_digest", ""))) {
                failKeepingEnr(entry, MigrationState.FAILED_INTEGRITY,
                        "Selected Ollama artifact changed during migration",
                        "Refusing to delete a changed Ollama model; ENR model preserved");
                throw new MigrationAbort("ollama artifact changed");
            }
        }
        entry.transition(MigrationState.DELETING_OLLAMA,
                "ENR validated; deleting exact Ollama tag '" + entry.ollamaModel + "'");
        persist(entry);
        try {
            hook.beforeOllamaDelete(entry);
            if (!alreadyDeleted) {
                ollama.delete(entry.ollamaModel);
            }
            ollama.verifyDeleted(entry.ollamaModel);
            if (ollama.isRunning(entry.ollamaModel)) {
                throw new IOException("Deleted Ollama model is still listed by /api/ps");
            }
        } catch (Exception e) {
            entry.ollamaDeleted = false;
            entry.report = buildReport(entry, othersBefore, otherDigests, false,
                    "Ollama deletion failed; successfully imported ENR model preserved");
            failKeepingEnr(entry, MigrationState.FAILED_OLLAMA_DELETE,
                    "Ollama deletion failed; ENR model preserved", message(e));
            throw new MigrationAbort("ollama delete failed");
        }
        entry.ollamaDeleted = true;

        // Verify other Ollama models remain available after exact-tag deletion.
        List<String> missingOthers = new ArrayList<>();
        try {
            List<OllamaApiClient.InstalledModel> after = ollama.listInstalled();
            for (Map.Entry<String, String> expected : otherDigests.entrySet()) {
                boolean present = after.stream().anyMatch(m ->
                        OllamaApiClient.sameModel(m.name(), expected.getKey())
                                && expected.getValue().equalsIgnoreCase(m.digest()));
                if (!present) {
                    missingOthers.add(expected.getKey());
                }
            }
        } catch (Exception e) {
            missingOthers.add("verification-error: " + message(e));
        }
        if (!missingOthers.isEmpty()) {
            entry.report = buildReport(entry, othersBefore, otherDigests, false,
                    "Selected Ollama model deleted but other Ollama models verification failed: "
                            + String.join(", ", missingOthers));
            failKeepingEnr(entry, MigrationState.FAILED_OLLAMA_DELETE,
                    "Other Ollama models changed or missing after deletion",
                    "Unexpectedly missing/changed other Ollama models: "
                            + String.join(", ", missingOthers));
            throw new MigrationAbort("other models verification failed");
        }

        // Post-deletion: ENR model still registered and still loadable.
        JsonObject postDelete = postDeleteEnrLoadCheck(entry);
        entry.report = buildReport(entry, othersBefore, otherDigests,
                postDelete.getBoolean("passed", false),
                postDelete.getBoolean("passed", false)
                        ? "Migration completed; Ollama model tag deleted after ENR validation"
                        : "Ollama tag deleted but post-deletion ENR model load verification failed");
        entry.report.put("post_delete_enr_load", postDelete);
        entry.report.put("post_delete_enr_load_passed", postDelete.getBoolean("passed", false));
        if (!postDelete.getBoolean("passed", false)) {
            failKeepingEnr(entry, MigrationState.FAILED_VALIDATION,
                    "Post-deletion ENR model load verification failed; ENR model preserved",
                    postDelete.getString("error", "post-delete load check failed"));
            throw new MigrationAbort("post-delete enr load failed");
        }
        entry.progress(100);
        entry.transition(MigrationState.COMPLETED,
                "Migration completed: ENR model verified and Ollama tag deleted");
        persist(entry);
    }

    private void completeCopyOnly(ModelMigrationJournalEntry entry) {
        boolean stillInOllama = true;
        String note = "COPY_ONLY: original Ollama model retained";
        try {
            stillInOllama = ollama.listInstalled().stream()
                    .anyMatch(m -> OllamaApiClient.sameModel(m.name(), entry.ollamaModel));
        } catch (Exception e) {
            note += " (Ollama listing check failed: " + message(e) + ")";
        }
        entry.ollamaDeleted = false;
        entry.report = buildReport(entry, List.of(), Map.of(), false,
                stillInOllama ? note : "COPY_ONLY completed; Ollama model was not deleted by ENR but "
                        + "is no longer listed externally");
        entry.report.put("ollama_retained", stillInOllama);
        entry.progress(100);
        entry.transition(MigrationState.COMPLETED,
                stillInOllama ? "Migration completed (COPY_ONLY); Ollama model retained"
                        : "Migration completed (COPY_ONLY); Ollama model not modified by ENR");
        persist(entry);
    }

    private JsonObject postDeleteEnrLoadCheck(ModelMigrationJournalEntry entry) {
        JsonObject out = new JsonObject();
        String backend = entry.runtimeValidation.getString("backend",
                entry.runtimeValidation.getBoolean("cuda_initialized", false) ? "cuda" : "cpu");
        Path finalPath = Path.of(entry.enrTargetPath);
        ModelInstance instance = null;
        try {
            ModelStore.StoredModel managed = store.findManaged(entry.enrModelId);
            if (managed == null || !managed.artifactPresent()) {
                throw new IllegalStateException("ENR registration missing after Ollama deletion");
            }
            if (!entry.sourceSha256.equalsIgnoreCase(managed.manifest().digest())) {
                throw new IllegalStateException("ENR manifest digest changed after Ollama deletion");
            }
            if (runtime.models().get(entry.enrModelId) != null) {
                runtime.unloadModel(entry.enrModelId, false);
            }
            instance = runtime.loadModel(finalPath, entry.enrModelId, backend);
            if (instance.state() != ModelInstance.State.READY) {
                throw new IllegalStateException("Post-deletion load state is " + instance.state());
            }
            boolean cudaExpected = "cuda".equalsIgnoreCase(backend);
            DeviceInfo device = instance.backend().deviceInfo();
            if (cudaExpected && !(device.type() == DeviceType.CUDA && device.available())) {
                throw new IllegalStateException("Post-deletion load did not use CUDA backend");
            }
            out.put("backend", instance.backend().name());
            out.put("execution_path", instance.executionPath());
            out.put("architecture", instance.loadedModel().architecture().family());
            runtime.unloadModel(entry.enrModelId, false);
            boolean closed = instance.awaitClosed(15_000);
            long vramAfter = instance.vramBytes();
            out.put("closed", closed);
            out.put("vram_after_bytes", vramAfter);
            if (!closed || vramAfter > 0) {
                throw new IllegalStateException("Post-deletion unload did not reclaim resources");
            }
            ModelStore.StoredModel after = store.findManaged(entry.enrModelId);
            boolean stillRegistered = after != null && after.artifactPresent();
            out.put("enr_registered", stillRegistered);
            if (!stillRegistered) {
                throw new IllegalStateException("ENR registration missing after post-delete load");
            }
            out.put("passed", true);
            out.put("error", "");
        } catch (Exception e) {
            out.put("passed", false);
            out.put("error", message(e));
            try {
                if (runtime.models().get(entry.enrModelId) != null) {
                    runtime.unloadModel(entry.enrModelId, true);
                }
            } catch (Exception ignored) {
                // best effort cleanup; ENR registration is preserved
            }
        }
        return out;
    }

    private JsonObject buildReport(ModelMigrationJournalEntry entry, List<String> othersBefore,
                                   Map<String, String> otherDigests, boolean success, String note) {
        JsonObject report = new JsonObject();
        report.put("migration_id", entry.id);
        report.put("ollama_model", entry.ollamaModel);
        report.put("mode", entry.mode);
        report.put("success", success);
        report.put("note", note == null ? "" : note);
        report.put("source_sha256", entry.sourceSha256);
        report.put("destination_sha256", entry.destinationSha256);
        report.put("hashes_match", entry.sourceSha256.equalsIgnoreCase(entry.destinationSha256));
        report.put("source_size_bytes", entry.sourceSizeBytes);
        report.put("destination_size_bytes", entry.destinationSizeBytes);
        report.put("enr_model_id", entry.enrModelId);
        report.put("enr_target_path", entry.enrTargetPath);
        report.put("ollama_unloaded", entry.ollamaUnloaded);
        report.put("ollama_deleted", entry.ollamaDeleted);
        report.put("compatibility", entry.compatibility);
        report.put("runtime_validation", entry.runtimeValidation);
        JsonArray others = new JsonArray();
        for (String name : othersBefore) {
            others.add(name);
        }
        report.put("other_ollama_models_before", others);
        JsonObject otherDigestsJson = new JsonObject();
        for (Map.Entry<String, String> e : otherDigests.entrySet()) {
            otherDigestsJson.put(e.getKey(), e.getValue());
        }
        report.put("other_ollama_model_digests", otherDigestsJson);
        report.put("finished_at", Instant.now().toString());
        return report;
    }

    // ------------------------------------------------------------ rollback + failure helpers

    private void failWithRollback(ModelMigrationJournalEntry entry, MigrationState failure,
                                  String message, String errorDetail) {
        rollbackCreatedArtifacts(entry, failure, message, errorDetail);
    }

    private void failKeepingEnr(ModelMigrationJournalEntry entry, MigrationState failure,
                                String message, String errorDetail) {
        entry.fail(failure, message, errorDetail);
        persist(entry);
        log.error("migrations", "Migration " + entry.id + " failed at " + failure + ": " + message
                + (errorDetail == null || errorDetail.isBlank() ? "" : " — " + errorDetail));
    }

    private void rollbackCreatedArtifacts(ModelMigrationJournalEntry entry, MigrationState failure,
                                          String message, String errorDetail) {
        JsonObject rb = new JsonObject();
        rb.put("attempted", true);
        rb.put("performed", false);
        rb.put("removed_enr_registration", false);
        rb.put("removed_staged_file", false);
        rb.put("error", "");
        boolean cleanupFailed = false;
        try {
            if (entry.createdEnrRegistration && entry.enrModelId != null && !entry.enrModelId.isBlank()) {
                ModelStore.StoredModel managed = store.findManaged(entry.enrModelId);
                if (managed != null) {
                    boolean ours = managed.manifest().source() != null
                            && managed.manifest().source().equals(IMPORT_SOURCE_PREFIX + entry.ollamaModel)
                            && entry.sourceSha256.equalsIgnoreCase(managed.manifest().digest());
                    if (!ours) {
                        rb.put("skipped_existing_model", true);
                        rb.put("skip_reason", "Existing ENR model was not created by this migration");
                    } else {
                        if (runtime.models().get(entry.enrModelId) != null) {
                            try {
                                runtime.unloadModel(entry.enrModelId, true);
                            } catch (Exception ignored) {
                                // attempt store cleanup; if loaded path blocks deletion error reported
                            }
                        }
                        store.remove(entry.enrModelId);
                        rb.put("removed_enr_registration", true);
                        rb.put("removed_enr_path", managed.manifest().modelFile().toString());
                        entry.createdEnrRegistration = false;
                    }
                }
            }
            Path staged = stagedPath(entry.id);
            if (Files.isRegularFile(staged)) {
                Files.deleteIfExists(staged);
                rb.put("removed_staged_file", true);
                rb.put("removed_staged_path", staged.toString());
            }
            entry.stagedPath = "";
            rb.put("performed", true);
        } catch (Exception e) {
            cleanupFailed = true;
            rb.put("error", message(e));
        }
        entry.rollback = rb;
        if (cleanupFailed) {
            entry.fail(MigrationState.ROLLBACK_REQUIRED,
                    message + " (rollback cleanup failed)", errorDetail);
        } else {
            entry.fail(failure, message, errorDetail);
        }
        persist(entry);
        log.error("migrations", "Migration " + entry.id + " failed at " + failure + ": " + message
                + (errorDetail == null || errorDetail.isBlank() ? "" : " — " + errorDetail));
    }

    private void completeRollback(ModelMigrationJournalEntry entry) {
        // Retry only cleanup of artifacts created by this migration; never removes
        // existing ENR models. After cleanup, settle in a terminal failure state.
        JsonObject previous = entry.rollback == null ? new JsonObject() : entry.rollback;
        rollbackCreatedArtifacts(entry, MigrationState.FAILED_VALIDATION,
                entry.detail == null || entry.detail.isBlank()
                        ? "Rollback retry completed" : entry.detail,
                entry.error);
        if (entry.state == MigrationState.ROLLBACK_REQUIRED && previous.has("error")) {
            // keep ROLLBACK_REQUIRED when cleanup still cannot complete
            entry.rollback.put("retry_error", previous.getString("error", ""));
            entry.rollback.put("performed", false);
            persist(entry);
        }
    }

    private Path stagedPath(String migrationId) {
        return stagingDirectory().resolve(migrationId + ".gguf");
    }

    private void deleteStagedQuietly(ModelMigrationJournalEntry entry) {
        try {
            Path staged = stagedPath(entry.id);
            Path stagingDir = stagingDirectory();
            if (staged.toAbsolutePath().normalize().startsWith(stagingDir)) {
                Files.deleteIfExists(staged);
            }
        } catch (IOException ignored) {
            // best effort
        }
    }

    private static MessageDigest sha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (Exception e) {
            throw new IllegalStateException("SHA-256 unavailable", e);
        }
    }

    private static String hex(byte[] bytes) {
        StringBuilder sb = new StringBuilder(bytes.length * 2);
        for (byte b : bytes) {
            sb.append(Character.forDigit((b >> 4) & 0xF, 16));
            sb.append(Character.forDigit(b & 0xF, 16));
        }
        return sb.toString();
    }

    private static String message(Throwable e) {
        if (e == null) {
            return "";
        }
        return e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage();
    }

    @Override
    public void close() {
        executor.shutdownNow();
    }
}
