package ai.enr.manager.clean;

import ai.enr.core.io.Hashing;
import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.core.json.JsonValue;
import ai.enr.inference.session.InferenceSession;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.EnrManager;
import ai.enr.manager.config.EnrConfigurationService;
import ai.enr.manager.download.DownloadManager;
import ai.enr.manager.migration.MigrationState;
import ai.enr.manager.migration.ModelMigrationJournal;
import ai.enr.manager.migration.ModelMigrationJournalEntry;
import ai.enr.manager.models.DownloadStatus;
import ai.enr.manager.models.ModelManagementService;
import ai.enr.manager.provider.Provider;
import ai.enr.manager.provider.ProviderRegistry;
import ai.enr.manager.store.ModelManifest;
import ai.enr.manager.store.ModelStore;
import ai.enr.runtime.EnrRuntime;
import ai.enr.runtime.ModelInstance;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.stream.Stream;

/**
 * Unified CLEAN service for ENR-owned data.
 *
 * <p>Preview re-plans live state and persists a PREVIEW manifest under
 * {@code <dataDir>/clean/manifests/<operationId>.json}. Execute requires an
 * existing preview manifest and {@code confirm=true}, re-plans live state,
 * applies settings/model/cache removals idempotently, verifies the result and
 * writes the final manifest atomically.</p>
 *
 * <p>Settings retention keeps the 10 newest entries per applicable settings
 * sub-category. Authoritative timestamps are normalized by
 * {@link TimestampParser}: {@code updatedAt/updated_at}, then
 * {@code createdAt/created_at}, else 0 (epoch millis). Timestamps may be
 * ISO-8601 strings or epoch-millisecond numbers/strings.</p>
 *
 * <p>Model ownership is strict: only manifests with {@code owner="ENR"} whose
 * id matches the directory registration directly under {@code modelsDir} and
 * whose paths remain contained inside {@code modelsDir} without symlink escape
 * are ENR-owned. External/Ollama/local-scan and legacy unowned manifests are
 * preserved and reported as EXCLUDE. Manifests never include conversation
 * contents, model bytes or API keys/secrets.</p>
 */
public final class CleanupService {

    public static final String APPLICATION = "ENR";
    public static final int SETTINGS_RETENTION = 10;
    public static final int SCHEMA_VERSION = 1;

    public static final String CAT_SETTINGS = "SETTINGS";
    public static final String CAT_SESSIONS = "SESSIONS";
    public static final String CAT_CHATS = "CHATS";
    public static final String CAT_PROJECTS = "PROJECTS";
    public static final String CAT_REPOSITORY_REGISTRATIONS = "REPOSITORY_REGISTRATIONS";
    public static final String CAT_EVO_MODEL_REGISTRATIONS = "EVO_MODEL_REGISTRATIONS";
    public static final String CAT_EVO_MODEL_ARTIFACTS = "EVO_MODEL_ARTIFACTS";
    public static final String CAT_CACHES = "CACHES";

    public static final String SCOPE_GLOBAL = "GLOBAL";
    public static final String SCOPE_SETTINGS = "SETTINGS";
    public static final String SCOPE_SESSIONS_CHATS = "SESSIONS_CHATS";
    public static final String SCOPE_PROJECTS = "PROJECTS";
    public static final String SCOPE_REPOSITORIES = "REPOSITORIES";
    public static final String SCOPE_EVO_MODELS = "EVO_MODELS";

    private static final List<String> ALL_CATEGORIES = List.of(
            CAT_SETTINGS, CAT_SESSIONS, CAT_CHATS, CAT_PROJECTS,
            CAT_REPOSITORY_REGISTRATIONS, CAT_EVO_MODEL_REGISTRATIONS,
            CAT_EVO_MODEL_ARTIFACTS, CAT_CACHES);

    private static final Set<String> KNOWN_SCOPES = Set.of(
            SCOPE_GLOBAL, SCOPE_SETTINGS, SCOPE_SESSIONS_CHATS, SCOPE_PROJECTS,
            SCOPE_REPOSITORIES, SCOPE_EVO_MODELS);

    private static final long STALE_TEMP_MS = 60_000L;
    private static final long UNLOAD_CLOSE_TIMEOUT_MS = 15_000L;

    private enum Action {
        RETAIN, DELETE, BLOCK, EXCLUDE
    }

    private enum DeleteKind {
        NONE, CONFIG_REMOVE, CONFIG_BACKUP, PROVIDER_REMOVE, MODEL_REMOVE,
        DOWNLOAD_JOB_REMOVE, MIGRATION_JOURNAL_DELETE, FILE_DELETE,
        RUNTIME_SESSION_REMOVE
    }

    private static final class PlanItem {
        final String category;
        final String subCategory;
        final String id;
        final String location;
        final long sizeBytes;
        final long updatedAtMillis;
        final Action action;
        final String reason;
        DeleteKind kind = DeleteKind.NONE;
        String target = "";
        Path path;
        Path allowedRoot;
        String result = "";
        String failureReason = "";

        PlanItem(String category, String subCategory, String id, String location,
                 long sizeBytes, long updatedAtMillis, Action action, String reason) {
            this.category = category;
            this.subCategory = subCategory;
            this.id = id == null ? "" : id;
            this.location = location == null ? "" : location;
            this.sizeBytes = Math.max(0L, sizeBytes);
            this.updatedAtMillis = Math.max(0L, updatedAtMillis);
            this.action = action;
            this.reason = reason == null ? "" : reason;
        }
    }

    private static final class PlanCategory {
        final String category;
        final List<PlanItem> items = new ArrayList<>();

        PlanCategory(String category) {
            this.category = category;
        }
    }

    private static final class Plan {
        final String scope;
        final boolean force;
        final List<PlanCategory> categories = new ArrayList<>();
        String planHash = "";

        Plan(String scope) {
            this(scope, false);
        }

        Plan(String scope, boolean force) {
            this.scope = scope;
            this.force = force;
        }

        List<PlanItem> allItems() {
            List<PlanItem> out = new ArrayList<>();
            for (PlanCategory category : categories) {
                out.addAll(category.items);
            }
            return out;
        }
    }

    private static final class ModelCandidate {
        final ModelStore.StoredModel stored;
        final String id;
        final boolean enrOwnedValid;
        final String excludeReason;
        final long updatedAtMillis;
        final boolean artifactPresent;
        final Path artifactPath;
        final Path manifestPath;

        ModelCandidate(ModelStore.StoredModel stored, boolean enrOwnedValid,
                       String excludeReason, long updatedAtMillis, boolean artifactPresent,
                       Path artifactPath, Path manifestPath) {
            this.stored = stored;
            this.id = stored.id();
            this.enrOwnedValid = enrOwnedValid;
            this.excludeReason = excludeReason;
            this.updatedAtMillis = updatedAtMillis;
            this.artifactPresent = artifactPresent;
            this.artifactPath = artifactPath;
            this.manifestPath = manifestPath;
        }
    }

    private final EnrManager manager;
    private final EnrConfig config;
    private final EnrConfigurationService configuration;
    private final ModelStore store;
    private final ProviderRegistry providers;
    private final EnrRuntime runtime;
    private final ModelManagementService modelManagement;
    private final DownloadManager downloads;

    public CleanupService(EnrManager manager) {
        this.manager = manager;
        this.config = manager.config();
        this.configuration = manager.configuration();
        this.store = manager.store();
        this.providers = manager.providers();
        this.runtime = manager.runtime();
        this.modelManagement = manager.modelManagement();
        this.downloads = manager.downloads();
    }

    // ------------------------------------------------------------ public API

    /** Generates (and persists) a live CLEAN preview for the requested scope. */
    public JsonObject preview(String requestedScope) {
        String scope = normalizeScope(requestedScope == null || requestedScope.isBlank()
                ? SCOPE_GLOBAL : requestedScope);
        String operationId = UUID.randomUUID().toString();
        String generatedAt = Instant.now().toString();
        Plan plan = buildPlan(scope, false);
        plan.planHash = computePlanHash(plan);
        JsonObject preview = buildPreviewJson(operationId, generatedAt, plan);
        JsonObject manifest = buildManifest(operationId, scope, generatedAt, "PREVIEW", plan,
                false, countDeleteItems(plan));
        manifest.put("forceDelete", false);
        manifest.put("generatedAt", generatedAt);
        manifest.put("planHash", plan.planHash);
        manifest.put("categories", preview.getArray("categories"));
        writeManifest(operationId, manifest);
        return preview;
    }

    /**
     * Executes a previously previewed CLEAN operation. Requires an existing
     * manifest for {@code operationId}, {@code confirm == true}, and a matching
     * scope. Re-plans live state and is idempotent.
     */
    public JsonObject execute(String operationId, String requestedScope, boolean confirm) {
        return execute(operationId, requestedScope, confirm, false);
    }

    public JsonObject execute(String operationId, String requestedScope, boolean confirm,
            boolean force) {
        validateOperationId(operationId);
        if (!confirm) {
            throw new IllegalArgumentException("CLEAN execute requires confirm=true");
        }
        Path manifestFile = manifestPath(operationId);
        if (!Files.isRegularFile(manifestFile)) {
            throw new IllegalStateException("Preview manifest not found for operationId: "
                    + operationId);
        }
        JsonObject existing = readManifestObject(manifestFile);
        String status = existing.getString("status", "");
        if ("COMPLETED".equals(status)) {
            return priorCompletedResult(operationId, existing);
        }
        String storedScope = normalizeScope(existing.getString("scope", SCOPE_GLOBAL));
        String scope;
        if (requestedScope == null || requestedScope.isBlank()) {
            scope = storedScope;
        } else {
            scope = normalizeScope(requestedScope);
            if (!scope.equals(storedScope)) {
                throw new IllegalStateException("Scope " + scope
                        + " does not match preview scope " + storedScope);
            }
        }

        boolean effectiveForce = force || existing.getBoolean("forceDelete", false);
        Plan plan = buildPlan(scope, effectiveForce);
        plan.planHash = computePlanHash(plan);
        String runningAt = Instant.now().toString();
        JsonObject runningManifest = buildManifest(operationId, scope, runningAt, "RUNNING",
                plan, false, countDeleteItems(plan));
        runningManifest.put("planHash", plan.planHash);
        runningManifest.put("forceDelete", effectiveForce);
        writeManifest(operationId, runningManifest);

        executePlan(plan);

        int remaining = verifyRemainingDeletes(plan);
        int failed = 0;
        int skipped = 0;
        int succeeded = 0;
        for (PlanItem item : plan.allItems()) {
            if (item.action != Action.DELETE) {
                continue;
            }
            if ("FAILED".equals(item.result)) {
                failed++;
            } else if ("SKIPPED".equals(item.result)) {
                skipped++;
            } else if ("DELETED".equals(item.result)) {
                succeeded++;
            }
        }
        String finalStatus;
        if (failed == 0 && skipped == 0) {
            finalStatus = "COMPLETED";
        } else if (succeeded > 0) {
            finalStatus = "PARTIAL";
        } else {
            finalStatus = "FAILED";
        }
        boolean verificationPassed = remaining == 0 && failed == 0 && skipped == 0;
        String executedAt = Instant.now().toString();
        JsonObject finalManifest = buildManifest(operationId, scope, executedAt, finalStatus,
                plan, verificationPassed, remaining);
        finalManifest.put("planHash", plan.planHash);
        finalManifest.put("forceDelete", effectiveForce);
        writeManifest(operationId, finalManifest);
        return buildExecuteResponse(operationId, executedAt, finalStatus, manifestFile, plan);
    }

    /** Lists persisted cleanup manifests (newest first). */
    public JsonObject listManifests() {
        JsonObject out = new JsonObject();
        JsonArray arr = new JsonArray();
        Path dir = manifestsDirectory();
        if (Files.isDirectory(dir)) {
            List<JsonObject> summaries = new ArrayList<>();
            try (Stream<Path> stream = Files.list(dir)) {
                for (Path file : stream.filter(Files::isRegularFile)
                        .filter(p -> p.getFileName().toString().endsWith(".json"))
                        .sorted().toList()) {
                    try {
                        JsonObject manifest = Json.parseObject(
                                Files.readString(file, StandardCharsets.UTF_8));
                        JsonObject summary = new JsonObject();
                        summary.put("operationId", manifest.getString("operationId", ""));
                        summary.put("application", manifest.getString("application", APPLICATION));
                        summary.put("timestamp", manifest.getString("timestamp", ""));
                        summary.put("scope", manifest.getString("scope", ""));
                        summary.put("status", manifest.getString("status", ""));
                        summary.put("manifestPath", file.toAbsolutePath().normalize().toString());
                        JsonArray entries = manifest.getArray("entries");
                        summary.put("entryCount", entries == null ? 0 : entries.size());
                        summaries.add(summary);
                    } catch (Exception ignored) {
                        // ignore unreadable manifest in listing
                    }
                }
            } catch (IOException ignored) {
                // listing returns whatever is readable
            }
            summaries.sort(Comparator
                    .comparing((JsonObject o) -> o.getString("timestamp", ""))
                    .thenComparing(o -> o.getString("operationId", "")).reversed());
            for (JsonObject summary : summaries) {
                arr.add(summary);
            }
        }
        out.put("manifests", arr);
        return out;
    }

    /** Reads one persisted manifest by operation id (id is traversal-validated). */
    public JsonObject manifest(String operationId) {
        validateOperationId(operationId);
        Path file = manifestPath(operationId);
        if (!Files.isRegularFile(file)) {
            throw new IllegalStateException("Manifest not found: " + operationId);
        }
        return readManifestObject(file);
    }

    // ------------------------------------------------------------ planning

    private Plan buildPlan(String scope, boolean force) {
        boolean includeSettings = SCOPE_GLOBAL.equals(scope) || SCOPE_SETTINGS.equals(scope);
        boolean includeSessions = SCOPE_GLOBAL.equals(scope) || SCOPE_SESSIONS_CHATS.equals(scope);
        boolean includeChats = SCOPE_GLOBAL.equals(scope) || SCOPE_SESSIONS_CHATS.equals(scope);
        boolean includeProjects = SCOPE_GLOBAL.equals(scope) || SCOPE_PROJECTS.equals(scope);
        boolean includeRepos = SCOPE_GLOBAL.equals(scope) || SCOPE_REPOSITORIES.equals(scope);
        boolean includeModels = SCOPE_GLOBAL.equals(scope) || SCOPE_EVO_MODELS.equals(scope);
        boolean includeCaches = SCOPE_GLOBAL.equals(scope);

        Map<String, PlanCategory> byCategory = new LinkedHashMap<>();
        Map<String, Set<String>> configRemovals = new LinkedHashMap<>();
        boolean hasConfigRemovals = false;

        if (includeSettings) {
            PlanCategory settings = new PlanCategory(CAT_SETTINGS);
            JsonObject cfg = configuration.configuration();
            JsonObject profiles = cfg.getObject("profiles");
            Set<String> profileRemovals = addConfigMapItems(settings, "profiles", profiles, cfg);
            configRemovals.put("profiles", profileRemovals);
            JsonObject modelProfiles = cfg.getObject("models") == null ? null
                    : cfg.getObject("models").getObject("profiles");
            Set<String> modelProfileRemovals = addConfigMapItems(settings, "models.profiles",
                    modelProfiles, cfg);
            configRemovals.put("models.profiles", modelProfileRemovals);
            JsonObject cfgProviders = cfg.getObject("providers");
            Set<String> providerRemovals = addConfigMapItems(settings, "providers",
                    cfgProviders, cfg);
            configRemovals.put("providers", providerRemovals);
            hasConfigRemovals = !profileRemovals.isEmpty() || !modelProfileRemovals.isEmpty()
                    || !providerRemovals.isEmpty();
            addBackupItems(settings, hasConfigRemovals);
            addRegistryProviderItems(settings);
            sortItems(settings);
            byCategory.put(CAT_SETTINGS, settings);
        }

        JsonObject remainingModelProfiles = currentModelProfiles();
        if (includeSettings) {
            Set<String> removals = configRemovals.getOrDefault("models.profiles", Set.of());
            if (!removals.isEmpty()) {
                if (remainingModelProfiles == null) {
                    remainingModelProfiles = new JsonObject();
                }
                for (String key : removals) {
                    remainingModelProfiles.remove(key);
                }
            }
        }

        if (includeSessions) {
            PlanCategory sessions = new PlanCategory(CAT_SESSIONS);
            addSessionItems(sessions, force);
            sortItems(sessions);
            byCategory.put(CAT_SESSIONS, sessions);
        }
        if (includeChats) {
            byCategory.put(CAT_CHATS, new PlanCategory(CAT_CHATS));
        }
        if (includeProjects) {
            byCategory.put(CAT_PROJECTS, new PlanCategory(CAT_PROJECTS));
        }
        if (includeRepos) {
            byCategory.put(CAT_REPOSITORY_REGISTRATIONS,
                    new PlanCategory(CAT_REPOSITORY_REGISTRATIONS));
        }
        if (includeModels) {
            addModelItems(byCategory, remainingModelProfiles, force);
        }
        if (includeCaches) {
            PlanCategory caches = new PlanCategory(CAT_CACHES);
            addCacheItems(caches, force);
            sortItems(caches);
            byCategory.put(CAT_CACHES, caches);
        }

        Plan plan = new Plan(scope, force);
        for (String category : ALL_CATEGORIES) {
            PlanCategory pc = byCategory.get(category);
            if (pc != null) {
                plan.categories.add(pc);
            }
        }
        return plan;
    }

    private Set<String> addConfigMapItems(PlanCategory category, String subCategory,
                                          JsonObject map, JsonObject config) {
        Set<String> removals = new LinkedHashSet<>();
        if (map == null) {
            return removals;
        }
        String configLocation = configuration.configFile().toAbsolutePath().normalize().toString();
        String activeProfile = config.getString("activeProfile", "");
        List<PlanItem> candidates = new ArrayList<>();
        for (Map.Entry<String, JsonValue> entry : map.entries()) {
            String key = entry.getKey();
            JsonValue value = entry.getValue();
            JsonObject valueObj = value instanceof JsonObject obj ? obj : null;
            long updatedAt = valueObj == null ? 0L : TimestampParser.resolve(valueObj);
            long size = Json.write(value, false).getBytes(StandardCharsets.UTF_8).length;
            boolean protectedEntry = isProtectedConfigEntry(subCategory, key, valueObj,
                    activeProfile);
            if (protectedEntry) {
                category.items.add(new PlanItem(CAT_SETTINGS, subCategory, key, configLocation,
                        size, updatedAt, Action.RETAIN, "protected"));
            } else {
                candidates.add(new PlanItem(CAT_SETTINGS, subCategory, key, configLocation, size,
                        updatedAt, Action.RETAIN, ""));
            }
        }
        candidates.sort(Comparator.comparingLong((PlanItem p) -> p.updatedAtMillis).reversed()
                .thenComparing(p -> p.id));
        for (int i = 0; i < candidates.size(); i++) {
            PlanItem item = candidates.get(i);
            if (i < SETTINGS_RETENTION) {
                PlanItem retained = new PlanItem(item.category, item.subCategory, item.id,
                        item.location, item.sizeBytes, item.updatedAtMillis, Action.RETAIN,
                        "retained (10 newest)");
                category.items.add(retained);
            } else {
                PlanItem delete = new PlanItem(item.category, item.subCategory, item.id,
                        item.location, item.sizeBytes, item.updatedAtMillis, Action.DELETE,
                        "older than retention (10 newest)");
                delete.kind = DeleteKind.CONFIG_REMOVE;
                delete.target = item.id;
                category.items.add(delete);
                removals.add(item.id);
            }
        }
        return removals;
    }

    private static boolean isProtectedConfigEntry(String subCategory, String key,
                                                  JsonObject value, String activeProfile) {
        return switch (subCategory) {
            case "profiles" -> key.equals(activeProfile)
                    || (value != null && value.getBoolean("builtIn", false));
            case "models.profiles" -> key.equals("default")
                    || (value != null && value.getBoolean("builtIn", false));
            case "providers" -> key.equals("native") || key.equals("ollama");
            default -> false;
        };
    }

    private void addBackupItems(PlanCategory category, boolean configRemovalsPlanned) {
        int retention = configRemovalsPlanned ? SETTINGS_RETENTION - 1 : SETTINGS_RETENTION;
        JsonArray backups = configuration.backups();
        Path backupDir = configuration.backupDirectory().toAbsolutePath().normalize();
        for (int i = 0; i < backups.size(); i++) {
            JsonObject backup = backups.getObject(i);
            if (backup == null) {
                continue;
            }
            String id = backup.getString("id", "");
            if (id.isBlank()) {
                continue;
            }
            Path file = backupDir.resolve(id);
            long size = backup.getLong("bytes", 0L);
            long updated = 0L;
            try {
                if (Files.isRegularFile(file)) {
                    updated = Files.getLastModifiedTime(file).toMillis();
                    if (size <= 0) {
                        size = Files.size(file);
                    }
                }
            } catch (IOException ignored) {
                // fall through to createdAt
            }
            if (updated <= 0) {
                long parsed = TimestampParser.parseString(backup.getString("createdAt", ""));
                updated = parsed == TimestampParser.INVALID ? 0L : parsed;
            }
            if (i < retention) {
                category.items.add(new PlanItem(CAT_SETTINGS, "backups", id, file.toString(),
                        size, updated, Action.RETAIN, "retained (10 newest)"));
            } else {
                PlanItem item = new PlanItem(CAT_SETTINGS, "backups", id, file.toString(), size,
                        updated, Action.DELETE, "older than retention (10 newest)");
                item.kind = DeleteKind.CONFIG_BACKUP;
                item.target = id;
                category.items.add(item);
            }
        }
    }

    private void addRegistryProviderItems(PlanCategory category) {
        List<Provider> list = new ArrayList<>(providers.list());
        list.sort(Comparator.comparingLong((Provider p) -> effectiveProviderTimestamp(p)).reversed()
                .thenComparing(Provider::id));
        String location = config.dataDir().resolve("state.json").toAbsolutePath().normalize()
                .toString();
        for (int i = 0; i < list.size(); i++) {
            Provider provider = list.get(i);
            PlanItem item;
            if (i < SETTINGS_RETENTION) {
                item = new PlanItem(CAT_SETTINGS, "state.providers", provider.id(), location, 0L,
                        effectiveProviderTimestamp(provider), Action.RETAIN,
                        "retained (10 newest)");
            } else {
                item = new PlanItem(CAT_SETTINGS, "state.providers", provider.id(), location, 0L,
                        effectiveProviderTimestamp(provider), Action.DELETE,
                        "older than retention (10 newest)");
                item.kind = DeleteKind.PROVIDER_REMOVE;
                item.target = provider.id();
            }
            category.items.add(item);
        }
    }

    private static long effectiveProviderTimestamp(Provider provider) {
        long updated = provider.updatedAt();
        if (updated >= 0 && updated > 0) {
            return updated;
        }
        long created = provider.createdAt();
        return created > 0 ? created : 0L;
    }

    private void addSessionItems(PlanCategory category, boolean force) {
        List<InferenceSession> sessions = new ArrayList<>(runtime.sessions().list());
        sessions.sort(Comparator.comparing(InferenceSession::id));
        for (InferenceSession session : sessions) {
            long updated = session.lastActiveAt() > 0 ? session.lastActiveAt() : session.createdAt();
            PlanItem item = new PlanItem(CAT_SESSIONS, "runtime-sessions", session.id(),
                    "runtime:memory", 0L, updated,
                    force ? Action.DELETE : Action.BLOCK,
                    force ? "FORCE DELETE: in-memory runtime session removed"
                            : "in-memory runtime session; not persisted");
            if (force) {
                item.kind = DeleteKind.RUNTIME_SESSION_REMOVE;
                item.target = session.id();
            }
            category.items.add(item);
        }
    }

    // ------------------------------------------------------------ model planning

    private JsonObject currentModelProfiles() {
        JsonObject cfg = configuration.configuration();
        JsonObject models = cfg == null ? null : cfg.getObject("models");
        JsonObject profiles = models == null ? null : models.getObject("profiles");
        if (profiles == null) {
            return new JsonObject();
        }
        return Json.parseObject(Json.write(profiles, false));
    }

    private void addModelItems(Map<String, PlanCategory> byCategory,
                               JsonObject remainingModelProfiles, boolean force) {
        PlanCategory registrations = new PlanCategory(CAT_EVO_MODEL_REGISTRATIONS);
        PlanCategory artifacts = new PlanCategory(CAT_EVO_MODEL_ARTIFACTS);
        List<ModelStore.StoredModel> all = store.list();
        Path modelsDirAbs = config.modelsDir().toAbsolutePath().normalize();
        Path modelsDirReal = realOrNormalized(modelsDirAbs);
        Path ollamaDir = config.ollamaModelsDir() == null ? null
                : config.ollamaModelsDir().toAbsolutePath().normalize();
        Path ollamaDirReal = ollamaDir == null ? null : realOrNormalized(ollamaDir);

        List<ModelCandidate> candidates = new ArrayList<>();
        for (ModelStore.StoredModel stored : all) {
            ModelManifest manifest = stored.manifest();
            if (manifest == null) {
                continue;
            }
            String id = manifest.id() == null ? "" : manifest.id();
            Path dir = manifest.directory();
            Path artifactPath = dir == null ? null : manifest.modelFile();
            boolean ownerEnr = "ENR".equals(manifest.owner());
            boolean dirMatch = dir != null && !id.isBlank()
                    && dir.toAbsolutePath().normalize()
                    .equals(modelsDirAbs.resolve(id).normalize());
            boolean contained = dirMatch && pathContained(modelsDirAbs, modelsDirReal, dir)
                    && (artifactPath == null
                    || pathContained(modelsDirAbs, modelsDirReal, artifactPath));
            boolean enrOwnedValid = ownerEnr && dirMatch && contained;
            String excludeReason = "";
            if (!enrOwnedValid) {
                if (ownerEnr) {
                    excludeReason = "ownership not proven";
                } else if (isExternalOrOllama(manifest, dir, ollamaDir, ollamaDirReal)) {
                    excludeReason = "external or Ollama-managed";
                } else {
                    excludeReason = "ownership not proven";
                }
            }
            Path manifestPath = dir == null ? null : dir.resolve("manifest.json");
            boolean artifactPresent = artifactPath != null
                    && Files.isRegularFile(artifactPath);
            long updated = effectiveManifestTimestamp(manifest);
            candidates.add(new ModelCandidate(stored, enrOwnedValid, excludeReason, updated,
                    artifactPresent, artifactPath, manifestPath));
        }

        Map<String, String> nonOwnedDigests = new HashMap<>();
        for (ModelCandidate candidate : candidates) {
            if (candidate.enrOwnedValid) {
                continue;
            }
            String digest = candidate.stored.manifest().digest();
            if (digest != null && !digest.isBlank()) {
                nonOwnedDigests.putIfAbsent(digest.toLowerCase(Locale.ROOT), candidate.id);
            }
        }

        List<ModelCandidate> ownedValid = new ArrayList<>();
        for (ModelCandidate candidate : candidates) {
            if (candidate.enrOwnedValid) {
                ownedValid.add(candidate);
            }
        }
        ownedValid.sort(Comparator
                .comparingLong((ModelCandidate c) -> c.updatedAtMillis).reversed()
                .thenComparing(c -> c.id));
        Map<String, Integer> ranks = new HashMap<>();
        for (int i = 0; i < ownedValid.size(); i++) {
            ranks.put(ownedValid.get(i).id, i);
        }

        for (ModelCandidate candidate : candidates) {
            Action action;
            String reason;
            DeleteKind kind = DeleteKind.NONE;
            if (!candidate.enrOwnedValid) {
                action = Action.EXCLUDE;
                reason = candidate.excludeReason;
            } else {
                String digest = candidate.stored.manifest().digest();
                String sharedWith = digest == null || digest.isBlank() ? null
                        : nonOwnedDigests.get(digest.toLowerCase(Locale.ROOT));
                int rank = ranks.getOrDefault(candidate.id, Integer.MAX_VALUE);
                if (sharedWith != null) {
                    action = force ? Action.DELETE : Action.BLOCK;
                    reason = force
                            ? "FORCE DELETE: ENR-owned duplicate of digest shared with non-owned model '"
                                    + sharedWith + "' (non-owned model preserved)"
                            : "shared artifact digest with non-owned model '" + sharedWith + "'";
                    if (force) {
                        kind = DeleteKind.MODEL_REMOVE;
                    }
                } else if (rank < SETTINGS_RETENTION) {
                    action = Action.RETAIN;
                    reason = "within retention (10 newest)";
                } else if (!candidate.artifactPresent) {
                    action = Action.DELETE;
                    reason = "orphan registration metadata (artifact missing)";
                    kind = DeleteKind.MODEL_REMOVE;
                } else if (hasActiveInference(candidate.id)) {
                    action = force ? Action.DELETE : Action.BLOCK;
                    reason = force
                            ? "FORCE DELETE: active inference session or stream cancelled and unloaded"
                            : "active inference session or stream";
                    if (force) {
                        kind = DeleteKind.MODEL_REMOVE;
                    }
                } else if (isActiveModelConfiguration(candidate.id, remainingModelProfiles)) {
                    action = force ? Action.DELETE : Action.BLOCK;
                    reason = force
                            ? "FORCE DELETE: model referenced by active configuration"
                            : "active model configuration";
                    if (force) {
                        kind = DeleteKind.MODEL_REMOVE;
                    }
                } else if (runtime.models().get(candidate.id) != null) {
                    action = Action.DELETE;
                    reason = "obsolete model beyond retention; loaded idle requires safe unload";
                    kind = DeleteKind.MODEL_REMOVE;
                } else {
                    action = Action.DELETE;
                    reason = "older than retention (10 newest)";
                    kind = DeleteKind.MODEL_REMOVE;
                }
            }

            String registrationLocation = candidate.manifestPath != null
                    && Files.isRegularFile(candidate.manifestPath)
                    ? candidate.manifestPath.toAbsolutePath().normalize().toString()
                    : (candidate.artifactPath == null ? ""
                    : candidate.artifactPath.toAbsolutePath().normalize().toString());
            long registrationSize = 0L;
            if (candidate.manifestPath != null && Files.isRegularFile(candidate.manifestPath)) {
                try {
                    registrationSize = Files.size(candidate.manifestPath);
                } catch (IOException ignored) {
                    registrationSize = 0L;
                }
            }
            PlanItem registration = new PlanItem(CAT_EVO_MODEL_REGISTRATIONS, "registrations",
                    candidate.id, registrationLocation, registrationSize, candidate.updatedAtMillis,
                    action, reason);
            registration.kind = kind;
            registration.target = candidate.id;
            registrations.items.add(registration);

            boolean includeArtifact = candidate.enrOwnedValid || candidate.artifactPresent;
            if (includeArtifact) {
                String artifactLocation = candidate.artifactPath == null ? ""
                        : candidate.artifactPath.toAbsolutePath().normalize().toString();
                long artifactSize = 0L;
                if (candidate.artifactPresent) {
                    try {
                        artifactSize = Files.size(candidate.artifactPath);
                    } catch (IOException ignored) {
                        artifactSize = 0L;
                    }
                }
                PlanItem artifact = new PlanItem(CAT_EVO_MODEL_ARTIFACTS, "artifacts",
                        candidate.id, artifactLocation, artifactSize, candidate.updatedAtMillis,
                        action, reason);
                artifact.kind = kind;
                artifact.target = candidate.id;
                artifacts.items.add(artifact);
            }
        }
        sortItems(registrations);
        sortItems(artifacts);
        byCategory.put(CAT_EVO_MODEL_REGISTRATIONS, registrations);
        byCategory.put(CAT_EVO_MODEL_ARTIFACTS, artifacts);
    }

    private static boolean isExternalOrOllama(ModelManifest manifest, Path dir,
                                              Path ollamaDir, Path ollamaDirReal) {
        String source = manifest.source() == null ? "" : manifest.source().toLowerCase(Locale.ROOT);
        if (source.startsWith("ollama") || source.equals("local-scan")) {
            return true;
        }
        if (dir != null && ollamaDir != null) {
            Path absDir = dir.toAbsolutePath().normalize();
            if (absDir.startsWith(ollamaDir)) {
                return true;
            }
            if (ollamaDirReal != null) {
                Path realDir = realOrNormalized(absDir);
                if (realDir.startsWith(ollamaDirReal)) {
                    return true;
                }
            }
        }
        return false;
    }

    private static long effectiveManifestTimestamp(ModelManifest manifest) {
        long updated = manifest.updatedAt();
        if (updated > 0) {
            return updated;
        }
        long installed = manifest.installedAt();
        return installed > 0 ? installed : 0L;
    }

    private boolean hasActiveInference(String modelId) {
        try {
            if (!runtime.sessions().listForModel(modelId).isEmpty()) {
                return true;
            }
        } catch (RuntimeException ignored) {
            // treat as no active session if runtime is unavailable
        }
        for (EnrRuntime.ActiveStreamInfo stream : runtime.activeStreams()) {
            if (modelId.equals(stream.modelId())) {
                return true;
            }
        }
        return false;
    }

    private static boolean isActiveModelConfiguration(String modelId, JsonObject modelProfiles) {
        if (modelProfiles == null) {
            return false;
        }
        for (Map.Entry<String, JsonValue> entry : modelProfiles.entries()) {
            if (!(entry.getValue() instanceof JsonObject profile)) {
                continue;
            }
            String configured = profile.getString("modelId", "");
            if (configured != null && configured.trim().equals(modelId)) {
                return true;
            }
            JsonArray aliases = profile.getArray("aliases");
            if (aliases != null) {
                for (int i = 0; i < aliases.size(); i++) {
                    String alias = aliases.getString(i);
                    if (alias != null && alias.trim().equals(modelId)) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    private static Path realOrNormalized(Path path) {
        try {
            return path.toRealPath();
        } catch (IOException e) {
            return path.toAbsolutePath().normalize();
        }
    }

    private static boolean pathContained(Path baseAbs, Path baseReal, Path candidate) {
        if (candidate == null) {
            return false;
        }
        Path abs = candidate.toAbsolutePath().normalize();
        if (!abs.startsWith(baseAbs)) {
            return false;
        }
        Path probe = abs;
        while (probe != null && !Files.exists(probe)) {
            probe = probe.getParent();
        }
        if (probe == null) {
            return false;
        }
        try {
            Path real = probe.toRealPath();
            return real.startsWith(baseReal);
        } catch (IOException e) {
            return false;
        }
    }

    // ------------------------------------------------------------ cache planning

    private void addCacheItems(PlanCategory category, boolean force) {
        long now = System.currentTimeMillis();

        // Terminal/active model download jobs.
        String downloadStateLocation = config.dataDir().resolve("model-download-jobs.json")
                .toAbsolutePath().normalize().toString();
        for (DownloadStatus status : modelManagement.listDownloads()) {
            long updated = status.completedAt() > 0 ? status.completedAt()
                    : (status.updatedAt() > 0 ? status.updatedAt() : status.startedAt());
            boolean terminal = status.terminal();
            PlanItem item = new PlanItem(CAT_CACHES, "download-jobs", status.jobId(),
                    downloadStateLocation, 0L, updated,
                    terminal ? Action.DELETE : Action.BLOCK,
                    terminal ? "terminal download job" : "active download job");
            if (terminal) {
                item.kind = DeleteKind.DOWNLOAD_JOB_REMOVE;
                item.target = status.jobId();
            }
            category.items.add(item);
        }

        ModelMigrationJournal journal = manager.migrations().journal();
        Set<Path> resumableStaged = new HashSet<>();
        for (ModelMigrationJournalEntry entry : journal.list()) {
            MigrationState state = entry.state();
            boolean resumable = state != null && state.isResumable();
            boolean terminal = state != null && state.isTerminal();
            String id = entry.id() == null ? "" : entry.id();
            if (id.isBlank()) {
                continue;
            }
            Path file = journal.directory().resolve(id + ".json");
            long size = 0L;
            try {
                if (Files.isRegularFile(file)) {
                    size = Files.size(file);
                }
            } catch (IOException ignored) {
                size = 0L;
            }
            long updated = parseFirstTimestamp(entry.updatedAt(), entry.createdAt());
            String reason;
            Action action;
            if (resumable) {
                action = Action.BLOCK;
                reason = state == MigrationState.ROLLBACK_REQUIRED
                        ? "rollback required (resumable migration)"
                        : "active migration";
                String staged = entry.stagedPath();
                if (staged != null && !staged.isBlank()) {
                    resumableStaged.add(Path.of(staged).toAbsolutePath().normalize());
                }
            } else if (terminal) {
                action = Action.DELETE;
                reason = "terminal migration journal";
            } else {
                action = Action.BLOCK;
                reason = "active migration";
            }
            PlanItem item = new PlanItem(CAT_CACHES, "migration-journal", id,
                    file.toAbsolutePath().normalize().toString(), size, updated, action, reason);
            if (action == Action.DELETE) {
                item.kind = DeleteKind.MIGRATION_JOURNAL_DELETE;
                item.target = id;
            }
            category.items.add(item);
        }

        // Staging files (<modelsDir>/.imports).
        Path stagingDir = manager.migrations().stagingDirectory().toAbsolutePath().normalize();
        if (Files.isDirectory(stagingDir)) {
            try (Stream<Path> stream = Files.list(stagingDir)) {
                for (Path file : stream.sorted().toList()) {
                    if (Files.isSymbolicLink(file)) {
                        long mtime = safeMtime(file);
                        category.items.add(new PlanItem(CAT_CACHES, "migration-staging",
                                file.getFileName().toString(),
                                file.toAbsolutePath().normalize().toString(), 0L, mtime,
                                Action.BLOCK, "symbolic link preserved"));
                        continue;
                    }
                    if (!Files.isRegularFile(file)) {
                        continue;
                    }
                    Path abs = file.toAbsolutePath().normalize();
                    boolean referenced = resumableStaged.contains(abs);
                    long size = safeSize(file);
                    long mtime = safeMtime(file);
                    String id = abs.startsWith(stagingDir)
                            ? stagingDir.relativize(abs).toString().replace('\\', '/')
                            : file.getFileName().toString();
                    PlanItem item;
                    if (referenced) {
                        item = new PlanItem(CAT_CACHES, "migration-staging", id, abs.toString(),
                                size, mtime, Action.BLOCK,
                                "referenced by resumable migration");
                    } else {
                        item = new PlanItem(CAT_CACHES, "migration-staging", id, abs.toString(),
                                size, mtime, Action.DELETE, "orphan migration staging file");
                        item.kind = DeleteKind.FILE_DELETE;
                        item.path = abs;
                        item.allowedRoot = stagingDir;
                    }
                    category.items.add(item);
                }
            } catch (IOException ignored) {
                // skip unreadable staging directory
            }
        }

        // Orphan model download .part files under modelsDir.
        Path modelsDir = config.modelsDir().toAbsolutePath().normalize();
        Set<Path> activeParts = activeDownloadPartPaths();
        if (Files.isDirectory(modelsDir)) {
            Path stagingAbs = stagingDir;
            try (Stream<Path> stream = Files.walk(modelsDir)) {
                for (Path file : stream.sorted().toList()) {
                    if (!Files.isRegularFile(file) || Files.isSymbolicLink(file)) {
                        continue;
                    }
                    if (!file.getFileName().toString().endsWith(".part")) {
                        continue;
                    }
                    Path abs = file.toAbsolutePath().normalize();
                    if (abs.startsWith(stagingAbs)) {
                        continue;
                    }
                    if (!pathContained(modelsDir, realOrNormalized(modelsDir), abs)) {
                        continue;
                    }
                    long size = safeSize(file);
                    long mtime = safeMtime(file);
                    String id = modelsDir.relativize(abs).toString().replace('\\', '/');
                    if (activeParts.contains(abs)) {
                        category.items.add(new PlanItem(CAT_CACHES, "download-parts", id,
                                abs.toString(), size, mtime, Action.BLOCK,
                                "referenced by active download job"));
                    } else {
                        PlanItem item = new PlanItem(CAT_CACHES, "download-parts", id,
                                abs.toString(), size, mtime, Action.DELETE,
                                "orphan partial download file");
                        item.kind = DeleteKind.FILE_DELETE;
                        item.path = abs;
                        item.allowedRoot = modelsDir;
                        category.items.add(item);
                    }
                }
            } catch (IOException ignored) {
                // skip unreadable models directory
            }
        }

        // Config corrupt/temp artifacts.
        Path configDir = configuration.configDirectory().toAbsolutePath().normalize();
        if (Files.isDirectory(configDir)) {
            try (Stream<Path> stream = Files.list(configDir)) {
                for (Path file : stream.sorted().toList()) {
                    if (Files.isSymbolicLink(file) || !Files.isRegularFile(file)) {
                        continue;
                    }
                    String name = file.getFileName().toString();
                    long mtime = safeMtime(file);
                    long size = safeSize(file);
                    Path abs = file.toAbsolutePath().normalize();
                    if (name.startsWith("enr-config.json.corrupt-")) {
                        PlanItem item = new PlanItem(CAT_CACHES, "config-artifacts", name,
                                abs.toString(), size, mtime, Action.DELETE,
                                "corrupt configuration preservation artifact");
                        item.kind = DeleteKind.FILE_DELETE;
                        item.path = abs;
                        item.allowedRoot = configDir;
                        category.items.add(item);
                    } else if (name.startsWith("enr-config.json.tmp-")) {
                        boolean stale = now - mtime > STALE_TEMP_MS;
                        if (stale) {
                            PlanItem item = new PlanItem(CAT_CACHES, "config-artifacts", name,
                                    abs.toString(), size, mtime, Action.DELETE,
                                    "stale configuration temporary file");
                            item.kind = DeleteKind.FILE_DELETE;
                            item.path = abs;
                            item.allowedRoot = configDir;
                            category.items.add(item);
                        } else if (force) {
                            PlanItem item = new PlanItem(CAT_CACHES, "config-artifacts", name,
                                    abs.toString(), size, mtime, Action.DELETE,
                                    "FORCE DELETE: recent configuration temporary file");
                            item.kind = DeleteKind.FILE_DELETE;
                            item.path = abs;
                            item.allowedRoot = configDir;
                            category.items.add(item);
                        } else {
                            category.items.add(new PlanItem(CAT_CACHES, "config-artifacts", name,
                                    abs.toString(), size, mtime, Action.BLOCK,
                                    "recent configuration temporary file (younger than 60s)"));
                        }
                    }
                }
            } catch (IOException ignored) {
                // skip unreadable config directory
            }
        }

        // Migration journal temporary files.
        Path journalDir = journal.directory().toAbsolutePath().normalize();
        if (Files.isDirectory(journalDir)) {
            try (Stream<Path> stream = Files.list(journalDir)) {
                for (Path file : stream.sorted().toList()) {
                    if (Files.isSymbolicLink(file) || !Files.isRegularFile(file)) {
                        continue;
                    }
                    String name = file.getFileName().toString();
                    if (!name.contains(".json.tmp-")) {
                        continue;
                    }
                    long mtime = safeMtime(file);
                    long size = safeSize(file);
                    Path abs = file.toAbsolutePath().normalize();
                    boolean stale = now - mtime > STALE_TEMP_MS;
                    if (stale) {
                        PlanItem item = new PlanItem(CAT_CACHES, "migration-temp", name,
                                abs.toString(), size, mtime, Action.DELETE,
                                "stale migration temporary file");
                        item.kind = DeleteKind.FILE_DELETE;
                        item.path = abs;
                        item.allowedRoot = journalDir;
                        category.items.add(item);
                    } else if (force) {
                        PlanItem item = new PlanItem(CAT_CACHES, "migration-temp", name,
                                abs.toString(), size, mtime, Action.DELETE,
                                "FORCE DELETE: recent migration temporary file");
                        item.kind = DeleteKind.FILE_DELETE;
                        item.path = abs;
                        item.allowedRoot = journalDir;
                        category.items.add(item);
                    } else {
                        category.items.add(new PlanItem(CAT_CACHES, "migration-temp", name,
                                abs.toString(), size, mtime, Action.BLOCK,
                                "recent migration temporary file (younger than 60s)"));
                    }
                }
            } catch (IOException ignored) {
                // skip unreadable journal directory
            }
        }
    }

    private Set<Path> activeDownloadPartPaths() {
        Set<Path> active = new HashSet<>();
        for (DownloadManager.Job job : downloads.list()) {
            if (job.status() == DownloadManager.Status.COMPLETED
                    || job.status() == DownloadManager.Status.FAILED
                    || job.status() == DownloadManager.Status.CANCELLED) {
                continue;
            }
            if (job.targetFile() == null || job.targetFile().isBlank()) {
                continue;
            }
            active.add(Path.of(job.targetFile() + ".part").toAbsolutePath().normalize());
        }
        return active;
    }

    private static long parseFirstTimestamp(String... values) {
        if (values != null) {
            for (String value : values) {
                long parsed = TimestampParser.parseString(value);
                if (parsed != TimestampParser.INVALID) {
                    return parsed;
                }
            }
        }
        return 0L;
    }

    private static long safeSize(Path file) {
        try {
            return Files.isRegularFile(file) ? Files.size(file) : 0L;
        } catch (IOException e) {
            return 0L;
        }
    }

    private static long safeMtime(Path file) {
        try {
            return Files.getLastModifiedTime(file).toMillis();
        } catch (IOException e) {
            return 0L;
        }
    }

    private static void sortItems(PlanCategory category) {
        category.items.sort(Comparator.comparing((PlanItem p) -> p.subCategory)
                .thenComparing(p -> p.id));
    }

    // ------------------------------------------------------------ execution

    private void executePlan(Plan plan) {
        List<PlanItem> all = plan.allItems();
        for (PlanItem item : all) {
            if (item.action == Action.RETAIN) {
                item.result = "RETAINED";
            } else if (item.action == Action.BLOCK) {
                item.result = "BLOCKED";
            } else if (item.action == Action.EXCLUDE) {
                item.result = "EXCLUDED";
            }
        }

        executeConfigRemovals(all);
        executeBackupDeletions(all);
        executeProviderRemovals(all);
        executeRuntimeSessionRemovals(all);
        executeModelRemovals(all, plan.force);
        executeDownloadJobRemovals(all);
        executeMigrationJournalDeletions(all);
        executeFileDeletions(all);

        for (PlanItem item : all) {
            if (item.action == Action.DELETE && item.result.isEmpty()) {
                item.result = "FAILED";
                item.failureReason = "no executor handled delete target";
            }
        }
    }

    private void executeConfigRemovals(List<PlanItem> all) {
        List<PlanItem> removeItems = new ArrayList<>();
        for (PlanItem item : all) {
            if (item.action == Action.DELETE && item.kind == DeleteKind.CONFIG_REMOVE) {
                removeItems.add(item);
            }
        }
        if (removeItems.isEmpty()) {
            return;
        }
        JsonObject current = configuration.configuration();
        long revision = current.getLong("revision", 1L);
        JsonObject proposed = EnrConfigurationService.deepCopy(current);
        for (PlanItem item : removeItems) {
            switch (item.subCategory) {
                case "profiles" -> {
                    JsonObject map = proposed.getObject("profiles");
                    if (map != null) {
                        map.remove(item.id);
                    }
                }
                case "models.profiles" -> {
                    JsonObject models = proposed.getObject("models");
                    JsonObject map = models == null ? null : models.getObject("profiles");
                    if (map != null) {
                        map.remove(item.id);
                    }
                }
                case "providers" -> {
                    JsonObject map = proposed.getObject("providers");
                    if (map != null) {
                        map.remove(item.id);
                    }
                }
                default -> {
                    // unknown subcategory: refuse to guess
                }
            }
        }
        try {
            JsonObject result = configuration.save(proposed, revision);
            if (result.getBoolean("saved", false)) {
                for (PlanItem item : removeItems) {
                    item.result = "DELETED";
                }
            } else {
                JsonObject validation = result.getObject("validation");
                String detail = validation == null ? "validation failed"
                        : "validation failed (" + validation.getInt("errorCount", 0) + " error(s))";
                for (PlanItem item : removeItems) {
                    item.result = "FAILED";
                    item.failureReason = "configuration save rejected: " + detail;
                }
            }
        } catch (RuntimeException e) {
            String message = message(e);
            for (PlanItem item : removeItems) {
                item.result = "FAILED";
                item.failureReason = "configuration save failed: " + message;
            }
        }
    }

    private void executeBackupDeletions(List<PlanItem> all) {
        List<PlanItem> backupItems = new ArrayList<>();
        for (PlanItem item : all) {
            if (item.action == Action.DELETE && item.kind == DeleteKind.CONFIG_BACKUP) {
                backupItems.add(item);
            }
        }
        if (backupItems.isEmpty()) {
            return;
        }
        Set<String> beyondRetention = new HashSet<>();
        JsonArray live = configuration.backups();
        for (int i = SETTINGS_RETENTION; i < live.size(); i++) {
            JsonObject backup = live.getObject(i);
            if (backup != null) {
                beyondRetention.add(backup.getString("id", ""));
            }
        }
        Path backupDir = configuration.backupDirectory().toAbsolutePath().normalize();
        for (PlanItem item : backupItems) {
            if (!beyondRetention.contains(item.id)) {
                item.result = "SKIPPED";
                item.failureReason = "within 10 newest backups after configuration save";
                continue;
            }
            Path file = backupDir.resolve(item.id).normalize();
            if (!file.getParent().equals(backupDir)) {
                item.result = "FAILED";
                item.failureReason = "backup path containment violation";
                continue;
            }
            if (!Files.exists(file)) {
                item.result = "DELETED";
                continue;
            }
            try {
                boolean deleted = configuration.deleteBackup(item.id);
                if ((deleted || !Files.exists(file)) && !Files.exists(file)) {
                    item.result = "DELETED";
                } else {
                    item.result = "FAILED";
                    item.failureReason = "backup still present after deletion";
                }
            } catch (RuntimeException e) {
                item.result = "FAILED";
                item.failureReason = "backup deletion failed: " + message(e);
            }
        }
    }

    private void executeProviderRemovals(List<PlanItem> all) {
        for (PlanItem item : all) {
            if (item.action != Action.DELETE || item.kind != DeleteKind.PROVIDER_REMOVE) {
                continue;
            }
            try {
                if (providers.get(item.id) == null) {
                    item.result = "DELETED";
                    continue;
                }
                providers.remove(item.id);
                if (providers.get(item.id) == null) {
                    item.result = "DELETED";
                } else {
                    item.result = "FAILED";
                    item.failureReason = "provider still present after removal";
                }
            } catch (RuntimeException e) {
                item.result = "FAILED";
                item.failureReason = "provider removal failed: " + message(e);
            }
        }
    }

    private void executeRuntimeSessionRemovals(List<PlanItem> all) {
        for (PlanItem item : all) {
            if (item.action != Action.DELETE
                    || item.kind != DeleteKind.RUNTIME_SESSION_REMOVE) {
                continue;
            }
            try {
                runtime.sessions().remove(item.id, runtime.models());
                if (runtime.sessions().find(item.id).isEmpty()) {
                    item.result = "DELETED";
                } else {
                    item.result = "FAILED";
                    item.failureReason = "runtime session still present after removal";
                }
            } catch (RuntimeException e) {
                item.result = "FAILED";
                item.failureReason = "runtime session removal failed: " + message(e);
            }
        }
    }

    private void executeModelRemovals(List<PlanItem> all, boolean force) {
        Map<String, String> modelOutcomes = new LinkedHashMap<>();
        Map<String, String> modelFailures = new HashMap<>();
        for (PlanItem item : all) {
            if (item.action != Action.DELETE || item.kind != DeleteKind.MODEL_REMOVE) {
                continue;
            }
            String modelId = item.target == null || item.target.isBlank()
                    ? item.id : item.target;
            if (!modelOutcomes.containsKey(modelId)) {
                String failure = deleteModelSafely(modelId, force);
                if (failure == null) {
                    modelOutcomes.put(modelId, "DELETED");
                } else {
                    modelOutcomes.put(modelId, "FAILED");
                    modelFailures.put(modelId, failure);
                }
            }
            item.result = modelOutcomes.get(modelId);
            if ("FAILED".equals(item.result)) {
                item.failureReason = modelFailures.getOrDefault(modelId, "model deletion failed");
            }
        }
    }

    /** Returns null on success, otherwise a failure reason. Never deletes files unless safe unload succeeded. */
    private String deleteModelSafely(String id, boolean force) {
        try {
            // Non-force live safety re-check: never delete a model that became active or is
            // referenced by the configuration that actually remains after cleanup. Force
            // mode cooperatively cancels/removes sessions and forces unload before deletion.
            if (!force && hasActiveInference(id)) {
                return "active inference session or stream";
            }
            if (!force && isActiveModelConfiguration(id, currentModelProfiles())) {
                return "active model configuration";
            }
            if (force) {
                for (InferenceSession session : runtime.sessions().listForModel(id)) {
                    try {
                        session.cancel();
                    } catch (RuntimeException ignored) {
                        // best effort
                    }
                    try {
                        runtime.sessions().remove(session.id(), runtime.models());
                    } catch (RuntimeException ignored) {
                        // best effort
                    }
                }
            }
            ModelInstance instance = runtime.models().get(id);
            if (instance != null) {
                try {
                    runtime.unloadModel(id, true);
                } catch (RuntimeException e) {
                    return "model unload failed: " + message(e);
                }
                if (runtime.models().get(id) != null) {
                    return "model still loaded after unload";
                }
                if (!instance.awaitClosed(UNLOAD_CLOSE_TIMEOUT_MS)) {
                    return "model instance did not close within timeout";
                }
                long vram = instance.vramBytes();
                if (vram != 0) {
                    return "VRAM still allocated after unload: " + vram + " bytes";
                }
            }
            ModelStore.StoredModel stored = store.find(id);
            if (stored != null) {
                store.remove(id, false);
            }
            Path dir = config.modelsDir().resolve(id).toAbsolutePath().normalize();
            if (store.find(id) != null) {
                return "model registration still present after removal";
            }
            if (Files.exists(dir)) {
                return "model directory still exists after removal: " + dir;
            }
            return null;
        } catch (Exception e) {
            return "model deletion failed: " + message(e);
        }
    }

    private void executeDownloadJobRemovals(List<PlanItem> all) {
        List<PlanItem> items = new ArrayList<>();
        for (PlanItem item : all) {
            if (item.action == Action.DELETE && item.kind == DeleteKind.DOWNLOAD_JOB_REMOVE) {
                items.add(item);
            }
        }
        if (items.isEmpty()) {
            return;
        }
        try {
            modelManagement.clearTerminalDownloads();
        } catch (RuntimeException e) {
            String failure = "terminal download cleanup failed: " + message(e);
            for (PlanItem item : items) {
                item.result = "FAILED";
                item.failureReason = failure;
            }
            return;
        }
        for (PlanItem item : items) {
            if (modelManagement.getDownloadStatus(item.id).isPresent()) {
                item.result = "FAILED";
                item.failureReason = "download job still present after cleanup";
            } else {
                item.result = "DELETED";
            }
        }
    }

    private void executeMigrationJournalDeletions(List<PlanItem> all) {
        ModelMigrationJournal journal = manager.migrations().journal();
        for (PlanItem item : all) {
            if (item.action != Action.DELETE
                    || item.kind != DeleteKind.MIGRATION_JOURNAL_DELETE) {
                continue;
            }
            try {
                if (journal.find(item.id).isEmpty()) {
                    item.result = "DELETED";
                    continue;
                }
                journal.delete(item.id);
                Path file = journal.directory().resolve(item.id + ".json");
                if (journal.find(item.id).isEmpty() && !Files.exists(file)) {
                    item.result = "DELETED";
                } else {
                    item.result = "FAILED";
                    item.failureReason = "migration journal entry still present";
                }
            } catch (RuntimeException e) {
                item.result = "FAILED";
                item.failureReason = "migration journal deletion failed: " + message(e);
            }
        }
    }

    private void executeFileDeletions(List<PlanItem> all) {
        Set<Path> activeParts = null;
        Set<Path> resumableStaged = null;
        long now = System.currentTimeMillis();
        for (PlanItem item : all) {
            if (item.action != Action.DELETE || item.kind != DeleteKind.FILE_DELETE) {
                continue;
            }
            Path path = item.path;
            if (path == null) {
                item.result = "FAILED";
                item.failureReason = "missing delete path";
                continue;
            }
            Path abs = path.toAbsolutePath().normalize();
            if (item.allowedRoot == null
                    || !abs.startsWith(item.allowedRoot.toAbsolutePath().normalize())) {
                item.result = "FAILED";
                item.failureReason = "path containment violation";
                continue;
            }
            // Re-check live protection before deleting caches.
            if ("download-parts".equals(item.subCategory)) {
                if (activeParts == null) {
                    activeParts = activeDownloadPartPaths();
                }
                if (activeParts.contains(abs)) {
                    item.result = "SKIPPED";
                    item.failureReason = "now referenced by an active download job";
                    continue;
                }
            } else if ("migration-staging".equals(item.subCategory)) {
                if (resumableStaged == null) {
                    resumableStaged = resumableStagedPaths();
                }
                if (resumableStaged.contains(abs)) {
                    item.result = "SKIPPED";
                    item.failureReason = "now referenced by a resumable migration";
                    continue;
                }
            } else if ("config-artifacts".equals(item.subCategory)
                    || "migration-temp".equals(item.subCategory)) {
                long mtime = safeMtime(abs);
                if (now - mtime <= STALE_TEMP_MS && item.reason.contains("temporary")) {
                    item.result = "SKIPPED";
                    item.failureReason = "temporary file is no longer stale";
                    continue;
                }
            }
            if (!Files.exists(abs)) {
                item.result = "DELETED";
                continue;
            }
            if (!Files.isRegularFile(abs) || Files.isSymbolicLink(abs)) {
                item.result = "FAILED";
                item.failureReason = "target is not a regular file";
                continue;
            }
            try {
                Files.deleteIfExists(abs);
                if (!Files.exists(abs)) {
                    item.result = "DELETED";
                } else {
                    item.result = "FAILED";
                    item.failureReason = "file still present after deletion";
                }
            } catch (IOException | RuntimeException e) {
                item.result = "FAILED";
                item.failureReason = "file deletion failed: " + message(e);
            }
        }
    }

    private Set<Path> resumableStagedPaths() {
        Set<Path> out = new HashSet<>();
        ModelMigrationJournal journal = manager.migrations().journal();
        for (ModelMigrationJournalEntry entry : journal.list()) {
            MigrationState state = entry.state();
            if (state == null || !state.isResumable()) {
                continue;
            }
            String staged = entry.stagedPath();
            if (staged != null && !staged.isBlank()) {
                out.add(Path.of(staged).toAbsolutePath().normalize());
            }
        }
        return out;
    }

    // ------------------------------------------------------------ verification

    private int verifyRemainingDeletes(Plan plan) {
        int remaining = 0;
        for (PlanItem item : plan.allItems()) {
            if (item.action != Action.DELETE) {
                continue;
            }
            if (deleteTargetStillPresent(item)) {
                remaining++;
            }
        }
        return remaining;
    }

    private boolean deleteTargetStillPresent(PlanItem item) {
        switch (item.kind) {
            case CONFIG_REMOVE -> {
                JsonObject cfg = configuration.configuration();
                return switch (item.subCategory) {
                    case "profiles" -> {
                        JsonObject map = cfg.getObject("profiles");
                        yield map != null && map.has(item.id);
                    }
                    case "models.profiles" -> {
                        JsonObject models = cfg.getObject("models");
                        JsonObject map = models == null ? null : models.getObject("profiles");
                        yield map != null && map.has(item.id);
                    }
                    case "providers" -> {
                        JsonObject map = cfg.getObject("providers");
                        yield map != null && map.has(item.id);
                    }
                    default -> false;
                };
            }
            case CONFIG_BACKUP -> {
                Path file = configuration.backupDirectory().toAbsolutePath().normalize()
                        .resolve(item.id).normalize();
                return Files.exists(file);
            }
            case PROVIDER_REMOVE -> {
                return providers.get(item.id) != null;
            }
            case RUNTIME_SESSION_REMOVE -> {
                return runtime.sessions().find(item.id).isPresent();
            }
            case MODEL_REMOVE -> {
                if (store.find(item.id) != null) {
                    return true;
                }
                Path dir = config.modelsDir().resolve(item.id).toAbsolutePath().normalize();
                if (Files.exists(dir)) {
                    return true;
                }
                if (!item.location.isBlank()) {
                    try {
                        return Files.exists(Path.of(item.location));
                    } catch (RuntimeException ignored) {
                        return false;
                    }
                }
                return false;
            }
            case DOWNLOAD_JOB_REMOVE -> {
                return modelManagement.getDownloadStatus(item.id).isPresent();
            }
            case MIGRATION_JOURNAL_DELETE -> {
                ModelMigrationJournal journal = manager.migrations().journal();
                return journal.find(item.id).isPresent()
                        || Files.exists(journal.directory().resolve(item.id + ".json"));
            }
            case FILE_DELETE -> {
                return item.path != null && Files.exists(item.path);
            }
            default -> {
                return false;
            }
        }
    }

    private static int countDeleteItems(Plan plan) {
        int count = 0;
        for (PlanItem item : plan.allItems()) {
            if (item.action == Action.DELETE) {
                count++;
            }
        }
        return count;
    }

    // ------------------------------------------------------------ JSON/builders

    private JsonObject buildPreviewJson(String operationId, String generatedAt, Plan plan) {
        JsonObject preview = new JsonObject();
        preview.put("application", APPLICATION);
        preview.put("operationId", operationId);
        preview.put("generatedAt", generatedAt);
        preview.put("scope", plan.scope);
        preview.put("settingsRetention", SETTINGS_RETENTION);
        preview.put("planHash", plan.planHash);
        preview.put("forceSupported", true);
        JsonArray categories = new JsonArray();
        for (PlanCategory category : plan.categories) {
            JsonObject catObj = new JsonObject();
            catObj.put("category", category.category);
            int retained = 0;
            int toDelete = 0;
            int blocked = 0;
            int excluded = 0;
            for (PlanItem item : category.items) {
                switch (item.action) {
                    case RETAIN -> retained++;
                    case DELETE -> toDelete++;
                    case BLOCK -> blocked++;
                    case EXCLUDE -> excluded++;
                }
            }
            catObj.put("found", category.items.size());
            catObj.put("retained", retained);
            catObj.put("toDelete", toDelete);
            catObj.put("blocked", blocked);
            catObj.put("excluded", excluded);
            JsonArray items = new JsonArray();
            for (PlanItem item : category.items) {
                items.add(itemPreviewJson(item));
            }
            catObj.put("items", items);
            categories.add(catObj);
        }
        preview.put("categories", categories);
        return preview;
    }

    private static JsonObject itemPreviewJson(PlanItem item) {
        JsonObject obj = new JsonObject();
        obj.put("category", item.category);
        obj.put("subCategory", item.subCategory);
        obj.put("id", item.id);
        obj.put("location", item.location);
        obj.put("sizeBytes", item.sizeBytes);
        obj.put("updatedAtMillis", item.updatedAtMillis);
        obj.put("action", item.action.name());
        obj.put("reason", item.reason);
        return obj;
    }

    private static JsonObject buildManifest(String operationId, String scope, String timestamp,
                                            String status, Plan plan, boolean verificationPassed,
                                            int remainingDeletes) {
        JsonObject root = new JsonObject();
        root.put("schemaVersion", SCHEMA_VERSION);
        root.put("application", APPLICATION);
        root.put("operationId", operationId);
        root.put("timestamp", timestamp);
        root.put("scope", scope);
        root.put("status", status);
        root.put("settingsRetention", SETTINGS_RETENTION);
        JsonArray entries = new JsonArray();
        for (PlanItem item : plan.allItems()) {
            JsonObject entry = new JsonObject();
            entry.put("category", item.category);
            entry.put("objectCategory", item.category);
            entry.put("subCategory", item.subCategory);
            entry.put("id", item.id);
            entry.put("objectId", item.id);
            entry.put("location", item.location);
            entry.put("originalStorageLocation", item.location);
            entry.put("sizeBytes", item.sizeBytes);
            entry.put("updatedAtMillis", item.updatedAtMillis);
            entry.put("action", item.action.name());
            entry.put("reason", item.reason);
            entry.put("result", item.result == null ? "" : item.result);
            entry.put("failureReason", item.failureReason == null ? "" : item.failureReason);
            entries.add(entry);
        }
        root.put("entries", entries);
        JsonObject verification = new JsonObject();
        verification.put("passed", verificationPassed);
        verification.put("remainingDeletes", remainingDeletes);
        root.put("verification", verification);
        return root;
    }

    private static JsonObject buildExecuteResponse(String operationId, String executedAt,
                                                   String status, Path manifestFile, Plan plan) {
        JsonObject response = new JsonObject();
        response.put("operationId", operationId);
        response.put("application", APPLICATION);
        response.put("executedAt", executedAt);
        response.put("status", status);
        response.put("manifestPath", manifestFile.toAbsolutePath().normalize().toString());
        JsonArray items = new JsonArray();
        for (PlanItem item : plan.allItems()) {
            JsonObject obj = new JsonObject();
            obj.put("category", item.category);
            obj.put("subCategory", item.subCategory);
            obj.put("id", item.id);
            obj.put("location", item.location);
            obj.put("action", item.action.name());
            obj.put("result", item.result);
            obj.put("failureReason", item.failureReason == null ? "" : item.failureReason);
            items.add(obj);
        }
        response.put("items", items);
        return response;
    }

    private JsonObject priorCompletedResult(String operationId, JsonObject existing) {
        JsonObject response = new JsonObject();
        response.put("operationId", operationId);
        response.put("application", existing.getString("application", APPLICATION));
        response.put("executedAt", existing.getString("timestamp", Instant.now().toString()));
        response.put("status", "COMPLETED");
        response.put("manifestPath", manifestPath(operationId).toAbsolutePath().normalize()
                .toString());
        JsonArray items = new JsonArray();
        JsonArray entries = existing.getArray("entries");
        if (entries != null) {
            for (int i = 0; i < entries.size(); i++) {
                JsonObject entry = entries.getObject(i);
                if (entry == null) {
                    continue;
                }
                JsonObject obj = new JsonObject();
                obj.put("category", entry.getString("category",
                        entry.getString("objectCategory", "")));
                obj.put("subCategory", entry.getString("subCategory", ""));
                obj.put("id", entry.getString("id", entry.getString("objectId", "")));
                obj.put("location", entry.getString("location",
                        entry.getString("originalStorageLocation", "")));
                obj.put("action", entry.getString("action", ""));
                obj.put("result", entry.getString("result", ""));
                obj.put("failureReason", entry.getString("failureReason", ""));
                items.add(obj);
            }
        }
        response.put("items", items);
        return response;
    }

    private static String computePlanHash(Plan plan) {
        StringBuilder sb = new StringBuilder();
        sb.append(plan.scope).append('|');
        for (PlanCategory category : plan.categories) {
            sb.append(category.category).append('[');
            for (PlanItem item : category.items) {
                sb.append(item.category).append(':')
                        .append(item.subCategory).append(':')
                        .append(item.id).append(':')
                        .append(item.location).append(':')
                        .append(item.sizeBytes).append(':')
                        .append(item.updatedAtMillis).append(':')
                        .append(item.action.name()).append(':')
                        .append(item.reason).append(';');
            }
            sb.append(']');
        }
        return Hashing.sha256Hex(sb.toString().getBytes(StandardCharsets.UTF_8));
    }

    // ------------------------------------------------------------ manifest IO

    private Path manifestsDirectory() {
        return config.dataDir().resolve("clean").resolve("manifests")
                .toAbsolutePath().normalize();
    }

    private Path manifestPath(String operationId) {
        validateOperationId(operationId);
        return manifestsDirectory().resolve(operationId + ".json").normalize();
    }

    private static void validateOperationId(String operationId) {
        if (operationId == null || operationId.isBlank()
                || !operationId.matches("[A-Za-z0-9._-]+")
                || operationId.contains("..")) {
            throw new IllegalArgumentException("Invalid operationId");
        }
    }

    private void writeManifest(String operationId, JsonObject manifest) {
        Path dir = manifestsDirectory();
        Path target = manifestPath(operationId);
        if (!target.getParent().equals(dir)) {
            throw new IllegalArgumentException("Invalid operationId");
        }
        try {
            Files.createDirectories(dir);
            Path temp = dir.resolve(operationId + ".json.tmp-" + System.nanoTime());
            Files.writeString(temp, Json.write(manifest, true) + "\n", StandardCharsets.UTF_8);
            try {
                Files.move(temp, target, StandardCopyOption.REPLACE_EXISTING,
                        StandardCopyOption.ATOMIC_MOVE);
            } catch (java.nio.file.AtomicMoveNotSupportedException e) {
                Files.move(temp, target, StandardCopyOption.REPLACE_EXISTING);
            }
        } catch (IOException e) {
            throw new IllegalStateException("Failed to persist CLEAN manifest " + target + ": "
                    + e.getMessage(), e);
        }
    }

    private static JsonObject readManifestObject(Path manifestFile) {
        try {
            return Json.parseObject(Files.readString(manifestFile, StandardCharsets.UTF_8));
        } catch (Exception e) {
            throw new IllegalStateException("Failed to read CLEAN manifest " + manifestFile + ": "
                    + message(e), e);
        }
    }

    private static String normalizeScope(String scope) {
        String value = scope == null ? "" : scope.trim().toUpperCase(Locale.ROOT);
        if (!KNOWN_SCOPES.contains(value)) {
            throw new IllegalArgumentException("Unsupported CLEAN scope: " + scope);
        }
        return value;
    }

    private static String message(Throwable t) {
        if (t == null) {
            return "unknown error";
        }
        String msg = t.getMessage();
        return msg == null || msg.isBlank() ? t.getClass().getSimpleName() : msg;
    }
}
