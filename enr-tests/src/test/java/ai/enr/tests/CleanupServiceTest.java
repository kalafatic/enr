package ai.enr.tests;

import ai.enr.core.io.Hashing;
import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.EnrManager;
import ai.enr.manager.clean.CleanupService;
import ai.enr.manager.config.EnrConfigurationService;
import ai.enr.manager.logs.LogBuffer;
import ai.enr.manager.migration.ModelMigrationJournalEntry;
import ai.enr.manager.models.DownloadJob;
import ai.enr.manager.models.DownloadProgress;
import ai.enr.manager.models.DownloadState;
import ai.enr.manager.provider.Provider;
import ai.enr.manager.provider.ProviderRegistry;
import ai.enr.manager.provider.ProviderType;
import ai.enr.manager.store.ModelManifest;
import ai.enr.server.EnrServer;
import ai.enr.tests.modelmgmt.StubModelProvider;
import com.sun.net.httpserver.HttpServer;
import org.junit.jupiter.api.Test;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.FileTime;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Isolated CLEAN tests: retention, ownership, caches, manifests, API auth,
 * idempotency and retry semantics. All state lives under JUnit temp directories;
 * production ~/.enr is never touched.
 */
class CleanupServiceTest extends ManagerTestBase {

    private final HttpClient http = HttpClient.newBuilder().build();

    // ------------------------------------------------------------ helpers

    private void saveConfig(java.util.function.Consumer<JsonObject> mutator) {
        JsonObject current = manager.configuration().configuration();
        JsonObject proposed = EnrConfigurationService.deepCopy(current);
        mutator.accept(proposed);
        JsonObject result = manager.configuration().save(proposed,
                current.getLong("revision", 1L));
        assertTrue(result.getBoolean("saved", false), Json.write(result, false));
    }

    private static JsonObject findItem(JsonObject preview, String category, String subCategory,
                                      String id) {
        JsonArray categories = preview.getArray("categories");
        for (int i = 0; i < categories.size(); i++) {
            JsonObject cat = categories.getObject(i);
            if (!category.equals(cat.getString("category", ""))) {
                continue;
            }
            JsonArray items = cat.getArray("items");
            for (int j = 0; j < items.size(); j++) {
                JsonObject item = items.getObject(j);
                if (subCategory.equals(item.getString("subCategory", ""))
                        && id.equals(item.getString("id", ""))) {
                    return item;
                }
            }
        }
        return null;
    }

    private static JsonObject findCategory(JsonObject preview, String category) {
        JsonArray categories = preview.getArray("categories");
        for (int i = 0; i < categories.size(); i++) {
            JsonObject cat = categories.getObject(i);
            if (category.equals(cat.getString("category", ""))) {
                return cat;
            }
        }
        return null;
    }

    private static void assertCounts(JsonObject category) {
        int sum = category.getInt("retained", 0) + category.getInt("toDelete", 0)
                + category.getInt("blocked", 0) + category.getInt("excluded", 0);
        assertEquals(category.getInt("found", 0), sum,
                "found must equal retained+toDelete+blocked+excluded");
    }

    private static List<String> deleteIds(JsonObject preview, String category) {
        List<String> ids = new ArrayList<>();
        JsonObject cat = findCategory(preview, category);
        if (cat == null) return ids;
        JsonArray items = cat.getArray("items");
        for (int i = 0; i < items.size(); i++) {
            JsonObject item = items.getObject(i);
            if ("DELETE".equals(item.getString("action", ""))) {
                ids.add(item.getString("id", ""));
            }
        }
        return ids;
    }

    private void writeSyntheticModel(String id, long updatedAt) throws Exception {
        Path dir = manager.config().modelsDir().resolve(id);
        Files.createDirectories(dir);
        byte[] bytes = ("MODEL_" + id).getBytes(StandardCharsets.UTF_8);
        Path file = dir.resolve(id + ".gguf");
        Files.write(file, bytes);
        String digest = Hashing.sha256Hex(bytes);
        ModelManifest.owned(id, id + ".gguf", "gguf", digest, bytes.length, "import",
                updatedAt, dir, null, "ENR", updatedAt).write();
    }

    private ModelManifest importRealTinyWithUpdatedAt(String id, long updatedAt) throws Exception {
        ModelManifest imported = manager.store().importModel(FIXTURES.resolve("tiny-evo.gguf"), id);
        ModelManifest m = ModelManifest.read(imported.directory());
        ModelManifest rewritten = ModelManifest.owned(m.id(), m.fileName(), m.format(),
                m.digest(), m.sizeBytes(), m.source(), m.installedAt(), m.directory(),
                m.metadata(), "ENR", updatedAt);
        rewritten.write();
        return rewritten;
    }

    // ------------------------------------------------------------ settings

    @Test
    void settingsRetentionProfilesProvidersFallbackAndExecute() {
        saveConfig(cfg -> {
            JsonObject profiles = cfg.getObject("profiles");
            for (int i = 0; i < 12; i++) {
                String id = String.format("p%02d", i);
                JsonObject p = new JsonObject();
                p.put("description", id);
                p.put("builtIn", false);
                p.put("overrides", new JsonObject());
                p.put("updatedAt", 1000L);
                profiles.put(id, p);
            }
            JsonObject providers = cfg.getObject("providers");
            addTimestampProvider(providers, "r00", "updatedAt", "2026-01-01T00:00:00Z");
            addTimestampProvider(providers, "r01", "updated_at", "1700000000000");
            JsonObject r02 = addTimestampProvider(providers, "r02", null, null);
            r02.put("createdAt", 900L);
            addTimestampProvider(providers, "r03", "updatedAt", "not-a-date");
            providers.getObject("r03").put("createdAt", "2020-01-01T00:00:00Z");
            addTimestampProvider(providers, "r04", null, null);
            addTimestampProvider(providers, "r05", "updatedAt", "bad");
            providers.getObject("r05").put("createdAt", "bad-too");
            for (int i = 6; i <= 11; i++) {
                addTimestampProvider(providers, String.format("r%02d", i), null, null);
            }
        });

        JsonObject preview = manager.cleanup().preview("SETTINGS");
        assertEquals("ENR", preview.getString("application"));
        assertEquals(10, preview.getInt("settingsRetention", 0));
        assertEquals("SETTINGS", preview.getString("scope"));
        assertTrue(preview.getString("planHash", "").length() >= 32);
        JsonObject settings = findCategory(preview, "SETTINGS");
        assertNotNull(settings);
        assertCounts(settings);

        // Deterministic tie-break: updatedAt equal => id ascending; 10 newest non-protected.
        for (int i = 0; i < 10; i++) {
            JsonObject item = findItem(preview, "SETTINGS", "profiles", String.format("p%02d", i));
            assertNotNull(item);
            assertEquals("RETAIN", item.getString("action"));
            assertEquals(1000L, item.getLong("updatedAtMillis", -1));
        }
        for (int i = 10; i < 12; i++) {
            JsonObject item = findItem(preview, "SETTINGS", "profiles", String.format("p%02d", i));
            assertNotNull(item);
            assertEquals("DELETE", item.getString("action"));
            assertTrue(item.getString("reason", "").contains("older than retention"));
            assertEquals(manager.configuration().configFile().toAbsolutePath().normalize()
                    .toString(), item.getString("location"));
        }
        JsonObject defaultProfile = findItem(preview, "SETTINGS", "profiles", "DEFAULT");
        assertNotNull(defaultProfile);
        assertEquals("RETAIN", defaultProfile.getString("action"));
        assertEquals("protected", defaultProfile.getString("reason"));
        JsonObject lowMemory = findItem(preview, "SETTINGS", "profiles", "LOW_MEMORY");
        assertEquals("protected", lowMemory.getString("reason"));
        JsonObject modelDefault = findItem(preview, "SETTINGS", "models.profiles", "default");
        assertEquals("RETAIN", modelDefault.getString("action"));
        assertEquals("protected", modelDefault.getString("reason"));
        assertEquals("protected", findItem(preview, "SETTINGS", "providers", "native")
                .getString("reason"));
        assertEquals("protected", findItem(preview, "SETTINGS", "providers", "ollama")
                .getString("reason"));

        // Fallback chain: ISO-8601, epoch string, createdAt fallback, invalid => 0.
        JsonObject r00 = findItem(preview, "SETTINGS", "providers", "r00");
        JsonObject r01 = findItem(preview, "SETTINGS", "providers", "r01");
        JsonObject r02 = findItem(preview, "SETTINGS", "providers", "r02");
        JsonObject r03 = findItem(preview, "SETTINGS", "providers", "r03");
        JsonObject r04 = findItem(preview, "SETTINGS", "providers", "r04");
        JsonObject r05 = findItem(preview, "SETTINGS", "providers", "r05");
        JsonObject r11 = findItem(preview, "SETTINGS", "providers", "r11");
        assertEquals("RETAIN", r00.getString("action"));
        assertEquals(java.time.Instant.parse("2026-01-01T00:00:00Z").toEpochMilli(),
                r00.getLong("updatedAtMillis", -1));
        assertEquals(1700000000000L, r01.getLong("updatedAtMillis", -1));
        assertEquals("RETAIN", r02.getString("action"));
        assertEquals(900L, r02.getLong("updatedAtMillis", -1));
        assertEquals(java.time.Instant.parse("2020-01-01T00:00:00Z").toEpochMilli(),
                r03.getLong("updatedAtMillis", -1));
        assertEquals(0L, r04.getLong("updatedAtMillis", -1));
        assertEquals(0L, r05.getLong("updatedAtMillis", -1));
        assertEquals("DELETE", r11.getString("action"));
        assertEquals(0L, r11.getLong("updatedAtMillis", -1));
        assertEquals("DELETE", findItem(preview, "SETTINGS", "providers", "r10")
                .getString("action"));

        long revisionBefore = manager.configuration().configuration().getLong("revision", 1);
        String opId = preview.getString("operationId");
        JsonObject result = manager.cleanup().execute(opId, "SETTINGS", true);
        assertEquals("COMPLETED", result.getString("status"));
        assertEquals(opId, result.getString("operationId"));
        assertEquals("ENR", result.getString("application"));
        Path manifestPath = Path.of(result.getString("manifestPath"));
        assertTrue(Files.isRegularFile(manifestPath));

        JsonObject after = manager.configuration().configuration();
        assertFalse(after.getObject("profiles").has("p10"));
        assertFalse(after.getObject("profiles").has("p11"));
        assertTrue(after.getObject("profiles").has("p00"));
        assertTrue(after.getObject("profiles").has("DEFAULT"));
        assertFalse(after.getObject("providers").has("r10"));
        assertFalse(after.getObject("providers").has("r11"));
        assertTrue(after.getObject("providers").has("native"));
        assertTrue(after.getObject("providers").has("ollama"));
        assertTrue(after.getObject("models").getObject("profiles").has("default"));
        assertEquals(after.getLong("revision", 0), revisionBefore + 1);

        // Manifest schema and aliases.
        try {
            String raw = Files.readString(manifestPath);
            JsonObject manifest = Json.parseObject(raw);
            assertEquals(1, manifest.getInt("schemaVersion", 0));
            assertEquals("ENR", manifest.getString("application"));
            assertEquals(opId, manifest.getString("operationId"));
            assertEquals("SETTINGS", manifest.getString("scope"));
            assertEquals("COMPLETED", manifest.getString("status"));
            assertEquals(10, manifest.getInt("settingsRetention", 0));
            assertTrue(manifest.getObject("verification").getBoolean("passed", false));
            assertEquals(0, manifest.getObject("verification").getInt("remainingDeletes", -1));
            JsonArray entries = manifest.getArray("entries");
            assertNotNull(entries);
            assertTrue(entries.size() > 0);
            JsonObject first = entries.getObject(0);
            assertTrue(first.has("category"));
            assertTrue(first.has("objectCategory"));
            assertTrue(first.has("id"));
            assertTrue(first.has("objectId"));
            assertTrue(first.has("location"));
            assertTrue(first.has("originalStorageLocation"));
            assertFalse(raw.contains("api_key"));
        } catch (Exception e) {
            fail(e);
        }

        // Repeated execute on COMPLETED returns prior result without saving again.
        long revAfter = manager.configuration().configuration().getLong("revision", 0);
        JsonObject repeated = manager.cleanup().execute(opId, "SETTINGS", true);
        assertEquals("COMPLETED", repeated.getString("status"));
        assertEquals(result.getString("manifestPath"), repeated.getString("manifestPath"));
        assertEquals(revAfter, manager.configuration().configuration().getLong("revision", 0));
    }

    private static JsonObject addTimestampProvider(JsonObject providers, String id,
                                                   String tsKey, String tsValue) {
        JsonObject p = new JsonObject();
        p.put("type", "openai");
        p.put("enabled", false);
        if (tsKey != null) {
            p.put(tsKey, tsValue);
        }
        providers.put(id, p);
        return p;
    }

    @Test
    void fewerThanTenSettingsEntriesAreAllRetained() {
        JsonObject preview = manager.cleanup().preview("SETTINGS");
        JsonObject settings = findCategory(preview, "SETTINGS");
        assertNotNull(settings);
        assertCounts(settings);
        JsonArray items = settings.getArray("items");
        for (int i = 0; i < items.size(); i++) {
            JsonObject item = items.getObject(i);
            assertNotEquals("DELETE", item.getString("action"),
                    "fewer than 10 entries must not produce deletions: " + item);
        }
        JsonObject result = manager.cleanup().execute(
                preview.getString("operationId"), "SETTINGS", true);
        assertEquals("COMPLETED", result.getString("status"));
        assertTrue(result.getArray("items").size() > 0);
    }

    // ------------------------------------------------------------ backups

    @Test
    void configBackupsRetentionAccountsForPreSaveBackup() {
        // First save adds 11 custom profiles (p00..p10, tie at updatedAt=1000 -> p10 oldest delete).
        saveConfig(cfg -> {
            JsonObject profiles = cfg.getObject("profiles");
            for (int i = 0; i <= 10; i++) {
                String id = String.format("p%02d", i);
                JsonObject p = new JsonObject();
                p.put("description", id);
                p.put("builtIn", false);
                p.put("overrides", new JsonObject());
                p.put("updatedAt", 1000L);
                profiles.put(id, p);
            }
            cfg.getObject("context").put("defaultContextTokens", 20000);
        });
        // Nine more saves => exactly 10 backups.
        for (int i = 1; i < 10; i++) {
            final int value = 20000 + i;
            saveConfig(cfg -> cfg.getObject("context").put("defaultContextTokens", value));
        }
        assertEquals(10, manager.configuration().backups().size());
        JsonArray before = manager.configuration().backups();
        String oldestBefore = before.getObject(before.size() - 1).getString("id");

        JsonObject preview = manager.cleanup().preview("SETTINGS");
        JsonObject settings = findCategory(preview, "SETTINGS");
        assertCounts(settings);
        JsonObject p10 = findItem(preview, "SETTINGS", "profiles", "p10");
        assertEquals("DELETE", p10.getString("action"));
        JsonObject oldestPreview = findItem(preview, "SETTINGS", "backups", oldestBefore);
        assertEquals("DELETE", oldestPreview.getString("action"));
        JsonObject newestPreview = findItem(preview, "SETTINGS", "backups",
                before.getObject(0).getString("id"));
        assertEquals("RETAIN", newestPreview.getString("action"));

        JsonObject result = manager.cleanup().execute(
                preview.getString("operationId"), "SETTINGS", true);
        assertEquals("COMPLETED", result.getString("status"));
        assertFalse(manager.configuration().configuration().getObject("profiles").has("p10"));
        assertEquals(10, manager.configuration().backups().size());
        for (int i = 0; i < manager.configuration().backups().size(); i++) {
            assertNotEquals(oldestBefore,
                    manager.configuration().backups().getObject(i).getString("id"));
        }
        // Traversal validation on backup deletion.
        assertThrows(IllegalArgumentException.class,
                () -> manager.configuration().deleteBackup("../escape"));
        assertThrows(IllegalArgumentException.class,
                () -> manager.configuration().deleteBackup("sub/file.json"));
        assertThrows(IllegalArgumentException.class,
                () -> manager.configuration().deleteBackup("enr-config.json"));
        assertThrows(IllegalArgumentException.class,
                () -> manager.configuration().deleteBackup("..\\escape"));
    }

    // ------------------------------------------------------------ providers

    @Test
    void providerRegistryRetentionPreservesFieldsAndSecrets() {
        long base = 1_700_000_000_000L;
        for (int i = 0; i < 12; i++) {
            String id = String.format("prov%02d", i);
            Provider provider = new Provider(id, ProviderType.OPENAI, "Name " + id,
                    "http://127.0.0.1:9/v1", "sk-secret-" + id, true,
                    List.of("model-a", "model-b"), 111L, 222L, true, "OK", base, base - i * 1000L);
            manager.providers().put(provider);
        }
        JsonObject preview = manager.cleanup().preview("SETTINGS");
        String rawPreview = Json.write(preview, false);
        assertFalse(rawPreview.contains("sk-secret"));
        assertFalse(rawPreview.contains("\"api_key\""));
        // state.providers items are in SETTINGS category with subCategory state.providers.
        JsonObject p00 = findItem(preview, "SETTINGS", "state.providers", "prov00");
        assertNotNull(p00);
        assertEquals("RETAIN", p00.getString("action"));
        assertEquals("DELETE", findItem(preview, "SETTINGS", "state.providers", "prov10")
                .getString("action"));
        assertEquals("DELETE", findItem(preview, "SETTINGS", "state.providers", "prov11")
                .getString("action"));

        JsonObject result = manager.cleanup().execute(
                preview.getString("operationId"), "SETTINGS", true);
        assertEquals("COMPLETED", result.getString("status"));
        assertNull(manager.providers().get("prov10"));
        assertNull(manager.providers().get("prov11"));
        Provider remaining = manager.providers().get("prov00");
        assertNotNull(remaining);
        assertEquals(List.of("model-a", "model-b"), remaining.models());
        assertEquals(111L, remaining.modelsRefreshedAt());
        assertEquals(222L, remaining.lastTestAt());
        assertTrue(remaining.lastTestOk());
        assertEquals("OK", remaining.lastTestMessage());
        assertEquals("sk-secret-prov00", remaining.apiKey());

        // Reload from state.json restores all fields (previously dropped).
        ProviderRegistry reloaded = new ProviderRegistry(
                manager.config().dataDir(), new LogBuffer(20));
        Provider restored = reloaded.get("prov00");
        assertNotNull(restored);
        assertEquals(List.of("model-a", "model-b"), restored.models());
        assertEquals(111L, restored.modelsRefreshedAt());
        assertEquals(222L, restored.lastTestAt());
        assertTrue(restored.lastTestOk());
        assertEquals("OK", restored.lastTestMessage());
        assertTrue(restored.createdAt() > 0);
        assertTrue(restored.updatedAt() > 0);
        JsonObject toJson = restored.toJson();
        assertFalse(Json.write(toJson, false).contains("sk-secret"));

        try {
            String rawManifest = Files.readString(Path.of(result.getString("manifestPath")));
            assertFalse(rawManifest.contains("sk-secret"));
            assertFalse(rawManifest.contains("\"api_key\""));
        } catch (Exception e) {
            fail(e);
        }
    }

    // ------------------------------------------------------------ models

    @Test
    void modelRetentionDeletesOnlyEnrOwnedObsoleteAndPreservesForeign() throws Exception {
        long base = 1_700_000_000_000L;
        for (int i = 0; i < 12; i++) {
            writeSyntheticModel(String.format("m%02d", i), base - i * 1000L);
        }
        // Legacy unowned manifest in modelsDir (no owner).
        Path legacyDir = manager.config().modelsDir().resolve("legacy");
        Files.createDirectories(legacyDir);
        Path legacyFile = legacyDir.resolve("legacy.gguf");
        Files.writeString(legacyFile, "LEGACY_BYTES");
        ModelManifest.of("legacy", "legacy.gguf", "gguf", "legacy-digest", 12,
                "import", base, legacyDir).write();

        // Ollama-discovered bare artifact.
        Path ollamaDir = manager.config().ollamaModelsDir();
        Files.createDirectories(ollamaDir);
        Path ollamaFile = ollamaDir.resolve("external-model.gguf");
        Files.writeString(ollamaFile, "OLLAMA_BYTES");

        // Shared digest: ENR-owned shared-enr matches a non-owned Ollama blob digest.
        Path sharedDir = manager.config().modelsDir().resolve("shared-enr");
        Files.createDirectories(sharedDir);
        byte[] sharedBytes = "SHARED_BYTES".getBytes(StandardCharsets.UTF_8);
        Path sharedFile = sharedDir.resolve("shared-enr.gguf");
        Files.write(sharedFile, sharedBytes);
        String sharedDigest = Hashing.sha256Hex(sharedBytes);
        ModelManifest.owned("shared-enr", "shared-enr.gguf", "gguf", sharedDigest,
                sharedBytes.length, "import", 1L, sharedDir, null, "ENR", 1L).write();
        Path ollamaBlob = ollamaDir.resolve("blobs").resolve("sha256-" + sharedDigest);
        Files.createDirectories(ollamaBlob.getParent());
        Files.write(ollamaBlob, sharedBytes);
        Path ollamaManifestDir = ollamaDir.resolve("manifests/registry.ollama.ai/library/shared");
        Files.createDirectories(ollamaManifestDir);
        Files.writeString(ollamaManifestDir.resolve("latest"),
                "{\"schemaVersion\":2,\"layers\":[{\"mediaType\":\"application/vnd.ollama.image.model\","
                        + "\"digest\":\"sha256:" + sharedDigest + "\",\"size\":"
                        + sharedBytes.length + "}]}");

        JsonObject preview = manager.cleanup().preview("EVO_MODELS");
        JsonObject regs = findCategory(preview, "EVO_MODEL_REGISTRATIONS");
        JsonObject artifacts = findCategory(preview, "EVO_MODEL_ARTIFACTS");
        assertNotNull(regs);
        assertNotNull(artifacts);
        assertCounts(regs);
        assertCounts(artifacts);

        for (int i = 0; i < 10; i++) {
            String id = String.format("m%02d", i);
            assertEquals("RETAIN", findItem(preview, "EVO_MODEL_REGISTRATIONS",
                    "registrations", id).getString("action"));
            JsonObject artifact = findItem(preview, "EVO_MODEL_ARTIFACTS", "artifacts", id);
            assertNotNull(artifact);
            assertEquals("RETAIN", artifact.getString("action"));
            assertTrue(artifact.getLong("sizeBytes", 0) > 0);
        }
        for (int i = 10; i < 12; i++) {
            String id = String.format("m%02d", i);
            JsonObject reg = findItem(preview, "EVO_MODEL_REGISTRATIONS", "registrations", id);
            assertEquals("DELETE", reg.getString("action"));
            JsonObject artifact = findItem(preview, "EVO_MODEL_ARTIFACTS", "artifacts", id);
            assertEquals("DELETE", artifact.getString("action"));
        }
        JsonObject legacy = findItem(preview, "EVO_MODEL_REGISTRATIONS", "registrations", "legacy");
        assertNotNull(legacy);
        assertEquals("EXCLUDE", legacy.getString("action"));
        assertEquals("ownership not proven", legacy.getString("reason"));
        JsonObject legacyArtifact = findItem(preview, "EVO_MODEL_ARTIFACTS", "artifacts", "legacy");
        assertNotNull(legacyArtifact);
        assertEquals("EXCLUDE", legacyArtifact.getString("action"));

        JsonObject external = findItem(preview, "EVO_MODEL_REGISTRATIONS", "registrations",
                "external-model");
        assertNotNull(external);
        assertEquals("EXCLUDE", external.getString("action"));
        assertEquals("external or Ollama-managed", external.getString("reason"));
        assertNotNull(findItem(preview, "EVO_MODEL_ARTIFACTS", "artifacts", "external-model"));

        JsonObject sharedEnr = findItem(preview, "EVO_MODEL_REGISTRATIONS", "registrations",
                "shared-enr");
        assertNotNull(sharedEnr);
        assertEquals("BLOCK", sharedEnr.getString("action"));
        assertTrue(sharedEnr.getString("reason", "").contains("shared artifact digest"));
        JsonObject sharedOllama = findItem(preview, "EVO_MODEL_REGISTRATIONS", "registrations",
                "shared:latest");
        assertNotNull(sharedOllama);
        assertEquals("EXCLUDE", sharedOllama.getString("action"));
        assertEquals("external or Ollama-managed", sharedOllama.getString("reason"));

        JsonObject result = manager.cleanup().execute(
                preview.getString("operationId"), "EVO_MODELS", true);
        assertEquals("COMPLETED", result.getString("status"));
        for (int i = 10; i < 12; i++) {
            String id = String.format("m%02d", i);
            assertNull(manager.store().find(id));
            assertFalse(Files.exists(manager.config().modelsDir().resolve(id)));
        }
        for (int i = 0; i < 10; i++) {
            assertNotNull(manager.store().find(String.format("m%02d", i)));
        }
        assertTrue(Files.isDirectory(legacyDir));
        assertTrue(Files.isRegularFile(legacyFile));
        assertTrue(Files.isRegularFile(ollamaFile));
        assertTrue(Files.isRegularFile(sharedFile));
        assertTrue(Files.isRegularFile(ollamaBlob));
        assertNotNull(manager.store().find("legacy"));
        assertNotNull(manager.store().find("external-model"));
        assertNotNull(manager.store().find("shared-enr"));
        assertNotNull(manager.listModels().getArray("models"));

        try {
            String raw = Files.readString(Path.of(result.getString("manifestPath")));
            assertFalse(raw.contains("MODEL_m00"));
            assertFalse(raw.contains("SHARED_BYTES"));
            assertFalse(raw.contains("api_key"));
            assertFalse(raw.contains("conversation"));
            JsonObject manifest = Json.parseObject(raw);
            assertEquals("COMPLETED", manifest.getString("status"));
            assertTrue(manifest.getObject("verification").getBoolean("passed", false));
            assertEquals(0, manifest.getObject("verification").getInt("remainingDeletes", -1));
        } catch (Exception e) {
            fail(e);
        }
    }

    @Test
    void symlinkEscapeAndIdMismatchAreNotOwnedAndPreserved() throws Exception {
        // Symlinked model directory escaping modelsDir.
        Path outside = tempDir.resolve("outside-model");
        Files.createDirectories(outside);
        byte[] bytes = "OUTSIDE_BYTES".getBytes(StandardCharsets.UTF_8);
        Path outsideFile = outside.resolve("escape.gguf");
        Files.write(outsideFile, bytes);
        String digest = Hashing.sha256Hex(bytes);
        ModelManifest.owned("escape", "escape.gguf", "gguf", digest, bytes.length,
                "import", 1L, outside, null, "ENR", 1L).write();
        Path link = manager.config().modelsDir().resolve("escape");
        Files.createSymbolicLink(link, outside);

        // Manifest id does not match its directory registration.
        Path mismatchDir = manager.config().modelsDir().resolve("registered-dir");
        Files.createDirectories(mismatchDir);
        Path mismatchFile = mismatchDir.resolve("mismatch.gguf");
        Files.writeString(mismatchFile, "MISMATCH");
        ModelManifest.owned("mismatch", "mismatch.gguf", "gguf",
                Hashing.sha256Hex("MISMATCH".getBytes(StandardCharsets.UTF_8)), 8,
                "import", 2L, mismatchDir, null, "ENR", 2L).write();

        JsonObject preview = manager.cleanup().preview("EVO_MODELS");
        JsonObject escape = findItem(preview, "EVO_MODEL_REGISTRATIONS", "registrations",
                "escape");
        assertNotNull(escape);
        assertEquals("EXCLUDE", escape.getString("action"));
        assertEquals("ownership not proven", escape.getString("reason"));
        JsonObject mismatch = findItem(preview, "EVO_MODEL_REGISTRATIONS", "registrations",
                "mismatch");
        assertNotNull(mismatch);
        assertEquals("EXCLUDE", mismatch.getString("action"));
        assertEquals("ownership not proven", mismatch.getString("reason"));

        JsonObject result = manager.cleanup().execute(
                preview.getString("operationId"), "EVO_MODELS", true);
        assertEquals("COMPLETED", result.getString("status"));
        assertTrue(Files.isRegularFile(outsideFile));
        assertTrue(Files.isSymbolicLink(link));
        assertTrue(Files.isRegularFile(mismatchFile));
    }

    @Test
    void activeSessionModelIsBlockedAndNeverDeleted() throws Exception {
        importRealTinyWithUpdatedAt("active-old", 1L);
        for (int i = 0; i < 10; i++) {
            writeSyntheticModel(String.format("n%02d", i), 1000L + i);
        }
        manager.startModel("active-old", "cpu");
        var session = manager.runtime().createSession("active-old");
        try {
            JsonObject preview = manager.cleanup().preview("EVO_MODELS");
            JsonObject item = findItem(preview, "EVO_MODEL_REGISTRATIONS", "registrations",
                    "active-old");
            assertNotNull(item);
            assertEquals("BLOCK", item.getString("action"));
            assertTrue(item.getString("reason", "").contains("active inference"));
            JsonObject result = manager.cleanup().execute(
                    preview.getString("operationId"), "EVO_MODELS", true);
            assertEquals("COMPLETED", result.getString("status"));
            assertTrue(Files.isDirectory(manager.config().modelsDir().resolve("active-old")));
            assertNotNull(manager.runtime().models().get("active-old"));
        } finally {
            manager.runtime().deleteSession(session.id());
        }
    }

    @Test
    void forceDeleteRemovesBlockedRuntimeSessionAndOwnedModel() throws Exception {
        importRealTinyWithUpdatedAt("active-force", 1L);
        for (int i = 0; i < 10; i++) {
            writeSyntheticModel(String.format("n%02d", i), 1000L + i);
        }
        manager.startModel("active-force", "cpu");
        var session = manager.runtime().createSession("active-force");
        try {
            JsonObject preview = manager.cleanup().preview("GLOBAL");
            JsonObject modelItem = findItem(preview, "EVO_MODEL_REGISTRATIONS",
                    "registrations", "active-force");
            assertNotNull(modelItem);
            assertEquals("BLOCK", modelItem.getString("action"));
            JsonObject sessionItem = findItem(preview, "SESSIONS", "runtime-sessions",
                    session.id());
            assertNotNull(sessionItem);
            assertEquals("BLOCK", sessionItem.getString("action"));
            String opId = preview.getString("operationId");

            JsonObject result = manager.cleanup().execute(opId, "GLOBAL", true, true);
            assertEquals("COMPLETED", result.getString("status"), Json.write(result, false));
            assertTrue(manager.runtime().sessions().find(session.id()).isEmpty());
            assertFalse(Files.exists(manager.config().modelsDir().resolve("active-force")));
            assertNull(manager.store().find("active-force"));
            JsonObject manifest = manager.cleanup().manifest(opId);
            assertTrue(manifest.getBoolean("forceDelete", false));
        } finally {
            try {
                manager.runtime().deleteSession(session.id());
            } catch (RuntimeException ignored) {
                // already removed by force CLEAN
            }
        }
    }

    @Test
    void activeModelConfigurationBlocksObsoleteModel() throws Exception {
        writeSyntheticModel("deepseek", 1L);
        for (int i = 0; i < 10; i++) {
            writeSyntheticModel(String.format("n%02d", i), 1000L + i);
        }
        JsonObject preview = manager.cleanup().preview("EVO_MODELS");
        JsonObject item = findItem(preview, "EVO_MODEL_REGISTRATIONS", "registrations",
                "deepseek");
        assertNotNull(item);
        assertEquals("BLOCK", item.getString("action"));
        assertEquals("active model configuration", item.getString("reason"));
        JsonObject result = manager.cleanup().execute(
                preview.getString("operationId"), "EVO_MODELS", true);
        assertEquals("COMPLETED", result.getString("status"));
        assertTrue(Files.isDirectory(manager.config().modelsDir().resolve("deepseek")));
    }

    @Test
    void loadedIdleObsoleteModelIsSafelyUnloadedBeforeDelete() throws Exception {
        importRealTinyWithUpdatedAt("idle-old", 1L);
        for (int i = 0; i < 10; i++) {
            writeSyntheticModel(String.format("n%02d", i), 1000L + i);
        }
        manager.startModel("idle-old", "cpu");
        assertNotNull(manager.runtime().models().get("idle-old"));
        JsonObject preview = manager.cleanup().preview("EVO_MODELS");
        JsonObject item = findItem(preview, "EVO_MODEL_REGISTRATIONS", "registrations",
                "idle-old");
        assertNotNull(item);
        assertEquals("DELETE", item.getString("action"));
        assertTrue(item.getString("reason", "").contains("safe unload")
                || item.getString("reason", "").contains("loaded idle"));
        JsonObject result = manager.cleanup().execute(
                preview.getString("operationId"), "EVO_MODELS", true);
        assertEquals("COMPLETED", result.getString("status"));
        assertNull(manager.runtime().models().get("idle-old"));
        assertNull(manager.store().find("idle-old"));
        assertFalse(Files.exists(manager.config().modelsDir().resolve("idle-old")));
    }

    // ------------------------------------------------------------ caches

    @Test
    void cachesCleanupPreservesActiveAndResumableResources() throws Exception {
        Path cacheData = tempDir.resolve("cache-data");
        Path cacheModels = tempDir.resolve("cache-models");
        Path cacheLogs = tempDir.resolve("cache-logs");
        Path cacheOllama = tempDir.resolve("cache-ollama");
        JsonObject providersConfig = new JsonObject();
        providersConfig.put("stub.endpoint", "");
        EnrConfig cfg = EnrConfig.builder()
                .host("127.0.0.1").port(0)
                .dataDir(cacheData)
                .modelsDir(cacheModels)
                .logDir(cacheLogs)
                .ollamaModelsDir(cacheOllama)
                .modelProviders(providersConfig)
                .build();
        EnrManager local = new EnrManager(cfg);
        StubModelProvider stub = StubModelProvider.instance("stub");
        HttpServer slow = null;
        try {
            stub.reset();
            stub.script(List.of(new DownloadProgress(DownloadState.COMPLETED, 100, 100, "",
                    List.of())));
            DownloadJob terminalJob = local.modelManagement().pullModel("stub", "done-model");
            long deadline = System.currentTimeMillis() + 5000;
            while (System.currentTimeMillis() < deadline) {
                var st = local.modelManagement().getDownloadStatus(terminalJob.jobId());
                if (st.isPresent() && st.get().terminal()) break;
                Thread.sleep(20);
            }
            stub.reset();
            stub.endlessLoop(50);
            DownloadJob activeJob = local.modelManagement().pullModel("stub", "active-model");
            stub.awaitPullStarted();

            // Active DownloadManager slow transfer with a .part under modelsDir.
            byte[] payload = new byte[2_000_000];
            java.util.Arrays.fill(payload, (byte) 5);
            slow = MockServers.slowFileServer(payload, 60);
            Path activeTarget = cacheModels.resolve("active-download.bin");
            String downloadJobId = local.downloads().start("slow-clean",
                    "http://127.0.0.1:" + slow.getAddress().getPort() + "/slow",
                    activeTarget, "", null);
            Path activePart = cacheModels.resolve("active-download.bin.part");
            long partDeadline = System.currentTimeMillis() + 5000;
            while (System.currentTimeMillis() < partDeadline && !Files.exists(activePart)) {
                Thread.sleep(20);
            }
            assertTrue(Files.isRegularFile(activePart), "active .part must exist");
            Path orphanPart = cacheModels.resolve("orphan.bin.part");
            Files.writeString(orphanPart, "ORPHAN_PART");

            // Migration journal: terminal, active/resumable, rollback-required.
            Path staging = local.migrations().stagingDirectory();
            Files.createDirectories(staging);
            Path activeStaged = staging.resolve("active-mig.gguf");
            Path rollbackStaged = staging.resolve("rollback-mig.gguf");
            Path orphanStaged = staging.resolve("orphan.gguf");
            Files.writeString(activeStaged, "ACTIVE_STAGED");
            Files.writeString(rollbackStaged, "ROLLBACK_STAGED");
            Files.writeString(orphanStaged, "ORPHAN_STAGED");
            String nowIso = java.time.Instant.now().toString();
            local.migrations().journal().save(ModelMigrationJournalEntry.fromJson(new JsonObject()
                    .put("id", "done-mig").put("ollama_model", "x")
                    .put("state", "COMPLETED").put("created_at", nowIso)
                    .put("updated_at", nowIso)));
            local.migrations().journal().save(ModelMigrationJournalEntry.fromJson(new JsonObject()
                    .put("id", "active-mig").put("ollama_model", "y")
                    .put("state", "IMPORTING").put("staged_path", activeStaged.toString())
                    .put("created_at", nowIso).put("updated_at", nowIso)));
            local.migrations().journal().save(ModelMigrationJournalEntry.fromJson(new JsonObject()
                    .put("id", "rollback-mig").put("ollama_model", "z")
                    .put("state", "ROLLBACK_REQUIRED")
                    .put("staged_path", rollbackStaged.toString())
                    .put("created_at", nowIso).put("updated_at", nowIso)));

            // Config corrupt/temp artifacts and migration temp files.
            Path configDir = local.configuration().configDirectory();
            Path staleConfigTmp = configDir.resolve("enr-config.json.tmp-stale");
            Path recentConfigTmp = configDir.resolve("enr-config.json.tmp-recent");
            Path corrupt = configDir.resolve("enr-config.json.corrupt-123");
            Files.writeString(staleConfigTmp, "STALE");
            Files.writeString(recentConfigTmp, "RECENT");
            Files.writeString(corrupt, "CORRUPT");
            long now = System.currentTimeMillis();
            long old = now - 120_000L;
            Files.setLastModifiedTime(staleConfigTmp, FileTime.fromMillis(old));
            Files.setLastModifiedTime(recentConfigTmp, FileTime.fromMillis(now));
            Files.setLastModifiedTime(corrupt, FileTime.fromMillis(now));
            Path journalDir = local.migrations().journal().directory();
            Path staleMigTmp = journalDir.resolve("done-mig.json.tmp-stale");
            Path recentMigTmp = journalDir.resolve("done-mig.json.tmp-recent");
            Files.writeString(staleMigTmp, "STALE");
            Files.writeString(recentMigTmp, "RECENT");
            Files.setLastModifiedTime(staleMigTmp, FileTime.fromMillis(old));
            Files.setLastModifiedTime(recentMigTmp, FileTime.fromMillis(now));

            JsonObject preview = local.cleanup().preview("GLOBAL");
            JsonObject caches = findCategory(preview, "CACHES");
            assertNotNull(caches);
            assertCounts(caches);
            // Settings categories present in GLOBAL, sessions/chats/projects/repos present with 0.
            assertEquals(0, findCategory(preview, "PROJECTS").getInt("found", -1));
            assertEquals(0, findCategory(preview, "CHATS").getInt("found", -1));
            assertEquals(0, findCategory(preview, "REPOSITORY_REGISTRATIONS").getInt("found", -1));
            assertNotNull(findCategory(preview, "SETTINGS"));
            assertNotNull(findCategory(preview, "SESSIONS"));

            assertEquals("DELETE", findItem(preview, "CACHES", "download-jobs",
                    terminalJob.jobId()).getString("action"));
            assertEquals("BLOCK", findItem(preview, "CACHES", "download-jobs",
                    activeJob.jobId()).getString("action"));
            assertEquals("DELETE", findItem(preview, "CACHES", "migration-journal",
                    "done-mig").getString("action"));
            assertEquals("BLOCK", findItem(preview, "CACHES", "migration-journal",
                    "active-mig").getString("action"));
            assertEquals("BLOCK", findItem(preview, "CACHES", "migration-journal",
                    "rollback-mig").getString("action"));
            assertEquals("DELETE", findItem(preview, "CACHES", "migration-staging",
                    "orphan.gguf").getString("action"));
            assertEquals("BLOCK", findItem(preview, "CACHES", "migration-staging",
                    "active-mig.gguf").getString("action"));
            assertEquals("BLOCK", findItem(preview, "CACHES", "migration-staging",
                    "rollback-mig.gguf").getString("action"));
            assertEquals("DELETE", findItem(preview, "CACHES", "download-parts",
                    "orphan.bin.part").getString("action"));
            JsonObject activePartItem = findItem(preview, "CACHES", "download-parts",
                    "active-download.bin.part");
            if (activePartItem != null) {
                assertEquals("BLOCK", activePartItem.getString("action"));
            }
            assertEquals("DELETE", findItem(preview, "CACHES", "config-artifacts",
                    "enr-config.json.tmp-stale").getString("action"));
            assertEquals("BLOCK", findItem(preview, "CACHES", "config-artifacts",
                    "enr-config.json.tmp-recent").getString("action"));
            assertEquals("DELETE", findItem(preview, "CACHES", "config-artifacts",
                    "enr-config.json.corrupt-123").getString("action"));
            assertNull(findItem(preview, "CACHES", "config-artifacts", "enr-config.json"));
            assertEquals("DELETE", findItem(preview, "CACHES", "migration-temp",
                    "done-mig.json.tmp-stale").getString("action"));
            assertEquals("BLOCK", findItem(preview, "CACHES", "migration-temp",
                    "done-mig.json.tmp-recent").getString("action"));

            JsonObject result = local.cleanup().execute(
                    preview.getString("operationId"), "GLOBAL", true);
            assertEquals("COMPLETED", result.getString("status"));
            assertTrue(local.modelManagement().getDownloadStatus(terminalJob.jobId()).isEmpty());
            var activeStatus = local.modelManagement().getDownloadStatus(activeJob.jobId())
                    .orElseThrow();
            assertFalse(activeStatus.terminal());
            assertTrue(local.migrations().journal().find("done-mig").isEmpty());
            assertFalse(Files.exists(journalDir.resolve("done-mig.json")));
            assertTrue(local.migrations().journal().find("active-mig").isPresent());
            assertTrue(local.migrations().journal().find("rollback-mig").isPresent());
            assertTrue(Files.exists(activeStaged));
            assertTrue(Files.exists(rollbackStaged));
            assertFalse(Files.exists(orphanStaged));
            assertFalse(Files.exists(orphanPart));
            assertFalse(Files.exists(staleConfigTmp));
            assertFalse(Files.exists(corrupt));
            assertTrue(Files.exists(recentConfigTmp));
            assertTrue(Files.exists(configDir.resolve("enr-config.json")));
            assertFalse(Files.exists(staleMigTmp));
            assertTrue(Files.exists(recentMigTmp));
            assertTrue(Files.isDirectory(cacheLogs));

            local.modelManagement().cancelDownload(activeJob.jobId());
            local.downloads().cancel(downloadJobId);
        } finally {
            stub.reset();
            if (slow != null) slow.stop(0);
            local.close();
        }
    }

    // ------------------------------------------------------------ API / retry / auth

    @Test
    void cleanApiPreviewExecuteManifestsAndRetrySemantics() throws Exception {
        saveConfig(cfg -> {
            JsonObject profiles = cfg.getObject("profiles");
            for (int i = 0; i <= 10; i++) {
                String id = String.format("p%02d", i);
                JsonObject p = new JsonObject();
                p.put("description", id);
                p.put("builtIn", false);
                p.put("overrides", new JsonObject());
                p.put("updatedAt", 1000L);
                profiles.put(id, p);
            }
        });
        JsonObject preview = client.getJson("/api/v1/clean/preview?scope=SETTINGS");
        String opId = preview.getString("operationId");
        assertNotNull(opId);
        assertEquals("SETTINGS", preview.getString("scope"));
        assertEquals(1, preview.getArray("categories").size());

        // Persisted preview manifest has status PREVIEW.
        JsonObject previewManifest = client.getJson("/api/v1/clean/manifests/" + opId);
        assertEquals("PREVIEW", previewManifest.getString("status"));
        assertEquals("ENR", previewManifest.getString("application"));
        assertTrue(previewManifest.has("entries"));

        // Execute validation errors.
        HttpResponse<String> noConfirm = postJsonRaw("/api/v1/clean/execute",
                new JsonObject().put("operationId", opId).put("scope", "SETTINGS")
                        .put("confirm", false));
        assertEquals(400, noConfirm.statusCode(), noConfirm.body());
        HttpResponse<String> missingPreview = postJsonRaw("/api/v1/clean/execute",
                new JsonObject().put("operationId", "does-not-exist")
                        .put("scope", "SETTINGS").put("confirm", true));
        assertEquals(409, missingPreview.statusCode(), missingPreview.body());
        HttpResponse<String> scopeMismatch = postJsonRaw("/api/v1/clean/execute",
                new JsonObject().put("operationId", opId).put("scope", "EVO_MODELS")
                        .put("confirm", true));
        assertEquals(409, scopeMismatch.statusCode(), scopeMismatch.body());

        HttpResponse<String> executed = postJsonRaw("/api/v1/clean/execute",
                new JsonObject().put("operationId", opId).put("scope", "SETTINGS")
                        .put("confirm", true));
        assertEquals(200, executed.statusCode(), executed.body());
        JsonObject result = Json.parseObject(executed.body());
        assertEquals("COMPLETED", result.getString("status"));
        assertEquals(opId, result.getString("operationId"));
        assertTrue(Files.isRegularFile(Path.of(result.getString("manifestPath"))));

        JsonObject manifests = client.getJson("/api/v1/clean/manifests");
        assertTrue(manifests.getArray("manifests").size() >= 1);
        boolean found = false;
        for (int i = 0; i < manifests.getArray("manifests").size(); i++) {
            if (opId.equals(manifests.getArray("manifests").getObject(i)
                    .getString("operationId", ""))) {
                found = true;
            }
        }
        assertTrue(found);

        JsonObject finalManifest = client.getJson("/api/v1/clean/manifests/" + opId);
        assertEquals("COMPLETED", finalManifest.getString("status"));
        assertTrue(finalManifest.getObject("verification").getBoolean("passed", false));
        assertEquals(0, finalManifest.getObject("verification").getInt("remainingDeletes", -1));

        // Idempotent repeated execute.
        HttpResponse<String> repeated = postJsonRaw("/api/v1/clean/execute",
                new JsonObject().put("operationId", opId).put("scope", "SETTINGS")
                        .put("confirm", true));
        assertEquals(200, repeated.statusCode(), repeated.body());
        JsonObject repeatedResult = Json.parseObject(repeated.body());
        assertEquals("COMPLETED", repeatedResult.getString("status"));
        assertEquals(result.getString("manifestPath"), repeatedResult.getString("manifestPath"));

        // Invalid operation ids are rejected with 400.
        HttpResponse<String> invalidId = http.send(HttpRequest.newBuilder()
                        .uri(URI.create(base + "/api/v1/clean/manifests/bad..id"))
                        .GET().build(), HttpResponse.BodyHandlers.ofString());
        assertEquals(400, invalidId.statusCode(), invalidId.body());
        assertThrows(IllegalArgumentException.class,
                () -> manager.cleanup().manifest("../escape"));

        // Interrupted (RUNNING) and PARTIAL manifests can be retried with re-planning.
        saveConfig(cfg -> {
            JsonObject profiles = cfg.getObject("profiles");
            for (int i = 0; i <= 10; i++) {
                String id = String.format("q%02d", i);
                JsonObject p = new JsonObject();
                p.put("description", id);
                p.put("builtIn", false);
                p.put("overrides", new JsonObject());
                p.put("updatedAt", 2000L);
                profiles.put(id, p);
            }
        });
        JsonObject preview2 = manager.cleanup().preview("SETTINGS");
        String op2 = preview2.getString("operationId");
        Path manifest2 = manager.config().dataDir().resolve("clean/manifests")
                .resolve(op2 + ".json");
        assertTrue(Files.isRegularFile(manifest2));
        JsonObject m2 = Json.parseObject(Files.readString(manifest2));
        m2.put("status", "RUNNING");
        Files.writeString(manifest2, Json.write(m2, true));
        JsonObject result2 = manager.cleanup().execute(op2, "SETTINGS", true);
        assertEquals("COMPLETED", result2.getString("status"));
        assertFalse(manager.configuration().configuration().getObject("profiles").has("q10"));

        saveConfig(cfg -> {
            JsonObject profiles = cfg.getObject("profiles");
            for (int i = 0; i <= 10; i++) {
                String id = String.format("w%02d", i);
                JsonObject p = new JsonObject();
                p.put("description", id);
                p.put("builtIn", false);
                p.put("overrides", new JsonObject());
                p.put("updatedAt", 3000L);
                profiles.put(id, p);
            }
        });
        JsonObject preview3 = manager.cleanup().preview("SETTINGS");
        String op3 = preview3.getString("operationId");
        Path manifest3 = manager.config().dataDir().resolve("clean/manifests")
                .resolve(op3 + ".json");
        JsonObject m3 = Json.parseObject(Files.readString(manifest3));
        m3.put("status", "PARTIAL");
        Files.writeString(manifest3, Json.write(m3, true));
        JsonObject result3 = manager.cleanup().execute(op3, "SETTINGS", true);
        assertEquals("COMPLETED", result3.getString("status"));
        assertFalse(manager.configuration().configuration().getObject("profiles").has("w10"));
    }

    @Test
    void executeRequiresAuthorizationWhenTokenConfigured() throws Exception {
        server.close();
        manager.close();
        EnrConfig config = EnrConfig.builder()
                .host("127.0.0.1").port(0)
                .dataDir(tempDir.resolve("auth-data"))
                .modelsDir(tempDir.resolve("auth-models"))
                .logDir(tempDir.resolve("auth-logs"))
                .ollamaModelsDir(tempDir.resolve("auth-ollama"))
                .authToken("clean-secret-token")
                .build();
        manager = new EnrManager(config);
        server = new EnrServer(manager, "127.0.0.1", 0);
        server.start();
        String securedBase = "http://127.0.0.1:" + server.port();

        HttpResponse<String> preview = http.send(HttpRequest.newBuilder()
                        .uri(URI.create(securedBase + "/api/v1/clean/preview?scope=SETTINGS"))
                        .GET().build(), HttpResponse.BodyHandlers.ofString());
        assertEquals(200, preview.statusCode(), preview.body());
        String opId = Json.parseObject(preview.body()).getString("operationId");

        HttpResponse<String> denied = http.send(HttpRequest.newBuilder()
                        .uri(URI.create(securedBase + "/api/v1/clean/execute"))
                        .header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString(new JsonObject()
                                .put("operationId", opId).put("scope", "SETTINGS")
                                .put("confirm", true).toString()))
                        .build(), HttpResponse.BodyHandlers.ofString());
        assertEquals(401, denied.statusCode(), denied.body());

        HttpResponse<String> allowed = http.send(HttpRequest.newBuilder()
                        .uri(URI.create(securedBase + "/api/v1/clean/execute"))
                        .header("Content-Type", "application/json")
                        .header("Authorization", "Bearer clean-secret-token")
                        .POST(HttpRequest.BodyPublishers.ofString(new JsonObject()
                                .put("operationId", opId).put("scope", "SETTINGS")
                                .put("confirm", true).toString()))
                        .build(), HttpResponse.BodyHandlers.ofString());
        assertEquals(200, allowed.statusCode(), allowed.body());
        JsonObject result = Json.parseObject(allowed.body());
        assertEquals("COMPLETED", result.getString("status"));
        String manifestRaw = Files.readString(Path.of(result.getString("manifestPath")));
        assertFalse(manifestRaw.contains("clean-secret-token"));
    }

    private HttpResponse<String> postJsonRaw(String path, JsonObject body) throws Exception {
        return http.send(HttpRequest.newBuilder()
                        .uri(URI.create(base + path))
                        .header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString(Json.write(body, false)))
                        .build(),
                HttpResponse.BodyHandlers.ofString());
    }
}
