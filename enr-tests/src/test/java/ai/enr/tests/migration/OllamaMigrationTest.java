package ai.enr.tests.migration;

import ai.enr.core.io.Hashing;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.EnrManager;
import ai.enr.manager.migration.ModelCompatibilityValidator;
import ai.enr.manager.migration.ModelMigrationCoordinator;
import ai.enr.manager.migration.ModelMigrationJournal;
import ai.enr.manager.migration.OllamaApiClient;
import ai.enr.manager.migration.OllamaArtifactResolver;
import ai.enr.manager.store.ModelManifest;
import ai.enr.manager.store.ModelStore;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Deterministic tests for Ollama → ENR model adoption. Uses a real fake Ollama
 * HTTP API server, real temporary Ollama manifest/blob layout, real ENR model
 * storage/GGUF introspection and real ENR native runtime inference (CPU on the
 * tiny-evo fixture). Never touches the production Ollama service or production
 * ENR runtime.
 */
class OllamaMigrationTest {

    private static final Path FIXTURES =
            Path.of("../enr-model-loader/src/test/resources/models").toAbsolutePath();
    private static final String MOVE = "MOVE_AFTER_VERIFICATION";
    private static final String COPY = "COPY_ONLY";

    @TempDir
    Path tempDir;

    private Path ollamaDir;
    private FakeOllamaServer ollama;
    private final List<EnrManager> managers = new ArrayList<>();
    private byte[] tiny;
    private byte[] evoQ4_0;
    private byte[] evoQ8_0;

    @BeforeEach
    void setUp() throws Exception {
        ollamaDir = tempDir.resolve("ollama-models");
        ollama = new FakeOllamaServer(ollamaDir);
        tiny = Files.readAllBytes(FIXTURES.resolve("tiny-evo.gguf"));
        evoQ4_0 = Files.readAllBytes(FIXTURES.resolve("evo-Q4_0.gguf"));
        evoQ8_0 = Files.readAllBytes(FIXTURES.resolve("evo-Q8_0.gguf"));
    }

    @AfterEach
    void tearDown() {
        for (int i = managers.size() - 1; i >= 0; i--) {
            try {
                managers.get(i).close();
            } catch (RuntimeException ignored) {
                // best effort test cleanup
            }
        }
        managers.clear();
        ollama.close();
    }

    private EnrConfig config(String preferredBackend, boolean allowCudaFallback) {
        return EnrConfig.builder()
                .host("127.0.0.1")
                .port(0)
                .dataDir(tempDir.resolve("enr").resolve("data"))
                .modelsDir(tempDir.resolve("enr").resolve("models"))
                .logDir(tempDir.resolve("enr").resolve("logs"))
                .ollamaModelsDir(ollamaDir)
                .modelProviders(new JsonObject().put("ollama.endpoint", ollama.baseUrl()))
                .preferredBackend(preferredBackend)
                .allowCudaFallback(allowCudaFallback)
                .defaultMaxTokens(16)
                .maxConcurrentSessions(16)
                .build();
    }

    private EnrManager manager() {
        return manager("cpu", true);
    }

    private EnrManager manager(String backend, boolean allowFallback) {
        EnrManager m = new EnrManager(config(backend, allowFallback));
        managers.add(m);
        return m;
    }

    private ModelMigrationCoordinator customCoordinator(EnrManager m, Boolean cudaOverride,
                                                         ModelMigrationCoordinator.Hook hook) {
        EnrConfig cfg = m.config();
        return new ModelMigrationCoordinator(m,
                new OllamaApiClient(ollama.baseUrl(), 2000, 5000, 3, 10),
                new OllamaArtifactResolver(cfg),
                new ModelCompatibilityValidator(cudaOverride),
                new ModelMigrationJournal(cfg.dataDir(), m.logBuffer()),
                hook);
    }

    private static List<String> states(JsonObject journal) {
        List<String> out = new ArrayList<>();
        var history = journal.getArray("history");
        for (int i = 0; i < history.size(); i++) {
            JsonObject ev = history.getObject(i);
            if (ev != null) {
                out.add(ev.getString("state", ""));
            }
        }
        return out;
    }

    private static int indexOfState(List<String> states, String state) {
        return states.indexOf(state);
    }

    private static JsonObject modelEntry(JsonObject discovery, String name) {
        var arr = discovery.getArray("models");
        for (int i = 0; i < arr.size(); i++) {
            JsonObject item = arr.getObject(i);
            if (item != null && name.equals(item.getString("name", ""))) {
                return item;
            }
        }
        fail("Model '" + name + "' not present in discovery: " + discovery);
        return null;
    }

    private void assertNoEnrModel(EnrManager manager, String id) {
        assertNull(manager.store().findManaged(id), "ENR registration must not exist for " + id);
        assertFalse(Files.exists(manager.config().modelsDir().resolve(id)),
                "ENR model directory must not exist for " + id);
        Path staged = manager.config().modelsDir().resolve(".imports");
        if (Files.isDirectory(staged)) {
            try (var stream = Files.list(staged)) {
                assertTrue(stream.findAny().isEmpty(), "No staged artifact should remain");
            } catch (IOException e) {
                fail(e);
            }
        }
    }

    // ------------------------------------------------------------ A, B, D

    @Test
    void discoverInstalledAndRunningModels() throws Exception {
        ollama.addModel("demo:latest", tiny, true);
        ollama.addModel("other:q8", evoQ8_0, false);
        EnrManager m = manager();
        JsonObject discovery = m.migrations().discover();
        assertTrue(discovery.getBoolean("available", false), discovery.toString());
        assertEquals(2, discovery.getArray("models").size());
        JsonObject demo = modelEntry(discovery, "demo:latest");
        assertEquals("latest", demo.getString("tag", ""));
        assertEquals(tiny.length, demo.getLong("size_bytes", 0));
        assertEquals("llama", demo.getString("architecture", ""));
        assertEquals("F32", demo.getString("quantization", ""));
        assertEquals(32, demo.getLong("context_length", 0));
        assertTrue(demo.getLong("parameter_count", 0) > 0);
        assertTrue(demo.getBoolean("running", false));
        assertEquals("running", demo.getString("ollama_state", ""));
        assertFalse(demo.getBoolean("enr_registered", true));
        assertTrue(demo.getObject("compatibility").getBoolean("supported", false));
        JsonObject other = modelEntry(discovery, "other:q8");
        assertFalse(other.getBoolean("running", true));
        assertEquals("stopped", other.getString("ollama_state", ""));
        assertEquals("Q8_0", other.getString("quantization", ""));
        assertFalse(ollama.psRequests.isEmpty(), "running state must be obtained from /api/ps");
        OllamaApiClient.ShowInfo show = m.migrations().ollamaClient().show("demo:latest");
        assertNotNull(show.details());
        assertEquals("llama", show.details().getString("family", ""));
        assertNotNull(show.modelInfo());
    }

    // ------------------------------------------------------------ C

    @Test
    void unloadOnlySelectedModel() throws Exception {
        ollama.addModel("selected:tag", tiny, true);
        ollama.addModel("other:tag", tiny, true);
        EnrManager m = manager();
        JsonObject journal = m.migrations().migrateSync("selected:tag", MOVE);
        assertEquals("COMPLETED", journal.getString("state", ""), journal.toString());
        assertEquals(List.of("selected:tag"), ollama.unloadCalls);
        assertTrue(ollama.isRunning("other:tag"), "other running Ollama model must remain loaded");
        assertNotNull(ollama.model("other:tag"), "other Ollama model must remain installed");
        assertNull(ollama.model("selected:tag"), "selected Ollama tag must be deleted in MOVE mode");
    }

    // ------------------------------------------------------------ D

    @Test
    void resolveCorrectGgufBlobFromOllamaManifest() throws Exception {
        String name = "hf.co/Qwen/Qwen3-14B-GGUF:Q4_K_M";
        ollama.addModel(name, tiny);
        OllamaArtifactResolver resolver = new OllamaArtifactResolver(ollamaDir, false);
        OllamaArtifactResolver.Resolution r = resolver.resolve(name);
        assertEquals(OllamaArtifactResolver.LAYOUT_SUPPORTED, r.status(), r.reason());
        assertEquals(ollamaDir.resolve("manifests")
                        .resolve(OllamaArtifactResolver.manifestRelativePath(name)).toAbsolutePath().normalize(),
                r.manifestPath().toAbsolutePath().normalize());
        String digest = Hashing.sha256Hex(tiny);
        Path expectedBlob = ollamaDir.resolve("blobs").resolve("sha256-" + digest);
        assertEquals(expectedBlob.toAbsolutePath().normalize(),
                r.weightBlob().toAbsolutePath().normalize());
        assertEquals(digest, r.weightDigest());
        assertEquals("llama", r.ggufMetadata().getString("architecture", ""));
        assertTrue(r.toJson().getString("weight_blob", "").endsWith("sha256-" + digest));
    }

    // ------------------------------------------------------------ E

    @Test
    void detectUnsupportedMultiComponentLayouts() throws Exception {
        ollama.addModelWithExtraLayer("vision:latest", tiny,
                "application/vnd.ollama.image.projector", "projector-bytes".getBytes(StandardCharsets.UTF_8));
        ollama.addModelWithExtraLayer("adapter:latest", tiny,
                "application/vnd.ollama.image.adapter", "adapter-bytes".getBytes(StandardCharsets.UTF_8));
        EnrManager m = manager();
        JsonObject discovery = m.migrations().discover();
        JsonObject vision = modelEntry(discovery, "vision:latest");
        assertEquals("UNSUPPORTED_MODEL_LAYOUT",
                vision.getObject("compatibility").getString("status", ""));
        assertFalse(vision.getBoolean("compatible", true));
        assertFalse(vision.getBoolean("migratable", true));
        assertTrue(vision.getObject("compatibility").getString("reason", "").contains("projector"));
        JsonObject adapter = modelEntry(discovery, "adapter:latest");
        assertEquals("UNSUPPORTED_MODEL_LAYOUT",
                adapter.getObject("compatibility").getString("status", ""));
        assertTrue(adapter.getObject("compatibility").getString("reason", "").contains("adapter"));
        JsonObject journal = m.migrations().migrateSync("vision:latest", MOVE);
        assertEquals("FAILED_DISCOVERY", journal.getString("state", ""));
        assertTrue(journal.getString("error", "").contains("projector")
                || journal.getString("detail", "").contains("projector"));
        assertNotNull(ollama.model("vision:latest"), "Ollama model must be retained");
        assertTrue(ollama.unloadCalls.isEmpty(), "discovery failure must stop before unload");
        assertTrue(ollama.deleteCalls.isEmpty());
        assertNoEnrModel(m, ModelStore.sanitizeId("vision:latest"));
    }

    // ------------------------------------------------------------ F, G, H, K, L, M/N

    @Test
    void successfulMoveImportRegistersValidatesAndDeletesOnlyAfterValidation() throws Exception {
        ollama.addModel("adoptme:latest", tiny, true);
        ollama.addModel("other:latest", tiny, false);
        EnrManager m = manager();
        JsonObject journal = m.migrations().migrateSync("adoptme:latest", MOVE);
        assertEquals("COMPLETED", journal.getString("state", ""), journal.toString());
        String sourceSha = Hashing.sha256Hex(tiny);
        assertEquals(sourceSha, journal.getString("source_sha256", ""));
        assertEquals(sourceSha, journal.getString("destination_sha256", ""));
        assertTrue(journal.getObject("report").getBoolean("hashes_match", false));
        assertEquals("adoptme:latest", journal.getString("enr_model_id", ""));
        Path target = Path.of(journal.getString("enr_target_path", ""));
        assertTrue(Files.isRegularFile(target));
        assertFalse(Files.isSymbolicLink(target), "imported artifact must not be a symlink");
        assertTrue(target.startsWith(m.config().modelsDir().toAbsolutePath()));

        ModelStore.StoredModel managed = m.store().findManaged("adoptme:latest");
        assertNotNull(managed, "model must be registered through ENR ModelStore");
        assertTrue(managed.manifest().source().startsWith("import:ollama:"));
        assertEquals(sourceSha, managed.manifest().digest());
        assertTrue(m.store().verify("adoptme:latest"));
        // No duplicate/overwriting: exactly one managed model.
        assertEquals(1, m.store().managedModels().size());

        JsonObject runtime = journal.getObject("runtime_validation");
        assertTrue(runtime.getBoolean("passed", false), runtime.toString());
        assertTrue(runtime.getBoolean("inference_passed", false), runtime.toString());
        assertTrue(runtime.getLong("generated_tokens", 0) > 0);
        assertFalse(runtime.getString("output_text", "").isBlank());
        assertTrue(runtime.getBoolean("unloaded", false));
        assertTrue(runtime.getBoolean("closed", false));
        assertTrue(runtime.getBoolean("vram_reclaimed", false));
        assertTrue(runtime.getBoolean("enr_registered", false));
        assertTrue(runtime.getBoolean("enr_accessible", false));
        assertTrue(journal.getBoolean("ollama_deleted", false));
        assertTrue(journal.getObject("report").getBoolean("post_delete_enr_load_passed", false));
        JsonObject post = journal.getObject("report").getObject("post_delete_enr_load");
        assertNotNull(post);
        assertTrue(post.getBoolean("passed", false), post.toString());

        // Deletion happened only after VALIDATED, and only the exact tag was requested.
        List<String> states = states(journal);
        int validated = indexOfState(states, "VALIDATED");
        int deleting = indexOfState(states, "DELETING_OLLAMA");
        int completed = indexOfState(states, "COMPLETED");
        assertTrue(validated > 0 && deleting > validated && completed > deleting,
                "state order must validate before deleting: " + states);
        assertEquals(List.of("adoptme:latest"), ollama.deleteCalls);
        assertNull(ollama.model("adoptme:latest"));
        assertNotNull(ollama.model("other:latest"), "other Ollama model must remain available");
        assertTrue(Files.isRegularFile(ollama.model("other:latest").manifestPath));

        // ENR remains functional: model details available and model loads after migration.
        assertNotNull(m.modelDetails("adoptme:latest"));
        m.startModel("adoptme:latest", "cpu");
        assertNotNull(m.runtime().models().get("adoptme:latest"));
        m.stopModel("adoptme:latest", false);
        assertNull(m.runtime().models().get("adoptme:latest"));
    }

    // ------------------------------------------------------------ M, N

    @Test
    void exactTagDeletionPreservesSharedBlobAndOtherTags() throws Exception {
        FakeOllamaServer.FakeModel one = ollama.addModel("shared:one", tiny, false);
        FakeOllamaServer.FakeModel two = ollama.addModel("shared:two", tiny, false);
        assertEquals(one.digest, two.digest, "fixture models must share the same blob");
        Path blob = ollamaDir.resolve("blobs").resolve("sha256-" + one.digest);
        byte[] blobBefore = Files.readAllBytes(blob);
        EnrManager m = manager();
        JsonObject journal = m.migrations().migrateSync("shared:one", MOVE);
        assertEquals("COMPLETED", journal.getString("state", ""), journal.toString());
        assertEquals(List.of("shared:one"), ollama.deleteCalls, "must delete exactly selected tag");
        assertNull(ollama.model("shared:one"));
        assertNotNull(ollama.model("shared:two"));
        assertTrue(Files.isRegularFile(two.manifestPath), "other tag manifest must remain");
        assertTrue(Files.isRegularFile(blob), "shared Ollama blob must remain");
        assertArrayEquals(blobBefore, Files.readAllBytes(blob), "shared blob content untouched");
        OllamaArtifactResolver resolver = new OllamaArtifactResolver(ollamaDir, false);
        assertEquals(OllamaArtifactResolver.LAYOUT_SUPPORTED, resolver.resolve("shared:two").status());
        assertNotNull(m.store().findManaged("shared:one"));
    }

    // ------------------------------------------------------------ T

    @Test
    void copyOnlyNeverDeletesOllamaModel() throws Exception {
        ollama.addModel("copy-model:latest", tiny, true);
        EnrManager m = manager();
        JsonObject journal = m.migrations().migrateSync("copy-model:latest", COPY);
        assertEquals("COMPLETED", journal.getString("state", ""), journal.toString());
        assertTrue(ollama.deleteCalls.isEmpty(), "COPY_ONLY must never call Ollama delete");
        assertNotNull(ollama.model("copy-model:latest"));
        assertFalse(journal.getBoolean("ollama_deleted", false));
        assertTrue(journal.getObject("report").getBoolean("ollama_retained", false));
        assertEquals("COPY_ONLY", journal.getString("mode", ""));
        assertNotNull(m.store().findManaged("copy-model:latest"));
        assertTrue(m.store().verify("copy-model:latest"));
    }

    // ------------------------------------------------------------ U

    @Test
    void idempotentRetriesReturnCompletedMigrationWithoutDuplicates() throws Exception {
        ollama.addModel("retry:latest", tiny, false);
        EnrManager m = manager();
        JsonObject first = m.migrations().migrateSync("retry:latest", MOVE);
        assertEquals("COMPLETED", first.getString("state", ""));
        String id = first.getString("id", "");
        JsonObject second = m.migrations().migrateSync("retry:latest", MOVE);
        assertEquals(id, second.getString("id", ""));
        assertEquals("COMPLETED", second.getString("state", ""));
        JsonObject recovered = m.migrations().recoverSync(id);
        assertEquals("COMPLETED", recovered.getString("state", ""));
        assertEquals(1, m.store().managedModels().size(), "no duplicate ENR registration");
        assertEquals(1, m.migrations().listMigrations().size());
        assertEquals(List.of("retry:latest"), ollama.deleteCalls, "no duplicate delete request");
    }

    // ------------------------------------------------------------ V

    @Test
    void existingEnrModelIsNeverOverwritten() throws Exception {
        ollama.addModel("existing:latest", tiny, false);
        EnrManager m = manager();
        ModelManifest existing = m.store().importModel(FIXTURES.resolve("evo.gguf"), "existing:latest");
        byte[] existingBytes = Files.readAllBytes(existing.modelFile());
        String existingSha = existing.digest();
        JsonObject journal = m.migrations().migrateSync("existing:latest", MOVE);
        assertEquals("FAILED_REGISTRATION", journal.getString("state", ""), journal.toString());
        assertNotNull(m.store().findManaged("existing:latest"));
        assertArrayEquals(existingBytes, Files.readAllBytes(existing.modelFile()),
                "existing ENR artifact must not be modified or overwritten");
        assertEquals(existingSha, m.store().findManaged("existing:latest").manifest().digest());
        assertNotNull(ollama.model("existing:latest"), "Ollama model must be preserved");
        assertTrue(ollama.unloadCalls.isEmpty());
        assertTrue(ollama.deleteCalls.isEmpty());
        assertTrue(journal.getString("error", "").contains("already registered")
                || journal.getString("detail", "").contains("already registered"));
    }

    // ------------------------------------------------------------ P

    @Test
    void rollbackAfterHashMismatchPreservesOllamaModel() throws Exception {
        String declared = "a".repeat(64);
        ollama.addTamperedModel("tampered:latest", tiny, declared);
        EnrManager m = manager();
        JsonObject journal = m.migrations().migrateSync("tampered:latest", MOVE);
        assertEquals("FAILED_INTEGRITY", journal.getString("state", ""), journal.toString());
        assertTrue(journal.getString("error", "").contains("SHA-256"));
        assertNotNull(ollama.model("tampered:latest"), "Ollama model must be preserved on hash mismatch");
        assertTrue(ollama.deleteCalls.isEmpty());
        assertEquals(0, ollama.unloadCalls.size(), "hash mismatch must fail before unload");
        assertNoEnrModel(m, ModelStore.sanitizeId("tampered:latest"));
    }

    // ------------------------------------------------------------ O

    @Test
    void rollbackAfterCopyFailureCleansIncompleteTempAndPreservesOllama() throws Exception {
        ollama.addModel("copyfail:latest", tiny, true);
        EnrManager m = manager();
        Path blocker = m.config().modelsDir().resolve(".imports");
        ollama.onUnload = server -> {
            try {
                Files.createDirectories(blocker.getParent());
                Files.writeString(blocker, "not-a-directory");
            } catch (IOException e) {
                throw new RuntimeException(e);
            }
        };
        JsonObject journal = m.migrations().migrateSync("copyfail:latest", MOVE);
        assertEquals("FAILED_IMPORT", journal.getString("state", ""), journal.toString());
        assertTrue(journal.getObject("rollback").getBoolean("performed", false), journal.toString());
        assertNotNull(ollama.model("copyfail:latest"));
        assertTrue(ollama.deleteCalls.isEmpty());
        assertNoEnrModel(m, ModelStore.sanitizeId("copyfail:latest"));
        assertTrue(Files.isRegularFile(blocker), "test blocker file itself is not migration artifact");
    }

    // ------------------------------------------------------------ Q

    @Test
    void rollbackAfterRegistrationFailureCleansStagedArtifactAndPreservesExistingTarget() throws Exception {
        ollama.addModel("regfail:latest", tiny, true);
        EnrManager m = manager();
        String id = ModelStore.sanitizeId("regfail:latest");
        Path targetDir = m.config().modelsDir().resolve(id);
        ollama.onUnload = server -> {
            try {
                Files.createDirectories(targetDir);
                Files.writeString(targetDir.resolve("existing.txt"), "do-not-touch");
            } catch (IOException e) {
                throw new RuntimeException(e);
            }
        };
        JsonObject journal = m.migrations().migrateSync("regfail:latest", MOVE);
        assertEquals("FAILED_REGISTRATION", journal.getString("state", ""), journal.toString());
        assertEquals("do-not-touch", Files.readString(targetDir.resolve("existing.txt")));
        assertNull(m.store().findManaged(id));
        assertNotNull(ollama.model("regfail:latest"));
        assertTrue(ollama.deleteCalls.isEmpty());
        assertFalse(Files.exists(m.migrations().stagingDirectory().resolve(journal.getString("id", "") + ".gguf")));
    }

    // ------------------------------------------------------------ R

    @Test
    void rollbackAfterInferenceFailurePreservesOllamaModel() throws Exception {
        ollama.addModel("inferfail:latest", tiny, true);
        EnrManager m = manager();
        ModelMigrationCoordinator.Hook failingInference = new ModelMigrationCoordinator.Hook() {
            @Override
            public void beforeInference(ai.enr.manager.migration.ModelMigrationJournalEntry entry,
                                        ai.enr.runtime.ModelInstance instance) {
                throw new IllegalStateException("simulated inference failure");
            }
        };
        ModelMigrationCoordinator coordinator = customCoordinator(m, null, failingInference);
        JsonObject journal = coordinator.migrateSync("inferfail:latest", MOVE);
        assertEquals("FAILED_VALIDATION", journal.getString("state", ""), journal.toString());
        assertFalse(journal.getObject("runtime_validation").getBoolean("passed", true));
        assertTrue(journal.getObject("runtime_validation").getString("error", "")
                .contains("simulated inference failure"));
        assertTrue(journal.getObject("rollback").getBoolean("removed_enr_registration", false),
                journal.toString());
        assertNull(m.store().findManaged("inferfail:latest"));
        assertFalse(Files.exists(m.config().modelsDir().resolve("inferfail:latest")));
        assertNotNull(ollama.model("inferfail:latest"), "Ollama model preserved on inference failure");
        assertTrue(ollama.deleteCalls.isEmpty());
        assertNull(m.runtime().models().get("inferfail:latest"));
    }

    // ------------------------------------------------------------ I

    @Test
    void rejectUnsupportedArchitectureAndRetainOllamaModel() throws Exception {
        byte[] unknown = minimalUnknownArchitectureGguf("unknown-family");
        ollama.addModel("unknown-arch:latest", unknown, false);
        EnrManager m = manager();
        JsonObject journal = m.migrations().migrateSync("unknown-arch:latest", MOVE);
        assertEquals("FAILED_VALIDATION", journal.getString("state", ""), journal.toString());
        assertEquals("UNSUPPORTED_ARCHITECTURE",
                journal.getObject("compatibility").getString("status", ""));
        assertTrue(journal.getObject("rollback").getBoolean("removed_enr_registration", false));
        assertNoEnrModel(m, ModelStore.sanitizeId("unknown-arch:latest"));
        assertNotNull(ollama.model("unknown-arch:latest"));
        assertTrue(ollama.deleteCalls.isEmpty());
    }

    // ------------------------------------------------------------ J

    @Test
    void rejectUnsupportedCudaQuantizationWithoutSilentCpuFallback() throws Exception {
        ollama.addModel("q4-model:latest", evoQ4_0, false);
        EnrManager m = manager("cuda", false);
        ModelCompatibilityValidator validator = new ModelCompatibilityValidator(true);
        Path q4File = tempDir.resolve("q4.gguf");
        Files.write(q4File, evoQ4_0);
        ModelCompatibilityValidator.Compatibility direct = validator.validate(
                q4File, "gguf", "cuda", false);
        assertEquals(ModelCompatibilityValidator.STATUS_UNSUPPORTED_CUDA_QUANTIZATION,
                direct.status(), direct.toString());
        assertFalse(direct.supported());
        assertTrue(direct.reason().contains("no silent CPU fallback"));
        // Explicit CPU preference is reported as an explicit CPU_FALLBACK, not FULL_GPU.
        ModelCompatibilityValidator.Compatibility cpu = validator.validate(
                q4File, "gguf", "cpu", true);
        assertEquals(ModelCompatibilityValidator.STATUS_SUPPORTED, cpu.status());
        assertEquals(ModelCompatibilityValidator.CLASS_CPU_FALLBACK, cpu.executionClass());

        ModelMigrationCoordinator coordinator = customCoordinator(m, true, new ModelMigrationCoordinator.Hook() {
        });
        JsonObject journal = coordinator.migrateSync("q4-model:latest", MOVE);
        assertEquals("FAILED_VALIDATION", journal.getString("state", ""), journal.toString());
        assertEquals("UNSUPPORTED_CUDA_QUANTIZATION",
                journal.getObject("compatibility").getString("status", ""));
        assertEquals(ModelCompatibilityValidator.CLASS_UNSUPPORTED,
                journal.getObject("compatibility").getString("execution_class", ""));
        assertTrue(journal.getObject("rollback").getBoolean("removed_enr_registration", false));
        assertNoEnrModel(m, ModelStore.sanitizeId("q4-model:latest"));
        assertNotNull(ollama.model("q4-model:latest"), "Ollama model preserved");
        assertTrue(ollama.deleteCalls.isEmpty());
    }

    // ------------------------------------------------------------ S

    private static final class SimulatedCrash extends Error {
        SimulatedCrash(String message) {
            super(message);
        }
    }

    @Test
    void recoverInterruptedMigrationAfterRestart() throws Exception {
        ollama.addModel("resume:latest", tiny, true);
        EnrManager first = manager();
        ModelMigrationCoordinator.Hook crashBeforeRegister = new ModelMigrationCoordinator.Hook() {
            @Override
            public void beforeRegister(ai.enr.manager.migration.ModelMigrationJournalEntry entry) {
                throw new SimulatedCrash("simulated process crash before registration");
            }
        };
        ModelMigrationCoordinator coordinator = customCoordinator(first, null, crashBeforeRegister);
        assertThrows(SimulatedCrash.class, () -> coordinator.migrateSync("resume:latest", MOVE));
        ModelMigrationJournal journalStore = coordinator.journal();
        List<ai.enr.manager.migration.ModelMigrationJournalEntry> entries = journalStore.list();
        assertEquals(1, entries.size());
        String migrationId = entries.get(0).toJson().getString("id", "");
        JsonObject interrupted = entries.get(0).toJson();
        assertEquals("IMPORTED", interrupted.getString("state", ""));
        Path staged = first.config().modelsDir().resolve(".imports").resolve(migrationId + ".gguf");
        assertTrue(Files.isRegularFile(staged), "staged artifact should exist at interruption");
        assertNull(first.store().findManaged("resume:latest"));
        // Simulate ENR restart: close the first manager and create a new one over
        // the same persistent data/models directories and same Ollama endpoint.
        managers.remove(first);
        first.close();

        EnrManager restarted = manager();
        JsonObject recovered = restarted.migrations().getMigration(migrationId);
        assertEquals("IMPORTED", recovered.getString("state", ""), "journal must survive restart");
        restarted.migrations().recoverPendingSync();
        JsonObject done = restarted.migrations().getMigration(migrationId);
        assertEquals("COMPLETED", done.getString("state", ""), done.toString());
        assertNotNull(restarted.store().findManaged("resume:latest"));
        assertTrue(restarted.store().verify("resume:latest"));
        assertNull(ollama.model("resume:latest"));
        assertFalse(Files.exists(staged), "staged file must be consumed/removed");
        assertEquals(List.of("resume:latest"), ollama.deleteCalls);
        List<String> recoveredStates = states(done);
        assertTrue(recoveredStates.contains("REGISTERED"));
        assertTrue(recoveredStates.contains("VALIDATED"));
        assertTrue(recoveredStates.contains("COMPLETED"));
    }

    // ------------------------------------------------------------ extra failure-state coverage

    @Test
    void unloadFailureStopsMigrationAndPreservesOllama() throws Exception {
        ollama.addModel("unloadfail:latest", tiny, true);
        ollama.failUnload = true;
        EnrManager m = manager();
        JsonObject journal = m.migrations().migrateSync("unloadfail:latest", MOVE);
        assertEquals("FAILED_UNLOAD", journal.getString("state", ""), journal.toString());
        assertTrue(ollama.isRunning("unloadfail:latest"));
        assertNotNull(ollama.model("unloadfail:latest"));
        assertTrue(ollama.deleteCalls.isEmpty());
        assertNoEnrModel(m, ModelStore.sanitizeId("unloadfail:latest"));
    }

    @Test
    void ollamaDeleteFailureKeepsValidatedEnrModelAndReportsFailedDelete() throws Exception {
        ollama.addModel("delfail:latest", tiny, true);
        ollama.failDelete = true;
        EnrManager m = manager();
        JsonObject journal = m.migrations().migrateSync("delfail:latest", MOVE);
        assertEquals("FAILED_OLLAMA_DELETE", journal.getString("state", ""), journal.toString());
        ModelStore.StoredModel managed = m.store().findManaged("delfail:latest");
        assertNotNull(managed, "successfully imported ENR model must be preserved");
        assertTrue(managed.artifactPresent());
        assertTrue(m.store().verify("delfail:latest"));
        assertNotNull(ollama.model("delfail:latest"), "Ollama model remains when delete fails");
        assertEquals(List.of("delfail:latest"), ollama.deleteCalls);
        assertFalse(journal.getBoolean("ollama_deleted", true));
        assertEquals("MOVE_AFTER_VERIFICATION", journal.getString("mode", ""));
    }

    // ------------------------------------------------------------ synthetic unsupported GGUF

    private static byte[] minimalUnknownArchitectureGguf(String architecture) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        out.writeBytes("GGUF".getBytes(StandardCharsets.US_ASCII));
        writeU32(out, 3); // version
        writeU64(out, 0); // tensor count
        writeU64(out, 2); // kv count
        writeString(out, "general.architecture");
        writeU32(out, 8); // string
        writeString(out, architecture);
        writeString(out, architecture + ".context_length");
        writeU32(out, 4); // uint32
        writeU32(out, 128);
        return out.toByteArray();
    }

    private static void writeString(ByteArrayOutputStream out, String s) {
        byte[] bytes = s.getBytes(StandardCharsets.UTF_8);
        writeU64(out, bytes.length);
        out.writeBytes(bytes);
    }

    private static void writeU32(ByteArrayOutputStream out, int v) {
        out.writeBytes(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v).array());
    }

    private static void writeU64(ByteArrayOutputStream out, long v) {
        out.writeBytes(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(v).array());
    }
}
