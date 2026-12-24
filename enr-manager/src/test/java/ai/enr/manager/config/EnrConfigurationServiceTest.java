package ai.enr.manager.config;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.EnrConfig;
import ai.enr.runtime.EnrRuntime;
import ai.enr.runtime.RuntimeConfig;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

/** Independent ENR configuration system: lifecycle, validation, profiles, negotiation. */
class EnrConfigurationServiceTest {

    private EnrConfigurationService service(Path dir, EnrRuntime runtime) {
        EnrConfig legacy = EnrConfig.builder()
                .dataDir(dir)
                .modelsDir(dir.resolve("models"))
                .logDir(dir.resolve("logs"))
                .build();
        return new EnrConfigurationService(dir, legacy, runtime, dir.resolve("config"));
    }

    @Test
    void builtInDefaultsAndFilesAreIndependentAndValid(@TempDir Path tmp) {
        EnrConfigurationService svc = service(tmp, null);
        assertTrue(Files.isRegularFile(svc.configFile()));
        assertEquals(EnrConfigurationService.OWNER, svc.configuration().getString("owner"));
        assertEquals(1, svc.configuration().getInt("schemaVersion", 0));
        assertEquals("DEFAULT", svc.configuration().getString("activeProfile"));
        for (String section : new String[]{"runtime", "context", "generation", "reasoning",
                "tools", "security", "models", "providers", "permissions", "profiles"}) {
            assertTrue(svc.configuration().has(section), "missing section " + section);
        }
        JsonObject validation = svc.validate(svc.configuration());
        assertTrue(validation.getBoolean("valid", false), Json.write(validation, false));
        assertEquals(0, validation.getInt("errorCount", -1));
        assertTrue(svc.configFile().startsWith(tmp.resolve("config")));
        assertNotNull(svc.configuration().getObject("profiles").getObject("DEFAULT"));
        assertNotNull(svc.configuration().getObject("profiles").getObject("LOW_MEMORY"));
        assertNotNull(svc.configuration().getObject("profiles").getObject("HIGH_CONTEXT"));
        assertNotNull(svc.configuration().getObject("profiles").getObject("HIGH_THROUGHPUT"));
        assertNotNull(svc.configuration().getObject("profiles").getObject("MODEL_SPECIFIC"));
        // ENR default owns inference-only sections; never an EVO-Code/agent section.
        assertFalse(svc.configuration().has("agents"));
    }

    @Test
    void persistenceRevisionConflictAndAtomicBackupRollback(@TempDir Path tmp) {
        EnrConfigurationService svc = service(tmp, null);
        JsonObject proposed = svc.configuration();
        proposed.getObject("context").put("defaultContextTokens", 16384);
        long rev = proposed.getLong("revision", 1);
        JsonObject saved = svc.save(proposed, rev);
        assertTrue(saved.getBoolean("saved", false));
        assertEquals(rev + 1, saved.getLong("revision", 0));
        assertTrue(svc.backups().size() >= 1);
        assertTrue(saved.getObject("lifecycle").getBoolean("requiresModelReload", false));
        assertFalse(saved.getObject("lifecycle").getBoolean("requiresApplicationRestart", false));
        // Restart: reload from disk preserves revision and value.
        EnrConfigurationService reloaded = service(tmp, null);
        assertEquals(rev + 1, reloaded.configuration().getLong("revision", 0));
        assertEquals(16384, reloaded.configuration().getObject("context").getInt("defaultContextTokens", 0));
        // Stale revision is rejected without overwriting.
        JsonObject stale = reloaded.configuration();
        stale.getObject("context").put("defaultContextTokens", 8192);
        assertThrows(IllegalStateException.class, () -> reloaded.save(stale, rev));
        assertEquals(16384, reloaded.configuration().getObject("context").getInt("defaultContextTokens", 0));
        // Rollback restores the backup made before save.
        String backupId = reloaded.backups().getObject(0).getString("id");
        JsonObject rolledBack = reloaded.rollback(backupId);
        assertTrue(rolledBack.getBoolean("rolledBack", false));
        assertEquals(32768, reloaded.configuration().getObject("context").getInt("defaultContextTokens", 0));
        // Reset creates a backup and restores built-in defaults.
        long current = reloaded.configuration().getLong("revision", 1);
        JsonObject reset = reloaded.resetDefaults(current);
        assertTrue(reset.getBoolean("reset", false));
        assertEquals(32768, reloaded.configuration().getObject("context").getInt("defaultContextTokens", 0));
        assertTrue(reloaded.backups().size() >= 2);
    }

    @Test
    void validationRejectsInvalidConfiguration(@TempDir Path tmp) {
        EnrConfigurationService svc = service(tmp, null);
        JsonObject bad = svc.configuration();
        bad.getObject("context").put("defaultContextTokens", 999999);
        bad.getObject("context").put("outputReservationTokens", 500000);
        bad.getObject("generation").put("temperature", 9.0);
        bad.getObject("profiles").remove("DEFAULT");
        JsonObject res = svc.validate(bad);
        assertFalse(res.getBoolean("valid", false));
        assertTrue(res.getInt("errorCount", 0) >= 3);
        String text = Json.write(res, false);
        assertTrue(text.contains("context.defaultContextTokens"));
        assertTrue(text.contains("generation.temperature"));
        assertTrue(text.contains("activeProfile"));
        // Invalid save is rejected and leaves current revision untouched.
        long rev = svc.configuration().getLong("revision", 1);
        JsonObject saveRes = svc.save(bad, rev);
        assertFalse(saveRes.getBoolean("saved", false));
        assertEquals(rev, svc.configuration().getLong("revision", 1));
    }

    @Test
    void profileOverridesAreIndependentAndComposable(@TempDir Path tmp) {
        EnrConfigurationService svc = service(tmp, null);
        JsonObject cfg = svc.configuration();
        cfg.put("activeProfile", "LOW_MEMORY");
        JsonObject saved = svc.save(cfg, cfg.getLong("revision", 1));
        assertTrue(saved.getBoolean("saved", false));
        JsonObject effective = svc.effectiveConfiguration();
        assertEquals(4096, effective.getObject("context").getInt("defaultContextTokens", 0));
        assertEquals(16384, effective.getObject("context").getInt("runtimeMaxContextTokens", 0));
        assertEquals("minimal", effective.getObject("runtime").getString("gpuAllocationPolicy", ""));
        // Custom profile override persists and does not affect other profiles.
        JsonObject current = svc.configuration();
        JsonObject custom = new JsonObject();
        custom.put("description", "Engineering override");
        custom.put("builtIn", false);
        JsonObject overrides = new JsonObject();
        JsonObject context = new JsonObject();
        context.put("defaultContextTokens", 12288);
        overrides.put("context", context);
        custom.put("overrides", overrides);
        current.getObject("profiles").put("ENGINEERING", custom);
        current.put("activeProfile", "ENGINEERING");
        JsonObject saved2 = svc.save(current, current.getLong("revision", 1));
        assertTrue(saved2.getBoolean("saved", false));
        assertEquals(12288, svc.effectiveConfiguration().getObject("context").getInt("defaultContextTokens", 0));
        assertNotNull(svc.configuration().getObject("profiles").getObject("LOW_MEMORY"));
    }

    @Test
    void hybridPlacementConfigurationIsExposedValidatedAndApplied(@TempDir Path tmp) {
        EnrRuntime runtime = new EnrRuntime(RuntimeConfig.builder().preferredBackend("cpu").build());
        try {
            EnrConfigurationService svc = service(tmp, runtime);
            JsonObject rt = svc.configuration().getObject("runtime");
            assertEquals("cpu", rt.getString("placementPolicy", ""));
            assertEquals(512L << 20, rt.getLong("gpuReserveBytes", 0));
            assertEquals(0L, rt.getLong("gpuBudgetBytes", -1));
            assertEquals(4L << 30, rt.getLong("expertCacheBytes", 0));
            assertEquals("auto", rt.getString("kvPlacement", ""));
            assertEquals(0, rt.getInt("hybridContextTokens", -1));
            assertEquals(0, rt.getInt("hybridBatchSize", -1));

            JsonObject cfg = svc.configuration();
            JsonObject r = cfg.getObject("runtime");
            r.put("placementPolicy", "hybrid");
            r.put("gpuReserveBytes", 256L << 20);
            r.put("gpuBudgetBytes", 2L << 30);
            r.put("expertCacheBytes", 0L);
            r.put("kvPlacement", "host");
            r.put("hybridContextTokens", 2048);
            r.put("hybridBatchSize", 2);
            JsonObject saved = svc.save(cfg, cfg.getLong("revision", 1));
            assertTrue(saved.getBoolean("saved", false), Json.write(saved, false));
            assertTrue(saved.getObject("lifecycle").getBoolean("requiresModelReload", false));
            var applied = runtime.config();
            assertEquals("hybrid", applied.placementPolicy());
            assertEquals(256L << 20, applied.gpuReserveBytes());
            assertEquals(2L << 30, applied.gpuBudgetBytes());
            assertEquals(0L, applied.expertCacheBytes());
            assertEquals("host", applied.kvPlacement());
            assertEquals(2048, applied.hybridContextTokens());
            assertEquals(2, applied.hybridBatchSize());

            JsonObject bad = svc.configuration();
            bad.getObject("runtime").put("placementPolicy", "invalid");
            bad.getObject("runtime").put("kvPlacement", "invalid");
            bad.getObject("runtime").put("gpuBudgetBytes", -1L);
            JsonObject validation = svc.validate(bad);
            assertFalse(validation.getBoolean("valid", false));
            String text = Json.write(validation, false);
            assertTrue(text.contains("runtime.placementPolicy"), text);
            assertTrue(text.contains("runtime.kvPlacement"), text);
            assertTrue(text.contains("runtime.gpuBudgetBytes"), text);
        } finally {
            runtime.shutdown();
        }
    }

    @Test
    void exportImportAndModelNegotiation(@TempDir Path tmp) {
        EnrRuntime runtime = new EnrRuntime(RuntimeConfig.builder()
                .modelDirectories(java.util.List.of(tmp)).build());
        try {
            EnrConfigurationService svc = service(tmp, runtime);
            JsonObject exported = svc.exportConfiguration();
            assertTrue(exported.has("exportMetadata"));
            exported.getObject("context").put("defaultContextTokens", 16384);
            JsonObject imported = svc.importConfiguration(exported,
                    svc.configuration().getLong("revision", 1));
            assertTrue(imported.getBoolean("saved", false));
            assertEquals(16384, svc.configuration().getObject("context").getInt("defaultContextTokens", 0));
            assertFalse(svc.configuration().has("exportMetadata"));

            // MiMo 4096 vs 32768 architectural resolution: requested 32768 stays effective,
            // available input = effective - output reservation.
            JsonObject mimo = svc.negotiate(new JsonObject()
                    .put("model", "mimo-oracle")
                    .put("requiredContext", 32768)
                    .put("reservedOutput", 4096)
                    .put("requiredCapabilities", new JsonArray().add("chat").add("tool_calling")));
            assertEquals("READY", mimo.getString("status", ""));
            assertEquals(32768, mimo.getInt("requestedContext", 0));
            assertEquals(32768, mimo.getInt("effectiveContext", 0));
            assertEquals(4096, mimo.getInt("outputReservation", 0));
            assertEquals(28672, mimo.getInt("availableInputContext", 0));
            assertTrue(contains(mimo.getArray("capabilities"), "tool_calling"));
            assertEquals("ENR", mimo.getString("owner", ""));

            // Requested context beyond runtime/hardware bounds is never claimed active.
            JsonObject huge = svc.negotiate(new JsonObject()
                    .put("model", "mimo-oracle")
                    .put("requiredContext", 200000)
                    .put("reservedOutput", 4096));
            assertEquals("CONFLICT", huge.getString("status", ""));
            assertTrue(huge.getInt("effectiveContext", 0) < 200000);
            assertTrue(huge.getInt("effectiveContext", 0) <= 65536);
            assertTrue(huge.getArray("conflicts").size() >= 1);
            assertEquals("ENR", huge.getArray("conflicts").getObject(0).getString("owner", ""));

            // Nemotron reasoning + tool configuration is reported explicitly.
            JsonObject nemotron = svc.negotiate(new JsonObject()
                    .put("model", "nemotron")
                    .put("requiredContext", 32768)
                    .put("reservedOutput", 4096)
                    .put("requiredCapabilities", new JsonArray().add("chat").add("tool_calling").add("reasoning")));
            assertEquals("READY", nemotron.getString("status", ""));
            assertTrue(nemotron.getObject("reasoning").getBoolean("enabled", false));
            assertEquals("high", nemotron.getObject("reasoning").getString("defaultLevel", ""));
            assertEquals(3072, nemotron.getObject("reasoning").getInt("tokenBudget", 0));
            assertTrue(nemotron.getObject("toolCalling").getBoolean("nativeStructured", false));
            assertEquals("openai_tools", nemotron.getObject("toolCalling").getString("protocol", ""));
            assertTrue(nemotron.getObject("toolCalling").getBoolean("continueAfterToolResult", false));
            assertEquals(28672, nemotron.getInt("availableInputContext", 0));

            // Qwen3-Coder 32K is ready; 128K conflicts with the default 65536 runtime bound.
            JsonObject qwen32k = svc.negotiate(new JsonObject()
                    .put("model", "qwen3-coder")
                    .put("requiredContext", 32768)
                    .put("reservedOutput", 4096)
                    .put("requiredCapabilities", new JsonArray().add("chat").add("tool_calling")));
            assertEquals("READY", qwen32k.getString("status", ""));
            assertEquals(32768, qwen32k.getInt("effectiveContext", 0));
            assertEquals(131072, qwen32k.getInt("maxContext", 0));
            JsonObject qwen128k = svc.negotiate(new JsonObject()
                    .put("model", "qwen3-coder")
                    .put("requiredContext", 131072)
                    .put("reservedOutput", 4096));
            assertEquals("CONFLICT", qwen128k.getString("status", ""));
            assertEquals(65536, qwen128k.getInt("effectiveContext", 0));
            assertEquals(61440, qwen128k.getInt("availableInputContext", 0));

            // Another architecture family (Llama) is negotiated independently.
            JsonObject llama = svc.negotiate(new JsonObject()
                    .put("model", "llama")
                    .put("requiredContext", 32768)
                    .put("reservedOutput", 4096)
                    .put("requiredCapabilities", new JsonArray().add("chat").add("tool_calling")));
            assertEquals("READY", llama.getString("status", ""));
            assertEquals(32768, llama.getInt("effectiveContext", 0));

            // Unknown model and missing capability are explicit conflicts.
            JsonObject unknown = svc.negotiate(new JsonObject().put("model", "no-such-model"));
            assertEquals("UNKNOWN_MODEL", unknown.getString("status", ""));
            JsonObject gemmaReasoning = svc.negotiate(new JsonObject()
                    .put("model", "gemma")
                    .put("requiredCapabilities", new JsonArray().add("reasoning")));
            assertEquals("CONFLICT", gemmaReasoning.getString("status", ""));
        } finally {
            runtime.shutdown();
        }
    }

    private static boolean contains(JsonArray arr, String value) {
        for (int i = 0; i < arr.size(); i++) {
            if (value.equals(arr.getString(i))) return true;
        }
        return false;
    }
}
