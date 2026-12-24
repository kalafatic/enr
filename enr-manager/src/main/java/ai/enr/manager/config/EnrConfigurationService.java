package ai.enr.manager.config;

import ai.enr.compute.DeviceInfo;
import ai.enr.compute.DeviceType;
import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.core.json.JsonValue;
import ai.enr.manager.EnrConfig;
import ai.enr.runtime.EnrRuntime;
import ai.enr.runtime.ModelInstance;
import ai.enr.runtime.RuntimeConfig;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Instant;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.function.Supplier;

/**
 * Independent ENR configuration subsystem.
 *
 * <p>ENR owns this configuration completely: it has its own configuration
 * directory ({@code <dataDir>/config}), its own versioned schema, validation,
 * profiles, backups, rollback, import/export and runtime-effective capability
 * reporting. It never reads or writes EVO-Code configuration files.</p>
 *
 * <p>The legacy {@code enr.yaml} remains the bootstrap configuration for server
 * binding/storage locations; the independent configuration file is
 * {@code enr-config.json} and owns inference-runtime settings (runtime, context,
 * generation, reasoning, tools, security, model profiles, providers, permissions
 * and profiles).</p>
 */
public final class EnrConfigurationService {

    public static final String OWNER = "ENR";
    public static final int SCHEMA_VERSION = 1;
    public static final String CONFIG_FILE_NAME = "enr-config.json";
    public static final String BACKUP_DIR_NAME = "backups";

    private final Path configDir;
    private final Path configFile;
    private final Path backupDir;
    private final EnrRuntime runtime;
    private final Supplier<JsonObject> legacyBootstrap;
    private JsonObject current;

    public EnrConfigurationService(Path dataDir, EnrConfig legacyConfig, EnrRuntime runtime) {
        this(dataDir, legacyConfig, runtime, null);
    }

    public EnrConfigurationService(Path dataDir, EnrConfig legacyConfig, EnrRuntime runtime,
                                   Path explicitConfigDir) {
        Path base = explicitConfigDir != null ? explicitConfigDir
                : configDirFrom(dataDir);
        this.configDir = base.toAbsolutePath();
        this.configFile = this.configDir.resolve(CONFIG_FILE_NAME);
        this.backupDir = this.configDir.resolve(BACKUP_DIR_NAME);
        this.runtime = runtime;
        this.legacyBootstrap = legacyConfig == null ? null : () -> bootstrapJson(legacyConfig);
        try {
            Files.createDirectories(this.configDir);
            Files.createDirectories(this.backupDir);
        } catch (IOException e) {
            throw new IllegalStateException("Cannot create ENR configuration directory "
                    + this.configDir + ": " + e.getMessage(), e);
        }
        this.current = loadOrInitialize();
        applyRuntimeSettings();
    }

    public static Path configDirFrom(Path dataDir) {
        String override = System.getProperty("enr.config.dir");
        if (override != null && !override.isBlank()) {
            return Path.of(override.strip());
        }
        return (dataDir == null ? Path.of(System.getProperty("user.home"), ".enr") : dataDir)
                .resolve("config");
    }

    public Path configDirectory() {
        return configDir;
    }

    public Path configFile() {
        return configFile;
    }

    public Path backupDirectory() {
        return backupDir;
    }

    private static JsonObject bootstrapJson(EnrConfig config) {
        JsonObject obj = new JsonObject();
        obj.put("host", config.host());
        obj.put("port", config.port());
        obj.put("webPort", config.webPort());
        obj.put("preferredBackend", config.preferredBackend());
        obj.put("allowCudaFallback", config.allowCudaFallback());
        obj.put("maxConcurrentSessions", config.maxConcurrentSessions());
        obj.put("defaultMaxTokens", config.defaultMaxTokens());
        obj.put("requestTimeoutSeconds", config.requestTimeoutSeconds());
        obj.put("placementPolicy", config.placementPolicy());
        obj.put("gpuReserveBytes", config.gpuReserveBytes());
        obj.put("gpuBudgetBytes", config.gpuBudgetBytes());
        obj.put("expertCacheBytes", config.expertCacheBytes());
        obj.put("kvPlacement", config.kvPlacement());
        obj.put("hybridContextTokens", config.hybridContextTokens());
        obj.put("hybridBatchSize", config.hybridBatchSize());
        obj.put("ollamaEndpoint", config.modelProviders()
                .getString("ollama.endpoint", "http://localhost:11434"));
        obj.put("apiAuthentication",
                config.authToken() == null || config.authToken().isBlank() ? "none" : "bearer");
        return obj;
    }

    // ------------------------------------------------------------ defaults

    /** Built-in optimized DEFAULT configuration for professional engineering inference. */
    public static JsonObject builtinDefaults(JsonObject legacy) {
        JsonObject root = new JsonObject();
        root.put("owner", OWNER);
        root.put("schemaVersion", SCHEMA_VERSION);
        root.put("revision", 1);
        root.put("activeProfile", "DEFAULT");

        JsonObject runtime = new JsonObject();
        runtime.put("gpuAllocationPolicy", "on_demand");
        runtime.put("cpuThreadPolicy", "balanced");
        runtime.put("cpuThreads", Math.max(4, Math.min(32,
                Runtime.getRuntime().availableProcessors() / 2)));
        runtime.put("cpuMemoryLimitBytes", 0L);
        runtime.put("gpuMemoryLimitBytes", 0L);
        runtime.put("modelLoadPolicy", "lazy");
        runtime.put("modelUnloadPolicy", "idle_eviction");
        runtime.put("maxResidentModels", 1);
        runtime.put("maxConcurrentSessions", legacy.getInt("maxConcurrentSessions", 8));
        runtime.put("maxConcurrentRequests", 8);
        runtime.put("batchMaxTokens", 512);
        runtime.put("kvCacheType", "f16");
        runtime.put("inferenceTimeoutSeconds", legacy.getInt("requestTimeoutSeconds", 300));
        runtime.put("cancellationEnabled", true);
        runtime.put("recoveryPolicy", "retry_once_after_eviction");
        runtime.put("preferredBackend", "cuda");
        runtime.put("allowCudaFallback", legacy.getBoolean("allowCudaFallback", true));
        // Hybrid placement / KV configuration: the ENR runtime reads these via the
        // configuration authority on startup and after save/reset/rollback/import.
        String legacyPlacement = legacy.getString("placementPolicy", "");
        if (legacyPlacement == null || legacyPlacement.isBlank()) {
            legacyPlacement = legacy.getString("preferredBackend", "cuda");
        }
        runtime.put("placementPolicy", legacyPlacement);
        runtime.put("gpuReserveBytes", legacy.getLong("gpuReserveBytes", 512L << 20));
        runtime.put("gpuBudgetBytes", legacy.getLong("gpuBudgetBytes", 0L));
        runtime.put("expertCacheBytes", legacy.getLong("expertCacheBytes", 4L << 30));
        runtime.put("kvPlacement", legacy.getString("kvPlacement", "auto"));
        runtime.put("hybridContextTokens", legacy.getInt("hybridContextTokens", 0));
        runtime.put("hybridBatchSize", legacy.getInt("hybridBatchSize", 0));
        root.put("runtime", runtime);

        JsonObject context = new JsonObject();
        context.put("defaultContextTokens", 32768);
        context.put("runtimeMaxContextTokens", 65536);
        context.put("outputReservationTokens", 4096);
        context.put("contextSafetyMarginTokens", 1024);
        context.put("automaticContextAllocation", true);
        context.put("memoryAwareContextReduction", true);
        context.put("contextValidation", true);
        root.put("context", context);

        JsonObject generation = new JsonObject();
        generation.put("outputTokenBudget", 4096);
        generation.put("temperature", 0.2);
        generation.put("topP", 0.9);
        generation.put("topK", 40);
        generation.put("repetitionPenalty", 1.05);
        generation.put("streaming", true);
        generation.put("stopSequences", new JsonArray());
        root.put("generation", generation);

        JsonObject reasoning = new JsonObject();
        reasoning.put("enabled", true);
        reasoning.put("defaultLevel", "medium");
        JsonArray levels = new JsonArray();
        levels.add("off").add("low").add("medium").add("high");
        reasoning.put("supportedLevels", levels);
        reasoning.put("tokenBudget", 2048);
        reasoning.put("modelSpecific", new JsonObject());
        root.put("reasoning", reasoning);

        JsonObject tools = new JsonObject();
        tools.put("nativeStructuredToolCalling", true);
        tools.put("chatTemplateCompatible", true);
        tools.put("parseToolCalls", true);
        tools.put("toolCallTermination", "stop_on_finish_reason");
        tools.put("continueAfterToolResult", true);
        JsonArray formats = new JsonArray();
        formats.add("openai_tools").add("native_json").add("prompt_json");
        tools.put("supportedFormats", formats);
        root.put("tools", tools);

        JsonObject security = new JsonObject();
        security.put("modelFileAccess", "read_only");
        security.put("endpointAccess", "loopback_only");
        security.put("resourceLimitsEnforced", true);
        security.put("processIsolation", "workspace_sandbox_when_available");
        security.put("apiAuthentication", legacy.getString("apiAuthentication", "none"));
        root.put("security", security);

        root.put("models", builtinModels());
        root.put("providers", builtinProviders(legacy));
        root.put("permissions", builtinPermissions());
        root.put("profiles", builtinProfiles());
        return root;
    }

    private static JsonObject builtinModels() {
        JsonObject models = new JsonObject();
        JsonObject profiles = new JsonObject();

        profiles.put("mimo-oracle", modelProfile(
                "qwen35", "gguf_bpe", "model_embedded",
                262144, 32768, 4096, true, true, 32768, 9527497632L,
                "openai_tools", true, 2048, "medium",
                "MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0",
                new String[]{"mimo", "mimo-v2.6", "MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0"}));
        profiles.put("nemotron", modelProfile(
                "nemotron_h", "gguf_bpe", "model_embedded",
                1048576, 32768, 4096, true, true, 16384, 3159493600L,
                "openai_tools", true, 3072, "high",
                "nvidia_Nemotron-H-8B-Reasoning-128K-Q2_K",
                new String[]{"nemotron-h", "nemotron-h-8b", "Nemotron-H", "nvidia_Nemotron-H-8B-Reasoning-128K-Q2_K"}));
        profiles.put("qwen3-coder", modelProfile(
                "qwen3", "gguf_bpe", "model_embedded",
                131072, 32768, 4096, true, true, 32768, 8000000000L,
                "openai_tools", true, 2048, "medium",
                "qwen3-coder-32k",
                new String[]{"qwen3-coder-32k", "qwen3-coder-128k", "qwen3-coder-30b-32k"}));
        profiles.put("qwen", modelProfile(
                "qwen3", "gguf_bpe", "model_embedded",
                40960, 16384, 2048, true, true, 65536, 3281732832L,
                "openai_tools", true, 1024, "medium",
                "Qwen3-8B",
                new String[]{"qwen2", "qwen3", "qwen2.5", "Qwen3-8B", "Qwen3-0.6B"}));
        profiles.put("deepseek", modelProfile(
                "deepseek", "gguf_bpe", "model_embedded",
                4096, 4096, 2048, true, true, 131072, 6706696928L,
                "openai_tools", true, 1024, "medium",
                "deepseek-moe-16b",
                new String[]{"deepseek-moe-16b-base-q2_k", "deepseek"}));
        profiles.put("deepseek2", modelProfile(
                "deepseek2", "gguf_bpe", "model_embedded",
                163840, 32768, 4096, true, true, 262144, 8000000000L,
                "openai_tools", true, 2048, "medium",
                "deepseek2",
                new String[]{"deepseek2", "deepseek-r1"}));
        profiles.put("llama", modelProfile(
                "llama3", "gguf_bpe", "model_embedded",
                131072, 32768, 4096, true, true, 131072, 2322151200L,
                "openai_tools", true, 1024, "medium",
                "Llama-3.2-3B",
                new String[]{"llama", "llama3", "DeepSeek-R1-Distill-Llama-3B.Q5_K_M"}));
        profiles.put("gemma", modelProfile(
                "gemma3", "gguf_bpe", "model_embedded",
                32768, 8192, 2048, false, true, 65536, 291546144L,
                "openai_tools", true, 0, "off",
                "gemma-3-270m",
                new String[]{"gemma", "gemma3", "gemma-3-270m-it-Q8_0"}));
        profiles.put("default", modelProfile(
                "default", "gguf_bpe", "model_embedded",
                32768, 8192, 2048, true, true, 131072, 0L,
                "prompt_json", true, 0, "off",
                "default",
                new String[]{}));
        models.put("profiles", profiles);
        return models;
    }

    private static JsonObject modelProfile(String adapter, String tokenizer, String chatTemplate,
                                            int maxContext, int contextAllocation, int outputBudget,
                                            boolean supportsReasoning, boolean supportsToolCalling,
                                            int kvBytesPerToken, long weightBytes,
                                            String toolProtocol, boolean nativeStructured,
                                            int reasoningBudget, String reasoningLevel,
                                            String modelId, String[] aliases) {
        JsonObject p = new JsonObject();
        p.put("modelId", modelId);
        p.put("architectureAdapter", adapter);
        p.put("tokenizer", tokenizer);
        p.put("chatTemplate", chatTemplate);
        JsonObject caps = new JsonObject();
        caps.put("maxContext", maxContext);
        caps.put("supportsReasoning", supportsReasoning);
        caps.put("supportsToolCalling", supportsToolCalling);
        caps.put("kvBytesPerToken", Math.max(1, kvBytesPerToken));
        caps.put("weightBytes", weightBytes);
        p.put("contextCapabilities", caps);
        p.put("contextAllocation", contextAllocation);
        p.put("outputBudget", outputBudget);
        JsonObject reasoning = new JsonObject();
        reasoning.put("enabled", supportsReasoning);
        reasoning.put("level", reasoningLevel);
        reasoning.put("tokenBudget", reasoningBudget);
        p.put("reasoning", reasoning);
        JsonObject tools = new JsonObject();
        tools.put("protocol", toolProtocol);
        tools.put("nativeStructured", nativeStructured);
        tools.put("continueAfterToolResult", true);
        p.put("toolProtocol", tools);
        JsonObject sampling = new JsonObject();
        sampling.put("temperature", 0.2);
        sampling.put("topP", 0.9);
        sampling.put("topK", 40);
        sampling.put("repetitionPenalty", 1.05);
        p.put("sampling", sampling);
        JsonObject resources = new JsonObject();
        resources.put("requiredVramBytes", weightBytes);
        resources.put("preferredBackend", "cuda");
        resources.put("cpuOffload", false);
        p.put("runtimeResources", resources);
        JsonArray aliasArray = new JsonArray();
        for (String alias : aliases) {
            aliasArray.add(alias);
        }
        p.put("aliases", aliasArray);
        p.put("overrides", new JsonObject());
        return p;
    }

    private static JsonObject builtinProviders(JsonObject legacy) {
        JsonObject providers = new JsonObject();
        JsonObject nativeEnr = new JsonObject();
        nativeEnr.put("type", "native");
        nativeEnr.put("enabled", true);
        nativeEnr.put("endpoint", "http://" + legacy.getString("host", "127.0.0.1")
                + ":" + legacy.getInt("port", 28780));
        nativeEnr.put("protocol", "enr_native");
        providers.put("native", nativeEnr);
        JsonObject ollama = new JsonObject();
        ollama.put("type", "ollama");
        ollama.put("enabled", true);
        ollama.put("endpoint", legacy.getString("ollamaEndpoint", "http://localhost:11434"));
        ollama.put("protocol", "ollama");
        providers.put("ollama", ollama);
        return providers;
    }

    private static JsonObject builtinPermissions() {
        JsonObject perm = new JsonObject();
        JsonArray allowedModelDirs = new JsonArray();
        allowedModelDirs.add("~/.enr/models");
        perm.put("modelDirectories", allowedModelDirs);
        perm.put("allowModelDownload", false);
        perm.put("allowModelDelete", false);
        perm.put("allowRuntimeEndpointAccess", true);
        perm.put("allowRemoteEndpoints", false);
        perm.put("enforceResourceLimits", true);
        perm.put("processIsolation", "workspace_sandbox_when_available");
        perm.put("apiAuthenticationRequired", false);
        return perm;
    }

    private static JsonObject builtinProfiles() {
        JsonObject profiles = new JsonObject();
        profiles.put("DEFAULT", profile("Optimized production default profile for professional software engineering inference", new JsonObject()));
        JsonObject low = new JsonObject();
        low.put("runtime", object("maxResidentModels", 1, "batchMaxTokens", 256, "gpuAllocationPolicy", "minimal"));
        low.put("context", object("defaultContextTokens", 4096, "runtimeMaxContextTokens", 16384, "outputReservationTokens", 1024));
        low.put("generation", object("outputTokenBudget", 1024, "streaming", false));
        profiles.put("LOW_MEMORY", profile("Constrained VRAM / single model profile", low));
        JsonObject high = new JsonObject();
        high.put("context", object("defaultContextTokens", 32768, "runtimeMaxContextTokens", 65536, "outputReservationTokens", 4096, "automaticContextAllocation", true));
        high.put("runtime", object("batchMaxTokens", 1024, "kvCacheType", "f16"));
        profiles.put("HIGH_CONTEXT", profile("Long-context profile with automatic memory-aware reduction", high));
        JsonObject throughput = new JsonObject();
        throughput.put("runtime", object("batchMaxTokens", 1024, "maxConcurrentSessions", 16, "modelUnloadPolicy", "lru"));
        throughput.put("generation", object("streaming", true));
        profiles.put("HIGH_THROUGHPUT", profile("Throughput-oriented concurrent request profile", throughput));
        profiles.put("MODEL_SPECIFIC", profile("Use per-model profiles and overrides as the authoritative per-model policy", new JsonObject()));
        return profiles;
    }

    private static JsonObject profile(String description, JsonObject overrides) {
        JsonObject p = new JsonObject();
        p.put("description", description);
        p.put("builtIn", true);
        p.put("overrides", overrides);
        return p;
    }

    private static JsonObject object(Object... pairs) {
        JsonObject o = new JsonObject();
        for (int i = 0; i + 1 < pairs.length; i += 2) {
            Object v = pairs[i + 1];
            String k = String.valueOf(pairs[i]);
            if (v instanceof String s) o.put(k, s);
            else if (v instanceof Boolean b) o.put(k, b);
            else if (v instanceof Integer n) o.put(k, n.intValue());
            else if (v instanceof Long n) o.put(k, n.longValue());
            else if (v instanceof Double d) o.put(k, d.doubleValue());
            else o.put(k, String.valueOf(v));
        }
        return o;
    }

    // ------------------------------------------------------------ persistence

    private JsonObject loadOrInitialize() {
        JsonObject defaults = builtinDefaults(legacyBootstrap == null
                ? new JsonObject() : legacyBootstrap.get());
        if (!Files.exists(configFile)) {
            writeAtomic(defaults);
            return defaults;
        }
        try {
            JsonObject parsed = Json.parseObject(Files.readString(configFile, StandardCharsets.UTF_8));
            JsonObject migrated = migrate(parsed, defaults);
            if (!Json.write(parsed, false).equals(Json.write(migrated, false))) {
                backupCurrentFile("migration");
                writeAtomic(migrated);
                return migrated;
            }
            return parsed;
        } catch (Exception e) {
            // Recoverable: preserve corrupt file, then initialize from defaults.
            try {
                Path corrupt = configDir.resolve(CONFIG_FILE_NAME + ".corrupt-"
                        + Instant.now().toEpochMilli());
                Files.copy(configFile, corrupt, StandardCopyOption.REPLACE_EXISTING);
            } catch (Exception ignored) {
                // best effort preservation
            }
            writeAtomic(defaults);
            return defaults;
        }
    }

    /** Forward migration is additive and preserves user values. */
    private JsonObject migrate(JsonObject parsed, JsonObject defaults) {
        JsonObject merged = deepMerge(defaults, parsed);
        int version = merged.getInt("schemaVersion", 0);
        merged.put("owner", OWNER);
        if (version < SCHEMA_VERSION || version == 0) {
            merged.put("schemaVersion", SCHEMA_VERSION);
        } else {
            merged.put("schemaVersion", version);
        }
        merged.put("revision", Math.max(1L, merged.getLong("revision", 0L)));
        return merged;
    }

    private synchronized JsonObject snapshotInternal(boolean includeDiagnostics) {
        JsonObject out = deepCopy(current);
        JsonObject effective = effectiveConfiguration(current);
        out.put("effective", effective);
        if (includeDiagnostics) {
            out.put("validation", validateInternal(current));
            out.put("diagnostics", diagnostics());
        }
        out.put("configDirectory", configDir.toString());
        out.put("configFile", configFile.toString());
        out.put("defaults", builtinDefaults(legacyBootstrap == null
                ? new JsonObject() : legacyBootstrap.get()));
        return out;
    }

    public synchronized JsonObject snapshot() {
        return snapshotInternal(true);
    }

    public synchronized JsonObject configuration() {
        return deepCopy(current);
    }

    public synchronized JsonObject effectiveConfiguration() {
        return effectiveConfiguration(current);
    }

    /** Effective output-token budget for a model (model profile override, then generation default). */
    public synchronized int outputBudgetForModel(String modelId) {
        JsonObject profile = resolveModelProfile(modelId, null);
        int modelBudget = profile == null ? 0 : profile.getInt("outputBudget", 0);
        if (modelBudget > 0) {
            return modelBudget;
        }
        JsonObject generation = effectiveConfiguration().getObject("generation");
        return generation == null ? 2048 : generation.getInt("outputTokenBudget", 2048);
    }

    /** Effective default generation settings for new requests. */
    public synchronized JsonObject effectiveGeneration() {
        JsonObject generation = effectiveConfiguration().getObject("generation");
        return generation == null ? new JsonObject() : generation;
    }

    public synchronized JsonObject effectiveConfiguration(JsonObject config) {
        JsonObject base = deepCopy(config);
        String active = base.getString("activeProfile", "DEFAULT");
        JsonObject profiles = base.getObject("profiles");
        if (profiles != null) {
            JsonObject profile = profiles.getObject(active);
            if (profile != null) {
                base = deepMerge(base, profile.getObject("overrides"));
            }
        }
        base.put("activeProfile", active);
        return base;
    }

    /**
     * Applies the effective hybrid/placement settings from the ENR configuration
     * authority to the live runtime. Context/batch limits and budgets become
     * effective for subsequent model loads; existing loaded models keep their plan.
     */
    private void applyRuntimeSettings() {
        if (runtime == null) {
            return;
        }
        JsonObject effective = effectiveConfiguration();
        JsonObject rt = effective.getObject("runtime");
        if (rt == null) {
            return;
        }
        RuntimeConfig cur = runtime.config();
        RuntimeConfig updated = cur.withHybridPlacement(
                rt.getString("placementPolicy", cur.placementPolicy()),
                rt.getLong("gpuReserveBytes", cur.gpuReserveBytes()),
                rt.getLong("gpuBudgetBytes", cur.gpuBudgetBytes()),
                rt.getLong("expertCacheBytes", cur.expertCacheBytes()),
                rt.getString("kvPlacement", cur.kvPlacement()),
                rt.getInt("hybridContextTokens", cur.hybridContextTokens()),
                rt.getInt("hybridBatchSize", cur.hybridBatchSize()));
        runtime.updateConfig(updated);
    }

    // ------------------------------------------------------------ validation

    public synchronized JsonObject validate(JsonObject proposed) {
        return validateInternal(proposed == null ? current : proposed);
    }

    private JsonObject validateInternal(JsonObject candidate) {
        List<JsonObject> issues = new ArrayList<>();
        check(candidate, issues);
        JsonObject out = new JsonObject();
        boolean valid = issues.stream().noneMatch(i -> "error".equals(i.getString("severity")));
        out.put("valid", valid);
        JsonArray arr = new JsonArray();
        for (JsonObject issue : issues) {
            arr.add(issue);
        }
        out.put("issues", arr);
        out.put("errorCount", issues.stream().filter(i -> "error".equals(i.getString("severity"))).count());
        out.put("warningCount", issues.stream().filter(i -> "warning".equals(i.getString("severity"))).count());
        return out;
    }

    private void check(JsonObject c, List<JsonObject> issues) {
        if (c == null) {
            add(issues, "error", "$", "Configuration must be a JSON object");
            return;
        }
        if (c.has("owner") && !OWNER.equals(c.getString("owner"))) {
            add(issues, "error", "owner", "Configuration owner must be ENR");
        }
        int version = c.getInt("schemaVersion", 0);
        if (version <= 0 || version > SCHEMA_VERSION) {
            add(issues, "error", "schemaVersion", "Unsupported schemaVersion " + version);
        }
        JsonObject runtime = c.getObject("runtime");
        if (runtime == null) add(issues, "error", "runtime", "Missing runtime section");
        else {
            requirePositive(runtime, "maxResidentModels", "runtime", issues);
            requirePositive(runtime, "maxConcurrentSessions", "runtime", issues);
            requirePositive(runtime, "maxConcurrentRequests", "runtime", issues);
            requirePositive(runtime, "batchMaxTokens", "runtime", issues);
            requirePositive(runtime, "inferenceTimeoutSeconds", "runtime", issues);
            allowed(runtime.getString("gpuAllocationPolicy", ""), Set.of("on_demand", "minimal", "maximum"), "runtime.gpuAllocationPolicy", issues);
            allowed(runtime.getString("modelLoadPolicy", ""), Set.of("lazy", "eager"), "runtime.modelLoadPolicy", issues);
            allowed(runtime.getString("modelUnloadPolicy", ""), Set.of("idle_eviction", "manual", "lru"), "runtime.modelUnloadPolicy", issues);
            allowed(runtime.getString("kvCacheType", ""), Set.of("f16", "f32"), "runtime.kvCacheType", issues);
            allowed(runtime.getString("recoveryPolicy", ""), Set.of("none", "retry_once_after_eviction"), "runtime.recoveryPolicy", issues);
            allowed(runtime.getString("placementPolicy", ""),
                    Set.of("cuda", "cpu", "auto", "hybrid", "gpu_first", "cpu_first"),
                    "runtime.placementPolicy", issues);
            allowed(runtime.getString("kvPlacement", ""),
                    Set.of("auto", "host", "gpu", "hybrid"),
                    "runtime.kvPlacement", issues);
            if (runtime.getLong("gpuReserveBytes", 0) < 0) {
                add(issues, "error", "runtime.gpuReserveBytes", "gpuReserveBytes cannot be negative");
            }
            if (runtime.getLong("gpuBudgetBytes", 0) < 0) {
                add(issues, "error", "runtime.gpuBudgetBytes", "gpuBudgetBytes cannot be negative");
            }
            if (runtime.getLong("expertCacheBytes", 0) < 0) {
                add(issues, "error", "runtime.expertCacheBytes", "expertCacheBytes cannot be negative");
            }
            if (runtime.getInt("hybridContextTokens", 0) < 0) {
                add(issues, "error", "runtime.hybridContextTokens", "hybridContextTokens cannot be negative");
            }
            if (runtime.getInt("hybridBatchSize", 0) < 0) {
                add(issues, "error", "runtime.hybridBatchSize", "hybridBatchSize cannot be negative");
            }
        }
        JsonObject context = c.getObject("context");
        if (context == null) add(issues, "error", "context", "Missing context section");
        else {
            requirePositive(context, "defaultContextTokens", "context", issues);
            requirePositive(context, "runtimeMaxContextTokens", "context", issues);
            requirePositive(context, "outputReservationTokens", "context", issues);
            int def = context.getInt("defaultContextTokens", 0);
            int max = context.getInt("runtimeMaxContextTokens", 0);
            int reserve = context.getInt("outputReservationTokens", 0);
            int margin = context.getInt("contextSafetyMarginTokens", 0);
            if (max > 0 && def > max) {
                add(issues, "error", "context.defaultContextTokens",
                        "defaultContextTokens (" + def + ") exceeds runtimeMaxContextTokens (" + max + ")");
            }
            if (reserve >= def && def > 0) {
                add(issues, "error", "context.outputReservationTokens",
                        "outputReservationTokens must be smaller than defaultContextTokens");
            }
            if (margin < 0) add(issues, "error", "context.contextSafetyMarginTokens", "Safety margin cannot be negative");
            if (reserve + margin >= max && max > 0) {
                add(issues, "warning", "context.runtimeMaxContextTokens",
                        "Output reservation plus safety margin leave no input budget at runtime maximum");
            }
        }
        JsonObject generation = c.getObject("generation");
        if (generation == null) add(issues, "error", "generation", "Missing generation section");
        else {
            requirePositive(generation, "outputTokenBudget", "generation", issues);
            requireRange(generation, "temperature", 0, 2, "generation", issues);
            requireRange(generation, "topP", 0, 1, "generation", issues);
            requirePositive(generation, "topK", "generation", issues);
            requirePositive(generation, "repetitionPenalty", "generation", issues);
        }
        JsonObject reasoning = c.getObject("reasoning");
        if (reasoning == null) add(issues, "error", "reasoning", "Missing reasoning section");
        else {
            JsonArray levels = reasoning.getArray("supportedLevels");
            String defLevel = reasoning.getString("defaultLevel", "");
            if (levels == null || levels.size() == 0) {
                add(issues, "error", "reasoning.supportedLevels", "At least one reasoning level is required");
            } else if (!contains(levels, defLevel)) {
                add(issues, "error", "reasoning.defaultLevel",
                        "defaultLevel '" + defLevel + "' is not in supportedLevels");
            }
            if (reasoning.getInt("tokenBudget", -1) < 0) {
                add(issues, "error", "reasoning.tokenBudget", "tokenBudget must be >= 0");
            }
        }
        JsonObject tools = c.getObject("tools");
        if (tools == null) add(issues, "error", "tools", "Missing tools section");
        else {
            JsonArray formats = tools.getArray("supportedFormats");
            if (formats == null || formats.size() == 0) {
                add(issues, "error", "tools.supportedFormats", "At least one tool-call format is required");
            }
        }
        JsonObject security = c.getObject("security");
        if (security == null) add(issues, "error", "security", "Missing security section");
        else {
            allowed(security.getString("modelFileAccess", ""), Set.of("read_only", "workspace_only"), "security.modelFileAccess", issues);
            allowed(security.getString("endpointAccess", ""), Set.of("loopback_only", "configured_hosts"), "security.endpointAccess", issues);
            allowed(security.getString("apiAuthentication", ""), Set.of("none", "bearer"), "security.apiAuthentication", issues);
        }
        JsonObject models = c.getObject("models");
        if (models == null || models.getObject("profiles") == null) {
            add(issues, "error", "models.profiles", "Missing model profiles");
        } else {
            for (var entry : models.getObject("profiles").entries()) {
                if (!(entry.getValue() instanceof JsonObject p)) {
                    add(issues, "error", "models.profiles." + entry.getKey(), "Model profile must be an object");
                    continue;
                }
                String prefix = "models.profiles." + entry.getKey();
                if (p.getString("architectureAdapter", "").isBlank()) add(issues, "error", prefix + ".architectureAdapter", "Missing architecture adapter");
                if (p.getString("tokenizer", "").isBlank()) add(issues, "error", prefix + ".tokenizer", "Missing tokenizer");
                requirePositive(p, "contextAllocation", prefix, issues);
                requirePositive(p, "outputBudget", prefix, issues);
                JsonObject caps = p.getObject("contextCapabilities");
                if (caps != null) {
                    if (caps.getInt("maxContext", 0) <= 0) add(issues, "error", prefix + ".contextCapabilities.maxContext", "maxContext must be positive");
                    if (p.getInt("contextAllocation", 0) > caps.getInt("maxContext", Integer.MAX_VALUE)) {
                        add(issues, "error", prefix + ".contextAllocation", "contextAllocation exceeds model maxContext");
                    }
                }
            }
        }
        JsonObject profiles = c.getObject("profiles");
        if (profiles == null || profiles.size() == 0) {
            add(issues, "error", "profiles", "At least one profile is required");
        } else {
            String active = c.getString("activeProfile", "");
            if (!profiles.has(active)) {
                add(issues, "error", "activeProfile", "Active profile '" + active + "' does not exist");
            }
        }
        JsonObject providers = c.getObject("providers");
        if (providers == null) {
            add(issues, "error", "providers", "Missing providers section");
        } else if (!providers.has("native")) {
            add(issues, "error", "providers.native", "Native ENR provider must be configured");
        }
    }

    private static void add(List<JsonObject> issues, String severity, String path, String message) {
        JsonObject issue = new JsonObject();
        issue.put("severity", severity);
        issue.put("path", path);
        issue.put("message", message);
        issue.put("owner", OWNER);
        issues.add(issue);
    }

    private static void requirePositive(JsonObject obj, String key, String prefix, List<JsonObject> issues) {
        if (obj.getLong(key, -1) <= 0) {
            add(issues, "error", prefix + "." + key, key + " must be positive");
        }
    }

    private static void requireRange(JsonObject obj, String key, double min, double max, String prefix, List<JsonObject> issues) {
        double v = obj.getDouble(key, Double.NaN);
        if (Double.isNaN(v) || v < min || v > max) {
            add(issues, "error", prefix + "." + key, key + " must be within [" + min + ", " + max + "]");
        }
    }

    private static void allowed(String value, Set<String> allowed, String path, List<JsonObject> issues) {
        if (!allowed.contains(value)) {
            add(issues, "error", path, "Value '" + value + "' is not allowed; expected one of " + allowed);
        }
    }

    private static boolean contains(JsonArray arr, String value) {
        for (int i = 0; i < arr.size(); i++) {
            if (value.equals(arr.getString(i))) return true;
        }
        return false;
    }

    // ------------------------------------------------------------ lifecycle operations

    public synchronized JsonObject save(JsonObject proposed, long expectedRevision) {
        if (proposed == null) {
            throw new IllegalArgumentException("Configuration body is required");
        }
        JsonObject candidate = deepCopy(proposed);
        candidate.put("owner", OWNER);
        candidate.put("schemaVersion", SCHEMA_VERSION);
        JsonObject validation = validateInternal(candidate);
        if (!validation.getBoolean("valid", false)) {
            JsonObject response = new JsonObject();
            response.put("saved", false);
            response.put("validation", validation);
            return response;
        }
        long currentRevision = current.getLong("revision", 1L);
        if (expectedRevision >= 0 && expectedRevision != currentRevision) {
            throw new IllegalStateException("Configuration revision conflict: expected "
                    + expectedRevision + " but current revision is " + currentRevision
                    + " (owned by ENR; reload and merge before saving)");
        }
        candidate.put("revision", currentRevision + 1);
        backupCurrentFile("pre-save-r" + currentRevision);
        writeAtomic(candidate);
        JsonObject impacts = lifecycleImpacts(current, candidate);
        current = candidate;
        applyRuntimeSettings();
        JsonObject response = new JsonObject();
        response.put("saved", true);
        response.put("revision", current.getLong("revision", 1L));
        response.put("lifecycle", impacts);
        response.put("configuration", snapshotInternal(true));
        return response;
    }

    public synchronized JsonObject resetDefaults(long expectedRevision) {
        long currentRevision = current.getLong("revision", 1L);
        if (expectedRevision >= 0 && expectedRevision != currentRevision) {
            throw new IllegalStateException("Configuration revision conflict: expected "
                    + expectedRevision + " but current revision is " + currentRevision);
        }
        JsonObject defaults = builtinDefaults(legacyBootstrap == null
                ? new JsonObject() : legacyBootstrap.get());
        defaults.put("revision", currentRevision + 1);
        backupCurrentFile("pre-reset-r" + currentRevision);
        writeAtomic(defaults);
        current = defaults;
        applyRuntimeSettings();
        JsonObject response = new JsonObject();
        response.put("reset", true);
        response.put("revision", current.getLong("revision", 1L));
        response.put("configuration", snapshotInternal(true));
        return response;
    }

    public synchronized JsonObject exportConfiguration() {
        JsonObject out = deepCopy(current);
        out.put("exportedAt", Instant.now().toString());
        out.put("owner", OWNER);
        JsonObject env = new JsonObject();
        env.put("schemaVersion", SCHEMA_VERSION);
        env.put("configDirectory", configDir.toString());
        out.put("exportMetadata", env);
        return out;
    }

    public synchronized JsonObject importConfiguration(JsonObject imported, long expectedRevision) {
        if (imported == null) {
            throw new IllegalArgumentException("Imported configuration is required");
        }
        JsonObject candidate = deepCopy(imported);
        candidate.remove("exportedAt");
        candidate.remove("exportMetadata");
        candidate.remove("defaults");
        candidate.remove("effective");
        candidate.remove("diagnostics");
        candidate.remove("validation");
        candidate.remove("configDirectory");
        candidate.remove("configFile");
        return save(candidate, expectedRevision);
    }

    public synchronized JsonArray backups() {
        JsonArray arr = new JsonArray();
        if (!Files.isDirectory(backupDir)) return arr;
        try (var stream = Files.list(backupDir)) {
            List<Path> files = stream.filter(Files::isRegularFile)
                    .sorted(Comparator.comparing((Path p) -> p.getFileName().toString()).reversed())
                    .toList();
            for (Path file : files) {
                JsonObject b = new JsonObject();
                b.put("id", file.getFileName().toString());
                b.put("createdAt", Files.getLastModifiedTime(file).toInstant().toString());
                b.put("bytes", Files.size(file));
                arr.add(b);
            }
        } catch (IOException ignored) {
        }
        return arr;
    }

    /**
     * Deletes one configuration backup file by id. The id is validated against
     * path traversal and must resolve to a regular file directly inside the
     * backup directory; the live configuration file is never a backup and can
     * never be targeted here.
     */
    public synchronized boolean deleteBackup(String backupId) {
        if (backupId == null || backupId.isBlank()) {
            throw new IllegalArgumentException("Invalid backup id");
        }
        if (backupId.contains("/") || backupId.contains("\\") || backupId.contains("..")
                || backupId.equals(CONFIG_FILE_NAME)) {
            throw new IllegalArgumentException("Invalid backup id: " + backupId);
        }
        Path root = backupDir.toAbsolutePath().normalize();
        Path file = root.resolve(backupId).normalize();
        if (!file.getParent().equals(root) || !file.getFileName().toString().equals(backupId)) {
            throw new IllegalArgumentException("Invalid backup id: " + backupId);
        }
        if (!Files.isRegularFile(file)) {
            return false;
        }
        try {
            Files.delete(file);
            return true;
        } catch (IOException e) {
            throw new IllegalStateException("Failed to delete backup " + backupId + ": "
                    + e.getMessage(), e);
        }
    }

    public synchronized JsonObject rollback(String backupId) {
        if (backupId == null || backupId.isBlank() || backupId.contains("/") || backupId.contains("\\")
                || backupId.contains("..")) {
            throw new IllegalArgumentException("Invalid backup id");
        }
        Path file = backupDir.resolve(backupId);
        if (!Files.isRegularFile(file)) {
            throw new IllegalArgumentException("Backup not found: " + backupId);
        }
        try {
            JsonObject restored = Json.parseObject(Files.readString(file, StandardCharsets.UTF_8));
            JsonObject validation = validateInternal(restored);
            if (!validation.getBoolean("valid", false)) {
                throw new IllegalArgumentException("Backup does not contain a valid ENR configuration: "
                        + Json.write(validation, false));
            }
            long currentRevision = current.getLong("revision", 1L);
            restored.put("owner", OWNER);
            restored.put("schemaVersion", SCHEMA_VERSION);
            restored.put("revision", currentRevision + 1);
            backupCurrentFile("pre-rollback-r" + currentRevision);
            writeAtomic(restored);
            current = restored;
            applyRuntimeSettings();
            JsonObject response = new JsonObject();
            response.put("rolledBack", true);
            response.put("backupId", backupId);
            response.put("revision", current.getLong("revision", 1L));
            response.put("configuration", snapshotInternal(true));
            return response;
        } catch (IOException e) {
            throw new IllegalStateException("Failed to read backup " + backupId + ": " + e.getMessage(), e);
        }
    }

    private void backupCurrentFile(String reason) {
        if (!Files.isRegularFile(configFile)) return;
        try {
            Files.createDirectories(backupDir);
            String stamp = DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss-SSS")
                    .withZone(java.time.ZoneOffset.UTC).format(Instant.now());
            String safeReason = reason.replaceAll("[^A-Za-z0-9_.-]", "_");
            Path dst = backupDir.resolve("enr-config-" + stamp + "-" + safeReason + ".json");
            Files.copy(configFile, dst, StandardCopyOption.REPLACE_EXISTING);
        } catch (IOException e) {
            throw new IllegalStateException("Failed to back up ENR configuration: " + e.getMessage(), e);
        }
    }

    private void writeAtomic(JsonObject config) {
        try {
            Files.createDirectories(configDir);
            Path tmp = configFile.resolveSibling(CONFIG_FILE_NAME + ".tmp-" + System.nanoTime());
            Files.writeString(tmp, Json.write(config, true) + "\n", StandardCharsets.UTF_8);
            try {
                Files.move(tmp, configFile, StandardCopyOption.REPLACE_EXISTING,
                        StandardCopyOption.ATOMIC_MOVE);
            } catch (java.nio.file.AtomicMoveNotSupportedException e) {
                Files.move(tmp, configFile, StandardCopyOption.REPLACE_EXISTING);
            }
        } catch (IOException e) {
            throw new IllegalStateException("Failed to persist ENR configuration: " + e.getMessage(), e);
        }
    }

    private static JsonObject lifecycleImpacts(JsonObject oldConfig, JsonObject newConfig) {
        JsonObject impacts = new JsonObject();
        JsonObject oldRuntime = oldConfig.getObject("runtime");
        JsonObject newRuntime = newConfig.getObject("runtime");
        JsonObject oldContext = oldConfig.getObject("context");
        JsonObject newContext = newConfig.getObject("context");
        boolean serviceRestart = oldRuntime != null && newRuntime != null
                && (!oldRuntime.getString("preferredBackend", "").equals(newRuntime.getString("preferredBackend", ""))
                || oldRuntime.getBoolean("allowCudaFallback", false) != newRuntime.getBoolean("allowCudaFallback", false));
        boolean modelReload = !sameJson(oldContext, newContext)
                || !sameJson(oldConfig.getObject("models"), newConfig.getObject("models"))
                || oldRuntime != null && newRuntime != null && (!oldRuntime.getString("kvCacheType", "")
                .equals(newRuntime.getString("kvCacheType", ""))
                || oldRuntime.getLong("gpuMemoryLimitBytes", 0) != newRuntime.getLong("gpuMemoryLimitBytes", 0)
                || !oldRuntime.getString("placementPolicy", "").equals(newRuntime.getString("placementPolicy", ""))
                || !oldRuntime.getString("kvPlacement", "").equals(newRuntime.getString("kvPlacement", ""))
                || oldRuntime.getLong("gpuReserveBytes", 0) != newRuntime.getLong("gpuReserveBytes", 0)
                || oldRuntime.getLong("gpuBudgetBytes", 0) != newRuntime.getLong("gpuBudgetBytes", 0)
                || oldRuntime.getLong("expertCacheBytes", 0) != newRuntime.getLong("expertCacheBytes", 0)
                || oldRuntime.getInt("hybridContextTokens", 0) != newRuntime.getInt("hybridContextTokens", 0)
                || oldRuntime.getInt("hybridBatchSize", 0) != newRuntime.getInt("hybridBatchSize", 0));
        impacts.put("appliesImmediately", !serviceRestart && !modelReload);
        impacts.put("requiresModelReload", modelReload);
        impacts.put("requiresServiceRestart", serviceRestart);
        impacts.put("requiresApplicationRestart", false);
        impacts.put("owner", OWNER);
        impacts.put("message", serviceRestart
                ? "Service restart is required for backend policy changes; ENR will not restart services automatically"
                : modelReload ? "Reload loaded models to apply context/cache/model policy changes"
                : "Applies immediately to new requests");
        return impacts;
    }

    private static boolean sameJson(JsonValue a, JsonValue b) {
        return Json.write(a == null ? new JsonObject() : a, false)
                .equals(Json.write(b == null ? new JsonObject() : b, false));
    }

    // ------------------------------------------------------------ model/enablement diagnostics

    public synchronized JsonObject diagnostics() {
        JsonObject diag = new JsonObject();
        diag.put("owner", OWNER);
        diag.put("revision", current.getLong("revision", 1L));
        diag.put("configDirectory", configDir.toString());
        diag.put("configFile", configFile.toString());
        diag.put("activeProfile", current.getString("activeProfile", "DEFAULT"));
        JsonObject hardware = new JsonObject();
        JsonObject devices = new JsonObject();
        if (runtime != null) {
            JsonArray gpuArr = new JsonArray();
            for (DeviceInfo d : runtime.devices()) {
                JsonObject g = new JsonObject();
                g.put("index", d.index());
                g.put("type", d.type().name());
                g.put("name", d.name());
                g.put("totalMemoryBytes", d.totalMemoryBytes());
                g.put("freeMemoryBytes", d.freeMemoryBytes());
                g.put("driverVersion", d.driverVersion());
                gpuArr.add(g);
            }
            devices.put("devices", gpuArr);
        }
        hardware.put("devices", devices.get("devices"));
        hardware.put("processors", Runtime.getRuntime().availableProcessors());
        hardware.put("maxHeapBytes", Runtime.getRuntime().maxMemory());
        diag.put("hardware", hardware);
        diag.put("effectiveModels", effectiveModels());
        diag.put("backups", backups());
        diag.put("providers", deepCopy(current.getObject("providers")));
        return diag;
    }

    public synchronized JsonArray effectiveModels() {
        JsonArray arr = new JsonArray();
        if (runtime != null) {
            for (ModelInstance model : runtime.models().list()) {
                String modelId = model.id();
                JsonObject profile = resolveModelProfile(modelId, model.loadedModel().architecture().family());
                int archMax = model.loadedModel().architecture().maxSeqLen();
                JsonObject negotiation = negotiateInternal(new JsonObject()
                        .put("model", modelId)
                        .put("requiredContext", profile.getInt("contextAllocation", defaultsContext()))
                        .put("reservedOutput", profile.getInt("outputBudget", 2048)),
                        modelId, archMax, profile, model);
                JsonObject effective = new JsonObject();
                effective.put("model", modelId);
                effective.put("loaded", true);
                effective.put("architecture", model.loadedModel().architecture().family());
                effective.put("requestedContext", negotiation.getInt("requestedContext", 0));
                effective.put("effectiveContext", negotiation.getInt("effectiveContext", 0));
                effective.put("outputReservation", negotiation.getInt("outputReservation", 0));
                effective.put("availableInputContext", negotiation.getInt("availableInputContext", 0));
                effective.put("maxContext", archMax);
                effective.put("gpuAllocation", negotiation.getString("gpuAllocation", ""));
                effective.put("cpuOffloading", false);
                effective.put("reasoning", negotiation.getObject("reasoning"));
                effective.put("toolCalling", negotiation.getObject("toolCalling"));
                effective.put("status", negotiation.getString("status", ""));
                effective.put("reason", negotiation.getString("reason", ""));
                arr.add(effective);
            }
        }
        return arr;
    }

    // ------------------------------------------------------------ runtime negotiation

    /**
     * Negotiates runtime capability between EVO-Code (requester) and ENR (owner of
     * allocation). Never claims a requested context is active when it is reduced.
     */
    public synchronized JsonObject negotiate(JsonObject request) {
        if (request == null) request = new JsonObject();
        String requestedModel = request.getString("model", "default");
        String loadedId = null;
        ModelInstance loaded = null;
        if (runtime != null) {
            for (ModelInstance instance : runtime.models().list()) {
                if (matchesModel(instance, requestedModel)) {
                    loaded = instance;
                    loadedId = instance.id();
                    break;
                }
            }
        }
        String lookupFamily = loaded == null ? null : loaded.loadedModel().architecture().family();
        JsonObject profile = resolveModelProfile(requestedModel, lookupFamily);
        Integer architectureMax = null;
        if (loaded != null) {
            architectureMax = loaded.loadedModel().architecture().maxSeqLen();
        } else {
            JsonObject caps = profile.getObject("contextCapabilities");
            if (caps != null && caps.has("maxContext")) {
                architectureMax = caps.getInt("maxContext", 0);
            }
        }
        JsonObject result = negotiateInternal(request, loadedId != null ? loadedId : requestedModel,
                architectureMax == null ? 0 : architectureMax, profile, loaded);
        result.put("requestedModel", requestedModel);
        if (loadedId != null) result.put("model", loadedId);
        result.put("owner", OWNER);
        result.put("timestamp", Instant.now().toString());
        return result;
    }

    private JsonObject negotiateInternal(JsonObject request, String modelName, int archMax,
                                         JsonObject profile, ModelInstance loaded) {
        JsonObject out = new JsonObject();
        out.put("model", modelName);
        JsonObject context = effectiveConfiguration().getObject("context");
        JsonObject runtimeSection = effectiveConfiguration().getObject("runtime");
        JsonObject generation = effectiveConfiguration().getObject("generation");
        JsonObject reasoning = effectiveModelReasoning(
                effectiveConfiguration().getObject("reasoning"), profile);
        JsonObject tools = effectiveConfiguration().getObject("tools");
        int profileContext = profile == null ? 0 : profile.getInt("contextAllocation", 0);
        int profileOutput = profile == null ? 0 : profile.getInt("outputBudget", 0);
        int requested = request.getInt("requiredContext", profileContext > 0 ? profileContext
                : context.getInt("defaultContextTokens", 8192));
        int reservedOutput = request.getInt("reservedOutput", profileOutput > 0 ? profileOutput
                : generation.getInt("outputTokenBudget", context.getInt("outputReservationTokens", 2048)));
        if (reservedOutput <= 0) reservedOutput = context.getInt("outputReservationTokens", 4096);
        out.put("requestedContext", requested);
        out.put("outputReservation", reservedOutput);

        JsonObject caps = profile == null ? null : profile.getObject("contextCapabilities");
        boolean supportsToolCalling = caps == null || caps.getBoolean("supportsToolCalling", true);
        boolean supportsReasoning = caps == null || caps.getBoolean("supportsReasoning", true);
        int modelMax = archMax > 0 ? archMax
                : caps != null ? caps.getInt("maxContext", context.getInt("defaultContextTokens", 8192))
                : context.getInt("defaultContextTokens", 8192);
        int runtimeMax = context.getInt("runtimeMaxContextTokens", modelMax);
        int safetyMargin = context.getInt("contextSafetyMarginTokens", 0);
        int memoryBound = memoryBoundContext(profile, modelMax, safetyMargin);
        int effective = Math.min(Math.min(requested, modelMax), Math.min(runtimeMax, memoryBound));
        if (effective < reservedOutput + 1) effective = Math.min(modelMax, reservedOutput + 1);
        out.put("effectiveContext", effective);
        out.put("availableInputContext", Math.max(0, effective - reservedOutput));
        out.put("outputReservation", reservedOutput);
        out.put("maxContext", modelMax);
        out.put("runtimeMaxContext", runtimeMax);
        out.put("memoryBoundContext", memoryBound);
        out.put("safetyMarginTokens", safetyMargin);

        List<String> conflicts = new ArrayList<>();
        JsonArray conflictArray = new JsonArray();
        if (request.getBoolean("requireFullRequestedContext", false) || effective < requested) {
            if (effective < requested) {
                JsonObject c = new JsonObject();
                c.put("field", "context");
                c.put("owner", OWNER);
                c.put("requested", requested);
                c.put("effective", effective);
                c.put("message", "Requested context " + requested + " cannot be allocated; effective context is "
                        + effective + " (modelMax=" + modelMax + ", runtimeMax=" + runtimeMax
                        + ", memoryBound=" + memoryBound + "). Change ENR context/profile configuration or lower the request.");
                conflictArray.add(c);
                conflicts.add("context");
            }
        }
        JsonArray capabilities = new JsonArray();
        capabilities.add("chat").add("streaming");
        if (tools.getBoolean("nativeStructuredToolCalling", true) && supportsToolCalling) {
            capabilities.add("tool_calling");
        }
        if (reasoning.getBoolean("enabled", true) && supportsReasoning) {
            capabilities.add("reasoning");
        }
        out.put("capabilities", capabilities);
        JsonArray requiredCaps = request.getArray("requiredCapabilities");
        if (requiredCaps != null) {
            for (int i = 0; i < requiredCaps.size(); i++) {
                String required = requiredCaps.getString(i);
                if (required == null || required.isBlank()) continue;
                if (!contains(capabilities, required)) {
                    JsonObject c = new JsonObject();
                    c.put("field", "capabilities." + required);
                    c.put("owner", OWNER);
                    c.put("requested", required);
                    c.put("effective", "unavailable");
                    c.put("message", "Model " + modelName + " does not expose required capability '"
                            + required + "' with current ENR model/tool/reasoning configuration");
                    conflictArray.add(c);
                    conflicts.add("capabilities." + required);
                }
            }
        }
        boolean reduced = effective < requested;
        boolean conflict = !conflicts.isEmpty();
        String status;
        if (loaded == null && !modelKnown(modelName)) {
            status = "UNKNOWN_MODEL";
            JsonObject c = new JsonObject();
            c.put("field", "model");
            c.put("owner", OWNER);
            c.put("requested", modelName);
            c.put("effective", "unknown");
            c.put("message", "Model profile or loaded model '" + modelName + "' is not known to ENR");
            conflictArray.add(c);
            conflicts.add("model");
        } else if (conflict) {
            status = "CONFLICT";
        } else {
            status = "READY";
        }
        out.put("conflicts", conflictArray);
        out.put("status", status);
        if ("UNKNOWN_MODEL".equals(status)) {
            out.put("reason", "Unknown model: " + modelName);
        } else if (conflict) {
            out.put("reason", "Requested runtime settings cannot all be satisfied by ENR; see conflicts and "
                    + "change the owning system's configuration");
        } else if (reduced) {
            out.put("reason", "Context reduced by ENR memory/runtime bounds");
        } else {
            out.put("reason", "Requested context and capabilities are available");
        }
        JsonObject reasoningOut = new JsonObject();
        reasoningOut.put("enabled", reasoning.getBoolean("enabled", true) && supportsReasoning);
        reasoningOut.put("defaultLevel", reasoning.getString("defaultLevel", "medium"));
        reasoningOut.put("tokenBudget", reasoning.getInt("tokenBudget", 0));
        out.put("reasoning", reasoningOut);
        JsonObject toolOut = new JsonObject();
        toolOut.put("supported", supportsToolCalling);
        toolOut.put("nativeStructured", tools.getBoolean("nativeStructuredToolCalling", true) && supportsToolCalling);
        JsonObject profileTools = profile == null ? null : profile.getObject("toolProtocol");
        toolOut.put("protocol", profileTools == null ? "prompt_json"
                : profileTools.getString("protocol", "prompt_json"));
        toolOut.put("continueAfterToolResult", tools.getBoolean("continueAfterToolResult", true));
        out.put("toolCalling", toolOut);
        String gpu = "cpu";
        if (loaded != null) {
            gpu = loaded.backend().name() + (loaded.backend().deviceInfo().available()
                    ? " (" + loaded.backend().deviceInfo().name() + ")" : "");
        } else if (runtime != null) {
            for (DeviceInfo d : runtime.devices()) {
                if (d.type() != DeviceType.CPU && d.available()) {
                    gpu = "cuda:" + d.index() + " (" + d.name() + ")";
                    break;
                }
            }
        }
        out.put("gpuAllocation", gpu);
        out.put("loaded", loaded != null);
        return out;
    }

    /**
     * Global reasoning configuration overlaid with per-model reasoning profile fields
     * (enabled, level -> defaultLevel, tokenBudget). Model profile reasoning is the
     * per-model policy; global values remain the fallback.
     */
    private static JsonObject effectiveModelReasoning(JsonObject global, JsonObject profile) {
        JsonObject out = global == null ? new JsonObject() : deepCopy(global);
        if (profile != null && profile.getObject("reasoning") instanceof JsonObject modelReasoning) {
            if (modelReasoning.has("enabled")) {
                out.put("enabled", modelReasoning.getBoolean("enabled", out.getBoolean("enabled", true)));
            }
            String level = modelReasoning.getString("level", "");
            if (level != null && !level.isBlank()) {
                out.put("defaultLevel", level);
            }
            if (modelReasoning.has("tokenBudget")) {
                out.put("tokenBudget", modelReasoning.getInt("tokenBudget", out.getInt("tokenBudget", 0)));
            }
        }
        return out;
    }

    private int memoryBoundContext(JsonObject profile, int modelMax, int safetyMargin) {
        if (profile == null) return modelMax;
        JsonObject caps = profile.getObject("contextCapabilities");
        long kvPerToken = caps == null ? 0 : caps.getLong("kvBytesPerToken", 0);
        long weightBytes = caps == null ? 0 : caps.getLong("weightBytes", 0);
        long free = 0;
        long total = 0;
        if (runtime != null) {
            for (DeviceInfo d : runtime.devices()) {
                if (d.type() != DeviceType.CPU && d.totalMemoryBytes() > 0) {
                    total += d.totalMemoryBytes();
                    free += d.freeMemoryBytes() > 0 ? d.freeMemoryBytes() : d.totalMemoryBytes() * 85 / 100;
                }
            }
        }
        if (free <= 0) {
            // No GPU visibility: use conservative heap-based bound, never exceed model/runtime limits.
            long heap = Runtime.getRuntime().maxMemory();
            if (kvPerToken <= 0 || heap <= 0) return modelMax;
            return Math.max(512, (int) Math.min(modelMax, (heap / 4) / kvPerToken));
        }
        long reserve = Math.max(512L << 20, total / 16);
        long availableForKv = Math.max(0, free - weightBytes - reserve);
        if (kvPerToken <= 0) return modelMax;
        int bound = (int) Math.min(Integer.MAX_VALUE, availableForKv / kvPerToken) - safetyMargin;
        return Math.max(512, bound);
    }

    private boolean modelKnown(String name) {
        if (name == null) return false;
        JsonObject models = current.getObject("models");
        if (models == null) return false;
        JsonObject profiles = models.getObject("profiles");
        if (profiles == null) return false;
        for (var entry : profiles.entries()) {
            if (entry.getKey().equalsIgnoreCase(name)) return true;
            if (entry.getValue() instanceof JsonObject p) {
                String id = p.getString("modelId", "");
                if (!id.isBlank() && id.equalsIgnoreCase(name)) return true;
                JsonArray aliases = p.getArray("aliases");
                if (aliases != null) {
                    for (int i = 0; i < aliases.size(); i++) {
                        if (name.equalsIgnoreCase(aliases.getString(i))) return true;
                    }
                }
            }
        }
        return false;
    }

    private boolean matchesModel(ModelInstance instance, String requested) {
        if (requested == null || requested.isBlank()) return false;
        if (requested.equalsIgnoreCase(instance.id())) return true;
        Path p = instance.path();
        if (p != null && p.getFileName() != null) {
            String f = p.getFileName().toString();
            if (requested.equalsIgnoreCase(f)) return true;
            if (f.toLowerCase(Locale.ROOT).contains(requested.toLowerCase(Locale.ROOT))) return true;
        }
        JsonObject profile = resolveModelProfile(instance.id(), instance.loadedModel().architecture().family());
        JsonArray aliases = profile.getArray("aliases");
        if (aliases != null) {
            for (int i = 0; i < aliases.size(); i++) {
                String a = aliases.getString(i);
                if (a != null && (a.equalsIgnoreCase(requested)
                        || (p != null && p.getFileName() != null
                        && p.getFileName().toString().toLowerCase(Locale.ROOT).contains(a.toLowerCase(Locale.ROOT))))) {
                    return true;
                }
            }
        }
        return requested.equalsIgnoreCase(profile.getString("modelId", ""));
    }

    private JsonObject resolveModelProfile(String model, String family) {
        JsonObject models = current.getObject("models");
        JsonObject profiles = models == null ? null : models.getObject("profiles");
        if (profiles == null) return new JsonObject();
        String needle = model == null ? "" : model;
        for (var entry : profiles.entries()) {
            if (!(entry.getValue() instanceof JsonObject p)) continue;
            if (entry.getKey().equalsIgnoreCase(needle)) return p;
            if (p.getString("modelId", "").equalsIgnoreCase(needle)) return p;
            JsonArray aliases = p.getArray("aliases");
            if (aliases != null) {
                for (int i = 0; i < aliases.size(); i++) {
                    String a = aliases.getString(i);
                    if (a != null && (a.equalsIgnoreCase(needle)
                            || needle.toLowerCase(Locale.ROOT).contains(a.toLowerCase(Locale.ROOT)))) {
                        return p;
                    }
                }
            }
        }
        if (family != null && !family.isBlank()) {
            for (var entry : profiles.entries()) {
                if (entry.getValue() instanceof JsonObject p
                        && family.equalsIgnoreCase(p.getString("architectureAdapter", ""))) {
                    return p;
                }
            }
        }
        JsonObject def = profiles.getObject("default");
        return def == null ? new JsonObject() : def;
    }

    private int defaultsContext() {
        JsonObject c = current == null ? null : current.getObject("context");
        return c == null ? 8192 : c.getInt("defaultContextTokens", 8192);
    }

    // ------------------------------------------------------------ json helpers

    public static JsonObject deepCopy(JsonValue value) {
        return Json.parseObject(Json.write(value == null ? new JsonObject() : value, false));
    }

    /** Recursively overlays overlay onto base; arrays/scalars replace, objects merge. */
    public static JsonObject deepMerge(JsonObject base, JsonObject overlay) {
        JsonObject out = deepCopy(base);
        if (overlay == null) return out;
        for (var entry : overlay.entries()) {
            JsonValue existing = out.get(entry.getKey());
            JsonValue value = entry.getValue();
            if (existing instanceof JsonObject eo && value instanceof JsonObject vo) {
                out.put(entry.getKey(), deepMerge(eo, vo));
            } else {
                out.put(entry.getKey(), Json.parse(Json.write(value, false)));
            }
        }
        return out;
    }
}
