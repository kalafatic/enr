package ai.enr.manager.migration;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.store.ModelStore;

import java.time.Instant;
import java.util.ArrayList;
import java.util.List;

/**
 * Discovers locally installed Ollama models and enriches them with artifact
 * metadata, running state, ENR registration state and compatibility status for
 * the adoption UI. Never mutates Ollama or ENR state.
 */
public final class OllamaModelDiscoveryService {

    private final OllamaApiClient ollama;
    private final OllamaArtifactResolver resolver;
    private final ModelCompatibilityValidator validator;
    private final EnrConfig config;
    private final ModelStore store;

    public OllamaModelDiscoveryService(OllamaApiClient ollama, OllamaArtifactResolver resolver,
                                       ModelCompatibilityValidator validator, EnrConfig config,
                                       ModelStore store) {
        this.ollama = ollama;
        this.resolver = resolver;
        this.validator = validator;
        this.config = config;
        this.store = store;
    }

    public JsonObject discover() {
        JsonObject root = new JsonObject();
        root.put("ollama_endpoint", ollama.endpoint());
        root.put("preferred_backend", config.preferredBackend());
        root.put("models_dir", config.modelsDir().toAbsolutePath().toString());
        root.put("generated_at", Instant.now().toString());
        JsonArray models = new JsonArray();
        JsonArray runningArr = new JsonArray();
        List<OllamaApiClient.InstalledModel> installed;
        try {
            installed = ollama.listInstalled();
            root.put("available", true);
            root.put("error", "");
        } catch (Exception e) {
            installed = List.of();
            root.put("available", false);
            root.put("error", e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage());
        }
        List<OllamaApiClient.RunningModel> running;
        try {
            running = ollama.listRunning();
            for (OllamaApiClient.RunningModel r : running) {
                JsonObject item = new JsonObject();
                item.put("name", r.name());
                item.put("model", r.model());
                item.put("size_bytes", r.sizeBytes());
                item.put("size_vram_bytes", r.sizeVramBytes());
                item.put("digest", r.digest());
                item.put("expires_at", r.expiresAt());
                item.put("family", r.family());
                runningArr.add(item);
            }
        } catch (Exception e) {
            running = List.of();
            root.put("running_error", e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage());
        }
        root.put("running_models", runningArr);

        for (OllamaApiClient.InstalledModel model : installed) {
            JsonObject item = new JsonObject();
            item.put("id", model.name());
            item.put("name", model.name());
            item.put("model", model.model());
            item.put("tag", model.tag());
            item.put("size_bytes", model.sizeBytes());
            item.put("digest", model.digest());
            item.put("modified_at", model.modifiedAt());
            item.put("architecture", model.family());
            item.put("parameter_size", model.parameterSize());
            item.put("quantization", model.quantization());
            if (model.contextLength() != null) {
                item.put("context_length", model.contextLength());
            } else {
                item.put("context_length", 0);
            }
            JsonArray caps = new JsonArray();
            for (String cap : model.capabilities()) {
                caps.add(cap);
            }
            item.put("capabilities", caps);
            boolean isRunning = running.stream()
                    .anyMatch(r -> OllamaApiClient.sameModel(r.name(), model.name())
                            || OllamaApiClient.sameModel(r.model(), model.name()));
            item.put("running", isRunning);
            item.put("ollama_state", isRunning ? "running" : "stopped");

            OllamaArtifactResolver.Resolution resolution = resolver.resolve(model.name());
            item.put("artifact", resolution.toJson());
            JsonObject compatibility;
            if (resolution.supportedLayout()) {
                ModelCompatibilityValidator.Compatibility compat = validator.validate(
                        resolution.weightBlob(), "gguf", config.preferredBackend(),
                        config.allowCudaFallback());
                compatibility = compat.toJson();
                if (!compat.architecture().isBlank()) {
                    item.put("architecture", compat.architecture());
                }
                if (!compat.quantization().isBlank()) {
                    item.put("quantization", compat.quantization());
                }
                if (compat.contextLength() > 0) {
                    item.put("context_length", compat.contextLength());
                }
                if (compat.parameterCount() > 0) {
                    item.put("parameter_count", compat.parameterCount());
                }
            } else {
                compatibility = new JsonObject();
                compatibility.put("status", resolution.status());
                compatibility.put("supported", false);
                compatibility.put("execution_class", ModelCompatibilityValidator.CLASS_UNSUPPORTED);
                compatibility.put("reason", resolution.reason());
                compatibility.put("preferred_backend", config.preferredBackend());
                compatibility.put("cuda_available", validator.cudaAvailable());
                JsonObject meta = resolution.ggufMetadata();
                if (meta != null) {
                    String arch = meta.getString("architecture", "");
                    if (!arch.isBlank()) {
                        item.put("architecture", arch);
                        compatibility.put("architecture", arch);
                    }
                    String quant = meta.getString("file_type", "");
                    if (!quant.isBlank()) {
                        item.put("quantization", quant);
                        compatibility.put("quantization", quant);
                    }
                    long context = meta.getLong("context_length", 0);
                    if (context > 0) {
                        item.put("context_length", context);
                        compatibility.put("context_length", context);
                    }
                    long params = meta.getLong("parameter_count", 0);
                    if (params > 0) {
                        item.put("parameter_count", params);
                        compatibility.put("parameter_count", params);
                    }
                }
            }
            item.put("compatibility", compatibility);
            item.put("compatible", compatibility.getBoolean("supported", false));

            String enrId = ModelStore.sanitizeId(model.name());
            ModelStore.StoredModel managed = store.findManaged(enrId);
            String existingId = "";
            String registrationState = "not_registered";
            if (managed != null) {
                existingId = managed.id();
                registrationState = "enr_registered";
            } else {
                String weightDigest = resolution.weightDigest();
                ModelStore.StoredModel byDigest = store.findManagedByDigest(
                        weightDigest == null || weightDigest.isBlank()
                                ? model.digest() : weightDigest);
                if (byDigest != null) {
                    existingId = byDigest.id();
                    registrationState = "enr_registered_same_digest";
                }
            }
            if (resolution.weightDigest() != null && !resolution.weightDigest().isBlank()) {
                item.put("weight_digest", resolution.weightDigest());
            }
            boolean registered = !existingId.isBlank();
            item.put("enr_registered", registered);
            item.put("enr_model_id", existingId);
            item.put("registration_state", registrationState);
            item.put("migratable", resolution.supportedLayout()
                    && compatibility.getBoolean("supported", false) && !registered);
            models.add(item);
        }
        root.put("models", models);
        return root;
    }
}
