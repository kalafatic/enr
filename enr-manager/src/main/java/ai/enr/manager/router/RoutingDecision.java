package ai.enr.manager.router;

import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;

import java.util.List;

/**
 * Authoritative, observable outcome of model routing for one inference request.
 *
 * <p>ENR has two operating modes. Priority is strict and deterministic:</p>
 * <ol>
 *   <li>{@link Backend#ENR_NATIVE} — the model is registered locally in ENR
 *       (imported, downloaded or placed in an ENR model directory with its
 *       artifact present) or explicitly loaded into the ENR runtime. ENR native
 *       always wins over an Ollama registration with the same identity, and a
 *       native failure never falls back to Ollama.</li>
 *   <li>{@link Backend#OLLAMA_PROXY} — the model is registered in Ollama but is
 *       not a usable local native ENR model; the request is forwarded to Ollama.</li>
 *   <li>{@link Backend#OTHER_PROVIDER} — a configured non-Ollama provider owns
 *       the model (explicit {@code provider:model} prefix or exactly one provider).</li>
 *   <li>{@link Backend#UNAVAILABLE} — no owner; the request fails explicitly.</li>
 * </ol>
 */
public record RoutingDecision(
        String requestedModel,
        String canonicalModelId,
        Backend backend,
        String reason,
        boolean enrRegistered,
        String enrId,
        String enrSource,
        boolean enrArtifactPresent,
        boolean ollamaRegistered,
        String ollamaModel,
        String providerId,
        String architecture,
        boolean nativeExecutable,
        List<String> missingCapabilities,
        String error,
        String fallbackReason,
        String originalError) {

    public enum Backend {
        ENR_NATIVE,
        OLLAMA_PROXY,
        OTHER_PROVIDER,
        UNAVAILABLE
    }

    public static RoutingDecision of(String requested, String canonical, Backend backend, String reason) {
        return new RoutingDecision(requested, canonical, backend, reason,
                backend == Backend.ENR_NATIVE, null, null, false, false, null, null, null,
                false, List.of(), null, null, null);
    }

    public RoutingDecision withNativeRegistration(String enrId, String source, boolean artifactPresent) {
        return new RoutingDecision(requestedModel, canonicalModelId, backend, reason,
                true, enrId, source, artifactPresent, ollamaRegistered, ollamaModel, providerId,
                architecture, nativeExecutable, missingCapabilities, error, fallbackReason, originalError);
    }

    public RoutingDecision withOllama(String ollamaModel, String providerId) {
        return new RoutingDecision(requestedModel, canonicalModelId, backend, reason,
                enrRegistered, enrId, enrSource, enrArtifactPresent, true, ollamaModel, providerId,
                architecture, nativeExecutable, missingCapabilities, error, fallbackReason, originalError);
    }

    public RoutingDecision withProvider(String providerId) {
        return new RoutingDecision(requestedModel, canonicalModelId, backend, reason,
                enrRegistered, enrId, enrSource, enrArtifactPresent, ollamaRegistered, ollamaModel,
                providerId, architecture, nativeExecutable, missingCapabilities, error,
                fallbackReason, originalError);
    }

    public RoutingDecision withNativeExecution(String architecture, boolean executable,
                                               List<String> missing) {
        return new RoutingDecision(requestedModel, canonicalModelId, backend, reason,
                enrRegistered, enrId, enrSource, enrArtifactPresent, ollamaRegistered, ollamaModel,
                providerId, architecture, executable, missing == null ? List.of() : List.copyOf(missing),
                error, fallbackReason, originalError);
    }

    public RoutingDecision withError(String error) {
        return new RoutingDecision(requestedModel, canonicalModelId, backend, reason,
                enrRegistered, enrId, enrSource, enrArtifactPresent, ollamaRegistered, ollamaModel,
                providerId, architecture, nativeExecutable, missingCapabilities, error,
                fallbackReason, originalError);
    }

    public RoutingDecision withFallback(String fallback, String original) {
        return new RoutingDecision(requestedModel, canonicalModelId, backend, reason,
                enrRegistered, enrId, enrSource, enrArtifactPresent, ollamaRegistered, ollamaModel,
                providerId, architecture, nativeExecutable, missingCapabilities, error,
                fallback, original);
    }

    public JsonObject toJson() {
        JsonObject obj = new JsonObject();
        obj.put("requested_model", requestedModel);
        obj.put("canonical_model", canonicalModelId);
        obj.put("backend", backend.name());
        obj.put("routing_reason", reason);
        obj.put("enr_registered", enrRegistered);
        obj.put("enr_id", enrId == null ? "" : enrId);
        obj.put("enr_source", enrSource == null ? "" : enrSource);
        obj.put("enr_artifact_present", enrArtifactPresent);
        obj.put("ollama_registered", ollamaRegistered);
        obj.put("ollama_model", ollamaModel == null ? "" : ollamaModel);
        obj.put("provider", providerId == null ? "" : providerId);
        obj.put("architecture", architecture == null ? "" : architecture);
        obj.put("native_executable", nativeExecutable);
        JsonArray missing = new JsonArray();
        for (String capability : missingCapabilities) {
            missing.add(capability);
        }
        obj.put("missing_capabilities", missing);
        if (error != null) {
            obj.put("error", error);
        }
        String fallback = fallbackReason != null ? fallbackReason
                : (backend == Backend.OLLAMA_PROXY && enrRegistered
                        ? "stale-enr-artifact-forwarded-to-ollama" : "none");
        obj.put("fallback", fallback);
        obj.put("fallback_occurred", fallbackReason != null);
        if (fallbackReason != null) {
            obj.put("fallback_reason", fallbackReason);
        }
        if (originalError != null) {
            obj.put("original_error", originalError);
        }
        return obj;
    }

    /** Adds the routing summary fields to an API response object. */
    public void applyTo(JsonObject response) {
        response.put("backend", backend.name());
        response.put("requested_model", requestedModel == null ? "" : requestedModel);
        response.put("canonical_model", canonicalModelId == null ? "" : canonicalModelId);
        response.put("routing_reason", reason == null ? "" : reason);
        response.put("enr_registered", enrRegistered);
        response.put("ollama_registered", ollamaRegistered);
        response.put("selected_provider", backend == Backend.ENR_NATIVE ? "enr-native"
                : (providerId == null || providerId.isBlank()
                        ? (backend == Backend.OLLAMA_PROXY ? "ollama" : "")
                        : providerId));
        response.put("fallback", fallbackReason != null);
        if (fallbackReason != null) {
            response.put("fallback_reason", fallbackReason);
        }
        if (originalError != null) {
            response.put("original_error", originalError);
        }
        response.put("routing", toJson());
    }
}
