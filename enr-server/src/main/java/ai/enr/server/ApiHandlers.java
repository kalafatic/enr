package ai.enr.server;

import ai.enr.core.json.JsonObject;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonValue;
import ai.enr.inference.GenerationEngine;
import ai.enr.inference.hybrid.HybridComputeBackend;
import ai.enr.runtime.EnrRuntime;
import ai.enr.runtime.ModelInstance;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;

import java.io.IOException;
import java.io.OutputStream;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Versioned REST API handlers (see ENR-API-SPECIFICATION.md).
 */
final class ApiHandlers {

    private ApiHandlers() {
    }

    static HttpHandler health(EnrRuntime runtime) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET allowed");
                return;
            }
            Set<String> failures = runtime.healthChecks();
            JsonObject body = new JsonObject();
            body.put("status", failures.isEmpty() ? "healthy" : "unhealthy");
            body.put("checks", failures.isEmpty() ? new JsonArray() : arrayOf(failures));
            HttpSupport.sendJson(exchange, failures.isEmpty() ? 200 : 503, body);
        };
    }

    static HttpHandler status(EnrRuntime runtime) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET allowed");
                return;
            }
            HttpSupport.sendJson(exchange, 200, runtime.status());
        };
    }

    static HttpHandler listModels(EnrRuntime runtime) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET allowed");
                return;
            }
            JsonArray models = new JsonArray();
            for (ModelInstance model : runtime.models().list()) {
                models.add(modelJson(model));
            }
            JsonObject body = new JsonObject();
            body.put("models", models);
            HttpSupport.sendJson(exchange, 200, body);
        };
    }

    static HttpHandler loadModel(EnrRuntime runtime) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only POST allowed");
                return;
            }
            try {
                JsonValue body = HttpSupport.parseBody(exchange);
                String path = field(body, "path");
                String backend = field(body, "backend");
                if (path == null || path.isBlank()) {
                    HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", "Missing 'path' field");
                    return;
                }
                ModelInstance model = runtime.loadModel(java.nio.file.Path.of(path),
                        backend == null || backend.isBlank() ? null : backend);
                JsonObject response = new JsonObject();
                response.put("model", modelJson(model));
                HttpSupport.sendJson(exchange, 200, response);
            } catch (IllegalArgumentException e) {
                HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", e.getMessage());
            } catch (Exception e) {
                HttpSupport.sendError(exchange, 422, "LOAD_FAILED", String.valueOf(e.getMessage()));
            }
        };
    }

    static HttpHandler unloadModel(EnrRuntime runtime) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only POST allowed");
                return;
            }
            try {
                JsonValue body = HttpSupport.parseBody(exchange);
                String id = field(body, "id");
                boolean force = "true".equalsIgnoreCase(field(body, "force"));
                if (id == null || id.isBlank()) {
                    HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", "Missing 'id' field");
                    return;
                }
                runtime.unloadModel(id, force);
                JsonObject response = new JsonObject();
                response.put("unloaded", id);
                HttpSupport.sendJson(exchange, 200, response);
            } catch (IllegalArgumentException e) {
                HttpSupport.sendError(exchange, 404, "MODEL_NOT_FOUND", e.getMessage());
            } catch (IllegalStateException e) {
                HttpSupport.sendError(exchange, 409, "MODEL_IN_USE", e.getMessage());
            }
        };
    }

    static HttpHandler getModel(EnrRuntime runtime) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET allowed");
                return;
            }
            String id = exchange.getRequestURI().getPath().substring("/api/v1/models/".length());
            id = URLDecoder.decode(id, StandardCharsets.UTF_8);
            ModelInstance model = runtime.models().get(id);
            if (model == null) {
                HttpSupport.sendError(exchange, 404, "MODEL_NOT_FOUND", "Model not loaded: " + id);
                return;
            }
            JsonObject response = new JsonObject();
            response.put("model", modelJson(model));
            response.put("active_kv", runtime.sessions().kvMetricsForModel(id));
            HttpSupport.sendJson(exchange, 200, response);
        };
    }

    private static void putNativeTimings(JsonObject response, EnrRuntime.TextResult result) {
        response.put("tokenization_ms", result.tokenizationMs());
        response.put("prefill_ms", result.prefillMs());
        response.put("decode_ms", result.decodeMs());
        response.put("ttft_ms", result.ttftMs());
        response.put("prefill_tokens_per_second", result.prefillMs() > 0.0
                ? result.promptTokens() * 1000.0 / result.prefillMs() : 0.0);
        int decodeTokens = Math.max(0, result.generatedTokens() - 1);
        response.put("decode_tokens_per_second", result.decodeMs() > 0.0
                ? decodeTokens * 1000.0 / result.decodeMs() : 0.0);
    }

    static HttpHandler infer(EnrRuntime runtime) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only POST allowed");
                return;
            }
            try {
                JsonValue body = HttpSupport.parseBody(exchange);
                String modelId = field(body, "model");
                String prompt = field(body, "prompt");
                if (modelId == null || prompt == null) {
                    HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", "Missing 'model' or 'prompt'");
                    return;
                }
                EnrRuntime.InferenceOptions options = parseOptions(body);
                var result = runtime.infer(modelId, prompt, options, null);
                JsonObject response = new JsonObject();
                response.put("request_id", java.util.UUID.randomUUID().toString());
                response.put("model", modelId);
                response.put("text", result.text());
                JsonArray tokens = new JsonArray();
                for (int token : result.tokenIds()) {
                    tokens.add(token);
                }
                response.put("tokens", tokens);
                response.put("prompt_tokens", result.promptTokens());
                response.put("generated_tokens", result.generatedTokens());
                response.put("reason", result.reason().name());
                response.put("elapsed_ms", result.elapsedMs());
                putNativeTimings(response, result);
                if (result.failed()) {
                    response.put("error", result.error() == null ? "native inference failed" : result.error());
                }
                HttpSupport.sendJson(exchange, result.failed() ? 500 : 200, response);
            } catch (IllegalArgumentException e) {
                HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", e.getMessage());
            } catch (Exception e) {
                HttpSupport.sendError(exchange, 500, "INFERENCE_FAILED", String.valueOf(e.getMessage()));
            }
        };
    }

    static HttpHandler inferStream(EnrRuntime runtime) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only POST allowed");
                return;
            }
            try {
                JsonValue body = HttpSupport.parseBody(exchange);
                String modelId = field(body, "model");
                String prompt = field(body, "prompt");
                if (modelId == null || prompt == null) {
                    HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", "Missing 'model' or 'prompt'");
                    return;
                }
                EnrRuntime.InferenceOptions options = parseOptions(body);

                // Start the stream inside the runtime first so we can publish the
                // runtime's actual request_id in the SSE start event. Token writes
                // wait on startGate until the start event has been sent.
                java.util.concurrent.CountDownLatch startGate = new java.util.concurrent.CountDownLatch(1);
                java.util.concurrent.atomic.AtomicReference<OutputStream> outRef =
                        new java.util.concurrent.atomic.AtomicReference<>();
                var handle = runtime.inferStream(modelId, prompt, options, (tokenId, piece) -> {
                    try {
                        startGate.await();
                        OutputStream out = outRef.get();
                        if (out == null) {
                            throw new IllegalStateException("SSE response stream unavailable");
                        }
                        JsonObject event = new JsonObject();
                        event.put("token_id", tokenId);
                        event.put("text", piece);
                        HttpSupport.sendSseEvent(out, "token", event);
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                        throw new RuntimeException("SSE stream interrupted", e);
                    } catch (IOException e) {
                        throw new RuntimeException("SSE stream closed", e);
                    }
                });

                try {
                    exchange.getResponseHeaders().set("Content-Type", "text/event-stream; charset=utf-8");
                    exchange.getResponseHeaders().set("Cache-Control", "no-cache");
                    exchange.getResponseHeaders().set("Connection", "keep-alive");
                    exchange.sendResponseHeaders(200, 0);

                    try (OutputStream out = exchange.getResponseBody()) {
                        outRef.set(out);
                        JsonObject start = new JsonObject();
                        start.put("request_id", handle.requestId());
                        start.put("model", modelId);
                        HttpSupport.sendSseEvent(out, "start", start);
                        startGate.countDown();

                        var result = handle.future().join();
                        JsonObject done = new JsonObject();
                        done.put("request_id", handle.requestId());
                        done.put("reason", result.reason().name());
                        done.put("prompt_tokens", result.promptTokens());
                        done.put("generated_tokens", result.generatedTokens());
                        done.put("elapsed_ms", result.elapsedMs());
                        done.put("full_text", result.text());
                        if (result.failed()) {
                            done.put("error", result.error() == null ? "native inference failed" : result.error());
                        }
                        HttpSupport.sendSseEvent(out, "done", done);
                    } catch (RuntimeException ignored) {
                        // client disconnected
                    }
                } finally {
                    startGate.countDown();
                }
            } catch (IllegalArgumentException e) {
                HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", e.getMessage());
            } catch (IOException e) {
                // response stream closed/disconnected
            } catch (RuntimeException e) {
                HttpSupport.sendError(exchange, 500, "INFERENCE_FAILED",
                        e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage());
            }
        };
    }

    static HttpHandler cancel(EnrRuntime runtime) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only POST allowed");
                return;
            }
            JsonValue body = HttpSupport.parseBody(exchange);
            String requestId = field(body, "request_id");
            String sessionId = field(body, "session_id");
            if (requestId == null && sessionId == null) {
                HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", "Provide 'request_id' or 'session_id'");
                return;
            }
            boolean cancelled = runtime.cancelStream(requestId, sessionId);
            JsonObject response = new JsonObject();
            response.put("cancelled", cancelled);
            if (!cancelled) {
                response.put("reason", "no_active_request");
            }
            HttpSupport.sendJson(exchange, 200, response);
        };
    }

    static HttpHandler sessions(EnrRuntime runtime) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET allowed");
                return;
            }
            JsonArray arr = new JsonArray();
            for (var session : runtime.sessions().list()) {
                JsonObject s = new JsonObject();
                s.put("id", session.id());
                s.put("model", session.modelId());
                s.put("context_length", session.contextLength());
                s.put("created_at", session.createdAt());
                s.put("last_active_at", session.lastActiveAt());
                s.put("kv", session.kvCache().metrics());
                arr.add(s);
            }
            JsonObject body = new JsonObject();
            body.put("sessions", arr);
            HttpSupport.sendJson(exchange, 200, body);
        };
    }

    static HttpHandler metrics(EnrRuntime runtime) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET allowed");
                return;
            }
            JsonObject body = runtime.metrics().toJson();
            body.put("kv", runtime.sessions().kvMetrics());
            HttpSupport.sendJson(exchange, 200, body);
        };
    }

    static HttpHandler devices(EnrRuntime runtime) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET allowed");
                return;
            }
            JsonArray arr = new JsonArray();
            for (var device : runtime.devices()) {
                JsonObject d = new JsonObject();
                d.put("index", device.index());
                d.put("type", device.type().id());
                d.put("name", device.name());
                d.put("total_memory_bytes", device.totalMemoryBytes());
                d.put("free_memory_bytes", device.freeMemoryBytes());
                d.put("driver_version", device.driverVersion());
                d.put("available", device.available());
                arr.add(d);
            }
            JsonObject body = new JsonObject();
            body.put("devices", arr);
            HttpSupport.sendJson(exchange, 200, body);
        };
    }

    private static EnrRuntime.InferenceOptions parseOptions(JsonValue body) {
        var defaults = EnrRuntime.InferenceOptions.defaults();
        if (!(body instanceof JsonObject obj)) {
            return defaults;
        }
        // Explicitly reject known sampling options that this native surface does
        // not implement instead of silently dropping them.
        String[] unsupported = {
                "stop", "typical_p", "min_p", "tfs_z", "mirostat",
                "mirostat_tau", "mirostat_eta", "num_keep", "ignore_eos",
                "penalize_nl", "logprobs", "top_logprobs", "n", "best_of", "repeat_last_n"
        };
        for (String key : unsupported) {
            if (obj.has(key)) {
                throw new IllegalArgumentException("Unsupported parameter: " + key);
            }
        }
        int maxTokens = obj.has("max_tokens")
                ? requireInt(obj, "max_tokens", defaults.maxTokens())
                : defaults.maxTokens();
        var sampling = defaults.sampling();
        if (obj.has("temperature")) {
            float v = requireFiniteFloat(obj, "temperature");
            if (v < 0.0f) {
                throw new IllegalArgumentException("temperature must be >= 0");
            }
            sampling = sampling.withTemperature(v);
        }
        if (obj.has("top_p")) {
            float v = requireFiniteFloat(obj, "top_p");
            if (!(v > 0.0f && v <= 1.0f)) {
                throw new IllegalArgumentException("top_p must be in (0, 1]");
            }
            sampling = sampling.withTopP(v);
        }
        if (obj.has("top_k")) {
            int v = requireInt(obj, "top_k", 0);
            if (v < 0) {
                throw new IllegalArgumentException("top_k must be >= 0");
            }
            sampling = sampling.withTopK(v);
        }
        if (obj.has("repeat_penalty")) {
            float v = requireFiniteFloat(obj, "repeat_penalty");
            if (v <= 0.0f) {
                throw new IllegalArgumentException("repeat_penalty must be > 0");
            }
            sampling = sampling.withRepeatPenalty(v);
        }
        if (obj.has("frequency_penalty")) {
            sampling = sampling.withFrequencyPenalty(requireFiniteFloat(obj, "frequency_penalty"));
        }
        if (obj.has("presence_penalty")) {
            sampling = sampling.withPresencePenalty(requireFiniteFloat(obj, "presence_penalty"));
        }
        if (obj.has("seed")) {
            JsonValue seedValue = obj.get("seed");
            if (!(seedValue instanceof ai.enr.core.json.JsonNumber n)) {
                throw new IllegalArgumentException("seed must be an integer");
            }
            sampling = sampling.withSeed(n.asLong());
        }
        String sessionId = obj.getString("session_id");
        Set<Integer> stopTokens = defaults.stopTokenIds();
        if (obj.has("stop_token_ids")) {
            var stopArr = obj.getArray("stop_token_ids");
            if (stopArr == null) {
                throw new IllegalArgumentException("stop_token_ids must be an array of integers");
            }
            stopTokens = new java.util.HashSet<>();
            for (int i = 0; i < stopArr.size(); i++) {
                JsonValue value = stopArr.get(i);
                if (!(value instanceof ai.enr.core.json.JsonNumber n)) {
                    throw new IllegalArgumentException("stop_token_ids must contain integers");
                }
                stopTokens.add((int) n.asLong());
            }
        }
        Integer timeout = obj.has("timeout_seconds")
                ? requireInt(obj, "timeout_seconds", 0) : null;
        return new EnrRuntime.InferenceOptions(maxTokens, sampling, stopTokens, sessionId, timeout);
    }

    private static float requireFiniteFloat(JsonObject obj, String key) {
        JsonValue value = obj.get(key);
        if (!(value instanceof ai.enr.core.json.JsonNumber n)) {
            throw new IllegalArgumentException(key + " must be a number");
        }
        double d = n.asDouble();
        float f = (float) d;
        if (!Double.isFinite(d) || !Float.isFinite(f)) {
            throw new IllegalArgumentException(key + " must be finite");
        }
        return f;
    }

    private static int requireInt(JsonObject obj, String key, int defaultValue) {
        JsonValue value = obj.get(key);
        if (!(value instanceof ai.enr.core.json.JsonNumber n)) {
            throw new IllegalArgumentException(key + " must be an integer");
        }
        double d = n.asDouble();
        if (!Double.isFinite(d) || d != Math.rint(d)) {
            throw new IllegalArgumentException(key + " must be an integer");
        }
        long l = (long) d;
        if (l < Integer.MIN_VALUE || l > Integer.MAX_VALUE) {
            throw new IllegalArgumentException(key + " is out of range");
        }
        return (int) l;
    }

    private static JsonObject modelJson(ModelInstance model) {
        JsonObject m = new JsonObject();
        m.put("id", model.id());
        m.put("path", model.path().toString());
        m.put("state", model.state().name().toLowerCase());
        m.put("architecture", model.loadedModel().architecture().family());
        m.put("vocab_size", model.loadedModel().architecture().vocabSize());
        m.put("d_model", model.loadedModel().architecture().dModel());
        m.put("num_heads", model.loadedModel().architecture().numHeads());
        m.put("num_kv_heads", model.loadedModel().architecture().numKvHeads());
        m.put("num_blocks", model.loadedModel().architecture().numBlocks());
        m.put("dff", model.loadedModel().architecture().dff());
        m.put("max_seq_len", model.loadedModel().architecture().maxSeqLen());
        m.put("positional_encoding", model.loadedModel().architecture().positionalEncoding());
        m.put("parameters", model.loadedModel().totalParameters());
        m.put("weight_bytes", model.loadedModel().weightBytes());
        m.put("backend", model.backend().name());
        m.put("active_sessions", model.activeSessions());
        m.put("total_requests", model.totalRequests());
        m.put("loaded_at", model.loadedAt());
        // Planned placement comes from the memory plan; actual measurements come
        // from the live backend/session counters and are kept in a separate object.
        JsonObject planned = new JsonObject();
        planned.put("kv_placement", model.kvPlacement().name());
        planned.put("kv_gpu_layers", model.kvGpuLayers());
        if (model.memoryPlan() != null) {
            var plan = model.memoryPlan();
            planned.put("feasible", plan.feasible());
            planned.put("error", plan.error() == null ? "" : plan.error());
            planned.put("policy", plan.policy().name());
            planned.put("execution_class", plan.executionClass());
            planned.put("context_length", plan.contextLength());
            planned.put("batch_size", plan.batchSize());
            planned.put("total_weight_bytes", plan.totalWeightBytes());
            planned.put("gpu_weight_bytes", plan.gpuWeightBytes());
            planned.put("host_weight_bytes", plan.hostWeightBytes());
            planned.put("expert_tensor_bytes", plan.expertTensorBytes());
            planned.put("expert_cache_bytes", plan.expertCacheBytes());
            planned.put("kv_bytes", plan.kvBytes());
            planned.put("kv_placement", plan.kvPlacement().name());
            planned.put("kv_gpu_bytes", plan.kvGpuBytes());
            planned.put("kv_host_bytes", plan.kvHostBytes());
            planned.put("kv_gpu_layers", plan.kvGpuLayers());
            planned.put("kv_host_layers", plan.kvHostLayers());
            planned.put("workspace_bytes", plan.workspaceBytes());
            planned.put("reserve_bytes", plan.reserveBytes());
            planned.put("estimated_peak_gpu_bytes", plan.estimatedPeakGpuBytes());
            planned.put("estimated_peak_host_bytes", plan.estimatedPeakHostBytes());
        }
        m.put("planned", planned);
        JsonObject actual = new JsonObject();
        actual.put("backend", model.backend().name());
        actual.put("vram_bytes", model.vramBytes());
        actual.put("peak_vram_bytes", model.peakVramBytes());
        actual.put("weight_bytes_loaded", model.weightBytesLoaded());
        if (model.backend() instanceof HybridComputeBackend hybrid) {
            actual.put("backend_metrics", hybrid.metricsJson());
        } else if (!model.backend().metrics().isEmpty()) {
            JsonObject bm = new JsonObject();
            for (Map.Entry<String, Long> e : model.backend().metrics().entrySet()) {
                bm.put(e.getKey(), e.getValue());
            }
            actual.put("backend_metrics", bm);
        }
        m.put("actual", actual);
        return m;
    }

    private static String field(JsonValue body, String key) {
        if (body instanceof JsonObject obj) {
            JsonValue v = obj.get(key);
            if (v instanceof ai.enr.core.json.JsonString s) {
                return s.value();
            }
            if (v instanceof ai.enr.core.json.JsonNumber n) {
                return String.valueOf((long) n.asDouble());
            }
        }
        return null;
    }

    private static JsonArray arrayOf(Iterable<String> values) {
        JsonArray arr = new JsonArray();
        for (String value : values) {
            arr.add(value);
        }
        return arr;
    }
}
