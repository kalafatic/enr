package ai.enr.server;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.core.json.JsonParseException;
import ai.enr.core.json.JsonValue;
import ai.enr.manager.EnrManager;
import ai.enr.manager.provider.ChatMessage;
import ai.enr.manager.provider.Provider;
import ai.enr.manager.provider.ProviderClient;
import ai.enr.manager.provider.ProviderType;
import ai.enr.manager.router.ModelRouteException;
import ai.enr.manager.router.ModelRouter;
import ai.enr.manager.router.RoutingDecision;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;

import java.io.IOException;
import java.io.OutputStream;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Ollama-compatible API surface. Endpoints: /api/tags, /api/show, /api/pull,
 * /api/delete, /api/chat, /api/generate, /api/ps, /api/version. Streaming
 * responses use Ollama's newline-delimited JSON format.
 */
final class OllamaApiHandlers {

    private OllamaApiHandlers() {
    }

    static HttpHandler tags(EnrManager manager) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendOllamaError(exchange, 405, "Only GET allowed");
                return;
            }
            JsonObject body = new JsonObject();
            body.put("models", manager.ollamaTags());
            HttpSupport.sendJson(exchange, 200, body);
        };
    }

    static HttpHandler show(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendOllamaError(exchange, 405, "Only POST allowed");
                return;
            }
            try {
                JsonObject request = HttpSupport.parseBodyObject(exchange);
                String name = request.getString("name", "");
                if (name.isBlank()) {
                    name = request.getString("model", "");
                }
                HttpSupport.sendJson(exchange, 200, manager.ollamaShow(name));
            } catch (JsonParseException e) {
                sendOllamaError(exchange, 400, e.getMessage());
            } catch (IllegalArgumentException e) {
                sendOllamaError(exchange, 404, e.getMessage());
            }
        };
    }

    static HttpHandler pull(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendOllamaError(exchange, 405, "Only POST allowed");
                return;
            }
            JsonObject request = HttpSupport.parseBodyObject(exchange);
            String name = request.getString("name", "");
            boolean stream = request.getBoolean("stream", true);
            if (name.isBlank()) {
                sendOllamaError(exchange, 400, "Missing 'name' field");
                return;
            }
            if (!stream) {
                pullBlocking(exchange, manager, name);
                return;
            }
            exchange.getResponseHeaders().set("Content-Type", "application/x-ndjson; charset=utf-8");
            exchange.sendResponseHeaders(200, 0);
            try (OutputStream out = exchange.getResponseBody()) {
                status(out, "pulling manifest");
                String jobId;
                try {
                    jobId = manager.pullModel(name);
                } catch (Exception e) {
                    HttpSupport.sendNdJson(out, errorLine(e.getMessage() == null
                            ? e.getClass().getSimpleName() : e.getMessage()));
                    return;
                }
                if (jobId == null) {
                    HttpSupport.sendNdJson(out, errorLine("Download could not be started"));
                    return;
                }
                long lastUpdate = 0;
                while (true) {
                    var job = manager.downloads().get(jobId);
                    if (job.isEmpty()) {
                        break;
                    }
                    var current = job.get();
                    long now = System.currentTimeMillis();
                    if (now - lastUpdate > 200) {
                        lastUpdate = now;
                        JsonObject progress = new JsonObject();
                        progress.put("status", "downloading " + current.digest());
                        progress.put("digest", "sha256:" + current.digest());
                        progress.put("total", current.totalBytes());
                        progress.put("completed", current.completedBytes());
                        HttpSupport.sendNdJson(out, progress);
                    }
                    switch (current.status()) {
                        case COMPLETED -> {
                            JsonObject verify = new JsonObject();
                            verify.put("status", current.digest().isBlank()
                                    ? "writing manifest" : "verifying sha256 digest");
                            HttpSupport.sendNdJson(out, verify);
                            JsonObject done = new JsonObject();
                            done.put("status", "success");
                            HttpSupport.sendNdJson(out, done);
                            return;
                        }
                        case FAILED -> {
                            HttpSupport.sendNdJson(out, errorLine(current.error()));
                            return;
                        }
                        case CANCELLED -> {
                            HttpSupport.sendNdJson(out, errorLine("download cancelled"));
                            return;
                        }
                        default -> {
                            Thread.sleep(200);
                        }
                    }
                }
                HttpSupport.sendNdJson(out, errorLine("download job disappeared"));
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        };
    }

    private static void pullBlocking(HttpExchange exchange, EnrManager manager, String name)
            throws IOException {
        String jobId;
        try {
            jobId = manager.pullModel(name);
        } catch (Exception e) {
            sendOllamaError(exchange, 500, e.getMessage() == null
                    ? e.getClass().getSimpleName() : e.getMessage());
            return;
        }
        while (true) {
            var job = manager.downloads().get(jobId);
            if (job.isEmpty()) {
                sendOllamaError(exchange, 500, "download job disappeared");
                return;
            }
            var current = job.get();
            switch (current.status()) {
                case COMPLETED -> {
                    JsonObject done = new JsonObject();
                    done.put("status", "success");
                    HttpSupport.sendJson(exchange, 200, done);
                    return;
                }
                case FAILED -> {
                    sendOllamaError(exchange, 500, current.error());
                    return;
                }
                case CANCELLED -> {
                    sendOllamaError(exchange, 409, "download cancelled");
                    return;
                }
                default -> {
                    try {
                        Thread.sleep(200);
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                        return;
                    }
                }
            }
        }
    }

    static HttpHandler delete(EnrManager manager) {
        return exchange -> {
            if (!"DELETE".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendOllamaError(exchange, 405, "Only DELETE allowed");
                return;
            }
            try {
                JsonObject request = HttpSupport.parseBodyObject(exchange);
                String name = request.getString("name", "");
                if (name.isBlank()) {
                    sendOllamaError(exchange, 400, "Missing 'name' field");
                    return;
                }
                manager.removeModel(name);
                exchange.sendResponseHeaders(200, -1);
                exchange.close();
            } catch (JsonParseException e) {
                sendOllamaError(exchange, 400, e.getMessage());
            } catch (IllegalArgumentException e) {
                sendOllamaError(exchange, 404, e.getMessage());
            } catch (Exception e) {
                sendOllamaError(exchange, 500, e.getMessage());
            }
        };
    }

    /** Copies native timing breakdown into Ollama-compatible duration fields (ns). */
    private static void copyNativeTimingFields(JsonObject src, JsonObject dst) {
        if (src.has("prefill_ms")) {
            dst.put("prompt_eval_duration", Math.round(src.getDouble("prefill_ms", 0.0) * 1_000_000.0));
        }
        if (src.has("decode_ms")) {
            dst.put("eval_duration", Math.round(src.getDouble("decode_ms", 0.0) * 1_000_000.0));
        }
        if (src.has("tokenization_ms")) {
            dst.put("tokenization_duration", Math.round(src.getDouble("tokenization_ms", 0.0) * 1_000_000.0));
        }
        if (src.has("ttft_ms")) {
            dst.put("ttft_duration", Math.round(src.getDouble("ttft_ms", 0.0) * 1_000_000.0));
        }
    }

    static HttpHandler chat(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendOllamaError(exchange, 405, "Only POST allowed");
                return;
            }
            try {
                JsonObject request = HttpSupport.parseBodyObject(exchange);
                String model = request.getString("model", "");
                List<ChatMessage> messages = messagesFrom(request);
                boolean stream = request.getBoolean("stream", false);
                EnrManager.ChatOptions options = optionsFrom(request, stream);
                if (model.isBlank()) {
                    sendOllamaError(exchange, 400, "Missing 'model' field");
                    return;
                }
                manager.validateTools(model, options);
                if (!stream) {
                    JsonObject result = manager.chat(model, messages, options);
                    if (result.has("error")) {
                        sendOllamaErrorWithRouting(exchange, errorStatus(result),
                                result.getString("error", "inference failed"), result);
                        return;
                    }
                    JsonObject response = new JsonObject();
                    response.put("model", model);
                    response.put("created_at", java.time.Instant.now().toString());
                    JsonObject message = new JsonObject();
                    message.put("role", "assistant");
                    message.put("content", result.getString("content", ""));
                    JsonValue toolCalls = result.get("tool_calls");
                    if (toolCalls != null) {
                        message.put("tool_calls", toOllamaToolCalls(toolCalls));
                    }
                    JsonValue reasoning = result.get("reasoning_content");
                    if (reasoning != null) {
                        message.put("thinking", reasoning);
                    }
                    response.put("message", message);
                    response.put("done", true);
                    response.put("done_reason", result.getString("finish_reason", "stop"));
                    response.put("total_duration", result.getLong("elapsed_ms", 0) * 1_000_000);
                    response.put("prompt_eval_count", result.getInt("prompt_tokens", 0));
                    response.put("eval_count", result.getInt("completion_tokens", 0));
                    copyNativeTimingFields(result, response);
                    copyRoutingFields(result, response);
                    HttpSupport.sendJson(exchange, 200, response);
                    return;
                }
                exchange.getResponseHeaders().set("Content-Type", "application/x-ndjson; charset=utf-8");
                exchange.sendResponseHeaders(200, 0);
                try (OutputStream out = exchange.getResponseBody()) {
                    manager.chatStream(model, messages, options, chunk -> {
                        try {
                            JsonObject line = new JsonObject();
                            line.put("model", model);
                            line.put("created_at", java.time.Instant.now().toString());
                            JsonObject message = new JsonObject();
                            message.put("role", "assistant");
                            message.put("content", chunk.getString("content", ""));
                            if (chunk.getBoolean("done", false)) {
                                JsonValue toolCalls = chunk.get("tool_calls");
                                if (toolCalls != null) {
                                    message.put("tool_calls", toOllamaToolCalls(toolCalls));
                                }
                                JsonValue reasoning = chunk.get("reasoning_content");
                                if (reasoning != null) {
                                    message.put("thinking", reasoning);
                                }
                            }
                            line.put("message", message);
                            line.put("done", chunk.getBoolean("done", false));
                            if (chunk.has("backend")) {
                                line.put("backend", chunk.getString("backend", ""));
                            }
                            if (chunk.has("routing_reason")) {
                                line.put("routing_reason", chunk.getString("routing_reason", ""));
                            }
                            if (chunk.has("error")) {
                                line.put("error", chunk.getString("error", ""));
                            }
                            if (chunk.getBoolean("done", false)) {
                                line.put("done_reason", chunk.getString("finish_reason", "stop"));
                                line.put("total_duration", chunk.getLong("elapsed_ms", 0) * 1_000_000);
                                line.put("prompt_eval_count", chunk.getInt("prompt_tokens", 0));
                                line.put("eval_count", chunk.getInt("completion_tokens", 0));
                                copyNativeTimingFields(chunk, line);
                                copyRoutingFields(chunk, line);
                            }
                            HttpSupport.sendNdJson(out, line);
                        } catch (IOException e) {
                            throw new RuntimeException("client disconnected", e);
                        }
                    });
                } catch (RuntimeException ignored) {
                    // client disconnected
                }
            } catch (EnrManager.ToolCallingUnsupportedException e) {
                sendOllamaError(exchange, 400, e.getMessage());
            } catch (ModelRouteException e) {
                sendOllamaRoutingError(exchange, e);
            } catch (JsonParseException e) {
                sendOllamaError(exchange, 400, e.getMessage());
            } catch (IllegalArgumentException e) {
                sendOllamaError(exchange, 404, e.getMessage());
            } catch (Exception e) {
                sendOllamaError(exchange, 500, e.getMessage());
            }
        };
    }

    static HttpHandler generate(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendOllamaError(exchange, 405, "Only POST allowed");
                return;
            }
            try {
                JsonObject request = HttpSupport.parseBodyObject(exchange);
                String model = request.getString("model", "");
                String prompt = request.getString("prompt", "");
                boolean stream = request.getBoolean("stream", false);
                if (model.isBlank()) {
                    sendOllamaError(exchange, 400, "Missing 'model' field");
                    return;
                }
                List<ChatMessage> messages = List.of(ChatMessage.of("user", prompt));
                EnrManager.ChatOptions options = optionsFrom(request, stream);
                if (!stream) {
                    JsonObject result = manager.chat(model, messages, options);
                    if (result.has("error")) {
                        sendOllamaErrorWithRouting(exchange, errorStatus(result),
                                result.getString("error", "inference failed"), result);
                        return;
                    }
                    JsonObject response = new JsonObject();
                    response.put("model", model);
                    response.put("created_at", java.time.Instant.now().toString());
                    response.put("response", result.getString("content", ""));
                    response.put("done", true);
                    response.put("done_reason", result.getString("finish_reason", "stop"));
                    response.put("total_duration", result.getLong("elapsed_ms", 0) * 1_000_000);
                    response.put("prompt_eval_count", result.getInt("prompt_tokens", 0));
                    response.put("eval_count", result.getInt("completion_tokens", 0));
                    copyNativeTimingFields(result, response);
                    copyRoutingFields(result, response);
                    HttpSupport.sendJson(exchange, 200, response);
                    return;
                }
                exchange.getResponseHeaders().set("Content-Type", "application/x-ndjson; charset=utf-8");
                exchange.sendResponseHeaders(200, 0);
                try (OutputStream out = exchange.getResponseBody()) {
                    manager.chatStream(model, messages, options, chunk -> {
                        try {
                            JsonObject line = new JsonObject();
                            line.put("model", model);
                            line.put("created_at", java.time.Instant.now().toString());
                            line.put("response", chunk.getString("content", ""));
                            line.put("done", chunk.getBoolean("done", false));
                            if (chunk.has("backend")) {
                                line.put("backend", chunk.getString("backend", ""));
                            }
                            if (chunk.has("routing_reason")) {
                                line.put("routing_reason", chunk.getString("routing_reason", ""));
                            }
                            if (chunk.has("error")) {
                                line.put("error", chunk.getString("error", ""));
                            }
                            if (chunk.getBoolean("done", false)) {
                                line.put("done_reason", chunk.getString("finish_reason", "stop"));
                                line.put("total_duration", chunk.getLong("elapsed_ms", 0) * 1_000_000);
                                line.put("prompt_eval_count", chunk.getInt("prompt_tokens", 0));
                                line.put("eval_count", chunk.getInt("completion_tokens", 0));
                                copyNativeTimingFields(chunk, line);
                                copyRoutingFields(chunk, line);
                            }
                            HttpSupport.sendNdJson(out, line);
                        } catch (IOException e) {
                            throw new RuntimeException("client disconnected", e);
                        }
                    });
                } catch (RuntimeException ignored) {
                    // client disconnected
                }
            } catch (EnrManager.ToolCallingUnsupportedException e) {
                sendOllamaError(exchange, 400, e.getMessage());
            } catch (ModelRouteException e) {
                sendOllamaRoutingError(exchange, e);
            } catch (JsonParseException e) {
                sendOllamaError(exchange, 400, e.getMessage());
            } catch (IllegalArgumentException e) {
                sendOllamaError(exchange, 404, e.getMessage());
            } catch (Exception e) {
                sendOllamaError(exchange, 500, e.getMessage());
            }
        };
    }

    static HttpHandler ps(EnrManager manager) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendOllamaError(exchange, 405, "Only GET allowed");
                return;
            }
            HttpSupport.sendJson(exchange, 200, manager.ollamaPs());
        };
    }

    static HttpHandler version(EnrManager manager) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendOllamaError(exchange, 405, "Only GET allowed");
                return;
            }
            HttpSupport.sendJson(exchange, 200, manager.version());
        };
    }

    static HttpHandler copy(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendOllamaError(exchange, 405, "Only POST allowed");
                return;
            }
            try {
                JsonObject request = HttpSupport.parseBodyObject(exchange);
                String source = request.getString("source", "");
                String destination = request.getString("destination", "");
                if (source.isBlank()) {
                    sendOllamaError(exchange, 400, "Missing 'source' field");
                    return;
                }
                if (destination.isBlank()) {
                    sendOllamaError(exchange, 400, "Missing 'destination' field");
                    return;
                }
                manager.copyModel(source, destination);
                exchange.sendResponseHeaders(200, -1);
                exchange.close();
            } catch (JsonParseException e) {
                sendOllamaError(exchange, 400, e.getMessage());
            } catch (IllegalArgumentException e) {
                sendOllamaError(exchange, 404, e.getMessage());
            } catch (IllegalStateException e) {
                sendOllamaError(exchange, 409, e.getMessage());
            } catch (Exception e) {
                sendOllamaError(exchange, 500, e.getMessage());
            }
        };
    }

    /**
     * POST /api/create: registers a model from a Modelfile. The {@code FROM}
     * directive is interpreted — either a local GGUF file (imported) or an
     * installed model name (copied). Other Modelfile instructions are accepted
     * but not applied, matching ENR's native GGUF scope.
     */
    static HttpHandler create(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendOllamaError(exchange, 405, "Only POST allowed");
                return;
            }
            try {
                JsonObject request = HttpSupport.parseBodyObject(exchange);
                String name = request.getString("name", "");
                String modelfile = request.getString("modelfile", "");
                if (name.isBlank()) {
                    sendOllamaError(exchange, 400, "Missing 'name' field");
                    return;
                }
                String from = parseFrom(modelfile);
                if (from == null || from.isBlank()) {
                    sendOllamaError(exchange, 400, "Modelfile is missing a FROM directive");
                    return;
                }
                Path source = Path.of(from);
                if (Files.isRegularFile(source)) {
                    manager.importModel(source, name);
                } else {
                    manager.copyModel(from, name);
                }
                JsonObject response = new JsonObject();
                response.put("status", "success");
                HttpSupport.sendJson(exchange, 200, response);
            } catch (JsonParseException e) {
                sendOllamaError(exchange, 400, e.getMessage());
            } catch (IllegalArgumentException e) {
                sendOllamaError(exchange, 404, e.getMessage());
            } catch (Exception e) {
                sendOllamaError(exchange, 500, e.getMessage());
            }
        };
    }

    private static String parseFrom(String modelfile) {
        if (modelfile == null) {
            return null;
        }
        for (String line : modelfile.split("\\r?\\n")) {
            String trimmed = line.strip();
            if (trimmed.regionMatches(true, 0, "FROM", 0, 4)
                    && (trimmed.length() == 4 || Character.isWhitespace(trimmed.charAt(4)))) {
                return trimmed.substring(4).strip();
            }
        }
        return null;
    }

    static HttpHandler embed(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendOllamaError(exchange, 405, "Only POST allowed");
                return;
            }
            try {
                JsonObject request = HttpSupport.parseBodyObject(exchange);
                String model = request.getString("model", "");
                if (model.isBlank()) {
                    sendOllamaError(exchange, 400, "Missing 'model' field");
                    return;
                }
                List<String> inputs = inputsFrom(request);
                if (inputs.isEmpty()) {
                    sendOllamaError(exchange, 400, "Missing 'input' field");
                    return;
                }
                RoutingDecision route = manager.resolveRouting(model);
                if (route.backend() == RoutingDecision.Backend.ENR_NATIVE) {
                    JsonObject nativeEmbed = manager.embedLocal(route.canonicalModelId(), inputs);
                    JsonObject response = new JsonObject();
                    response.put("model", model);
                    response.put("embeddings", nativeEmbed.get("embeddings"));
                    response.put("prompt_eval_count", nativeEmbed.getInt("prompt_eval_count", 0));
                    HttpSupport.sendJson(exchange, 200, response);
                    return;
                }
                Provider provider = providerFor(manager, route);
                if (provider == null || (provider.type() != ProviderType.DEEPSEEK
                        && provider.type() != ProviderType.OPENAI
                        && provider.type() != ProviderType.OPENAI_COMPAT)) {
                    sendOllamaError(exchange, 501,
                            "Provider '" + (provider == null ? "?" : provider.id()) + "' ("
                                    + (provider == null ? "?" : provider.type().id())
                                    + ") does not support embeddings");
                    return;
                }
                JsonObject forwarded = new JsonObject();
                forwarded.put("model", route.canonicalModelId());
                forwarded.put("input", request.get("input"));
                byte[] body;
                try (ProviderClient client = new ProviderClient()) {
                    body = client.embeddings(provider, forwarded);
                }
                if (body == null) {
                    sendOllamaError(exchange, 502, "Provider rejected the embeddings request");
                    return;
                }
                JsonObject openAi = Json.parseObject(new String(body, StandardCharsets.UTF_8));
                JsonObject response = new JsonObject();
                response.put("model", model);
                JsonArray embeddings = new JsonArray();
                JsonArray data = openAi.getArray("data");
                if (data != null) {
                    for (int i = 0; i < data.size(); i++) {
                        JsonObject item = data.getObject(i);
                        JsonValue embedding = item == null ? null : item.get("embedding");
                        embeddings.add(embedding == null ? new JsonArray() : embedding);
                    }
                }
                response.put("embeddings", embeddings);
                JsonObject usage = openAi.getObject("usage");
                response.put("prompt_eval_count", usage == null ? 0 : usage.getInt("prompt_tokens", 0));
                HttpSupport.sendJson(exchange, 200, response);
            } catch (JsonParseException e) {
                sendOllamaError(exchange, 400, e.getMessage());
            } catch (IllegalArgumentException e) {
                sendOllamaError(exchange, 404, e.getMessage());
            } catch (Exception e) {
                sendOllamaError(exchange, 500, e.getMessage());
            }
        };
    }

    /**
     * Ollama-compatible {@code /api/embeddings}: single-embedding OpenAI-style
     * response. Native models produce the embedding directly; compatible
     * providers are proxied.
     */
    static HttpHandler embeddings(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendOllamaError(exchange, 405, "Only POST allowed");
                return;
            }
            try {
                JsonObject request = HttpSupport.parseBodyObject(exchange);
                String model = request.getString("model", "");
                if (model.isBlank()) {
                    sendOllamaError(exchange, 400, "Missing 'model' field");
                    return;
                }
                List<String> inputs = inputsFrom(request);
                if (inputs.isEmpty()) {
                    sendOllamaError(exchange, 400, "Missing 'input'/'prompt' field");
                    return;
                }
                RoutingDecision route = manager.resolveRouting(model);
                JsonArray embedding;
                if (route.backend() == RoutingDecision.Backend.ENR_NATIVE) {
                    JsonObject nativeEmbed = manager.embedLocal(route.canonicalModelId(), inputs);
                    JsonArray all = nativeEmbed.getArray("embeddings");
                    embedding = all == null || all.size() == 0 ? new JsonArray() : (JsonArray) all.get(0);
                } else {
                    Provider provider = providerFor(manager, route);
                    if (provider == null || (provider.type() != ProviderType.DEEPSEEK
                            && provider.type() != ProviderType.OPENAI
                            && provider.type() != ProviderType.OPENAI_COMPAT)) {
                        sendOllamaError(exchange, 501,
                                "Provider '" + (provider == null ? "?" : provider.id()) + "' ("
                                        + (provider == null ? "?" : provider.type().id())
                                        + ") does not support embeddings");
                        return;
                    }
                    JsonObject forwarded = new JsonObject();
                    forwarded.put("model", route.canonicalModelId());
                    forwarded.put("input", inputs.get(0));
                    byte[] body;
                    try (ProviderClient client = new ProviderClient()) {
                        body = client.embeddings(provider, forwarded);
                    }
                    if (body == null) {
                        sendOllamaError(exchange, 502, "Provider rejected the embeddings request");
                        return;
                    }
                    JsonObject openAi = Json.parseObject(new String(body, StandardCharsets.UTF_8));
                    JsonArray data = openAi.getArray("data");
                    JsonValue first = data == null || data.size() == 0 ? null
                            : data.getObject(0) == null ? null : data.getObject(0).get("embedding");
                    embedding = first instanceof JsonArray arr ? arr : new JsonArray();
                }
                JsonObject response = new JsonObject();
                response.put("embedding", embedding);
                HttpSupport.sendJson(exchange, 200, response);
            } catch (JsonParseException e) {
                sendOllamaError(exchange, 400, e.getMessage());
            } catch (IllegalArgumentException e) {
                sendOllamaError(exchange, 404, e.getMessage());
            } catch (Exception e) {
                sendOllamaError(exchange, 500, e.getMessage());
            }
        };
    }

    /** Extracts embedding inputs from {@code input} (string|array) or {@code prompt}. */
    private static List<String> inputsFrom(JsonObject request) {
        List<String> inputs = new ArrayList<>();
        JsonValue input = request.get("input");
        if (input instanceof JsonArray arr) {
            for (int i = 0; i < arr.size(); i++) {
                JsonValue value = arr.get(i);
                if (value == null) {
                    continue;
                }
                inputs.add(value instanceof ai.enr.core.json.JsonString s
                        ? s.value() : Json.write(value, false));
            }
        } else if (input != null) {
            inputs.add(input instanceof ai.enr.core.json.JsonString s
                    ? s.value() : Json.write(input, false));
        } else if (request.has("prompt")) {
            inputs.add(request.getString("prompt", ""));
        }
        return inputs;
    }

    private static List<ChatMessage> messagesFrom(JsonObject request) {
        List<ChatMessage> messages = new ArrayList<>();
        JsonArray arr = request.getArray("messages");
        if (arr == null) {
            return messages;
        }
        int[] callCounter = {0};
        for (int i = 0; i < arr.size(); i++) {
            JsonObject entry = arr.getObject(i);
            if (entry == null) {
                continue;
            }
            String content = entry.getString("content", "");
            JsonArray images = entry.getArray("images");
            if (images != null && images.size() > 0 && content.isEmpty()) {
                content = "[image input]";
            }
            JsonObject payload = null;
            JsonArray toolCalls = entry.getArray("tool_calls");
            if (toolCalls != null && toolCalls.size() > 0) {
                payload = new JsonObject();
                payload.put("tool_calls", canonicalToolCallsFromOllama(toolCalls, callCounter));
            }
            JsonValue thinking = entry.get("thinking");
            if (thinking != null) {
                if (payload == null) {
                    payload = new JsonObject();
                }
                payload.put("reasoning_content", thinking);
            }
            messages.add(ChatMessage.withPayload(entry.getString("role", "user"), content, payload));
        }
        return messages;
    }

    /**
     * Converts Ollama-format tool calls ({@code {function:{name,arguments}}})
     * into the canonical form ({@code {id,type,function:{...}}}) used by the
     * manager/provider layer.
     */
    private static JsonArray canonicalToolCallsFromOllama(JsonArray toolCalls, int[] callCounter) {
        JsonArray result = new JsonArray();
        for (int i = 0; i < toolCalls.size(); i++) {
            JsonObject entry = toolCalls.getObject(i);
            if (entry == null) {
                continue;
            }
            JsonObject function = entry.getObject("function");
            JsonObject call = new JsonObject();
            call.put("id", "call_" + callCounter[0]++);
            call.put("type", "function");
            JsonObject normalized = new JsonObject();
            if (function != null) {
                normalized.put("name", function.getString("name", ""));
                JsonValue arguments = function.get("arguments");
                normalized.put("arguments", arguments == null ? new JsonObject() : arguments);
            } else {
                normalized.put("name", "");
                normalized.put("arguments", new JsonObject());
            }
            call.put("function", normalized);
            result.add(call);
        }
        return result;
    }

    /**
     * Converts canonical tool calls back into the Ollama response format
     * ({@code [{function:{name,arguments}}]}) with arguments serialized as
     * objects.
     */
    private static JsonArray toOllamaToolCalls(JsonValue toolCalls) {
        JsonArray result = new JsonArray();
        if (!(toolCalls instanceof JsonArray arr)) {
            return result;
        }
        for (int i = 0; i < arr.size(); i++) {
            JsonObject entry = arr.getObject(i);
            if (entry == null) {
                continue;
            }
            JsonObject function = entry.getObject("function");
            JsonObject call = new JsonObject();
            JsonObject normalized = new JsonObject();
            if (function != null) {
                normalized.put("name", function.getString("name", ""));
                JsonValue arguments = function.get("arguments");
                if (arguments instanceof ai.enr.core.json.JsonString s) {
                    normalized.put("arguments", ai.enr.manager.provider.ProviderClient.parseArguments(s.value()));
                } else if (arguments != null) {
                    normalized.put("arguments", arguments);
                } else {
                    normalized.put("arguments", new JsonObject());
                }
            } else {
                normalized.put("name", "");
                normalized.put("arguments", new JsonObject());
            }
            call.put("function", normalized);
            result.add(call);
        }
        return result;
    }

    private static EnrManager.ChatOptions optionsFrom(JsonObject request, boolean stream) {
        JsonObject options = request.getObject("options");
        EnrManager.ChatOptions defaults = EnrManager.ChatOptions.defaults();
        Float temperature = null;
        Float topP = null;
        Integer topK = null;
        Float repeatPenalty = null;
        Integer maxTokens = null;
        Long seed = null;
        List<String> stop = List.of();
        Integer numCtx = null;
        if (options != null) {
            temperature = options.has("temperature") ? options.getFloat("temperature", 0.7f) : null;
            topP = options.has("top_p") ? options.getFloat("top_p", 0.9f) : null;
            topK = options.has("top_k") ? options.getInt("top_k", 40) : null;
            repeatPenalty = options.has("repeat_penalty") ? options.getFloat("repeat_penalty", 1.1f) : null;
            maxTokens = options.has("num_predict") ? options.getInt("num_predict", -1) : null;
            seed = options.has("seed") ? options.getLong("seed", 0) : null;
            numCtx = options.has("num_ctx") ? options.getInt("num_ctx", 0) : null;
            if (options.has("stop")) {
                JsonArray stopArr = options.getArray("stop");
                List<String> stops = new ArrayList<>();
                if (stopArr != null) {
                    for (int i = 0; i < stopArr.size(); i++) {
                        stops.add(stopArr.getString(i));
                    }
                }
                stop = stops;
            }
        }
        if (maxTokens == null && request.has("num_predict")) {
            maxTokens = request.getInt("num_predict", -1);
        }
        int effectiveMaxTokens = maxTokens != null ? maxTokens : defaults.maxTokens();
        String providerMode = providerModeFrom(request, options);
        return new EnrManager.ChatOptions(effectiveMaxTokens, temperature, topP, topK,
                repeatPenalty, seed, stop, stream, request.getArray("tools"), numCtx, providerMode);
    }

    private static JsonObject errorLine(String message) {
        JsonObject line = new JsonObject();
        line.put("error", message == null ? "unknown error" : message);
        return line;
    }

    private static void status(OutputStream out, String status) throws IOException {
        JsonObject line = new JsonObject();
        line.put("status", status);
        HttpSupport.sendNdJson(out, line);
    }

    /** Ollama error responses use a plain string error field. */
    private static void sendOllamaError(HttpExchange exchange, int status, String message) throws IOException {
        JsonObject body = new JsonObject();
        body.put("error", message == null ? "unknown error" : message);
        HttpSupport.sendJson(exchange, status, body);
    }

    /** Ollama-format error plus routing diagnostics from a failed inference result. */
    private static void sendOllamaErrorWithRouting(HttpExchange exchange, int status, String message,
                                                   JsonObject result) throws IOException {
        JsonObject body = new JsonObject();
        body.put("error", message == null ? "unknown error" : message);
        copyRoutingFields(result, body);
        HttpSupport.sendJson(exchange, status, body);
    }

    /** Explicit routing failure (unavailable / native capability) with the decision attached. */
    private static void sendOllamaRoutingError(HttpExchange exchange, ModelRouteException e)
            throws IOException {
        JsonObject body = new JsonObject();
        body.put("error", e.getMessage() == null ? "model routing failed" : e.getMessage());
        e.decision().applyTo(body);
        HttpSupport.sendJson(exchange, e.status(), body);
    }

    private static Provider providerFor(EnrManager manager, RoutingDecision route) {
        if (route.providerId() != null && !route.providerId().isBlank()) {
            Provider configured = manager.providers().get(route.providerId());
            if (configured != null) {
                return configured;
            }
        }
        if (route.backend() == RoutingDecision.Backend.OLLAMA_PROXY) {
            return manager.backendManager().ollamaProvider();
        }
        return null;
    }

    private static void copyRoutingFields(JsonObject source, JsonObject target) {
        if (source == null) {
            return;
        }
        if (source.has("backend")) {
            target.put("backend", source.getString("backend", ""));
        }
        if (source.has("routing_reason")) {
            target.put("routing_reason", source.getString("routing_reason", ""));
        }
        if (source.has("canonical_model")) {
            target.put("canonical_model", source.getString("canonical_model", ""));
        }
        if (source.has("requested_model")) {
            target.put("requested_model", source.getString("requested_model", ""));
        }
        if (source.has("provider")) {
            target.put("provider", source.getString("provider", ""));
        }
        if (source.has("selected_provider")) {
            target.put("selected_provider", source.getString("selected_provider", ""));
        }
        if (source.has("requested_provider_mode")) {
            target.put("requested_provider_mode", source.getString("requested_provider_mode", ""));
        }
        if (source.has("fallback")) {
            target.put("fallback", source.getBoolean("fallback", false));
        }
        if (source.has("fallback_reason")) {
            target.put("fallback_reason", source.getString("fallback_reason", ""));
        }
        if (source.has("original_error")) {
            target.put("original_error", source.getString("original_error", ""));
        }
        if (source.has("provider_latency_ms")) {
            target.put("provider_latency_ms", source.getLong("provider_latency_ms", 0));
        }
        if (source.has("enr_registered")) {
            target.put("enr_registered", source.getBoolean("enr_registered", false));
        }
        if (source.has("ollama_registered")) {
            target.put("ollama_registered", source.getBoolean("ollama_registered", false));
        }
        JsonValue routing = source.get("routing");
        if (routing != null) {
            target.put("routing", routing);
        }
    }

    /** Client-facing status for a chat/generate failure, honoring a propagated provider status. */
    private static int errorStatus(JsonObject result) {
        return result.has("error_status") ? result.getInt("error_status", 502) : 502;
    }

    /** Reads additive provider selection mode from request or nested options. */
    private static String providerModeFrom(JsonObject request, JsonObject options) {
        for (String key : new String[]{"provider_mode", "provider"}) {
            if (request != null && request.has(key)) {
                String v = request.getString(key, "");
                if (!v.isBlank()) return v;
            }
            if (options != null && options.has(key)) {
                String v = options.getString(key, "");
                if (!v.isBlank()) return v;
            }
        }
        return null;
    }
}
