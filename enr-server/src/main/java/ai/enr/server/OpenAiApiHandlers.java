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
import ai.enr.manager.router.ModelRouteException;
import ai.enr.manager.router.ModelRouter;
import ai.enr.manager.router.RoutingDecision;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;

import java.io.IOException;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.UUID;

/**
 * OpenAI-compatible API surface. Endpoints: /v1/models, /v1/chat/completions,
 * /v1/completions, /v1/embeddings. Streaming uses OpenAI's SSE chunk format
 * terminated by {@code data: [DONE]}.
 */
final class OpenAiApiHandlers {

    private OpenAiApiHandlers() {
    }

    static HttpHandler models(EnrManager manager) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET allowed");
                return;
            }
            JsonObject body = new JsonObject();
            body.put("object", "list");
            JsonArray data = new JsonArray();
            long created = System.currentTimeMillis() / 1000;
            for (String name : manager.routableModelNames()) {
                JsonObject entry = new JsonObject();
                entry.put("id", name);
                entry.put("object", "model");
                entry.put("created", created);
                entry.put("owned_by", "enr");
                data.add(entry);
            }
            body.put("data", data);
            HttpSupport.sendJson(exchange, 200, body);
        };
    }

    static HttpHandler chatCompletions(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only POST allowed");
                return;
            }
            try {
                JsonObject request = HttpSupport.parseBodyObject(exchange);
                String model = request.getString("model", "");
                boolean stream = request.getBoolean("stream", false);
                List<ChatMessage> messages = messagesFrom(request);
                EnrManager.ChatOptions options = chatOptionsFrom(request, stream);
                if (model.isBlank()) {
                    HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", "Missing 'model' field");
                    return;
                }
                manager.validateTools(model, options);
                if (!stream) {
                    JsonObject result = manager.chat(model, messages, options);
                    if (result.has("error")) {
                        HttpSupport.sendError(exchange, errorStatus(result), "INFERENCE_FAILED",
                                result.getString("error", "inference failed"), routingExtra(result));
                        return;
                    }
                    JsonObject response = completionResponse(model, result);
                    copyRoutingFields(result, response);
                    if (result.has("backend")) {
                        exchange.getResponseHeaders().set("X-ENR-Backend",
                                result.getString("backend", ""));
                    }
                    HttpSupport.sendJson(exchange, 200, response);
                    return;
                }
                exchange.getResponseHeaders().set("Content-Type", "text/event-stream; charset=utf-8");
                exchange.getResponseHeaders().set("Cache-Control", "no-cache");
                exchange.sendResponseHeaders(200, 0);
                try (OutputStream out = exchange.getResponseBody()) {
                    String id = "chatcmpl-" + UUID.randomUUID();
                    long created = System.currentTimeMillis() / 1000;
                    final int[] promptTokens = {0};
                    final int[] completionTokens = {0};
                    final String[] finishReason = {"stop"};
                    manager.chatStream(model, messages, options, chunk -> {
                        try {
                            JsonObject line = new JsonObject();
                            line.put("id", id);
                            line.put("object", "chat.completion.chunk");
                            line.put("created", created);
                            line.put("model", model);
                            if (chunk.has("backend")) {
                                line.put("backend", chunk.getString("backend", ""));
                            }
                            if (chunk.has("error")) {
                                line.put("error", chunk.getString("error", ""));
                            }
                            JsonArray choices = new JsonArray();
                            JsonObject choice = new JsonObject();
                            choice.put("index", 0);
                            JsonObject delta = new JsonObject();
                            if (chunk.getBoolean("done", false)) {
                                delta.put("content", "");
                                String finish = chunk.getString("finish_reason", "stop");
                                if (finish.isBlank()) {
                                    finish = "stop";
                                }
                                JsonValue toolCalls = chunk.get("tool_calls");
                                if (toolCalls != null) {
                                    delta.put("tool_calls", toOpenAiToolCalls(toolCalls));
                                }
                                JsonValue reasoning = chunk.get("reasoning_content");
                                if (reasoning != null) {
                                    delta.put("reasoning_content", reasoning);
                                }
                                choice.put("finish_reason", finish);
                                finishReason[0] = finish;
                                promptTokens[0] = chunk.getInt("prompt_tokens", 0);
                                completionTokens[0] = chunk.getInt("completion_tokens", 0);
                            } else {
                                delta.put("content", chunk.getString("content", ""));
                                choice.put("finish_reason", (String) null);
                            }
                            choice.put("delta", delta);
                            choices.add(choice);
                            line.put("choices", choices);
                            if (chunk.getBoolean("done", false)) {
                                JsonObject usage = new JsonObject();
                                usage.put("prompt_tokens", promptTokens[0]);
                                usage.put("completion_tokens", completionTokens[0]);
                                usage.put("total_tokens", promptTokens[0] + completionTokens[0]);
                                line.put("usage", usage);
                            }
                            HttpSupport.sendSseData(out, line);
                            if (chunk.getBoolean("done", false)) {
                                out.write("data: [DONE]\n\n".getBytes(java.nio.charset.StandardCharsets.UTF_8));
                                out.flush();
                            }
                        } catch (IOException e) {
                            throw new RuntimeException("client disconnected", e);
                        }
                    });
                } catch (RuntimeException ignored) {
                    // client disconnected
                }
            } catch (EnrManager.ToolCallingUnsupportedException e) {
                HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", e.getMessage());
            } catch (ModelRouteException e) {
                sendRoutingError(exchange, e);
            } catch (JsonParseException e) {
                HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", e.getMessage());
            } catch (IllegalArgumentException e) {
                HttpSupport.sendError(exchange, 404, "MODEL_NOT_FOUND", e.getMessage());
            } catch (Exception e) {
                HttpSupport.sendError(exchange, 500, "INFERENCE_FAILED", e.getMessage());
            }
        };
    }

    static HttpHandler completions(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only POST allowed");
                return;
            }
            try {
                JsonObject request = HttpSupport.parseBodyObject(exchange);
                String model = request.getString("model", "");
                String prompt = request.getString("prompt", "");
                if (model.isBlank()) {
                    HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", "Missing 'model' field");
                    return;
                }
                List<ChatMessage> messages = List.of(ChatMessage.of("user", prompt));
                JsonObject result = manager.chat(model, messages,
                        chatOptionsFrom(request, false));
                if (result.has("error")) {
                    HttpSupport.sendError(exchange, errorStatus(result), "INFERENCE_FAILED",
                            result.getString("error", "inference failed"), routingExtra(result));
                    return;
                }
                JsonObject response = new JsonObject();
                response.put("id", "cmpl-" + UUID.randomUUID());
                response.put("object", "text_completion");
                response.put("created", System.currentTimeMillis() / 1000);
                response.put("model", model);
                JsonArray choices = new JsonArray();
                JsonObject choice = new JsonObject();
                choice.put("text", result.getString("content", ""));
                choice.put("index", 0);
                choice.put("finish_reason", result.getString("finish_reason", "stop"));
                choices.add(choice);
                response.put("choices", choices);
                JsonObject usage = new JsonObject();
                usage.put("prompt_tokens", result.getInt("prompt_tokens", 0));
                usage.put("completion_tokens", result.getInt("completion_tokens", 0));
                usage.put("total_tokens", result.getInt("prompt_tokens", 0)
                        + result.getInt("completion_tokens", 0));
                response.put("usage", usage);
                copyRoutingFields(result, response);
                if (result.has("backend")) {
                    exchange.getResponseHeaders().set("X-ENR-Backend",
                            result.getString("backend", ""));
                }
                HttpSupport.sendJson(exchange, 200, response);
            } catch (JsonParseException e) {
                HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", e.getMessage());
            } catch (ModelRouteException e) {
                sendRoutingError(exchange, e);
            } catch (IllegalArgumentException e) {
                HttpSupport.sendError(exchange, 404, "MODEL_NOT_FOUND", e.getMessage());
            } catch (Exception e) {
                HttpSupport.sendError(exchange, 500, "INFERENCE_FAILED", e.getMessage());
            }
        };
    }

    /**
     * Embeddings are only supported through providers that implement the
     * OpenAI embeddings wire format. Native ENR models do not expose hidden
     * states, so they return an explicit 501 — documented limitation.
     */
    static HttpHandler embeddings(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only POST allowed");
                return;
            }
            try {
                JsonObject request = HttpSupport.parseBodyObject(exchange);
                String model = request.getString("model", "");
                RoutingDecision route = manager.resolveRouting(model);
                if (route.backend() == RoutingDecision.Backend.ENR_NATIVE) {
                    List<String> inputs = embeddingsInputs(request);
                    JsonObject nativeEmbed = manager.embedLocal(route.canonicalModelId(), inputs);
                    JsonArray all = nativeEmbed.getArray("embeddings");
                    JsonObject response = new JsonObject();
                    response.put("object", "list");
                    JsonArray data = new JsonArray();
                    for (int i = 0; i < all.size(); i++) {
                        JsonObject item = new JsonObject();
                        item.put("object", "embedding");
                        item.put("index", i);
                        item.put("embedding", all.get(i));
                        data.add(item);
                    }
                    response.put("data", data);
                    response.put("model", model);
                    JsonObject usage = new JsonObject();
                    usage.put("prompt_tokens", nativeEmbed.getInt("prompt_eval_count", 0));
                    usage.put("total_tokens", nativeEmbed.getInt("prompt_eval_count", 0));
                    response.put("usage", usage);
                    HttpSupport.sendJson(exchange, 200, response);
                    return;
                }
                Provider provider = route.providerId() == null ? null
                        : manager.providers().get(route.providerId());
                if (provider == null && route.backend() == RoutingDecision.Backend.OLLAMA_PROXY) {
                    provider = manager.backendManager().ollamaProvider();
                }
                if (provider == null) {
                    HttpSupport.sendError(exchange, 404, "MODEL_NOT_FOUND",
                            "No provider available for model '" + model + "'");
                    return;
                }
                if (provider.type() == ai.enr.manager.provider.ProviderType.ANTHROPIC
                        || provider.type() == ai.enr.manager.provider.ProviderType.GEMINI
                        || provider.type() == ai.enr.manager.provider.ProviderType.OLLAMA
                        || provider.type() == ai.enr.manager.provider.ProviderType.LLAMACPP
                        || provider.type() == ai.enr.manager.provider.ProviderType.NATIVE) {
                    HttpSupport.sendError(exchange, 501, "UNSUPPORTED",
                            "Provider '" + provider.id() + "' (" + provider.type().id()
                                    + ") does not support embeddings");
                    return;
                }
                JsonObject forwarded = new JsonObject();
                forwarded.put("model", route.canonicalModelId());
                forwarded.put("input", request.get("input"));
                byte[] body = sendProviderEmbeddings(provider, forwarded);
                if (body == null) {
                    HttpSupport.sendError(exchange, 502, "PROVIDER_ERROR", "Provider rejected the request");
                    return;
                }
                byte[] bytes = Json.write(Json.parse(new String(body, java.nio.charset.StandardCharsets.UTF_8)), false)
                        .getBytes(java.nio.charset.StandardCharsets.UTF_8);
                exchange.getResponseHeaders().set("Content-Type", "application/json; charset=utf-8");
                exchange.sendResponseHeaders(200, bytes.length);
                try (OutputStream out = exchange.getResponseBody()) {
                    out.write(bytes);
                }
            } catch (JsonParseException e) {
                HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", e.getMessage());
            } catch (ModelRouteException e) {
                sendRoutingError(exchange, e);
            } catch (IllegalArgumentException e) {
                HttpSupport.sendError(exchange, 404, "MODEL_NOT_FOUND", e.getMessage());
            } catch (Exception e) {
                HttpSupport.sendError(exchange, 500, "INFERENCE_FAILED", e.getMessage());
            }
        };
    }

    private static byte[] sendProviderEmbeddings(Provider provider, JsonObject body) throws Exception {
        try (ProviderClient client = new ProviderClient()) {
            return client.embeddings(provider, body);
        }
    }

    /** Parses OpenAI-format embeddings {@code input} (string or array of strings). */
    private static List<String> embeddingsInputs(JsonObject request) {
        List<String> inputs = new ArrayList<>();
        JsonValue input = request.get("input");
        if (input instanceof JsonArray arr) {
            for (int i = 0; i < arr.size(); i++) {
                JsonValue value = arr.get(i);
                if (value == null) {
                    continue;
                }
                inputs.add(value instanceof ai.enr.core.json.JsonString s ? s.value() : Json.write(value, false));
            }
        } else if (input != null) {
            inputs.add(input instanceof ai.enr.core.json.JsonString s ? s.value() : Json.write(input, false));
        } else {
            inputs.add("");
        }
        return inputs;
    }

    private static JsonObject completionResponse(String model, JsonObject result) {
        JsonObject response = new JsonObject();
        response.put("id", "chatcmpl-" + UUID.randomUUID());
        response.put("object", "chat.completion");
        response.put("created", System.currentTimeMillis() / 1000);
        response.put("model", model);
        JsonArray choices = new JsonArray();
        JsonObject choice = new JsonObject();
        choice.put("index", 0);
        JsonObject message = new JsonObject();
        message.put("role", "assistant");
        message.put("content", result.getString("content", ""));
        JsonValue toolCalls = result.get("tool_calls");
        if (toolCalls != null) {
            message.put("tool_calls", toOpenAiToolCalls(toolCalls));
        }
        JsonValue reasoning = result.get("reasoning_content");
        if (reasoning != null) {
            message.put("reasoning_content", reasoning);
        }
        choice.put("message", message);
        choice.put("finish_reason", result.getString("finish_reason", "stop"));
        choices.add(choice);
        response.put("choices", choices);
        JsonObject usage = new JsonObject();
        usage.put("prompt_tokens", result.getInt("prompt_tokens", 0));
        usage.put("completion_tokens", result.getInt("completion_tokens", 0));
        usage.put("total_tokens", result.getInt("prompt_tokens", 0)
                + result.getInt("completion_tokens", 0));
        response.put("usage", usage);
        return response;
    }

    private static List<ChatMessage> messagesFrom(JsonObject request) {
        List<ChatMessage> messages = new ArrayList<>();
        JsonArray arr = request.getArray("messages");
        if (arr == null) {
            return messages;
        }
        for (int i = 0; i < arr.size(); i++) {
            JsonObject entry = arr.getObject(i);
            if (entry == null) {
                continue;
            }
            String content = entry.getString("content", "");
            if (content == null || content.isEmpty()) {
                JsonArray contentArr = entry.getArray("content");
                if (contentArr != null) {
                    StringBuilder text = new StringBuilder();
                    for (int j = 0; j < contentArr.size(); j++) {
                        JsonObject part = contentArr.getObject(j);
                        if (part != null && "text".equals(part.getString("type"))) {
                            text.append(part.getString("text", ""));
                        }
                    }
                    content = text.toString();
                }
            }
            JsonObject payload = null;
            JsonArray toolCalls = entry.getArray("tool_calls");
            String toolCallId = entry.getString("tool_call_id");
            if (toolCalls != null || (toolCallId != null && !toolCallId.isEmpty())) {
                payload = new JsonObject();
                if (toolCalls != null) {
                    payload.put("tool_calls", toolCalls);
                }
                if (toolCallId != null && !toolCallId.isEmpty()) {
                    payload.put("tool_call_id", toolCallId);
                }
            }
            JsonValue reasoning = entry.get("reasoning_content");
            if (reasoning != null) {
                if (payload == null) {
                    payload = new JsonObject();
                }
                payload.put("reasoning_content", reasoning);
            }
            messages.add(ChatMessage.withPayload(entry.getString("role", "user"), content, payload));
        }
        return messages;
    }

    /**
     * Serializes canonical tool calls into the OpenAI wire format (shared
     * converter from the provider layer; arguments as a compact JSON string).
     */
    private static JsonArray toOpenAiToolCalls(JsonValue toolCalls) {
        return ai.enr.manager.provider.ProviderClient.openAiWireToolCalls(toolCalls);
    }

    private static EnrManager.ChatOptions chatOptionsFrom(JsonObject request, boolean stream) {
        EnrManager.ChatOptions defaults = EnrManager.ChatOptions.defaults();
        Float temperature = request.has("temperature") ? request.getFloat("temperature", 0.7f) : null;
        Float topP = request.has("top_p") ? request.getFloat("top_p", 0.9f) : null;
        Integer topK = request.has("top_k") ? request.getInt("top_k", 40) : null;
        Integer maxTokens = request.has("max_tokens") ? request.getInt("max_tokens", 256) : null;
        if (maxTokens == null && request.has("max_completion_tokens")) {
            maxTokens = request.getInt("max_completion_tokens", 256);
        }
        Float repeatPenalty = request.has("repeat_penalty") ? request.getFloat("repeat_penalty", 1.1f) : null;
        Long seed = request.has("seed") ? request.getLong("seed", 0) : null;
        List<String> stop = new ArrayList<>();
        JsonArray stopArr = request.getArray("stop");
        if (stopArr != null) {
            for (int i = 0; i < stopArr.size(); i++) {
                stop.add(stopArr.getString(i));
            }
        }
        Integer numCtx = request.has("num_ctx") ? request.getInt("num_ctx", 0) : null;
        JsonObject nested = request.getObject("options");
        String providerMode = providerModeFrom(request, nested);
        return new EnrManager.ChatOptions(
                maxTokens == null ? defaults.maxTokens() : maxTokens,
                temperature, topP, topK, repeatPenalty, seed, stop, stream, request.getArray("tools"),
                numCtx, providerMode);
    }

    private static JsonObject routingExtra(JsonObject result) {
        JsonObject extra = new JsonObject();
        copyRoutingFields(result, extra);
        return extra;
    }

    private static void copyRoutingFields(JsonObject source, JsonObject target) {
        if (source == null || target == null) {
            return;
        }
        if (source.has("backend")) {
            target.put("backend", source.getString("backend", ""));
        }
        if (source.has("requested_model")) {
            target.put("requested_model", source.getString("requested_model", ""));
        }
        if (source.has("canonical_model")) {
            target.put("canonical_model", source.getString("canonical_model", ""));
        }
        if (source.has("routing_reason")) {
            target.put("routing_reason", source.getString("routing_reason", ""));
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
        JsonValue routing = source.get("routing");
        if (routing != null) {
            target.put("routing", routing);
        }
    }

    private static void sendRoutingError(HttpExchange exchange, ModelRouteException e) throws IOException {
        String code = switch (e.status()) {
            case 422 -> "NATIVE_CAPABILITY_ERROR";
            case 409 -> "AMBIGUOUS_MODEL";
            case 400 -> "INVALID_REQUEST";
            default -> "MODEL_NOT_FOUND";
        };
        JsonObject extra = new JsonObject();
        e.decision().applyTo(extra);
        extra.put("routing_error", e.getMessage());
        HttpSupport.sendError(exchange, e.status(), code, e.getMessage(), extra);
    }

    /** Client-facing status for a chat failure, honoring a propagated provider status. */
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
