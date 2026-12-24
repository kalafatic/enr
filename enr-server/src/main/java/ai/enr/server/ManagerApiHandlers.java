package ai.enr.server;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.core.json.JsonParseException;
import ai.enr.manager.EnrManager;
import ai.enr.manager.catalog.Catalogs;
import ai.enr.manager.download.ArtifactManifest;
import ai.enr.manager.download.ModelAcquisitionRequest;
import ai.enr.manager.download.ModelArtifactResolver;
import ai.enr.manager.download.ShardedModelDownloader;
import ai.enr.manager.provider.ChatMessage;
import ai.enr.manager.router.ModelRouteException;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;

import java.io.IOException;
import java.io.OutputStream;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Management REST API: model catalog (discover/pull/import/verify/remove),
 * providers (CRUD/test/models/health), downloads, unified chat, diagnostics,
 * logs and hardware. All endpoints delegate to EnrManager — the single source
 * of truth.
 */
final class ManagerApiHandlers {

    private ManagerApiHandlers() {
    }

    // ------------------------------------------------------------ catalog

    static HttpHandler catalogModels(EnrManager manager) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET allowed");
                return;
            }
            HttpSupport.sendJson(exchange, 200, manager.listModels());
        };
    }

    static HttpHandler catalogSearch(EnrManager manager) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET allowed");
                return;
            }
            String query = queryParam(exchange, "q", "");
            int limit = intQueryParam(exchange, "limit", 20);
            HttpSupport.sendJson(exchange, 200, manager.searchCatalog(query, limit));
        };
    }

    static HttpHandler catalogPull(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only POST allowed");
                return;
            }
            if (!authorize(exchange, manager)) {
                return;
            }
            JsonObject request = HttpSupport.parseBodyObject(exchange);
            String ref = request.getString("name", request.getString("ref", ""));
            if (ref.isBlank()) {
                HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", "Missing 'name' field");
                return;
            }
            try {
                String jobId = manager.pullModel(ref);
                JsonObject response = new JsonObject();
                response.put("download_id", jobId);
                response.put("name", ref);
                HttpSupport.sendJson(exchange, 202, response);
            } catch (ai.enr.manager.catalog.Catalogs.SelectionRequiredException selection) {
                // The repository holds several GGUFs and could not be resolved
                // unambiguously; return the variants so the UI can ask the user.
                JsonObject response = new JsonObject();
                response.put("requires_selection", true);
                response.put("model", selection.repo());
                JsonArray variants = new JsonArray();
                for (ai.enr.manager.catalog.Catalogs.GgufVariant v : selection.variants()) {
                    JsonObject item = new JsonObject();
                    item.put("quant", v.quant());
                    item.put("file", v.path());
                    item.put("size_bytes", v.sizeBytes());
                    variants.add(item);
                }
                response.put("variants", variants);
                HttpSupport.sendJson(exchange, 200, response);
            } catch (Exception e) {
                HttpSupport.sendError(exchange, 422, "PULL_FAILED", e.getMessage() == null
                        ? e.getClass().getSimpleName() : e.getMessage());
            }
        };
    }

    static HttpHandler catalogEnsure(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only POST allowed");
                return;
            }
            if (!authorize(exchange, manager)) {
                return;
            }
            JsonObject request = HttpSupport.parseBodyObject(exchange);
            String ref = request.getString("name", request.getString("ref", ""));
            if (ref.isBlank()) {
                HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", "Missing 'name' field");
                return;
            }
            try {
                HttpSupport.sendJson(exchange, 200, manager.ensureAvailable(ref));
            } catch (Exception e) {
                HttpSupport.sendError(exchange, 422, "ENSURE_FAILED", e.getMessage() == null
                        ? e.getClass().getSimpleName() : e.getMessage());
            }
        };
    }

    static HttpHandler catalogCopy(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only POST allowed");
                return;
            }
            if (!authorize(exchange, manager)) {
                return;
            }
            JsonObject request = HttpSupport.parseBodyObject(exchange);
            String source = request.getString("source", "");
            String destination = request.getString("destination", "");
            if (source.isBlank()) {
                HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", "Missing 'source' field");
                return;
            }
            if (destination.isBlank()) {
                HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", "Missing 'destination' field");
                return;
            }
            try {
                manager.copyModel(source, destination);
                JsonObject response = new JsonObject();
                response.put("source", source);
                response.put("destination", destination);
                HttpSupport.sendJson(exchange, 200, response);
            } catch (IllegalArgumentException e) {
                HttpSupport.sendError(exchange, 404, "MODEL_NOT_FOUND", e.getMessage());
            } catch (IllegalStateException e) {
                HttpSupport.sendError(exchange, 409, "MODEL_EXISTS", e.getMessage());
            } catch (Exception e) {
                HttpSupport.sendError(exchange, 500, "COPY_FAILED", e.getMessage());
            }
        };
    }

    static HttpHandler catalogImport(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only POST allowed");
                return;
            }
            if (!authorize(exchange, manager)) {
                return;
            }
            JsonObject request = HttpSupport.parseBodyObject(exchange);
            String path = request.getString("path", "");
            if (path.isBlank()) {
                HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", "Missing 'path' field");
                return;
            }
            try {
                JsonObject model = manager.importModel(Path.of(path), request.getString("id"));
                JsonObject response = new JsonObject();
                response.put("model", model);
                HttpSupport.sendJson(exchange, 200, response);
            } catch (Exception e) {
                HttpSupport.sendError(exchange, 422, "IMPORT_FAILED", e.getMessage());
            }
        };
    }

    static HttpHandler catalogVerify(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only POST allowed");
                return;
            }
            if (!authorize(exchange, manager)) {
                return;
            }
            JsonObject request = HttpSupport.parseBodyObject(exchange);
            String id = request.getString("id", "");
            try {
                JsonObject response = manager.verifyModel(id);
                HttpSupport.sendJson(exchange, response.getBoolean("verified", false) ? 200 : 409, response);
            } catch (IllegalArgumentException e) {
                HttpSupport.sendError(exchange, 404, "MODEL_NOT_FOUND", e.getMessage());
            }
        };
    }

    /** POST /api/v1/catalog/export: makes an installed model available to Ollama. */
    static HttpHandler catalogExport(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only POST allowed");
                return;
            }
            if (!authorize(exchange, manager)) {
                return;
            }
            JsonObject request = HttpSupport.parseBodyObject(exchange);
            String id = request.getString("id", "");
            if (id.isBlank()) {
                HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", "Missing 'id' field");
                return;
            }
            try {
                HttpSupport.sendJson(exchange, 200, manager.exportToOllama(id));
            } catch (IllegalArgumentException e) {
                HttpSupport.sendError(exchange, 404, "MODEL_NOT_FOUND", e.getMessage());
            } catch (IllegalStateException e) {
                HttpSupport.sendError(exchange, 409, "OLLAMA_UNAVAILABLE", e.getMessage());
            } catch (Exception e) {
                HttpSupport.sendError(exchange, 502, "EXPORT_FAILED", e.getMessage() == null
                        ? e.getClass().getSimpleName() : e.getMessage());
            }
        };
    }

    /** Routes /api/v1/catalog/models/{id}: GET details, DELETE remove. */
    private static boolean queryFlag(com.sun.net.httpserver.HttpExchange exchange, String key) {
        String query = exchange.getRequestURI().getQuery();
        if (query == null || query.isBlank()) {
            return false;
        }
        for (String kv : query.split("&")) {
            String[] parts = kv.split("=", 2);
            if (parts.length == 2 && parts[0].equalsIgnoreCase(key)) {
                String value = java.net.URLDecoder.decode(parts[1],
                        java.nio.charset.StandardCharsets.UTF_8);
                return "true".equalsIgnoreCase(value) || "1".equals(value);
            }
        }
        return false;
    }

    static HttpHandler catalogModelRoute(EnrManager manager) {
        return exchange -> {
            String id = pathId(exchange, "/api/v1/catalog/models/");
            switch (exchange.getRequestMethod().toUpperCase()) {
                case "GET" -> HttpSupport.sendJson(exchange, 200, manager.modelDetails(id));
                case "DELETE" -> {
                    if (!authorize(exchange, manager)) {
                        return;
                    }
                    try {
                        boolean force = queryFlag(exchange, "force");
                        HttpSupport.sendJson(exchange, 200, manager.removeModel(id, force));
                    } catch (IllegalArgumentException e) {
                        HttpSupport.sendError(exchange, 404, "MODEL_NOT_FOUND", e.getMessage());
                    } catch (IllegalStateException e) {
                        HttpSupport.sendError(exchange, 409, "REMOVE_REFUSED", e.getMessage());
                    } catch (Exception e) {
                        HttpSupport.sendError(exchange, 500, "REMOVE_FAILED", e.getMessage());
                    }
                }
                default -> HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "GET or DELETE");
            }
        };
    }

    // ------------------------------------------------------------ model lifecycle

    static HttpHandler modelStart(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only POST allowed");
                return;
            }
            if (!authorize(exchange, manager)) {
                return;
            }
            JsonObject request = HttpSupport.parseBodyObject(exchange);
            String id = request.getString("id", "");
            try {
                JsonObject model = manager.startModel(id, request.getString("backend"));
                JsonObject response = new JsonObject();
                response.put("model", model);
                HttpSupport.sendJson(exchange, 200, response);
            } catch (IllegalArgumentException e) {
                HttpSupport.sendError(exchange, 404, "MODEL_NOT_FOUND", e.getMessage());
            } catch (Exception e) {
                HttpSupport.sendError(exchange, 422, "START_FAILED", e.getMessage());
            }
        };
    }

    static HttpHandler modelStop(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only POST allowed");
                return;
            }
            if (!authorize(exchange, manager)) {
                return;
            }
            JsonObject request = HttpSupport.parseBodyObject(exchange);
            String id = request.getString("id", "");
            boolean force = request.getBoolean("force", false);
            try {
                manager.stopModel(id, force);
                JsonObject response = new JsonObject();
                response.put("stopped", id);
                HttpSupport.sendJson(exchange, 200, response);
            } catch (IllegalArgumentException e) {
                HttpSupport.sendError(exchange, 404, "MODEL_NOT_FOUND", e.getMessage());
            } catch (IllegalStateException e) {
                HttpSupport.sendError(exchange, 409, "MODEL_IN_USE", e.getMessage());
            }
        };
    }

    static HttpHandler bulkModels(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only POST allowed");
                return;
            }
            if (!authorize(exchange, manager)) {
                return;
            }
            JsonObject request = HttpSupport.parseBodyObject(exchange);
            String operation = request.getString("operation", "");
            boolean force = request.getBoolean("force", false);
            List<String> ids = new ArrayList<>();
            if (request.has("models")) {
                JsonArray arr = request.getArray("models");
                for (int i = 0; i < arr.size(); i++) {
                    String v = arr.getString(i);
                    if (v != null && !v.isBlank()) {
                        ids.add(v);
                    }
                }
            }
            if (operation.isBlank()) {
                HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", "Missing 'operation' field");
                return;
            }
            if (ids.isEmpty()) {
                HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", "Missing 'models' array");
                return;
            }
            JsonObject result = manager.bulkManageModels(operation, ids, force);
            int failures = result.getInt("failed", 0);
            HttpSupport.sendJson(exchange, failures == 0 ? 200 : 207, result);
        };
    }

    // ------------------------------------------------------------ hugging face (sharded GGUF)

    static HttpHandler hfDiscover(EnrManager manager) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET allowed");
                return;
            }
            String repo = queryParam(exchange, "repo", "");
            if (repo.isBlank()) {
                HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", "Missing 'repo' query parameter");
                return;
            }
            try {
                JsonObject root = new JsonObject();
                root.put("repo", repo);
                JsonArray sets = new JsonArray();
                for (Catalogs.GgufShardSet set : manager.discoverHuggingFaceShards(repo)) {
                    JsonObject o = new JsonObject();
                    o.put("quant", set.quant());
                    o.put("shard_count", set.shardCount());
                    o.put("total_bytes", set.totalBytes());
                    JsonArray shards = new JsonArray();
                    for (Catalogs.GgufVariant v : set.shards()) {
                        JsonObject s = new JsonObject();
                        s.put("path", v.path());
                        s.put("size_bytes", v.sizeBytes());
                        shards.add(s);
                    }
                    o.put("shards", shards);
                    sets.add(o);
                }
                root.put("quantizations", sets);
                HttpSupport.sendJson(exchange, 200, root);
            } catch (Exception e) {
                HttpSupport.sendError(exchange, 502, "HF_DISCOVERY_FAILED",
                        e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage());
            }
        };
    }

    static HttpHandler hfDownload(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only POST allowed");
                return;
            }
            if (!authorize(exchange, manager)) {
                return;
            }
            JsonObject request = HttpSupport.parseBodyObject(exchange);
            String repo = request.getString("repo", "");
            String quant = request.getString("quant", "");
            String id = request.getString("id", "");
            if (repo.isBlank() || quant.isBlank()) {
                HttpSupport.sendError(exchange, 400, "INVALID_REQUEST",
                        "Missing 'repo' or 'quant' field");
                return;
            }
            try {
                String jobId = manager.pullShardedModel(repo, quant, id);
                JsonObject response = new JsonObject();
                response.put("job_id", jobId);
                HttpSupport.sendJson(exchange, 202, response);
            } catch (Exception e) {
                HttpSupport.sendError(exchange, 422, "HF_DOWNLOAD_FAILED",
                        e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage());
            }
        };
    }

    static HttpHandler hfDownloads(EnrManager manager) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET allowed");
                return;
            }
            JsonArray arr = new JsonArray();
            for (ShardedModelDownloader.Snapshot s : manager.shardedDownloads().list()) {
                JsonObject o = new JsonObject();
                o.put("job_id", s.jobId());
                o.put("repo", s.repo());
                o.put("quant", s.quant());
                o.put("status", s.status());
                o.put("shard_count", s.shards().size());
                o.put("completed_shards", s.completedShards());
                o.put("total_bytes", s.totalBytes());
                o.put("downloaded_bytes", s.downloadedBytes());
                o.put("registered_id", s.registeredId() == null ? "" : s.registeredId());
                arr.add(o);
            }
            JsonObject root = new JsonObject();
            root.put("downloads", arr);
            HttpSupport.sendJson(exchange, 200, root);
        };
    }

    static HttpHandler hfDownloadRoute(EnrManager manager) {
        return exchange -> {
            String id = pathId(exchange, "/api/v1/hf/downloads/");
            if (id == null || id.isBlank()) {
                HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", "Missing download id");
                return;
            }
            if ("DELETE".equalsIgnoreCase(exchange.getRequestMethod())) {
                boolean cancelled = manager.shardedDownloads().cancel(id);
                JsonObject body = new JsonObject();
                body.put("cancelled", cancelled);
                HttpSupport.sendJson(exchange, cancelled ? 200 : 404, body);
                return;
            }
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET or DELETE allowed");
                return;
            }
            JsonObject json = manager.shardedDownloads().toJson(id);
            if (json == null) {
                HttpSupport.sendError(exchange, 404, "NOT_FOUND", "Download not found: " + id);
                return;
            }
            HttpSupport.sendJson(exchange, 200, json);
        };
    }

    // ------------------------------------------------------------ downloads

    static HttpHandler downloads(EnrManager manager) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET allowed");
                return;
            }
            HttpSupport.sendJson(exchange, 200, manager.downloads().toJson());
        };
    }

    static HttpHandler downloadCancel(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only POST allowed");
                return;
            }
            if (!authorize(exchange, manager)) {
                return;
            }
            JsonObject request = HttpSupport.parseBodyObject(exchange);
            String id = request.getString("id", "");
            boolean cancelled = manager.downloads().cancel(id);
            JsonObject response = new JsonObject();
            response.put("id", id);
            response.put("cancelled", cancelled);
            HttpSupport.sendJson(exchange, cancelled ? 200 : 404, response);
        };
    }

    // ------------------------------------------------------------ providers

    static HttpHandler providers(EnrManager manager) {
        return exchange -> {
            if (!authorize(exchange, manager)) {
                return;
            }
            switch (exchange.getRequestMethod().toUpperCase()) {
                case "GET" -> HttpSupport.sendJson(exchange, 200, manager.providers().toJson());
                case "POST" -> {
                    JsonObject request = HttpSupport.parseBodyObject(exchange);
                    String id = request.getString("id", "");
                    String type = request.getString("type", "");
                    try {
                        JsonObject provider = manager.addProvider(id, type,
                                request.getString("name"),
                                request.getString("base_url"),
                                request.getString("api_key"),
                                request.getBoolean("enabled", true));
                        HttpSupport.sendJson(exchange, 200, provider);
                    } catch (IllegalArgumentException e) {
                        HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", e.getMessage());
                    }
                }
                default -> HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "GET or POST");
            }
        };
    }

    /** Routes /api/v1/providers/{id}[/action]. */
    static HttpHandler providerRoute(EnrManager manager) {
        return exchange -> {
            if (!authorize(exchange, manager)) {
                return;
            }
            String path = exchange.getRequestURI().getPath();
            String id = pathId(exchange, "/api/v1/providers/");
            int actionIdx = id.indexOf('/');
            String action = "";
            if (actionIdx >= 0) {
                action = id.substring(actionIdx + 1);
                id = id.substring(0, actionIdx);
            }
            id = URLDecoder.decode(id, StandardCharsets.UTF_8);
            switch (action) {
                case "test" -> {
                    try {
                        HttpSupport.sendJson(exchange, 200, manager.testProvider(id));
                    } catch (IllegalArgumentException e) {
                        HttpSupport.sendError(exchange, 404, "PROVIDER_NOT_FOUND", e.getMessage());
                    }
                }
                case "models" -> {
                    try {
                        HttpSupport.sendJson(exchange, 200, manager.providerModels(id));
                    } catch (IllegalArgumentException e) {
                        HttpSupport.sendError(exchange, 404, "PROVIDER_NOT_FOUND", e.getMessage());
                    }
                }
                case "health" -> {
                    try {
                        HttpSupport.sendJson(exchange, 200, manager.providerHealth(id));
                    } catch (IllegalArgumentException e) {
                        HttpSupport.sendError(exchange, 404, "PROVIDER_NOT_FOUND", e.getMessage());
                    }
                }
                default -> {
                    switch (exchange.getRequestMethod().toUpperCase()) {
                        case "PUT" -> {
                            JsonObject request = HttpSupport.parseBodyObject(exchange);
                            try {
                                JsonObject provider = manager.updateProvider(id,
                                        request.getString("name"),
                                        request.getString("base_url"),
                                        request.getString("api_key"),
                                        request.has("enabled") ? request.getBoolean("enabled", true) : null);
                                HttpSupport.sendJson(exchange, 200, provider);
                            } catch (IllegalArgumentException e) {
                                HttpSupport.sendError(exchange, 404, "PROVIDER_NOT_FOUND", e.getMessage());
                            }
                        }
                        case "DELETE" -> {
                            try {
                                HttpSupport.sendJson(exchange, 200, manager.deleteProvider(id));
                            } catch (IllegalArgumentException e) {
                                HttpSupport.sendError(exchange, 404, "PROVIDER_NOT_FOUND", e.getMessage());
                            }
                        }
                        default -> HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED",
                                "PUT, DELETE, or /test /models /health");
                    }
                }
            }
        };
    }

    // ------------------------------------------------------------ chat

    static HttpHandler chat(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only POST allowed");
                return;
            }
            try {
                JsonObject request = HttpSupport.parseBodyObject(exchange);
                String model = request.getString("model", "");
                List<ChatMessage> messages = messagesFrom(request);
                boolean stream = request.getBoolean("stream", false);
                if (model.isBlank()) {
                    HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", "Missing 'model' field");
                    return;
                }
                EnrManager.ChatOptions options = optionsFrom(request, stream);
                manager.validateTools(model, options);
                if (!stream) {
                    JsonObject response = manager.chat(model, messages, options);
                    HttpSupport.sendJson(exchange, response.has("error")
                            ? (response.has("error_status") ? response.getInt("error_status", 502) : 502)
                            : 200, response);
                    return;
                }
                exchange.getResponseHeaders().set("Content-Type", "text/event-stream; charset=utf-8");
                exchange.getResponseHeaders().set("Cache-Control", "no-cache");
                exchange.sendResponseHeaders(200, 0);
                try (OutputStream out = exchange.getResponseBody()) {
                    manager.chatStream(model, messages, options, chunk -> {
                        try {
                            HttpSupport.sendSseEvent(out, "chunk", chunk);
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

    private static void sendRoutingError(com.sun.net.httpserver.HttpExchange exchange,
                                         ModelRouteException e) throws IOException {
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

    /** GET /api/v1/routing: recent structured routing decisions (observability). */
    static HttpHandler routing(EnrManager manager) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET allowed");
                return;
            }
            JsonObject root = new JsonObject();
            JsonObject diagnostics = manager.diagnostics();
            root.put("routing", diagnostics.getArray("routing"));
            root.put("routing_counts", diagnostics.getObject("routing_counts"));
            HttpSupport.sendJson(exchange, 200, root);
        };
    }

    // ------------------------------------------------------------ diagnostics

    static HttpHandler diagnostics(EnrManager manager) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET allowed");
                return;
            }
            if (!authorize(exchange, manager)) {
                return;
            }
            HttpSupport.sendJson(exchange, 200, manager.diagnostics());
        };
    }

    /** GET /api/v1/backends: backend discovery, availability and failover state. */
    static HttpHandler backends(EnrManager manager) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET allowed");
                return;
            }
            HttpSupport.sendJson(exchange, 200, manager.backendManager().status());
        };
    }

    /** GET /api/v1/models/unified: native + Ollama model catalog with availability. */
    static HttpHandler unifiedModels(EnrManager manager) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET allowed");
                return;
            }
            HttpSupport.sendJson(exchange, 200, manager.unifiedModels());
        };
    }

    static HttpHandler dashboard(EnrManager manager) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET allowed");
                return;
            }
            HttpSupport.sendJson(exchange, 200, manager.dashboard());
        };
    }

    static HttpHandler logs(EnrManager manager) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET allowed");
                return;
            }
            if (!authorize(exchange, manager)) {
                return;
            }
            String source = queryParam(exchange, "source", "all");
            int tail = intQueryParam(exchange, "tail", 200);
            HttpSupport.sendJson(exchange, 200, manager.logs(source, tail));
        };
    }

    static HttpHandler hardware(EnrManager manager) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET allowed");
                return;
            }
            HttpSupport.sendJson(exchange, 200, manager.diagnostics().getObject("hardware"));
        };
    }

    // ------------------------------------------------------------ model management

    /** GET /api/v1/models/providers: registered model providers with capabilities. */
    static HttpHandler modelProviders(EnrManager manager) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET allowed");
                return;
            }
            HttpSupport.sendJson(exchange, 200, manager.modelManagement().providersToJson());
        };
    }

    /** POST /api/v1/models/discover: source-independent discovery preview (no download). */
    static HttpHandler modelDiscover(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only POST allowed");
                return;
            }
            if (!authorize(exchange, manager)) {
                return;
            }
            try {
                JsonObject request = HttpSupport.parseBodyObject(exchange);
                HttpSupport.sendJson(exchange, 200, manager.discoverAcquisition(request));
            } catch (ModelArtifactResolver.UnsupportedFormatException e) {
                HttpSupport.sendError(exchange, 400, "UNSUPPORTED_FORMAT", e.getMessage());
            } catch (IllegalArgumentException e) {
                HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", e.getMessage());
            } catch (java.io.IOException e) {
                HttpSupport.sendError(exchange, 422, "DISCOVERY_FAILED",
                        e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage());
            }
        };
    }

    /** POST /api/v1/models/download: validate/confirm and start one logical acquisition. */
    static HttpHandler modelDownload(EnrManager manager) {
        return exchange -> {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only POST allowed");
                return;
            }
            if (!authorize(exchange, manager)) {
                return;
            }
            try {
                JsonObject request = HttpSupport.parseBodyObject(exchange);
                JsonObject response = manager.startAcquisition(request);
                HttpSupport.sendJson(exchange, 202, response);
            } catch (ModelArtifactResolver.VariantSelectionException e) {
                JsonObject extra = new JsonObject();
                extra.put("requires_selection", true);
                JsonArray variants = new JsonArray();
                for (ArtifactManifest m : e.variants()) {
                    variants.add(ModelArtifactResolver.previewJson(m));
                }
                extra.put("variants", variants);
                HttpSupport.sendError(exchange, 409, "SELECTION_REQUIRED", e.getMessage(), extra);
            } catch (ModelArtifactResolver.UnsupportedFormatException e) {
                HttpSupport.sendError(exchange, 400, "UNSUPPORTED_FORMAT", e.getMessage());
            } catch (IllegalArgumentException e) {
                HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", e.getMessage());
            } catch (IllegalStateException e) {
                HttpSupport.sendError(exchange, 409, "MODEL_EXISTS", e.getMessage());
            } catch (java.io.IOException e) {
                HttpSupport.sendError(exchange, 422, "DOWNLOAD_FAILED",
                        e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage());
            }
        };
    }

    /**
     * Routes /api/v1/models/providers/{provider}[/action]:
     * GET available|installed, POST pull, DELETE {modelId}.
     */
    static HttpHandler modelProviderRoute(EnrManager manager) {
        return exchange -> {
            String rest = pathId(exchange, "/api/v1/models/providers/");
            int slash = rest.indexOf('/');
            String providerId = URLDecoder.decode(
                    slash >= 0 ? rest.substring(0, slash) : rest, StandardCharsets.UTF_8);
            String action = slash >= 0 ? rest.substring(slash + 1) : "";
            var models = manager.modelManagement();
            switch (exchange.getRequestMethod().toUpperCase()) {
                case "GET" -> {
                    switch (action) {
                        case "available" -> {
                            try {
                                HttpSupport.sendJson(exchange, 200, models.modelsToJson(providerId));
                            } catch (IllegalArgumentException e) {
                                HttpSupport.sendError(exchange, 404, "PROVIDER_NOT_FOUND", e.getMessage());
                            }
                        }
                        case "installed" -> {
                            try {
                                HttpSupport.sendJson(exchange, 200, models.installedToJson(providerId));
                            } catch (IllegalArgumentException e) {
                                HttpSupport.sendError(exchange, 404, "PROVIDER_NOT_FOUND", e.getMessage());
                            }
                        }
                        default -> HttpSupport.sendError(exchange, 404, "NOT_FOUND",
                                "Unknown model provider action: " + action);
                    }
                }
                case "POST" -> {
                    if (!"pull".equals(action)) {
                        HttpSupport.sendError(exchange, 404, "NOT_FOUND",
                                "Unknown model provider action: " + action);
                        return;
                    }
                    if (!authorize(exchange, manager)) {
                        return;
                    }
                    JsonObject request = HttpSupport.parseBodyObject(exchange);
                    String model = request.getString("model", request.getString("uri", ""));
                    if (model.isBlank()) {
                        HttpSupport.sendError(exchange, 400, "INVALID_REQUEST",
                                "Missing 'model' or 'uri' field");
                        return;
                    }
                    if ("ollama".equals(providerId)
                            && (model.regionMatches(true, 0, "hf:", 0, 3)
                                || model.contains("huggingface")
                                || (model.contains("/") && !model.startsWith("library/")))) {
                        HttpSupport.sendError(exchange, 400, "INVALID_REQUEST",
                                "Hugging Face repositories are not sent to Ollama's pull endpoint; "
                                        + "select the ENR Native (enr) provider or targetProvider='enr'");
                        return;
                    }
                    if ("enr".equals(providerId)) {
                        if (!request.has("uri")) {
                            request.put("uri", model);
                        }
                        try {
                            JsonObject res = manager.startAcquisition(request);
                            HttpSupport.sendJson(exchange, 202, res);
                        } catch (ModelArtifactResolver.VariantSelectionException e) {
                            JsonObject extra = new JsonObject();
                            extra.put("requires_selection", true);
                            JsonArray variants = new JsonArray();
                            for (ArtifactManifest m : e.variants()) {
                                variants.add(ModelArtifactResolver.previewJson(m));
                            }
                            extra.put("variants", variants);
                            HttpSupport.sendError(exchange, 409, "SELECTION_REQUIRED", e.getMessage(), extra);
                        } catch (ModelArtifactResolver.UnsupportedFormatException e) {
                            HttpSupport.sendError(exchange, 400, "UNSUPPORTED_FORMAT", e.getMessage());
                        } catch (IllegalArgumentException e) {
                            HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", e.getMessage());
                        } catch (IllegalStateException e) {
                            HttpSupport.sendError(exchange, 409, "MODEL_EXISTS", e.getMessage());
                        } catch (java.io.IOException e) {
                            HttpSupport.sendError(exchange, 422, "DOWNLOAD_FAILED",
                                    e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage());
                        }
                        return;
                    }
                    try {
                        HttpSupport.sendJson(exchange, 202, models.pullModel(providerId, model).toJson());
                    } catch (IllegalArgumentException e) {
                        HttpSupport.sendError(exchange, 404, "PROVIDER_NOT_FOUND", e.getMessage());
                    } catch (IllegalStateException e) {
                        HttpSupport.sendError(exchange, 409, "PULL_UNSUPPORTED", e.getMessage());
                    }
                }
                case "DELETE" -> {
                    if (!authorize(exchange, manager)) {
                        return;
                    }
                    if (action.isBlank()) {
                        HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", "Missing model identifier");
                        return;
                    }
                    String modelId = URLDecoder.decode(action, StandardCharsets.UTF_8);
                    try {
                        models.removeModel(providerId, modelId);
                        JsonObject response = new JsonObject();
                        response.put("provider", providerId);
                        response.put("model", modelId);
                        response.put("removed", true);
                        HttpSupport.sendJson(exchange, 200, response);
                    } catch (IllegalArgumentException e) {
                        HttpSupport.sendError(exchange,
                                e.getMessage() != null && e.getMessage().contains("not installed")
                                        ? 404 : 400,
                                "REMOVE_FAILED", e.getMessage());
                    } catch (IllegalStateException e) {
                        HttpSupport.sendError(exchange, 409, "REMOVE_UNSUPPORTED", e.getMessage());
                    }
                }
                default -> HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "GET, POST or DELETE");
            }
        };
    }

    /** GET /api/v1/models/downloads: all model download jobs (newest first). */
    static HttpHandler modelDownloads(EnrManager manager) {
        return exchange -> {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET allowed");
                return;
            }
            HttpSupport.sendJson(exchange, 200, manager.modelManagement().downloadsToJson());
        };
    }

    /**
     * Routes /api/v1/models/downloads/{jobId}[/action]:
     * GET status, POST cancel|retry|remove, DELETE cancel.
     */
    static HttpHandler modelDownloadRoute(EnrManager manager) {
        return exchange -> {
            String rest = URLDecoder.decode(pathId(exchange, "/api/v1/models/downloads/"),
                    StandardCharsets.UTF_8);
            String jobId = rest;
            String action = "";
            int slash = rest.lastIndexOf('/');
            if (slash > 0) {
                String candidate = rest.substring(slash + 1);
                if (candidate.equals("cancel") || candidate.equals("retry")
                        || candidate.equals("remove")) {
                    jobId = rest.substring(0, slash);
                    action = candidate;
                }
            }
            var models = manager.modelManagement();
            switch (exchange.getRequestMethod().toUpperCase()) {
                case "GET" -> {
                    if (!action.isBlank()) {
                        HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED",
                                "GET is only supported on the download job itself");
                        return;
                    }
                    var status = models.getDownloadStatus(jobId);
                    if (status.isEmpty()) {
                        HttpSupport.sendError(exchange, 404, "DOWNLOAD_NOT_FOUND",
                                "Unknown download job: " + jobId);
                        return;
                    }
                    HttpSupport.sendJson(exchange, 200, status.get().toJson());
                }
                case "POST" -> {
                    if (!authorize(exchange, manager)) {
                        return;
                    }
                    switch (action) {
                        case "retry" -> {
                            try {
                                var job = models.retryDownload(jobId);
                                JsonObject response = job.toJson();
                                response.put("retried_from", jobId);
                                HttpSupport.sendJson(exchange, 202, response);
                            } catch (IllegalArgumentException e) {
                                HttpSupport.sendError(exchange, 404, "DOWNLOAD_NOT_FOUND",
                                        e.getMessage());
                            } catch (IllegalStateException e) {
                                HttpSupport.sendError(exchange, 409, "RETRY_NOT_ALLOWED",
                                        e.getMessage());
                            } catch (RuntimeException e) {
                                HttpSupport.sendError(exchange, 422, "RETRY_FAILED",
                                        e.getMessage() == null ? e.getClass().getSimpleName()
                                                : e.getMessage());
                            }
                        }
                        case "remove" -> {
                            try {
                                HttpSupport.sendJson(exchange, 200, models.removeDownload(jobId));
                            } catch (IllegalArgumentException e) {
                                HttpSupport.sendError(exchange, 404, "DOWNLOAD_NOT_FOUND",
                                        e.getMessage());
                            } catch (IllegalStateException e) {
                                HttpSupport.sendError(exchange, 409, "DOWNLOAD_ACTIVE",
                                        e.getMessage());
                            }
                        }
                        case "cancel", "" -> {
                            boolean cancelled = models.cancelDownload(jobId);
                            JsonObject response = new JsonObject();
                            response.put("job_id", jobId);
                            response.put("cancelled", cancelled);
                            HttpSupport.sendJson(exchange, cancelled ? 200 : 404, response);
                        }
                        default -> HttpSupport.sendError(exchange, 404, "NOT_FOUND",
                                "Unknown download action: " + action);
                    }
                }
                case "DELETE" -> {
                    if (!authorize(exchange, manager)) {
                        return;
                    }
                    if ("remove".equals(action)) {
                        try {
                            HttpSupport.sendJson(exchange, 200, models.removeDownload(jobId));
                        } catch (IllegalArgumentException e) {
                            HttpSupport.sendError(exchange, 404, "DOWNLOAD_NOT_FOUND",
                                    e.getMessage());
                        } catch (IllegalStateException e) {
                            HttpSupport.sendError(exchange, 409, "DOWNLOAD_ACTIVE",
                                    e.getMessage());
                        }
                        return;
                    }
                    if (!action.isBlank()) {
                        HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED",
                                "Use POST for this download action");
                        return;
                    }
                    boolean cancelled = models.cancelDownload(jobId);
                    JsonObject response = new JsonObject();
                    response.put("job_id", jobId);
                    response.put("cancelled", cancelled);
                    HttpSupport.sendJson(exchange, cancelled ? 200 : 404, response);
                }
                default -> HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED",
                        "GET, POST or DELETE");
            }
        };
    }

    // ------------------------------------------------------------ shared

    private static boolean authorize(HttpExchange exchange, EnrManager manager) throws IOException {
        if (!HttpSupport.authorized(exchange, manager.config().authToken())) {
            HttpSupport.sendUnauthorized(exchange);
            return false;
        }
        return true;
    }

    private static List<ChatMessage> messagesFrom(JsonObject request) {
        List<ChatMessage> messages = new ArrayList<>();
        var arr = request.getArray("messages");
        if (arr == null) {
            return messages;
        }
        for (int i = 0; i < arr.size(); i++) {
            JsonObject entry = arr.getObject(i);
            if (entry == null) {
                continue;
            }
            messages.add(ChatMessage.of(entry.getString("role", "user"),
                    entry.getString("content", "")));
        }
        return messages;
    }

    private static EnrManager.ChatOptions optionsFrom(JsonObject request, boolean stream) {
        var defaults = EnrManager.ChatOptions.defaults();
        Float temperature = request.has("temperature") ? request.getFloat("temperature", 0.7f) : null;
        Float topP = request.has("top_p") ? request.getFloat("top_p", 0.9f) : null;
        Integer topK = request.has("top_k") ? request.getInt("top_k", 40) : null;
        Integer maxTokens = request.has("max_tokens") ? request.getInt("max_tokens", 256) : null;
        Float repeatPenalty = request.has("repeat_penalty") ? request.getFloat("repeat_penalty", 1.1f) : null;
        Long seed = request.has("seed") ? request.getLong("seed", 0) : null;
        List<String> stop = new ArrayList<>();
        var stopArr = request.getArray("stop");
        if (stopArr != null) {
            for (int i = 0; i < stopArr.size(); i++) {
                stop.add(stopArr.getString(i));
            }
        }
        Integer numCtx = request.has("num_ctx") ? request.getInt("num_ctx", 0) : null;
        JsonObject nested = request.getObject("options");
        if (numCtx == null && nested != null && nested.has("num_ctx")) {
            numCtx = nested.getInt("num_ctx", 0);
        }
        String providerMode = providerModeFrom(request, nested);
        return new EnrManager.ChatOptions(
                maxTokens == null ? defaults.maxTokens() : maxTokens,
                temperature, topP, topK, repeatPenalty, seed, stop, stream, request.getArray("tools"),
                numCtx, providerMode);
    }

    private static String queryParam(HttpExchange exchange, String name, String defaultValue) {
        String query = exchange.getRequestURI().getQuery();
        if (query == null) {
            return defaultValue;
        }
        for (String pair : query.split("&")) {
            int eq = pair.indexOf('=');
            if (eq < 0) {
                continue;
            }
            String key = URLDecoder.decode(pair.substring(0, eq), StandardCharsets.UTF_8);
            if (name.equals(key)) {
                return URLDecoder.decode(pair.substring(eq + 1), StandardCharsets.UTF_8);
            }
        }
        return defaultValue;
    }

    private static int intQueryParam(HttpExchange exchange, String name, int defaultValue) {
        try {
            return Integer.parseInt(queryParam(exchange, name, String.valueOf(defaultValue)));
        } catch (NumberFormatException e) {
            return defaultValue;
        }
    }

    private static String pathId(HttpExchange exchange, String prefix) {
        String path = exchange.getRequestURI().getPath();
        return path.length() > prefix.length() ? path.substring(prefix.length()) : "";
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
