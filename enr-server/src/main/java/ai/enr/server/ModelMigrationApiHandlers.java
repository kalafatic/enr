package ai.enr.server;

import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.EnrManager;
import ai.enr.manager.migration.ModelMigrationCoordinator;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;

import java.io.IOException;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;

/**
 * REST surface for adopting locally installed Ollama models into ENR:
 * discovery, migration start, journal inspection and restart recovery.
 */
final class ModelMigrationApiHandlers {

    private static final String BASE = "/api/v1/models/ollama";

    private ModelMigrationApiHandlers() {
    }

    static HttpHandler route(EnrManager manager) {
        return exchange -> {
            String path = exchange.getRequestURI().getPath();
            String method = exchange.getRequestMethod().toUpperCase(java.util.Locale.ROOT);
            ModelMigrationCoordinator coordinator = manager.migrations();
            if (coordinator == null) {
                HttpSupport.sendError(exchange, 503, "UNAVAILABLE",
                        "Ollama model migration service is unavailable");
                return;
            }
            String rest = path.length() > BASE.length() ? path.substring(BASE.length()) : "";
            if (rest.endsWith("/") && rest.length() > 1) {
                rest = rest.substring(0, rest.length() - 1);
            }
            try {
                if (rest.isEmpty() || "/".equals(rest)) {
                    requireGet(method);
                    HttpSupport.sendJson(exchange, 200, coordinator.discover());
                    return;
                }
                if ("/import".equals(rest)) {
                    requirePost(method);
                    if (!authorize(exchange, manager)) {
                        return;
                    }
                    JsonObject body = HttpSupport.parseBodyObject(exchange);
                    String model = body.getString("model", body.getString("name", ""));
                    String mode = body.getString("mode", "");
                    JsonObject started = coordinator.startMigration(model, mode);
                    HttpSupport.sendJson(exchange, 202, started);
                    return;
                }
                if ("/migrations".equals(rest)) {
                    requireGet(method);
                    JsonObject out = new JsonObject();
                    JsonArray arr = new JsonArray();
                    for (JsonObject entry : coordinator.listMigrations()) {
                        arr.add(entry);
                    }
                    out.put("migrations", arr);
                    HttpSupport.sendJson(exchange, 200, out);
                    return;
                }
                if ("/migrations/recover".equals(rest)) {
                    requirePost(method);
                    if (!authorize(exchange, manager)) {
                        return;
                    }
                    JsonObject out = new JsonObject();
                    JsonArray arr = new JsonArray();
                    for (JsonObject entry : coordinator.recoverPending()) {
                        arr.add(entry);
                    }
                    out.put("migrations", arr);
                    HttpSupport.sendJson(exchange, 202, out);
                    return;
                }
                if (rest.startsWith("/migrations/")) {
                    String tail = rest.substring("/migrations/".length());
                    boolean recover = tail.endsWith("/recover");
                    String id = recover
                            ? tail.substring(0, tail.length() - "/recover".length()) : tail;
                    id = URLDecoder.decode(id, StandardCharsets.UTF_8);
                    if (id.isBlank() || id.contains("/")) {
                        HttpSupport.sendError(exchange, 400, "INVALID_REQUEST",
                                "Invalid migration id");
                        return;
                    }
                    try {
                        if (recover) {
                            requirePost(method);
                            if (!authorize(exchange, manager)) {
                                return;
                            }
                            HttpSupport.sendJson(exchange, 202, coordinator.recover(id));
                        } else {
                            requireGet(method);
                            HttpSupport.sendJson(exchange, 200, coordinator.getMigration(id));
                        }
                    } catch (IllegalArgumentException e) {
                        HttpSupport.sendError(exchange, 404, "MIGRATION_NOT_FOUND", e.getMessage());
                    }
                    return;
                }
                HttpSupport.sendError(exchange, 404, "NOT_FOUND",
                        "Unknown Ollama model migration endpoint: " + path);
            } catch (IllegalArgumentException e) {
                HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", e.getMessage());
            } catch (Exception e) {
                HttpSupport.sendError(exchange, 500, "MIGRATION_ERROR",
                        e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage());
            }
        };
    }

    private static void requireGet(String method) throws IOException {
        if (!"GET".equals(method)) {
            throw new IllegalArgumentException("Only GET allowed for this endpoint");
        }
    }

    private static void requirePost(String method) throws IOException {
        if (!"POST".equals(method)) {
            throw new IllegalArgumentException("Only POST allowed for this endpoint");
        }
    }

    private static boolean authorize(HttpExchange exchange, EnrManager manager) throws IOException {
        if (!HttpSupport.authorized(exchange, manager.config().authToken())) {
            HttpSupport.sendUnauthorized(exchange);
            return false;
        }
        return true;
    }
}
