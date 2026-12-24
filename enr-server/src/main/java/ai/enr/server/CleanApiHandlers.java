package ai.enr.server;

import ai.enr.core.json.JsonObject;
import ai.enr.manager.EnrManager;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;

import java.io.IOException;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.util.Locale;

/**
 * Unified CLEAN REST surface under {@code /api/v1/clean}:
 * preview, execute (authorized when an API token is configured), manifest
 * listing and manifest retrieval. All operations delegate to
 * {@code manager.cleanup()} — the single CLEAN service.
 */
final class CleanApiHandlers {

    private static final String BASE = "/api/v1/clean";

    private CleanApiHandlers() {
    }

    static HttpHandler route(EnrManager manager) {
        return exchange -> {
            String path = exchange.getRequestURI().getPath();
            if (!path.equals(BASE) && !path.startsWith(BASE + "/")) {
                HttpSupport.sendError(exchange, 404, "NOT_FOUND", "No such CLEAN endpoint");
                return;
            }
            String sub = path.length() > BASE.length() ? path.substring(BASE.length() + 1) : "";
            if (sub.endsWith("/") && sub.length() > 1) {
                sub = sub.substring(0, sub.length() - 1);
            }
            String method = exchange.getRequestMethod().toUpperCase(Locale.ROOT);
            try {
                if (sub.equals("preview")) {
                    if (!"GET".equals(method) && !"POST".equals(method)) {
                        HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED",
                                "Only GET or POST allowed");
                        return;
                    }
                    String scope = null;
                    if ("POST".equals(method)) {
                        JsonObject body = HttpSupport.parseBodyObject(exchange);
                        scope = body.getString("scope", null);
                    }
                    if (scope == null || scope.isBlank()) {
                        scope = queryParam(exchange, "scope");
                    }
                    if (scope == null || scope.isBlank()) {
                        scope = "GLOBAL";
                    }
                    HttpSupport.sendJson(exchange, 200, manager.cleanup().preview(scope));
                    return;
                }
                if (sub.equals("execute")) {
                    if (!"POST".equals(method)) {
                        HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only POST allowed");
                        return;
                    }
                    if (!HttpSupport.authorized(exchange, manager.config().authToken())) {
                        HttpSupport.sendUnauthorized(exchange);
                        return;
                    }
                    JsonObject body = HttpSupport.parseBodyObject(exchange);
                    String operationId = body.getString("operationId", "");
                    String scope = body.getString("scope", "");
                    boolean confirm = body.getBoolean("confirm", false);
                    boolean force = body.getBoolean("force", false)
                            || body.getBoolean("forceDelete", false)
                            || body.getBoolean("force_delete", false);
                    HttpSupport.sendJson(exchange, 200,
                            manager.cleanup().execute(operationId, scope, confirm, force));
                    return;
                }
                if (sub.equals("manifests")) {
                    if (!"GET".equals(method)) {
                        HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET allowed");
                        return;
                    }
                    HttpSupport.sendJson(exchange, 200, manager.cleanup().listManifests());
                    return;
                }
                if (sub.startsWith("manifests/")) {
                    if (!"GET".equals(method)) {
                        HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET allowed");
                        return;
                    }
                    String id = sub.substring("manifests/".length());
                    id = URLDecoder.decode(id, StandardCharsets.UTF_8);
                    HttpSupport.sendJson(exchange, 200, manager.cleanup().manifest(id));
                    return;
                }
                HttpSupport.sendError(exchange, 404, "NOT_FOUND",
                        "Unknown CLEAN endpoint: " + path);
            } catch (IllegalArgumentException e) {
                HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", e.getMessage());
            } catch (IllegalStateException e) {
                HttpSupport.sendError(exchange, 409, "CONFLICT", e.getMessage());
            } catch (Exception e) {
                HttpSupport.sendError(exchange, 500, "CLEAN_ERROR",
                        e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage());
            }
        };
    }

    private static String queryParam(HttpExchange exchange, String key) {
        String query = exchange.getRequestURI().getQuery();
        if (query == null || query.isBlank()) {
            return null;
        }
        for (String pair : query.split("&")) {
            String[] kv = pair.split("=", 2);
            if (kv.length == 2
                    && URLDecoder.decode(kv[0], StandardCharsets.UTF_8).equals(key)) {
                return URLDecoder.decode(kv[1], StandardCharsets.UTF_8);
            }
        }
        return null;
    }
}
