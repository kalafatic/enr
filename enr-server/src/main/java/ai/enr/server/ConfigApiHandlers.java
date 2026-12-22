package ai.enr.server;

import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.EnrManager;
import ai.enr.manager.config.EnrConfigurationService;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;

import java.io.IOException;

/**
 * Independent ENR configuration API. All operations delegate to
 * {@link EnrConfigurationService} — the single ENR configuration authority.
 */
final class ConfigApiHandlers {

    private static final String BASE = "/api/v1/config";

    private ConfigApiHandlers() {
    }

    static HttpHandler route(EnrManager manager) {
        return exchange -> {
            String path = exchange.getRequestURI().getPath();
            if (!path.equals(BASE) && !path.startsWith(BASE + "/")) {
                HttpSupport.sendError(exchange, 404, "NOT_FOUND", "No such configuration endpoint");
                return;
            }
            String sub = path.length() > BASE.length() ? path.substring(BASE.length() + 1) : "";
            String method = exchange.getRequestMethod().toUpperCase(java.util.Locale.ROOT);
            EnrConfigurationService config = manager.configuration();
            try {
                switch (sub) {
                    case "" -> handleRoot(exchange, method, manager, config);
                    case "validate" -> handleValidate(exchange, method, config);
                    case "save" -> handleSave(exchange, method, manager, config);
                    case "reset" -> handleReset(exchange, method, manager, config);
                    case "export" -> handleExport(exchange, method, config);
                    case "import" -> handleImport(exchange, method, manager, config);
                    case "backups" -> handleBackups(exchange, method, config);
                    case "rollback" -> handleRollback(exchange, method, manager, config);
                    case "effective" -> handleEffective(exchange, method, config);
                    case "diagnostics" -> handleDiagnostics(exchange, method, config);
                    case "negotiate" -> handleNegotiate(exchange, method, config);
                    case "models" -> handleModels(exchange, method, config);
                    case "providers" -> handleProviders(exchange, method, config);
                    default -> HttpSupport.sendError(exchange, 404, "NOT_FOUND",
                            "Unknown configuration endpoint: " + path);
                }
            } catch (IllegalArgumentException e) {
                HttpSupport.sendError(exchange, 400, "INVALID_REQUEST", e.getMessage());
            } catch (IllegalStateException e) {
                HttpSupport.sendError(exchange, 409, "CONFLICT", e.getMessage());
            } catch (Exception e) {
                HttpSupport.sendError(exchange, 500, "CONFIG_ERROR",
                        e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage());
            }
        };
    }

    private static void requireMethod(HttpExchange exchange, String method, String... allowed) throws IOException {
        for (String candidate : allowed) {
            if (candidate.equals(method)) return;
        }
        HttpSupport.sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Only GET/PUT/POST allowed");
    }

    private static boolean authorize(HttpExchange exchange, EnrManager manager) throws IOException {
        if (!HttpSupport.authorized(exchange, manager.config().authToken())) {
            HttpSupport.sendUnauthorized(exchange);
            return false;
        }
        return true;
    }

    private static void handleRoot(HttpExchange exchange, String method, EnrManager manager,
                                   EnrConfigurationService config) throws IOException {
        if ("GET".equals(method)) {
            HttpSupport.sendJson(exchange, 200, config.snapshot());
            return;
        }
        if ("PUT".equals(method) || "POST".equals(method)) {
            if (!authorize(exchange, manager)) return;
            JsonObject body = HttpSupport.parseBodyObject(exchange);
            JsonObject proposed = body.getObject("configuration") != null
                    ? body.getObject("configuration") : body;
            long expected = expectedRevision(exchange, body, config);
            JsonObject result = config.save(proposed, expected);
            HttpSupport.sendJson(exchange, result.getBoolean("saved", false) ? 200 : 422, result);
            return;
        }
        requireMethod(exchange, method, "GET", "PUT", "POST");
    }

    private static void handleValidate(HttpExchange exchange, String method,
                                       EnrConfigurationService config) throws IOException {
        requireMethod(exchange, method, "POST");
        JsonObject body = HttpSupport.parseBodyObject(exchange);
        JsonObject proposed = body.getObject("configuration") != null
                ? body.getObject("configuration") : body;
        JsonObject result = config.validate(proposed.size() == 0 ? config.configuration() : proposed);
        HttpSupport.sendJson(exchange, 200, result);
    }

    private static void handleSave(HttpExchange exchange, String method, EnrManager manager,
                                   EnrConfigurationService config) throws IOException {
        requireMethod(exchange, method, "POST", "PUT");
        if (!authorize(exchange, manager)) return;
        JsonObject body = HttpSupport.parseBodyObject(exchange);
        JsonObject proposed = body.getObject("configuration") != null
                ? body.getObject("configuration") : body;
        JsonObject result = config.save(proposed, expectedRevision(exchange, body, config));
        HttpSupport.sendJson(exchange, result.getBoolean("saved", false) ? 200 : 422, result);
    }

    private static void handleReset(HttpExchange exchange, String method, EnrManager manager,
                                    EnrConfigurationService config) throws IOException {
        requireMethod(exchange, method, "POST", "PUT");
        if (!authorize(exchange, manager)) return;
        JsonObject body = HttpSupport.parseBodyObject(exchange);
        JsonObject result = config.resetDefaults(expectedRevision(exchange, body, config));
        HttpSupport.sendJson(exchange, 200, result);
    }

    private static void handleExport(HttpExchange exchange, String method,
                                     EnrConfigurationService config) throws IOException {
        requireMethod(exchange, method, "GET");
        HttpSupport.sendJson(exchange, 200, config.exportConfiguration());
    }

    private static void handleImport(HttpExchange exchange, String method, EnrManager manager,
                                     EnrConfigurationService config) throws IOException {
        requireMethod(exchange, method, "POST");
        if (!authorize(exchange, manager)) return;
        JsonObject body = HttpSupport.parseBodyObject(exchange);
        JsonObject imported = body.getObject("configuration") != null
                ? body.getObject("configuration") : body;
        long expected = expectedRevision(exchange, body, config);
        JsonObject result = config.importConfiguration(imported, expected);
        HttpSupport.sendJson(exchange, result.getBoolean("saved", false) ? 200 : 422, result);
    }

    private static void handleBackups(HttpExchange exchange, String method,
                                      EnrConfigurationService config) throws IOException {
        requireMethod(exchange, method, "GET");
        JsonObject out = new JsonObject();
        out.put("backups", config.backups());
        out.put("backupDirectory", config.backupDirectory().toString());
        HttpSupport.sendJson(exchange, 200, out);
    }

    private static void handleRollback(HttpExchange exchange, String method, EnrManager manager,
                                       EnrConfigurationService config) throws IOException {
        requireMethod(exchange, method, "POST");
        if (!authorize(exchange, manager)) return;
        JsonObject body = HttpSupport.parseBodyObject(exchange);
        String id = body.getString("backupId", body.getString("id", ""));
        HttpSupport.sendJson(exchange, 200, config.rollback(id));
    }

    private static void handleEffective(HttpExchange exchange, String method,
                                        EnrConfigurationService config) throws IOException {
        requireMethod(exchange, method, "GET");
        JsonObject out = new JsonObject();
        out.put("owner", EnrConfigurationService.OWNER);
        out.put("activeProfile", config.configuration().getString("activeProfile", "DEFAULT"));
        out.put("effective", config.effectiveConfiguration());
        out.put("loadedModels", config.effectiveModels());
        HttpSupport.sendJson(exchange, 200, out);
    }

    private static void handleDiagnostics(HttpExchange exchange, String method,
                                          EnrConfigurationService config) throws IOException {
        requireMethod(exchange, method, "GET");
        JsonObject out = new JsonObject();
        out.put("diagnostics", config.diagnostics());
        out.put("validation", config.validate(config.configuration()));
        HttpSupport.sendJson(exchange, 200, out);
    }

    private static void handleNegotiate(HttpExchange exchange, String method,
                                        EnrConfigurationService config) throws IOException {
        requireMethod(exchange, method, "POST", "GET");
        JsonObject body = "GET".equals(method) ? queryRequest(exchange) : HttpSupport.parseBodyObject(exchange);
        HttpSupport.sendJson(exchange, 200, config.negotiate(body));
    }

    private static void handleModels(HttpExchange exchange, String method,
                                     EnrConfigurationService config) throws IOException {
        requireMethod(exchange, method, "GET");
        JsonObject cfg = config.effectiveConfiguration();
        JsonObject out = new JsonObject();
        JsonObject models = cfg.getObject("models");
        out.put("models", models == null ? new JsonObject() : models);
        out.put("loadedModels", config.effectiveModels());
        HttpSupport.sendJson(exchange, 200, out);
    }

    private static void handleProviders(HttpExchange exchange, String method,
                                        EnrConfigurationService config) throws IOException {
        requireMethod(exchange, method, "GET");
        JsonObject out = new JsonObject();
        JsonObject providers = config.effectiveConfiguration().getObject("providers");
        out.put("providers", providers == null ? new JsonObject() : providers);
        HttpSupport.sendJson(exchange, 200, out);
    }

    private static long expectedRevision(HttpExchange exchange, JsonObject body,
                                         EnrConfigurationService config) {
        String query = exchange.getRequestURI().getQuery();
        if (query != null) {
            for (String pair : query.split("&")) {
                String[] kv = pair.split("=", 2);
                if (kv.length == 2 && (kv[0].equals("expectedRevision") || kv[0].equals("revision"))) {
                    try {
                        return Long.parseLong(java.net.URLDecoder.decode(kv[1], java.nio.charset.StandardCharsets.UTF_8));
                    } catch (NumberFormatException ignored) {
                    }
                }
            }
        }
        if (body.has("expectedRevision")) return body.getLong("expectedRevision", -1L);
        if (body.has("revision")) return body.getLong("revision", -1L);
        return -1L;
    }

    private static JsonObject queryRequest(HttpExchange exchange) {
        JsonObject request = new JsonObject();
        String query = exchange.getRequestURI().getQuery();
        if (query == null || query.isBlank()) return request;
        for (String pair : query.split("&")) {
            String[] kv = pair.split("=", 2);
            if (kv.length != 2) continue;
            String key = java.net.URLDecoder.decode(kv[0], java.nio.charset.StandardCharsets.UTF_8);
            String value = java.net.URLDecoder.decode(kv[1], java.nio.charset.StandardCharsets.UTF_8);
            if (key.equals("requiredContext") || key.equals("reservedOutput")) {
                try {
                    request.put(key, Integer.parseInt(value));
                } catch (NumberFormatException ignored) {
                }
            } else if (key.equals("requiredCapabilities")) {
                JsonArray arr = new JsonArray();
                for (String c : value.split(",")) {
                    if (!c.isBlank()) arr.add(c.strip());
                }
                request.put(key, arr);
            } else if (!key.isBlank()) {
                request.put(key, value);
            }
        }
        return request;
    }
}
