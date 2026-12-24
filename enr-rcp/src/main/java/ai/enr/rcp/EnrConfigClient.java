package ai.enr.rcp;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;

/**
 * Client for the ENR-owned configuration REST API. The RCP desktop UI and Web UI
 * both consume the same ENR configuration service through this API.
 */
public final class EnrConfigClient {

    private final HttpClient http;
    private final String base;
    private volatile String authToken = "";

    public EnrConfigClient(String baseUrl) {
        this.base = stripSlash(baseUrl == null || baseUrl.isBlank()
                ? "http://127.0.0.1:28780" : baseUrl);
        this.http = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build();
    }

    public String baseUrl() {
        return base;
    }

    public void setAuthToken(String token) {
        this.authToken = token == null ? "" : token;
    }

    public JsonObject snapshot() throws Exception {
        return send("GET", "/api/v1/config", null);
    }

    public JsonObject validate(JsonObject configuration) throws Exception {
        JsonObject body = new JsonObject().put("configuration", configuration);
        return send("POST", "/api/v1/config/validate", body);
    }

    public JsonObject save(JsonObject configuration, long expectedRevision) throws Exception {
        JsonObject body = new JsonObject()
                .put("configuration", configuration)
                .put("expectedRevision", expectedRevision);
        return send("PUT", "/api/v1/config", body);
    }

    public JsonObject reset(long expectedRevision) throws Exception {
        return send("POST", "/api/v1/config/reset",
                new JsonObject().put("expectedRevision", expectedRevision));
    }

    public JsonObject diagnostics() throws Exception {
        return send("GET", "/api/v1/config/diagnostics", null);
    }

    public JsonObject exportConfiguration() throws Exception {
        return send("GET", "/api/v1/config/export", null);
    }

    public JsonObject importConfiguration(JsonObject configuration, long expectedRevision) throws Exception {
        return send("POST", "/api/v1/config/import",
                new JsonObject().put("configuration", configuration).put("expectedRevision", expectedRevision));
    }

    public JsonObject backups() throws Exception {
        return send("GET", "/api/v1/config/backups", null);
    }

    public JsonObject rollback(String backupId) throws Exception {
        return send("POST", "/api/v1/config/rollback", new JsonObject().put("backupId", backupId));
    }

    public JsonObject negotiate(JsonObject request) throws Exception {
        return send("POST", "/api/v1/config/negotiate", request);
    }

    public JsonObject status() throws Exception {
        return send("GET", "/api/v1/status", null);
    }

    public JsonObject providers() throws Exception {
        return send("GET", "/api/v1/providers", null);
    }

    public JsonObject testProvider(String id) throws Exception {
        return send("POST", "/api/v1/providers/" + url(id) + "/test", new JsonObject());
    }

    public JsonObject discoverOllamaModels() throws Exception {
        return send("GET", "/api/v1/models/ollama", null);
    }

    public JsonObject startOllamaMigration(String model, String mode) throws Exception {
        JsonObject body = new JsonObject().put("model", model);
        if (mode != null && !mode.isBlank()) {
            body.put("mode", mode);
        }
        return send("POST", "/api/v1/models/ollama/import", body);
    }

    public JsonObject ollamaMigrations() throws Exception {
        return send("GET", "/api/v1/models/ollama/migrations", null);
    }

    public JsonObject ollamaMigration(String id) throws Exception {
        return send("GET", "/api/v1/models/ollama/migrations/" + url(id), null);
    }

    public JsonObject recoverOllamaMigration(String id) throws Exception {
        return send("POST", "/api/v1/models/ollama/migrations/" + url(id) + "/recover", new JsonObject());
    }

    public JsonObject recoverPendingOllamaMigrations() throws Exception {
        return send("POST", "/api/v1/models/ollama/migrations/recover", new JsonObject());
    }

    public JsonObject cleanPreview(String scope) throws Exception {
        JsonObject body = new JsonObject().put("scope",
                scope == null || scope.isBlank() ? "GLOBAL" : scope);
        return send("POST", "/api/v1/clean/preview", body);
    }

    public JsonObject cleanExecute(String operationId, String scope, boolean confirm) throws Exception {
        return cleanExecute(operationId, scope, confirm, false);
    }

    public JsonObject cleanExecute(String operationId, String scope, boolean confirm,
            boolean force) throws Exception {
        JsonObject body = new JsonObject()
                .put("operationId", operationId == null ? "" : operationId)
                .put("scope", scope == null ? "" : scope)
                .put("confirm", confirm);
        if (force) {
            body.put("force", true);
        }
        return send("POST", "/api/v1/clean/execute", body);
    }

    public JsonObject cleanManifests() throws Exception {
        return send("GET", "/api/v1/clean/manifests", null);
    }

    public JsonObject cleanManifest(String operationId) throws Exception {
        return send("GET", "/api/v1/clean/manifests/" + url(operationId), null);
    }

    public JsonObject filesUploadNotSupported() {
        return new JsonObject();
    }

    private JsonObject send(String method, String path, JsonObject body) throws Exception {
        HttpRequest.Builder builder = HttpRequest.newBuilder(URI.create(base + path))
                .timeout(Duration.ofSeconds(30))
                .header("Content-Type", "application/json")
                .header("Accept", "application/json");
        if (!authToken.isBlank()) {
            builder.header("Authorization", "Bearer " + authToken);
        }
        if ("GET".equals(method)) {
            builder.GET();
        } else {
            String json = body == null ? "{}" : Json.write(body, false);
            builder.method(method, HttpRequest.BodyPublishers.ofString(json));
        }
        HttpResponse<String> response = http.send(builder.build(), HttpResponse.BodyHandlers.ofString());
        String text = response.body();
        JsonObject parsed;
        try {
            parsed = text == null || text.isBlank() ? new JsonObject() : Json.parseObject(text);
        } catch (Exception e) {
            parsed = new JsonObject().put("raw", text == null ? "" : text);
        }
        if (response.statusCode() >= 400) {
            JsonObject err = parsed.getObject("error");
            String message = err == null ? ("HTTP " + response.statusCode())
                    : err.getString("message", "HTTP " + response.statusCode());
            throw new IllegalStateException(message + " (HTTP " + response.statusCode() + ")");
        }
        return parsed;
    }

    private static String stripSlash(String s) {
        while (s.endsWith("/")) s = s.substring(0, s.length() - 1);
        return s;
    }

    private static String url(String s) {
        return java.net.URLEncoder.encode(s == null ? "" : s, java.nio.charset.StandardCharsets.UTF_8);
    }
}
