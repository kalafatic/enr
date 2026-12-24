package ai.enr.manager.migration;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.core.json.JsonValue;
import ai.enr.manager.models.ollama.OllamaModelProvider;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Dedicated Ollama HTTP integration service for model adoption. Uses only
 * Ollama's supported local HTTP API: {@code GET /api/tags}, {@code POST
 * /api/show}, {@code GET /api/ps}, unload via {@code POST /api/generate} with
 * {@code keep_alive: 0}, and exact-tag deletion via {@code DELETE /api/delete}.
 *
 * <p>This service never stops the Ollama daemon and never touches Ollama
 * manifest or blob files. Other models and shared blob references remain under
 * Ollama's ownership.</p>
 */
public final class OllamaApiClient {

    public record InstalledModel(
            String name,
            String model,
            long sizeBytes,
            String digest,
            String modifiedAt,
            String family,
            String parameterSize,
            String quantization,
            Long contextLength,
            List<String> capabilities,
            JsonObject raw) {

        public String tag() {
            int colon = name.lastIndexOf(':');
            return colon >= 0 ? name.substring(colon + 1) : "latest";
        }
    }

    public record RunningModel(
            String name,
            String model,
            long sizeBytes,
            long sizeVramBytes,
            String digest,
            String expiresAt,
            String family,
            JsonObject raw) {
    }

    public record ShowInfo(
            String model,
            String template,
            String parameters,
            String system,
            String modelfile,
            JsonObject details,
            JsonObject modelInfo,
            JsonObject raw) {
    }

    private final String endpoint;
    private final long connectTimeoutMs;
    private final long readTimeoutMs;
    private final int unloadPollAttempts;
    private final long unloadPollDelayMs;
    private final HttpClient http;

    public OllamaApiClient(String endpoint) {
        this(endpoint, 5_000, 30_000, 25, 200);
    }

    public OllamaApiClient(String endpoint, long connectTimeoutMs, long readTimeoutMs,
                           int unloadPollAttempts, long unloadPollDelayMs) {
        String configured = endpoint == null || endpoint.isBlank()
                ? OllamaModelProvider.DEFAULT_ENDPOINT : endpoint.strip();
        this.endpoint = configured.endsWith("/") && configured.length() > 1
                ? configured.substring(0, configured.length() - 1) : configured;
        this.connectTimeoutMs = connectTimeoutMs > 0 ? connectTimeoutMs : 5_000;
        this.readTimeoutMs = readTimeoutMs > 0 ? readTimeoutMs : 30_000;
        this.unloadPollAttempts = Math.max(1, unloadPollAttempts);
        this.unloadPollDelayMs = Math.max(0, unloadPollDelayMs);
        this.http = HttpClient.newBuilder()
                .connectTimeout(Duration.ofMillis(this.connectTimeoutMs))
                .followRedirects(HttpClient.Redirect.NORMAL)
                .build();
    }

    public String endpoint() {
        return endpoint;
    }

    public boolean ping() {
        try {
            HttpResponse<String> response = send(HttpRequest.newBuilder()
                    .uri(URI.create(endpoint + "/api/version"))
                    .timeout(Duration.ofMillis(Math.min(readTimeoutMs, 5_000)))
                    .GET().build());
            return response.statusCode() == 200;
        } catch (Exception e) {
            return false;
        }
    }

    /** Lists installed Ollama models via {@code GET /api/tags}. */
    public List<InstalledModel> listInstalled() throws IOException {
        HttpResponse<String> response = send(HttpRequest.newBuilder()
                .uri(URI.create(endpoint + "/api/tags"))
                .timeout(Duration.ofMillis(readTimeoutMs))
                .GET().build());
        if (response.statusCode() != 200) {
            throw httpError("GET /api/tags", response);
        }
        JsonObject root = parseObject(response.body(), "GET /api/tags");
        List<InstalledModel> models = new ArrayList<>();
        JsonArray arr = root.getArray("models");
        if (arr == null) {
            return models;
        }
        for (int i = 0; i < arr.size(); i++) {
            JsonObject m = arr.getObject(i);
            if (m == null) {
                continue;
            }
            String name = m.getString("name", m.getString("model", ""));
            if (name.isBlank()) {
                continue;
            }
            JsonObject details = m.getObject("details");
            List<String> capabilities = new ArrayList<>();
            JsonArray caps = m.getArray("capabilities");
            if (caps != null) {
                for (int c = 0; c < caps.size(); c++) {
                    String v = caps.getString(c);
                    if (v != null && !v.isBlank()) {
                        capabilities.add(v);
                    }
                }
            }
            models.add(new InstalledModel(
                    name,
                    m.getString("model", name),
                    m.getLong("size", -1),
                    normalizeDigest(m.getString("digest", "")),
                    m.getString("modified_at", ""),
                    details == null ? "" : details.getString("family", ""),
                    details == null ? "" : details.getString("parameter_size", ""),
                    details == null ? "" : details.getString("quantization_level", ""),
                    longOrNull(details, "context_length"),
                    List.copyOf(capabilities),
                    m));
        }
        return models;
    }

    /** Inspects one model through {@code POST /api/show}. */
    public ShowInfo show(String model) throws IOException {
        JsonObject body = new JsonObject();
        body.put("model", model);
        body.put("name", model);
        HttpResponse<String> response = send(HttpRequest.newBuilder()
                .uri(URI.create(endpoint + "/api/show"))
                .header("Content-Type", "application/json")
                .timeout(Duration.ofMillis(readTimeoutMs))
                .POST(HttpRequest.BodyPublishers.ofString(Json.write(body, false)))
                .build());
        if (response.statusCode() != 200) {
            throw httpError("POST /api/show", response);
        }
        JsonObject root = parseObject(response.body(), "POST /api/show");
        JsonObject modelInfo = root.getObject("model_info");
        return new ShowInfo(
                root.getString("model", model),
                root.getString("template", ""),
                root.getString("parameters", ""),
                root.getString("system", ""),
                root.getString("modelfile", ""),
                root.getObject("details"),
                modelInfo,
                root);
    }

    /** Lists currently loaded/running models via {@code GET /api/ps}. */
    public List<RunningModel> listRunning() throws IOException {
        HttpResponse<String> response = send(HttpRequest.newBuilder()
                .uri(URI.create(endpoint + "/api/ps"))
                .timeout(Duration.ofMillis(readTimeoutMs))
                .GET().build());
        if (response.statusCode() != 200) {
            throw httpError("GET /api/ps", response);
        }
        JsonObject root = parseObject(response.body(), "GET /api/ps");
        List<RunningModel> running = new ArrayList<>();
        JsonArray arr = root.getArray("models");
        if (arr == null) {
            return running;
        }
        for (int i = 0; i < arr.size(); i++) {
            JsonObject m = arr.getObject(i);
            if (m == null) {
                continue;
            }
            String name = m.getString("name", m.getString("model", ""));
            if (name.isBlank()) {
                continue;
            }
            JsonObject details = m.getObject("details");
            running.add(new RunningModel(
                    name,
                    m.getString("model", name),
                    m.getLong("size", -1),
                    m.getLong("size_vram", 0),
                    normalizeDigest(m.getString("digest", "")),
                    m.getString("expires_at", ""),
                    details == null ? "" : details.getString("family", ""),
                    m));
        }
        return running;
    }

    public boolean isRunning(String model) throws IOException {
        for (RunningModel running : listRunning()) {
            if (sameModel(running.name(), model) || sameModel(running.model(), model)) {
                return true;
            }
        }
        return false;
    }

    /**
     * Unloads only the selected model using Ollama's supported {@code keep_alive: 0}
     * mechanism, then verifies through {@code /api/ps} that it is no longer running.
     * Other models are not touched and the Ollama service stays running.
     */
    public void unload(String model) throws IOException {
        if (model == null || model.isBlank()) {
            throw new IllegalArgumentException("Model is required to unload from Ollama");
        }
        if (!isRunning(model)) {
            return;
        }
        JsonObject body = new JsonObject();
        body.put("model", model);
        body.put("name", model);
        body.put("keep_alive", 0);
        body.put("stream", false);
        HttpResponse<String> response = send(HttpRequest.newBuilder()
                .uri(URI.create(endpoint + "/api/generate"))
                .header("Content-Type", "application/json")
                .timeout(Duration.ofMillis(readTimeoutMs))
                .POST(HttpRequest.BodyPublishers.ofString(Json.write(body, false)))
                .build());
        if (response.statusCode() < 200 || response.statusCode() >= 300) {
            throw httpError("POST /api/generate (unload)", response);
        }
        for (int attempt = 0; attempt < unloadPollAttempts; attempt++) {
            if (!isRunning(model)) {
                return;
            }
            if (attempt + 1 < unloadPollAttempts && unloadPollDelayMs > 0) {
                try {
                    Thread.sleep(unloadPollDelayMs);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    throw new IOException("Interrupted while verifying Ollama unload of " + model, e);
                }
            }
        }
        throw new IOException("Ollama model '" + model
                + "' is still listed by /api/ps after unload");
    }

    /** Deletes exactly the selected model tag through {@code DELETE /api/delete}. */
    public void delete(String model) throws IOException {
        if (model == null || model.isBlank()) {
            throw new IllegalArgumentException("Model is required to delete from Ollama");
        }
        JsonObject body = new JsonObject();
        body.put("model", model);
        body.put("name", model);
        HttpResponse<String> response = send(HttpRequest.newBuilder()
                .uri(URI.create(endpoint + "/api/delete"))
                .header("Content-Type", "application/json")
                .timeout(Duration.ofMillis(readTimeoutMs))
                .method("DELETE", HttpRequest.BodyPublishers.ofString(Json.write(body, false)))
                .build());
        if (response.statusCode() < 200 || response.statusCode() >= 300) {
            throw httpError("DELETE /api/delete", response);
        }
        verifyDeleted(model);
    }

    /** Verifies the exact selected tag is no longer listed by {@code /api/tags}. */
    public void verifyDeleted(String model) throws IOException {
        for (int attempt = 0; attempt < 3; attempt++) {
            boolean present = listInstalled().stream()
                    .anyMatch(m -> sameModel(m.name(), model));
            if (!present) {
                return;
            }
            if (attempt < 2 && unloadPollDelayMs > 0) {
                try {
                    Thread.sleep(unloadPollDelayMs);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    throw new IOException("Interrupted while verifying Ollama deletion of " + model, e);
                }
            }
        }
        throw new IOException("Ollama model '" + model + "' is still listed by /api/tags after delete");
    }

    /** Exact/canonical tag comparison (a missing tag is equivalent to :latest). */
    public static boolean sameModel(String a, String b) {
        if (a == null || b == null) {
            return false;
        }
        if (a.equals(b)) {
            return true;
        }
        return canonicalTag(a).equals(canonicalTag(b));
    }

    public static String canonicalTag(String name) {
        if (name == null) {
            return "";
        }
        int slash = name.lastIndexOf('/');
        String tail = slash >= 0 ? name.substring(slash + 1) : name;
        return tail.indexOf(':') >= 0 ? name : name + ":latest";
    }

    private HttpResponse<String> send(HttpRequest request) throws IOException {
        try {
            return http.send(request, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IOException("Interrupted calling Ollama at " + endpoint, e);
        } catch (IOException e) {
            throw new IOException("Ollama request failed at " + endpoint + ": " + e.getMessage(), e);
        }
    }

    private static JsonObject parseObject(String body, String what) throws IOException {
        try {
            JsonValue value = Json.parse(body);
            if (value instanceof JsonObject obj) {
                return obj;
            }
            throw new IOException(what + " returned a non-object JSON value");
        } catch (RuntimeException e) {
            throw new IOException(what + " returned invalid JSON: " + e.getMessage(), e);
        }
    }

    private static IOException httpError(String what, HttpResponse<String> response) {
        String body = response.body() == null ? "" : response.body().strip();
        if (body.length() > 500) {
            body = body.substring(0, 500) + "…";
        }
        return new IOException("Ollama " + what + " failed with HTTP " + response.statusCode()
                + (body.isBlank() ? "" : ": " + body));
    }

    private static String normalizeDigest(String digest) {
        if (digest == null) {
            return "";
        }
        String d = digest.strip();
        return d.startsWith("sha256:") ? d.substring("sha256:".length()) : d;
    }

    private static Long longOrNull(JsonObject obj, String key) {
        if (obj == null || !obj.has(key)) {
            return null;
        }
        JsonValue v = obj.get(key);
        if (v instanceof ai.enr.core.json.JsonNumber n) {
            return n.asLong();
        }
        return null;
    }

    static String lower(String s) {
        return s == null ? "" : s.toLowerCase(Locale.ROOT);
    }
}
