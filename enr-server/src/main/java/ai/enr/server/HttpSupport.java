package ai.enr.server;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonObject;
import ai.enr.core.json.JsonValue;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.URI;
import java.nio.charset.StandardCharsets;

public final class HttpSupport {

    /** Methods advertised to browsers in a CORS preflight response. */
    private static final String CORS_ALLOWED_METHODS = "GET, POST, PUT, DELETE, PATCH, OPTIONS";
    /** Request headers the Web Control Center sends to the API listener. */
    private static final String CORS_ALLOWED_HEADERS = "Authorization, Content-Type";

    private HttpSupport() {
    }

    public static String readBody(HttpExchange exchange) throws IOException {
        try (InputStream in = exchange.getRequestBody()) {
            return new String(in.readAllBytes(), StandardCharsets.UTF_8);
        }
    }

    public static JsonValue parseBody(HttpExchange exchange) throws IOException {
        String body = readBody(exchange);
        if (body.isBlank()) {
            return new JsonObject();
        }
        return Json.parse(body);
    }

    public static JsonObject parseBodyObject(HttpExchange exchange) throws IOException {
        JsonValue body = parseBody(exchange);
        return body instanceof JsonObject obj ? obj : new JsonObject();
    }

    public static void sendJson(HttpExchange exchange, int status, JsonValue body) throws IOException {
        byte[] bytes = Json.write(body, false).getBytes(StandardCharsets.UTF_8);
        exchange.getResponseHeaders().set("Content-Type", "application/json; charset=utf-8");
        exchange.sendResponseHeaders(status, bytes.length);
        try (OutputStream out = exchange.getResponseBody()) {
            out.write(bytes);
        }
    }

    public static void sendJson(HttpExchange exchange, int status, JsonObject body) throws IOException {
        sendJson(exchange, status, (JsonValue) body);
    }

    public static void sendError(HttpExchange exchange, int status, String code, String message) throws IOException {
        sendError(exchange, status, code, message, null);
    }

    /** Sends a standard error object plus extra top-level fields (e.g. routing diagnostics). */
    public static void sendError(HttpExchange exchange, int status, String code, String message,
                                 JsonObject extra) throws IOException {
        JsonObject body = errorBody(code, message);
        if (extra != null) {
            for (java.util.Map.Entry<String, JsonValue> entry : extra.entries()) {
                body.put(entry.getKey(), entry.getValue());
            }
        }
        sendJson(exchange, status, body);
    }

    public static JsonObject errorBody(String code, String message) {
        JsonObject error = new JsonObject();
        error.put("code", code);
        error.put("message", message);
        JsonObject body = new JsonObject();
        body.put("error", error);
        return body;
    }

    public static void sendSseEvent(OutputStream out, String event, JsonObject data) throws IOException {
        String payload = Json.write(data, false);
        StringBuilder sb = new StringBuilder();
        if (event != null) {
            sb.append("event: ").append(event).append('\n');
        }
        for (String line : payload.split("\n")) {
            sb.append("data: ").append(line).append('\n');
        }
        sb.append('\n');
        out.write(sb.toString().getBytes(StandardCharsets.UTF_8));
        out.flush();
    }

    /** Writes one newline-delimited JSON line (Ollama streaming format). */
    public static void sendNdJson(OutputStream out, JsonObject data) throws IOException {
        out.write((Json.write(data, false) + "\n").getBytes(StandardCharsets.UTF_8));
        out.flush();
    }

    /** Writes one OpenAI-style SSE data frame. */
    public static void sendSseData(OutputStream out, JsonObject data) throws IOException {
        out.write(("data: " + Json.write(data, false) + "\n\n").getBytes(StandardCharsets.UTF_8));
        out.flush();
    }

    /**
     * Bearer-token check for administration endpoints. Returns true when the
     * request is authorized (no token configured, or matching Authorization
     * header); false when rejected.
     */
    public static boolean authorized(HttpExchange exchange, String token) {
        if (token == null || token.isBlank()) {
            return true;
        }
        String header = exchange.getRequestHeaders().getFirst("Authorization");
        if (header != null && header.startsWith("Bearer ")) {
            return java.security.MessageDigest.isEqual(
                    token.getBytes(StandardCharsets.UTF_8),
                    header.substring(7).getBytes(StandardCharsets.UTF_8));
        }
        return false;
    }

    public static void sendUnauthorized(HttpExchange exchange) throws IOException {
        sendError(exchange, 401, "UNAUTHORIZED", "Missing or invalid Bearer token");
    }

    /**
     * Wraps an API handler with cross-origin support so the independent Web
     * Control Center listener (port 28880) can call the API listener
     * (port 28780). Headers are installed on the exchange before delegation, so
     * every response — including streamed Ollama/OpenAI output — carries them.
     * Only loopback origins are accepted: ENR is a local control plane and must
     * not expose cross-origin read access to arbitrary web pages.
     */
    public static HttpHandler cors(HttpHandler delegate) {
        return exchange -> {
            String origin = exchange.getRequestHeaders().getFirst("Origin");
            if (origin != null && isLoopbackOrigin(origin)) {
                exchange.getResponseHeaders().set("Access-Control-Allow-Origin", origin);
                exchange.getResponseHeaders().add("Vary", "Origin");
                exchange.getResponseHeaders().set("Access-Control-Allow-Methods", CORS_ALLOWED_METHODS);
                exchange.getResponseHeaders().set("Access-Control-Allow-Headers", CORS_ALLOWED_HEADERS);
                exchange.getResponseHeaders().set("Access-Control-Max-Age", "600");
            }
            boolean preflight = "OPTIONS".equalsIgnoreCase(exchange.getRequestMethod())
                    && exchange.getRequestHeaders().getFirst("Access-Control-Request-Method") != null;
            if (preflight) {
                exchange.sendResponseHeaders(204, -1);
                exchange.close();
                return;
            }
            delegate.handle(exchange);
        };
    }

    /** True for http(s) origins whose host is a loopback address or "localhost". */
    static boolean isLoopbackOrigin(String origin) {
        try {
            URI uri = URI.create(origin);
            String scheme = uri.getScheme();
            if (!"http".equalsIgnoreCase(scheme) && !"https".equalsIgnoreCase(scheme)) {
                return false;
            }
            String host = uri.getHost();
            if (host == null) {
                return false;
            }
            return "localhost".equalsIgnoreCase(host)
                    || "127.0.0.1".equals(host)
                    || "::1".equals(host)
                    || "[::1]".equals(host);
        } catch (IllegalArgumentException e) {
            return false;
        }
    }
}
