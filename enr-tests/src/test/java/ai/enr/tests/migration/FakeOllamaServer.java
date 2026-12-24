package ai.enr.tests.migration;

import ai.enr.core.io.Hashing;
import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.migration.OllamaArtifactResolver;
import ai.enr.manager.store.GgufInspector;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collection;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.Executors;
import java.util.function.Consumer;

/**
 * Deterministic in-process Ollama HTTP API test server backed by a temporary
 * models directory with real Ollama manifest/blob layout. It implements only
 * the supported API operations used by ENR migration discovery and adoption and
 * records requests/events for assertions.
 */
final class FakeOllamaServer implements AutoCloseable {

    record Layer(String mediaType, String digest, long size, String file) {
    }

    static final class FakeModel {
        final String name;
        final String digest;
        final long size;
        final Path manifestPath;
        final String family;
        final String parameterSize;
        final String quantization;
        final Long contextLength;
        final JsonObject metadata;

        FakeModel(String name, String digest, long size, Path manifestPath,
                  String family, String parameterSize, String quantization,
                  Long contextLength, JsonObject metadata) {
            this.name = name;
            this.digest = digest;
            this.size = size;
            this.manifestPath = manifestPath;
            this.family = family;
            this.parameterSize = parameterSize;
            this.quantization = quantization;
            this.contextLength = contextLength;
            this.metadata = metadata;
        }
    }

    private final Path ollamaDir;
    private final HttpServer server;
    private final Map<String, FakeModel> installed = new LinkedHashMap<>();
    private final Set<String> running = new LinkedHashSet<>();
    final List<String> unloadCalls = new ArrayList<>();
    final List<String> deleteCalls = new ArrayList<>();
    final List<String> events = new ArrayList<>();
    final List<String> tagRequests = new ArrayList<>();
    final List<String> psRequests = new ArrayList<>();

    volatile boolean failUnload;
    volatile boolean failDelete;
    volatile boolean failTags;
    volatile Consumer<FakeOllamaServer> onUnload;
    volatile Consumer<FakeOllamaServer> onDelete;
    volatile Consumer<FakeOllamaServer> onTags;

    FakeOllamaServer(Path ollamaDir) throws IOException {
        this.ollamaDir = ollamaDir;
        Files.createDirectories(ollamaDir.resolve("blobs"));
        Files.createDirectories(ollamaDir.resolve("manifests"));
        server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 16);
        server.createContext("/", this::handle);
        server.setExecutor(Executors.newVirtualThreadPerTaskExecutor());
        server.start();
    }

    String baseUrl() {
        return "http://127.0.0.1:" + server.getAddress().getPort();
    }

    Path ollamaDir() {
        return ollamaDir;
    }

    synchronized FakeModel addModel(String name, byte[] gguf) throws IOException {
        return addModel(name, gguf, false);
    }

    synchronized FakeModel addModel(String name, byte[] gguf, boolean runningNow) throws IOException {
        String digest = Hashing.sha256Hex(gguf);
        Path blob = writeBlob(digest, gguf);
        JsonObject meta = GgufInspector.inspect(blob);
        Path manifest = writeManifest(name, List.of(
                new Layer("application/vnd.ollama.image.model", digest, gguf.length, null)));
        FakeModel model = new FakeModel(name, digest, gguf.length, manifest,
                meta.getString("architecture", ""),
                String.valueOf(meta.getLong("parameter_count", 0)),
                meta.getString("file_type", ""),
                meta.getLong("context_length", 0),
                meta);
        installed.put(name, model);
        if (runningNow) {
            running.add(name);
        }
        return model;
    }

    synchronized FakeModel addTamperedModel(String name, byte[] gguf, String declaredDigest)
            throws IOException {
        writeBlob(declaredDigest, gguf);
        Path blob = ollamaDir.resolve("blobs").resolve("sha256-" + declaredDigest);
        JsonObject meta = GgufInspector.inspect(blob);
        Path manifest = writeManifest(name, List.of(
                new Layer("application/vnd.ollama.image.model", declaredDigest, gguf.length, null)));
        FakeModel model = new FakeModel(name, declaredDigest, gguf.length, manifest,
                meta.getString("architecture", ""),
                String.valueOf(meta.getLong("parameter_count", 0)),
                meta.getString("file_type", ""),
                meta.getLong("context_length", 0), meta);
        installed.put(name, model);
        return model;
    }

    synchronized FakeModel addModelWithExtraLayer(String name, byte[] gguf,
                                                  String extraMediaType, byte[] extraBytes)
            throws IOException {
        String digest = Hashing.sha256Hex(gguf);
        String extraDigest = Hashing.sha256Hex(extraBytes);
        writeBlob(digest, gguf);
        writeBlob(extraDigest, extraBytes);
        Path blob = ollamaDir.resolve("blobs").resolve("sha256-" + digest);
        JsonObject meta = GgufInspector.inspect(blob);
        Path manifest = writeManifest(name, List.of(
                new Layer("application/vnd.ollama.image.model", digest, gguf.length, null),
                new Layer(extraMediaType, extraDigest, extraBytes.length, null)));
        FakeModel model = new FakeModel(name, digest, gguf.length, manifest,
                meta.getString("architecture", ""),
                String.valueOf(meta.getLong("parameter_count", 0)),
                meta.getString("file_type", ""),
                meta.getLong("context_length", 0), meta);
        installed.put(name, model);
        return model;
    }

    synchronized Path writeBlob(String digestHex, byte[] bytes) throws IOException {
        Path blob = ollamaDir.resolve("blobs").resolve("sha256-" + digestHex);
        if (!Files.exists(blob)) {
            Files.write(blob, bytes);
        }
        return blob;
    }

    synchronized Path writeManifest(String modelName, List<Layer> layers) throws IOException {
        Path manifest = ollamaDir.resolve("manifests")
                .resolve(OllamaArtifactResolver.manifestRelativePath(modelName));
        Files.createDirectories(manifest.getParent());
        JsonObject obj = new JsonObject();
        obj.put("schemaVersion", 2);
        obj.put("mediaType", "application/vnd.docker.distribution.manifest.v2+json");
        JsonObject config = new JsonObject();
        config.put("mediaType", "application/vnd.docker.container.image.v1+json");
        config.put("digest", "sha256:0000000000000000000000000000000000000000000000000000000000000000");
        config.put("size", 2);
        obj.put("config", config);
        JsonArray arr = new JsonArray();
        for (Layer layer : layers) {
            JsonObject l = new JsonObject();
            l.put("mediaType", layer.mediaType());
            l.put("digest", "sha256:" + layer.digest());
            l.put("size", layer.size());
            arr.add(l);
        }
        obj.put("layers", arr);
        Files.writeString(manifest, Json.write(obj, false), StandardCharsets.UTF_8);
        return manifest;
    }

    synchronized void removeManifest(String name) {
        FakeModel m = installed.get(name);
        if (m != null) {
            try {
                Files.deleteIfExists(m.manifestPath);
            } catch (IOException ignored) {
                // test fake best effort
            }
        }
    }

    synchronized FakeModel model(String name) {
        return installed.get(name);
    }

    synchronized Collection<FakeModel> models() {
        return new ArrayList<>(installed.values());
    }

    synchronized boolean isRunning(String name) {
        return running.contains(name);
    }

    synchronized void setRunning(String name, boolean value) {
        if (value) {
            running.add(name);
        } else {
            running.remove(name);
        }
    }

    synchronized byte[] blobBytes(String digestHex) throws IOException {
        return Files.readAllBytes(ollamaDir.resolve("blobs").resolve("sha256-" + digestHex));
    }

    private void handle(HttpExchange exchange) throws IOException {
        String path = exchange.getRequestURI().getPath();
        String method = exchange.getRequestMethod().toUpperCase();
        try {
            switch (path) {
                case "/api/version" -> send(exchange, 200, "{\"version\":\"0.12.0\"}");
                case "/api/tags" -> handleTags(exchange);
                case "/api/ps" -> handlePs(exchange);
                case "/api/show" -> handleShow(exchange);
                case "/api/generate" -> handleGenerate(exchange);
                case "/api/delete" -> handleDelete(exchange);
                default -> send(exchange, 404, "{\"error\":\"not found\"}");
            }
        } catch (RuntimeException e) {
            send(exchange, 500, "{\"error\":" + Json.write(
                    new ai.enr.core.json.JsonString(String.valueOf(e.getMessage())), false) + "}");
        }
    }

    private void handleTags(HttpExchange exchange) throws IOException {
        synchronized (this) {
            tagRequests.add("GET");
        }
        if (failTags) {
            send(exchange, 500, "{\"error\":\"tags failure\"}");
            return;
        }
        Consumer<FakeOllamaServer> callback = onTags;
        if (callback != null) {
            callback.accept(this);
        }
        JsonObject root = new JsonObject();
        JsonArray arr = new JsonArray();
        List<FakeModel> snapshot;
        synchronized (this) {
            snapshot = new ArrayList<>(installed.values());
        }
        for (FakeModel m : snapshot) {
            JsonObject item = new JsonObject();
            item.put("name", m.name);
            item.put("model", m.name);
            item.put("size", m.size);
            item.put("digest", m.digest);
            item.put("modified_at", "2026-12-21T12:00:00Z");
            JsonObject details = new JsonObject();
            details.put("family", m.family);
            details.put("parameter_size", m.parameterSize);
            details.put("quantization_level", m.quantization);
            if (m.contextLength != null) {
                details.put("context_length", m.contextLength);
            }
            item.put("details", details);
            JsonArray caps = new JsonArray();
            caps.add("completion");
            item.put("capabilities", caps);
            arr.add(item);
        }
        root.put("models", arr);
        send(exchange, 200, Json.write(root, false));
    }

    private void handlePs(HttpExchange exchange) throws IOException {
        List<String> names;
        synchronized (this) {
            psRequests.add("GET");
            names = new ArrayList<>(running);
        }
        JsonObject root = new JsonObject();
        JsonArray arr = new JsonArray();
        for (String name : names) {
            FakeModel m;
            synchronized (this) {
                m = installed.get(name);
            }
            JsonObject item = new JsonObject();
            item.put("name", name);
            item.put("model", name);
            item.put("size", m == null ? 0 : m.size);
            item.put("size_vram", 0);
            item.put("digest", m == null ? "" : m.digest);
            item.put("expires_at", "2026-12-21T13:00:00Z");
            JsonObject details = new JsonObject();
            details.put("family", m == null ? "" : m.family);
            item.put("details", details);
            arr.add(item);
        }
        root.put("models", arr);
        send(exchange, 200, Json.write(root, false));
    }

    private void handleShow(HttpExchange exchange) throws IOException {
        String body = new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
        String name = "";
        try {
            JsonObject obj = Json.parseObject(body);
            name = obj.getString("model", obj.getString("name", ""));
        } catch (Exception ignored) {
            // leave empty -> 404
        }
        FakeModel m;
        synchronized (this) {
            m = installed.get(name);
        }
        if (m == null) {
            send(exchange, 404, "{\"error\":\"model not found\"}");
            return;
        }
        JsonObject root = new JsonObject();
        root.put("model", m.name);
        root.put("template", "");
        root.put("parameters", "");
        JsonObject details = new JsonObject();
        details.put("family", m.family);
        details.put("parameter_size", m.parameterSize);
        details.put("quantization_level", m.quantization);
        root.put("details", details);
        root.put("model_info", m.metadata);
        send(exchange, 200, Json.write(root, false));
    }

    private void handleGenerate(HttpExchange exchange) throws IOException {
        String body = new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
        JsonObject req = Json.parseObject(body);
        String model = req.getString("model", req.getString("name", ""));
        long keepAlive = req.getLong("keep_alive", 1);
        if (keepAlive != 0) {
            send(exchange, 400, "{\"error\":\"unexpected generate request\"}");
            return;
        }
        synchronized (this) {
            unloadCalls.add(model);
            events.add("unload:" + model);
        }
        if (failUnload) {
            send(exchange, 500, "{\"error\":\"unload failed\"}");
            return;
        }
        synchronized (this) {
            running.removeIf(n -> canonical(n).equals(canonical(model)));
        }
        Consumer<FakeOllamaServer> callback = onUnload;
        if (callback != null) {
            callback.accept(this);
        }
        JsonObject out = new JsonObject();
        out.put("model", model);
        out.put("response", "");
        out.put("done", true);
        send(exchange, 200, Json.write(out, false));
    }

    private void handleDelete(HttpExchange exchange) throws IOException {
        String body = new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
        JsonObject req = Json.parseObject(body);
        String model = req.getString("model", req.getString("name", ""));
        synchronized (this) {
            deleteCalls.add(model);
            events.add("delete:" + model);
        }
        if (failDelete) {
            send(exchange, 500, "{\"error\":\"delete failed\"}");
            return;
        }
        FakeModel removed;
        synchronized (this) {
            removed = installed.remove(model);
            // exact model tag identity: fall back to canonical only when the exact
            // key is not present (Ollama treats /api/tags names with explicit tags).
            if (removed == null) {
                for (String key : new ArrayList<>(installed.keySet())) {
                    if (canonical(key).equals(canonical(model))) {
                        removed = installed.remove(key);
                        break;
                    }
                }
            }
            running.removeIf(n -> canonical(n).equals(canonical(model)));
        }
        if (removed == null) {
            send(exchange, 404, "{\"error\":\"model not found\"}");
            return;
        }
        // Ollama removes the selected tag's manifest; shared blobs stay managed by Ollama.
        try {
            Files.deleteIfExists(removed.manifestPath);
        } catch (IOException ignored) {
            // fake best effort
        }
        Consumer<FakeOllamaServer> callback = onDelete;
        if (callback != null) {
            callback.accept(this);
        }
        send(exchange, 200, "{}");
    }

    private static String canonical(String name) {
        if (name == null) {
            return "";
        }
        int slash = name.lastIndexOf('/');
        String tail = slash >= 0 ? name.substring(slash + 1) : name;
        return tail.indexOf(':') >= 0 ? name : name + ":latest";
    }

    private static void send(HttpExchange exchange, int status, String body) throws IOException {
        byte[] bytes = body.getBytes(StandardCharsets.UTF_8);
        exchange.getResponseHeaders().set("Content-Type", "application/json");
        exchange.sendResponseHeaders(status, bytes.length);
        try (OutputStream out = exchange.getResponseBody()) {
            out.write(bytes);
        }
    }

    @Override
    public void close() {
        server.stop(0);
    }
}
