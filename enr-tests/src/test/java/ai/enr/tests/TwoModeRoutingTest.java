package ai.enr.tests;

import ai.enr.core.io.Hashing;
import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.EnrManager;
import ai.enr.manager.provider.ChatMessage;
import ai.enr.manager.router.ModelRouteException;
import ai.enr.manager.router.RoutingDecision;
import ai.enr.manager.store.ModelManifest;
import ai.enr.server.EnrServer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Two operating modes and deterministic routing: ENR native (priority 1),
 * Ollama proxy (priority 2), other configured providers (priority 3), and
 * explicit unavailable errors (priority 4). Uses a mock Ollama server with
 * request counters so native and proxy paths can be proven disjoint.
 */
class TwoModeRoutingTest {

    private static final Path FIXTURES =
            Path.of("../enr-model-loader/src/test/resources/models").toAbsolutePath();

    @TempDir
    Path tempDir;

    private final List<AutoCloseable> closables = new ArrayList<>();
    private final HttpClient http = HttpClient.newBuilder()
            .connectTimeout(java.time.Duration.ofSeconds(5)).build();

    private MockServers.OllamaMock ollama;
    private EnrManager manager;
    private EnrServer server;
    private String base;

    @AfterEach
    void tearDown() {
        for (int i = closables.size() - 1; i >= 0; i--) {
            try {
                closables.get(i).close();
            } catch (Exception ignored) {
            }
        }
        closables.clear();
    }

    private void boot(boolean ollamaAvailable, List<String> ollamaModels, int timeoutSeconds)
            throws Exception {
        bootPolicy(ollamaAvailable, ollamaModels, timeoutSeconds, "AUTO", false);
    }

    private void bootPolicy(boolean ollamaAvailable, List<String> ollamaModels, int timeoutSeconds,
                            String providerMode, boolean allowProviderFallback) throws Exception {
        ollama = new MockServers.OllamaMock();
        ollama.available = ollamaAvailable;
        ollama.installed.addAll(ollamaModels);
        closables.add(ollama);
        JsonObject providers = new JsonObject();
        providers.put("ollama.endpoint", ollama.baseUrl());
        String sub = "boot" + closables.size();
        EnrConfig config = EnrConfig.builder()
                .host("127.0.0.1")
                .port(0)
                .dataDir(tempDir.resolve(sub).resolve("data"))
                .modelsDir(tempDir.resolve(sub).resolve("models"))
                .logDir(tempDir.resolve(sub).resolve("logs"))
                .ollamaModelsDir(tempDir.resolve(sub).resolve("ollama-models"))
                .modelProviders(providers)
                .preferredBackend("cpu")
                .defaultMaxTokens(8)
                .requestTimeoutSeconds(timeoutSeconds)
                .providerMode(providerMode)
                .allowProviderFallback(allowProviderFallback)
                .build();
        manager = new EnrManager(config);
        closables.add(manager);
        server = new EnrServer(manager, "127.0.0.1", 0);
        server.start();
        closables.add(server);
        base = "http://127.0.0.1:" + server.port();
        manager.backendManager().probe();
    }

    private void boot(boolean ollamaAvailable, List<String> ollamaModels) throws Exception {
        boot(ollamaAvailable, ollamaModels, 15);
    }

    private Path importTinyEvo(String id) throws Exception {
        manager.store().importModel(FIXTURES.resolve("tiny-evo.gguf"), id);
        return manager.store().modelFile(id);
    }

    private String writeOllamaStoreModel(String name, String tag, byte[] bytes) throws Exception {
        Path ollamaDir = manager.config().ollamaModelsDir();
        Path manifests = ollamaDir.resolve("manifests/registry.ollama.ai/library/" + name);
        Path blobs = ollamaDir.resolve("blobs");
        Files.createDirectories(manifests);
        Files.createDirectories(blobs);
        String digest = Hashing.sha256Hex(bytes);
        Files.write(blobs.resolve("sha256-" + digest), bytes);
        Files.writeString(manifests.resolve(tag),
                "{\"schemaVersion\":2,\"layers\":[{\"mediaType\":\"application/vnd.ollama.image.model\","
                        + "\"digest\":\"sha256:" + digest + "\",\"size\":" + bytes.length + "}]}");
        return digest;
    }

    private void writeNativeManifest(String id, String source, String fileName, byte[] bytes)
            throws Exception {
        Path dir = manager.config().modelsDir().resolve(id);
        Files.createDirectories(dir);
        String digest = "";
        long size = 0;
        if (bytes != null) {
            Files.write(dir.resolve(fileName), bytes);
            digest = Hashing.sha256Hex(bytes);
            size = bytes.length;
        }
        ModelManifest manifest = ModelManifest.of(id, fileName, "gguf", digest, size, source,
                System.currentTimeMillis(), dir);
        manifest.write();
    }

    private JsonObject chat(String model, EnrManager.ChatOptions options) {
        return manager.chat(model, List.of(ChatMessage.of("user", "hi")), options);
    }

    private JsonObject chat(String model) {
        return chat(model, EnrManager.ChatOptions.defaults());
    }

    private HttpResponse<String> post(String path, String body) throws Exception {
        return http.send(HttpRequest.newBuilder()
                        .uri(URI.create(base + path))
                        .header("Content-Type", "application/json")
                        .header("Origin", "http://localhost:28880")
                        .POST(HttpRequest.BodyPublishers.ofString(body)).build(),
                HttpResponse.BodyHandlers.ofString());
    }

    private JsonArray modelsList() throws Exception {
        HttpResponse<String> response = http.send(HttpRequest.newBuilder()
                        .uri(URI.create(base + "/api/v1/catalog/models")).GET().build(),
                HttpResponse.BodyHandlers.ofString());
        assertEquals(200, response.statusCode(), response.body());
        return Json.parseObject(response.body()).getArray("models");
    }

    private JsonObject findModel(JsonArray models, String id) {
        for (int i = 0; i < models.size(); i++) {
            JsonObject m = models.getObject(i);
            if (id.equals(m.getString("id", ""))) {
                return m;
            }
        }
        return null;
    }

    // ------------------------------------------------------------ four matrix cells

    @Test
    void nativeOnlyRoutesToEnrNativeAndNeverCallsOllama() throws Exception {
        boot(true, List.of("some-other:latest"));
        importTinyEvo("enr-native-model");

        JsonObject result = chat("enr-native-model");
        assertFalse(result.has("error"), result.toString());
        assertEquals("ENR_NATIVE", result.getString("backend", ""));
        assertTrue(result.getBoolean("local", false));
        assertEquals("enr-native-model", result.getString("canonical_model", ""));
        assertEquals(0, ollama.chatCalls, "native inference must not call Ollama");
        assertNotNull(manager.runtime().models().get("enr-native-model"));
    }

    @Test
    void ollamaOnlyRoutesToOllamaProxyWithoutNativeLoad() throws Exception {
        boot(true, List.of("llama3:8b"));
        ollama.chatContent = "proxied-ollama-text";

        JsonObject result = chat("llama3:8b");
        assertFalse(result.has("error"), result.toString());
        assertEquals("OLLAMA_PROXY", result.getString("backend", ""));
        assertFalse(result.getBoolean("local", true));
        assertEquals("proxied-ollama-text", result.getString("content", ""));
        assertEquals("ollama", result.getString("provider", ""));
        assertEquals(1, ollama.chatCalls, "Ollama-only model must be forwarded to Ollama");
        assertNull(manager.runtime().models().get("llama3:8b"),
                "Ollama-only model must not be loaded into the native runtime");
        assertNull(manager.store().find("llama3:8b"));
    }

    @Test
    void storeDiscoveredOllamaModelWithoutNativeRegistrationIsProxied() throws Exception {
        boot(true, List.of("catalog-ollama:latest"));
        // Discovered in Ollama's model directory (source ollama-registry), not ENR native.
        writeOllamaStoreModel("catalog-ollama", "latest", "content-a".getBytes(StandardCharsets.UTF_8));
        assertNotNull(manager.store().find("catalog-ollama:latest"));
        assertEquals("ollama-registry", manager.store().find("catalog-ollama:latest").manifest().source());

        JsonObject result = chat("catalog-ollama:latest");
        assertFalse(result.has("error"), result.toString());
        assertEquals("OLLAMA_PROXY", result.getString("backend", ""));
        assertEquals(1, ollama.chatCalls);
        assertNull(manager.runtime().models().get("catalog-ollama:latest"));
    }

    @Test
    void bothRegisteredRoutesToEnrNativeAndOllamaIsNotCalled() throws Exception {
        boot(true, List.of("tiny-evo"));
        importTinyEvo("tiny-evo");

        JsonObject result = chat("tiny-evo");
        assertFalse(result.has("error"), result.toString());
        assertEquals("ENR_NATIVE", result.getString("backend", ""));
        assertTrue(result.getBoolean("local", false));
        assertEquals(0, ollama.chatCalls, "duplicate registration must stay native");
        assertNotNull(manager.runtime().models().get("tiny-evo"));

        JsonObject entry = findModel(modelsList(), "tiny-evo");
        assertNotNull(entry);
        assertEquals("both", entry.getString("registration", ""));
        assertEquals("ENR_NATIVE", entry.getString("selected_backend", ""));
        assertTrue(entry.getBoolean("native_priority", false));
        assertTrue(entry.getBoolean("duplicate_in_ollama", false));
    }

    @Test
    void neitherRegisteredFailsExplicitlyWithoutProviderInvocation() throws Exception {
        boot(true, List.of("something:latest"));
        ModelRouteException e = assertThrows(ModelRouteException.class, () -> chat("missing-model"));
        assertEquals(404, e.status());
        assertEquals(RoutingDecision.Backend.UNAVAILABLE, e.decision().backend());
        assertEquals(0, ollama.chatCalls);

        HttpResponse<String> response = post("/api/v1/chat",
                "{\"model\":\"missing-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
        assertEquals(404, response.statusCode(), response.body());
        JsonObject body = Json.parseObject(response.body());
        assertEquals("UNAVAILABLE", body.getString("backend", ""));
        assertEquals(0, ollama.chatCalls);
    }

    // ------------------------------------------------------------ identity / duplicates

    @Test
    void digestAliasResolvesToEnrNativeRegistration() throws Exception {
        boot(false, List.of());
        importTinyEvo("enr-tiny");
        byte[] blob = Files.readAllBytes(FIXTURES.resolve("tiny-evo.gguf"));
        writeOllamaStoreModel("alias-model", "latest", blob);

        RoutingDecision decision = manager.resolveRouting("alias-model:latest");
        assertEquals(RoutingDecision.Backend.ENR_NATIVE, decision.backend());
        assertEquals("enr-tiny", decision.canonicalModelId(),
                "the ENR native registration sharing the artifact digest is the canonical id");
        assertTrue(decision.reason().contains("digest"));

        JsonObject result = chat("alias-model:latest");
        assertFalse(result.has("error"), result.toString());
        assertEquals("ENR_NATIVE", result.getString("backend", ""));
        assertNotNull(manager.runtime().models().get("enr-tiny"));
        assertEquals(0, ollama.chatCalls);
    }

    @Test
    void sameNameDifferentQuantizationResolvesByExactIdentity() throws Exception {
        boot(true, List.of("quant-model:latest"));
        importTinyEvo("quant-model");
        // Different artifact bytes in Ollama => a different model identity under the tag.
        writeOllamaStoreModel("quant-model", "latest",
                "different-artifact".getBytes(StandardCharsets.UTF_8));

        RoutingDecision ollamaTag = manager.resolveRouting("quant-model:latest");
        assertEquals(RoutingDecision.Backend.OLLAMA_PROXY, ollamaTag.backend());
        assertEquals("quant-model:latest", ollamaTag.canonicalModelId());

        RoutingDecision nativeBare = manager.resolveRouting("quant-model");
        assertEquals(RoutingDecision.Backend.ENR_NATIVE, nativeBare.backend());
        assertEquals("quant-model", nativeBare.canonicalModelId());

        JsonObject proxied = chat("quant-model:latest");
        assertEquals("OLLAMA_PROXY", proxied.getString("backend", ""));
        assertEquals(1, ollama.chatCalls);
        assertNull(manager.runtime().models().get("quant-model:latest"));
    }

    @Test
    void defaultOllamaTagIsResolvedDeterministically() throws Exception {
        boot(true, List.of("llama3:latest"));
        JsonObject result = chat("llama3");
        assertEquals("OLLAMA_PROXY", result.getString("backend", ""));
        assertEquals("llama3:latest", result.getString("model", ""));
        assertEquals(1, ollama.chatCalls);
        JsonObject sent = Json.parseObject(ollama.chatRequests.get(0));
        assertEquals("llama3:latest", sent.getString("model", ""));
    }

    @Test
    void staleEnrRegistrationIsExplicit() throws Exception {
        boot(false, List.of());
        writeNativeManifest("stale-native", "import", "stale.gguf", null);

        ModelRouteException e = assertThrows(ModelRouteException.class, () -> chat("stale-native"));
        assertEquals(RoutingDecision.Backend.UNAVAILABLE, e.decision().backend());
        assertTrue(e.getMessage().contains("missing"), e.getMessage());
        assertTrue(e.decision().enrRegistered());
        assertFalse(e.decision().enrArtifactPresent());
        assertEquals(0, ollama.chatCalls);
    }

    @Test
    void staleEnrRegistrationWithOllamaRegistrationRequiresExplicitFallbackPolicy() throws Exception {
        boot(true, List.of("stale-both"));
        writeNativeManifest("stale-both", "import", "stale.gguf", null);

        ModelRouteException e = assertThrows(ModelRouteException.class, () -> chat("stale-both"));
        assertEquals(404, e.status());
        assertEquals(RoutingDecision.Backend.UNAVAILABLE, e.decision().backend());
        assertTrue(e.decision().enrRegistered());
        assertEquals(0, ollama.chatCalls,
                "fallback must be disabled by default");
        assertNull(manager.runtime().models().get("stale-both"));
    }

    @Test
    void staleEnrRegistrationFallsBackWhenConfiguredAndRecordsDiagnostics() throws Exception {
        bootPolicy(true, List.of("stale-both"), 15, "FALLBACK", false);
        writeNativeManifest("stale-both", "import", "stale.gguf", null);
        ollama.chatContent = "fallback-text";

        JsonObject result = chat("stale-both");
        assertEquals("OLLAMA_PROXY", result.getString("backend", ""));
        assertEquals("fallback-text", result.getString("content", ""));
        assertTrue(result.getBoolean("enr_registered", false));
        assertTrue(result.getBoolean("fallback", false), result.toString());
        assertTrue(result.getString("fallback_reason", "").contains("fallback"),
                result.toString());
        assertNotNull(result.getString("original_error", null));
        assertEquals("ollama", result.getString("selected_provider", ""));
        assertEquals("FALLBACK", result.getString("requested_provider_mode", ""));
        assertEquals(1, ollama.chatCalls);
    }

    @Test
    void explicitProviderModeOllamaForcesProxyWithoutLoadingNative() throws Exception {
        boot(true, List.of("tiny-evo"));
        importTinyEvo("tiny-evo");
        ollama.chatContent = "forced-proxy";
        EnrManager.ChatOptions options = new EnrManager.ChatOptions(
                8, null, null, null, null, null, List.of(), false, null, null, "OLLAMA");

        JsonObject result = manager.chat("tiny-evo",
                List.of(ChatMessage.of("user", "hi")), options);
        assertEquals("OLLAMA_PROXY", result.getString("backend", ""));
        assertEquals("forced-proxy", result.getString("content", ""));
        assertEquals("ollama", result.getString("provider", ""));
        assertEquals(1, ollama.chatCalls);
        assertNull(manager.runtime().models().get("tiny-evo"),
                "OLLAMA mode must not load the native runtime");
    }

    @Test
    void explicitProviderModeNativeRejectsUnknownNativeWithoutOllamaCall() throws Exception {
        boot(true, List.of("llama3:8b"));
        EnrManager.ChatOptions options = new EnrManager.ChatOptions(
                8, null, null, null, null, null, List.of(), false, null, null, "ENR_NATIVE");

        ModelRouteException e = assertThrows(ModelRouteException.class,
                () -> manager.chat("llama3:8b", List.of(ChatMessage.of("user", "hi")), options));
        assertEquals(404, e.status());
        assertEquals(0, ollama.chatCalls,
                "strict ENR_NATIVE mode must never invoke Ollama");
    }

    @Test
    void autoModeFallbackEnabledFallsBackOnNativeCapabilityFailure() throws Exception {
        bootPolicy(true, List.of("broken-native"), 15, "AUTO", true);
        writeNativeManifest("broken-native", "import", "broken.gguf",
                "not a gguf artifact".getBytes(StandardCharsets.UTF_8));
        ollama.chatContent = "fallback-after-native-failure";

        JsonObject result = chat("broken-native");
        assertEquals("OLLAMA_PROXY", result.getString("backend", ""));
        assertEquals("fallback-after-native-failure", result.getString("content", ""));
        assertTrue(result.getBoolean("fallback", false));
        assertTrue(result.getString("original_error", "").contains("not executable"),
                result.toString());
        assertEquals("AUTO", result.getString("requested_provider_mode", ""));
        assertEquals(1, ollama.chatCalls);
    }

    @Test
    void streamingFallbackBeforeAnyContentUsesOllamaWithoutDuplicateOutput() throws Exception {
        bootPolicy(true, List.of("broken-native"), 15, "AUTO", true);
        writeNativeManifest("broken-native", "import", "broken.gguf",
                "not a gguf artifact".getBytes(StandardCharsets.UTF_8));
        ollama.chatContent = "stream-fallback";

        List<JsonObject> chunks = new ArrayList<>();
        manager.chatStream("broken-native", List.of(ChatMessage.of("user", "hi")),
                new EnrManager.ChatOptions(8, null, null, null, null, null, List.of(), true, null, null, "AUTO"),
                chunks::add);

        StringBuilder content = new StringBuilder();
        JsonObject last = null;
        for (JsonObject chunk : chunks) {
            if (!chunk.getBoolean("done", false)) content.append(chunk.getString("content", ""));
            else last = chunk;
        }
        assertEquals("stream-fallback", content.toString());
        assertNotNull(last);
        assertEquals("OLLAMA_PROXY", last.getString("backend", ""));
        assertTrue(last.getBoolean("fallback", false), last.toString());
        assertEquals(1, ollama.chatCalls);
    }

    @Test
    void nativeCapabilityFailureNeverFallsBackToOllama() throws Exception {
        boot(true, List.of("broken-native"));
        writeNativeManifest("broken-native", "import", "broken.gguf",
                "not a gguf artifact".getBytes(StandardCharsets.UTF_8));

        ModelRouteException e = assertThrows(ModelRouteException.class, () -> chat("broken-native"));
        assertEquals(422, e.status());
        assertEquals(RoutingDecision.Backend.ENR_NATIVE, e.decision().backend());
        assertTrue(e.getMessage().contains("not executable") || e.getMessage().contains("GGUF")
                        || e.getMessage().contains("bad magic"),
                e.getMessage());
        assertEquals(0, ollama.chatCalls,
                "a registered ENR native model must never fall back to Ollama");

        HttpResponse<String> response = post("/api/v1/chat",
                "{\"model\":\"broken-native\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
        assertEquals(422, response.statusCode(), response.body());
        JsonObject body = Json.parseObject(response.body());
        assertEquals("ENR_NATIVE", body.getString("backend", ""));
        assertNotNull(body.getObject("error"));
        assertEquals(0, ollama.chatCalls);
    }

    // ------------------------------------------------------------ proxy parameters / streaming

    @Test
    void ollamaProxyPreservesGenerationParametersAndHistory() throws Exception {
        boot(true, List.of("llama3:8b"));
        List<ChatMessage> messages = List.of(
                ChatMessage.of("system", "be terse"),
                ChatMessage.of("user", "first"),
                ChatMessage.of("assistant", "ok"),
                ChatMessage.of("user", "second"));
        EnrManager.ChatOptions options = new EnrManager.ChatOptions(
                11, 0.35f, 0.8f, 17, 1.2f, 123L, List.of("STOP1", "STOP2"), false, null, 4096);

        JsonObject result = manager.chat("llama3:8b", messages, options);
        assertFalse(result.has("error"), result.toString());
        assertEquals("OLLAMA_PROXY", result.getString("backend", ""));
        assertEquals(1, ollama.chatCalls);

        JsonObject sent = Json.parseObject(ollama.chatRequests.get(0));
        assertEquals("llama3:8b", sent.getString("model", ""));
        assertFalse(sent.getBoolean("stream", true));
        JsonArray sentMessages = sent.getArray("messages");
        assertEquals(4, sentMessages.size());
        assertEquals("system", sentMessages.getObject(0).getString("role", ""));
        assertEquals("be terse", sentMessages.getObject(0).getString("content", ""));
        assertEquals("assistant", sentMessages.getObject(2).getString("role", ""));
        assertEquals("second", sentMessages.getObject(3).getString("content", ""));
        JsonObject opts = sent.getObject("options");
        assertNotNull(opts);
        assertEquals(11, opts.getInt("num_predict", 0));
        assertEquals(0.35f, opts.getFloat("temperature", 0f), 1e-4f);
        assertEquals(0.8f, opts.getFloat("top_p", 0f), 1e-4f);
        assertEquals(17, opts.getInt("top_k", 0));
        assertEquals(1.2f, opts.getFloat("repeat_penalty", 0f), 1e-4f);
        assertEquals(123L, opts.getLong("seed", 0));
        assertEquals(4096, opts.getInt("num_ctx", 0));
        JsonArray stop = opts.getArray("stop");
        assertEquals(2, stop.size());
        assertEquals("STOP1", stop.getString(0));
        assertEquals("STOP2", stop.getString(1));
    }

    @Test
    void ollamaProxyStreamsViaChatStream() throws Exception {
        boot(true, List.of("llama3:8b"));
        ollama.chatContent = "streamed-ollama";

        List<JsonObject> chunks = new ArrayList<>();
        manager.chatStream("llama3:8b",
                List.of(ChatMessage.of("user", "hi")),
                new EnrManager.ChatOptions(8, null, null, null, null, null, List.of(), true, null, null),
                chunks::add);

        assertFalse(chunks.isEmpty());
        StringBuilder content = new StringBuilder();
        JsonObject last = null;
        for (JsonObject chunk : chunks) {
            if (!chunk.getBoolean("done", false)) {
                content.append(chunk.getString("content", ""));
                assertEquals("OLLAMA_PROXY", chunk.getString("backend", ""));
            } else {
                last = chunk;
            }
        }
        assertEquals("streamed-ollama", content.toString());
        assertNotNull(last);
        assertEquals("OLLAMA_PROXY", last.getString("backend", ""));
        assertTrue(last.getBoolean("done", false));
        assertEquals("stop", last.getString("finish_reason", ""));
        assertEquals(9, last.getInt("prompt_tokens", 0));
        assertEquals(3, last.getInt("completion_tokens", 0));
        assertEquals(1, ollama.chatCalls);
        JsonObject sent = Json.parseObject(ollama.chatRequests.get(0));
        assertTrue(sent.getBoolean("stream", false));
        assertNull(manager.runtime().models().get("llama3:8b"));
    }

    @Test
    void httpSurfacesExposeBackendForNativeAndProxyModes() throws Exception {
        boot(true, List.of("llama3:8b"));
        importTinyEvo("native-model");
        ollama.chatContent = "proxy-answer";

        // Manager chat non-stream (used by the Test model dialog).
        HttpResponse<String> nativeResp = post("/api/v1/chat",
                "{\"model\":\"native-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
        assertEquals(200, nativeResp.statusCode(), nativeResp.body());
        JsonObject nativeBody = Json.parseObject(nativeResp.body());
        assertEquals("ENR_NATIVE", nativeBody.getString("backend", ""));
        assertEquals(0, ollama.chatCalls);

        HttpResponse<String> proxyResp = post("/api/v1/chat",
                "{\"model\":\"llama3:8b\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
        assertEquals(200, proxyResp.statusCode(), proxyResp.body());
        JsonObject proxyBody = Json.parseObject(proxyResp.body());
        assertEquals("OLLAMA_PROXY", proxyBody.getString("backend", ""));
        assertEquals("proxy-answer", proxyBody.getString("content", ""));
        assertEquals(1, ollama.chatCalls);

        // Manager streaming surface (Test model dialog streaming).
        HttpResponse<String> streamResp = post("/api/v1/chat",
                "{\"model\":\"llama3:8b\",\"stream\":true,"
                        + "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
        assertEquals(200, streamResp.statusCode(), streamResp.body());
        assertTrue(streamResp.body().contains("OLLAMA_PROXY"), streamResp.body());
        assertTrue(streamResp.body().contains("\"done\":true"), streamResp.body());
        assertEquals(2, ollama.chatCalls);

        // Ollama-compatible surface, non-streaming and streaming.
        HttpResponse<String> ollamaChat = post("/api/chat",
                "{\"model\":\"llama3:8b\",\"stream\":false,"
                        + "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                        + "\"options\":{\"num_ctx\":2048,\"top_k\":12,\"temperature\":0.4}}");
        assertEquals(200, ollamaChat.statusCode(), ollamaChat.body());
        JsonObject ollamaBody = Json.parseObject(ollamaChat.body());
        assertEquals("proxy-answer",
                ollamaBody.getObject("message").getString("content", ""));
        assertEquals("OLLAMA_PROXY", ollamaBody.getString("backend", ""));
        assertEquals(3, ollama.chatCalls);
        JsonObject sent = Json.parseObject(ollama.chatRequests.get(2));
        JsonObject opts = sent.getObject("options");
        assertEquals(2048, opts.getInt("num_ctx", 0));
        assertEquals(12, opts.getInt("top_k", 0));
        assertEquals(0.4f, opts.getFloat("temperature", 0f), 1e-4f);

        HttpResponse<String> ollamaStream = post("/api/chat",
                "{\"model\":\"llama3:8b\",\"stream\":true,"
                        + "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
        assertEquals(200, ollamaStream.statusCode(), ollamaStream.body());
        StringBuilder streamed = new StringBuilder();
        boolean sawDone = false;
        for (String line : ollamaStream.body().split("\n")) {
            if (line.isBlank()) {
                continue;
            }
            JsonObject frame = Json.parseObject(line);
            streamed.append(frame.getObject("message").getString("content", ""));
            if (frame.getBoolean("done", false)) {
                sawDone = true;
                assertEquals("OLLAMA_PROXY", frame.getString("backend", ""));
            }
        }
        assertTrue(sawDone);
        assertEquals("proxy-answer", streamed.toString());

        // /api/generate streaming.
        HttpResponse<String> generate = post("/api/generate",
                "{\"model\":\"llama3:8b\",\"prompt\":\"hi\",\"stream\":false}");
        assertEquals(200, generate.statusCode(), generate.body());
        JsonObject genBody = Json.parseObject(generate.body());
        assertEquals("proxy-answer", genBody.getString("response", ""));
        assertEquals("OLLAMA_PROXY", genBody.getString("backend", ""));

        // OpenAI-compatible surface (non-streaming + stream).
        HttpResponse<String> openAi = post("/v1/chat/completions",
                "{\"model\":\"llama3:8b\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                        + "\"max_tokens\":8}");
        assertEquals(200, openAi.statusCode(), openAi.body());
        assertEquals("OLLAMA_PROXY",
                openAi.headers().firstValue("X-ENR-Backend").orElse(""));
        JsonObject openAiBody = Json.parseObject(openAi.body());
        assertEquals("proxy-answer", openAiBody.getArray("choices").getObject(0)
                .getObject("message").getString("content", ""));
        assertEquals("OLLAMA_PROXY", openAiBody.getString("backend", ""));

        HttpResponse<String> openAiStream = post("/v1/chat/completions",
                "{\"model\":\"llama3:8b\",\"stream\":true,"
                        + "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":8}");
        assertEquals(200, openAiStream.statusCode(), openAiStream.body());
        assertTrue(openAiStream.body().contains("OLLAMA_PROXY"), openAiStream.body());
        assertTrue(openAiStream.body().contains("[DONE]"), openAiStream.body());

        // Native streaming exposes ENR_NATIVE and never calls Ollama.
        int callsBefore = (int) ollama.chatCalls;
        HttpResponse<String> nativeStream = post("/api/v1/chat",
                "{\"model\":\"native-model\",\"stream\":true,"
                        + "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
        assertEquals(200, nativeStream.statusCode(), nativeStream.body());
        assertTrue(nativeStream.body().contains("ENR_NATIVE"), nativeStream.body());
        assertEquals(callsBefore, ollama.chatCalls);
    }

    @Test
    void httpProviderModeSelectsOllamaAndNeverLoadsNative() throws Exception {
        boot(true, List.of("tiny-evo"));
        importTinyEvo("tiny-evo");
        ollama.chatContent = "http-forced-proxy";
        HttpResponse<String> response = post("/api/chat",
                "{\"model\":\"tiny-evo\",\"stream\":false,"
                        + "\"provider_mode\":\"OLLAMA\","
                        + "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
        assertEquals(200, response.statusCode(), response.body());
        JsonObject body = Json.parseObject(response.body());
        assertEquals("OLLAMA_PROXY", body.getString("backend", ""));
        assertEquals("http-forced-proxy", body.getObject("message").getString("content", ""));
        assertEquals("OLLAMA", body.getString("requested_provider_mode", ""));
        assertEquals(1, ollama.chatCalls);
        assertNull(manager.runtime().models().get("tiny-evo"));
    }

    @Test
    void httpProviderModeNativeRejectsProxyOnlyModelWithoutOllamaCall() throws Exception {
        boot(true, List.of("llama3:8b"));
        HttpResponse<String> response = post("/api/chat",
                "{\"model\":\"llama3:8b\",\"stream\":false,"
                        + "\"provider\":\"ENR_NATIVE\","
                        + "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
        assertEquals(404, response.statusCode(), response.body());
        assertEquals(0, ollama.chatCalls);
    }

    @Test
    void httpFallbackModeExposesFallbackTraceAndProviderIdentity() throws Exception {
        bootPolicy(true, List.of("broken-native"), 15, "AUTO", false);
        writeNativeManifest("broken-native", "import", "broken.gguf",
                "not a gguf artifact".getBytes(StandardCharsets.UTF_8));
        ollama.chatContent = "http-fallback";
        HttpResponse<String> response = post("/api/chat",
                "{\"model\":\"broken-native\",\"stream\":false,"
                        + "\"provider_mode\":\"FALLBACK\","
                        + "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
        assertEquals(200, response.statusCode(), response.body());
        JsonObject body = Json.parseObject(response.body());
        assertEquals("OLLAMA_PROXY", body.getString("backend", ""));
        assertEquals("http-fallback", body.getObject("message").getString("content", ""));
        assertEquals("FALLBACK", body.getString("requested_provider_mode", ""));
        assertEquals("ollama", body.getString("selected_provider", ""));
        assertTrue(body.getBoolean("fallback", false));
        assertNotNull(body.getString("original_error", null));
        assertEquals(1, ollama.chatCalls);
    }

    // ------------------------------------------------------------ provider priority / errors    // ------------------------------------------------------------ provider priority / errors

    @Test
    void ollamaPrecedesOtherConfiguredProvidersAndExplicitPrefixStillWorks() throws Exception {
        boot(true, List.of("shared-model"));
        var provider = MockServers.openAiProvider("sk-test", List.of("shared-model"));
        closables.add(() -> provider.stop(0));
        manager.addProvider("mock", "openai-compatible", "Mock",
                "http://127.0.0.1:" + provider.getAddress().getPort() + "/v1", "sk-test", true);

        JsonObject viaOllama = chat("shared-model");
        assertEquals("OLLAMA_PROXY", viaOllama.getString("backend", ""));
        assertEquals(1, ollama.chatCalls);

        JsonObject viaProvider = chat("mock:shared-model");
        assertEquals("OTHER_PROVIDER", viaProvider.getString("backend", ""));
        assertEquals("mock", viaProvider.getString("provider", ""));
        assertEquals("mock reply", viaProvider.getString("content", ""));
        assertEquals(1, ollama.chatCalls, "explicit provider prefix must not hit Ollama");
    }

    @Test
    void ambiguousOtherProvidersFailExplicitly() throws Exception {
        boot(false, List.of());
        var a = MockServers.openAiProvider("sk-a", List.of("shared-model"));
        var b = MockServers.openAiProvider("sk-b", List.of("shared-model"));
        closables.add(() -> a.stop(0));
        closables.add(() -> b.stop(0));
        manager.addProvider("pa", "openai-compatible", "A",
                "http://127.0.0.1:" + a.getAddress().getPort() + "/v1", "sk-a", true);
        manager.addProvider("pb", "openai-compatible", "B",
                "http://127.0.0.1:" + b.getAddress().getPort() + "/v1", "sk-b", true);

        ModelRouteException e = assertThrows(ModelRouteException.class, () -> chat("shared-model"));
        assertTrue(e.getMessage().contains("ambiguous"), e.getMessage());
        assertEquals(RoutingDecision.Backend.UNAVAILABLE, e.decision().backend());
    }

    @Test
    void ollamaErrorsAndTimeoutsArePropagatedWithProxyBackend() throws Exception {
        boot(true, List.of("llama3:8b", "llama3:latest"));
        ollama.chatStatus = 503;
        JsonObject unavailable = chat("llama3:8b");
        assertEquals("OLLAMA_PROXY", unavailable.getString("backend", ""));
        assertTrue(unavailable.has("error"));
        assertEquals(503, unavailable.getInt("error_status", 0));
        assertTrue(unavailable.getString("error", "").contains("503"),
                unavailable.getString("error", ""));

        ollama.chatStatus = 404;
        JsonObject notFound = chat("llama3:latest");
        assertEquals("OLLAMA_PROXY", notFound.getString("backend", ""));
        assertEquals(404, notFound.getInt("error_status", 0));

        ollama.chatStatus = 200;
        ollama.available = false;
        JsonObject dead = chat("llama3:8b");
        assertEquals("OLLAMA_PROXY", dead.getString("backend", ""));
        assertTrue(dead.has("error"));
        assertNull(manager.runtime().models().get("llama3:8b"));
    }

    @Test
    void ollamaProxyTimeoutReturnsGatewayTimeout() throws Exception {
        boot(true, List.of("llama3:8b"), 1);
        ollama.chatDelayMs = 1500;

        JsonObject result = chat("llama3:8b");
        assertEquals("OLLAMA_PROXY", result.getString("backend", ""));
        assertTrue(result.has("error"), result.toString());
        assertEquals(504, result.getInt("error_status", 0));
        assertTrue(result.getString("error", "").toLowerCase().contains("timed out"),
                result.getString("error", ""));
        assertNull(manager.runtime().models().get("llama3:8b"));
    }

    // ------------------------------------------------------------ listing / observability

    @Test
    void listingAndDiagnosticsExposeRoutingMetadata() throws Exception {
        boot(true, List.of("llama3:8b", "llama3:latest"));
        importTinyEvo("tiny-evo");

        JsonArray models = modelsList();
        JsonObject nativeEntry = findModel(models, "tiny-evo");
        assertNotNull(nativeEntry);
        assertEquals("enr-native", nativeEntry.getString("registration", ""));
        assertEquals("ENR_NATIVE", nativeEntry.getString("selected_backend", ""));
        assertTrue(nativeEntry.getBoolean("native_ready", false));
        assertTrue(nativeEntry.getString("architecture", "").contains("llama"));

        JsonObject ollamaEntry = findModel(models, "llama3:8b");
        assertNotNull(ollamaEntry);
        assertEquals("ollama", ollamaEntry.getString("registration", ""));
        assertEquals("OLLAMA_PROXY", ollamaEntry.getString("selected_backend", ""));
        assertFalse(ollamaEntry.getBoolean("enr_registered", true));
        assertTrue(ollamaEntry.getBoolean("ollama_registered", false));
        assertFalse(ollamaEntry.getBoolean("native_ready", true));

        // Details endpoint resolves Ollama-only models too.
        HttpResponse<String> details = http.send(HttpRequest.newBuilder()
                        .uri(URI.create(base + "/api/v1/catalog/models/llama3:8b")).GET().build(),
                HttpResponse.BodyHandlers.ofString());
        assertEquals(200, details.statusCode(), details.body());
        assertEquals("OLLAMA_PROXY",
                Json.parseObject(details.body()).getString("selected_backend", ""));

        // /v1/models and /api/tags list both modes.
        HttpResponse<String> v1 = http.send(HttpRequest.newBuilder()
                        .uri(URI.create(base + "/v1/models")).GET().build(),
                HttpResponse.BodyHandlers.ofString());
        assertTrue(v1.body().contains("tiny-evo"));
        assertTrue(v1.body().contains("llama3:8b"));
        HttpResponse<String> tags = http.send(HttpRequest.newBuilder()
                        .uri(URI.create(base + "/api/tags")).GET().build(),
                HttpResponse.BodyHandlers.ofString());
        assertTrue(tags.body().contains("tiny-evo"));
        assertTrue(tags.body().contains("llama3:8b"));

        // Perform a native request and a proxy request, then inspect diagnostics.
        chat("tiny-evo");
        chat("llama3:8b");
        HttpResponse<String> diag = http.send(HttpRequest.newBuilder()
                        .uri(URI.create(base + "/api/v1/diagnostics")).GET().build(),
                HttpResponse.BodyHandlers.ofString());
        assertEquals(200, diag.statusCode(), diag.body());
        JsonObject diagBody = Json.parseObject(diag.body());
        JsonArray routing = diagBody.getArray("routing");
        assertNotNull(routing);
        boolean sawNative = false;
        boolean sawProxy = false;
        for (int i = 0; i < routing.size(); i++) {
            JsonObject entry = routing.getObject(i);
            String backend = entry.getString("backend", "");
            if ("ENR_NATIVE".equals(backend) && "tiny-evo".equals(entry.getString("requested_model", ""))) {
                sawNative = true;
            }
            if ("OLLAMA_PROXY".equals(backend) && "tiny-evo".equals(entry.getString("requested_model", ""))) {
                fail("native model tiny-evo must never be recorded as OLLAMA_PROXY");
            }
            if ("OLLAMA_PROXY".equals(backend) && "llama3:8b".equals(entry.getString("requested_model", ""))) {
                sawProxy = true;
            }
            if ("ENR_NATIVE".equals(backend) && "llama3:8b".equals(entry.getString("requested_model", ""))) {
                fail("Ollama-only model must never be recorded as ENR_NATIVE");
            }
        }
        assertTrue(sawNative, "diagnostics must record the native decision: " + routing);
        assertTrue(sawProxy, "diagnostics must record the proxy decision: " + routing);
        JsonObject counts = diagBody.getObject("routing_counts");
        assertNotNull(counts);
        assertTrue(counts.getInt("ENR_NATIVE", 0) >= 1);
        assertTrue(counts.getInt("OLLAMA_PROXY", 0) >= 1);

        HttpResponse<String> routingEndpoint = http.send(HttpRequest.newBuilder()
                        .uri(URI.create(base + "/api/v1/routing")).GET().build(),
                HttpResponse.BodyHandlers.ofString());
        assertEquals(200, routingEndpoint.statusCode(), routingEndpoint.body());
        assertTrue(routingEndpoint.body().contains("ENR_NATIVE"));
        assertTrue(routingEndpoint.body().contains("OLLAMA_PROXY"));
    }
}
