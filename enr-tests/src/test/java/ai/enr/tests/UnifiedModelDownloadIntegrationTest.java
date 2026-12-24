package ai.enr.tests;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.EnrManager;
import ai.enr.server.EnrServer;
import ai.enr.server.EnrWebServer;
import com.sun.net.httpserver.HttpServer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Unified ENR native acquisition over real HTTP with provider isolation:
 * discovery/preview, one logical download of all shards, native registration
 * under workspace models, no Ollama API calls during ENR acquisition, and
 * unchanged Ollama pull behavior/inventory separation.
 */
class UnifiedModelDownloadIntegrationTest {

    @TempDir
    Path tempDir;

    MockServers.OllamaMock ollama;
    HttpServer hf;
    EnrManager manager;
    EnrServer server;
    EnrWebServer web;
    HttpClient client;
    Path serveDir;
    Path shard0;
    Path shard1;
    long totalBytes;

    @BeforeEach
    void setUp() throws Exception {
        ollama = new MockServers.OllamaMock();
        ollama.installed.add("llama3:8b");
        ollama.pullScript = MockServers.OllamaMock.standardPullScript("qwen3-vl:30b",
                "sha256:aaaa1111aaaa1111aaaa", "sha256:bbbb2222bbbb2222bbbb");
        serveDir = tempDir.resolve("hf-serve");
        TestGgufFactory.TwoShards shards = TestGgufFactory.twoShards(serveDir, "UD-Q4_K_M");
        shard0 = shards.shard0();
        shard1 = shards.shard1();
        totalBytes = Files.size(shard0) + Files.size(shard1);
        String p0 = "UD-Q4_K_M/" + shard0.getFileName();
        String p1 = "UD-Q4_K_M/" + shard1.getFileName();
        String q0 = "Q8_0/tiny-Q8_0-00001-of-00002.gguf";
        String q1 = "Q8_0/tiny-Q8_0-00002-of-00002.gguf";
        Map<String, byte[]> bytes = new LinkedHashMap<>();
        bytes.put(p0, Files.readAllBytes(shard0));
        bytes.put(p1, Files.readAllBytes(shard1));
        bytes.put(q0, Files.readAllBytes(shard0));
        bytes.put(q1, Files.readAllBytes(shard1));
        hf = MockServers.huggingFaceServer(List.of(p0, p1, q0, q1), bytes,
                new java.util.concurrent.atomic.AtomicReference<>());

        JsonObject providers = new JsonObject();
        providers.put("ollama.endpoint", ollama.baseUrl());
        providers.put("ollama.connect_timeout_ms", 2000);
        providers.put("ollama.read_timeout_ms", 2000);
        EnrConfig config = EnrConfig.builder()
                .host("127.0.0.1").port(0)
                .dataDir(tempDir.resolve("data"))
                .modelsDir(tempDir.resolve("models"))
                .logDir(tempDir.resolve("logs"))
                .ollamaModelsDir(tempDir.resolve("ollama-models"))
                .modelProviders(providers)
                .huggingFaceApiUrl("http://127.0.0.1:" + hf.getAddress().getPort())
                .huggingFaceToken("")
                .build();
        manager = new EnrManager(config);
        server = new EnrServer(manager, "127.0.0.1", 0);
        web = new EnrWebServer(manager, "127.0.0.1", 0, "127.0.0.1", 0);
        server.start();
        web.start();
        client = HttpClient.newHttpClient();
        // Let the pre-existing backend monitor's one-shot startup Ollama probe
        // settle so acquisition isolation asserts compare against a stable base.
        long probeDeadline = System.currentTimeMillis() + 3000;
        int last = ollama.totalRequests.get();
        while (System.currentTimeMillis() < probeDeadline) {
            Thread.sleep(60);
            int now = ollama.totalRequests.get();
            if (now == last && now >= 1) {
                break;
            }
            last = now;
        }
    }

    @AfterEach
    void tearDown() {
        if (web != null) web.close();
        if (server != null) server.close();
        if (manager != null) manager.close();
        if (hf != null) hf.stop(0);
        if (ollama != null) ollama.close();
    }

    private String api() {
        return "http://127.0.0.1:" + server.port();
    }

    private String webBase() {
        return "http://127.0.0.1:" + web.port();
    }

    private HttpResponse<String> get(String url) throws Exception {
        return client.send(HttpRequest.newBuilder(URI.create(url)).GET().build(),
                HttpResponse.BodyHandlers.ofString());
    }

    private HttpResponse<String> post(String url, String body) throws Exception {
        return client.send(HttpRequest.newBuilder(URI.create(url))
                        .header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString(body)).build(),
                HttpResponse.BodyHandlers.ofString());
    }

    private JsonObject awaitModelTerminal(String jobId, long timeoutMs) throws Exception {
        long deadline = System.currentTimeMillis() + timeoutMs;
        JsonObject status = null;
        while (System.currentTimeMillis() < deadline) {
            HttpResponse<String> r = get(api() + "/api/v1/models/downloads/"
                    + java.net.URLEncoder.encode(jobId, java.nio.charset.StandardCharsets.UTF_8));
            if (r.statusCode() != 200) {
                fail("download status failed: " + r.statusCode() + " " + r.body());
            }
            status = Json.parseObject(r.body());
            String s = status.getString("status", "");
            if ("COMPLETED".equals(s) || "FAILED".equals(s) || "CANCELLED".equals(s)) {
                return status;
            }
            Thread.sleep(40);
        }
        return status;
    }

    @Test
    void enrNativeDiscoveryDownloadRegistrationAndOllamaIsolation() throws Exception {
        HttpResponse<String> providersRes = get(api() + "/api/v1/models/providers");
        assertEquals(200, providersRes.statusCode());
        JsonArray providers = Json.parseObject(providersRes.body()).getArray("providers");
        JsonObject enrProvider = null;
        JsonObject ollamaProvider = null;
        for (int i = 0; i < providers.size(); i++) {
            JsonObject p = providers.getObject(i);
            if ("enr".equals(p.getString("id", ""))) enrProvider = p;
            if ("ollama".equals(p.getString("id", ""))) ollamaProvider = p;
        }
        assertNotNull(enrProvider, "ENR Native provider must be registered: " + providersRes.body());
        assertNotNull(ollamaProvider, "Ollama provider must remain registered");
        assertEquals("ENR Native", enrProvider.getString("display_name", ""));
        JsonArray capArr = enrProvider.getArray("capabilities");
        java.util.Set<String> caps = new java.util.LinkedHashSet<>();
        for (int i = 0; i < capArr.size(); i++) {
            caps.add(capArr.getString(i));
        }
        assertTrue(caps.contains("MODEL_PULL"), caps.toString());
        assertTrue(caps.contains("MODEL_DISCOVERY"), caps.toString());
        assertTrue(caps.contains("MODEL_LIST"), caps.toString());
        assertTrue(caps.contains("MODEL_REMOVE"), caps.toString());

        // Distinct provider inventories from their actual registries.
        HttpResponse<String> enrInstalled0 = get(api() + "/api/v1/models/providers/enr/installed");
        assertEquals(0, Json.parseObject(enrInstalled0.body()).getArray("models").size());
        JsonObject ollamaInstalled = Json.parseObject(get(
                api() + "/api/v1/models/providers/ollama/installed").body());
        assertEquals(1, ollamaInstalled.getArray("models").size());
        assertEquals("llama3:8b", ollamaInstalled.getArray("models").getObject(0).getString("id", ""));

        // UI contains provider/source/discovery/download controls.
        HttpResponse<String> appJs = get(webBase() + "/app.js");
        assertEquals(200, appJs.statusCode());
        for (String expected : new String[]{"ENR Native", "Source type", "Hugging Face",
                "Target provider", "Ollama model identifier",
                "/api/v1/models/discover", "/api/v1/models/download", "Total download size",
                "Quantization", "Pull Model", "Download History — ENR Native and Ollama",
                "Installed Models — ", "renderInstalledProviderSection(body, \"enr\", \"ENR Native\"",
                "renderInstalledProviderSection(body, \"ollama\", \"Ollama\"",
                "Remove incomplete", "/retry", "/remove"}) {
            assertTrue(appJs.body().contains(expected), "app.js missing UI control: " + expected);
        }

        int ollamaBefore = ollama.totalRequests.get();
        String requestJson = new JsonObject()
                .put("source", "huggingface")
                .put("uri", "u/repo")
                .put("quantization", "UD-Q4_K_M")
                .put("format", "gguf")
                .put("revision", "main")
                .put("targetProvider", "enr")
                .put("targetDirectory", "models/tiny-moe-UD-Q4_K_M")
                .toString();

        // 1. Discovery preview: complete artifact size/file count/destination/adapter.
        HttpResponse<String> discover = post(api() + "/api/v1/models/discover", requestJson);
        assertEquals(200, discover.statusCode(), discover.body());
        assertTrue(discover.body().contains("resolved"), discover.body());
        // Parse resolved from body via Json (HttpResponse body is discovery object).
        JsonObject discoverObj = Json.parseObject(discover.body());
        JsonObject resolved = discoverObj.getObject("resolved");
        assertNotNull(resolved, discover.body());
        assertEquals(2, resolved.getInt("file_count", 0));
        assertEquals(totalBytes, resolved.getLong("total_bytes", -1));
        assertEquals("tiny-moe-UD-Q4_K_M", resolved.getString("destination_id", ""));
        assertEquals("huggingface", resolved.getString("source", ""));
        assertEquals("enr", discoverObj.getString("target_provider", ""));
        String destDir = discoverObj.getString("destination_directory", "");
        assertTrue(Path.of(destDir).toAbsolutePath().normalize().startsWith(
                tempDir.resolve("models").toAbsolutePath().normalize()), destDir);
        assertEquals("UD-Q4_K_M", resolved.getString("quantization", ""));
        // Discovery alone must not contact Ollama.
        assertEquals(ollamaBefore, ollama.totalRequests.get(),
                "ENR discovery must not call Ollama API");

        // 2. One logical download request acquires every required shard.
        HttpResponse<String> download = post(api() + "/api/v1/models/download", requestJson);
        assertEquals(202, download.statusCode(), download.body());
        JsonObject job = Json.parseObject(download.body());
        String jobId = job.getString("jobId", job.getString("job_id", ""));
        assertFalse(jobId.isBlank(), download.body());
        JsonObject status = awaitModelTerminal(jobId, 15000);
        assertNotNull(status);
        assertEquals("COMPLETED", status.getString("status", ""), status.toString());
        JsonObject details = status.getObject("details");
        assertNotNull(details, status.toString());
        assertEquals("REGISTERED", details.getString("registration_status", ""), details.toString());
        assertEquals("VERIFIED", details.getString("verification_status", ""), details.toString());
        assertEquals("tiny-moe-UD-Q4_K_M", details.getString("registered_id", ""));
        assertEquals("llama", details.getString("architecture", ""));
        assertFalse(details.getString("adapter_id", "").isBlank(), details.toString());
        assertEquals(2, details.getInt("total_files", -1));
        assertEquals(2, details.getInt("completed_files", -1));
        assertTrue(details.has("native_ready"));
        assertEquals("enr", details.getString("target_provider", ""));

        // 3. ENR acquisition made no Ollama API request and touched no Ollama storage.
        assertEquals(ollamaBefore, ollama.totalRequests.get(),
                "ENR acquisition must not invoke any Ollama API endpoint");
        assertEquals(0, ollama.pulledRequests, "ENR acquisition must never call Ollama /api/pull");
        assertTrue(ollama.createBodies().isEmpty(), "ENR acquisition must never call Ollama /api/create");
        Path ollamaModels = tempDir.resolve("ollama-models");
        if (Files.isDirectory(ollamaModels)) {
            try (var stream = Files.walk(ollamaModels)) {
                assertTrue(stream.noneMatch(Files::isRegularFile),
                        "ENR acquisition must not write into Ollama model storage");
            }
        }

        // 4. Files stored directly under <workspace>/models/<model-name>/ preserving shard names.
        Path modelDir = tempDir.resolve("models").resolve("tiny-moe-UD-Q4_K_M");
        assertTrue(Files.isRegularFile(modelDir.resolve(shard0.getFileName())));
        assertTrue(Files.isRegularFile(modelDir.resolve(shard1.getFileName())));
        assertTrue(Files.isRegularFile(modelDir.resolve("manifest.json")));
        var stored = manager.store().findManaged("tiny-moe-UD-Q4_K_M");
        assertNotNull(stored);
        assertEquals("u/repo", stored.manifest().metadata().getObject("acquisition")
                .getString("source_id", ""));
        assertEquals("main", stored.manifest().metadata().getObject("acquisition")
                .getString("revision", ""));
        assertTrue(manager.store().verify("tiny-moe-UD-Q4_K_M"), "all shards verify");
        assertNull(manager.runtime().models().get("tiny-moe-UD-Q4_K_M"),
                "download/registration must not auto-load the model");

        // 5. ENR inventory contains the model; Ollama inventory remains separate.
        JsonObject enrInstalled = Json.parseObject(get(
                api() + "/api/v1/models/providers/enr/installed").body());
        JsonArray enrModels = enrInstalled.getArray("models");
        assertTrue(enrInstalled.toString().contains("tiny-moe-UD-Q4_K_M"));
        synchronized (ollama.installed) {
            assertEquals(1, ollama.installed.size());
            assertFalse(ollama.installed.contains("tiny-moe-UD-Q4_K_M"));
        }

        // 6. HF/direct downloads cannot be routed through Ollama; Ollama provider rejects HF repos.
        int ollamaBeforeReject = ollama.totalRequests.get();
        HttpResponse<String> hfToOllama = post(api() + "/api/v1/models/download",
                new JsonObject().put("source", "huggingface").put("uri", "u/repo")
                        .put("quantization", "UD-Q4_K_M").put("targetProvider", "ollama")
                        .toString());
        assertEquals(400, hfToOllama.statusCode(), hfToOllama.body());
        HttpResponse<String> hfViaOllamaPull = post(api() + "/api/v1/models/providers/ollama/pull",
                new JsonObject().put("model", "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M").toString());
        assertEquals(400, hfViaOllamaPull.statusCode(), hfViaOllamaPull.body());
        HttpResponse<String> ollamaToEnr = post(api() + "/api/v1/models/download",
                new JsonObject().put("source", "ollama").put("uri", "qwen3-vl:30b")
                        .put("targetProvider", "enr").toString());
        assertEquals(400, ollamaToEnr.statusCode(), ollamaToEnr.body());
        HttpResponse<String> hfToOllamaProvider = post(api() + "/api/v1/models/providers/enr/pull",
                new JsonObject().put("model", "qwen3-vl:30b")
                        .put("source", "ollama").put("targetProvider", "enr").toString());
        assertEquals(400, hfToOllamaProvider.statusCode(), hfToOllamaProvider.body());
        assertEquals(ollamaBeforeReject, ollama.totalRequests.get(),
                "rejected cross-provider routing must not reach Ollama");

        // 7. Path traversal / escape destination rejected.
        HttpResponse<String> escape = post(api() + "/api/v1/models/download",
                new JsonObject().put("source", "huggingface").put("uri", "u/repo")
                        .put("quantization", "UD-Q4_K_M").put("targetProvider", "enr")
                        .put("targetDirectory", "../outside").toString());
        assertEquals(400, escape.statusCode(), escape.body());
        assertFalse(Files.exists(tempDir.resolve("outside")));

        // 8. Existing Ollama pull still works and does not register in ENR ModelStore.
        HttpResponse<String> ollamaPull = post(api() + "/api/v1/models/providers/ollama/pull",
                new JsonObject().put("model", "qwen3-vl:30b").toString());
        assertEquals(202, ollamaPull.statusCode(), ollamaPull.body());
        String ollamaJob = Json.parseObject(ollamaPull.body())
                .getString("jobId", Json.parseObject(ollamaPull.body()).getString("job_id", ""));
        JsonObject ollamaStatus = awaitModelTerminal(ollamaJob, 8000);
        assertEquals("COMPLETED", ollamaStatus.getString("status", ""), ollamaStatus.toString());
        assertEquals(1, ollama.pulledRequests, "Ollama pull must use Ollama /api/pull");
        assertNull(manager.store().findManaged("qwen3-vl:30b"),
                "Ollama pulls must not auto-register in ENR native ModelStore");
        boolean enrHasModel = false;
        for (int i = 0; i < enrModels.size(); i++) {
            if ("tiny-moe-UD-Q4_K_M".equals(enrModels.getObject(i).getString("id", ""))) {
                enrHasModel = true;
            }
        }
        assertTrue(enrHasModel && enrModels.size() == 1, enrInstalled.toString());

        // Cancel route is present for both DELETE and POST /cancel.
        HttpResponse<String> cancelUnknown = post(api() + "/api/v1/models/downloads/nope/cancel", "{}");
        assertEquals(404, cancelUnknown.statusCode(), cancelUnknown.body());
    }

    @Test
    void providerOwnershipPersistsAcrossManagerRestart() throws Exception {
        String requestJson = new JsonObject()
                .put("source", "huggingface")
                .put("uri", "u/repo")
                .put("quantization", "UD-Q4_K_M")
                .put("format", "gguf")
                .put("revision", "main")
                .put("targetProvider", "enr")
                .put("targetDirectory", "models/restart-owned")
                .toString();
        HttpResponse<String> download = post(api() + "/api/v1/models/download", requestJson);
        assertEquals(202, download.statusCode(), download.body());
        JsonObject job = Json.parseObject(download.body());
        String jobId = job.getString("jobId", job.getString("job_id", ""));
        JsonObject status = awaitModelTerminal(jobId, 15000);
        assertEquals("COMPLETED", status.getString("status", ""), status.toString());

        EnrManager restarted = new EnrManager(manager.config());
        try {
            assertNotNull(restarted.store().findManaged("restart-owned"),
                    "ENR native registration must survive restart");
            assertTrue(restarted.modelManagement().listInstalledModels("enr").stream()
                    .anyMatch(m -> m.id().equals("restart-owned")));
            assertFalse(restarted.modelManagement().listInstalledModels("ollama").stream()
                    .anyMatch(m -> m.id().equals("restart-owned")),
                    "ENR model must not appear in Ollama inventory after restart");
            assertTrue(restarted.modelManagement().listInstalledModels("ollama").stream()
                    .anyMatch(m -> m.id().equals("llama3:8b")));
            Path ollamaModels = tempDir.resolve("ollama-models");
            if (Files.isDirectory(ollamaModels)) {
                try (var walk = Files.walk(ollamaModels)) {
                    assertTrue(walk.noneMatch(Files::isRegularFile),
                            "restart must not create Ollama model storage from ENR ownership");
                }
            }
            assertNull(restarted.runtime().models().get("restart-owned"),
                    "restart must not auto-load a downloaded model");
        } finally {
            restarted.close();
        }
    }

    @Test
    void ambiguousDiscoveryAndDownloadRequireExplicitVariantSelection() throws Exception {
        int ollamaBefore = ollama.totalRequests.get();
        JsonObject ambiguous = new JsonObject()
                .put("source", "huggingface")
                .put("uri", "u/repo")
                .put("format", "gguf")
                .put("revision", "main")
                .put("targetProvider", "enr");
        HttpResponse<String> discover = post(api() + "/api/v1/models/discover",
                ambiguous.toString());
        assertEquals(200, discover.statusCode(), discover.body());
        JsonObject preview = Json.parseObject(discover.body());
        assertEquals(Boolean.TRUE, preview.getBoolean("requires_selection", false),
                discover.body());
        assertEquals(2, preview.getArray("variants").size(), discover.body());
        assertNull(preview.get("resolved"), discover.body());

        HttpResponse<String> download = post(api() + "/api/v1/models/download",
                ambiguous.toString());
        assertEquals(409, download.statusCode(), download.body());
        assertTrue(download.body().contains("SELECTION_REQUIRED"), download.body());
        assertTrue(download.body().contains("UD-Q4_K_M"), download.body());
        assertTrue(download.body().contains("Q8_0"), download.body());
        assertEquals(0, Json.parseObject(get(api() + "/api/v1/models/providers/enr/installed").body())
                .getArray("models").size(), "no partial model registered before selection");
        assertEquals(ollamaBefore, ollama.totalRequests.get(),
                "selection validation must not contact Ollama");
    }

    @Test
    void enrProviderRoutePullUsesNativeAcquisitionWithSingleLogicalUri() throws Exception {
        int ollamaBefore = ollama.totalRequests.get();
        HttpResponse<String> pull = post(api() + "/api/v1/models/providers/enr/pull",
                new JsonObject().put("model", "u/repo:UD-Q4_K_M")
                        .put("targetProvider", "enr")
                        .put("targetDirectory", "models/provider-route-model")
                        .toString());
        assertEquals(202, pull.statusCode(), pull.body());
        JsonObject job = Json.parseObject(pull.body());
        String jobId = job.getString("jobId", job.getString("job_id", ""));
        JsonObject status = awaitModelTerminal(jobId, 15000);
        assertEquals("COMPLETED", status.getString("status", ""), status.toString());
        JsonObject details = status.getObject("details");
        assertEquals("provider-route-model", details.getString("registered_id", ""));
        assertNotNull(manager.store().findManaged("provider-route-model"));
        assertEquals(ollamaBefore, ollama.totalRequests.get(),
                "ENR provider pull must not contact Ollama");
        assertEquals(0, ollama.pulledRequests);
    }
}
