package ai.enr.manager.download;

import ai.enr.core.json.JsonObject;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.catalog.Catalogs;
import ai.enr.manager.logs.LogBuffer;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.Executors;

import static org.junit.jupiter.api.Assertions.*;

/** Abstract model artifact resolution: single/sharded variants, size/quant selection, revisions, validation. */
class ModelArtifactResolverTest {

    @TempDir
    Path tempDir;

    HttpServer server;
    String base;
    final List<String> requests = new CopyOnWriteArrayList<>();
    ModelArtifactResolver resolver;

    private static String hex(char c) {
        return String.valueOf(c).repeat(64);
    }

    private static String fileEntry(String path, long size, String digest) {
        return "{\"type\":\"file\",\"path\":\"" + path + "\",\"size\":" + size
                + ",\"lfs\":{\"oid\":\"" + digest + "\",\"size\":" + size + "}}";
    }

    private String treeFor(String repo, String revision) {
        String lfsPrefix = revision.equals("main") ? "" : "rev-";
        if (repo.equals("u/missing")) {
            return "[" + fileEntry("Q4_K_M/m-Q4_K_M-00001-of-00003.gguf", 1000, hex('a')) + ","
                    + fileEntry("Q4_K_M/m-Q4_K_M-00003-of-00003.gguf", 3000, hex('c')) + "]";
        }
        if (repo.equals("u/invalid")) {
            return "[" + fileEntry("m-00001-of-00002.gguf", 1000, hex('a')) + ","
                    + fileEntry("m-00003-of-00002.gguf", 2000, hex('b')) + "]";
        }
        if (repo.equals("u/conflict")) {
            return "[" + fileEntry("m-00001-of-00002.gguf", 1000, hex('a')) + ","
                    + fileEntry("m-00002-of-00003.gguf", 2000, hex('b')) + "]";
        }
        if (repo.equals("u/dup")) {
            String e = fileEntry("m-00001-of-00002.gguf", 1000, hex('a'));
            return "[" + e + "," + e + "]";
        }
        if (repo.equals("u/single")) {
            return "[" + fileEntry("m-Q4_K_M.gguf", 5000, hex('d')) + "]";
        }
        return "["
                + fileEntry("UD-Q4_K_M/m-UD-Q4_K_M-00001-of-00003.gguf", 1000, hex('a')) + ","
                + fileEntry("UD-Q4_K_M/m-UD-Q4_K_M-00002-of-00003.gguf", 2000, hex('b')) + ","
                + fileEntry("UD-Q4_K_M/m-UD-Q4_K_M-00003-of-00003.gguf", 3000, hex('c')) + ","
                + fileEntry("Q4_K_M/m-Q4_K_M.gguf", 5000, hex('d')) + ","
                + fileEntry("Q8_0/m-Q8_0.gguf", 9000, hex('e')) + ","
                + fileEntry("UD-IQ1_M/m-UD-IQ1_M-00001-of-00002.gguf", 100, hex('f')) + ","
                + fileEntry("UD-IQ1_M/m-UD-IQ1_M-00002-of-00002.gguf", 200, hex('1')) + "]";
    }

    @BeforeEach
    void setUp() throws Exception {
        server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/", exchange -> {
            String path = exchange.getRequestURI().getPath();
            requests.add(exchange.getRequestMethod() + " " + path
                    + (exchange.getRequestURI().getQuery() == null ? ""
                    : "?" + exchange.getRequestURI().getQuery()));
            if (path.startsWith("/api/models/") && path.contains("/tree/")) {
                String rest = path.substring("/api/models/".length());
                int idx = rest.indexOf("/tree/");
                String repo = rest.substring(0, idx);
                String revision = rest.substring(idx + "/tree/".length());
                send(exchange, 200, treeFor(repo, revision), "application/json");
                return;
            }
            if (path.equals("/files/model.gguf")) {
                if ("HEAD".equalsIgnoreCase(exchange.getRequestMethod())) {
                    exchange.getResponseHeaders().set("Content-Length", "12345");
                    exchange.sendResponseHeaders(200, -1);
                    exchange.close();
                } else {
                    byte[] bytes = new byte[12345];
                    exchange.getResponseHeaders().set("Content-Length", String.valueOf(bytes.length));
                    exchange.sendResponseHeaders(200, bytes.length);
                    try (OutputStream out = exchange.getResponseBody()) {
                        out.write(bytes);
                    }
                }
                return;
            }
            send(exchange, 404, "{\"error\":\"not found\"}", "application/json");
        });
        server.setExecutor(Executors.newVirtualThreadPerTaskExecutor());
        server.start();
        base = "http://127.0.0.1:" + server.getAddress().getPort();
        EnrConfig config = EnrConfig.builder()
                .dataDir(tempDir.resolve("data"))
                .modelsDir(tempDir.resolve("models"))
                .logDir(tempDir.resolve("logs"))
                .huggingFaceApiUrl(base)
                .build();
        resolver = new ModelArtifactResolver(config, new Catalogs(config, new LogBuffer(16)),
                new LogBuffer(16));
    }

    @AfterEach
    void tearDown() {
        if (server != null) {
            server.stop(0);
        }
    }

    private static void send(HttpExchange exchange, int status, String body, String type)
            throws IOException {
        byte[] bytes = body.getBytes(StandardCharsets.UTF_8);
        exchange.getResponseHeaders().set("Content-Type", type);
        exchange.sendResponseHeaders(status, bytes.length);
        try (OutputStream out = exchange.getResponseBody()) {
            out.write(bytes);
        }
    }

    private ModelAcquisitionRequest request(String source, String uri, String quant) {
        return new ModelAcquisitionRequest(source, uri, "", "gguf", quant, null, null,
                "main", "enr", "", "", false);
    }

    @Test
    void parsesAbstractRequestBodyAliasesPoliciesAndWorkspace() throws Exception {
        String modelsRoot = tempDir.resolve("models").toAbsolutePath().normalize().toString();
        JsonObject body = new JsonObject();
        body.put("sourceType", "huggingface");
        body.put("sourceUri", "u/repo");
        body.put("modelName", "custom-model");
        body.put("requestedFormat", "gguf");
        body.put("requestedQuantization", "UD-Q4_K_M");
        body.put("requestedSize", "6KB");
        body.put("targetProvider", "enr");
        body.put("targetWorkspace", modelsRoot);
        body.put("overwritePolicy", "replace");
        body.put("resumePolicy", "restart");
        ModelAcquisitionRequest req = ModelAcquisitionRequest.fromJson(body);
        assertEquals("huggingface", req.source());
        assertEquals("u/repo", req.uri());
        assertEquals("custom-model", req.name());
        assertEquals("gguf", req.format());
        assertEquals("UD-Q4_K_M", req.quantization());
        assertEquals(ModelAcquisitionRequest.parseSize("6KB"), req.preferredSizeBytes());
        assertEquals("enr", req.targetProvider());
        assertEquals(modelsRoot, req.targetWorkspace());
        assertEquals("replace", req.overwritePolicy());
        assertEquals("restart", req.resumePolicy());
        JsonObject roundTrip = req.toJson();
        assertEquals("replace", roundTrip.getString("overwritePolicy", ""));
        assertEquals("restart", roundTrip.getString("resumePolicy", ""));

        ArtifactManifest m = resolver.resolve(req);
        assertEquals("custom-model", m.destinationId());
        assertEquals("replace", m.metadata().get("overwrite_policy"));
        assertEquals("restart", m.metadata().get("resume_policy"));
        assertEquals(modelsRoot, m.metadata().get("target_workspace"));
    }

    @Test
    void requestedVariantAliasSelectsMatchingVariant() throws Exception {
        JsonObject body = new JsonObject();
        body.put("sourceUri", "u/repo");
        body.put("requestedVariant", "UD-Q4_K_M");
        body.put("targetProvider", "enr");
        ArtifactManifest m = resolver.resolve(ModelAcquisitionRequest.fromJson(body));
        assertEquals("UD-Q4_K_M", m.quantization());
        assertEquals(3, m.files().size());
    }

    @Test
    void rejectsForeignTargetWorkspaceAndInvalidPolicies() {
        ModelAcquisitionRequest foreign = new ModelAcquisitionRequest("huggingface", "u/repo",
                "", "gguf", "Q4_K_M", null, null, "main", "enr", "", "", false,
                tempDir.resolve("other-workspace").toString(), "fail", "resume");
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                () -> resolver.resolve(foreign));
        assertTrue(e.getMessage().contains("outside the configured ENR workspace"), e.getMessage());
        assertThrows(IllegalArgumentException.class, () -> new ModelAcquisitionRequest(
                "huggingface", "u/repo", "", "gguf", "Q4_K_M", null, null, "main", "enr", "",
                "", false, "", "destroy", "resume"));
        assertThrows(IllegalArgumentException.class, () -> new ModelAcquisitionRequest(
                "huggingface", "u/repo", "", "gguf", "Q4_K_M", null, null, "main", "enr", "",
                "", false, "", "fail", "unknown"));
    }

    @Test
    void discoversShardedVariantAndCalculatesCompleteArtifactSize() throws Exception {
        ArtifactManifest m = resolver.resolve(request("huggingface", "u/repo", "UD-Q4_K_M"));
        assertEquals("huggingface", m.source());
        assertEquals("u/repo", m.sourceId());
        assertEquals("main", m.revision());
        assertEquals("UD-Q4_K_M", m.quantization());
        assertEquals(3, m.files().size());
        assertEquals(6000, m.totalBytes(), "total must sum all shards");
        assertEquals(1, m.files().get(0).shardIndex());
        assertEquals(3, m.files().get(0).shardCount());
        assertEquals("m-UD-Q4_K_M-00001-of-00003.gguf", m.files().get(0).fileName());
        assertTrue(m.files().get(0).url().contains("/u/repo/resolve/main/UD-Q4_K_M/"));
        assertEquals(hex('a'), m.files().get(0).digest());
        assertEquals("repo-UD-Q4_K_M", m.destinationId());
        assertTrue(m.sharded());
        assertTrue(requests.stream().anyMatch(r -> r.contains("/tree/main?recursive=true")),
                "recursive tree discovery required: " + requests);
    }

    @Test
    void quantizationEmbeddedInLogicalUriParticipatesInSelection() throws Exception {
        ModelAcquisitionRequest req = new ModelAcquisitionRequest("huggingface",
                "u/repo:UD-Q4_K_M", "", "gguf", "", null, null, "main", "enr", "", "", false);
        ArtifactManifest m = resolver.resolve(req);
        assertEquals("UD-Q4_K_M", m.quantization());
        assertEquals(3, m.files().size());
        assertEquals(6000, m.totalBytes());
    }

    @Test
    void quantizationSelectionMatchesSingleAndMultiFileVariants() throws Exception {
        ArtifactManifest single = resolver.resolve(request("huggingface", "u/repo", "Q4_K_M"));
        assertEquals(1, single.files().size());
        assertEquals(5000, single.totalBytes());
        assertEquals("m-Q4_K_M.gguf", single.files().get(0).fileName());

        ArtifactManifest iq = resolver.resolve(request("huggingface", "u/repo", "UD-IQ1_M"));
        assertEquals(2, iq.files().size());
        assertEquals(300, iq.totalBytes());
    }

    @Test
    void missingExplicitQuantizationListsAvailableVariants() throws Exception {
        IOException e = assertThrows(IOException.class,
                () -> resolver.resolve(request("huggingface", "u/repo", "Q2_K")));
        assertTrue(e.getMessage().contains("Q2_K"), e.getMessage());
        assertTrue(e.getMessage().contains("UD-Q4_K_M"), e.getMessage());
        assertTrue(e.getMessage().contains("6000"), e.getMessage());
    }

    @Test
    void preferredSizeSelectsClosestVariant() throws Exception {
        ModelAcquisitionRequest req = new ModelAcquisitionRequest("huggingface", "u/repo", "",
                "gguf", "", ModelAcquisitionRequest.parseSize("6KB"), null, "main", "enr", "",
                "", false);
        ArtifactManifest m = resolver.resolve(req);
        assertEquals("UD-Q4_K_M", m.quantization());
        assertEquals(6000, m.totalBytes());
    }

    @Test
    void maxSizeSelectsLargestVariantWithinBudget() throws Exception {
        ModelAcquisitionRequest req = new ModelAcquisitionRequest("huggingface", "u/repo", "",
                "gguf", "", null, ModelAcquisitionRequest.parseSize("6KB"), "main", "enr", "", "",
                false);
        ArtifactManifest m = resolver.resolve(req);
        assertEquals("UD-Q4_K_M", m.quantization());
        assertEquals(6000, m.totalBytes());
    }

    @Test
    void explicitQuantizationExceedingMaxSizeFailsWithAlternatives() throws Exception {
        ModelAcquisitionRequest req = new ModelAcquisitionRequest("huggingface", "u/repo", "",
                "gguf", "Q8_0", null, ModelAcquisitionRequest.parseSize("6KB"), "main", "enr",
                "", "", false);
        IOException e = assertThrows(IOException.class, () -> resolver.resolve(req));
        assertTrue(e.getMessage().contains("exceeds maxSize"), e.getMessage());
        assertTrue(e.getMessage().contains("Alternatives"), e.getMessage());
    }

    @Test
    void ambiguousRepoRequiresSelectionThroughDiscovery() throws Exception {
        ModelArtifactResolver.DiscoveryResult d =
                resolver.discover(request("huggingface", "u/repo", ""));
        assertTrue(d.requiresSelection());
        assertEquals(4, d.variants().size());
        assertNull(d.resolved());
        assertTrue(d.reason().contains("specify quantization"), d.reason());
        ModelArtifactResolver.VariantSelectionException e = assertThrows(
                ModelArtifactResolver.VariantSelectionException.class,
                () -> resolver.resolve(request("huggingface", "u/repo", "")));
        assertEquals(4, e.variants().size());

        ModelArtifactResolver.DiscoveryResult single =
                resolver.discover(request("huggingface", "u/single", ""));
        assertFalse(single.requiresSelection());
        assertEquals("Q4_K_M", single.resolved().quantization());
    }

    @Test
    void revisionChangesDiscoveryAndDownloadUrls() throws Exception {
        ModelAcquisitionRequest req = new ModelAcquisitionRequest("huggingface", "u/repo", "",
                "gguf", "UD-Q4_K_M", null, null, "rev1", "enr", "", "", false);
        ArtifactManifest m = resolver.resolve(req);
        assertEquals("rev1", m.revision());
        assertTrue(m.files().get(0).url().contains("/u/repo/resolve/rev1/UD-Q4_K_M/"),
                m.files().get(0).url());
        assertTrue(requests.stream().anyMatch(r -> r.contains("/tree/rev1?recursive=true")),
                requests.toString());
        ModelAcquisitionRequest badRev = new ModelAcquisitionRequest("huggingface", "u/repo", "",
                "gguf", "UD-Q4_K_M", null, null, "../evil", "enr", "", "", false);
        assertThrows(IllegalArgumentException.class, () -> resolver.resolve(badRev));
    }

    @Test
    void shardValidationRejectsMissingInvalidConflictingAndDuplicateShards() {
        IOException missing = assertThrows(IOException.class,
                () -> resolver.discover(request("huggingface", "u/missing", "")));
        assertTrue(missing.getMessage().contains("Missing shard 2"), missing.getMessage());

        IOException invalid = assertThrows(IOException.class,
                () -> resolver.discover(request("huggingface", "u/invalid", "")));
        assertTrue(invalid.getMessage().toLowerCase().contains("invalid shard"), invalid.getMessage());

        IOException conflict = assertThrows(IOException.class,
                () -> resolver.discover(request("huggingface", "u/conflict", "")));
        assertTrue(conflict.getMessage().contains("Inconsistent shard count"), conflict.getMessage());

        IOException dup = assertThrows(IOException.class,
                () -> resolver.discover(request("huggingface", "u/dup", "")));
        assertTrue(dup.getMessage().contains("Duplicate"), dup.getMessage());
    }

    @Test
    void unsupportedFormatIsRejectedExplicitly() {
        ModelArtifactResolver.UnsupportedFormatException e = assertThrows(
                ModelArtifactResolver.UnsupportedFormatException.class,
                () -> resolver.resolve(new ModelAcquisitionRequest("huggingface", "u/repo", "", 
                        "safetensors", "Q4_K_M", null, null, "main", "enr", "", "", false)));
        assertTrue(e.getMessage().contains("not implemented"), e.getMessage());
    }

    @Test
    void destinationTraversalIsRejected() {
        assertThrows(IllegalArgumentException.class, () -> new ModelAcquisitionRequest(
                "huggingface", "u/repo", "", "gguf", "Q4_K_M", null, null, "main", "enr",
                "../escape", "", false).destinationId());
        assertThrows(IllegalArgumentException.class, () -> new ModelAcquisitionRequest(
                "huggingface", "u/repo", "", "gguf", "Q4_K_M", null, null, "main", "enr",
                "/tmp/absolute", "", false).destinationId());
        assertThrows(IllegalArgumentException.class, () -> new ModelAcquisitionRequest(
                "huggingface", "u/repo", "", "gguf", "Q4_K_M", null, null, "main", "enr",
                "models/nested/escape", "", false).destinationId());
        assertEquals("Qwen4-35B-A3B-UD-Q4_K_M", new ModelAcquisitionRequest(
                "huggingface", "u/repo", "", "gguf", "Q4_K_M", null, null, "main", "enr",
                "models/Qwen4-35B-A3B-UD-Q4_K_M", "", false).destinationId());
    }

    @Test
    void directUrlAndLocalSourcesProduceCompleteManifests() throws Exception {
        ModelAcquisitionRequest direct = new ModelAcquisitionRequest("direct",
                base + "/files/model.gguf", "", "gguf", "", null, null, "main", "enr", "", "", false);
        ArtifactManifest d = resolver.resolve(direct);
        assertEquals("direct", d.source());
        assertEquals(1, d.files().size());
        assertEquals(12345, d.totalBytes(), "HEAD Content-Length should be discovered");
        assertEquals("model.gguf", d.files().get(0).fileName());
        assertEquals("model", d.destinationId());
        assertTrue(d.warnings().stream().anyMatch(w -> w.contains("computed SHA-256")));

        assertThrows(IllegalArgumentException.class, () -> resolver.resolve(
                new ModelAcquisitionRequest("direct", "ftp://host/model.gguf", "", "gguf", "",
                        null, null, "main", "enr", "", "", false)));

        Path localDir = tempDir.resolve("local-model");
        TestGgufFixtures.twoShards(localDir, "UD-Q4_K_M");
        ModelAcquisitionRequest local = new ModelAcquisitionRequest("local",
                localDir.toString(), "local-tiny", "gguf", "", null, null, "main", "enr",
                "local-tiny", "", false);
        ArtifactManifest l = resolver.resolve(local);
        assertEquals("local", l.source());
        assertEquals(2, l.files().size());
        assertTrue(l.files().stream().allMatch(f -> !f.sourcePath().isBlank()));
        assertTrue(l.totalBytes() > 0);
        assertEquals("llama", l.architecture(), "local header inspection should detect architecture");
        assertEquals("llama3", l.expectedAdapter());
    }
}
