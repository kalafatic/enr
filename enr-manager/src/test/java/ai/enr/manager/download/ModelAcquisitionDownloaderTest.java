package ai.enr.manager.download;

import ai.enr.core.io.Hashing;
import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.catalog.Catalogs;
import ai.enr.manager.logs.LogBuffer;
import ai.enr.manager.store.ModelManifest;
import ai.enr.manager.store.ModelStore;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.http.HttpClient;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.*;

/** Acquisition orchestration: complete sharded download/import, failures, reuse/resume, recovery, cancellation, safety. */
class ModelAcquisitionDownloaderTest {

    @TempDir
    Path tempDir;

    Path serveDir;
    TestGgufFixtures.ShardFixture fixture;
    byte[] shard0Bytes;
    byte[] shard1Bytes;
    String shard0Name;
    String shard1Name;
    String shard0Digest;
    String shard1Digest;
    byte[] singleBytes;
    String singleDigest;
    String singleName = "tiny-evo.gguf";
    byte[] evoBytes = "ENR-EVO-CONTAINER-TEST".getBytes(StandardCharsets.UTF_8);
    byte[] corruptBytes = "this is not a valid gguf file".getBytes(StandardCharsets.UTF_8);

    HttpServer server;
    String base;
    EnrConfig config;
    LogBuffer log;
    ModelStore store;
    DownloadManager dm;
    Catalogs catalogs;
    ModelArtifactResolver resolver;
    ShardedModelDownloader downloader;

    final Map<String, AtomicInteger> requestCounts = new ConcurrentHashMap<>();
    final List<String> rangeHeaders = new CopyOnWriteArrayList<>();
    volatile String failPath = "";
    volatile long failPathDelayMs = 0;
    volatile int failFirstRequests = 0;
    final AtomicInteger globalRequests = new AtomicInteger();
    volatile boolean truncateFirstResponse = false;
    final AtomicInteger truncatedResponses = new AtomicInteger();
    volatile long slowChunkDelayMs = 0;
    volatile int slowPayloadBytes = 0;

    @BeforeEach
    void setUp() throws Exception {
        serveDir = tempDir.resolve("serve");
        fixture = TestGgufFixtures.twoShards(serveDir, "UD-Q4_K_M");
        shard0Bytes = Files.readAllBytes(fixture.shard0());
        shard1Bytes = Files.readAllBytes(fixture.shard1());
        shard0Name = fixture.shard0().getFileName().toString();
        shard1Name = fixture.shard1().getFileName().toString();
        shard0Digest = Hashing.sha256Hex(serveDir.resolve(shard0Name));
        shard1Digest = Hashing.sha256Hex(serveDir.resolve(shard1Name));
        Path singlePath = Path.of("../enr-model-loader/src/test/resources/models/tiny-evo.gguf");
        assertTrue(Files.isRegularFile(singlePath), "tiny-evo test fixture required: " + singlePath);
        singleBytes = Files.readAllBytes(singlePath);
        singleDigest = Hashing.sha256Hex(singlePath);

        server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/", this::handle);
        server.setExecutor(Executors.newVirtualThreadPerTaskExecutor());
        server.start();
        base = "http://127.0.0.1:" + server.getAddress().getPort();
        config = EnrConfig.builder()
                .dataDir(tempDir.resolve("data"))
                .modelsDir(tempDir.resolve("models"))
                .logDir(tempDir.resolve("logs"))
                .huggingFaceApiUrl(base)
                .build();
        log = new LogBuffer(200);
        store = new ModelStore(config, log);
        dm = new DownloadManager(HttpClient.newBuilder()
                .followRedirects(HttpClient.Redirect.ALWAYS).build(), 3);
        catalogs = new Catalogs(config, log);
        resolver = new ModelArtifactResolver(config, catalogs, log);
        downloader = new ShardedModelDownloader(config, catalogs, dm, store, log);
    }

    @AfterEach
    void tearDown() {
        if (downloader != null) downloader.close();
        if (dm != null) dm.close();
        if (server != null) server.stop(0);
    }

    private void handle(HttpExchange exchange) throws IOException {
        String path = exchange.getRequestURI().getPath();
        globalRequests.incrementAndGet();
        try {
            if (path.equals("/api/models/u/repo/tree/main")) {
                String body = "["
                        + "{\"type\":\"file\",\"path\":\"UD-Q4_K_M/" + shard0Name
                        + "\",\"size\":" + shard0Bytes.length + ",\"lfs\":{\"oid\":\"" + shard0Digest
                        + "\",\"size\":" + shard0Bytes.length + "}},"
                        + "{\"type\":\"file\",\"path\":\"UD-Q4_K_M/" + shard1Name
                        + "\",\"size\":" + shard1Bytes.length + ",\"lfs\":{\"oid\":\"" + shard1Digest
                        + "\",\"size\":" + shard1Bytes.length + "}}]";
                send(exchange, 200, body, "application/json");
                return;
            }
            if (path.equals("/files/corrupt.gguf")) {
                exchange.getResponseHeaders().set("Content-Type", "application/octet-stream");
                exchange.sendResponseHeaders(200, corruptBytes.length);
                try (OutputStream out = exchange.getResponseBody()) {
                    out.write(corruptBytes);
                }
                return;
            }
            if (path.equals("/files/sample.evo")) {
                exchange.getResponseHeaders().set("Content-Type", "application/octet-stream");
                exchange.sendResponseHeaders(200, evoBytes.length);
                try (OutputStream out = exchange.getResponseBody()) {
                    out.write(evoBytes);
                }
                return;
            }
            if (path.endsWith("/slow.bin")) {
                int size = Math.max(slowPayloadBytes, 64);
                byte[] payload = new byte[size];
                exchange.getResponseHeaders().set("Content-Type", "application/octet-stream");
                exchange.sendResponseHeaders(200, payload.length);
                try (OutputStream out = exchange.getResponseBody()) {
                    int chunk = Math.max(1, Math.min(4096, size / 20));
                    for (int off = 0; off < size; off += chunk) {
                        out.write(payload, off, Math.min(chunk, size - off));
                        out.flush();
                        if (slowChunkDelayMs > 0) {
                            Thread.sleep(slowChunkDelayMs);
                        }
                    }
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
                return;
            }
            if (path.contains("/resolve/main/")) {
                String fileName = path.substring(path.lastIndexOf('/') + 1);
                requestCounts.computeIfAbsent(fileName, k -> new AtomicInteger()).incrementAndGet();
                int failLeft = failFirstRequests > 0 && failFirstRequests-- > 0 ? 1 : 0;
                if (failLeft > 0) {
                    send(exchange, 500, "transient", "text/plain");
                    return;
                }
                if (fileName.equals(failPath)) {
                    if (failPathDelayMs > 0) {
                        try { Thread.sleep(failPathDelayMs); } catch (InterruptedException ignored) {}
                    }
                    send(exchange, 404, "not found", "text/plain");
                    return;
                }
                byte[] bytes;
                if (fileName.equals(shard0Name)) {
                    bytes = shard0Bytes;
                } else if (fileName.equals(shard1Name)) {
                    bytes = shard1Bytes;
                } else if (fileName.equals(singleName)) {
                    bytes = singleBytes;
                } else {
                    send(exchange, 404, "missing", "text/plain");
                    return;
                }
                String range = exchange.getRequestHeaders().getFirst("Range");
                if (range != null) {
                    rangeHeaders.add(fileName + ":" + range);
                }
                if (truncateFirstResponse && truncatedResponses.getAndIncrement() == 0 && range == null) {
                    exchange.getResponseHeaders().set("Content-Type", "application/octet-stream");
                    exchange.sendResponseHeaders(200, bytes.length);
                    try (OutputStream out = exchange.getResponseBody()) {
                        out.write(bytes, 0, bytes.length / 2);
                        out.flush();
                    }
                    exchange.close();
                    return;
                }
                if (range != null && range.startsWith("bytes=")) {
                    long start = Long.parseLong(range.substring(6).split("-")[0]);
                    if (start >= bytes.length) {
                        exchange.sendResponseHeaders(416, -1);
                        exchange.close();
                        return;
                    }
                    byte[] rest = java.util.Arrays.copyOfRange(bytes, (int) start, bytes.length);
                    exchange.getResponseHeaders().set("Content-Type", "application/octet-stream");
                    exchange.sendResponseHeaders(206, rest.length);
                    try (OutputStream out = exchange.getResponseBody()) {
                        out.write(rest);
                    }
                    return;
                }
                exchange.getResponseHeaders().set("Content-Type", "application/octet-stream");
                exchange.sendResponseHeaders(200, bytes.length);
                try (OutputStream out = exchange.getResponseBody()) {
                    out.write(bytes);
                }
                return;
            }
            send(exchange, 404, "not found", "text/plain");
        } catch (RuntimeException e) {
            send(exchange, 500, "server error: " + e.getMessage(), "text/plain");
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

    private ModelAcquisitionRequest hfRequest(String destination) {
        return new ModelAcquisitionRequest("huggingface", "u/repo", destination, "gguf",
                "UD-Q4_K_M", null, null, "main", "enr", "", "", false);
    }

    private ArtifactManifest manifest(String destination) throws IOException {
        return resolver.resolve(hfRequest(destination));
    }

    private ShardedModelDownloader.Snapshot awaitTerminal(String jobId, long timeoutMs)
            throws InterruptedException {
        long deadline = System.currentTimeMillis() + timeoutMs;
        ShardedModelDownloader.Snapshot snap = null;
        while (System.currentTimeMillis() < deadline) {
            snap = downloader.get(jobId).orElseThrow();
            if (snap.status().equals("REGISTERED") || snap.status().equals("FAILED")
                    || snap.status().equals("CANCELLED")) {
                return snap;
            }
            Thread.sleep(25);
        }
        return snap;
    }

    private ArtifactFileView singleFileManifest(String destination, String fileName, String url,
                                                String digest, long size) {
        ArtifactManifest.ArtifactFile file = new ArtifactManifest.ArtifactFile(
                fileName, "", url, digest, size, 1, 1, 1);
        ArtifactManifest m = new ArtifactManifest(destination, "direct", url, "main", "", "gguf",
                "", size, List.of(file), destination, "", List.of(), List.of(), Map.of());
        return new ArtifactFileView(m, file);
    }

    private record ArtifactFileView(ArtifactManifest manifest, ArtifactManifest.ArtifactFile file) {
    }

    private Path stagingRoot() {
        return config.modelsDir().resolve(".acquisitions");
    }

    private ArtifactManifest withPolicies(ArtifactManifest m, String overwrite, String resume) {
        Map<String, String> meta = new java.util.LinkedHashMap<>(m.metadata());
        meta.put("overwrite_policy", overwrite);
        meta.put("resume_policy", resume);
        return new ArtifactManifest(m.modelId(), m.source(), m.sourceId(), m.revision(),
                m.architecture(), m.format(), m.quantization(), m.totalBytes(), m.files(),
                m.destinationId(), m.expectedAdapter(), m.dependencies(), m.warnings(), meta);
    }

    private ArtifactManifest singleManifest(String destination, String fileName, String url,
                                            String digest, long size, Map<String, String> meta) {
        ArtifactManifest.ArtifactFile file = new ArtifactManifest.ArtifactFile(
                fileName, "", url, digest, size, 1, 1, 1);
        return new ArtifactManifest(destination, "direct", url, "main", "", "gguf", "", size,
                List.of(file), destination, "", List.of(), List.of(), meta);
    }

    @Test
    void completeShardedAcquisitionMovesFilesValidatesAndRegisters() throws Exception {
        ArtifactManifest m = manifest("tiny-acquired");
        assertTrue(m.sharded());
        String jobId = downloader.start(m);
        ShardedModelDownloader.Snapshot snap = awaitTerminal(jobId, 10000);
        assertNotNull(snap);
        assertEquals("REGISTERED", snap.status(), snap.error());
        assertEquals(2, snap.totalFiles());
        assertEquals(2, snap.completedFiles());
        assertEquals(2, snap.shards().size());
        assertEquals("llama", snap.architecture());
        assertFalse(snap.adapterId().isBlank(), "native adapter must resolve");
        assertEquals("tiny-acquired", snap.registeredId());

        ModelStore.StoredModel stored = store.findManaged("tiny-acquired");
        assertNotNull(stored);
        Path dir = stored.manifest().directory();
        assertTrue(Files.isRegularFile(dir.resolve(shard0Name)));
        assertTrue(Files.isRegularFile(dir.resolve(shard1Name)));
        assertTrue(Files.isRegularFile(dir.resolve("manifest.json")));
        assertTrue(store.verify("tiny-acquired"), "verify must validate every shard digest");
        JsonObject meta = stored.manifest().metadata();
        assertNotNull(meta.getObject("acquisition"));
        assertEquals("u/repo", meta.getObject("acquisition").getString("source_id", ""));
        assertEquals("UD-Q4_K_M", meta.getObject("acquisition").getString("quantization", ""));
        try (var stream = Files.list(stagingRoot())) {
            assertTrue(stream.findAny().isEmpty(), "staging must be cleaned after successful import");
        }
        JsonObject json = downloader.toJson(jobId);
        assertEquals("REGISTERED", json.getString("status", ""));
        assertEquals(2, json.getInt("file_count", 0));
        assertTrue(json.has("speed_bytes_per_second"));
        assertTrue(json.has("files"));
    }

    @Test
    void checksumMismatchFailsAndDoesNotRegister() throws Exception {
        ArtifactFileView v = singleFileManifest("bad-digest", singleName,
                base + "/u/repo/resolve/main/UD-Q4_K_M/" + singleName,
                "0".repeat(64), singleBytes.length);
        String jobId = downloader.start(v.manifest());
        ShardedModelDownloader.Snapshot snap = awaitTerminal(jobId, 10000);
        assertEquals("FAILED", snap.status());
        assertTrue(snap.error().contains("SHA-256 mismatch"), snap.error());
        assertNull(store.findManaged("bad-digest"));
    }

    @Test
    void partialFailurePreservesVerifiedShardAndRetryReusesIt() throws Exception {
        failPath = shard1Name;
        failPathDelayMs = 200;
        ArtifactManifest m = manifest("retry-reuse");
        String jobId = downloader.start(m);
        ShardedModelDownloader.Snapshot failed = awaitTerminal(jobId, 10000);
        assertEquals("FAILED", failed.status());
        assertTrue(failed.error().contains("404") || failed.error().contains("shard"), failed.error());
        assertNull(store.findManaged("retry-reuse"));
        // Shard 0 completed/verified before shard 1 failed; it must remain in staging.
        Path staging = stagingRoot();
        List<Path> staged = new ArrayList<>();
        try (var stream = Files.walk(staging)) {
            stream.filter(Files::isRegularFile).forEach(staged::add);
        }
        assertTrue(staged.stream().anyMatch(p -> p.getFileName().toString().equals(shard0Name)),
                "verified shard must not be deleted on sibling failure: " + staged);
        int shard0RequestsBefore = requestCounts.getOrDefault(shard0Name, new AtomicInteger()).get();

        failPath = "";
        String job2 = downloader.start(m);
        assertNotEquals(jobId, job2);
        ShardedModelDownloader.Snapshot ok = awaitTerminal(job2, 10000);
        assertEquals("REGISTERED", ok.status(), ok.error());
        assertEquals(shard0RequestsBefore,
                requestCounts.getOrDefault(shard0Name, new AtomicInteger()).get(),
                "verified shard should be reused without downloading again");
        assertNotNull(store.findManaged("retry-reuse"));
    }

    @Test
    void boundedRetryRecoversFromTransientServerErrors() throws Exception {
        ArtifactFileView v = singleFileManifest("retry-ok", singleName,
                base + "/u/repo/resolve/main/UD-Q4_K_M/" + singleName,
                singleDigest, singleBytes.length);
        failFirstRequests = 2;
        String jobId = downloader.start(v.manifest());
        ShardedModelDownloader.Snapshot snap = awaitTerminal(jobId, 15000);
        assertEquals("REGISTERED", snap.status(), snap.error());
        assertEquals(3, requestCounts.get(singleName).get(), "two transient failures + success");
    }

    @Test
    void resumeAfterInterruptedTransferUsesHttpRange() throws Exception {
        ArtifactFileView v = singleFileManifest("range-resume", singleName,
                base + "/u/repo/resolve/main/UD-Q4_K_M/" + singleName,
                singleDigest, singleBytes.length);
        truncateFirstResponse = true;
        String jobId = downloader.start(v.manifest());
        ShardedModelDownloader.Snapshot snap = awaitTerminal(jobId, 15000);
        assertEquals("REGISTERED", snap.status(), snap.error());
        assertTrue(rangeHeaders.stream().anyMatch(h -> h.startsWith(singleName + ":bytes=")),
                "retry must resume with Range after truncated response: " + rangeHeaders);
        assertTrue(truncatedResponses.get() >= 1);
    }

    @Test
    void cancellationStopsTransferKeepsPartialAndDoesNotRegister() throws Exception {
        slowPayloadBytes = 2_000_000;
        slowChunkDelayMs = 40;
        ArtifactFileView v = singleFileManifest("cancel-me", "slow.bin",
                base + "/slow.bin", "", 2_000_000);
        String jobId = downloader.start(v.manifest());
        long deadline = System.currentTimeMillis() + 5000;
        while (System.currentTimeMillis() < deadline) {
            ShardedModelDownloader.Snapshot s = downloader.get(jobId).orElseThrow();
            if (s.downloadedBytes() > 0) {
                break;
            }
            Thread.sleep(30);
        }
        assertTrue(downloader.cancel(jobId));
        ShardedModelDownloader.Snapshot snap = awaitTerminal(jobId, 10000);
        assertEquals("CANCELLED", snap.status());
        assertNull(store.findManaged("cancel-me"));
        // Partial file remains in staging so the request is resumable.
        Path staging = stagingRoot();
        assertTrue(Files.isDirectory(staging));
        List<Path> files = new ArrayList<>();
        try (var stream = Files.walk(staging)) {
            stream.filter(Files::isRegularFile).forEach(files::add);
        }
        assertFalse(files.isEmpty(), "partial .part must be preserved for resume");
    }

    @Test
    void restartRecoveryResumesPersistedPendingJob() throws Exception {
        ArtifactManifest m = manifest("recovered-model");
        String jobId = "recovered-job";
        // Simulate a process crash after persisting a DOWNLOADING job.
        JsonObject job = new JsonObject();
        job.put("job_id", jobId);
        job.put("status", "DOWNLOADING");
        job.put("repo", m.sourceId());
        job.put("quant", m.quantization());
        job.put("requested_id", m.destinationId());
        job.put("total_bytes", m.totalBytes());
        job.put("downloaded_bytes", 0);
        job.put("started_at", System.currentTimeMillis() - 1000);
        job.put("manifest", m.toJson());
        JsonArray arr = new JsonArray();
        arr.add(job);
        Files.createDirectories(config.dataDir());
        Files.writeString(config.dataDir().resolve("sharded-downloads.json"),
                Json.write(arr, true));

        DownloadManager dm2 = new DownloadManager();
        try (ShardedModelDownloader recovered = new ShardedModelDownloader(
                config, new Catalogs(config, log), dm2, store, log)) {
            long deadline = System.currentTimeMillis() + 10000;
            ShardedModelDownloader.Snapshot snap = null;
            while (System.currentTimeMillis() < deadline) {
                snap = recovered.get(jobId).orElse(null);
                if (snap != null && (snap.status().equals("REGISTERED")
                        || snap.status().equals("FAILED"))) {
                    break;
                }
                Thread.sleep(25);
            }
            assertNotNull(snap);
            assertEquals("REGISTERED", snap.status(), snap.error());
            assertNotNull(store.findManaged("recovered-model"));
        }
    }

    @Test
    void duplicateSimultaneousStartReturnsSameJob() throws Exception {
        slowPayloadBytes = 500_000;
        slowChunkDelayMs = 30;
        ArtifactFileView v = singleFileManifest("dup-download", "slow.bin",
                base + "/slow.bin", "", 500_000);
        String first = downloader.start(v.manifest());
        String second = downloader.start(v.manifest());
        assertEquals(first, second, "duplicate active acquisition must return existing job");
        downloader.cancel(first);
        assertEquals("CANCELLED", awaitTerminal(first, 10000).status());
    }

    @Test
    void insufficientDiskSpaceIsRejectedBeforeTransfer() throws Exception {
        ArtifactManifest.ArtifactFile file = new ArtifactManifest.ArtifactFile(
                "huge.gguf", "", base + "/u/repo/resolve/main/UD-Q4_K_M/" + shard0Name,
                "", 1, 1, 1, 1);
        ArtifactManifest huge = new ArtifactManifest("too-big", "huggingface", "u/repo", "main",
                "", "gguf", "UD-Q4_K_M", Long.MAX_VALUE / 2, List.of(file), "too-big", "",
                List.of(), List.of(), Map.of());
        IOException e = assertThrows(IOException.class, () -> downloader.start(huge));
        assertTrue(e.getMessage().contains("Insufficient disk space"), e.getMessage());
        assertEquals(0, requestCounts.values().stream().mapToInt(AtomicInteger::get).sum());
    }

    @Test
    void existingModelIsNeverSilentlyReplaced() throws Exception {
        ArtifactManifest m = manifest("existing-model");
        String job1 = downloader.start(m);
        assertEquals("REGISTERED", awaitTerminal(job1, 10000).status());
        IllegalStateException e = assertThrows(IllegalStateException.class,
                () -> downloader.start(m));
        assertTrue(e.getMessage().contains("already installed"), e.getMessage());
    }

    @Test
    void corruptGgufFailsReaderValidationAndIsNotRegistered() throws Exception {
        Path corruptCopy = tempDir.resolve("corrupt-copy.gguf");
        Files.write(corruptCopy, corruptBytes);
        String corruptDigest = Hashing.sha256Hex(corruptCopy);
        ArtifactManifest.ArtifactFile file = new ArtifactManifest.ArtifactFile(
                "corrupt.gguf", "", base + "/files/corrupt.gguf", corruptDigest,
                corruptBytes.length, 1, 1, 1);
        ArtifactManifest bad = new ArtifactManifest("corrupt-model", "direct",
                base + "/files/corrupt.gguf", "main", "", "gguf", "", corruptBytes.length,
                List.of(file), "corrupt-model", "", List.of(), List.of(), Map.of());
        String jobId = downloader.start(bad);
        ShardedModelDownloader.Snapshot snap = awaitTerminal(jobId, 10000);
        assertEquals("FAILED", snap.status());
        assertTrue(snap.error() != null && snap.error().toLowerCase().contains("gguf"),
                "failure must come from GGUF reader validation: " + snap.error());
        assertNull(store.findManaged("corrupt-model"));
    }

    @Test
    void missingAdapterKeepsArtifactAndReportsNotInferenceReady() throws Exception {
        ArtifactManifest m = manifest("no-adapter-model");
        try (ShardedModelDownloader noAdapters = new ShardedModelDownloader(config, catalogs, dm,
                store, log, new ai.enr.inference.arch.ArchitectureRegistry())) {
            String jobId = noAdapters.start(m);
            long deadline = System.currentTimeMillis() + 10000;
            ShardedModelDownloader.Snapshot snap = null;
            while (System.currentTimeMillis() < deadline) {
                snap = noAdapters.get(jobId).orElse(null);
                if (snap != null && (snap.status().equals("REGISTERED")
                        || snap.status().equals("FAILED"))) {
                    break;
                }
                Thread.sleep(25);
            }
            assertNotNull(snap);
            assertEquals("REGISTERED", snap.status(), snap.error());
            assertFalse(snap.nativeReady(), "missing adapter must not report inference-ready");
            assertTrue(snap.adapterId().isBlank());
            assertTrue(snap.nativeReadinessReason().contains("no native architecture adapter"),
                    snap.nativeReadinessReason());
        }
        ModelStore.StoredModel stored = store.findManaged("no-adapter-model");
        assertNotNull(stored, "artifact must be kept when no adapter is registered");
        assertTrue(Files.isRegularFile(stored.manifest().directory().resolve(shard0Name)));
        assertTrue(Files.isRegularFile(stored.manifest().directory().resolve(shard1Name)));
        assertTrue(store.verify("no-adapter-model"));
    }

    @Test
    void directEvoSingleFileIsImportedWithEvoFormatAndLegacyReadiness() throws Exception {
        ArtifactManifest.ArtifactFile file = new ArtifactManifest.ArtifactFile(
                "sample.evo", "", base + "/files/sample.evo", "", evoBytes.length, 1, 1, 1);
        ArtifactManifest evo = new ArtifactManifest("evo-acquired", "direct",
                base + "/files/sample.evo", "main", "", "evo", "", evoBytes.length,
                List.of(file), "evo-acquired", "", List.of(),
                List.of("No source digest supplied; verification will record computed SHA-256 after download"),
                Map.of());
        String jobId = downloader.start(evo);
        ShardedModelDownloader.Snapshot snap = awaitTerminal(jobId, 10000);
        assertEquals("REGISTERED", snap.status(), snap.error());
        assertEquals("evo", snap.format());
        assertTrue(snap.nativeReady(), "legacy EVO container is natively executable");
        ModelStore.StoredModel stored = store.findManaged("evo-acquired");
        assertNotNull(stored);
        assertEquals("evo", stored.manifest().format());
        assertTrue(Files.isRegularFile(stored.manifest().directory().resolve("evo-acquired.evo")));
        assertEquals("direct", stored.manifest().metadata().getObject("acquisition")
                .getString("source", ""));
        assertTrue(store.verify("evo-acquired"), "computed digest must verify");
    }

    @Test
    void localSourceShardsAreImportedIntoWorkspaceStore() throws Exception {
        Path local = tempDir.resolve("local-source");
        TestGgufFixtures.twoShards(local, "UD-Q4_K_M");
        ModelAcquisitionRequest req = new ModelAcquisitionRequest("local", local.toString(),
                "local-acquired", "gguf", "", null, null, "main", "enr", "local-acquired", "",
                false);
        ArtifactManifest m = resolver.resolve(req);
        String jobId = downloader.start(m);
        ShardedModelDownloader.Snapshot snap = awaitTerminal(jobId, 10000);
        assertEquals("REGISTERED", snap.status(), snap.error());
        ModelStore.StoredModel stored = store.findManaged("local-acquired");
        assertNotNull(stored);
        assertTrue(Files.isRegularFile(stored.manifest().directory().resolve(
                m.files().get(0).fileName())));
        assertEquals("local", stored.manifest().metadata().getObject("acquisition")
                .getString("source", ""));
    }

    @Test
    void replacePolicyReplacesExistingModelOnlyAfterNewArtifactValidates() throws Exception {
        ArtifactManifest first = manifest("replace-target");
        String job1 = downloader.start(first);
        assertEquals("REGISTERED", awaitTerminal(job1, 10000).status());
        Path modelDir = config.modelsDir().resolve("replace-target");
        assertTrue(Files.isRegularFile(modelDir.resolve(shard0Name)));
        assertTrue(Files.isRegularFile(modelDir.resolve(shard1Name)));

        ArtifactManifest replacement = singleManifest("replace-target", singleName,
                base + "/u/repo/resolve/main/UD-Q4_K_M/" + singleName, singleDigest,
                singleBytes.length, Map.of("overwrite_policy", "replace"));
        String job2 = downloader.start(replacement);
        ShardedModelDownloader.Snapshot snap = awaitTerminal(job2, 10000);
        assertEquals("REGISTERED", snap.status(), snap.error());
        ModelStore.StoredModel stored = store.findManaged("replace-target");
        assertNotNull(stored);
        assertEquals(singleName, stored.manifest().fileName());
        assertTrue(Files.isRegularFile(modelDir.resolve(singleName)));
        assertFalse(Files.exists(modelDir.resolve(shard0Name)),
                "old shard must be gone after successful replacement");
        assertTrue(store.verify("replace-target"));
        Path backupRoot = config.modelsDir().resolve(".replace-backups");
        if (Files.isDirectory(backupRoot)) {
            try (var stream = Files.list(backupRoot)) {
                assertTrue(stream.findAny().isEmpty(), "replacement backup must be cleaned");
            }
        }
    }

    @Test
    void failedReplacementPreservesExistingWorkingInstallation() throws Exception {
        ArtifactManifest first = manifest("preserve-target");
        String job1 = downloader.start(first);
        assertEquals("REGISTERED", awaitTerminal(job1, 10000).status());
        ModelStore.StoredModel before = store.findManaged("preserve-target");
        assertNotNull(before);
        String oldDigest = before.manifest().digest();

        Path corruptCopy = tempDir.resolve("corrupt-replace.gguf");
        Files.write(corruptCopy, corruptBytes);
        ArtifactManifest badReplacement = singleManifest("preserve-target", "corrupt.gguf",
                base + "/files/corrupt.gguf", Hashing.sha256Hex(corruptCopy), corruptBytes.length,
                Map.of("overwrite_policy", "replace"));
        String job2 = downloader.start(badReplacement);
        ShardedModelDownloader.Snapshot failed = awaitTerminal(job2, 10000);
        assertEquals("FAILED", failed.status());
        ModelStore.StoredModel after = store.findManaged("preserve-target");
        assertNotNull(after, "failed replacement must keep the existing installation");
        assertEquals(oldDigest, after.manifest().digest());
        assertEquals(shard0Name, after.manifest().fileName());
        assertTrue(Files.isRegularFile(after.manifest().directory().resolve(shard0Name)));
        assertTrue(Files.isRegularFile(after.manifest().directory().resolve(shard1Name)));
        assertTrue(store.verify("preserve-target"));
    }

    @Test
    void restartPolicyDiscardsStagingAndReusesDefaultResumePolicyIsPreserved() throws Exception {
        failPath = shard1Name;
        ArtifactManifest m = manifest("restart-policy-target");
        String job1 = downloader.start(m);
        assertEquals("FAILED", awaitTerminal(job1, 10000).status());
        int shard0AfterFailure = requestCounts.get(shard0Name).get();
        failPath = "";

        ArtifactManifest restart = withPolicies(m, "fail", "restart");
        String job2 = downloader.start(restart);
        ShardedModelDownloader.Snapshot snap = awaitTerminal(job2, 10000);
        assertEquals("REGISTERED", snap.status(), snap.error());
        assertTrue(requestCounts.get(shard0Name).get() > shard0AfterFailure,
                "restart policy must discard staged shard and download it again");
    }

    @Test
    void discardIncompleteRemovesTerminalJobAndStaging() throws Exception {
        slowPayloadBytes = 500_000;
        slowChunkDelayMs = 30;
        ArtifactManifest m = singleManifest("discard-target", "slow.bin",
                base + "/slow.bin", "", 500_000, Map.of());
        String jobId = downloader.start(m);
        long deadline = System.currentTimeMillis() + 5000;
        while (System.currentTimeMillis() < deadline) {
            if (downloader.get(jobId).orElseThrow().downloadedBytes() > 0) break;
            Thread.sleep(25);
        }
        assertTrue(downloader.cancel(jobId));
        assertEquals("CANCELLED", awaitTerminal(jobId, 10000).status());
        assertTrue(Files.isDirectory(stagingRoot()));
        assertTrue(downloader.discardIncomplete(m), "discard must remove staged files/job");
        assertTrue(downloader.get(jobId).isEmpty(), "discarded incomplete job must leave history");
        try (var stream = Files.walk(stagingRoot())) {
            assertTrue(stream.noneMatch(Files::isRegularFile),
                    "incomplete staged files must be cleaned");
        }
    }

    @Test
    void downloadConcurrencyIsConfigurable() {
        EnrConfig defaults = EnrConfig.builder().build();
        assertEquals(4, defaults.downloadConcurrency());
        assertEquals(2, EnrConfig.builder().downloadConcurrency(2).build().downloadConcurrency());
        try (DownloadManager manager = new DownloadManager(2)) {
            assertEquals(2, manager.maxConcurrency());
        }
    }
}
