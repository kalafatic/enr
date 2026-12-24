package ai.enr.tests.migration;

import ai.enr.core.io.Hashing;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.EnrManager;
import ai.enr.manager.migration.OllamaArtifactResolver;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.net.ServerSocket;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Optional integration test against an isolated real Ollama server process
 * (separate port, separate OLLAMA_MODELS directory, GPU disabled). The
 * production Ollama service and production ENR runtime are never used.
 * Skipped automatically when the Ollama binary is not installed.
 */
class OllamaIsolatedIntegrationTest {

    private static final Path FIXTURES =
            Path.of("../enr-model-loader/src/test/resources/models").toAbsolutePath();

    @TempDir
    Path tempDir;

    @Test
    void migrateFromIsolatedOllamaProcess() throws Exception {
        Path ollamaBin = Path.of("/usr/local/bin/ollama");
        Assumptions.assumeTrue(Files.isExecutable(ollamaBin),
                "isolated Ollama binary not available at /usr/local/bin/ollama");
        int port = freePort();
        Path ollamaDir = tempDir.resolve("isolated-ollama-models");
        Files.createDirectories(ollamaDir.resolve("blobs"));
        Files.createDirectories(ollamaDir.resolve("manifests"));
        byte[] gguf = Files.readAllBytes(FIXTURES.resolve("tiny-evo.gguf"));
        String digest = Hashing.sha256Hex(gguf);
        Path blob = ollamaDir.resolve("blobs").resolve("sha256-" + digest);
        Files.write(blob, gguf);
        byte[] cfg = "{}".getBytes(StandardCharsets.UTF_8);
        String cfgDigest = Hashing.sha256Hex(cfg);
        Files.write(ollamaDir.resolve("blobs").resolve("sha256-" + cfgDigest), cfg);
        writeManifest(ollamaDir, "isolated-adopt:latest", digest, gguf.length, cfgDigest, cfg.length);
        writeManifest(ollamaDir, "isolated-keep:latest", digest, gguf.length, cfgDigest, cfg.length);

        Path log = tempDir.resolve("isolated-ollama.log");
        ProcessBuilder pb = new ProcessBuilder(ollamaBin.toString(), "serve");
        pb.directory(tempDir.toFile());
        pb.redirectErrorStream(true);
        pb.redirectOutput(log.toFile());
        pb.environment().put("OLLAMA_HOST", "127.0.0.1:" + port);
        pb.environment().put("OLLAMA_MODELS", ollamaDir.toString());
        pb.environment().put("CUDA_VISIBLE_DEVICES", "");
        pb.environment().put("GGML_VK_VISIBLE_DEVICES", "");
        Process process = pb.start();
        EnrManager manager = null;
        try {
            HttpClient http = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(2)).build();
            String base = "http://127.0.0.1:" + port;
            long deadline = System.currentTimeMillis() + 20_000;
            boolean ready = false;
            while (System.currentTimeMillis() < deadline && process.isAlive()) {
                try {
                    HttpResponse<String> r = http.send(HttpRequest.newBuilder(
                                    URI.create(base + "/api/tags")).GET().build(),
                            HttpResponse.BodyHandlers.ofString());
                    if (r.statusCode() == 200 && r.body().contains("isolated-adopt:latest")) {
                        ready = true;
                        break;
                    }
                } catch (Exception ignored) {
                    // server still starting
                }
                Thread.sleep(200);
            }
            Assumptions.assumeTrue(ready, "isolated Ollama did not become ready; log: "
                    + (Files.exists(log) ? Files.readString(log) : ""));

            // Load the selected tiny fixture in isolated Ollama so the migration's real
            // unload path (keep_alive=0 + /api/ps verification) is exercised as well.
            try {
                HttpResponse<String> load = http.send(HttpRequest.newBuilder(
                                URI.create(base + "/api/generate"))
                        .header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString(
                                "{\"model\":\"isolated-adopt:latest\",\"prompt\":\"hi\",\"stream\":false,"
                                        + "\"options\":{\"num_predict\":1}}"))
                        .timeout(Duration.ofSeconds(20)).build(),
                        HttpResponse.BodyHandlers.ofString());
                // The synthetic fixture may report a prompt tokenization error,
                // but Ollama still loads the model; /api/ps below is authoritative.
            } catch (Exception ignored) {
                // Some Ollama versions may reject the synthetic fixture prompt; /api/ps
                // below determines whether the model actually became resident.
            }
            long psDeadline = System.currentTimeMillis() + 10_000;
            boolean selectedRunning = false;
            while (System.currentTimeMillis() < psDeadline) {
                HttpResponse<String> ps = http.send(HttpRequest.newBuilder(
                                URI.create(base + "/api/ps")).GET().build(),
                        HttpResponse.BodyHandlers.ofString());
                if (ps.statusCode() == 200 && ps.body().contains("isolated-adopt:latest")) {
                    selectedRunning = true;
                    break;
                }
                Thread.sleep(150);
            }
            assertTrue(selectedRunning, "isolated Ollama fixture should be resident before migration");

            EnrConfig config = EnrConfig.builder()
                    .host("127.0.0.1")
                    .port(0)
                    .dataDir(tempDir.resolve("enr").resolve("data"))
                    .modelsDir(tempDir.resolve("enr").resolve("models"))
                    .logDir(tempDir.resolve("enr").resolve("logs"))
                    .ollamaModelsDir(ollamaDir)
                    .modelProviders(new JsonObject().put("ollama.endpoint", base))
                    .preferredBackend("cpu")
                    .allowCudaFallback(true)
                    .defaultMaxTokens(16)
                    .build();
            manager = new EnrManager(config);
            JsonObject journal = manager.migrations().migrateSync("isolated-adopt:latest",
                    "MOVE_AFTER_VERIFICATION");
            assertEquals("COMPLETED", journal.getString("state", ""), journal.toString());
            assertTrue(journal.getObject("source_artifact").getBoolean("ollama_was_running", false),
                    "selected isolated Ollama model was resident and must be unloaded by migration");
            assertTrue(journal.getObject("runtime_validation").getBoolean("passed", false));
            assertNotNull(manager.store().findManaged("isolated-adopt:latest"));
            assertTrue(manager.store().verify("isolated-adopt:latest"));

            HttpResponse<String> tags = http.send(HttpRequest.newBuilder(
                            URI.create(base + "/api/tags")).GET().build(),
                    HttpResponse.BodyHandlers.ofString());
            assertEquals(200, tags.statusCode());
            assertFalse(tags.body().contains("\"name\":\"isolated-adopt:latest\""),
                    "selected tag must be removed from real isolated Ollama");
            assertTrue(tags.body().contains("\"name\":\"isolated-keep:latest\""),
                    "other Ollama tag must remain available");
            HttpResponse<String> psAfter = http.send(HttpRequest.newBuilder(
                            URI.create(base + "/api/ps")).GET().build(),
                    HttpResponse.BodyHandlers.ofString());
            assertEquals(200, psAfter.statusCode());
            assertFalse(psAfter.body().contains("isolated-adopt:latest"),
                    "selected isolated Ollama model must be unloaded");
            assertTrue(Files.isRegularFile(blob), "shared blob must remain for other tag");
        } finally {
            if (manager != null) manager.close();
            process.destroy();
            if (!process.waitFor(5, java.util.concurrent.TimeUnit.SECONDS)) {
                process.destroyForcibly();
                process.waitFor(5, java.util.concurrent.TimeUnit.SECONDS);
            }
        }
    }

    private static void writeManifest(Path ollamaDir, String name, String digest, long size,
                                      String cfgDigest, long cfgSize) throws Exception {
        String manifest = """
                {"schemaVersion":2,"mediaType":"application/vnd.docker.distribution.manifest.v2+json",
                "config":{"mediaType":"application/vnd.docker.container.image.v1+json","digest":"sha256:%s","size":%d},
                "layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:%s","size":%d}]}
                """.formatted(cfgDigest, cfgSize, digest, size);
        Path file = ollamaDir.resolve("manifests")
                .resolve(OllamaArtifactResolver.manifestRelativePath(name));
        Files.createDirectories(file.getParent());
        Files.writeString(file, manifest);
    }

    private static int freePort() throws Exception {
        try (ServerSocket socket = new ServerSocket(0)) {
            socket.setReuseAddress(true);
            return socket.getLocalPort();
        }
    }
}
