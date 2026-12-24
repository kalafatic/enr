package ai.enr.manager.catalog;

import ai.enr.manager.EnrConfig;
import ai.enr.manager.logs.LogBuffer;
import com.sun.net.httpserver.HttpServer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.http.HttpClient;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.List;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Hugging Face sharded-GGUF discovery and resolution against a local HTTP
 * fixture (no external network). Verifies shard grouping/ordering, per-shard
 * size/digest and single-file quantization handling.
 */
class HuggingFaceShardDiscoveryTest {

    private HttpServer server;
    private String baseUrl;

    @TempDir
    Path tempDir;

    @BeforeEach
    void startServer() throws IOException {
        server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/", exchange -> {
            String path = exchange.getRequestURI().getPath();
            String body;
            if (path.startsWith("/api/models/") && path.endsWith("/tree/main")) {
                body = "["
                        + "{\"type\":\"file\",\"path\":\"UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf\","
                        + "\"size\":23664328800,\"lfs\":{\"oid\":\"d37d19099ff3aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\",\"size\":23664328800}},"
                        + "{\"type\":\"file\",\"path\":\"UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf\","
                        + "\"size\":11520258240,\"lfs\":{\"oid\":\"419b93856e79bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\",\"size\":11520258240}},"
                        + "{\"type\":\"file\",\"path\":\"UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00003.gguf\","
                        + "\"size\":1000,\"lfs\":{\"oid\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\",\"size\":1000}},"
                        + "{\"type\":\"file\",\"path\":\"UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00002-of-00003.gguf\","
                        + "\"size\":2000,\"lfs\":{\"oid\":\"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\",\"size\":2000}},"
                        + "{\"type\":\"file\",\"path\":\"UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00003-of-00003.gguf\","
                        + "\"size\":3000,\"lfs\":{\"oid\":\"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc\",\"size\":3000}},"
                        + "{\"type\":\"file\",\"path\":\"BF16/Qwen4-35B-A3B-BF16.gguf\","
                        + "\"size\":500,\"lfs\":{\"oid\":\"dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd\",\"size\":500}}"
                        + "]";
            } else {
                body = "[]";
            }
            byte[] bytes = body.getBytes(StandardCharsets.UTF_8);
            exchange.getResponseHeaders().set("Content-Type", "application/json");
            exchange.sendResponseHeaders(200, bytes.length);
            exchange.getResponseBody().write(bytes);
            exchange.close();
        });
        server.start();
        baseUrl = "http://127.0.0.1:" + server.getAddress().getPort();
    }

    @AfterEach
    void stopServer() {
        if (server != null) {
            server.stop(0);
        }
    }

    private Catalogs catalogs() {
        EnrConfig config = EnrConfig.builder()
                .dataDir(tempDir.resolve("data"))
                .modelsDir(tempDir.resolve("models"))
                .logDir(tempDir.resolve("logs"))
                .huggingFaceApiUrl(baseUrl)
                .build();
        return new Catalogs(config, new LogBuffer(16), HttpClient.newHttpClient());
    }

    @Test
    void discoversShardedAndSingleFileQuantizations() throws Exception {
        List<Catalogs.GgufShardSet> sets = catalogs().discoverHuggingFaceShards("u/repo");
        assertEquals(3, sets.size(), "BF16, UD-Q4_K_M, UD-Q6_K");

        Catalogs.GgufShardSet bf16 = setByQuant(sets, "BF16");
        assertEquals(1, bf16.shardCount());
        assertEquals(500, bf16.totalBytes());

        Catalogs.GgufShardSet q4 = setByQuant(sets, "UD-Q4_K_M");
        assertEquals(2, q4.shardCount());
        assertEquals(23664328800L + 11520258240L, q4.totalBytes());
        assertEquals("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", q4.shards().get(0).path());
        assertEquals("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf", q4.shards().get(1).path());

        Catalogs.GgufShardSet q6 = setByQuant(sets, "UD-Q6_K");
        assertEquals(3, q6.shardCount());
        assertEquals(6000, q6.totalBytes());
    }

    @Test
    void resolvesShardedDownloadWithOrderedShards() throws Exception {
        Optional<Catalogs.ResolvedShardedDownload> resolved =
                catalogs().resolveHuggingFaceSharded("u/repo", "UD-Q4_K_M");
        assertTrue(resolved.isPresent());
        Catalogs.ResolvedShardedDownload d = resolved.get();
        assertEquals(2, d.shardCount());
        assertEquals(23664328800L + 11520258240L, d.totalBytes());
        assertEquals("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
                d.shards().get(0).url().substring(d.shards().get(0).url().indexOf("resolve/main/") + "resolve/main/".length()));
        assertEquals("d37d19099ff3aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                d.shards().get(0).digest());
        assertTrue(d.shards().get(0).url().contains("/u/repo/resolve/main/UD-Q4_K_M/"));
        assertTrue(d.shards().get(1).url().endsWith("-00002-of-00002.gguf"));
    }

    @Test
    void unknownQuantizationIsEmpty() throws Exception {
        Optional<Catalogs.ResolvedShardedDownload> resolved =
                catalogs().resolveHuggingFaceSharded("u/repo", "Q3_K_M");
        assertFalse(resolved.isPresent());
    }

    private static Catalogs.GgufShardSet setByQuant(List<Catalogs.GgufShardSet> sets, String quant) {
        return sets.stream().filter(s -> s.quant().equalsIgnoreCase(quant))
                .findFirst().orElseThrow(() -> new AssertionError("missing quant " + quant));
    }
}
