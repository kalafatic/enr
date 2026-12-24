package ai.enr.manager.download;

import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.api.TensorEntry;
import ai.enr.loader.gguf.GgufReader;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.catalog.Catalogs;
import ai.enr.manager.logs.LogBuffer;
import ai.enr.manager.store.ModelStore;
import com.sun.net.httpserver.HttpServer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * End-to-end sharded GGUF download: local HTTP server serves a two-shard
 * quantization; {@link ShardedModelDownloader} downloads both shards, verifies
 * digests, imports them into the {@link ModelStore}, and {@link GgufReader}
 * reassembles the shard set without concatenation.
 */
class ShardedModelDownloaderTest {

    private static final int ALIGNMENT = 32;

    private HttpServer server;
    private String base;
    private Path shard0;
    private Path shard1;

    @TempDir
    Path tempDir;

    private record Tensor(String name, long[] dims, float[] data) {
        long elements() {
            long n = 1;
            for (long d : dims) {
                n *= d;
            }
            return n;
        }
    }

    private static float[] arange(float start, int n) {
        float[] f = new float[n];
        for (int i = 0; i < n; i++) {
            f[i] = start + i;
        }
        return f;
    }

    @BeforeEach
    void setup() throws Exception {
        // Two-shard synthetic llama GGUF.
        List<Tensor> shard0Tensors = List.of(
                new Tensor("token_embd.weight", new long[]{4, 8}, arange(0, 32)),
                new Tensor("output.weight", new long[]{8, 4}, arange(100, 32)));
        List<Tensor> shard1Tensors = List.of(
                new Tensor("blk.0.attn_norm.weight", new long[]{4}, arange(400, 4)),
                new Tensor("blk.0.ffn_norm.weight", new long[]{4}, arange(500, 4)));
        shard0 = tempDir.resolve("serve").resolve("tiny-UD-Q4_K_M-00001-of-00002.gguf");
        shard1 = tempDir.resolve("serve").resolve("tiny-UD-Q4_K_M-00002-of-00002.gguf");
        Files.createDirectories(shard0.getParent());
        writeShard(shard0, 0, 2, 4, shard0Tensors);
        writeShard(shard1, 1, 2, 4, shard1Tensors);

        String d0 = sha256(shard0);
        String d1 = sha256(shard1);
        long s0 = Files.size(shard0);
        long s1 = Files.size(shard1);

        server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/", exchange -> {
            String path = exchange.getRequestURI().getPath();
            byte[] bytes;
            if (path.equals("/api/models/u/repo/tree/main")) {
                bytes = ("["
                        + "{\"type\":\"file\",\"path\":\"UD-Q4_K_M/tiny-UD-Q4_K_M-00001-of-00002.gguf\","
                        + "\"size\":" + s0 + ",\"lfs\":{\"oid\":\"" + d0 + "\",\"size\":" + s0 + "}},"
                        + "{\"type\":\"file\",\"path\":\"UD-Q4_K_M/tiny-UD-Q4_K_M-00002-of-00002.gguf\","
                        + "\"size\":" + s1 + ",\"lfs\":{\"oid\":\"" + d1 + "\",\"size\":" + s1 + "}}"
                        + "]").getBytes();
            } else if (path.equals("/u/repo/resolve/main/UD-Q4_K_M/tiny-UD-Q4_K_M-00001-of-00002.gguf")) {
                bytes = Files.readAllBytes(shard0);
            } else if (path.equals("/u/repo/resolve/main/UD-Q4_K_M/tiny-UD-Q4_K_M-00002-of-00002.gguf")) {
                bytes = Files.readAllBytes(shard1);
            } else {
                bytes = "[]".getBytes();
            }
            exchange.getResponseHeaders().set("Content-Type", "application/octet-stream");
            exchange.sendResponseHeaders(200, bytes.length);
            exchange.getResponseBody().write(bytes);
            exchange.close();
        });
        server.start();
        base = "http://127.0.0.1:" + server.getAddress().getPort();
    }

    @AfterEach
    void teardown() {
        if (server != null) {
            server.stop(0);
        }
    }

    @Test
    void downloadsImportsAndReassemblesShardedModel() throws Exception {
        EnrConfig config = EnrConfig.builder()
                .dataDir(tempDir.resolve("data"))
                .modelsDir(tempDir.resolve("models"))
                .logDir(tempDir.resolve("logs"))
                .huggingFaceApiUrl(base)
                .build();
        LogBuffer log = new LogBuffer(16);
        ModelStore store = new ModelStore(config, log);
        DownloadManager dm = new DownloadManager();
        Catalogs catalogs = new Catalogs(config, log);
        ShardedModelDownloader downloader = new ShardedModelDownloader(config, catalogs, dm, store, log);

        String jobId = downloader.start("u/repo", "UD-Q4_K_M", "sharded-model");
        assertNotNull(jobId);

        ShardedModelDownloader.Snapshot snap = null;
        for (int i = 0; i < 200; i++) {
            snap = downloader.get(jobId).orElseThrow();
            if (snap.status().equals("REGISTERED") || snap.status().equals("FAILED")) {
                break;
            }
            Thread.sleep(100);
        }
        assertNotNull(snap);
        assertEquals("REGISTERED", snap.status(), "error: " + snap.error());

        // The sharded model must be registered and reassemblable via GgufReader.
        ModelStore.StoredModel model = store.find("sharded-model");
        assertNotNull(model, "sharded model must be registered");
        Path entry = model.manifest().modelFile();
        assertTrue(Files.exists(entry));

        GgufReader reader = new GgufReader();
        LoadedModel loaded = reader.read(entry, false);
        assertEquals("llama", loaded.architecture().family());
        assertEquals(4, loaded.tensors().size());
        Set<String> names = new HashSet<>();
        for (TensorEntry e : loaded.tensors()) {
            names.add(e.name());
        }
        assertTrue(names.contains("token_embd.weight"));
        assertTrue(names.contains("blk.0.ffn_norm.weight"), "shard 1 tensor must be read");
    }

    // ---- minimal GGUF shard writer (llama family, F32, alignment 32) ----

    private static void putString(ByteBuffer b, String s) {
        byte[] bytes = s.getBytes(java.nio.charset.StandardCharsets.UTF_8);
        b.putLong(bytes.length);
        b.put(bytes);
    }

    private static void putKv(ByteBuffer b, String key, int type) {
        putString(b, key);
        b.putInt(type);
    }

    private static void putU32(ByteBuffer b, int v) {
        b.putInt(v);
    }

    private static void writeShard(Path path, int splitNo, int splitCount, int totalTensors,
                                   List<Tensor> tensors) throws IOException {
        ByteBuffer meta = ByteBuffer.allocate(1 << 16).order(ByteOrder.LITTLE_ENDIAN);
        List<String> vocab = new ArrayList<>();
        vocab.add("<unk>");
        for (int i = 0; i < 7; i++) {
            vocab.add("t" + i);
        }
        meta.putLong(19);
        putKv(meta, "general.architecture", 8); putString(meta, "llama");
        putKv(meta, "general.name", 8); putString(meta, "tiny-split");
        putKv(meta, "general.alignment", 4); putU32(meta, ALIGNMENT);
        putKv(meta, "llama.vocab_size", 4); putU32(meta, 8);
        putKv(meta, "llama.embedding_length", 4); putU32(meta, 4);
        putKv(meta, "llama.block_count", 4); putU32(meta, 1);
        putKv(meta, "llama.feed_forward_length", 4); putU32(meta, 8);
        putKv(meta, "llama.context_length", 4); putU32(meta, 32);
        putKv(meta, "llama.attention.head_count", 4); putU32(meta, 2);
        putKv(meta, "llama.attention.head_count_kv", 4); putU32(meta, 2);
        putKv(meta, "llama.attention.layer_norm_rms_epsilon", 6); meta.putFloat(1e-5f);
        putKv(meta, "tokenizer.ggml.model", 8); putString(meta, "gpt2");
        putKv(meta, "tokenizer.ggml.tokens", 9); meta.putInt(8); meta.putLong(vocab.size());
        for (String t : vocab) {
            putString(meta, t);
        }
        putKv(meta, "tokenizer.ggml.merges", 9); meta.putInt(8); meta.putLong(0);
        putKv(meta, "tokenizer.ggml.bos_token_id", 4); putU32(meta, 1);
        putKv(meta, "tokenizer.ggml.eos_token_id", 4); putU32(meta, 2);
        putKv(meta, "split.count", 4); putU32(meta, splitCount);
        putKv(meta, "split.no", 4); putU32(meta, splitNo);
        putKv(meta, "split.tensors.count", 4); putU32(meta, totalTensors);
        meta.flip();

        long[] offsets = new long[tensors.size()];
        long cursor = 0;
        for (int i = 0; i < tensors.size(); i++) {
            cursor = align(cursor);
            offsets[i] = cursor;
            cursor += tensors.get(i).elements() * 4L;
        }

        ByteBuffer info = ByteBuffer.allocate(1 << 16).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < tensors.size(); i++) {
            Tensor t = tensors.get(i);
            putString(info, t.name);
            info.putInt(t.dims.length);
            for (long d : t.dims) {
                info.putLong(d);
            }
            info.putInt(0);
            info.putLong(offsets[i]);
        }

        ByteBuffer file = ByteBuffer.allocate((int) (cursor + (1 << 16))).order(ByteOrder.LITTLE_ENDIAN);
        file.putInt(0x46554747);
        file.putInt(3);
        file.putLong(tensors.size());
        file.put(meta.array(), 0, meta.limit());
        file.put(info.array(), 0, info.position());
        int headerLen = file.position();
        int dataStart = (int) align(headerLen);
        file.position(dataStart);
        for (int i = 0; i < tensors.size(); i++) {
            Tensor t = tensors.get(i);
            file.position(dataStart + (int) offsets[i]);
            for (float f : t.data) {
                file.putFloat(f);
            }
        }
        int total = dataStart + (int) cursor;
        Files.write(path, java.util.Arrays.copyOf(file.array(), total));
    }

    private static long align(long v) {
        long r = v % ALIGNMENT;
        return r == 0 ? v : v + (ALIGNMENT - r);
    }

    private static String sha256(Path p) throws IOException {
        return ai.enr.core.io.Hashing.sha256Hex(p);
    }
}
