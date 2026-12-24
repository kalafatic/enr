package ai.enr.loader.gguf;

import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.api.TensorEntry;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies GGUF split (shard) discovery, reassembly and validation for the
 * llama.cpp {@code <prefix>-0000N-of-0000M.gguf} convention. Shards are written
 * here directly (F32, alignment 32) and read back through {@link GgufReader};
 * no ordinary byte concatenation is involved.
 */
class GgufSplitTest {

    private static final int ALIGNMENT = 32;

    private record Tensor(String name, long[] dims, float[] data) {
        long elements() {
            long n = 1;
            for (long d : dims) {
                n *= d;
            }
            return n;
        }
    }

    private static List<Tensor> modelTensors() {
        List<Tensor> t = new ArrayList<>();
        t.add(new Tensor("token_embd.weight", new long[]{4, 16}, arange(0, 64)));
        t.add(new Tensor("output.weight", new long[]{16, 4}, arange(100, 64)));
        t.add(new Tensor("blk.0.attn_q.weight", new long[]{4, 4}, arange(200, 16)));
        t.add(new Tensor("blk.0.attn_k.weight", new long[]{4, 4}, arange(300, 16)));
        t.add(new Tensor("blk.0.attn_norm.weight", new long[]{4}, arange(400, 4)));
        t.add(new Tensor("blk.0.ffn_norm.weight", new long[]{4}, arange(500, 4)));
        return t;
    }

    private static float[] arange(float start, int n) {
        float[] f = new float[n];
        for (int i = 0; i < n; i++) {
            f[i] = start + i;
        }
        return f;
    }

    private static void putString(ByteBuffer b, String s) {
        byte[] bytes = s.getBytes(java.nio.charset.StandardCharsets.UTF_8);
        b.putLong(bytes.length);
        b.put(bytes);
    }

    private static void putKvString(ByteBuffer b, String key, String value) {
        putString(b, key);
        b.putInt(8);
        putString(b, value);
    }

    private static void putKvU32(ByteBuffer b, String key, int value) {
        putString(b, key);
        b.putInt(4);
        b.putInt(value);
    }

    private static void putKvF32(ByteBuffer b, String key, float value) {
        putString(b, key);
        b.putInt(6);
        b.putFloat(value);
    }

    private static void putKvStringArray(ByteBuffer b, String key, List<String> values) {
        putString(b, key);
        b.putInt(9);
        b.putInt(8); // element type: string
        b.putLong(values.size());
        for (String v : values) {
            putString(b, v);
        }
    }

    /** Writes one shard of a synthetic llama-family GGUF model. */
    private static void writeShard(Path path, int splitNo, int splitCount, int totalTensors,
                                   List<Tensor> tensors) throws IOException {
        // ---- metadata ----
        ByteBuffer meta = ByteBuffer.allocate(1 << 16).order(ByteOrder.LITTLE_ENDIAN);
        List<String> vocab = new ArrayList<>();
        vocab.add("<unk>");
        for (int i = 0; i < 15; i++) {
            vocab.add("t" + i);
        }
        meta.putLong(19); // 16 base + 3 split.* metadata keys
        putKvString(meta, "general.architecture", "llama");
        putKvString(meta, "general.name", "tiny-split");
        putKvU32(meta, "general.alignment", ALIGNMENT);
        putKvU32(meta, "llama.vocab_size", 16);
        putKvU32(meta, "llama.embedding_length", 4);
        putKvU32(meta, "llama.block_count", 1);
        putKvU32(meta, "llama.feed_forward_length", 8);
        putKvU32(meta, "llama.context_length", 32);
        putKvU32(meta, "llama.attention.head_count", 2);
        putKvU32(meta, "llama.attention.head_count_kv", 2);
        putKvF32(meta, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
        putKvString(meta, "tokenizer.ggml.model", "gpt2");
        putKvStringArray(meta, "tokenizer.ggml.tokens", vocab);
        putKvStringArray(meta, "tokenizer.ggml.merges", List.of());
        putKvU32(meta, "tokenizer.ggml.bos_token_id", 1);
        putKvU32(meta, "tokenizer.ggml.eos_token_id", 2);
        putKvU32(meta, "split.count", splitCount);
        putKvU32(meta, "split.no", splitNo);
        putKvU32(meta, "split.tensors.count", totalTensors);
        meta.flip();

        // ---- tensor info header ----
        ByteBuffer info = ByteBuffer.allocate(1 << 16).order(ByteOrder.LITTLE_ENDIAN);
        long[] offsets = new long[tensors.size()];
        long cursor = 0;
        for (int i = 0; i < tensors.size(); i++) {
            Tensor t = tensors.get(i);
            cursor = align(cursor);
            offsets[i] = cursor;
            cursor += t.elements() * 4L;
        }
        for (int i = 0; i < tensors.size(); i++) {
            Tensor t = tensors.get(i);
            putString(info, t.name);
            info.putInt(t.dims.length);
            for (long d : t.dims) {
                info.putLong(d);
            }
            info.putInt(0); // ggml type F32
            info.putLong(offsets[i]);
        }

        // ---- assemble file: header then aligned data section ----
        ByteBuffer file = ByteBuffer.allocate((int) (cursor + (1 << 16))).order(ByteOrder.LITTLE_ENDIAN);
        file.putInt(0x46554747); // "GGUF"
        file.putInt(3);          // version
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

    @Test
    void discoverShardsMatchesNaming() throws Exception {
        Path base = Path.of("qwen4-35b-00001-of-00003.gguf");
        List<Path> shards = GgufSplit.discoverShards(base, 3);
        assertEquals(List.of(
                Path.of("qwen4-35b-00001-of-00003.gguf"),
                Path.of("qwen4-35b-00002-of-00003.gguf"),
                Path.of("qwen4-35b-00003-of-00003.gguf")), shards);
    }

    @Test
    void twoShardRoundTripReadsEveryTensor(@TempDir Path dir) throws Exception {
        List<Tensor> all = modelTensors();
        Path shard0 = dir.resolve("tiny-00001-of-00002.gguf");
        Path shard1 = dir.resolve("tiny-00002-of-00002.gguf");
        writeShard(shard0, 0, 2, all.size(), all.subList(0, 3));
        writeShard(shard1, 1, 2, all.size(), all.subList(3, 6));

        GgufReader reader = new GgufReader();
        LoadedModel model = reader.read(shard0, false);

        assertEquals("llama", model.architecture().family());
        assertEquals(4, model.architecture().dModel());
        assertEquals(1, model.architecture().numBlocks());
        assertEquals(all.size(), model.tensors().size());

        Set<String> names = new java.util.HashSet<>();
        for (TensorEntry e : model.tensors()) {
            names.add(e.name());
        }
        for (Tensor t : all) {
            assertTrue(names.contains(t.name()), "missing tensor " + t.name());
        }

        // This tensor lives in shard 1; its bytes must be read from that shard.
        TensorEntry norm = model.requireTensor("blk.0.ffn_norm.weight");
        assertArrayEquals(arange(500, 4), norm.loadFloats());
        // A tensor from shard 0 must also read correctly.
        assertArrayEquals(arange(0, 64), model.requireTensor("token_embd.weight").loadFloats());
    }

    @Test
    void missingShardFailsExplicitly(@TempDir Path dir) throws Exception {
        List<Tensor> all = modelTensors();
        writeShard(dir.resolve("tiny-00001-of-00002.gguf"), 0, 2, all.size(), all.subList(0, 3));
        // shard 00002 intentionally absent
        GgufReader reader = new GgufReader();
        assertThrows(ai.enr.loader.api.LoadException.class,
                () -> reader.read(dir.resolve("tiny-00001-of-00002.gguf"), false));
    }

    @Test
    void firstShardMustBeSplitZero(@TempDir Path dir) throws Exception {
        List<Tensor> all = modelTensors();
        Path shard0 = dir.resolve("tiny-00001-of-00002.gguf");
        Path shard1 = dir.resolve("tiny-00002-of-00002.gguf");
        // shard0 written with split.no=1 (invalid)
        writeShard(shard0, 1, 2, all.size(), all.subList(0, 3));
        writeShard(shard1, 1, 2, all.size(), all.subList(3, 6));
        GgufReader reader = new GgufReader();
        assertThrows(ai.enr.loader.api.LoadException.class, () -> reader.read(shard0, false));
    }

    @Test
    void duplicateTensorAcrossShardsFails(@TempDir Path dir) throws Exception {
        List<Tensor> all = modelTensors();
        Path shard0 = dir.resolve("tiny-00001-of-00002.gguf");
        Path shard1 = dir.resolve("tiny-00002-of-00002.gguf");
        // Both shards claim the same tensor name.
        List<Tensor> dup = List.of(all.get(0));
        writeShard(shard0, 0, 2, all.size(), dup);
        writeShard(shard1, 1, 2, all.size(), dup);
        GgufReader reader = new GgufReader();
        assertThrows(ai.enr.loader.api.LoadException.class, () -> reader.read(shard0, false));
    }
}
