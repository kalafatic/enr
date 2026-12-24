package ai.enr.manager.download;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** Minimal synthetic split-aware GGUF writer for acquisition tests. */
final class TestGgufFixtures {

    static final int ALIGNMENT = 32;

    record Tensor(String name, long[] dims, float[] data) {
        long elements() {
            long n = 1;
            for (long d : dims) {
                n *= d;
            }
            return n;
        }
    }

    record ShardFixture(Path shard0, Path shard1, long size0, long size1) {
    }

    static float[] arange(float start, int n) {
        float[] f = new float[n];
        for (int i = 0; i < n; i++) {
            f[i] = start + i;
        }
        return f;
    }

    static ShardFixture twoShards(Path dir, String quant) throws IOException {
        Files.createDirectories(dir);
        String prefix = "tiny-" + quant;
        Path shard0 = dir.resolve(prefix + "-00001-of-00002.gguf");
        Path shard1 = dir.resolve(prefix + "-00002-of-00002.gguf");
        List<Tensor> s0 = List.of(
                new Tensor("token_embd.weight", new long[]{4, 8}, arange(0, 32)),
                new Tensor("output.weight", new long[]{8, 4}, arange(100, 32)));
        List<Tensor> s1 = List.of(
                new Tensor("blk.0.attn_norm.weight", new long[]{4}, arange(400, 4)),
                new Tensor("blk.0.ffn_norm.weight", new long[]{4}, arange(500, 4)));
        writeShard(shard0, 0, 2, 4, s0);
        writeShard(shard1, 1, 2, 4, s1);
        return new ShardFixture(shard0, shard1, Files.size(shard0), Files.size(shard1));
    }

    private static void putString(ByteBuffer b, String s) {
        byte[] bytes = s.getBytes(StandardCharsets.UTF_8);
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

    static void writeShard(Path path, int splitNo, int splitCount, int totalTensors,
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
            putString(info, t.name());
            info.putInt(t.dims().length);
            for (long d : t.dims()) {
                info.putLong(d);
            }
            info.putInt(0);
            info.putLong(offsets[i]);
        }

        ByteBuffer file = ByteBuffer.allocate((int) (cursor + (1 << 16)))
                .order(ByteOrder.LITTLE_ENDIAN);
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
            for (float f : t.data()) {
                file.putFloat(f);
            }
        }
        int total = dataStart + (int) cursor;
        Files.write(path, Arrays.copyOf(file.array(), total));
    }

    private static long align(long v) {
        long r = v % ALIGNMENT;
        return r == 0 ? v : v + (ALIGNMENT - r);
    }
}
