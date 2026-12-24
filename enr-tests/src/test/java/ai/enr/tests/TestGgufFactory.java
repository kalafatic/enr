package ai.enr.tests;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** Minimal synthetic split-aware GGUF writer for download integration tests. */
final class TestGgufFactory {
    private static final int ALIGNMENT = 32;

    record Tensor(String name, long[] dims, float[] data) {
        long elements() { long n = 1; for (long d : dims) n *= d; return n; }
    }

    record TwoShards(Path shard0, Path shard1) {}

    static TwoShards twoShards(Path dir, String quant) throws IOException {
        Files.createDirectories(dir);
        String prefix = "tiny-" + quant;
        Path s0 = dir.resolve(prefix + "-00001-of-00002.gguf");
        Path s1 = dir.resolve(prefix + "-00002-of-00002.gguf");
        List<Tensor> l0 = List.of(
                new Tensor("token_embd.weight", new long[]{4, 8}, arange(32)),
                new Tensor("output.weight", new long[]{8, 4}, arange(32)));
        List<Tensor> l1 = List.of(
                new Tensor("blk.0.attn_norm.weight", new long[]{4}, arange(4)),
                new Tensor("blk.0.ffn_norm.weight", new long[]{4}, arange(4)));
        writeShard(s0, 0, 2, 4, l0);
        writeShard(s1, 1, 2, 4, l1);
        return new TwoShards(s0, s1);
    }

    private static float[] arange(int n) {
        float[] f = new float[n];
        for (int i = 0; i < n; i++) f[i] = i;
        return f;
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

    static void writeShard(Path path, int splitNo, int splitCount, int totalTensors,
                           List<Tensor> tensors) throws IOException {
        ByteBuffer meta = ByteBuffer.allocate(1 << 16).order(ByteOrder.LITTLE_ENDIAN);
        List<String> vocab = new ArrayList<>();
        vocab.add("<unk>");
        for (int i = 0; i < 7; i++) vocab.add("t" + i);
        meta.putLong(19);
        putKv(meta, "general.architecture", 8); putString(meta, "llama");
        putKv(meta, "general.name", 8); putString(meta, "tiny-split");
        putKv(meta, "general.alignment", 4); meta.putInt(ALIGNMENT);
        putKv(meta, "llama.vocab_size", 4); meta.putInt(8);
        putKv(meta, "llama.embedding_length", 4); meta.putInt(4);
        putKv(meta, "llama.block_count", 4); meta.putInt(1);
        putKv(meta, "llama.feed_forward_length", 4); meta.putInt(8);
        putKv(meta, "llama.context_length", 4); meta.putInt(32);
        putKv(meta, "llama.attention.head_count", 4); meta.putInt(2);
        putKv(meta, "llama.attention.head_count_kv", 4); meta.putInt(2);
        putKv(meta, "llama.attention.layer_norm_rms_epsilon", 6); meta.putFloat(1e-5f);
        putKv(meta, "tokenizer.ggml.model", 8); putString(meta, "gpt2");
        putKv(meta, "tokenizer.ggml.tokens", 9); meta.putInt(8); meta.putLong(vocab.size());
        for (String t : vocab) putString(meta, t);
        putKv(meta, "tokenizer.ggml.merges", 9); meta.putInt(8); meta.putLong(0);
        putKv(meta, "tokenizer.ggml.bos_token_id", 4); meta.putInt(1);
        putKv(meta, "tokenizer.ggml.eos_token_id", 4); meta.putInt(2);
        putKv(meta, "split.count", 4); meta.putInt(splitCount);
        putKv(meta, "split.no", 4); meta.putInt(splitNo);
        putKv(meta, "split.tensors.count", 4); meta.putInt(totalTensors);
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
            for (long d : t.dims()) info.putLong(d);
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
            for (float f : t.data()) file.putFloat(f);
        }
        int total = dataStart + (int) cursor;
        Files.write(path, Arrays.copyOf(file.array(), total));
    }

    private static long align(long v) {
        long r = v % ALIGNMENT;
        return r == 0 ? v : v + (ALIGNMENT - r);
    }
}
