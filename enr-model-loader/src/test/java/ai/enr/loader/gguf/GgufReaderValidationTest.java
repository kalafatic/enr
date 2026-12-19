package ai.enr.loader.gguf;

import ai.enr.core.gguf.GgufQuant;
import ai.enr.loader.api.Architecture;
import ai.enr.loader.api.LoadException;
import ai.enr.loader.api.LoadedModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Malformed-GGUF validation: header bounds, tensor dimensions/overflow,
 * quantized block divisibility, alignment, payload bounds, duplicate metadata
 * and tensor names, and architecture head-count invariants. These checks mirror
 * the validation performed by llama.cpp's gguf_init_from_file.
 */
class GgufReaderValidationTest {

    @TempDir
    Path tempDir;

    private record Kv(String key, int type, Object value) {
    }

    private record TensorSpec(String name, long[] dims, int ggmlType, long offset) {
    }

    private static Kv u32(String key, long value) {
        return new Kv(key, 4, value);
    }

    private static Kv i32(String key, int value) {
        return new Kv(key, 5, value);
    }

    private static Kv string(String key, String value) {
        return new Kv(key, 8, value);
    }

    private static Kv strings(String key, List<String> values) {
        return new Kv(key, 9, values);
    }

    private static Kv f32(String key, float value) {
        return new Kv(key, 6, value);
    }

    private static List<Kv> validLlamaKv(String family) {
        List<Kv> kv = new ArrayList<>();
        kv.add(string("general.architecture", family));
        kv.add(u32("general.alignment", 32));
        kv.add(u32(family + ".embedding_length", 4));
        kv.add(u32(family + ".attention.head_count", 1));
        kv.add(u32(family + ".attention.head_count_kv", 1));
        kv.add(u32(family + ".block_count", 1));
        kv.add(u32(family + ".feed_forward_length", 8));
        kv.add(u32(family + ".context_length", 16));
        kv.add(u32(family + ".vocab_size", 2));
        kv.add(f32(family + ".attention.layer_norm_rms_epsilon", 1e-5f));
        kv.add(f32(family + ".rope.freq_base", 10000f));
        kv.add(strings("tokenizer.ggml.tokens", List.of("<unk>", "<s>")));
        return kv;
    }

    private static List<TensorSpec> validTensors() {
        return List.of(new TensorSpec("token_embd.weight", new long[]{4, 2},
                GgufQuant.GGML_TYPE_F32, 0));
    }

    private Path writeGguf(List<Kv> kvs, List<TensorSpec> tensors, long alignment, byte[] data)
            throws Exception {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        out.writeBytes("GGUF".getBytes(StandardCharsets.US_ASCII));
        writeU32(out, 3);
        writeU64(out, tensors.size());
        writeU64(out, kvs.size());
        for (Kv kv : kvs) {
            writeString(out, kv.key());
            writeU32(out, kv.type());
            writeValue(out, kv.type(), kv.value());
        }
        for (TensorSpec t : tensors) {
            writeString(out, t.name());
            writeU32(out, t.dims().length);
            for (long d : t.dims()) {
                writeU64(out, d);
            }
            writeU32(out, t.ggmlType());
            writeU64(out, t.offset());
        }
        long align = alignment > 0 ? alignment : 32;
        while (out.size() % align != 0) {
            out.write(0);
        }
        out.writeBytes(data);
        Path file = Files.createTempFile(tempDir, "test-", ".gguf");
        Files.write(file, out.toByteArray());
        return file;
    }

    private static void writeValue(ByteArrayOutputStream out, int type, Object value) {
        switch (type) {
            case 4, 6 -> writeU32(out, type == 6
                    ? Float.floatToIntBits((Float) value)
                    : ((Number) value).intValue());
            case 5 -> writeU32(out, (Integer) value);
            case 7 -> out.write(((Boolean) value) ? 1 : 0);
            case 8 -> writeString(out, (String) value);
            case 9 -> {
                @SuppressWarnings("unchecked")
                List<String> values = (List<String>) value;
                writeU32(out, 8);
                writeU64(out, values.size());
                for (String v : values) {
                    writeString(out, v);
                }
            }
            default -> throw new IllegalArgumentException("unsupported test kv type " + type);
        }
    }

    private static void writeString(ByteArrayOutputStream out, String s) {
        byte[] bytes = s.getBytes(StandardCharsets.UTF_8);
        writeU64(out, bytes.length);
        out.writeBytes(bytes);
    }

    private static void writeU32(ByteArrayOutputStream out, int v) {
        out.write(v & 0xff);
        out.write((v >>> 8) & 0xff);
        out.write((v >>> 16) & 0xff);
        out.write((v >>> 24) & 0xff);
    }

    private static void writeU64(ByteArrayOutputStream out, long v) {
        for (int i = 0; i < 8; i++) {
            out.write((int) ((v >>> (8 * i)) & 0xff));
        }
    }

    private static byte[] f32Data(int floats) {
        return new byte[floats * 4];
    }

    @Test
    void validMinimalGgufLoads() throws Exception {
        Path file = writeGguf(validLlamaKv("llama"), validTensors(), 32, f32Data(8));
        LoadedModel model = new GgufReader().read(file, false);
        assertEquals("llama", model.architecture().family());
        assertArrayEquals(new long[]{2, 4}, model.requireTensor("token_embd.weight").shape());
        assertTrue(model.architecture().embeddingTied(), "no output.weight => tied embeddings");
    }

    @Test
    void qwen35AliasFamilyIsLoadedWithItsOwnMetadataPrefix() throws Exception {
        Path file = writeGguf(validLlamaKv("qwen3_5"), validTensors(), 32, f32Data(8));
        LoadedModel model = new GgufReader().read(file, false);
        assertEquals("qwen3_5", model.architecture().family());
        assertEquals(4, model.architecture().dModel());
    }

    @Test
    void rejectsTruncatedTensorPayload() throws Exception {
        Path file = writeGguf(validLlamaKv("llama"), validTensors(), 32, new byte[16]);
        LoadException e = assertThrows(LoadException.class, () -> new GgufReader().read(file, false));
        assertTrue(e.getMessage().contains("payload exceeds file size"), e.getMessage());
    }

    @Test
    void rejectsNonPositiveTensorDimension() throws Exception {
        List<TensorSpec> tensors = List.of(new TensorSpec("token_embd.weight", new long[]{4, 0},
                GgufQuant.GGML_TYPE_F32, 0));
        Path file = writeGguf(validLlamaKv("llama"), tensors, 32, new byte[32]);
        LoadException e = assertThrows(LoadException.class, () -> new GgufReader().read(file, false));
        assertTrue(e.getMessage().contains("non-positive dimension"), e.getMessage());
    }

    @Test
    void rejectsOverflowingTensorDimensionProduct() throws Exception {
        List<TensorSpec> tensors = List.of(new TensorSpec("token_embd.weight",
                new long[]{Long.MAX_VALUE, 2}, GgufQuant.GGML_TYPE_F32, 0));
        Path file = writeGguf(validLlamaKv("llama"), tensors, 32, new byte[32]);
        LoadException e = assertThrows(LoadException.class, () -> new GgufReader().read(file, false));
        assertTrue(e.getMessage().contains("overflows"), e.getMessage());
    }

    @Test
    void rejectsQuantizedRowNotDivisibleByBlockSize() throws Exception {
        List<TensorSpec> tensors = List.of(new TensorSpec("blk.0.attn_q.weight",
                new long[]{16, 2}, GgufQuant.GGML_TYPE_Q4_0, 0));
        Path file = writeGguf(validLlamaKv("llama"), tensors, 32, new byte[32]);
        LoadException e = assertThrows(LoadException.class, () -> new GgufReader().read(file, false));
        assertTrue(e.getMessage().contains("not a multiple of block size"), e.getMessage());
    }

    @Test
    void rejectsInvalidAlignment() throws Exception {
        List<Kv> kv = validLlamaKv("llama");
        kv.set(1, u32("general.alignment", 24));
        Path file = writeGguf(kv, validTensors(), 32, f32Data(8));
        LoadException e = assertThrows(LoadException.class, () -> new GgufReader().read(file, false));
        assertTrue(e.getMessage().contains("Invalid GGUF alignment"), e.getMessage());
    }

    @Test
    void rejectsZeroAlignment() throws Exception {
        List<Kv> kv = validLlamaKv("llama");
        kv.set(1, u32("general.alignment", 0));
        Path file = writeGguf(kv, validTensors(), 32, f32Data(8));
        LoadException e = assertThrows(LoadException.class, () -> new GgufReader().read(file, false));
        assertTrue(e.getMessage().contains("Invalid GGUF alignment"), e.getMessage());
    }

    @Test
    void rejectsUnalignedTensorOffset() throws Exception {
        List<TensorSpec> tensors = List.of(new TensorSpec("token_embd.weight", new long[]{4, 2},
                GgufQuant.GGML_TYPE_F32, 8));
        Path file = writeGguf(validLlamaKv("llama"), tensors, 32, f32Data(16));
        LoadException e = assertThrows(LoadException.class, () -> new GgufReader().read(file, false));
        assertTrue(e.getMessage().contains("not aligned"), e.getMessage());
    }

    @Test
    void rejectsDuplicateTensorNames() throws Exception {
        List<TensorSpec> tensors = List.of(
                new TensorSpec("token_embd.weight", new long[]{4, 2}, GgufQuant.GGML_TYPE_F32, 0),
                new TensorSpec("token_embd.weight", new long[]{4, 2}, GgufQuant.GGML_TYPE_F32, 32));
        Path file = writeGguf(validLlamaKv("llama"), tensors, 32, f32Data(16));
        LoadException e = assertThrows(LoadException.class, () -> new GgufReader().read(file, false));
        assertTrue(e.getMessage().contains("Duplicate GGUF tensor name"), e.getMessage());
    }

    @Test
    void rejectsDuplicateMetadataKeys() throws Exception {
        List<Kv> kv = validLlamaKv("llama");
        kv.add(string("general.architecture", "llama"));
        Path file = writeGguf(kv, validTensors(), 32, f32Data(8));
        LoadException e = assertThrows(LoadException.class, () -> new GgufReader().read(file, false));
        assertTrue(e.getMessage().contains("Duplicate GGUF metadata key"), e.getMessage());
    }

    @Test
    void rejectsIndivisibleOrNegativeKvHeadCounts() throws Exception {
        List<Kv> kv = validLlamaKv("llama");
        kv.set(3, u32("llama.attention.head_count", 8));
        kv.set(4, u32("llama.attention.head_count_kv", 3));
        Path indivisible = writeGguf(kv, validTensors(), 32, f32Data(8));
        LoadException e = assertThrows(LoadException.class, () -> new GgufReader().read(indivisible, false));
        assertTrue(e.getMessage().contains("num_kv_heads"), e.getMessage());

        List<Kv> negativeKv = validLlamaKv("llama");
        negativeKv.set(4, i32("llama.attention.head_count_kv", -1));
        Path negative = writeGguf(negativeKv, validTensors(), 32, f32Data(8));
        LoadException e2 = assertThrows(LoadException.class, () -> new GgufReader().read(negative, false));
        assertTrue(e2.getMessage().contains("head_count_kv"), e2.getMessage());
    }

    @Test
    void architectureValidateRejectsInvalidKvHeads() {
        Architecture indivisible = new Architecture()
                .family("llama").vocabSize(16).dModel(8).numHeads(2).numKvHeads(3)
                .numBlocks(1).dff(16).maxSeqLen(32);
        assertThrows(LoadException.class, indivisible::validate);

        Architecture negative = new Architecture()
                .family("llama").vocabSize(16).dModel(8).numHeads(2).numKvHeads(-1)
                .numBlocks(1).dff(16).maxSeqLen(32);
        assertThrows(LoadException.class, negative::validate);
    }
}
