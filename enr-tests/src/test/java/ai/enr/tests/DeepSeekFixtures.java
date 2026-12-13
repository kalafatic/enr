package ai.enr.tests;

import ai.enr.core.tensor.DType;
import ai.enr.loader.api.Architecture;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.api.ModelFormat;
import ai.enr.loader.api.TensorEntry;
import ai.enr.loader.api.TensorStores;
import ai.enr.loader.api.TokenizerInfo;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Random;
import java.util.TreeMap;

/**
 * Synthetic DeepSeek V2/V3/R1 ({@code deepseek2}) fixtures: a tiny MLA + dense +
 * MoE model with the real tensor names and GGUF layouts. Used to exercise the
 * loader, the descriptor/planner and the full executor without shipping a
 * multi-gigabyte model. These are synthetic tests, never real-model evidence.
 */
final class DeepSeekFixtures {

    static final int VOCAB = 12;
    static final int N_EMB = 16;
    static final int N_HEAD = 2;
    static final int KEY_MLA = 8;      // nope (4) + rope (4)
    static final int ROPE = 4;
    static final int NOPE = KEY_MLA - ROPE;
    static final int V_HEAD = 4;
    static final int KV_LORA = 6;
    static final int Q_LORA = 5;
    static final int FF_DENSE = 10;
    static final int EXPERTS = 4;
    static final int EXPERTS_USED = 2;
    static final int FF_EXP = 6;
    static final int SHARED = 1;
    static final int BLOCKS = 2;
    static final int DENSE_LEAD = 1;
    static final int MAX_SEQ = 16;

    private DeepSeekFixtures() {
    }

    static Architecture architecture() {
        return new Architecture()
                .family("deepseek2")
                .vocabSize(VOCAB)
                .dModel(N_EMB)
                .numHeads(N_HEAD)
                .numKvHeads(1)
                .numBlocks(BLOCKS)
                .dff(FF_DENSE)
                .maxSeqLen(MAX_SEQ)
                .normType("rms_norm")
                .normEps(1e-5f)
                .activationType("swiglu")
                .positionalEncoding("rope")
                .ropeTheta(10000.0f)
                .ropeDim(ROPE)
                .keyLength(KEY_MLA)
                .valueLength(V_HEAD)
                .vHeadDim(V_HEAD)
                .kvLoraRank(KV_LORA)
                .qLoraRank(Q_LORA)
                .leadingDenseBlockCount(DENSE_LEAD)
                .expertCount(EXPERTS)
                .expertUsedCount(EXPERTS_USED)
                .expertFfnLength(FF_EXP)
                .expertSharedCount(SHARED)
                .expertWeightsNorm(true)
                .expertWeightsScale(1.0f);
    }

    static LoadedModel eagerModel() {
        Random rnd = new Random(20261213);
        List<TensorEntry> tensors = new ArrayList<>();
        int[] id = {0};

        tensors.add(w2d(id, "token_embd.weight", VOCAB, N_EMB, rnd));
        for (int il = 0; il < BLOCKS; il++) {
            String p = "blk." + il + ".";
            tensors.add(vec(id, p + "attn_norm.weight", N_EMB, rnd));
            tensors.add(vec(id, p + "attn_q_a_norm.weight", Q_LORA, rnd));
            tensors.add(vec(id, p + "attn_kv_a_norm.weight", KV_LORA, rnd));
            tensors.add(w2d(id, p + "attn_q_a.weight", N_EMB, Q_LORA, rnd));
            tensors.add(w2d(id, p + "attn_q_b.weight", Q_LORA, N_HEAD * KEY_MLA, rnd));
            tensors.add(w2d(id, p + "attn_kv_a_mqa.weight", N_EMB, KV_LORA + ROPE, rnd));
            tensors.add(w3d(id, p + "attn_k_b.weight", NOPE, KV_LORA, N_HEAD, rnd));
            tensors.add(w3d(id, p + "attn_v_b.weight", KV_LORA, V_HEAD, N_HEAD, rnd));
            tensors.add(w2d(id, p + "attn_output.weight", N_HEAD * V_HEAD, N_EMB, rnd));
            tensors.add(vec(id, p + "ffn_norm.weight", N_EMB, rnd));
            if (il < DENSE_LEAD) {
                tensors.add(w2d(id, p + "ffn_gate.weight", N_EMB, FF_DENSE, rnd));
                tensors.add(w2d(id, p + "ffn_up.weight", N_EMB, FF_DENSE, rnd));
                tensors.add(w2d(id, p + "ffn_down.weight", FF_DENSE, N_EMB, rnd));
            } else {
                tensors.add(w2d(id, p + "ffn_gate_inp.weight", N_EMB, EXPERTS, rnd));
                tensors.add(vec(id, p + "ffn_exp_probs_b.bias", EXPERTS, rnd));
                tensors.add(w3d(id, p + "ffn_gate_exps.weight", N_EMB, FF_EXP, EXPERTS, rnd));
                tensors.add(w3d(id, p + "ffn_up_exps.weight", N_EMB, FF_EXP, EXPERTS, rnd));
                tensors.add(w3d(id, p + "ffn_down_exps.weight", FF_EXP, N_EMB, EXPERTS, rnd));
                tensors.add(w2d(id, p + "ffn_gate_shexp.weight", N_EMB, FF_EXP * SHARED, rnd));
                tensors.add(w2d(id, p + "ffn_up_shexp.weight", N_EMB, FF_EXP * SHARED, rnd));
                tensors.add(w2d(id, p + "ffn_down_shexp.weight", FF_EXP * SHARED, N_EMB, rnd));
            }
        }
        tensors.add(vec(id, "output_norm.weight", N_EMB, rnd));
        tensors.add(w2d(id, "output.weight", N_EMB, VOCAB, rnd));

        TokenizerInfo tok = tokenizer();
        return new LoadedModel(ModelFormat.EVO_V2, "2.0", "deepseek2-synthetic", 0, "",
                architecture(), tok, new LinkedHashMap<>(), tensors);
    }

    static TokenizerInfo tokenizer() {
        TokenizerInfo tok = new TokenizerInfo().type("BPE").vocabSize(VOCAB)
                .bosTokenId(1).eosTokenId(2).unkTokenId(0).padTokenId(0)
                .chatTemplate("");
        String[] tokens = {"<unk>", "<s>", "</s>", "a", "b", "c", "d", " ", ".", "x", "y", "z"};
        for (int i = 0; i < tokens.length; i++) {
            tok.addToken(tokens[i], i);
        }
        return tok;
    }

    // ---- eager tensors (canonical layout for 2-D/1-D; GGUF order for 3-D) ----

    private static TensorEntry w2d(int[] id, String name, int in, int out, Random rnd) {
        float[] data = random(rnd, in * out);
        return entry(id, name, new long[]{in, out}, data);
    }

    private static TensorEntry vec(int[] id, String name, int n, Random rnd) {
        return entry(id, name, new long[]{n}, random(rnd, n));
    }

    private static TensorEntry w3d(int[] id, String name, int dims0, int dims1, int heads, Random rnd) {
        return entry(id, name, new long[]{dims0, dims1, heads}, random(rnd, dims0 * dims1 * heads));
    }

    private static TensorEntry entry(int[] id, String name, long[] shape, float[] data) {
        return new TensorEntry(id[0]++, name, DType.F32, shape, 0, 0,
                data.length * 4L, data.length * 4L, 0, "", TensorStores.eager(data));
    }

    private static float[] random(Random rnd, int n) {
        float[] a = new float[n];
        for (int i = 0; i < n; i++) {
            a[i] = (float) (rnd.nextGaussian() * 0.15);
        }
        return a;
    }

    // ---- minimal GGUF v3 writer producing the same tiny deepseek2 model ----

    private static final String[] TOKEN_TEXT =
            {"<unk>", "<s>", "</s>", "a", "b", "c", "d", " ", ".", "x", "y", "z"};

    static Path writeGguf(Path dir) throws IOException {
        List<TensorEntry> tensors = new ArrayList<>(eagerModel().tensors());
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        List<Object[]> kvs = new ArrayList<>();
        kvs.add(kv("general.architecture", "deepseek2"));
        kvs.add(kv("general.alignment", 32));
        kvs.add(kv("deepseek2.embedding_length", N_EMB));
        kvs.add(kv("deepseek2.attention.head_count", N_HEAD));
        kvs.add(kv("deepseek2.attention.head_count_kv", 1));
        kvs.add(kv("deepseek2.block_count", BLOCKS));
        kvs.add(kv("deepseek2.feed_forward_length", FF_DENSE));
        kvs.add(kv("deepseek2.context_length", MAX_SEQ));
        kvs.add(kv("deepseek2.attention.layer_norm_rms_epsilon", 1e-5f));
        kvs.add(kv("deepseek2.rope.freq_base", 10000.0f));
        kvs.add(kv("deepseek2.rope.dimension_count", ROPE));
        kvs.add(kv("deepseek2.attention.key_length_mla", KEY_MLA));
        kvs.add(kv("deepseek2.attention.value_length_mla", V_HEAD));
        kvs.add(kv("deepseek2.attention.kv_lora_rank", KV_LORA));
        kvs.add(kv("deepseek2.attention.q_lora_rank", Q_LORA));
        kvs.add(kv("deepseek2.leading_dense_block_count", DENSE_LEAD));
        kvs.add(kv("deepseek2.expert_count", EXPERTS));
        kvs.add(kv("deepseek2.expert_used_count", EXPERTS_USED));
        kvs.add(kv("deepseek2.expert_shared_count", SHARED));
        kvs.add(kv("deepseek2.expert_feed_forward_length", FF_EXP));
        kvs.add(kv("deepseek2.expert_weights_norm", true));
        kvs.add(kvArray("tokenizer.ggml.tokens", List.of(TOKEN_TEXT)));
        kvs.add(kv("tokenizer.ggml.bos_token_id", 1));
        kvs.add(kv("tokenizer.ggml.eos_token_id", 2));
        kvs.add(kv("tokenizer.ggml.unknown_token_id", 0));
        kvs.add(kv("tokenizer.ggml.padding_token_id", 0));

        writeHeader(out, tensors.size(), kvs.size());
        for (Object[] kv : kvs) {
            writeString(out, (String) kv[0]);
            writeU32(out, (Integer) kv[1]);
            writeValue(out, (Integer) kv[1], kv[2]);
        }

        // Tensor infos, with data offsets aligned to 32 bytes.
        long dataOffset = 0;
        long[] offsets = new long[tensors.size()];
        for (int i = 0; i < tensors.size(); i++) {
            TensorEntry t = tensors.get(i);
            dataOffset = align(dataOffset, 32);
            offsets[i] = dataOffset;
            dataOffset += t.elementCount() * 4L;
        }
        for (int i = 0; i < tensors.size(); i++) {
            TensorEntry t = tensors.get(i);
            writeString(out, t.name());
            long[] shape = t.shape();
            writeU32(out, shape.length);
            for (long d : shape) {
                writeU64(out, d);
            }
            writeU32(out, 0); // GGML_TYPE_F32
            writeU64(out, offsets[i]);
        }
        while (out.size() % 32 != 0) {
            out.write(0);
        }
        ByteBuffer data = ByteBuffer.allocate((int) dataOffset).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < tensors.size(); i++) {
            TensorEntry t = tensors.get(i);
            float[] floats = t.loadFloats();
            data.position((int) offsets[i]);
            for (float f : floats) {
                data.putFloat(f);
            }
        }
        out.write(data.array());
        Path file = dir.resolve("deepseek2-tiny.gguf");
        Files.write(file, out.toByteArray());
        return file;
    }

    private static Object[] kv(String key, Object value) {
        int type = switch (value) {
            case String s -> 8;
            case Boolean b -> 7;
            case Float f -> 6;
            case Integer i -> 4;
            default -> throw new IllegalArgumentException("unsupported kv type " + value.getClass());
        };
        return new Object[]{key, type, value};
    }

    private static Object[] kvArray(String key, List<String> values) {
        return new Object[]{key, 9, values};
    }

    private static void writeHeader(ByteArrayOutputStream out, long tensorCount, long kvCount) {
        out.writeBytes("GGUF".getBytes(StandardCharsets.US_ASCII));
        writeU32(out, 3);
        writeU64(out, tensorCount);
        writeU64(out, kvCount);
    }

    @SuppressWarnings("unchecked")
    private static void writeValue(ByteArrayOutputStream out, int type, Object value) {
        switch (type) {
            case 4 -> writeU32(out, (Integer) value);
            case 6 -> writeU32(out, Float.floatToIntBits((Float) value));
            case 7 -> out.write(((Boolean) value) ? 1 : 0);
            case 8 -> writeString(out, (String) value);
            case 9 -> {
                List<String> values = (List<String>) value;
                writeU32(out, 8); // element type STRING
                writeU64(out, values.size());
                for (String s : values) {
                    writeString(out, s);
                }
            }
            default -> throw new IllegalArgumentException("unsupported kv type " + type);
        }
    }

    private static void writeString(ByteArrayOutputStream out, String s) {
        byte[] b = s.getBytes(StandardCharsets.UTF_8);
        writeU64(out, b.length);
        out.writeBytes(b);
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

    private static long align(long value, long alignment) {
        return (value + alignment - 1) / alignment * alignment;
    }
}
