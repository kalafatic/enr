package ai.enr.tests;

import ai.enr.core.gguf.GgufQuant;
import ai.enr.inference.arch.ArchitectureAdapter;
import ai.enr.inference.arch.ArchitectureDescriptor;
import ai.enr.inference.arch.ArchitectureRegistry;
import ai.enr.inference.arch.ExecutionPlanner;
import ai.enr.inference.arch.GgufModelView;
import ai.enr.inference.arch.RuntimeCapabilities;
import ai.enr.tokenizer.EvoBpeTokenizer;
import org.junit.jupiter.api.Test;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Framework and primitive regression coverage for the remaining adapter wave:
 * descriptor/planner contracts for dense/MoE/hybrid families, SentencePiece
 * tokenization, and the Q3_K/IQ4_NL dequantization fixes.
 */
class RemainingArchitectureSupportTest {

    private final ArchitectureRegistry registry = ArchitectureRegistry.withBuiltins();

    @Test
    void remainingAdaptersRecognizeAndPlanExecutable() {
        check("gemma", "gemma", base("gemma", 2048, 8, 4, 26, 16384, Map.of(), List.of()));
        check("gemma2", "gemma2", base("gemma2", 2304, 8, 4, 26, 9216,
                Map.of("gemma2.attn_logit_softcapping", 50f,
                        "gemma2.final_logit_softcapping", 30f,
                        "gemma2.attention.sliding_window", 4096),
                List.of("blk.0.post_attention_norm.weight", "blk.0.post_ffw_norm.weight")));
        check("gemma3", "gemma3", base("gemma3", 640, 4, 1, 18, 2048,
                Map.of("gemma3.final_logit_softcapping", 30f,
                        "gemma3.attention.sliding_window", 512),
                List.of("blk.0.attn_q_norm.weight", "blk.0.attn_k_norm.weight",
                        "blk.0.post_attention_norm.weight", "blk.0.post_ffw_norm.weight")));
        check("phi2", "phi2", base("phi2", 2560, 32, 32, 32, 10240,
                Map.of("phi2.attention.layer_norm_epsilon", 1e-5f),
                List.of("blk.0.attn_norm.bias", "blk.0.ffn_up.bias", "blk.0.ffn_down.bias",
                        "blk.0.attn_output.bias", "output.bias")));
        check("phi3", "phi3", base("phi3", 3072, 32, 32, 32, 8192,
                Map.of("phi3.rope.dimension_count", 96),
                List.of("blk.0.attn_qkv.weight")));
        check("phimoe", "phimoe", base("phimoe", 4096, 32, 8, 32, 6400,
                Map.of("phimoe.block_count", 32, "phimoe.expert_count", 16,
                        "phimoe.expert_used_count", 2, "phimoe.expert_feed_forward_length", 6400,
                        "phimoe.feed_forward_length", 6400),
                List.of("blk.0.attn_qkv.weight")));
        check("nemotron", "nemotron", base("nemotron", 3072, 24, 8, 32, 9216,
                Map.of("nemotron.attention.layer_norm_epsilon", 1e-5f,
                        "nemotron.rope.freq_base", 10000f),
                List.of("blk.0.attn_norm.bias", "blk.0.ffn_norm.bias", "output_norm.bias")));

        Map<String, Object> mimo = base("mimo2", 4096, 64, 8, 48, 2048,
                Map.of("mimo2.attention.key_length", 192,
                        "mimo2.attention.value_length", 128,
                        "mimo2.attention.head_count_kv", List.of(4, 8, 8),
                        "mimo2.attention.sliding_window", 128,
                        "mimo2.attention.sliding_window_pattern", List.of(0, 1, 1),
                        "mimo2.attention.value_scale", 0.707f,
                        "mimo2.expert_count", 256, "mimo2.expert_used_count", 8,
                        "mimo2.expert_feed_forward_length", 2048,
                        "mimo2.nextn_predict_layers", 0),
                List.of("blk.0.attn_sinks.weight"));
        mimo.put("mimo2.attention.head_count_kv", List.of(4, 8, 8));
        mimo.put("mimo2.block_count", 3);
        mimo.put("mimo2.attention.sliding_window_pattern", List.of(0, 1, 1));
        check("mimo2", "mimo2", mimo);

        Map<String, Object> ds = base("deepseek", 2048, 16, 16, 28, 10944,
                Map.of("deepseek.leading_dense_block_count", 1,
                        "deepseek.expert_count", 64, "deepseek.expert_used_count", 6,
                        "deepseek.expert_shared_count", 2,
                        "deepseek.expert_feed_forward_length", 1408,
                        "deepseek.expert_weights_scale", 1f),
                List.of());
        ArchitectureDescriptor dd = check("deepseek", "deepseek", ds);
        assertNull(dd.mla());
        assertNotNull(dd.moe());
        assertTrue(dd.requiredCapabilities().contains(ArchitectureDescriptor.Capability.MOE_TOPK));

        Map<String, Object> nh = base("nemotron_h", 4096, 32, 8, 4, 8192, Map.of(), List.of());
        nh.put("nemotron_h.attention.head_count_kv", List.of(0, 8, 0, 8));
        nh.put("nemotron_h.feed_forward_length", List.of(0, 0, 8192, 0));
        nh.put("nemotron_h.ssm.conv_kernel", 4);
        nh.put("nemotron_h.ssm.inner_size", 4096);
        nh.put("nemotron_h.ssm.state_size", 128);
        nh.put("nemotron_h.ssm.time_step_rank", 32);
        nh.put("nemotron_h.ssm.group_count", 8);
        ArchitectureDescriptor hd = check("nemotron_h", "nemotron_h", nh);
        assertTrue(hd.requiredCapabilities().contains(ArchitectureDescriptor.Capability.MAMBA2_SSM));
        assertEquals(ArchitectureDescriptor.RopeType.NONE, hd.rope().type());

        Map<String, Object> nhm = new LinkedHashMap<>(nh);
        nhm.put("general.architecture", "nemotron_h_moe");
        nhm.put("nemotron_h_moe.embedding_length", 4096);
        nhm.put("nemotron_h_moe.attention.head_count", 32);
        nhm.put("nemotron_h_moe.block_count", 4);
        nhm.put("nemotron_h_moe.context_length", 8192);
        nhm.put("nemotron_h_moe.attention.layer_norm_rms_epsilon", 1e-5f);
        nhm.put("nemotron_h_moe.expert_count", 8);
        nhm.put("nemotron_h_moe.expert_used_count", 2);
        nhm.put("nemotron_h_moe.expert_feed_forward_length", 1024);
        nhm.put("nemotron_h_moe.expert_shared_feed_forward_length", 1024);
        nhm.put("nemotron_h_moe.expert_shared_count", 1);
        nhm.put("nemotron_h_moe.expert_weights_norm", true);
        nhm.put("nemotron_h_moe.expert_weights_scale", 1f);
        nhm.remove("nemotron_h.embedding_length");
        nhm.remove("nemotron_h.attention.head_count");
        nhm.remove("nemotron_h.block_count");
        nhm.remove("nemotron_h.context_length");
        nhm.remove("nemotron_h.attention.layer_norm_rms_epsilon");
        check("nemotron_h_moe", "nemotron_h", nhm);
    }

    private ArchitectureDescriptor check(String family, String expectedId, Map<String, Object> kv) {
        return check(family, expectedId, kv, List.of());
    }

    private ArchitectureDescriptor check(String family, String expectedId, Map<String, Object> kv,
                                         List<String> extraTensors) {
        GgufModelView view = new GgufModelView(kv, tensors(extraTensors));
        ArchitectureAdapter adapter = registry.find(family).orElseThrow(
                () -> new AssertionError("no adapter for " + family));
        assertEquals(expectedId, adapter.id());
        ArchitectureDescriptor d = adapter.describe(view);
        assertEquals(family, d.family());
        var plan = new ExecutionPlanner().plan(d, RuntimeCapabilities.current());
        assertTrue(plan.executable(), family + " not executable: " + plan.missing());
        return d;
    }

    @Test
    void sentencePieceGreedyTokenizationHonoursAddSpacePrefix() {
        Map<String, Integer> vocab = new LinkedHashMap<>();
        vocab.put("<bos>", 0);
        vocab.put("The", 1);
        vocab.put("▁The", 2);
        vocab.put("▁capital", 3);
        vocab.put("▁of", 4);
        vocab.put("▁France", 5);
        vocab.put("▁is", 6);
        EvoBpeTokenizer noPrefix = new EvoBpeTokenizer(vocab, 0, -1, -1, -1, List.of(), null, "", false);
        assertArrayEquals(new int[]{1, 3, 4, 5, 6},
                noPrefix.encodeToArray("The capital of France is"));
        EvoBpeTokenizer withPrefix = new EvoBpeTokenizer(vocab, 0, -1, -1, -1, List.of(), null, "", true);
        assertArrayEquals(new int[]{2, 3, 4, 5, 6},
                withPrefix.encodeToArray("The capital of France is"));
        assertEquals(" The capital of France is",
                withPrefix.decode(List.of(2, 3, 4, 5, 6)));
    }

    @Test
    void q3KScaleUnpackingRegression() {
        byte[] raw = hex("00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000021324354657687980a1b2c3d003c");
        float[] out = new float[256];
        GgufQuant.dequantizeBlock(out, 0, raw, 0, GgufQuant.GGML_TYPE_Q3_K);
        assertEquals(-4f, out[0], 1e-6f);
        assertEquals(-72f, out[16], 1e-6f);
        assertEquals(116f, out[32], 1e-6f);
        assertEquals(48f, out[48], 1e-6f);
        assertEquals(-20f, out[64], 1e-6f);
        assertEquals(-24f, out[80], 1e-6f);
    }

    @Test
    void iq4NlDequantizationMatchesReferenceTable() {
        byte[] raw = new byte[18];
        raw[0] = 0x00;
        raw[1] = 0x3c; // fp16 1.0
        for (int j = 0; j < 16; j++) raw[2 + j] = (byte) j;
        float[] out = new float[32];
        GgufQuant.dequantizeBlock(out, 0, raw, 0, GgufQuant.GGML_TYPE_IQ4_NL);
        assertEquals(-127f, out[0], 1e-6f);
        assertEquals(113f, out[15], 1e-6f);
        assertEquals(-127f, out[16], 1e-6f);
        float[] full = GgufQuant.dequantize(GgufQuant.GGML_TYPE_IQ4_NL, raw, 32);
        assertArrayEquals(out, full);
    }

    private static Map<String, Object> base(String family, int dModel, int heads, int kvHeads,
                                            int blocks, int dff, Map<String, Object> extras,
                                            List<String> extraTensors) {
        Map<String, Object> kv = new LinkedHashMap<>();
        kv.put("general.architecture", family);
        kv.put(family + ".embedding_length", dModel);
        kv.put(family + ".attention.head_count", heads);
        kv.put(family + ".attention.head_count_kv", kvHeads);
        kv.put(family + ".block_count", blocks);
        kv.put(family + ".feed_forward_length", dff);
        kv.put(family + ".context_length", 131072);
        kv.put(family + ".attention.layer_norm_rms_epsilon", 1e-5f);
        kv.put(family + ".rope.freq_base", 10000f);
        if (family.equals("gemma2") || family.equals("gemma3")) {
            kv.put(family + ".attention.key_length", 256);
            kv.put(family + ".attention.value_length", 256);
        }
        kv.put("tokenizer.ggml.tokens", List.of("<unk>", "<s>", "</s>"));
        kv.putAll(extras);
        return kv;
    }

    private static List<String> tensors(List<String> extras) {
        List<String> out = new java.util.ArrayList<>(List.of(
                "token_embd.weight", "output_norm.weight", "output.weight",
                "blk.0.attn_norm.weight", "blk.0.ffn_norm.weight",
                "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight",
                "blk.0.attn_output.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight",
                "blk.0.ffn_down.weight", "blk.0.ffn_gate_inp.weight",
                "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight",
                "blk.0.ffn_down_exps.weight", "blk.0.ffn_gate_shexp.weight",
                "blk.0.ffn_up_shexp.weight", "blk.0.ffn_down_shexp.weight",
                "blk.0.attn_qkv.weight"));
        out.addAll(extras);
        return out;
    }

    private static byte[] hex(String s) {
        byte[] out = new byte[s.length() / 2];
        for (int i = 0; i < out.length; i++) {
            out[i] = (byte) Integer.parseInt(s.substring(i * 2, i * 2 + 2), 16);
        }
        return out;
    }
}
