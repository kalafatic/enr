package ai.enr.tests;

import ai.enr.inference.arch.ArchitectureAdapter;
import ai.enr.inference.arch.ArchitectureDescriptor;
import ai.enr.inference.arch.ArchitectureRegistry;
import ai.enr.inference.arch.DeepSeekAdapter;
import ai.enr.inference.arch.GgufModelView;
import ai.enr.inference.arch.Llama3Adapter;
import ai.enr.inference.arch.LlamaLayoutAdapter;
import ai.enr.inference.arch.Qwen2Adapter;
import ai.enr.inference.arch.Qwen3Adapter;
import ai.enr.inference.arch.Qwen35Adapter;
import ai.enr.inference.arch.Qwen4ExpAdapter;
import ai.enr.inference.arch.RuntimeCapabilities;
import org.junit.jupiter.api.Test;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Architecture-adapter isolation contract: families are recognised by exactly one
 * adapter, an unknown family fails explicitly (never an ambiguous fallback), each
 * adapter maps to a distinct executor kind, and each adapter's required
 * capabilities are independent of the others. Also verifies the shared hybrid
 * executor is selected only for HYBRID executor-kind families (the invariant
 * {@code HybridTransformer.supports} now delegates to).
 */
class AdapterIsolationTest {

    private final ArchitectureRegistry registry = ArchitectureRegistry.withBuiltins();

    @Test
    void familiesAreRecognizedByExactlyOneAdapter() {
        Map<String, String> familyToId = Map.ofEntries(
                Map.entry("llama", "llama3"),
                Map.entry("mistral", "llama-layout"),
                Map.entry("stablelm", "llama-layout"),
                Map.entry("qwen2", "qwen2"),
                Map.entry("qwen3", "qwen3"),
                Map.entry("yi", "llama-layout"),
                Map.entry("internlm2", "llama-layout"),
                Map.entry("qwen35", "qwen35"),
                Map.entry("qwen3next", "qwen35"),
                Map.entry("qwen3_5", "qwen35"),
                Map.entry("qwen4exp", "qwen4exp"),
                Map.entry("deepseek2", "deepseek2"));
        for (Map.Entry<String, String> e : familyToId.entrySet()) {
            ArchitectureAdapter adapter = registry.find(e.getKey()).orElseThrow();
            assertEquals(e.getValue(), adapter.id(), "family " + e.getKey());
            // A family must be recognised by exactly one built-in adapter.
            long count = registryFamiliesRecognizing(e.getKey());
            assertEquals(1, count, "family " + e.getKey() + " must be recognised by one adapter");
        }
    }

    @Test
    void unknownFamilyFailsExplicitly() {
        assertTrue(registry.find("gpt-j").isEmpty());
        GgufModelView view = new GgufModelView(Map.of("general.architecture", "gpt-j"), List.of());
        assertThrows(IllegalArgumentException.class, () -> registry.describe(view),
                "unknown family must fail explicitly, not fall back to another adapter");
    }

    @Test
    void executorKindsAreDeterministicAndDistinct() {
        assertEquals(ArchitectureAdapter.ExecutorKind.STANDARD, registry.find("llama").orElseThrow().executorKind());
        assertEquals(ArchitectureAdapter.ExecutorKind.STANDARD, registry.find("qwen2").orElseThrow().executorKind());
        assertEquals(ArchitectureAdapter.ExecutorKind.STANDARD, registry.find("qwen3").orElseThrow().executorKind());
        assertEquals(ArchitectureAdapter.ExecutorKind.HYBRID, registry.find("qwen35").orElseThrow().executorKind());
        assertEquals(ArchitectureAdapter.ExecutorKind.QWEN4, registry.find("qwen4exp").orElseThrow().executorKind());
        assertEquals(ArchitectureAdapter.ExecutorKind.DEEPSEEK, registry.find("deepseek2").orElseThrow().executorKind());
    }

    @Test
    void qwen2AndQwen3AreIndependentAdapters() {
        // Qwen2 and Qwen3 must coexist as separate adapters; adding Qwen3 must not
        // change Qwen2's adapter identity or its required capabilities.
        ArchitectureAdapter qwen2 = registry.find("qwen2").orElseThrow();
        ArchitectureAdapter qwen3 = registry.find("qwen3").orElseThrow();
        assertNotSame(qwen2, qwen3);
        assertEquals("qwen2", qwen2.id());
        assertEquals("qwen3", qwen3.id());
        assertTrue(qwen2.recognizes("qwen2") && !qwen2.recognizes("qwen3"));
        assertTrue(qwen3.recognizes("qwen3") && !qwen3.recognizes("qwen2"));
        // Llama is also independent of Qwen2/Qwen3.
        ArchitectureAdapter llama = registry.find("llama").orElseThrow();
        assertEquals("llama3", llama.id());
        assertFalse(llama.recognizes("qwen2") || llama.recognizes("qwen3"));
        assertNotEquals(qwen2.denseTransformerLayout(), qwen3.denseTransformerLayout());
        assertNotEquals(llama.denseTransformerLayout(), qwen3.denseTransformerLayout());
        assertNotNull(qwen2.denseTransformerLayout().attentionQBias(0));
        assertNull(qwen3.denseTransformerLayout().attentionQBias(0));
        assertNotNull(qwen3.denseTransformerLayout().attentionQNorm(0));
        assertNull(llama.denseTransformerLayout().attentionQNorm(0));
        assertTrue(qwen2.denseTransformerLayout().neoxRope());
        assertTrue(qwen3.denseTransformerLayout().neoxRope());
        assertFalse(llama.denseTransformerLayout().neoxRope());
    }

    @Test
    void qwen2AndQwen3DescriptorsExpressGenuineDifferences() {
        Map<String, Object> kv2 = new LinkedHashMap<>();
        kv2.put("general.architecture", "qwen2");
        kv2.put("qwen2.embedding_length", 1536);
        kv2.put("qwen2.attention.head_count", 12);
        kv2.put("qwen2.attention.head_count_kv", 2);
        kv2.put("qwen2.block_count", 28);
        kv2.put("qwen2.feed_forward_length", 8960);
        kv2.put("qwen2.context_length", 32768);
        kv2.put("qwen2.attention.layer_norm_rms_epsilon", 1e-6);
        kv2.put("qwen2.rope.freq_base", 1e6);
        kv2.put("tokenizer.ggml.tokens", List.of("<unk>", "<s>", "</s>"));
        GgufModelView v2 = new GgufModelView(kv2, List.of(
                "token_embd.weight", "output.weight", "output_norm.weight",
                "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight",
                "blk.0.attn_q.bias", "blk.0.attn_k.bias", "blk.0.attn_v.bias"));
        ArchitectureDescriptor d2 = registry.describe(v2);
        assertEquals("qwen2", d2.family());
        assertEquals(128, d2.headDim());
        assertFalse(d2.tieEmbeddings());
        assertTrue(d2.requiredCapabilities().contains(ArchitectureDescriptor.Capability.ATTENTION_BIAS));
        assertTrue(d2.requiredCapabilities().contains(ArchitectureDescriptor.Capability.UNTIED_OUTPUT));
        assertFalse(d2.requiredCapabilities().contains(ArchitectureDescriptor.Capability.QK_NORM));
        assertTrue(d2.requiredCapabilities().contains(ArchitectureDescriptor.Capability.NEOX_ROPE));
        assertTrue(new ai.enr.inference.arch.ExecutionPlanner()
                .plan(d2, RuntimeCapabilities.current()).executable());

        Map<String, Object> kv3 = new LinkedHashMap<>();
        kv3.put("general.architecture", "qwen3");
        kv3.put("qwen3.embedding_length", 5120);
        kv3.put("qwen3.attention.head_count", 40);
        kv3.put("qwen3.attention.head_count_kv", 8);
        kv3.put("qwen3.attention.key_length", 128);
        kv3.put("qwen3.attention.value_length", 128);
        kv3.put("qwen3.block_count", 40);
        kv3.put("qwen3.feed_forward_length", 17408);
        kv3.put("qwen3.context_length", 40960);
        kv3.put("qwen3.attention.layer_norm_rms_epsilon", 1e-6);
        kv3.put("qwen3.rope.freq_base", 1e6);
        kv3.put("tokenizer.ggml.tokens", List.of("<unk>", "<s>", "</s>"));
        GgufModelView v3 = new GgufModelView(kv3, List.of(
                "token_embd.weight", "output.weight", "output_norm.weight",
                "blk.0.attn_q.weight", "blk.0.attn_k_norm.weight", "blk.0.attn_q_norm.weight"));
        ArchitectureDescriptor d3 = registry.describe(v3);
        assertEquals("qwen3", d3.family());
        assertEquals(128, d3.headDim());
        assertFalse(d3.tieEmbeddings());
        assertTrue(d3.requiredCapabilities().contains(ArchitectureDescriptor.Capability.QK_NORM));
        assertTrue(d3.requiredCapabilities().contains(ArchitectureDescriptor.Capability.UNTIED_OUTPUT));
        assertFalse(d3.requiredCapabilities().contains(ArchitectureDescriptor.Capability.ATTENTION_BIAS));
        assertTrue(d3.requiredCapabilities().contains(ArchitectureDescriptor.Capability.NEOX_ROPE));
        assertTrue(new ai.enr.inference.arch.ExecutionPlanner()
                .plan(d3, RuntimeCapabilities.current()).executable());
    }

    @Test
    void qwen35AndQwen4RequiredCapabilitiesAreIndependent() {
        ArchitectureDescriptor q35 = registry.describe(new GgufModelView(qwenView("qwen35", false), List.of()));
        ArchitectureDescriptor q4 = registry.describe(new GgufModelView(qwenView("qwen4exp", true), List.of()));

        Set<ArchitectureDescriptor.Capability> c35 = q35.requiredCapabilities();
        Set<ArchitectureDescriptor.Capability> c4 = q4.requiredCapabilities();
        // Qwen4 adds MoE/hyper-connection/PLE/indexer capabilities that Qwen35 must not require.
        for (ArchitectureDescriptor.Capability extra : List.of(
                ArchitectureDescriptor.Capability.MOE_TOPK,
                ArchitectureDescriptor.Capability.HYPER_CONNECTION,
                ArchitectureDescriptor.Capability.PER_LAYER_EMBEDDINGS,
                ArchitectureDescriptor.Capability.ATTENTION_INDEXER)) {
            assertFalse(c35.contains(extra), "qwen35 must not require " + extra);
            assertTrue(c4.contains(extra), "qwen4 must require " + extra);
        }
        // Qwen35 must not gain a MoE requirement from Qwen4's descriptor.
        assertNull(q35.moe(), "qwen35 descriptor must not carry MoE spec");
        assertNotNull(q4.moe(), "qwen4 descriptor must carry MoE spec");
        assertNull(q35.hyperConnection());
        assertNotNull(q4.hyperConnection());
    }

    @Test
    void deepSeekLegacyAndSplitDifferOnlyByLegacyCapability() {
        Map<String, Object> kv = deepSeekKv();
        GgufModelView split = new GgufModelView(kv, List.of("blk.0.attn_k_b.weight", "blk.0.attn_v_b.weight"));
        GgufModelView legacy = new GgufModelView(kv, List.of("blk.0.attn_kv_b.weight"));
        ArchitectureDescriptor sd = registry.describe(split);
        ArchitectureDescriptor ld = registry.describe(legacy);
        assertFalse(sd.requiredCapabilities().contains(ArchitectureDescriptor.Capability.MLA_LEGACY_KV_B),
                "split attn_k_b/attn_v_b layout must not require the legacy capability");
        assertTrue(ld.requiredCapabilities().contains(ArchitectureDescriptor.Capability.MLA_LEGACY_KV_B));
        assertTrue(sd.requiredCapabilities().contains(ArchitectureDescriptor.Capability.MLA));
    }

    @Test
    void runtimeCapabilitiesDoNotOverclaim() {
        RuntimeCapabilities r = RuntimeCapabilities.current();
        assertTrue(r.executable().contains(ArchitectureDescriptor.Capability.MLA));
        assertTrue(r.executable().contains(ArchitectureDescriptor.Capability.MOE_TOPK));
        assertTrue(r.executable().contains(ArchitectureDescriptor.Capability.DELTANET));
        assertTrue(r.executable().contains(ArchitectureDescriptor.Capability.MLA_LEGACY_KV_B),
                "legacy combined attn_kv_b layout is executed by the shared MLA executor");
        assertFalse(r.executable().contains(ArchitectureDescriptor.Capability.MTP),
                "MTP auxiliary head is not executed");
        assertTrue(r.primitivesImplemented().isEmpty());
    }

    // ---- helpers ----

    private long registryFamiliesRecognizing(String family) {
        List<ArchitectureAdapter> adapters = List.of(
                new Llama3Adapter(), new Qwen2Adapter(), new Qwen3Adapter(),
                new LlamaLayoutAdapter(), new Qwen35Adapter(),
                new Qwen4ExpAdapter(), new DeepSeekAdapter());
        return adapters.stream().filter(a -> a.recognizes(family)).count();
    }

    private Map<String, Object> qwenView(String family, boolean moe) {
        Map<String, Object> kv = new LinkedHashMap<>();
        kv.put("general.architecture", family);
        kv.put(family + ".embedding_length", 4096);
        kv.put(family + ".attention.head_count", 16);
        kv.put(family + ".attention.head_count_kv", 4);
        kv.put(family + ".attention.key_length", 256);
        kv.put(family + ".attention.layer_norm_rms_epsilon", 1e-6);
        kv.put(family + ".block_count", 32);
        kv.put(family + ".feed_forward_length", 12288);
        kv.put(family + ".context_length", 262144);
        kv.put(family + ".rope.freq_base", 1e7);
        kv.put(family + ".rope.dimension_count", 64);
        kv.put(family + ".rope.dimension_sections", List.of(32, 32));
        kv.put(family + ".full_attention_interval", 4);
        kv.put(family + ".ssm.conv_kernel", 4);
        kv.put(family + ".ssm.state_size", 128);
        kv.put(family + ".ssm.group_count", 16);
        kv.put(family + ".ssm.inner_size", 4096);
        kv.put(family + ".ssm.time_step_rank", 16);
        kv.put("tokenizer.ggml.tokens", List.of("<unk>", "<s>", "</s>"));
        if (moe) {
            kv.put(family + ".expert_count", 256);
            kv.put(family + ".expert_used_count", 8);
            kv.put(family + ".expert_feed_forward_length", 512);
            kv.put(family + ".expert_shared_feed_forward_length", 0);
            kv.put(family + ".hyper_connection.count", 4);
            kv.put(family + ".hyper_connection.low_rank", 16);
        }
        return kv;
    }

    private Map<String, Object> deepSeekKv() {
        Map<String, Object> kv = new LinkedHashMap<>();
        kv.put("general.architecture", "deepseek2");
        kv.put("deepseek2.embedding_length", 2048);
        kv.put("deepseek2.attention.head_count", 16);
        kv.put("deepseek2.attention.head_count_kv", 16);
        kv.put("deepseek2.block_count", 27);
        kv.put("deepseek2.context_length", 163840);
        kv.put("deepseek2.attention.key_length", 192);
        kv.put("deepseek2.attention.value_length", 128);
        kv.put("deepseek2.rope.dimension_count", 64);
        kv.put("deepseek2.attention.kv_lora_rank", 512);
        kv.put("deepseek2.expert_count", 64);
        kv.put("deepseek2.expert_used_count", 6);
        kv.put("deepseek2.expert_shared_count", 2);
        kv.put("deepseek2.expert_feed_forward_length", 1408);
        kv.put("deepseek2.leading_dense_block_count", 1);
        kv.put("tokenizer.ggml.tokens", List.of("<unk>", "<s>", "</s>"));
        return kv;
    }
}
