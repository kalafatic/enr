package ai.enr.tests;

import ai.enr.inference.arch.ArchitectureAdapter;
import ai.enr.inference.arch.ArchitectureDescriptor;
import ai.enr.inference.arch.ArchitectureRegistry;
import ai.enr.inference.arch.DeepSeekAdapter;
import ai.enr.inference.arch.GgufModelView;
import ai.enr.inference.arch.LlamaLayoutAdapter;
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
                Map.entry("llama", "llama-layout"),
                Map.entry("mistral", "llama-layout"),
                Map.entry("stablelm", "llama-layout"),
                Map.entry("qwen2", "llama-layout"),
                Map.entry("qwen3", "llama-layout"),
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
        assertEquals(ArchitectureAdapter.ExecutorKind.HYBRID, registry.find("qwen35").orElseThrow().executorKind());
        assertEquals(ArchitectureAdapter.ExecutorKind.QWEN4, registry.find("qwen4exp").orElseThrow().executorKind());
        assertEquals(ArchitectureAdapter.ExecutorKind.DEEPSEEK, registry.find("deepseek2").orElseThrow().executorKind());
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
