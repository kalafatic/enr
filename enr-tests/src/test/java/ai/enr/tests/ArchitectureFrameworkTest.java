package ai.enr.tests;

import ai.enr.inference.arch.ArchitectureAdapter;
import ai.enr.inference.arch.ArchitectureDescriptor;
import ai.enr.inference.arch.ArchitectureRegistry;
import ai.enr.inference.arch.ExecutionPlan;
import ai.enr.inference.arch.ExecutionPlanner;
import ai.enr.inference.arch.GgufModelView;
import ai.enr.inference.arch.ModelIntrospector;
import ai.enr.inference.arch.RuntimeCapabilities;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Extensible architecture framework: registry/adapters, descriptor parsing,
 * capability detection + missing-capability diagnostics, and extensibility —
 * validated against the REAL MiMo (qwen35) and Qwen4 (qwen4exp) GGUFs when present.
 */
class ArchitectureFrameworkTest {

    private static final Path MIMO = Path.of(System.getProperty("user.home"),
            ".enr/models/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf");
    private static final Path QWEN4 = Path.of(System.getProperty("user.home"), ".enr/models/qwen4/qwen4.gguf");

    @Test
    void registryRecognizesBuiltInFamiliesIndependently() {
        ArchitectureRegistry registry = ArchitectureRegistry.withBuiltins();
        for (String family : new String[]{"llama", "mistral", "stablelm", "qwen2", "qwen3", "yi", "internlm2",
                "qwen35", "qwen3next", "qwen4exp", "deepseek2"}) {
            assertTrue(registry.recognizes(family), "must recognize " + family);
        }
        assertFalse(registry.recognizes("totally-unknown"));
        assertTrue(registry.families().contains("qwen35"));
        assertTrue(registry.families().contains("qwen4exp"));
        assertTrue(registry.families().contains("deepseek2"));
    }

    @Test
    void standardLlamaLayoutIsExecutable() {
        Map<String, Object> kv = new LinkedHashMap<>();
        kv.put("general.architecture", "llama");
        kv.put("llama.embedding_length", 4096);
        kv.put("llama.attention.head_count", 32);
        kv.put("llama.attention.head_count_kv", 8);
        kv.put("llama.block_count", 32);
        kv.put("llama.feed_forward_length", 14336);
        kv.put("llama.context_length", 8192);
        kv.put("llama.attention.layer_norm_rms_epsilon", 1e-5);
        kv.put("llama.rope.freq_base", 500000.0);
        kv.put("llama.rope.dimension_count", 128);
        GgufModelView view = new GgufModelView(kv, List.of("token_embd.weight", "output_norm.weight"));

        ArchitectureDescriptor d = ArchitectureRegistry.withBuiltins().describe(view);
        assertEquals("llama", d.family());
        assertEquals(32, d.numBlocks());
        assertTrue(d.layerMixers().stream().allMatch(k -> k == ArchitectureDescriptor.TokenMixerKind.FULL_ATTENTION));
        assertEquals(ArchitectureDescriptor.NormVariant.RMS_NORM, d.normVariant());

        ExecutionPlan plan = new ExecutionPlanner().plan(d, RuntimeCapabilities.current());
        assertTrue(plan.executable(), "standard llama must be executable; missing=" + plan.missing());
        assertTrue(plan.missing().isEmpty());
    }

    @Test
    void realMiMoDescriptorAndPlan() throws Exception {
        Assumptions.assumeTrue(Files.exists(MIMO), "MiMo GGUF not present");
        ExecutionPlan plan = new ModelIntrospector().introspect(MIMO);
        ArchitectureDescriptor d = plan.descriptor();

        assertEquals("qwen35", d.family());
        assertEquals(32, d.numBlocks());
        long deltaNet = d.layerMixers().stream()
                .filter(k -> k == ArchitectureDescriptor.TokenMixerKind.LINEAR_ATTENTION_DELTANET).count();
        long fullAttn = d.layerMixers().stream()
                .filter(k -> k == ArchitectureDescriptor.TokenMixerKind.FULL_ATTENTION).count();
        assertEquals(24, deltaNet, "3 of every 4 layers are Gated DeltaNet");
        assertEquals(8, fullAttn, "1 of every 4 layers is full attention");
        assertNotNull(d.ssm(), "must have an SSM/DeltaNet spec");
        assertEquals(4096, d.ssm().innerSize());
        assertEquals(128, d.ssm().stateSize());
        assertEquals(ArchitectureDescriptor.RopeType.MROPE, d.rope().type());
        assertEquals(ArchitectureDescriptor.NormVariant.RMS_NORM, d.normVariant());

        // The shared hybrid executor implements every capability MiMo requires.
        assertTrue(plan.executable(), "MiMo must be executable by the hybrid executor; missing="
                + plan.missing());
        assertTrue(plan.missing().isEmpty());
    }

    @Test
    void realQwen4DescriptorAndPlan() throws Exception {
        Assumptions.assumeTrue(Files.exists(QWEN4), "Qwen4 GGUF not present");
        ExecutionPlan plan = new ModelIntrospector().introspect(QWEN4);
        ArchitectureDescriptor d = plan.descriptor();

        assertEquals("qwen4exp", d.family());
        assertEquals(41, d.numBlocks());
        assertTrue(d.isHybrid(), "Qwen4 combines DeltaNet + attention");
        assertNotNull(d.moe(), "Qwen4 is MoE");
        assertEquals(256, d.moe().expertCount());
        assertEquals(8, d.moe().expertsPerToken());
        assertNotNull(d.hyperConnection());
        assertEquals(4, d.hyperConnection().count());

        // Qwen4's primary executor (hyper-connections, PLE, MoE, hybrid DeltaNet +
        // dense gated attention up to the model's indexer top-k) is wired, so the
        // planner reports it executable. MTP is an optional head, not required for
        // primary next-token inference.
        assertTrue(plan.executable(), "Qwen4 primary executor is wired; missing=" + plan.missing());
        assertTrue(plan.missing().isEmpty(), "missing=" + plan.missing());
    }

    @Test
    void legacyDeepSeekCombinedKvBIsExecutable() {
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
        GgufModelView view = new GgufModelView(kv,
                List.of("blk.0.attn_kv_b.weight", "blk.0.attn_q.weight"));

        ArchitectureDescriptor d = ArchitectureRegistry.withBuiltins().describe(view);
        assertNotNull(d.mla());
        assertEquals(128, d.mla().nopeHeadDim());
        assertEquals(64, d.mla().ropeHeadDim());
        assertEquals(128, d.mla().vHeadDim());
        ExecutionPlan plan = new ExecutionPlanner().plan(d, RuntimeCapabilities.current());
        assertTrue(plan.executable(),
                "legacy combined attn_kv_b layout is now executed by the shared MLA executor: "
                        + plan.missing());
        assertFalse(plan.missing().stream()
                        .anyMatch(m -> m.capability() == ArchitectureDescriptor.Capability.MLA_LEGACY_KV_B),
                "legacy combined attn_kv_b must not be reported missing");
    }

    @Test
    void plannerReportsUnimplementedCapability() {
        // Missing-capability diagnostics remain explicit for capabilities the
        // runtime does not provide (MTP/NextN execution is still not implemented).
        ArchitectureAdapter requiresMtp = new ArchitectureAdapter() {
            @Override
            public String id() {
                return "mtp-only";
            }

            @Override
            public boolean recognizes(String family) {
                return "mtp-only".equals(family);
            }

            @Override
            public ArchitectureDescriptor describe(GgufModelView view) {
                return new ArchitectureDescriptor("mtp-only", 16, 8, 1, 1, 8, 1, 16, 64, 1e-5f, false,
                        ArchitectureDescriptor.NormVariant.RMS_NORM,
                        new ArchitectureDescriptor.RopeSpec(ArchitectureDescriptor.RopeType.NONE, 0, 1f, 1f, List.of()),
                        List.of(ArchitectureDescriptor.TokenMixerKind.FULL_ATTENTION),
                        List.of(ArchitectureDescriptor.MlpKind.DENSE_SWIGLU), null, null, null, null,
                        EnumSet.of(ArchitectureDescriptor.Capability.DENSE_SWIGLU,
                                ArchitectureDescriptor.Capability.MTP));
            }
        };
        ArchitectureRegistry registry = new ArchitectureRegistry();
        registry.register(requiresMtp);
        Map<String, Object> kv = new LinkedHashMap<>();
        kv.put("general.architecture", "mtp-only");
        ArchitectureDescriptor d = registry.describe(new GgufModelView(kv, List.of()));
        ExecutionPlan plan = new ExecutionPlanner().plan(d, RuntimeCapabilities.current());
        assertFalse(plan.executable());
        assertMissing(plan, ArchitectureDescriptor.Capability.MTP);
        assertFalse(plan.missing().stream().anyMatch(m ->
                m.capability() == ArchitectureDescriptor.Capability.DENSE_SWIGLU));
    }

    @Test
    void deepSeekDescriptorFromMetadataIsExecutable() {
        Map<String, Object> kv = new LinkedHashMap<>();
        kv.put("general.architecture", "deepseek2");
        kv.put("deepseek2.embedding_length", 7168);
        kv.put("deepseek2.attention.head_count", 128);
        kv.put("deepseek2.attention.head_count_kv", 1);
        kv.put("deepseek2.block_count", 61);
        kv.put("deepseek2.context_length", 163840);
        kv.put("deepseek2.attention.key_length_mla", 192);
        kv.put("deepseek2.attention.value_length_mla", 128);
        kv.put("deepseek2.rope.dimension_count", 64);
        kv.put("deepseek2.attention.kv_lora_rank", 512);
        kv.put("deepseek2.attention.q_lora_rank", 1536);
        kv.put("deepseek2.expert_count", 256);
        kv.put("deepseek2.expert_used_count", 8);
        kv.put("deepseek2.expert_shared_count", 1);
        kv.put("deepseek2.expert_feed_forward_length", 2048);
        kv.put("deepseek2.leading_dense_block_count", 3);
        kv.put("deepseek2.attention.layer_norm_rms_epsilon", 1e-6);
        GgufModelView view = new GgufModelView(kv, List.of("token_embd.weight"));

        ArchitectureDescriptor d = ArchitectureRegistry.withBuiltins().describe(view);
        assertEquals("deepseek2", d.family());
        assertEquals(61, d.numBlocks());
        assertNotNull(d.mla(), "DeepSeek must describe MLA");
        assertEquals(1536, d.mla().qLoraRank());
        assertEquals(512, d.mla().kvLoraRank());
        assertEquals(128, d.mla().nopeHeadDim());
        assertEquals(64, d.mla().ropeHeadDim());
        assertEquals(128, d.mla().vHeadDim());
        assertNotNull(d.moe());
        assertEquals(256, d.moe().expertCount());
        assertEquals(8, d.moe().expertsPerToken());

        ExecutionPlan plan = new ExecutionPlanner().plan(d, RuntimeCapabilities.current());
        assertTrue(plan.executable(), "DeepSeek MLA + MoE executor is wired; missing=" + plan.missing());
        assertFalse(plan.missing().stream().anyMatch(m ->
                m.capability() == ArchitectureDescriptor.Capability.MLA), "MLA must not be missing");
    }

    @Test
    void newAdapterRegistersWithoutTouchingOthers() {
        ArchitectureRegistry registry = ArchitectureRegistry.withBuiltins();
        ArchitectureAdapter custom = new ArchitectureAdapter() {
            @Override
            public String id() {
                return "demo-family";
            }

            @Override
            public boolean recognizes(String family) {
                return "demo".equals(family);
            }

            @Override
            public ArchitectureDescriptor describe(GgufModelView view) {
                return new ArchitectureDescriptor("demo", 1, 8, 1, 1, 8, 1, 16, 64, 1e-5f, false,
                        ArchitectureDescriptor.NormVariant.RMS_NORM,
                        new ArchitectureDescriptor.RopeSpec(ArchitectureDescriptor.RopeType.NONE, 0, 1f, 1f, List.of()),
                        List.of(ArchitectureDescriptor.TokenMixerKind.FULL_ATTENTION),
                        List.of(ArchitectureDescriptor.MlpKind.DENSE_SWIGLU), null, null, null, null,
                        EnumSet.of(ArchitectureDescriptor.Capability.DENSE_SWIGLU));
            }
        };
        registry.register(custom);
        assertTrue(registry.recognizes("demo"), "custom adapter registered");
        assertTrue(registry.recognizes("qwen35"), "existing adapter unaffected");
        assertTrue(registry.recognizes("llama"), "existing adapter unaffected");
    }

    private static void assertMissing(ExecutionPlan plan, ArchitectureDescriptor.Capability capability) {
        assertTrue(plan.missing().stream().anyMatch(m -> m.capability() == capability),
                "expected missing capability " + capability + " in " + plan.missing());
    }
}
