package ai.enr.inference.arch;

import ai.enr.inference.arch.ArchitectureDescriptor.Capability;
import ai.enr.inference.arch.ArchitectureAdapter.SupportStatus;
import ai.enr.loader.api.Architecture;
import org.junit.jupiter.api.Test;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Contract tests for the shared adapter/superclass infrastructure:
 * support-status separation, template-method spec building, layout/dense-spec
 * builders, GGUF metadata helper reuse and a minimal new-adapter example.
 */
class AdapterReuseTest {

    private final ArchitectureRegistry registry = ArchitectureRegistry.withBuiltins();

    @Test
    void supportStatusIsSeparateFromAdapterRegistration() {
        assertEquals(SupportStatus.VERIFIED, registry.supportStatus("llama"));
        assertEquals(SupportStatus.VERIFIED, registry.supportStatus("qwen2"));
        assertEquals(SupportStatus.VERIFIED, registry.supportStatus("qwen3"));
        assertEquals(SupportStatus.VERIFIED, registry.supportStatus("gemma"));
        assertEquals(SupportStatus.VERIFIED, registry.supportStatus("gemma2"));
        assertEquals(SupportStatus.VERIFIED, registry.supportStatus("gemma3"));
        assertEquals(SupportStatus.VERIFIED, registry.supportStatus("phi2"));
        assertEquals(SupportStatus.VERIFIED, registry.supportStatus("phi3"));
        assertEquals(SupportStatus.VERIFIED, registry.supportStatus("nemotron"));
        assertEquals(SupportStatus.VERIFIED, registry.supportStatus("deepseek"));
        assertEquals(SupportStatus.VERIFIED, registry.supportStatus("nemotron_h"));
        assertEquals(SupportStatus.VERIFIED, registry.supportStatus("qwen35"));
        assertEquals(SupportStatus.VERIFIED, registry.supportStatus("qwen4exp"));

        // Registered adapters may still be partial while planning is executable.
        assertTrue(registry.recognizes("phimoe"));
        assertEquals(SupportStatus.PARTIAL, registry.supportStatus("phimoe"));
        assertEquals(SupportStatus.PARTIAL, registry.supportStatus("mimo2"));
        assertEquals(SupportStatus.PARTIAL, registry.supportStatus("deepseek2"));
        assertTrue(registry.recognizes("mistral"));
        assertEquals(SupportStatus.PARTIAL, registry.supportStatus("mistral"));

        // Unregistered families are distinct from registered-but-partial ones.
        assertFalse(registry.recognizes("gpt-j"));
        assertEquals(SupportStatus.UNSUPPORTED, registry.supportStatus("gpt-j"));

        // New/default adapters start EXPERIMENTAL without any registration flag.
        ArchitectureAdapter experimental = new ArchitectureAdapter() {
            @Override public String id() { return "experimental"; }
            @Override public boolean recognizes(String family) { return "experimental".equals(family); }
            @Override public ArchitectureDescriptor describe(GgufModelView v) {
                throw new UnsupportedOperationException();
            }
        };
        assertEquals(SupportStatus.EXPERIMENTAL, experimental.supportStatus());

        // Executor-kind selection is also resolved through the shared registry.
        assertTrue(registry.supportsExecutor("llama", ArchitectureAdapter.ExecutorKind.STANDARD));
        assertTrue(registry.supportsExecutor("qwen35", ArchitectureAdapter.ExecutorKind.HYBRID));
        assertTrue(registry.supportsExecutor("nemotron_h", ArchitectureAdapter.ExecutorKind.NEMOTRON_H));
        assertTrue(registry.supportsExecutor("deepseek2", ArchitectureAdapter.ExecutorKind.DEEPSEEK));
        assertTrue(registry.supportsExecutor("qwen4exp", ArchitectureAdapter.ExecutorKind.QWEN4));
        assertFalse(registry.supportsExecutor("qwen35", ArchitectureAdapter.ExecutorKind.STANDARD));
        assertFalse(registry.supportsExecutor("unknown", ArchitectureAdapter.ExecutorKind.STANDARD));
    }

    @Test
    void denseSpecTemplateDelegatesToBuildSpecAndMatchesStaticNoArg() {
        ArchitectureAdapter[] adapters = {
                new Llama3Adapter(), new LlamaLayoutAdapter(), new Qwen2Adapter(), new Qwen3Adapter(),
                new GemmaAdapter(), new Gemma2Adapter(), new Gemma3Adapter(), new Phi2Adapter(),
                new Phi3Adapter(), new PhiMoeAdapter(), new NemotronAdapter(),
                new DeepSeekV1Adapter(), new Mimo2Adapter(), new NemotronHAdapter()
        };
        for (ArchitectureAdapter adapter : adapters) {
            assertInstanceOf(AbstractDenseTransformerAdapter.class, adapter, adapter.id());
            assertEquals(adapter.denseTransformerSpec(), adapter.denseTransformerSpec(null),
                    adapter.id() + " no-arg spec must match arch==null buildSpec");
        }
        assertEquals(DenseTransformerSpec.standard(), DenseTransformerSpec.builder().build());
        assertEquals(DenseTransformerSpec.standard(), new Llama3Adapter().denseTransformerSpec());
        assertEquals(DenseTransformerSpec.standard(), new Qwen3Adapter().denseTransformerSpec());
    }

    @Test
    void concreteDenseAdapterSpecsPreserveGenuineDifferences() {
        // Gemma1: scaled embedding + GeGLU.
        DenseTransformerSpec gemma = new GemmaAdapter().denseTransformerSpec();
        assertEquals(DenseTransformerSpec.Activation.GEGLU, gemma.activation());
        assertEquals(DenseTransformerSpec.FfnKind.PARALLEL_GATED, gemma.ffnKind());
        assertEquals(1.0f, gemma.embeddingScale(), 1e-6f);
        Architecture gemmaArch = baseArch("gemma", 2048, 8, 1, 18, 16384);
        gemmaArch.keyLength(256);
        DenseTransformerSpec gemma2 = new Gemma2Adapter().denseTransformerSpec(gemmaArch);
        assertEquals(DenseTransformerSpec.Activation.GEGLU, gemma2.activation());
        assertTrue(gemma2.embeddingScale() > 1f);
        assertEquals(50f, gemma2.attentionLogitSoftcap(), 1e-6f);
        assertEquals(30f, gemma2.finalLogitSoftcap(), 1e-6f);
        assertEquals(4096, gemma2.slidingWindow());
        assertEquals(2, gemma2.slidingWindowPattern());

        DenseTransformerSpec phi2 = new Phi2Adapter().denseTransformerSpec();
        assertEquals(DenseTransformerSpec.NormKind.LAYER_NORM, phi2.normKind());
        assertEquals(DenseTransformerSpec.Activation.GELU, phi2.activation());
        assertEquals(DenseTransformerSpec.FfnKind.SEQUENTIAL_UP_DOWN, phi2.ffnKind());
        assertEquals(DenseTransformerSpec.ResidualMode.PARALLEL_SHARED_NORM, phi2.residualMode());

        DenseTransformerSpec phi3 = new Phi3Adapter().denseTransformerSpec();
        assertEquals(DenseTransformerSpec.FfnKind.SEQUENTIAL_FUSED_GATE_UP, phi3.ffnKind());
        assertEquals(DenseTransformerSpec.Activation.SWIGLU, phi3.activation());
        assertEquals(DenseTransformerLayout.phi3(), new PhiMoeAdapter().denseTransformerLayout());
        Architecture phimoeArch = baseArch("phimoe", 4096, 32, 8, 32, 6400);
        phimoeArch.expertCount(16).expertUsedCount(2).expertFfnLength(6400);
        DenseTransformerSpec phimoe = new PhiMoeAdapter().denseTransformerSpec(phimoeArch);
        assertNotNull(phimoe.moe());
        assertEquals(16, phimoe.moe().expertCount());
        assertEquals(2, phimoe.moe().expertsPerToken());

        DenseTransformerSpec nemotron = new NemotronAdapter().denseTransformerSpec();
        assertEquals(DenseTransformerSpec.NormKind.LAYER_NORM, nemotron.normKind());
        assertEquals(DenseTransformerSpec.Activation.RELU_SQUARED, nemotron.activation());
        assertEquals(DenseTransformerSpec.FfnKind.SEQUENTIAL_UP_DOWN, nemotron.ffnKind());
    }

    @Test
    void moeSpecsUseSharedMetadataMappingWithFamilyConfiguration() {
        Architecture arch = baseArch("phimoe", 4096, 32, 8, 32, 6400);
        arch.expertCount(16).expertUsedCount(2).expertFfnLength(6400)
                .expertSharedCount(2).expertSharedFfnLength(0)
                .expertGroupCount(4).expertGroupUsedCount(1)
                .expertWeightsScale(1.5f).expertWeightsNorm(true)
                .leadingDenseBlockCount(1);

        DenseMoeSpec phi = DenseMoeSpec.fromArchitecture(arch, DenseMoeSpec.Gating.SOFTMAX,
                DenseTransformerSpec.Activation.SWIGLU, DenseTransformerSpec.Activation.SWIGLU,
                true, false, false, 0);
        assertNotNull(phi);
        assertEquals(16, phi.expertCount());
        assertEquals(2, phi.expertsPerToken());
        assertEquals(6400, phi.expertFfnLength());
        assertEquals(0, phi.sharedFfnLength());
        assertEquals(4, phi.groups());
        assertEquals(1, phi.groupsUsed());
        assertEquals(1.5f, phi.weightsScale(), 1e-6f);
        assertTrue(phi.weightsNorm());
        assertFalse(phi.sharedGated());
        assertEquals(0, phi.leadingDenseLayers());

        DenseMoeSpec deepseek = DenseMoeSpec.fromArchitecture(arch, DenseMoeSpec.Gating.SOFTMAX,
                DenseTransformerSpec.Activation.SWIGLU, DenseTransformerSpec.Activation.SWIGLU,
                false, true, true, arch.leadingDenseBlockCount());
        assertNotNull(deepseek);
        assertEquals(12800, deepseek.sharedFfnLength());
        assertEquals(1, deepseek.leadingDenseLayers());
        assertTrue(deepseek.sharedGated());
        assertFalse(deepseek.weightsNorm());

        DenseMoeSpec none = DenseMoeSpec.fromArchitecture(null, DenseMoeSpec.Gating.SIGMOID,
                DenseTransformerSpec.Activation.RELU_SQUARED,
                DenseTransformerSpec.Activation.RELU_SQUARED, false, false, true, 0);
        assertNull(none);
    }

    @Test
    void ggufViewSharedMetadataHelpersPreserveAliasAndArraySemantics() {
        Map<String, Object> kv = new LinkedHashMap<>();
        kv.put("general.architecture", "mistral");
        kv.put("llama.embedding_length", 4096L);
        kv.put("llama.block_count", 32L);
        kv.put("llama.attention.head_count", List.of(32, 64));
        kv.put("llama.attention.head_count_kv", List.of(0, 8, 8));
        kv.put("llama.rope.freq_base", 1.0e6);
        kv.put("llama.rope.scale_linear", 4.0);
        kv.put("llama.attention.layer_norm_epsilon", 1e-6);
        kv.put("tokenizer.ggml.tokens", List.of("<unk>", "<s>", "</s>"));
        GgufModelView v = new GgufModelView(kv, List.of());
        assertEquals(4096, v.embeddingLength());
        assertEquals(32, v.blockCount());
        assertEquals(1.0e6f, v.ropeTheta(10000f), 1f);
        assertEquals(0.25f, v.ropeFreqScale(), 1e-6f);
        assertEquals(1e-6f, v.normEps(1e-5f), 1e-9f);
        assertEquals(3, v.tokenizerVocabSize());
        assertEquals(3, v.intArrayOrScalarField("attention.head_count_kv").length);
        assertEquals(8, GgufModelView.maxPositive(v.intArrayOrScalarField("attention.head_count_kv")));
        assertEquals(0, GgufModelView.layerValue(new int[]{0, 8, 8}, 0, 8));
        assertEquals(8, GgufModelView.layerValue(new int[]{0, 8, 8}, 2, 8));
        assertEquals(4, GgufModelView.layerValue(new int[]{4}, 10, 8));

        // Non-array scalar metadata also resolves through the same helper.
        ArchitectureDescriptor.MoeSpec moe = ArchitectureDescriptor.moeSpec(v, false);
        assertNull(moe);
    }

    @Test
    void denseLayoutBuilderAndFactoriesPreserveCanonicalContracts() {
        assertEquals(DenseTransformerLayout.builder().build(), DenseTransformerLayout.llama());
        assertEquals(DenseTransformerLayout.llama(), DenseTransformerLayout.deepSeekV1());
        assertEquals(DenseTransformerLayout.llama(), DenseTransformerLayout.standard());
        assertTrue(DenseTransformerLayout.qwen2().neoxRope());
        assertEquals("output.bias", DenseTransformerLayout.qwen2().outputBias());
        assertNull(DenseTransformerLayout.qwen3().attentionQBias(0));
        assertEquals("blk.4.attn_q_norm.weight",
                DenseTransformerLayout.qwen3().attentionQNorm(4));
        assertEquals("blk.2.post_attention_norm.weight",
                DenseTransformerLayout.gemma().attentionPostNorm(2));
        assertEquals("blk.2.post_ffw_norm.weight",
                DenseTransformerLayout.gemma().ffnPostNorm(2));
        assertEquals("blk.0.attn_norm.weight",
                DenseTransformerLayout.phi2().ffnNorm(0));
        assertNull(DenseTransformerLayout.phi2().ffnGate(0));
        assertEquals("blk.0.attn_qkv.weight",
                DenseTransformerLayout.phi2().fusedAttentionQkv(0));
        assertNull(DenseTransformerLayout.phi3().ffnGate(0));
        assertEquals("blk.0.attn_qkv.weight",
                DenseTransformerLayout.phi3().fusedAttentionQkv(0));
        assertNull(DenseTransformerLayout.nemotron().ffnGate(0));
        assertNull(DenseTransformerLayout.nemotronH().ffnGate(0));
        assertEquals("blk.0.attn_qkv.weight",
                DenseTransformerLayout.nemotronH().fusedAttentionQkv(0));
        assertEquals("blk.0.ffn_gate.weight",
                DenseTransformerLayout.mimo2().ffnGate(0));
        assertEquals("blk.0.attn_qkv.weight",
                DenseTransformerLayout.mimo2().fusedAttentionQkv(0));
    }

    @Test
    void minimalStandardAdapterNeedsOnlyIdentitySpecLayoutAndCapabilities() {
        // Demonstrates the intended new-adapter surface: a dense family with one
        // genuine config difference overrides only id/recognizes/layout/buildSpec.
        class ExampleDenseAdapter extends AbstractStandardTransformerAdapter {
            @Override public String id() { return "example-dense"; }
            @Override public boolean recognizes(String family) { return "example_dense".equals(family); }
            @Override public DenseTransformerLayout denseTransformerLayout() {
                return DenseTransformerLayout.builder()
                        .neoxRope(true)
                        .outputWeight("output.weight", "output.bias")
                        .build();
            }
            @Override protected DenseTransformerSpec buildSpec(Architecture arch) {
                return DenseTransformerSpec.builder()
                        .normKind(DenseTransformerSpec.NormKind.LAYER_NORM)
                        .activation(DenseTransformerSpec.Activation.GELU)
                        .ffnKind(DenseTransformerSpec.FfnKind.SEQUENTIAL_UP_DOWN)
                        .build();
            }
            @Override protected ArchitectureDescriptor.NormVariant normVariant(GgufModelView view) {
                return ArchitectureDescriptor.NormVariant.LAYER_NORM;
            }
            @Override protected ArchitectureDescriptor.MlpKind mlpKind(GgufModelView view, int layer) {
                return ArchitectureDescriptor.MlpKind.DENSE_GELU;
            }
            @Override public SupportStatus supportStatus() { return SupportStatus.EXPERIMENTAL; }
        }
        ArchitectureRegistry custom = new ArchitectureRegistry();
        custom.register(new ExampleDenseAdapter());
        Map<String, Object> kv = new LinkedHashMap<>();
        kv.put("general.architecture", "example_dense");
        kv.put("example_dense.embedding_length", 1024);
        kv.put("example_dense.attention.head_count", 8);
        kv.put("example_dense.attention.head_count_kv", 2);
        kv.put("example_dense.block_count", 4);
        kv.put("example_dense.feed_forward_length", 2048);
        kv.put("example_dense.context_length", 4096);
        kv.put("example_dense.attention.layer_norm_epsilon", 1e-5);
        kv.put("tokenizer.ggml.tokens", List.of("<unk>", "<s>", "</s>"));
        GgufModelView view = new GgufModelView(kv, List.of(
                "token_embd.weight", "output.weight", "output_norm.weight",
                "blk.0.attn_norm.weight", "blk.0.attn_q.weight", "blk.0.attn_k.weight",
                "blk.0.attn_v.weight", "blk.0.attn_output.weight", "blk.0.ffn_norm.weight",
                "blk.0.ffn_up.weight", "blk.0.ffn_down.weight"));
        ArchitectureDescriptor d = custom.describe(view);
        assertEquals("example_dense", d.family());
        assertEquals(ArchitectureDescriptor.NormVariant.LAYER_NORM, d.normVariant());
        assertTrue(d.requiredCapabilities().contains(Capability.LAYER_NORM));
        assertTrue(d.requiredCapabilities().contains(Capability.GELU_SEQUENTIAL_FFN));
        ArchitectureAdapter adapter = custom.find("example_dense").orElseThrow();
        assertEquals(SupportStatus.EXPERIMENTAL, adapter.supportStatus());
        ExecutionPlan plan = new ExecutionPlanner().plan(d, RuntimeCapabilities.current(),
                adapter.supportStatus());
        assertTrue(plan.executable(), "example adapter should be executable: " + plan.missing());
        assertEquals(SupportStatus.EXPERIMENTAL, plan.supportStatus());
        assertEquals(DenseTransformerSpec.Activation.GELU,
                adapter.denseTransformerSpec(baseArch("example_dense", 1024, 8, 2, 4, 2048))
                        .activation());
    }

    private static Architecture baseArch(String family, int dModel, int heads, int kvHeads,
                                         int blocks, int dff) {
        return new Architecture().family(family).vocabSize(32).dModel(dModel)
                .numHeads(heads).numKvHeads(kvHeads).numBlocks(blocks).dff(dff)
                .maxSeqLen(4096).normEps(1e-5f).keyLength(dModel / heads);
    }

}
