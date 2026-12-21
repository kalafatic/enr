package ai.enr.inference.arch;

import ai.enr.inference.KvCachePrecision;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Contract tests for the reusable standard dense-transformer layout and the
 * common KV-cache precision selection. Llama is the reference adapter; Qwen2
 * and Qwen3 use the same standard layout unchanged; non-standard executors do
 * not advertise a dense layout unless they explicitly supply one.
 */
class DenseTransformerLayoutTest {

    @Test
    void llamaExposesCanonicalReferenceLayout() {
        Llama3Adapter llama = new Llama3Adapter();
        assertEquals(ArchitectureAdapter.ExecutorKind.STANDARD, llama.executorKind());
        DenseTransformerLayout layout = llama.denseTransformerLayout();
        assertNotNull(layout);
        assertEquals(DenseTransformerLayout.llama(), layout);
        assertEquals("token_embd.weight", layout.tokenEmbedding());
        assertEquals("output_norm.weight", layout.outputNorm());
        assertEquals("blk.0.attn_norm.weight", layout.attentionNorm(0));
        assertEquals("blk.27.ffn_down.weight", layout.ffnDown(27));
        assertEquals("blk.3.attn_v.weight", layout.attentionV(3));
        assertEquals("blk.3.attn_q.bias", layout.attentionQBias(3));
        assertEquals(7, layout.projectionTensors(5).size());
        assertEquals("blk.5.ffn_gate.weight", layout.projectionTensors(5).get(4));
    }

    @Test
    void standardAdaptersKeepCanonicalLayoutUnlessArchitectureDiffers() {
        ArchitectureAdapter llama = new Llama3Adapter();
        assertEquals(llama.denseTransformerLayout(), new LlamaLayoutAdapter().denseTransformerLayout(),
                "llama-layout families keep the canonical dense layout");
        for (ArchitectureAdapter adapter : new ArchitectureAdapter[]{
                new Llama3Adapter(), new LlamaLayoutAdapter(), new Qwen2Adapter(), new Qwen3Adapter()}) {
            assertEquals(ArchitectureAdapter.ExecutorKind.STANDARD, adapter.executorKind());
        }
        assertEquals(DenseTransformerLayout.llama(), new Llama3Adapter().denseTransformerLayout());
        assertNull(DenseTransformerLayout.llama().attentionQNorm(0));
        assertNull(DenseTransformerLayout.llama().outputBias());
        assertFalse(DenseTransformerLayout.llama().neoxRope(),
                "llama uses consecutive-pair RoPE");
    }

    @Test
    void qwen2LayoutDeclaresAttentionAndOutputBiasesWithoutQkNorm() {
        DenseTransformerLayout qwen2 = new Qwen2Adapter().denseTransformerLayout();
        assertEquals("blk.3.attn_q.bias", qwen2.attentionQBias(3));
        assertEquals("blk.3.attn_k.bias", qwen2.attentionKBias(3));
        assertEquals("blk.3.attn_v.bias", qwen2.attentionVBias(3));
        assertEquals("output.bias", qwen2.outputBias());
        assertEquals("output.weight", qwen2.outputWeight());
        assertNull(qwen2.attentionQNorm(0));
        assertNull(qwen2.attentionKNorm(0));
        assertTrue(qwen2.neoxRope(), "Qwen2 uses NEOX half-split RoPE");
        assertEquals(DenseTransformerLayout.llama().projectionTensors(5), qwen2.projectionTensors(5));
    }

    @Test
    void qwen3LayoutDeclaresQkNormAndNoAttentionBiases() {
        DenseTransformerLayout qwen3 = new Qwen3Adapter().denseTransformerLayout();
        assertEquals("blk.7.attn_q_norm.weight", qwen3.attentionQNorm(7));
        assertEquals("blk.7.attn_k_norm.weight", qwen3.attentionKNorm(7));
        assertEquals("output.weight", qwen3.outputWeight());
        assertNull(qwen3.outputBias());
        assertNull(qwen3.attentionQBias(0));
        assertNull(qwen3.attentionKBias(0));
        assertNull(qwen3.attentionVBias(0));
        assertTrue(qwen3.neoxRope(), "Qwen3 uses NEOX half-split RoPE");
        assertEquals(DenseTransformerLayout.llama().projectionTensors(5), qwen3.projectionTensors(5));
    }

    @Test
    void customLayoutSupportsNonStandardTensorNames() {
        DenseTransformerLayout custom = new DenseTransformerLayout(
                "layers.%d.", "embeddings.weight", "final_norm.weight",
                "attention.norm.weight", "mlp.norm.weight",
                "attention.q.weight", "attention.k.weight", "attention.v.weight",
                "attention.o.weight", "mlp.gate.weight", "mlp.up.weight", "mlp.down.weight",
                null, null, null);
        assertEquals("layers.4.attention.q.weight", custom.attentionQ(4));
        assertEquals("layers.12.mlp.down.weight", custom.ffnDown(12));
        assertNull(custom.attentionQBias(4));
        assertNotEquals(DenseTransformerLayout.llama(), custom);
    }

    @Test
    void nonStandardExecutorsDoNotAdvertiseDenseLayout() {
        assertNull(new Qwen35Adapter().denseTransformerLayout());
        assertNull(new Qwen4ExpAdapter().denseTransformerLayout());
        assertNull(new DeepSeekAdapter().denseTransformerLayout());
    }

    @Test
    void kvCachePrecisionIsSharedAndConfigurable() {
        assertEquals(KvCachePrecision.F16, KvCachePrecision.parse(null));
        assertEquals(KvCachePrecision.F16, KvCachePrecision.parse("f16"));
        assertEquals(KvCachePrecision.F16, KvCachePrecision.parse(" HAlf "));
        assertEquals(KvCachePrecision.F32, KvCachePrecision.parse("f32"));
        assertEquals(KvCachePrecision.F32, KvCachePrecision.parse("fp32"));
        assertEquals(2, KvCachePrecision.F16.bytesPerElement());
        assertEquals(4, KvCachePrecision.F32.bytesPerElement());
        assertTrue(KvCachePrecision.F16.isHalf());
        assertFalse(KvCachePrecision.F32.isHalf());
        assertThrows(IllegalArgumentException.class, () -> KvCachePrecision.parse("bf16"));
    }
}
