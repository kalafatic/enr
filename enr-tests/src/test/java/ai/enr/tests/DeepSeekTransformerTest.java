package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.inference.DeepSeekTransformer;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.api.Architecture;
import ai.enr.loader.api.LoadedModel;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Synthetic (not real-model) validation of the native DeepSeek executor: full
 * MLA + dense + MoE forward, prefill/decoder equivalence, and session state
 * correctness on a tiny but structurally faithful {@code deepseek2} model.
 */
class DeepSeekTransformerTest {

    @Test
    void forwardProducesFiniteLogits() {
        LoadedModel model = DeepSeekFixtures.eagerModel();
        TransformerConfig config = TransformerConfig.from(model.architecture());
        DeepSeekTransformer t = new DeepSeekTransformer(model.architecture(), config,
                new ModelWeights(model), new CpuBackend());
        KVCache kv = newKv(config);

        float[] logits = t.forward(new int[]{3, 4, 5}, kv);
        assertEquals(DeepSeekFixtures.VOCAB, logits.length);
        double maxAbs = 0;
        for (float v : logits) {
            assertTrue(Float.isFinite(v), "non-finite logit");
            maxAbs = Math.max(maxAbs, Math.abs(v));
        }
        assertTrue(maxAbs > 0, "all-zero logits");
        assertEquals(3, kv.size(), "sentinel append must advance the session position");
    }

    @Test
    void prefillMatchesIncrementalDecode() {
        LoadedModel model = DeepSeekFixtures.eagerModel();
        TransformerConfig config = TransformerConfig.from(model.architecture());

        DeepSeekTransformer prefill = new DeepSeekTransformer(model.architecture(), config,
                new ModelWeights(model), new CpuBackend());
        float[] whole = prefill.forward(new int[]{3, 4, 5}, newKv(config));

        DeepSeekTransformer decode = new DeepSeekTransformer(model.architecture(), config,
                new ModelWeights(model), new CpuBackend());
        KVCache kv = newKv(config);
        decode.forward(new int[]{3, 4}, kv);
        float[] last = decode.forward(new int[]{5}, kv);

        assertEquals(whole.length, last.length);
        float maxDiff = 0f;
        for (int i = 0; i < whole.length; i++) {
            maxDiff = Math.max(maxDiff, Math.abs(whole[i] - last[i]));
        }
        assertTrue(maxDiff <= 1e-5f, "prefill vs incremental decode logits differ by " + maxDiff);
    }

    @Test
    void sessionResetReproducesFirstStep() {
        LoadedModel model = DeepSeekFixtures.eagerModel();
        TransformerConfig config = TransformerConfig.from(model.architecture());
        DeepSeekTransformer t = new DeepSeekTransformer(model.architecture(), config,
                new ModelWeights(model), new CpuBackend());
        KVCache kv = newKv(config);

        float[] first = t.forward(new int[]{3, 4, 5, 6}, kv);
        kv.clear();
        float[] afterReset = t.forward(new int[]{3}, kv);

        DeepSeekTransformer fresh = new DeepSeekTransformer(model.architecture(), config,
                new ModelWeights(model), new CpuBackend());
        float[] reference = fresh.forward(new int[]{3}, newKv(config));

        assertArrayEquals(reference, afterReset, 1e-6f,
                "reset session must behave like a fresh session");
        assertEquals(DeepSeekFixtures.VOCAB, first.length);
    }

    @Test
    void latentCacheIsBounded() {
        LoadedModel model = DeepSeekFixtures.eagerModel();
        TransformerConfig config = TransformerConfig.from(model.architecture());
        DeepSeekTransformer t = new DeepSeekTransformer(model.architecture(), config,
                new ModelWeights(model), new CpuBackend());
        KVCache kv = newKv(config);
        t.forward(new int[]{3, 4, 5}, kv);

        long bytes = t.latentCacheBytes(kv);
        assertTrue(bytes > 0, "latent cache must be allocated");
        long perToken = (long) DeepSeekFixtures.BLOCKS
                * (DeepSeekFixtures.KV_LORA + DeepSeekFixtures.ROPE) * 4L;
        assertTrue(bytes <= perToken * 512, "latent cache grew beyond its bound: " + bytes);
        assertEquals(DeepSeekFixtures.BLOCKS, t.trunkLayerCount());
        Architecture arch = model.architecture();
        assertEquals(DeepSeekFixtures.KV_LORA, arch.kvLoraRank());
        assertTrue(t.attentionScoreScale() > 0f);
    }

    @Test
    void missingRequiredTensorFailsExplicitly() {
        LoadedModel complete = DeepSeekFixtures.eagerModel();
        var tensors = new java.util.ArrayList<ai.enr.loader.api.TensorEntry>();
        for (var t : complete.tensors()) {
            if (!t.name().equals("blk.1.attn_k_b.weight")) {
                tensors.add(t);
            }
        }
        LoadedModel broken = new ai.enr.loader.api.LoadedModel(
                complete.format(), complete.formatVersion(), "deepseek2-broken", 0, "",
                complete.architecture(), complete.tokenizer(), complete.metadata(), tensors);
        TransformerConfig config = TransformerConfig.from(broken.architecture());
        DeepSeekTransformer t = new DeepSeekTransformer(broken.architecture(), config,
                new ModelWeights(broken), new CpuBackend());

        IllegalStateException e = assertThrows(IllegalStateException.class,
                () -> t.forward(new int[]{3, 4}, newKv(config)));
        assertTrue(e.getMessage().contains("attn_k_b.weight"),
                "failure must name the missing tensor: " + e.getMessage());
    }

    private static KVCache newKv(TransformerConfig config) {
        return new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(),
                DeepSeekFixtures.MAX_SEQ);
    }
}
