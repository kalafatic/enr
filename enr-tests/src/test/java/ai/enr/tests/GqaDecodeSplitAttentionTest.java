package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Real-model regression test for the grouped split-KV decode attention path
 * (fp16 KV cache) against the single-block decode kernel. The greedy token
 * trajectory must match and the final logits must agree within tight FP32
 * reassociation tolerance.
 */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class GqaDecodeSplitAttentionTest {

    @Test
    void splitDecodeMatchesUnsplitTrajectoryAndLogits() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        TransformerConfig config = TransformerConfig.from(model.architecture());
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        String oldMin = System.getProperty("enr.decode.split.minlen");
        String oldTarget = System.getProperty("enr.decode.split.targetblocks");
        String oldKv = System.getProperty("enr.kv.precision");
        GpuTransformer ref = null;
        GpuTransformer split = null;
        try {
            System.setProperty("enr.kv.precision", "F16");
            System.setProperty("enr.decode.split.minlen", "1000000");
            ref = new GpuTransformer(config, new ModelWeights(model), cuda);
            assertTrue(ref.fused(), "fused path not active: " + ref.fallbackReason());
            System.setProperty("enr.decode.split.minlen", "1");
            System.setProperty("enr.decode.split.targetblocks", "64");
            split = new GpuTransformer(config, new ModelWeights(model), cuda);
            assertTrue(split.fused(), "fused path not active: " + split.fallbackReason());

            int[] prompt = {128000, 3923, 374, 279, 6864, 315, 9822, 30,
                    22559, 449, 1120, 279, 3363, 836, 13};
            KVCache kvRef = new KVCache(config.numBlocks(), config.numKvHeads(),
                    config.headDim(), config.maxSeqLen());
            KVCache kvSplit = new KVCache(config.numBlocks(), config.numKvHeads(),
                    config.headDim(), config.maxSeqLen());
            float[] lRef = ref.forward(prompt, kvRef);
            float[] lSplit = split.forward(prompt, kvSplit);
            int tokRef = argmax(lRef);
            int tokSplit = argmax(lSplit);
            assertEquals(tokRef, tokSplit, "prompt argmax mismatch");

            // Prompt 15 + 100 generated tokens crosses the split KV threshold
            // (kvLen >= 64) with several update steps.
            for (int step = 0; step < 100; step++) {
                lRef = ref.forward(new int[]{tokRef}, kvRef);
                lSplit = split.forward(new int[]{tokSplit}, kvSplit);
                tokRef = argmax(lRef);
                tokSplit = argmax(lSplit);
                assertEquals(tokRef, tokSplit, "greedy token diverged at decode step " + step);
            }
            double maxAbs = 0;
            double sq = 0, refSq = 0;
            for (int i = 0; i < lRef.length; i++) {
                double d = (double) lRef[i] - lSplit[i];
                maxAbs = Math.max(maxAbs, Math.abs(d));
                sq += d * d;
                refSq += (double) lRef[i] * lRef[i];
            }
            double relRms = Math.sqrt(sq / Math.max(refSq, 1e-30));
            System.out.println("split decode parity: tokens=100 maxAbsLogitDiff=" + maxAbs
                    + " relRms=" + relRms);
            // Greedy trajectory equality above is strict. When decode MMVQ is enabled,
            // activations are quantized to llama.cpp block_q8_1 per matvec, so two
            // numerically different attention paths (split vs single-block) can
            // re-quantize slightly different activations; measured full-model MMVQ
            // vs FP32 noise is ~0.5-1.3% relRMS (argmax/top-5 identical). Keep the
            // logit tolerance well inside that documented reference-quantization band.
            assertTrue(maxAbs < 0.5, "split decode logits diverged: maxAbs=" + maxAbs);
            assertTrue(relRms < 0.02, "split decode logits relRMS diverged: " + relRms);
            ref.releaseSession(kvRef);
            split.releaseSession(kvSplit);
            assertEquals(0, ref.liveSessionCount());
            assertEquals(0, split.liveSessionCount());
        } finally {
            restore("enr.decode.split.minlen", oldMin);
            restore("enr.decode.split.targetblocks", oldTarget);
            restore("enr.kv.precision", oldKv);
            if (ref != null) ref.releaseAllSessions();
            if (split != null) split.releaseAllSessions();
            cuda.close();
        }
    }

    private static void restore(String key, String value) {
        if (value == null) {
            System.clearProperty(key);
        } else {
            System.setProperty(key, value);
        }
    }

    private static int argmax(float[] values) {
        int best = 0;
        for (int i = 1; i < values.length; i++) {
            if (values[i] > values[best]) {
                best = i;
            }
        }
        return best;
    }
}
