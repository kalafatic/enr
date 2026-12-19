package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import ai.enr.tokenizer.EvoBpeTokenizer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Real-model validation of the batched prefill kernels (including multi-chunk
 * prompts crossing the 256-token chunk boundary and KV growth) against the
 * sequential fused path, plus deterministic GPU session-lifecycle accounting.
 */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class GpuPrefillAndLifecycleTest {

    @Test
    void batchedPrefillMatchesSequentialAndReleasesSessions() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        TransformerConfig config = TransformerConfig.from(model.architecture());
        EvoBpeTokenizer tok = new EvoBpeTokenizer(
                model.tokenizer().tokenToId(), model.tokenizer().bosTokenId(),
                model.tokenizer().eosTokenId(), model.tokenizer().unkTokenId(),
                model.tokenizer().padTokenId(), model.tokenizer().merges(),
                model.tokenizer().tokenTypes(),
                model.tokenizer().preTokenizer());
        StringBuilder prompt = new StringBuilder();
        for (int i = 0; i < 90; i++) {
            prompt.append("the quick brown fox jumps over the lazy dog ");
        }
        int[] full = tok.encodeToArray(prompt.toString());
        int[] ids = new int[Math.min(full.length, 300)];
        System.arraycopy(full, 0, ids, 0, ids.length);

        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        GpuTransformer fused = new GpuTransformer(config, new ModelWeights(model), cuda);
        assertTrue(fused.fused(), "fused path not active");
        try {
            // Warm up weight upload on a small sequential request.
            KVCache warm = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), 512);
            fused.forwardSequential(new int[]{ids[0]}, warm);
            fused.releaseSession(warm);
            long afterWarm = cuda.allocatedVramBytes();

            // Multi-chunk batched prefill (300 tokens => 256 + 44 chunks).
            KVCache kvBatch = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), 512);
            float[] batchLogits = fused.forward(ids, kvBatch);
            fused.releaseSession(kvBatch);

            // Reference sequential path on a fresh session.
            KVCache kvSeq = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), 512);
            float[] seqLogits = fused.forwardSequential(ids, kvSeq);
            fused.releaseSession(kvSeq);

            double maxDiff = maxDiff(batchLogits, seqLogits);
            double maxAbs = 0;
            for (float v : seqLogits) maxAbs = Math.max(maxAbs, Math.abs(v));
            System.out.println("prefill tokens=" + ids.length + " maxDiff=" + maxDiff
                    + " argmax " + argmax(batchLogits) + " vs " + argmax(seqLogits)
                    + " vram_after_warm=" + afterWarm + " vram_after_release=" + cuda.allocatedVramBytes());
            // The batched prefill uses the llama.cpp INT8 Tensor-Core MMQ path by
            // default, which quantizes activations to Q8_1 (per-32-block int8, like
            // llama.cpp MMQ); the sequential decode path uses FP32 activations.
            // That expected quantization noise is ~1.5% of the logit magnitude
            // (maxDiff ~0.26 on maxAbs ~17) while preserving argmax and top-k.
            assertTrue(maxDiff < 0.5 && maxDiff <= 0.02 * Math.max(maxAbs, 1.0),
                    "batched prefill diverges from sequential: " + maxDiff + " maxAbs=" + maxAbs);
            assertEquals(argmax(seqLogits), argmax(batchLogits));
            assertEquals(0, fused.liveSessionCount(), "sessions not released");
            assertEquals(0L, fused.sessionDeviceBytes(), "session device bytes not released");
            assertEquals(afterWarm, cuda.allocatedVramBytes(), "prefill temp buffers leaked");

            // Repeated sessions must not grow VRAM.
            for (int i = 0; i < 8; i++) {
                KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), 256);
                fused.forward(new int[]{ids[1], ids[2], ids[3], ids[4]}, kv);
                fused.releaseSession(kv);
            }
            System.out.println("vram_after_8_sessions=" + cuda.allocatedVramBytes());
            assertEquals(afterWarm, cuda.allocatedVramBytes(), "per-request GPU leak detected");
        } finally {
            cuda.close();
        }
    }

    private static int argmax(float[] v) {
        int m = 0;
        for (int i = 1; i < v.length; i++) if (v[i] > v[m]) m = i;
        return m;
    }

    private static double maxDiff(float[] a, float[] b) {
        double m = 0;
        for (int i = 0; i < Math.min(a.length, b.length); i++) {
            m = Math.max(m, Math.abs((double) a[i] - b[i]));
        }
        return m;
    }
}
