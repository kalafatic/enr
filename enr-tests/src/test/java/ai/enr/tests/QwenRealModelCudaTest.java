package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.inference.arch.ArchitectureAdapter;
import ai.enr.inference.arch.ArchitectureRegistry;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import ai.enr.tokenizer.EvoBpeTokenizer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;
import java.util.Locale;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Real Qwen2/Qwen3 GGUF validation of the shared standard dense executor:
 * adapter layout selection, fused CUDA load, batched prefill vs sequential
 * decode parity, greedy argmax equivalence and session lifecycle.
 *
 * <p>Gated by model paths so the normal CPU reactor does not require the
 * external artifacts.</p>
 */
class QwenRealModelCudaTest {

    @Test
    @EnabledIfSystemProperty(named = "enr.qwen2.model.path", matches = ".+")
    void qwen2FusedPrefillDecodeAndLayout() throws Exception {
        verifyModel(Path.of(System.getProperty("enr.qwen2.model.path")), "qwen2");
    }

    @Test
    @EnabledIfSystemProperty(named = "enr.qwen3.model.path", matches = ".+")
    void qwen3FusedPrefillDecodeAndLayout() throws Exception {
        verifyModel(Path.of(System.getProperty("enr.qwen3.model.path")), "qwen3");
    }

    private static void verifyModel(Path path, String expectedFamily) throws Exception {
        LoadedModel model = ModelSources.open(path);
        assertEquals(expectedFamily, model.architecture().family(), "architecture family");
        TransformerConfig config = TransformerConfig.from(model.architecture());
        ArchitectureAdapter adapter = ArchitectureRegistry.withBuiltins()
                .find(expectedFamily).orElseThrow();
        EvoBpeTokenizer tokenizer = new EvoBpeTokenizer(
                model.tokenizer().tokenToId(), model.tokenizer().bosTokenId(),
                model.tokenizer().eosTokenId(), model.tokenizer().unkTokenId(),
                model.tokenizer().padTokenId(), model.tokenizer().merges(),
                model.tokenizer().tokenTypes(), model.tokenizer().preTokenizer());

        int[] prompt = tokenizer.encodeToArray("The capital of France is");
        assertTrue(prompt.length >= 2, "tokenizer produced too few prompt tokens");

        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        GpuTransformer fused = new GpuTransformer(config, new ModelWeights(model), cuda,
                adapter.denseTransformerLayout());
        assertTrue(fused.fused(), expectedFamily + " not fused: " + fused.fallbackReason());
        assertNull(fused.fallbackReason());
        try {
            fused.ensureReadyForInference();
            long afterWarm = cuda.allocatedVramBytes();

            KVCache kvBatch = new KVCache(config.numBlocks(), config.numKvHeads(),
                    config.headDim(), Math.max(config.maxSeqLen(), 256));
            float[] logitsBatch = fused.forward(prompt, kvBatch);
            KVCache kvSeq = new KVCache(config.numBlocks(), config.numKvHeads(),
                    config.headDim(), Math.max(config.maxSeqLen(), 256));
            float[] logitsSeq = fused.forwardSequential(prompt, kvSeq);
            report(expectedFamily + " prefill", logitsBatch, logitsSeq);
            assertLogitsClose(expectedFamily + " prefill", logitsBatch, logitsSeq);

            int next = argmax(logitsSeq);
            for (int step = 0; step < 4; step++) {
                logitsBatch = fused.forward(new int[]{next}, kvBatch);
                logitsSeq = fused.forwardSequential(new int[]{next}, kvSeq);
                report(expectedFamily + " decode " + step + " tok=" + next, logitsBatch, logitsSeq);
                assertLogitsClose(expectedFamily + " decode " + step, logitsBatch, logitsSeq);
                next = argmax(logitsSeq);
            }

            // Greedy fast path must agree with forward + argmax.
            KVCache kvGreedy = new KVCache(config.numBlocks(), config.numKvHeads(),
                    config.headDim(), Math.max(config.maxSeqLen(), 256));
            assertTrue(fused.supportsGreedyToken());
            int greedy = fused.greedyToken(prompt, kvGreedy);
            KVCache kvRef = new KVCache(config.numBlocks(), config.numKvHeads(),
                    config.headDim(), Math.max(config.maxSeqLen(), 256));
            float[] refLogits = fused.forward(prompt, kvRef);
            assertEquals(argmax(refLogits), greedy, expectedFamily + " greedy token mismatch");

            fused.releaseSession(kvBatch);
            fused.releaseSession(kvSeq);
            fused.releaseSession(kvGreedy);
            fused.releaseSession(kvRef);
            assertEquals(0, fused.liveSessionCount(), "sessions not released");
            assertEquals(0L, fused.sessionDeviceBytes(), "session device bytes not released");
            assertEquals(afterWarm, cuda.allocatedVramBytes(),
                    expectedFamily + " VRAM not reclaimed after session release");
        } finally {
            fused.releaseAllSessions();
            cuda.close();
        }
    }

    private static void report(String label, float[] a, float[] b) {
        assertEquals(a.length, b.length, label + " logits length");
        double maxDiff = 0;
        double maxAbs = 0;
        double sq = 0, refSq = 0;
        int argA = 0, argB = 0;
        for (int i = 0; i < a.length; i++) {
            assertTrue(Float.isFinite(a[i]), label + " non-finite fused logit at " + i);
            assertTrue(Float.isFinite(b[i]), label + " non-finite reference logit at " + i);
            double d = (double) a[i] - b[i];
            maxDiff = Math.max(maxDiff, Math.abs(d));
            maxAbs = Math.max(maxAbs, Math.abs((double) b[i]));
            sq += d * d;
            refSq += (double) b[i] * b[i];
            if (a[i] > a[argA]) argA = i;
            if (b[i] > b[argB]) argB = i;
        }
        double relRms = Math.sqrt(sq / Math.max(refSq, 1e-30));
        System.out.printf(Locale.ROOT,
                "%-32s maxDiff=%.6f maxAbs=%.4f relRms=%.6f argmax %d vs %d (%s)%n",
                label, maxDiff, maxAbs, relRms, argA, argB, argA == argB ? "MATCH" : "DIFF");
    }

    private static void assertLogitsClose(String label, float[] a, float[] b) {
        int argA = argmax(a), argB = argmax(b);
        assertEquals(argB, argA, label + " argmax diverged");
        double maxDiff = 0, maxAbs = 0, sq = 0, refSq = 0;
        for (int i = 0; i < a.length; i++) {
            double d = (double) a[i] - b[i];
            maxDiff = Math.max(maxDiff, Math.abs(d));
            maxAbs = Math.max(maxAbs, Math.abs((double) b[i]));
            sq += d * d;
            refSq += (double) b[i] * b[i];
        }
        double relRms = Math.sqrt(sq / Math.max(refSq, 1e-30));
        assertTrue(maxDiff <= 0.05 * Math.max(maxAbs, 1.0) + 0.5,
                label + " logits diverged: maxDiff=" + maxDiff + " maxAbs=" + maxAbs);
        assertTrue(relRms < 0.03, label + " relRms diverged: " + relRms);
    }

    private static int argmax(float[] v) {
        int m = 0;
        for (int i = 1; i < v.length; i++) if (v[i] > v[m]) m = i;
        return m;
    }
}
