package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.CancellationToken;
import ai.enr.inference.GenerationEngine;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.inference.arch.ArchitectureAdapter;
import ai.enr.inference.arch.ArchitectureDescriptor;
import ai.enr.inference.arch.ArchitectureRegistry;
import ai.enr.inference.arch.ExecutionPlan;
import ai.enr.inference.arch.ModelIntrospector;
import ai.enr.inference.sample.SamplingConfig;
import ai.enr.inference.session.InferenceSession;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import ai.enr.tokenizer.EvoBpeTokenizer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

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
        ExecutionPlan plan = new ModelIntrospector().introspect(path);
        ArchitectureDescriptor descriptor = plan.descriptor();
        assertEquals(expectedFamily, descriptor.family(), "introspected architecture family");
        assertTrue(plan.executable(), "descriptor is not executable: " + plan.missing());
        assertFalse(descriptor.tieEmbeddings(), "Qwen model should use explicit output.weight");
        assertTrue(descriptor.requiredCapabilities().contains(
                ArchitectureDescriptor.Capability.UNTIED_OUTPUT));
        assertTrue(descriptor.requiredCapabilities().contains(
                ArchitectureDescriptor.Capability.NEOX_ROPE));
        if ("qwen2".equals(expectedFamily)) {
            assertTrue(descriptor.requiredCapabilities().contains(
                    ArchitectureDescriptor.Capability.ATTENTION_BIAS));
            assertFalse(descriptor.requiredCapabilities().contains(
                    ArchitectureDescriptor.Capability.QK_NORM));
        } else {
            assertTrue(descriptor.requiredCapabilities().contains(
                    ArchitectureDescriptor.Capability.QK_NORM));
            assertFalse(descriptor.requiredCapabilities().contains(
                    ArchitectureDescriptor.Capability.ATTENTION_BIAS));
        }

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
        int expectedArgmax = -1;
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
            expectedArgmax = argmax(refLogits);
            assertEquals(expectedArgmax, greedy, expectedFamily + " greedy token mismatch");

            fused.releaseSession(kvBatch);
            fused.releaseSession(kvSeq);
            fused.releaseSession(kvGreedy);
            fused.releaseSession(kvRef);
            assertEquals(0, fused.liveSessionCount(), "sessions not released");
            assertEquals(0L, fused.sessionDeviceBytes(), "session device bytes not released");
            assertEquals(afterWarm, cuda.allocatedVramBytes(),
                    expectedFamily + " VRAM not reclaimed after session release");

            // Concurrent independent sessions serialize on the model context and
            // must produce deterministic, isolated results.
            ExecutorService pool = Executors.newFixedThreadPool(2);
            try {
                List<Callable<float[]>> tasks = new ArrayList<>();
                for (int i = 0; i < 2; i++) {
                    tasks.add(() -> {
                        KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(),
                                config.headDim(), 256);
                        try {
                            return fused.forward(prompt, kv);
                        } finally {
                            fused.releaseSession(kv);
                        }
                    });
                }
                List<Future<float[]>> futures = pool.invokeAll(tasks);
                float[] c0 = futures.get(0).get();
                float[] c1 = futures.get(1).get();
                assertArrayEquals(c0, c1, 0.0f, expectedFamily + " concurrent results differ");
                assertEquals(expectedArgmax, argmax(c0),
                        expectedFamily + " concurrent argmax mismatch");
            } finally {
                pool.shutdownNow();
            }
            assertEquals(0, fused.liveSessionCount(), "concurrent sessions not released");
            assertEquals(afterWarm, cuda.allocatedVramBytes(),
                    expectedFamily + " VRAM not reclaimed after concurrent sessions");

            // Streaming generation through the shared GenerationEngine: greedy
            // decode, cancellation and session release.
            InferenceSession session = new InferenceSession("qwen-cancel", config);
            GenerationEngine engine = new GenerationEngine(fused);
            CancellationToken cancel = new CancellationToken();
            int[] emitted = {0};
            var result = engine.generate(session,
                    new GenerationEngine.GenerationRequest(prompt, 64,
                            new SamplingConfig(0f, 1f, 0, 1f, 0f, 0f, 42L), Set.of(), cancel),
                    tokenizer, (id, text) -> {
                        emitted[0]++;
                        if (emitted[0] >= 2) cancel.cancel();
                    });
            assertEquals(GenerationEngine.TerminationReason.CANCELLED, result.reason(),
                    expectedFamily + " cancellation reason");
            assertTrue(result.generatedTokenIds().size() < 64,
                    expectedFamily + " cancellation did not stop generation");
            fused.releaseSession(session.kvCache());
            assertEquals(0, fused.liveSessionCount(), "cancelled generation session leaked");
            assertEquals(afterWarm, cuda.allocatedVramBytes(),
                    expectedFamily + " VRAM not reclaimed after cancelled generation");

            // KV cache growth across the initial 256-token session capacity:
            // decode past the boundary (forcing the device KV copy) and compare
            // the incremental result with a fresh one-shot prefill of the same
            // 265-token sequence.
            KVCache kvGrow = new KVCache(config.numBlocks(), config.numKvHeads(),
                    config.headDim(), Math.max(config.maxSeqLen(), 512));
            float[] growLogits = fused.forward(prompt, kvGrow);
            int[] grownTokens = new int[prompt.length + 260];
            System.arraycopy(prompt, 0, grownTokens, 0, prompt.length);
            int written = prompt.length;
            for (int step = 0; step < 260; step++) {
                int nextTok = argmax(growLogits);
                grownTokens[written++] = nextTok;
                growLogits = fused.forward(new int[]{nextTok}, kvGrow);
            }
            KVCache kvFresh = new KVCache(config.numBlocks(), config.numKvHeads(),
                    config.headDim(), Math.max(config.maxSeqLen(), 512));
            float[] freshLogits = fused.forward(grownTokens, kvFresh);
            report(expectedFamily + " kv-growth", growLogits, freshLogits);
            assertLogitsClose(expectedFamily + " kv-growth", growLogits, freshLogits);
            fused.releaseSession(kvGrow);
            fused.releaseSession(kvFresh);
            assertEquals(0, fused.liveSessionCount(), "KV growth sessions not released");
            assertEquals(afterWarm, cuda.allocatedVramBytes(),
                    expectedFamily + " VRAM not reclaimed after KV growth");
        } finally {
            fused.releaseAllSessions();
            cuda.close();
        }

        // Unload/reload cycle: the shared CUDA context survives, the adapter
        // selects the same fused path, and inference remains deterministic.
        CudaBackend reloadedCuda = new CudaBackend();
        GpuTransformer reloaded = new GpuTransformer(config, new ModelWeights(model), reloadedCuda,
                adapter.denseTransformerLayout());
        try {
            assertTrue(reloaded.fused(), expectedFamily + " reload not fused: " + reloaded.fallbackReason());
            reloaded.ensureReadyForInference();
            KVCache kvReload = new KVCache(config.numBlocks(), config.numKvHeads(),
                    config.headDim(), 256);
            float[] reloadLogits = reloaded.forward(prompt, kvReload);
            assertEquals(expectedArgmax, argmax(reloadLogits),
                    expectedFamily + " reload argmax mismatch");
            reloaded.releaseSession(kvReload);
            assertEquals(0, reloaded.liveSessionCount(), expectedFamily + " reload session leak");
        } finally {
            reloaded.releaseAllSessions();
            reloadedCuda.close();
        }
        assertEquals(0L, reloadedCuda.allocatedVramBytes(),
                expectedFamily + " reload backend VRAM not released");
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
        assertTrue(maxDiff <= 0.08 * Math.max(maxAbs, 1.0) + 0.5,
                label + " logits diverged: maxDiff=" + maxDiff + " maxAbs=" + maxAbs);
        assertTrue(relRms < 0.06, label + " relRms diverged: " + relRms);
    }

    private static int argmax(float[] v) {
        int m = 0;
        for (int i = 1; i < v.length; i++) if (v[i] > v[m]) m = i;
        return m;
    }
}
