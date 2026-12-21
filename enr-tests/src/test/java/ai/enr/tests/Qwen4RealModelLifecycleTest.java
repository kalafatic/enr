package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.CancellationToken;
import ai.enr.inference.GenerationEngine;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.Qwen4Transformer;
import ai.enr.inference.TransformerConfig;
import ai.enr.inference.sample.SamplingConfig;
import ai.enr.inference.session.InferenceSession;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.gguf.GgufReader;
import ai.enr.runtime.EnrRuntime;
import ai.enr.runtime.ModelInstance;
import ai.enr.runtime.RuntimeConfig;
import ai.enr.tokenizer.EvoBpeTokenizer;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Real Qwen4 model verification: CPU vs CUDA logits and decode parity, CUDA
 * session concurrency, cancellation, seeded sampling, production runtime
 * unload/reload and VRAM reclamation. Gated on {@code -Denr.qwen4.path}.
 */
@EnabledIfSystemProperty(named = "enr.qwen4.path", matches = ".+")
class Qwen4RealModelLifecycleTest {

    private static final String PROMPT = "The capital of France is";

    @Test
    void cpuAndCudaLogitsAndDecodeMatch() throws Exception {
        Path path = Path.of(System.getProperty("enr.qwen4.path"));
        Assumptions.assumeTrue(Files.exists(path), "Qwen4 GGUF not present");
        LoadedModel model = new GgufReader().read(path, false);
        var arch = model.architecture();
        int trunk = arch.numBlocks() - arch.nextnPredictLayers();
        int[] prompt = tokenizer(model).encodeToArray(PROMPT);
        assertTrue(prompt.length >= 2);

        CpuBackend cpu = new CpuBackend();
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        try {
            Qwen4Transformer cpuT = new Qwen4Transformer(arch, new ModelWeights(model), cpu);
            Qwen4Transformer cudaT = new Qwen4Transformer(arch, new ModelWeights(model), cuda);
            KVCache kvCpu = kv(arch, trunk);
            KVCache kvCuda = kv(arch, trunk);

            long t0 = System.nanoTime();
            float[] logitsCpu = cpuT.forward(prompt, kvCpu);
            double cpuMs = (System.nanoTime() - t0) / 1e6;
            t0 = System.nanoTime();
            float[] logitsCuda = cudaT.forward(prompt, kvCuda);
            double cudaMs = (System.nanoTime() - t0) / 1e6;
            assertTrue(cudaT.cpuFallbackCounts().isEmpty(),
                    "Qwen4 CUDA path fell back: " + cudaT.cpuFallbackCounts());
            assertLogitsClose("prefill", logitsCpu, logitsCuda, 1e-3f);
            System.out.printf("qwen4 prefill CPU=%.1fms CUDA=%.1fms speedup=%.2fx argmax=%d%n",
                    cpuMs, cudaMs, cpuMs / cudaMs, argmax(logitsCpu));

            int nextCpu = argmax(logitsCpu);
            int nextCuda = argmax(logitsCuda);
            for (int step = 0; step < 2; step++) {
                assertEquals(nextCpu, nextCuda, "greedy token mismatch at step " + step);
                logitsCpu = cpuT.forward(new int[]{nextCpu}, kvCpu);
                logitsCuda = cudaT.forward(new int[]{nextCuda}, kvCuda);
                assertTrue(cudaT.cpuFallbackCounts().isEmpty(),
                        "Qwen4 CUDA decode fell back: " + cudaT.cpuFallbackCounts());
                assertLogitsClose("decode " + step, logitsCpu, logitsCuda, 1e-3f);
                nextCpu = argmax(logitsCpu);
                nextCuda = argmax(logitsCuda);
            }
            assertEquals(nextCpu, nextCuda, "greedy token mismatch after decode");
            cpuT.releaseAllSessions();
            cudaT.releaseAllSessions();
        } finally {
            cpu.close();
            cuda.close();
            model.releaseHostCaches();
        }
        assertEquals(0L, cuda.allocatedVramBytes(), "CUDA backend VRAM not released on close");
    }

    @Test
    void cudaConcurrencyCancellationSamplingAndRuntimeReload() throws Exception {
        Path path = Path.of(System.getProperty("enr.qwen4.path"));
        Assumptions.assumeTrue(Files.exists(path), "Qwen4 GGUF not present");
        LoadedModel model = new GgufReader().read(path, false);
        var arch = model.architecture();
        EvoBpeTokenizer tok = tokenizer(model);
        int[] prompt = tok.encodeToArray(PROMPT);
        TransformerConfig config = TransformerConfig.from(arch);

        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        try {
            runDirectCudaScenario(arch, model, tok, prompt, config, cuda);
        } finally {
            cuda.close();
            model.releaseHostCaches();
            System.gc();
        }
        assertEquals(0L, cuda.allocatedVramBytes(), "CUDA backend VRAM not released on close");

        // Production runtime unload/reload with VRAM reclamation.
        RuntimeConfig runtimeConfig = RuntimeConfig.builder()
                .preferredBackend("cuda")
                .defaultMaxTokens(1)
                .requestTimeoutSeconds(900)
                .build();
        EnrRuntime runtime = new EnrRuntime(runtimeConfig);
        try {
            var options = new EnrRuntime.InferenceOptions(1, SamplingConfig.defaults(), Set.of(), null, 900);
            for (int cycle = 0; cycle < 2; cycle++) {
                ModelInstance instance = runtime.loadModel(path, "cuda");
                assertTrue(instance.transformer() instanceof Qwen4Transformer,
                        "Qwen4 executor not selected: " + instance.transformer().getClass());
                assertTrue(instance.backend() instanceof CudaBackend);
                CudaBackend backend = (CudaBackend) instance.backend();
                var result = runtime.infer(instance.id(), PROMPT, options, null);
                assertFalse(result.failed(), "runtime cycle " + cycle + " failed: " + result.error());
                assertEquals(1, result.generatedTokens());
                String id = instance.id();
                runtime.unloadModel(id, true);
                assertTrue(backend.isClosed(), "CUDA backend not closed on unload cycle " + cycle);
                assertEquals(0L, backend.allocatedVramBytes(),
                        "VRAM not reclaimed on unload cycle " + cycle);
                System.out.println("qwen4 runtime cycle=" + cycle + " loaded/inferred/unloaded"
                        + " tokens=" + result.tokenIds() + " backendClosed=" + backend.isClosed()
                        + " vramAfterUnload=" + backend.allocatedVramBytes());
            }
        } finally {
            runtime.shutdown();
        }
    }

    private static void runDirectCudaScenario(ai.enr.loader.api.Architecture arch,
                                              LoadedModel model, EvoBpeTokenizer tok,
                                              int[] prompt, TransformerConfig config,
                                              CudaBackend cuda) throws Exception {
        int trunk = arch.numBlocks() - arch.nextnPredictLayers();
        Qwen4Transformer t = new Qwen4Transformer(arch, new ModelWeights(model), cuda);

        // Concurrent independent sessions on the shared executor serialize safely
        // and must produce byte-identical deterministic logits.
        ExecutorService pool = Executors.newFixedThreadPool(2);
        try {
            List<Callable<float[]>> tasks = new ArrayList<>();
            for (int i = 0; i < 2; i++) {
                tasks.add(() -> {
                    KVCache kv = kv(arch, trunk);
                    try {
                        return t.forward(prompt, kv);
                    } finally {
                        t.releaseSession(kv);
                    }
                });
            }
            List<Future<float[]>> futures = pool.invokeAll(tasks);
            float[] a = futures.get(0).get();
            float[] b = futures.get(1).get();
            assertArrayEquals(a, b, 0.0f, "concurrent Qwen4 results differ");
            assertTrue(t.cpuFallbackCounts().isEmpty(),
                    "Qwen4 CUDA concurrency fell back: " + t.cpuFallbackCounts());
            System.out.println("qwen4 CUDA concurrent sessions identical argmax=" + argmax(a));
        } finally {
            pool.shutdownNow();
        }

        // Streaming generation with cancellation after two emitted tokens.
        InferenceSession cancelSession = new InferenceSession("qwen4-cancel", config);
        GenerationEngine engine = new GenerationEngine(t);
        CancellationToken cancel = new CancellationToken();
        int[] emitted = {0};
        var cancelResult = engine.generate(cancelSession,
                new GenerationEngine.GenerationRequest(prompt, 64,
                        new SamplingConfig(0f, 1f, 0, 1f, 0f, 0f, 42L), Set.of(), cancel),
                tok, (id, text) -> {
                    emitted[0]++;
                    if (emitted[0] >= 2) {
                        cancel.cancel();
                    }
                });
        assertEquals(GenerationEngine.TerminationReason.CANCELLED, cancelResult.reason(),
                "cancellation reason");
        assertTrue(cancelResult.generatedTokenIds().size() < 64,
                "cancellation did not stop generation");
        System.out.println("qwen4 cancellation reason=" + cancelResult.reason()
                + " generated=" + cancelResult.generatedTokenIds().size());
        t.releaseSession(cancelSession.kvCache());

        // Seeded non-greedy sampling is deterministic across sessions.
        SamplingConfig seeded = new SamplingConfig(0.8f, 0.9f, 40, 1.0f, 0f, 0f, 123L);
        List<Integer> sampleA = generateTokens(engine, t, config, tok, prompt, seeded, 2);
        List<Integer> sampleB = generateTokens(engine, t, config, tok, prompt, seeded, 2);
        assertEquals(sampleA, sampleB, "seeded sampling is not deterministic");
        assertFalse(sampleA.isEmpty());
        System.out.println("qwen4 seeded sampling deterministic tokens=" + sampleA);
        t.releaseAllSessions();
    }

    private static List<Integer> generateTokens(GenerationEngine engine, Qwen4Transformer transformer,
                                                TransformerConfig config, EvoBpeTokenizer tok,
                                                int[] prompt, SamplingConfig sampling, int maxTokens) {
        InferenceSession session = new InferenceSession("qwen4-sample", config);
        try {
            var result = engine.generate(session,
                    new GenerationEngine.GenerationRequest(prompt, maxTokens, sampling, Set.of()),
                    tok, null);
            assertEquals(GenerationEngine.TerminationReason.MAX_TOKENS_REACHED, result.reason());
            return result.generatedTokenIds();
        } finally {
            transformer.releaseSession(session.kvCache());
        }
    }

    private static KVCache kv(ai.enr.loader.api.Architecture arch, int trunk) {
        return new KVCache(trunk, arch.numKvHeads(), arch.keyLength(), 2048);
    }

    private static EvoBpeTokenizer tokenizer(LoadedModel model) {
        return new EvoBpeTokenizer(
                model.tokenizer().tokenToId(), model.tokenizer().bosTokenId(),
                model.tokenizer().eosTokenId(), model.tokenizer().unkTokenId(),
                model.tokenizer().padTokenId(), model.tokenizer().merges(),
                model.tokenizer().tokenTypes(), model.tokenizer().preTokenizer());
    }

    private static void assertLogitsClose(String label, float[] cpu, float[] cuda, float tol) {
        assertEquals(cpu.length, cuda.length, label + " length");
        float maxDiff = 0f;
        for (int i = 0; i < cpu.length; i++) {
            assertTrue(Float.isFinite(cuda[i]), label + " non-finite CUDA logit at " + i);
            maxDiff = Math.max(maxDiff, Math.abs(cpu[i] - cuda[i]));
        }
        System.out.printf("qwen4 %s CPU-vs-CUDA maxDiff=%.6f argmax=%d%n",
                label, maxDiff, argmax(cpu));
        assertTrue(maxDiff <= tol, label + " max diff " + maxDiff + " > " + tol);
        assertEquals(argmax(cpu), argmax(cuda), label + " argmax");
    }

    private static int argmax(float[] v) {
        int best = 0;
        for (int i = 1; i < v.length; i++) {
            if (v[i] > v[best]) {
                best = i;
            }
        }
        return best;
    }
}
