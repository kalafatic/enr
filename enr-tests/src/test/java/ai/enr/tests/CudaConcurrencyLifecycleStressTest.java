package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.CancellationToken;
import ai.enr.inference.DeepSeekTransformer;
import ai.enr.inference.GenerationEngine;
import ai.enr.inference.HybridTransformer;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.NemotronHTransformer;
import ai.enr.inference.Qwen4Transformer;
import ai.enr.inference.Transformer;
import ai.enr.inference.TransformerConfig;
import ai.enr.inference.arch.ArchitectureAdapter;
import ai.enr.inference.arch.ArchitectureRegistry;
import ai.enr.inference.sample.SamplingConfig;
import ai.enr.inference.session.InferenceSession;
import ai.enr.loader.api.Architecture;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.gguf.GgufReader;
import ai.enr.runtime.EnrRuntime;
import ai.enr.runtime.GpuTransformer;
import ai.enr.runtime.ModelInstance;
import ai.enr.runtime.RuntimeConfig;
import ai.enr.tokenizer.EvoBpeTokenizer;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.Callable;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Concurrency and lifecycle stress verification for every shared CUDA executor
 * kind (STANDARD, HYBRID, DEEPSEEK, NEMOTRON_H, QWEN4):
 * concurrent first execution, independent session state, sustained concurrent
 * requests, decode/prefill cancellation, session release VRAM reclamation and
 * close/reload cycles. Real models are gated by properties; the DEEPSEEK
 * executor kind uses the synthetic DeepSeek2 fixture because no small real
 * split-layout artifact exists.
 */
class CudaConcurrencyLifecycleStressTest {

    @Test
    @EnabledIfSystemProperty(named = "enr.stress.path", matches = ".+")
    void realModelConcurrencyAndLifecycle() throws Exception {
        Path path = Path.of(System.getProperty("enr.stress.path"));
        Assumptions.assumeTrue(Files.exists(path), "missing model " + path);
        int threads = Integer.getInteger("enr.stress.threads", 4);
        int requestsPerThread = Integer.getInteger("enr.stress.requests", 4);
        int decodeTokens = Integer.getInteger("enr.stress.tokens", 3);
        int prefillLen = Integer.getInteger("enr.stress.prefilllen", 64);

        LoadedModel model = new GgufReader().read(path, false);
        Architecture arch = model.architecture();
        ArchitectureAdapter adapter = ArchitectureRegistry.withBuiltins()
                .find(arch.family()).orElseThrow();
        TransformerConfig config = TransformerConfig.from(arch);
        EvoBpeTokenizer tok = tokenizer(model);
        int[] encodedA = tok.encodeToArray("The capital of France is");
        int[] encodedB = tok.encodeToArray("The quick brown fox jumps over the lazy dog");
        final int[] promptA = encodedA.length > 0 ? encodedA : new int[]{1};
        final int[] promptB = encodedB.length > 0 ? encodedB : new int[]{1};
        String label = adapter.executorKind() + "/" + arch.family();
        System.out.printf(Locale.ROOT,
                "STRESS START kind=%s model=%s threads=%d requestsPerThread=%d tokens=%d prefillLen=%d%n",
                label, path.getFileName(), threads, requestsPerThread, decodeTokens, prefillLen);

        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        try {
            Transformer t = createExecutor(arch, config, new ModelWeights(model), cuda);
            long stressStart = System.nanoTime();
            // Phase 1: concurrent first execution / first initialization.
            List<Integer> expectedInit = null;
            Map<String, Object> initStats = runConcurrentInit(t, arch, config, promptA, threads);
            @SuppressWarnings("unchecked")
            List<List<Integer>> initResults = (List<List<Integer>>) initStats.get("results");
            for (List<Integer> r : initResults) {
                if (expectedInit == null) expectedInit = r;
                assertEquals(expectedInit, r, label + " concurrent first results differ");
            }
            System.out.printf(Locale.ROOT,
                    "STRESS INIT kind=%s successful=%d failures=%d maxLatencyMs=%.2f%n",
                    label, initStats.get("successes"), initStats.get("failures"),
                    ((double[]) initStats.get("latencyMs"))[0]);

            // Phase 2: independent baselines and session isolation.
            List<Integer> baselineA = runFresh(t, arch, config, promptA, decodeTokens);
            List<Integer> baselineB = runFresh(t, arch, config, promptB, decodeTokens);
            t.releaseAllSessions();
            if (cuda.deviceInfo().available()) cuda.syncDevice();
            long steadyVram = cuda.allocatedVramBytes();

            // Session reset on a reused, cleared KV cache must not resume from stale
            // device-resident recurrent/conv state (QWEN4/HYBRID/NEMOTRON_H).
            if (!(t instanceof GpuTransformer gpu && gpu.fused())) {
                KVCache reuse = newKv(t, arch, config);
                runDirect(t, promptA, reuse, decodeTokens);
                reuse.clear();
                List<Integer> afterReset = runDirect(t, promptA, reuse, decodeTokens);
                assertEquals(baselineA, afterReset, label + " stale state after kv.clear");
                t.releaseSession(reuse);
                System.out.printf(Locale.ROOT,
                        "STRESS RESET kind=%s clearedSessionMatchesBaseline=true%n", label);
            }

            // Phase 3: sustained concurrent requests over independent sessions.
            ExecutorService pool = Executors.newFixedThreadPool(threads);
            AtomicInteger failures = new AtomicInteger();
            List<Double> latencies = Collections.synchronizedList(new ArrayList<>());
            CountDownLatch go = new CountDownLatch(1);
            List<Future<Void>> futures = new ArrayList<>();
            for (int w = 0; w < threads; w++) {
                final int worker = w;
                futures.add(pool.submit(() -> {
                    go.await();
                    for (int r = 0; r < requestsPerThread; r++) {
                        int[] prompt = ((worker + r) & 1) == 0 ? promptA : promptB;
                        List<Integer> expected = ((worker + r) & 1) == 0 ? baselineA : baselineB;
                        KVCache kv = newKv(t, arch, config);
                        long t0 = System.nanoTime();
                        try {
                            List<Integer> got = runDirect(t, prompt, kv, decodeTokens);
                            double ms = (System.nanoTime() - t0) / 1e6;
                            latencies.add(ms);
                            if (!expected.equals(got)) {
                                failures.incrementAndGet();
                                System.err.println("STRESS MISMATCH kind=" + label + " worker=" + worker
                                        + " req=" + r + " expected=" + expected + " got=" + got);
                            }
                        } catch (Throwable e) {
                            failures.incrementAndGet();
                            System.err.println("STRESS ERROR kind=" + label + " worker=" + worker
                                    + " req=" + r + " error=" + e);
                        } finally {
                            t.releaseSession(kv);
                        }
                    }
                    return null;
                }));
            }
            go.countDown();
            for (Future<Void> f : futures) {
                f.get(600, TimeUnit.SECONDS);
            }
            pool.shutdownNow();
            t.releaseAllSessions();
            cuda.syncDevice();
            long endVram = cuda.allocatedVramBytes();
            double[] latArr = latencies.stream().mapToDouble(Double::doubleValue).toArray();
            Arrays.sort(latArr);
            double p50 = latArr.length == 0 ? 0 : latArr[latArr.length / 2];
            double p95 = latArr.length == 0 ? 0
                    : latArr[(int) Math.min(latArr.length - 1, Math.ceil(0.95 * latArr.length) - 1)];
            double max = latArr.length == 0 ? 0 : latArr[latArr.length - 1];
            System.out.printf(Locale.ROOT,
                    "STRESS CONCURRENT kind=%s requests=%d failures=%d p50Ms=%.2f p95Ms=%.2f maxMs=%.2f "
                            + "steadyVram=%d endVram=%d deltaVram=%d%n",
                    label, latencies.size(), failures.get(), p50, p95, max,
                    steadyVram, endVram, endVram - steadyVram);
            assertEquals(0, failures.get(), label + " stress failures");
            assertEquals(steadyVram, endVram, label + " VRAM not reclaimed after session release");

            // Phase 4: decode cancellation.
            CancellationToken decodeCancel = new CancellationToken();
            InferenceSession decodeSession = new InferenceSession("stress-decode-cancel", config);
            GenerationEngine engine = new GenerationEngine(t);
            AtomicInteger emitted = new AtomicInteger();
            var decodeResult = engine.generate(decodeSession,
                    new GenerationEngine.GenerationRequest(promptA, 16,
                            new SamplingConfig(0f, 1f, 0, 1f, 0f, 0f, 42L), Set.of(), decodeCancel),
                    tok, (id, text) -> {
                        if (emitted.incrementAndGet() >= 1) {
                            decodeCancel.cancel();
                        }
                    });
            assertEquals(GenerationEngine.TerminationReason.CANCELLED, decodeResult.reason(),
                    label + " decode cancellation reason");
            assertTrue(decodeResult.generatedTokenIds().size() < 16,
                    label + " decode cancellation did not stop generation");
            t.releaseSession(decodeSession.kvCache());
            System.out.printf(Locale.ROOT,
                    "STRESS CANCEL_DECODE kind=%s reason=%s generated=%d%n",
                    label, decodeResult.reason(), decodeResult.generatedTokenIds().size());

            // Phase 5: cancellation requested while prefill is running.
            int[] longPrompt = new int[prefillLen];
            for (int i = 0; i < longPrompt.length; i++) {
                longPrompt[i] = promptA[i % promptA.length];
            }
            // Warm the long-prompt weight/cache footprint first so the post-cancel
            // VRAM check measures session state reclamation, not lazy weight-cache
            // growth from newly routed expert slices.
            runFresh(t, arch, config, longPrompt, 1);
            t.releaseAllSessions();
            cuda.syncDevice();
            long preCancelVram = cuda.allocatedVramBytes();
            CancellationToken prefillCancel = new CancellationToken();
            InferenceSession prefillSession = new InferenceSession("stress-prefill-cancel", config);
            ExecutorService cancelPool = Executors.newSingleThreadExecutor();
            try {
                Future<GenerationEngine.GenerationResult> fut = cancelPool.submit(() ->
                        engine.generate(prefillSession,
                                new GenerationEngine.GenerationRequest(longPrompt, 4,
                                        new SamplingConfig(0f, 1f, 0, 1f, 0f, 0f, 42L),
                                        Set.of(), prefillCancel),
                                tok, null));
                Thread.sleep(5);
                prefillCancel.cancel();
                var prefillResult = fut.get(300, TimeUnit.SECONDS);
                assertEquals(GenerationEngine.TerminationReason.CANCELLED, prefillResult.reason(),
                        label + " prefill cancellation reason");
                System.out.printf(Locale.ROOT,
                        "STRESS CANCEL_PREFILL kind=%s promptLen=%d reason=%s generated=%d elapsedMs=%d%n",
                        label, longPrompt.length, prefillResult.reason(),
                        prefillResult.generatedTokenIds().size(), prefillResult.elapsedMs());
            } finally {
                cancelPool.shutdownNow();
                t.releaseSession(prefillSession.kvCache());
            }

            t.releaseAllSessions();
            cuda.syncDevice();
            long afterCancelVram = cuda.allocatedVramBytes();
            assertEquals(preCancelVram, afterCancelVram,
                    label + " VRAM not reclaimed after cancellation");

            // Phase 6: close/unload and reload with fresh backend, deterministic output.
            cuda.close();
            assertEquals(0L, cuda.allocatedVramBytes(), label + " VRAM not released on close");
            CudaBackend reloadedCuda = new CudaBackend();
            try {
                Transformer reloaded = createExecutor(arch, config, new ModelWeights(model), reloadedCuda);
                List<Integer> reloadedOut = runFresh(reloaded, arch, config, promptA, decodeTokens);
                assertEquals(baselineA, reloadedOut, label + " reload output mismatch");
                reloaded.releaseAllSessions();
                reloadedCuda.syncDevice();
                System.out.printf(Locale.ROOT,
                        "STRESS RELOAD kind=%s output=%s vram=%d elapsedMs=%.2f%n",
                        label, reloadedOut, reloadedCuda.allocatedVramBytes(),
                        (System.nanoTime() - stressStart) / 1e6);
                reloadedCuda.close();
                assertEquals(0L, reloadedCuda.allocatedVramBytes(),
                        label + " reload VRAM not released on close");
            } finally {
                try { reloadedCuda.close(); } catch (RuntimeException ignored) {}
            }
        } finally {
            try { cuda.close(); } catch (RuntimeException ignored) {}
            model.releaseHostCaches();
        }
    }

    @Test
    void deepseek2SyntheticExecutorConcurrencyAndLifecycle() throws Exception {
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        LoadedModel model = DeepSeekFixtures.eagerModel();
        Architecture arch = model.architecture();
        arch.maxSeqLen(512); // synthetic long-prompt cancellation coverage
        TransformerConfig config = TransformerConfig.from(arch);
        try {
            DeepSeekTransformer t = new DeepSeekTransformer(arch, config,
                    new ModelWeights(model), cuda);
            int[] promptA = {3, 4, 5};
            int[] promptB = {6, 7};
            List<Integer> expected = runDirect(t, promptA, syntheticKv(config), 3);
            List<Integer> expectedB = runDirect(t, promptB, syntheticKv(config), 3);
            t.releaseAllSessions();
            Map<String, Object> init = runConcurrentInit(t, arch, config, promptA, 4);
            @SuppressWarnings("unchecked")
            List<List<Integer>> results = (List<List<Integer>>) init.get("results");
            for (List<Integer> r : results) {
                assertEquals(expected.get(0), r.get(0), "synthetic DEEPSEEK concurrent mismatch");
            }
            ExecutorService pool = Executors.newFixedThreadPool(4);
            AtomicInteger failures = new AtomicInteger();
            CountDownLatch go = new CountDownLatch(1);
            List<Future<Void>> futures = new ArrayList<>();
            for (int w = 0; w < 4; w++) {
                final int worker = w;
                futures.add(pool.submit(() -> {
                    go.await();
                    for (int r = 0; r < 8; r++) {
                        int[] prompt = ((worker + r) & 1) == 0 ? promptA : promptB;
                        KVCache kv = syntheticKv(config);
                        try {
                            List<Integer> got = runDirect(t, prompt, kv, 3);
                            List<Integer> exp = ((worker + r) & 1) == 0 ? expected : expectedB;
                            if (!exp.equals(got)) failures.incrementAndGet();
                        } catch (Throwable e) {
                            failures.incrementAndGet();
                        } finally {
                            t.releaseSession(kv);
                        }
                    }
                    return null;
                }));
            }
            go.countDown();
            for (Future<Void> f : futures) f.get(120, TimeUnit.SECONDS);
            pool.shutdownNow();
            t.releaseAllSessions();
            cuda.syncDevice();
            long steadyVram = cuda.allocatedVramBytes();
            System.out.printf(Locale.ROOT,
                    "STRESS CONCURRENT kind=DEEPSEEK/deepseek2-synthetic requests=32 failures=%d vram=%d%n",
                    failures.get(), steadyVram);
            assertEquals(0, failures.get(), "synthetic DEEPSEEK concurrency failures");

            // Decode and prefill cancellation via the shared GenerationEngine.
            var ti = model.tokenizer();
            EvoBpeTokenizer tok = new EvoBpeTokenizer(ti.tokenToId(), ti.bosTokenId(),
                    ti.eosTokenId(), ti.unkTokenId(), ti.padTokenId(), ti.merges(),
                    ti.tokenTypes(), ti.preTokenizer(), ti.addSpacePrefix());
            GenerationEngine engine = new GenerationEngine(t);
            CancellationToken decodeCancel = new CancellationToken();
            InferenceSession decSession = new InferenceSession("ds-synthetic-decode-cancel", config);
            AtomicInteger emitted = new AtomicInteger();
            var decResult = engine.generate(decSession,
                    new GenerationEngine.GenerationRequest(promptA, 8,
                            new SamplingConfig(0f, 1f, 0, 1f, 0f, 0f, 42L), Set.of(), decodeCancel),
                    tok, (id, text) -> {
                        if (emitted.incrementAndGet() >= 1) decodeCancel.cancel();
                    });
            assertEquals(GenerationEngine.TerminationReason.CANCELLED, decResult.reason(),
                    "synthetic DEEPSEEK decode cancellation reason");
            t.releaseSession(decSession.kvCache());
            CancellationToken prefillCancel = new CancellationToken();
            InferenceSession preSession = new InferenceSession("ds-synthetic-prefill-cancel", config);
            ExecutorService cancelPool = Executors.newSingleThreadExecutor();
            try {
                int[] longPrompt = new int[512];
                for (int i = 0; i < longPrompt.length; i++) longPrompt[i] = 3 + (i % 8);
                Future<GenerationEngine.GenerationResult> cf = cancelPool.submit(() ->
                        engine.generate(preSession,
                                new GenerationEngine.GenerationRequest(
                                        longPrompt, 4,
                                        new SamplingConfig(0f, 1f, 0, 1f, 0f, 0f, 42L),
                                        Set.of(), prefillCancel), tok, null));
                Thread.sleep(5);
                prefillCancel.cancel();
                var preResult = cf.get(30, TimeUnit.SECONDS);
                assertEquals(GenerationEngine.TerminationReason.CANCELLED, preResult.reason(),
                        "synthetic DEEPSEEK prefill cancellation reason");
                System.out.printf(Locale.ROOT,
                        "STRESS CANCEL kind=DEEPSEEK/deepseek2-synthetic decode=%s prefill=%s%n",
                        decResult.reason(), preResult.reason());
            } finally {
                cancelPool.shutdownNow();
                t.releaseSession(preSession.kvCache());
            }

            // Close and reload the executor with a fresh backend.
            t.releaseAllSessions();
            cuda.close();
            assertEquals(0L, cuda.allocatedVramBytes(), "synthetic DEEPSEEK close leak");
            CudaBackend reloadedCuda = new CudaBackend();
            try {
                DeepSeekTransformer reloaded = new DeepSeekTransformer(arch, config,
                        new ModelWeights(model), reloadedCuda);
                KVCache rk = syntheticKv(config);
                List<Integer> reloadedOut;
                try {
                    reloadedOut = runDirect(reloaded, promptA, rk, 3);
                } finally {
                    reloaded.releaseSession(rk);
                }
                assertEquals(expected, reloadedOut, "synthetic DEEPSEEK reload mismatch");
                reloaded.releaseAllSessions();
                reloadedCuda.close();
                assertEquals(0L, reloadedCuda.allocatedVramBytes(),
                        "synthetic DEEPSEEK reload close leak");
                System.out.println("STRESS RELOAD kind=DEEPSEEK/deepseek2-synthetic output=" + reloadedOut);
            } finally {
                try { reloadedCuda.close(); } catch (RuntimeException ignored) {}
            }
        } finally {
            try { cuda.close(); } catch (RuntimeException ignored) {}
        }
    }

    @Test
    void runtimeModelSwitchingAndActiveUnload() throws Exception {
        String pa = System.getProperty("enr.switch.pathA");
        String pb = System.getProperty("enr.switch.pathB");
        Assumptions.assumeTrue(pa != null && !pa.isBlank() && Files.exists(Path.of(pa)),
                "enr.switch.pathA not configured");
        Assumptions.assumeTrue(pb != null && !pb.isBlank() && Files.exists(Path.of(pb)),
                "enr.switch.pathB not configured");
        Path pathA = Path.of(pa);
        Path pathB = Path.of(pb);
        CudaBackend probe = new CudaBackend();
        Assumptions.assumeTrue(probe.deviceInfo().available(), "CUDA unavailable");
        RuntimeConfig runtimeConfig = RuntimeConfig.builder()
                .preferredBackend("cuda")
                .defaultMaxTokens(2)
                .requestTimeoutSeconds(900)
                .build();
        EnrRuntime runtime = new EnrRuntime(runtimeConfig);
        try {
            var opts = new EnrRuntime.InferenceOptions(2, SamplingConfig.defaults(),
                    Set.of(), null, 900);
            for (int cycle = 0; cycle < 2; cycle++) {
                ModelInstance a = runtime.loadModel(pathA, "switch-a-" + cycle, "cuda");
                var ra = runtime.infer(a.id(), "The capital of France is", opts, null);
                assertFalse(ra.failed(), "switch A infer failed: " + ra.error());
                ModelInstance b = runtime.loadModel(pathB, "switch-b-" + cycle, "cuda");
                var rb = runtime.infer(b.id(), "The capital of France is", opts, null);
                assertFalse(rb.failed(), "switch B infer failed: " + rb.error());
                CudaBackend backendA = (CudaBackend) a.backend();
                runtime.unloadModel(a.id(), true);
                assertTrue(backendA.isClosed(), "A backend not closed cycle " + cycle);
                assertEquals(0L, backendA.allocatedVramBytes(), "A VRAM not reclaimed cycle " + cycle);
                var rb2 = runtime.infer(b.id(), "The quick brown fox jumps over the lazy dog", opts, null);
                assertFalse(rb2.failed(), "B infer after A unload failed: " + rb2.error());
                CudaBackend backendB = (CudaBackend) b.backend();
                runtime.unloadModel(b.id(), true);
                assertTrue(backendB.isClosed(), "B backend not closed cycle " + cycle);
                assertEquals(0L, backendB.allocatedVramBytes(), "B VRAM not reclaimed cycle " + cycle);
                System.out.printf(Locale.ROOT,
                        "STRESS SWITCH cycle=%d A=%s B=%s bothClosed=true%n",
                        cycle, ra.tokenIds(), rb.tokenIds());
            }
            // Active-request forced unload: cancel + drain + deferred close.
            ModelInstance active = runtime.loadModel(pathA, "switch-active", "cuda");
            CudaBackend activeBackend = (CudaBackend) active.backend();
            StringBuilder longPrompt = new StringBuilder();
            for (int i = 0; i < 256; i++) longPrompt.append("word ");
            ExecutorService pool = Executors.newSingleThreadExecutor();
            var optsLong = new EnrRuntime.InferenceOptions(8, SamplingConfig.defaults(),
                    Set.of(), null, 900);
            Future<EnrRuntime.TextResult> fut = pool.submit(() ->
                    runtime.infer(active.id(), longPrompt.toString(), optsLong, null));
            long leaseDeadline = System.currentTimeMillis() + 10_000;
            while (active.activeGenerations() <= 0 && System.currentTimeMillis() < leaseDeadline) {
                Thread.sleep(1);
            }
            assertTrue(active.activeGenerations() > 0, "active request did not acquire lease");
            long unloadStart = System.nanoTime();
            runtime.unloadModel(active.id(), true);
            double unloadMs = (System.nanoTime() - unloadStart) / 1e6;
            var activeResult = fut.get(300, TimeUnit.SECONDS);
            assertNotNull(activeResult);
            assertNotEquals(GenerationEngine.TerminationReason.ERROR, activeResult.reason(),
                    "active request failed during forced unload: " + activeResult.error());
            assertTrue(activeBackend.isClosed(), "active-unload backend not closed after drain");
            assertEquals(0L, activeBackend.allocatedVramBytes(), "active-unload VRAM not reclaimed");
            pool.shutdownNow();
            System.out.printf(Locale.ROOT,
                    "STRESS ACTIVE_UNLOAD reason=%s generated=%d unloadMs=%.2f closed=true%n",
                    activeResult.reason(), activeResult.generatedTokens(), unloadMs);
            // Reload after active unload.
            ModelInstance reloaded = runtime.loadModel(pathA, "switch-reloaded", "cuda");
            var rr = runtime.infer(reloaded.id(), "The capital of France is", opts, null);
            assertFalse(rr.failed(), "reload after active unload failed: " + rr.error());
            CudaBackend reloadedBackend = (CudaBackend) reloaded.backend();
            runtime.unloadModel(reloaded.id(), true);
            assertTrue(reloadedBackend.isClosed(), "reloaded backend not closed");
            assertEquals(0L, reloadedBackend.allocatedVramBytes(), "reloaded VRAM not reclaimed");
            System.out.printf(Locale.ROOT,
                    "STRESS RELOAD_AFTER_UNLOAD tokens=%s closed=true%n", rr.tokenIds());
        } finally {
            runtime.shutdown();
        }
    }

    // ---- shared helpers ----

    private static EvoBpeTokenizer tokenizer(LoadedModel model) {
        var ti = model.tokenizer();
        return new EvoBpeTokenizer(ti.tokenToId(), ti.bosTokenId(), ti.eosTokenId(),
                ti.unkTokenId(), ti.padTokenId(), ti.merges(), ti.tokenTypes(),
                ti.preTokenizer(), ti.addSpacePrefix());
    }

    private static Transformer createExecutor(Architecture arch, TransformerConfig config,
                                              ModelWeights weights, CudaBackend cuda) {
        ArchitectureAdapter adapter = ArchitectureRegistry.withBuiltins()
                .find(arch.family()).orElseThrow();
        return switch (adapter.executorKind()) {
            case STANDARD -> new GpuTransformer(config, weights, cuda,
                    adapter.denseTransformerLayout(), adapter.denseTransformerSpec(arch));
            case HYBRID -> new HybridTransformer(arch, config, weights, cuda);
            case NEMOTRON_H -> new NemotronHTransformer(arch, config, weights, cuda);
            case QWEN4 -> new Qwen4Transformer(arch, config, weights, cuda);
            case DEEPSEEK -> new DeepSeekTransformer(arch, config, weights, cuda);
        };
    }

    private static KVCache newKv(Transformer t, Architecture arch, TransformerConfig config) {
        if (t instanceof Qwen4Transformer q) {
            return new KVCache(q.trunkLayerCount(), arch.numKvHeads(), arch.keyLength(), 2048);
        }
        return new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(),
                Math.max(config.maxSeqLen(), 256));
    }

    private static KVCache syntheticKv(TransformerConfig config) {
        return new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(),
                Math.max(config.maxSeqLen(), 256));
    }

    private static List<Integer> runDirect(Transformer t, int[] prompt, KVCache kv, int tokens) {
        float[] logits = t.forward(prompt, kv);
        List<Integer> out = new ArrayList<>();
        for (int i = 0; i < tokens; i++) {
            int tok = argmax(logits);
            out.add(tok);
            if (i + 1 < tokens) {
                logits = t.forward(new int[]{tok}, kv);
            }
        }
        return out;
    }

    private static List<Integer> runFresh(Transformer t, Architecture arch, TransformerConfig config,
                                          int[] prompt, int tokens) {
        KVCache kv = newKv(t, arch, config);
        try {
            return runDirect(t, prompt, kv, tokens);
        } finally {
            t.releaseSession(kv);
        }
    }

    private static Map<String, Object> runConcurrentInit(Transformer t, Architecture arch,
                                                         TransformerConfig config, int[] prompt,
                                                         int threads) throws Exception {
        ExecutorService pool = Executors.newFixedThreadPool(threads);
        CountDownLatch go = new CountDownLatch(1);
        AtomicInteger failures = new AtomicInteger();
        List<List<Integer>> results = Collections.synchronizedList(new ArrayList<>());
        AtomicInteger successes = new AtomicInteger();
        double[] latency = new double[2]; // max, total
        List<Future<Void>> futures = new ArrayList<>();
        for (int i = 0; i < threads; i++) {
            futures.add(pool.submit(() -> {
                go.await();
                KVCache kv = newKv(t, arch, config);
                long t0 = System.nanoTime();
                try {
                    List<Integer> out = runDirect(t, prompt, kv, 1);
                    results.add(out);
                    successes.incrementAndGet();
                } catch (Throwable e) {
                    failures.incrementAndGet();
                    System.err.println("STRESS INIT ERROR: " + e);
                } finally {
                    double ms = (System.nanoTime() - t0) / 1e6;
                    synchronized (latency) {
                        latency[0] = Math.max(latency[0], ms);
                        latency[1] += ms;
                    }
                    t.releaseSession(kv);
                }
                return null;
            }));
        }
        go.countDown();
        for (Future<Void> f : futures) f.get(300, TimeUnit.SECONDS);
        pool.shutdownNow();
        return Map.of("results", results, "successes", successes.get(),
                "failures", failures.get(), "latencyMs", latency);
    }

    private static int argmax(float[] v) {
        int best = 0;
        for (int i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
        return best;
    }
}
