package ai.enr.tests;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonObject;
import ai.enr.inference.GenerationEngine;
import ai.enr.inference.sample.SamplingConfig;
import ai.enr.runtime.EnrRuntime;
import ai.enr.runtime.ModelInstance;
import ai.enr.runtime.RuntimeConfig;
import ai.enr.server.EnrServer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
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
 * Real RTX 5070 Ti / Llama-3.2-3B-Q4_K_M CUDA verification of the lifecycle,
 * concurrency, cancellation and API-sampling remediation. Gated by
 * {@code -Denr.model.path=...}.
 */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class CriticalRemediationRealGpuTest {

    private static RuntimeConfig config() {
        return RuntimeConfig.builder()
                .preferredBackend("cuda")
                .allowCudaFallback(false)
                .defaultMaxTokens(64)
                .maxConcurrentSessions(32)
                .requestTimeoutSeconds(120)
                .build();
    }

    private static EnrRuntime.InferenceOptions options(int maxTokens) {
        return new EnrRuntime.InferenceOptions(maxTokens,
                new SamplingConfig(0f, 1f, 0, 1f, 0f, 0f, 42L),
                Set.of(), null, 120);
    }

    private static Path modelPath() {
        return Path.of(System.getProperty("enr.model.path"));
    }

    @Test
    void firstInferenceSucceedsAfterEveryLoadAndReload() throws Exception {
        EnrRuntime runtime = new EnrRuntime(config());
        try {
            for (int cycle = 0; cycle < 5; cycle++) {
                ModelInstance model = runtime.loadModel(modelPath(), "reload-model", "cuda");
                assertTrue(model.fused(), "fused CUDA path not active");
                assertTrue(model.backend() instanceof ai.enr.compute.cuda.CudaBackend cb && cb.isReady(),
                        "load returned before CUDA module/weights were ready");
                var result = runtime.infer(model.id(), "What is the capital of France?",
                        options(4), null);
                assertFalse(result.failed(), "cycle " + cycle + " first inference failed: " + result.error());
                assertTrue(result.generatedTokens() > 0, "cycle " + cycle + " generated no tokens");
                runtime.unloadModel(model.id(), false);
                assertNull(runtime.models().get(model.id()));
            }
        } finally {
            runtime.shutdown();
        }
    }

    @Test
    void concurrentFirstRequestsAfterReloadAndDeterministicIsolation() throws Exception {
        EnrRuntime runtime = new EnrRuntime(config());
        try {
            for (int round = 0; round < 2; round++) {
                for (int level : new int[]{2, 4, 8}) {
                    ModelInstance model = runtime.loadModel(modelPath(), "concurrent-model", "cuda");
                    List<String> results = runConcurrent(runtime, model.id(), level, 4,
                            "The capital of France is");
                    assertEquals(level, results.size(), "wrong result count");
                    for (String result : results) {
                        assertFalse(result.contains("ERROR"), "round " + round + " level " + level + ": " + result);
                    }
                    runtime.unloadModel(model.id(), false);
                }
            }
            // Sessions are independent and deterministic with greedy sampling.
            ModelInstance model = runtime.loadModel(modelPath(), "isolation-model", "cuda");
            List<String> results = runConcurrent(runtime, model.id(), 8, 16,
                    "Write a short deterministic sentence:");
            assertEquals(8, results.size());
            assertEquals(1, results.stream().distinct().count(),
                    "identical greedy requests across sessions differed: " + results);
            assertEquals(0, runtime.sessions().liveCount(), "owned sessions not cleaned up");
            runtime.unloadModel(model.id(), false);
        } finally {
            runtime.shutdown();
        }
    }

    private static List<String> runConcurrent(EnrRuntime runtime, String modelId, int n,
                                              int maxTokens, String prompt) throws Exception {
        CountDownLatch ready = new CountDownLatch(n);
        CountDownLatch go = new CountDownLatch(1);
        ExecutorService pool = Executors.newVirtualThreadPerTaskExecutor();
        List<Future<String>> futures = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            final int id = i;
            futures.add(pool.submit(() -> {
                try {
                    ready.countDown();
                    go.await(10, TimeUnit.SECONDS);
                    var r = runtime.infer(modelId, prompt,
                            new EnrRuntime.InferenceOptions(maxTokens,
                                    new SamplingConfig(0f, 1f, 0, 1f, 0f, 0f, 42L),
                                    Set.of(), null, 120), null);
                    if (r.failed()) return "ERROR:" + r.error();
                    return java.util.Arrays.toString(r.tokenIds().toArray());
                } catch (Throwable t) {
                    return "ERROR:" + t;
                }
            }));
        }
        assertTrue(ready.await(10, TimeUnit.SECONDS));
        go.countDown();
        List<String> out = new ArrayList<>();
        for (Future<String> f : futures) out.add(f.get(120, TimeUnit.SECONDS));
        pool.shutdown();
        return out;
    }

    @Test
    void requestIdCancellationStopsDecodePrefillAndReportsCompletionTruthfully() throws Exception {
        EnrRuntime runtime = new EnrRuntime(config());
        try {
            ModelInstance model = runtime.loadModel(modelPath(), "cancel-model", "cuda");

            // Decode/streaming cancellation by request_id only.
            AtomicInteger emitted = new AtomicInteger();
            CountDownLatch twoTokens = new CountDownLatch(2);
            var handle = runtime.inferStream(model.id(),
                    "Write a detailed technical manual about distributed consensus algorithms.",
                    options(512), (tokenId, piece) -> {
                        emitted.incrementAndGet();
                        twoTokens.countDown();
                    });
            assertTrue(twoTokens.await(20, TimeUnit.SECONDS), "generation did not start");
            assertTrue(runtime.cancelStream(handle.requestId(), null),
                    "cancel by request_id should be accepted for active request");
            int countAtCancelReturn = emitted.get();
            var result = handle.future().get(60, TimeUnit.SECONDS);
            Thread.sleep(100);
            assertEquals(GenerationEngine.TerminationReason.CANCELLED, result.reason(),
                    "cancel should terminate generation as CANCELLED, got " + result.reason());
            assertEquals(countAtCancelReturn, emitted.get(),
                    "token listener invoked after cancel returned");
            assertTrue(result.generatedTokens() < 512, "cancel did not stop generation early");

            // Cancellation during prefill/tokenization: no token events should be emitted.
            StringBuilder longPrompt = new StringBuilder();
            for (int i = 0; i < 400; i++) {
                longPrompt.append("the quick brown fox jumps over the lazy dog ");
            }
            AtomicInteger prefillEmitted = new AtomicInteger();
            var prefillHandle = runtime.inferStream(model.id(), longPrompt.toString(), options(32),
                    (tokenId, piece) -> prefillEmitted.incrementAndGet());
            assertTrue(runtime.cancelStream(prefillHandle.requestId(), null),
                    "cancel during prefill/tokenization should be accepted");
            int emittedAtPrefillCancel = prefillEmitted.get();
            var prefillResult = prefillHandle.future().get(60, TimeUnit.SECONDS);
            Thread.sleep(50);
            assertEquals(GenerationEngine.TerminationReason.CANCELLED, prefillResult.reason());
            assertEquals(emittedAtPrefillCancel, prefillEmitted.get(),
                    "token listener invoked after prefill-phase cancel returned");

            // Cancel an already completed request must be truthful (false).
            var doneHandle = runtime.inferStream(model.id(), "Hello", options(4), null);
            var doneResult = doneHandle.future().get(60, TimeUnit.SECONDS);
            assertNotEquals(GenerationEngine.TerminationReason.ERROR, doneResult.reason());
            assertFalse(runtime.cancelStream(doneHandle.requestId(), null),
                    "completed request must not be reported as cancelled");
            assertNotEquals(GenerationEngine.TerminationReason.CANCELLED, doneResult.reason());

            // Concurrent cancel/completion race safety.
            ExecutorService racePool = Executors.newVirtualThreadPerTaskExecutor();
            try {
                for (int i = 0; i < 20; i++) {
                    final int delayMs = i % 3;
                    var h = runtime.inferStream(model.id(), "Count: 1 2 3", options(8), null);
                    Future<Boolean> cancelFuture = racePool.submit(() -> {
                        Thread.sleep(delayMs);
                        return runtime.cancelStream(h.requestId(), null);
                    });
                    var r = h.future().get(60, TimeUnit.SECONDS);
                    boolean accepted = cancelFuture.get(30, TimeUnit.SECONDS);
                    assertNotEquals(GenerationEngine.TerminationReason.ERROR, r.reason(), "race " + i);
                    if (accepted) {
                        assertEquals(GenerationEngine.TerminationReason.CANCELLED, r.reason(),
                                "accepted cancel must report CANCELLED (race " + i + ")");
                    } else {
                        assertNotEquals(GenerationEngine.TerminationReason.CANCELLED, r.reason(),
                                "rejected cancel must not report CANCELLED (race " + i + ")");
                    }
                }
            } finally {
                racePool.shutdown();
            }
            runtime.unloadModel(model.id(), false);
        } finally {
            runtime.shutdown();
        }
    }

    @Test
    void httpStreamingCancelUsesPublishedRequestIdAndSamplingApiValidates() throws Exception {
        EnrRuntime runtime = new EnrRuntime(config());
        EnrServer server = null;
        try {
            ModelInstance model = runtime.loadModel(modelPath(), "http-model", "cuda");
            server = new EnrServer(runtime, "127.0.0.1", 0);
            server.start();
            String base = "http://127.0.0.1:" + server.port();
            HttpClient http = HttpClient.newHttpClient();

            // Sampling API accepts supported parameters and rejects unsupported/invalid ones.
            JsonObject valid = new JsonObject()
                    .put("model", model.id()).put("prompt", "Hello").put("max_tokens", 4)
                    .put("temperature", 0.0f).put("top_p", 0.9f).put("top_k", 40)
                    .put("repeat_penalty", 1.1f).put("seed", 42);
            HttpResponse<String> ok = http.send(HttpRequest.newBuilder()
                    .uri(URI.create(base + "/api/v1/inference"))
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(Json.write(valid, false)))
                    .build(), HttpResponse.BodyHandlers.ofString());
            assertEquals(200, ok.statusCode(), ok.body());
            JsonObject accepted = Json.parseObject(ok.body());
            assertTrue(accepted.getInt("generated_tokens", 0) > 0, ok.body());

            HttpResponse<String> unsupported = http.send(HttpRequest.newBuilder()
                    .uri(URI.create(base + "/api/v1/inference"))
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(
                            "{\"model\":\"" + model.id() + "\",\"prompt\":\"Hello\",\"typical_p\":0.9}"))
                    .build(), HttpResponse.BodyHandlers.ofString());
            assertEquals(400, unsupported.statusCode(), unsupported.body());
            assertTrue(unsupported.body().contains("Unsupported parameter"), unsupported.body());

            HttpResponse<String> invalid = http.send(HttpRequest.newBuilder()
                    .uri(URI.create(base + "/api/v1/inference"))
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(
                            "{\"model\":\"" + model.id() + "\",\"prompt\":\"Hello\",\"top_p\":2.0}"))
                    .build(), HttpResponse.BodyHandlers.ofString());
            assertEquals(400, invalid.statusCode(), invalid.body());

            // SSE streaming: publish request_id in start event, cancel by that id.
            HttpRequest streamReq = HttpRequest.newBuilder()
                    .uri(URI.create(base + "/api/v1/inference/stream"))
                    .header("Content-Type", "application/json")
                    .header("Accept", "text/event-stream")
                    .POST(HttpRequest.BodyPublishers.ofString("{\"model\":\"" + model.id()
                            + "\",\"prompt\":\"Write a detailed technical manual about consensus.\","
                            + "\"max_tokens\":512,\"temperature\":0.0}"))
                    .build();
            HttpResponse<InputStream> streamResp = http.send(streamReq, HttpResponse.BodyHandlers.ofInputStream());
            assertEquals(200, streamResp.statusCode());
            String requestId = null;
            int tokenEvents = 0;
            boolean cancelledResponse = false;
            String doneReason = null;
            String event = null;
            try (BufferedReader br = new BufferedReader(
                    new InputStreamReader(streamResp.body(), StandardCharsets.UTF_8))) {
                String line;
                while ((line = br.readLine()) != null) {
                    if (line.startsWith("event:")) {
                        event = line.substring(6).trim();
                    } else if (line.startsWith("data:")) {
                        JsonObject data = Json.parseObject(line.substring(5).trim());
                        if ("start".equals(event)) {
                            requestId = data.getString("request_id");
                        } else if ("token".equals(event)) {
                            tokenEvents++;
                            if (!cancelledResponse && tokenEvents >= 2 && requestId != null) {
                                HttpResponse<String> cancel = http.send(HttpRequest.newBuilder()
                                        .uri(URI.create(base + "/api/v1/inference/cancel"))
                                        .header("Content-Type", "application/json")
                                        .POST(HttpRequest.BodyPublishers.ofString(
                                                "{\"request_id\":\"" + requestId + "\"}"))
                                        .build(), HttpResponse.BodyHandlers.ofString());
                                assertEquals(200, cancel.statusCode(), cancel.body());
                                JsonObject cancelBody = Json.parseObject(cancel.body());
                                assertTrue(cancelBody.getBoolean("cancelled", false), cancel.body());
                                cancelledResponse = true;
                            }
                        } else if ("done".equals(event)) {
                            doneReason = data.getString("reason");
                        }
                    }
                }
            }
            assertNotNull(requestId, "SSE start event did not publish request_id");
            assertTrue(cancelledResponse, "never cancelled stream");
            assertEquals("CANCELLED", doneReason, "SSE done reason should be CANCELLED");
            assertTrue(tokenEvents < 512, "cancel did not stop token events: " + tokenEvents);
            runtime.unloadModel(model.id(), false);
        } finally {
            if (server != null) server.close();
            runtime.shutdown();
        }
    }

    @Test
    void oneFailedRequestDoesNotInvalidateOtherConcurrentRequests() throws Exception {
        EnrRuntime runtime = new EnrRuntime(config());
        try {
            ModelInstance model = runtime.loadModel(modelPath(), "isolation-failure", "cuda");
            ExecutorService pool = Executors.newVirtualThreadPerTaskExecutor();
            Future<EnrRuntime.TextResult> failing = pool.submit(() -> {
                var r = runtime.infer(model.id(), "Hello", options(8), (tokenId, piece) -> {
                    if (tokenId == -1 || true) {
                        throw new IllegalStateException("controlled listener failure");
                    }
                });
                return r;
            });
            List<Future<EnrRuntime.TextResult>> healthy = new ArrayList<>();
            for (int i = 0; i < 4; i++) {
                healthy.add(pool.submit(() -> runtime.infer(model.id(), "Hello", options(8), null)));
            }
            var failed = failing.get(60, TimeUnit.SECONDS);
            // GenerationEngine converts listener RuntimeExceptions to ERROR results;
            // what matters is that other requests and the CUDA context remain valid.
            assertNotNull(failed);
            for (Future<EnrRuntime.TextResult> f : healthy) {
                var r = f.get(60, TimeUnit.SECONDS);
                assertFalse(r.failed(), "unrelated request failed: " + r.error());
                assertTrue(r.generatedTokens() > 0);
            }
            var after = runtime.infer(model.id(), "Hello again", options(4), null);
            assertFalse(after.failed(), "CUDA context became unusable after listener failure: " + after.error());
            pool.shutdown();
            runtime.unloadModel(model.id(), false);
        } finally {
            runtime.shutdown();
        }
    }
}
