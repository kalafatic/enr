package ai.enr.runtime;

import ai.enr.inference.GenerationEngine;
import ai.enr.inference.sample.SamplingConfig;
import org.junit.jupiter.api.Test;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Session scheduling/cancellation invariants:
 * - concurrent requests sharing one session are serialized (KV/context safety);
 * - request timeout uses a request-scoped token and leaves the session usable;
 * - cancel-by-session aborts the active request and does not poison later ones;
 * - max-concurrent-sessions enforcement is race-free.
 */
class InferenceSessionConcurrencyTest {

    private static final Path MODELS = Path.of("src/test/resources/models").toAbsolutePath();

    private static RuntimeConfig config(int maxSessions) {
        return RuntimeConfig.builder()
                .addModelDirectory(MODELS)
                .preferredBackend("cpu")
                .maxConcurrentSessions(maxSessions)
                .defaultMaxTokens(8)
                .requestTimeoutSeconds(120)
                .build();
    }

    private static EnrRuntime.InferenceOptions options(int maxTokens, String sessionId,
                                                        Integer timeoutSeconds) {
        var defaults = EnrRuntime.InferenceOptions.defaults();
        return new EnrRuntime.InferenceOptions(maxTokens,
                new SamplingConfig(0f, 1f, 0, 1f, 0f, 0f, 42L),
                Set.of(), sessionId, timeoutSeconds);
    }

    private static EnrRuntime runtimeWithTinyMax(int maxSessions) throws Exception {
        EnrRuntime runtime = new EnrRuntime(config(maxSessions));
        runtime.loadModel(MODELS.resolve("tiny-evo.gguf"));
        return runtime;
    }

    @Test
    void concurrentRequestsSharingSessionAreSerialized() throws Exception {
        EnrRuntime runtime = runtimeWithTinyMax(8);
        try {
            var session = runtime.createSession("tiny-evo");
            AtomicInteger activeCallbacks = new AtomicInteger();
            AtomicInteger maxActiveCallbacks = new AtomicInteger();
            ExecutorService pool = Executors.newVirtualThreadPerTaskExecutor();
            CountDownLatch go = new CountDownLatch(1);
            List<Future<EnrRuntime.TextResult>> futures = new ArrayList<>();
            for (int i = 0; i < 2; i++) {
                final int token = 4 + i;
                futures.add(pool.submit(() -> {
                    go.await(10, TimeUnit.SECONDS);
                    return runtime.infer("tiny-evo", "token_" + token,
                            options(4, session.id(), 30), (tokenId, piece) -> {
                                int now = activeCallbacks.incrementAndGet();
                                maxActiveCallbacks.accumulateAndGet(now, Math::max);
                                try {
                                    Thread.sleep(10);
                                } catch (InterruptedException e) {
                                    Thread.currentThread().interrupt();
                                } finally {
                                    activeCallbacks.decrementAndGet();
                                }
                            });
                }));
            }
            go.countDown();
            for (Future<EnrRuntime.TextResult> future : futures) {
                var result = future.get(60, TimeUnit.SECONDS);
                assertNotEquals(GenerationEngine.TerminationReason.ERROR, result.reason(),
                        result.error());
                assertNotEquals(GenerationEngine.TerminationReason.CANCELLED, result.reason());
                assertTrue(result.generatedTokens() > 0);
            }
            pool.shutdown();
            assertEquals(1, maxActiveCallbacks.get(),
                    "token callbacks for two requests sharing a session overlapped");
            assertEquals(1, runtime.sessions().liveCount());
            runtime.deleteSession(session.id());
        } finally {
            runtime.shutdown();
        }
    }

    @Test
    void requestTimeoutIsRequestScopedAndSessionRemainsUsable() throws Exception {
        EnrRuntime runtime = runtimeWithTinyMax(8);
        try {
            var session = runtime.createSession("tiny-evo");
            var timedOut = runtime.infer("tiny-evo", "token_4",
                    options(8, session.id(), 1), (tokenId, piece) -> {
                        try {
                            Thread.sleep(700);
                        } catch (InterruptedException e) {
                            Thread.currentThread().interrupt();
                        }
                    });
            assertEquals(GenerationEngine.TerminationReason.CANCELLED, timedOut.reason(),
                    "1s request timeout must cancel generation");

            var next = runtime.infer("tiny-evo", "token_5",
                    options(2, session.id(), 30), null);
            assertNotEquals(GenerationEngine.TerminationReason.CANCELLED, next.reason(),
                    "session cancellation must not persist after a timed-out request");
            assertNotEquals(GenerationEngine.TerminationReason.ERROR, next.reason(), next.error());
            runtime.deleteSession(session.id());
        } finally {
            runtime.shutdown();
        }
    }

    @Test
    void cancelBySessionAbortsActiveRequestWithoutPoisoningNextRequest() throws Exception {
        EnrRuntime runtime = runtimeWithTinyMax(8);
        try {
            var session = runtime.createSession("tiny-evo");
            CountDownLatch started = new CountDownLatch(1);
            ExecutorService pool = Executors.newVirtualThreadPerTaskExecutor();
            Future<EnrRuntime.TextResult> future = pool.submit(() ->
                    runtime.infer("tiny-evo", "token_4", options(8, session.id(), 30),
                            (tokenId, piece) -> {
                                started.countDown();
                                try {
                                    Thread.sleep(500);
                                } catch (InterruptedException e) {
                                    Thread.currentThread().interrupt();
                                }
                            }));
            assertTrue(started.await(10, TimeUnit.SECONDS), "generation did not start");
            assertTrue(runtime.cancelStream(null, session.id()),
                    "cancel by active session id should be accepted");
            var cancelled = future.get(30, TimeUnit.SECONDS);
            pool.shutdown();
            assertEquals(GenerationEngine.TerminationReason.CANCELLED, cancelled.reason());

            var next = runtime.infer("tiny-evo", "token_5",
                    options(2, session.id(), 30), null);
            assertNotEquals(GenerationEngine.TerminationReason.CANCELLED, next.reason(),
                    "later request on the same session must not inherit the old cancellation");
            assertNotEquals(GenerationEngine.TerminationReason.ERROR, next.reason(), next.error());
            runtime.deleteSession(session.id());
        } finally {
            runtime.shutdown();
        }
    }

    @Test
    void sessionLimitIsEnforcedUnderConcurrentCreation() throws Exception {
        EnrRuntime runtime = runtimeWithTinyMax(2);
        ExecutorService pool = Executors.newVirtualThreadPerTaskExecutor();
        CountDownLatch go = new CountDownLatch(1);
        List<Future<Boolean>> futures = new ArrayList<>();
        for (int i = 0; i < 16; i++) {
            futures.add(pool.submit(() -> {
                go.await(10, TimeUnit.SECONDS);
                try {
                    runtime.createSession("tiny-evo");
                    return true;
                } catch (IllegalStateException e) {
                    return false;
                }
            }));
        }
        go.countDown();
        int created = 0;
        for (Future<Boolean> f : futures) {
            if (f.get(30, TimeUnit.SECONDS)) created++;
        }
        pool.shutdown();
        assertEquals(2, created, "maxConcurrentSessions=2 must allow exactly two sessions");
        assertEquals(2, runtime.sessions().liveCount());
        runtime.shutdown();
    }
}
