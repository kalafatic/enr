package ai.enr.compute.cuda;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Real-CUDA lifecycle verification for the Driver API context/module state.
 * Context affinity is verified on actual OS threads and virtual threads,
 * including concurrent initialization and shared-context survival after one
 * backend is closed (model unload isolation).
 */
class CudaContextLifecycleTest {

    @Test
    void contextBindsOnFreshPlatformAndMigratingVirtualThreads() throws Exception {
        CudaBackend backend = new CudaBackend();
        Assumptions.assumeTrue(backend.deviceInfo().available(), "CUDA unavailable");
        try {
            backend.ensureFusedReady();
            assertTrue(backend.isReady());
            assertTrue(backend.isContextCurrentOnCallingThread());

            AtomicReference<Throwable> failure = new AtomicReference<>();
            Thread platform = new Thread(() -> {
                try {
                    long ptr = backend.allocateDevice(4096);
                    assertTrue(backend.isContextCurrentOnCallingThread(),
                            "context must be bound on fresh platform thread");
                    backend.freeDevicePtr(ptr, 4096);
                } catch (Throwable t) {
                    failure.set(t);
                }
            }, "cuda-binding-platform");
            platform.start();
            platform.join(10_000);
            assertNull(failure.get(), () -> "platform thread CUDA failure: " + failure.get());

            for (int i = 0; i < 64; i++) {
                final int trial = i;
                Thread vt = Thread.ofVirtual().name("cuda-vt-" + i).start(() -> {
                    try {
                        long a = backend.allocateDevice(4096);
                        if (!backend.isContextCurrentOnCallingThread()) {
                            throw new AssertionError("virtual thread trial " + trial + " lost context before yield");
                        }
                        Thread.sleep(1); // force unmount; may resume on another carrier
                        long b = backend.allocateDevice(4096);
                        if (!backend.isContextCurrentOnCallingThread()) {
                            throw new AssertionError("virtual thread trial " + trial + " lost context after yield");
                        }
                        backend.freeDevicePtr(a, 4096);
                        backend.freeDevicePtr(b, 4096);
                    } catch (Throwable t) {
                        failure.compareAndSet(null, t);
                    }
                });
                vt.join(10_000);
                if (failure.get() != null) break;
            }
            assertNull(failure.get(), () -> "virtual thread CUDA context failure: " + failure.get());
        } finally {
            backend.close();
        }
    }

    @Test
    void concurrentModuleInitializationAcrossBackendsIsConsistent() throws Exception {
        int n = 8;
        List<CudaBackend> backends = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            backends.add(new CudaBackend());
        }
        Assumptions.assumeTrue(backends.get(0).deviceInfo().available(), "CUDA unavailable");
        try {
            CountDownLatch ready = new CountDownLatch(n);
            CountDownLatch go = new CountDownLatch(1);
            List<Thread> threads = new ArrayList<>();
            AtomicReference<Throwable> failure = new AtomicReference<>();
            for (int i = 0; i < n; i++) {
                final CudaBackend b = backends.get(i);
                Thread t = new Thread(() -> {
                    try {
                        ready.countDown();
                        assertTrue(go.await(10, TimeUnit.SECONDS));
                        b.ensureFusedReady();
                        if (!b.isReady() || !b.isContextCurrentOnCallingThread()) {
                            throw new AssertionError("backend not ready/bound after concurrent init");
                        }
                        long ptr = b.allocateDevice(8192);
                        b.freeDevicePtr(ptr, 8192);
                    } catch (Throwable e) {
                        failure.compareAndSet(null, e);
                    }
                }, "cuda-init-" + i);
                t.start();
                threads.add(t);
            }
            assertTrue(ready.await(10, TimeUnit.SECONDS));
            go.countDown();
            for (Thread t : threads) t.join(20_000);
            assertNull(failure.get(), () -> "concurrent init failure: " + failure.get());
            for (CudaBackend b : backends) assertTrue(b.isReady());

            // Closing one backend (model unload) must only unload that backend's
            // modules/buffers; the shared context and other backends stay valid.
            CudaBackend first = backends.remove(0);
            first.close();
            for (CudaBackend b : backends) {
                assertTrue(b.isReady(), "shared context disappeared after another backend closed");
                long ptr = b.allocateDevice(4096);
                assertTrue(b.isContextCurrentOnCallingThread());
                b.freeDevicePtr(ptr, 4096);
            }
        } finally {
            for (CudaBackend b : backends) {
                try { b.close(); } catch (Throwable ignored) {}
            }
        }
    }
}
