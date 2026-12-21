package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import ai.enr.compute.cuda.CudaDriver;
import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.inference.KVCache;
import ai.enr.inference.Transformer;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.Architecture;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.ModelInstance;
import ai.enr.runtime.RuntimeConfig;
import ai.enr.runtime.EnrRuntime;
import ai.enr.runtime.GpuTransformer;
import ai.enr.tokenizer.EvoBpeTokenizer;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.lang.foreign.Arena;
import java.lang.reflect.Field;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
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
 * Real-device allocation lifecycle, OOM rollback, cache ownership and SM120
 * regression verification for the shared CUDA backend.
 */
class GpuAllocationLifecycleTest {

    private static final long ONE_MB = 1L << 20;

    private static long freeDeviceBytes() {
        try (Arena arena = Arena.ofConfined()) {
            long[] info = CudaDriver.cuMemGetInfo(arena);
            return info[0];
        } catch (Throwable t) {
            throw new IllegalStateException("cuMemGetInfo failed: " + t.getMessage(), t);
        }
    }

    private static long reserveBytes(CudaBackend cuda) {
        long total = cuda.deviceInfo().totalMemoryBytes();
        return Math.max(512L << 20, Math.min(2L << 30, total / 16L));
    }

    private static CudaBackend newBackend() {
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        cuda.ensureFusedReady();
        return cuda;
    }

    private static QuantizedWeight q8Weight(int rows, int cols, int seed) {
        int rawSize = rows * (cols / 32) * 34;
        byte[] raw = new byte[rawSize];
        for (int r = 0; r < rows; r++) {
            int blocks = cols / 32;
            for (int b = 0; b < blocks; b++) {
                int off = (r * blocks + b) * 34;
                // Finite small half scale (~0.01): 0x211f little-endian.
                raw[off] = 0x1f;
                raw[off + 1] = 0x21;
                for (int i = 0; i < 32; i++) {
                    int v = ((r * 31 + b * 17 + i * 7 + seed) % 33) - 16;
                    raw[off + 2 + i] = (byte) v;
                }
            }
        }
        return new QuantizedWeight(GgufQuant.GGML_TYPE_Q8_0, rows, cols, raw);
    }

    private static float[] input(int cols, int seed) {
        float[] x = new float[cols];
        for (int i = 0; i < cols; i++) {
            x[i] = ((i * 13 + seed) % 19 - 9) * 0.03125f;
        }
        return x;
    }

    private static void warmScratchClass(CudaBackend cuda, long bytes) {
        long ptr = cuda.uploadRawFloats(new float[(int) (Math.max(4, bytes) / 4)]);
        cuda.freeDevicePtr(ptr, Math.max(16, bytes));
    }

    /** Chunked device-memory blocker; frees every chunk on close. */
    private static final class FreeBlocker implements AutoCloseable {
        final CudaBackend cuda;
        final List<long[]> chunks = new ArrayList<>();
        long total;

        FreeBlocker(CudaBackend cuda) {
            this.cuda = cuda;
        }

        /** Allocates chunks until free device memory is close to {@code targetFree}. */
        void reserveTo(long targetFree) {
            long free = freeDeviceBytes();
            if (targetFree <= 0 || free <= targetFree + ONE_MB) {
                Assumptions.assumeTrue(false, "insufficient free VRAM for controlled blocker: free="
                        + free + " target=" + targetFree);
            }
            long chunk = Math.min(512L * ONE_MB, Math.max(8L * ONE_MB, free - targetFree));
            // Every chunk is > 1 MiB so release returns it directly to the driver
            // rather than retaining it in the small scratch pool.
            long minChunk = 2L * ONE_MB;
            while (chunks.size() < 1024) {
                free = freeDeviceBytes();
                long remaining = free - targetFree;
                if (remaining < minChunk) {
                    break;
                }
                long want = Math.min(chunk, remaining);
                try {
                    long ptr = cuda.allocateDevice(want);
                    chunks.add(new long[]{ptr, want});
                    total += want;
                } catch (RuntimeException e) {
                    if (chunk <= minChunk) {
                        break;
                    }
                    chunk = Math.max(minChunk, chunk / 2L);
                    continue;
                }
                if (free - want - targetFree < chunk / 4L) {
                    chunk = Math.max(minChunk, chunk / 2L);
                }
            }
        }

        @Override
        public void close() {
            for (int i = chunks.size() - 1; i >= 0; i--) {
                long[] c = chunks.get(i);
                cuda.freeDevicePtr(c[0], c[1]);
            }
            chunks.clear();
        }
    }

    private static void assumeCacheCapacity(CudaBackend cuda, long neededAboveReserve) {
        long reserve = reserveBytes(cuda);
        long free = freeDeviceBytes();
        Assumptions.assumeTrue(free > reserve + neededAboveReserve,
                "free VRAM below cache-capacity threshold: free=" + free
                        + " reserve=" + reserve + " neededAboveReserve=" + neededAboveReserve);
    }

    private static void assertFinite(float[] data, String label) {
        assertNotNull(data, label + " null");
        for (int i = 0; i < data.length; i++) {
            assertTrue(Float.isFinite(data[i]), label + " non-finite at " + i + ": " + data[i]);
        }
    }

    // ---- Test A: successful uncached Q8_0 uploads release their temporary buffers ----

    @Test
    void uncachedQ8UploadDoesNotLeak() {
        CudaBackend cuda = newBackend();
        try {
            int rows = 4096, cols = 2048;
            QuantizedWeight w = q8Weight(rows, cols, 1);
            float[] x = input(cols, 2);
            warmScratchClass(cuda, (long) cols * 4L);
            warmScratchClass(cuda, (long) rows * 4L);
            long rawSize = w.rawSizeBytes();
            long targetFree = 256L * ONE_MB; // below cache reserve => forced uncached path, generous for driver overhead
            FreeBlocker blocker = new FreeBlocker(cuda);
            blocker.reserveTo(targetFree);
            try {
                long baseAllocated = cuda.allocatedVramBytes();
                long baseActive = cuda.activeAllocationCount();
                long baseScratch = cuda.scratchPoolBytes();
                int baseFailures = (int) cuda.allocationFailureCount();
                for (int i = 0; i < 8; i++) {
                    FloatTensor y = cuda.matmulQuantized(FloatTensor.of(x, 1, cols), w);
                    assertFinite(y.data(), "uncached q8 iteration " + i);
                    assertEquals(baseAllocated, cuda.allocatedVramBytes(),
                            "uncached Q8 temporary device memory leaked at iteration " + i);
                    assertEquals(baseActive, cuda.activeAllocationCount(),
                            "active allocation count not restored at iteration " + i);
                    assertEquals(0, cuda.quantizedWeightCacheEntries(),
                            "uncached upload must not insert a cache entry");
                    assertEquals(baseScratch, cuda.scratchPoolBytes(),
                            "scratch footprint changed unexpectedly at iteration " + i);
                    assertEquals(baseFailures, cuda.allocationFailureCount(),
                            "unexpected allocation failure at iteration " + i);
                }
                assertEquals(0L, cuda.cleanupFailureCount());
                System.out.printf(Locale.ROOT,
                        "ALLOC_TEST A blocker=%d baseAllocated=%d baseActive=%d baseScratch=%d "
                                + "endAllocated=%d endActive=%d cacheEntries=%d cacheBytes=%d "
                                + "allocFailures=%d cleanupFailures=%d freeBytes=%d%n",
                        blocker.total, baseAllocated, baseActive, baseScratch,
                        cuda.allocatedVramBytes(), cuda.activeAllocationCount(),
                        cuda.quantizedWeightCacheEntries(), cuda.quantizedWeightCacheBytes(),
                        cuda.allocationFailureCount(), cuda.cleanupFailureCount(),
                        freeDeviceBytes());
            } finally {
                blocker.close();
            }
        } finally {
            cuda.close();
            assertEquals(0L, cuda.allocatedVramBytes(), "VRAM not released on close");
            assertEquals(0L, cuda.activeAllocationCount(), "active allocation count not zero");
            assertEquals(0L, cuda.cleanupFailureCount(), "cleanup failures on close");
        }
    }

    // ---- Test B: failed Q8_0 repack releases raw buffer and leaves cache usable ----

    @Test
    void failedQ8RepackRollsBackRawAllocation() {
        CudaBackend cuda = newBackend();
        try {
            assumeCacheCapacity(cuda, 16L * ONE_MB);
            int smallRows = 1024, smallCols = 1024;
            QuantizedWeight cachedW = q8Weight(smallRows, smallCols, 3);
            float[] smallX = input(smallCols, 4);
            warmScratchClass(cuda, (long) smallCols * 4L);
            warmScratchClass(cuda, (long) smallRows * 4L);
            FloatTensor before = cuda.matmulQuantized(FloatTensor.of(smallX, 1, smallCols), cachedW);
            assertFinite(before.data(), "cached baseline");
            assertEquals(1, cuda.quantizedWeightCacheEntries(), "small weight should be cached");

            long cacheBytesBefore = cuda.quantizedWeightCacheBytes();
            int rows = 4096, cols = 2048;
            QuantizedWeight bigW = q8Weight(rows, cols, 5);
            float[] bigX = input(cols, 6);
            warmScratchClass(cuda, (long) cols * 4L);
            long rawSize = bigW.rawSizeBytes();
            long targetFree = (rawSize * 17L) / 10L; // raw fits, repack allocation must fail
            FreeBlocker blocker = new FreeBlocker(cuda);
            blocker.reserveTo(targetFree);
            try {
                long baseAllocated = cuda.allocatedVramBytes();
                long baseActive = cuda.activeAllocationCount();
                long failuresBefore = cuda.allocationFailureCount();
                assertThrows(IllegalStateException.class, () ->
                        cuda.matmulQuantized(FloatTensor.of(bigX, 1, cols), bigW),
                        "repack allocation failure must propagate");
                assertEquals(baseAllocated, cuda.allocatedVramBytes(),
                        "raw Q8 buffer leaked after repack failure");
                assertEquals(baseActive, cuda.activeAllocationCount(),
                        "active allocation count changed after repack failure");
                assertTrue(cuda.allocationFailureCount() > failuresBefore,
                        "allocation failure was not counted");
                assertEquals(1, cuda.quantizedWeightCacheEntries(),
                        "failed upload must not create a cache entry");
                assertEquals(cacheBytesBefore, cuda.quantizedWeightCacheBytes(),
                        "failed upload changed cache accounting");
                // Existing cache entry remains valid and usable while still under pressure.
                FloatTensor after = cuda.matmulQuantized(FloatTensor.of(smallX, 1, smallCols), cachedW);
                assertFinite(after.data(), "cached weight after failed repack");
                assertArrayEquals(before.data(), after.data(), 1e-6f,
                        "cached weight output changed after failed repack");
                assertEquals(0L, cuda.cleanupFailureCount());
                System.out.printf(Locale.ROOT,
                        "ALLOC_TEST B blocker=%d baseAllocated=%d endAllocated=%d baseActive=%d "
                                + "endActive=%d cacheEntries=%d cacheBytes=%d allocFailures=%d "
                                + "cleanupFailures=%d freeBytes=%d%n",
                        blocker.total, baseAllocated, cuda.allocatedVramBytes(), baseActive,
                        cuda.activeAllocationCount(), cuda.quantizedWeightCacheEntries(),
                        cuda.quantizedWeightCacheBytes(), cuda.allocationFailureCount(),
                        cuda.cleanupFailureCount(), freeDeviceBytes());
            } finally {
                blocker.close();
            }
        } finally {
            cuda.close();
            assertEquals(0L, cuda.allocatedVramBytes());
            assertEquals(0L, cuda.activeAllocationCount());
            assertEquals(0L, cuda.cleanupFailureCount());
        }
    }

    // ---- Test C: cache insertion failure releases new buffers and preserves old entries ----

    @Test
    @SuppressWarnings("unchecked")
    void cacheInsertionFailureRollsBackNewAllocation() throws Exception {
        CudaBackend cuda = newBackend();
        try {
            assumeCacheCapacity(cuda, 16L * ONE_MB);
            int rows = 1024, cols = 1024;
            QuantizedWeight existing = q8Weight(rows, cols, 7);
            float[] x = input(cols, 8);
            warmScratchClass(cuda, (long) cols * 4L);
            warmScratchClass(cuda, (long) rows * 4L);
            FloatTensor expectedTensor = cuda.matmulQuantized(FloatTensor.of(x, 1, cols), existing);
            float[] expected = expectedTensor.data().clone();
            assertFinite(expected, "expected baseline");
            assertEquals(1, cuda.quantizedWeightCacheEntries());
            long cacheBytes = cuda.quantizedWeightCacheBytes();

            // Inject a cache map whose put() throws, preserving the existing entry.
            Field cacheField = CudaBackend.class.getDeclaredField("quantWeightCache");
            cacheField.setAccessible(true);
            Map<Object, Object> original = (Map<Object, Object>) cacheField.get(cuda);
            LinkedHashMap<Object, Object> failing = new LinkedHashMap<>();
            for (Map.Entry<Object, Object> e : original.entrySet()) {
                failing.put(e.getKey(), e.getValue());
            }
            final boolean[] failPuts = {true};
            LinkedHashMap<Object, Object> throwingMap = new LinkedHashMap<Object, Object>() {
                @Override
                public Object put(Object key, Object value) {
                    if (failPuts[0]) {
                        throw new IllegalStateException("injected cache insertion failure");
                    }
                    return super.put(key, value);
                }
            };
            for (Map.Entry<Object, Object> e : failing.entrySet()) {
                // bypass overridden put for prepopulation
                failPuts[0] = false;
                throwingMap.put(e.getKey(), e.getValue());
                failPuts[0] = true;
            }
            cacheField.set(cuda, throwingMap);

            QuantizedWeight candidate = q8Weight(rows, cols, 9);
            long baseAllocated = cuda.allocatedVramBytes();
            long baseActive = cuda.activeAllocationCount();
            IllegalStateException error = assertThrows(IllegalStateException.class, () ->
                    cuda.matmulQuantized(FloatTensor.of(x, 1, cols), candidate),
                    "cache insertion failure must propagate");
            assertTrue(error.getMessage() != null
                            && error.getMessage().contains("injected cache insertion failure"),
                    "original insertion failure should be preserved: " + error);
            assertEquals(baseAllocated, cuda.allocatedVramBytes(),
                    "new buffers leaked after cache insertion failure");
            assertEquals(baseActive, cuda.activeAllocationCount(),
                    "active allocation count changed after cache insertion failure");
            assertEquals(1, cuda.quantizedWeightCacheEntries(),
                    "failed insertion changed cache entry count");
            assertEquals(cacheBytes, cuda.quantizedWeightCacheBytes(),
                    "failed insertion changed cache accounting");

            failPuts[0] = false;
            FloatTensor after = cuda.matmulQuantized(FloatTensor.of(x, 1, cols), existing);
            assertArrayEquals(expected, after.data(), 1e-6f,
                    "existing cache entry became invalid after failed insertion");
            assertEquals(0L, cuda.cleanupFailureCount());
            System.out.printf(Locale.ROOT,
                    "ALLOC_TEST C baseAllocated=%d endAllocated=%d baseActive=%d endActive=%d "
                            + "cacheEntries=%d cacheBytes=%d allocFailures=%d cleanupFailures=%d "
                            + "freeBytes=%d%n",
                    baseAllocated, cuda.allocatedVramBytes(), baseActive,
                    cuda.activeAllocationCount(), cuda.quantizedWeightCacheEntries(),
                    cuda.quantizedWeightCacheBytes(), cuda.allocationFailureCount(),
                    cuda.cleanupFailureCount(), freeDeviceBytes());
        } finally {
            cuda.close();
            assertEquals(0L, cuda.allocatedVramBytes());
            assertEquals(0L, cuda.activeAllocationCount());
            assertEquals(0L, cuda.cleanupFailureCount());
        }
    }

    // ---- Test D: cache eviction releases allocations and keeps outputs correct ----

    @Test
    void cacheEvictionReleasesDeviceAllocations() {
        CudaBackend cuda = newBackend();
        try {
            assumeCacheCapacity(cuda, 24L * ONE_MB);
            int rows = 2048, cols = 2048;
            QuantizedWeight w1 = q8Weight(rows, cols, 10);
            QuantizedWeight w2 = q8Weight(rows, cols, 10);
            QuantizedWeight w3 = q8Weight(rows, cols, 10);
            float[] x = input(cols, 11);
            warmScratchClass(cuda, (long) cols * 4L);
            warmScratchClass(cuda, (long) rows * 4L);
            float[] expected = cuda.matmulQuantized(FloatTensor.of(x, 1, cols), w2).data().clone();
            cuda.matmulQuantized(FloatTensor.of(x, 1, cols), w1);
            assertFinite(expected, "expected w2");
            assertEquals(2, cuda.quantizedWeightCacheEntries(), "two cached weights expected");
            long rawSize = w1.rawSizeBytes();
            assertEquals(2L * rawSize, cuda.quantizedWeightCacheBytes());

            long reserve = reserveBytes(cuda);
            long targetFree = reserve + rawSize / 2L;
            FreeBlocker blocker = new FreeBlocker(cuda);
            blocker.reserveTo(targetFree);
            try {
                long baseActive = cuda.activeAllocationCount();
                FloatTensor y3 = cuda.matmulQuantized(FloatTensor.of(x, 1, cols), w3);
                assertFinite(y3.data(), "w3 after eviction");
                assertArrayEquals(expected, y3.data(), 1e-5f, "w3 output mismatch");
                int entriesAfterW3 = cuda.quantizedWeightCacheEntries();
                assertTrue(entriesAfterW3 >= 1 && entriesAfterW3 <= 2,
                        "expected one or two cached entries after eviction, got " + entriesAfterW3);
                assertEquals(entriesAfterW3 * rawSize, cuda.quantizedWeightCacheBytes());
                assertEquals(blocker.total + entriesAfterW3 * rawSize,
                        cuda.allocatedVramBytes(),
                        "eviction did not release corresponding device allocation");
                assertTrue(cuda.activeAllocationCount() <= baseActive,
                        "active allocation count grew after eviction");

                // W1 was the LRU entry; re-uploading it must evict cleanly and compute correctly.
                FloatTensor y1 = cuda.matmulQuantized(FloatTensor.of(x, 1, cols), w1);
                assertFinite(y1.data(), "w1 after re-upload");
                assertArrayEquals(expected, y1.data(), 1e-5f, "w1 re-upload output mismatch");
                int entriesAfterW1 = cuda.quantizedWeightCacheEntries();
                assertTrue(entriesAfterW1 >= 1 && entriesAfterW1 <= 2,
                        "cache entry count after re-upload: " + entriesAfterW1);
                assertEquals(entriesAfterW1 * rawSize, cuda.quantizedWeightCacheBytes());
                assertEquals(blocker.total + entriesAfterW1 * rawSize,
                        cuda.allocatedVramBytes(),
                        "VRAM accounting changed after evicting and re-uploading");
                assertEquals(0L, cuda.cleanupFailureCount());
                System.out.printf(Locale.ROOT,
                        "ALLOC_TEST D blocker=%d rawWeightBytes=%d entriesAfterW3=%d entriesAfterW1=%d "
                                + "allocated=%d cacheBytes=%d cleanupFailures=%d freeBytes=%d%n",
                        blocker.total, rawSize, entriesAfterW3, entriesAfterW1,
                        cuda.allocatedVramBytes(), cuda.quantizedWeightCacheBytes(),
                        cuda.cleanupFailureCount(), freeDeviceBytes());
            } finally {
                blocker.close();
            }
        } finally {
            cuda.close();
            assertEquals(0L, cuda.allocatedVramBytes());
            assertEquals(0L, cuda.activeAllocationCount());
            assertEquals(0L, cuda.cleanupFailureCount());
        }
    }

    // ---- Test E: repeated OOM recovery leaves counters, cache and context usable ----

    @Test
    void repeatedOomRecoveryKeepsBackendUsable() {
        CudaBackend cuda = newBackend();
        try {
            assumeCacheCapacity(cuda, 12L * ONE_MB);
            FloatTensor x = FloatTensor.of(new float[]{1, 2, 3, 4, 5, 6, 7, 8}, 2, 4);
            float[] normW = {1, 1, 1, 1};
            float[] expectedNorm = cuda.rmsNorm(x, normW, 1e-5f).data().clone();
            assertFinite(expectedNorm, "rmsnorm baseline");
            int cols = 2048, rows = 4096;
            QuantizedWeight cachedSmall = q8Weight(1024, 1024, 12);
            float[] smallX = input(1024, 13);
            warmScratchClass(cuda, (long) cols * 4L);
            warmScratchClass(cuda, (long) rows * 4L);
            warmScratchClass(cuda, 4096L);
            float[] expectedCached = cuda.matmulQuantized(
                    FloatTensor.of(smallX, 1, 1024), cachedSmall).data().clone();
            assertFinite(expectedCached, "cached baseline");
            assertEquals(1, cuda.quantizedWeightCacheEntries());
            long cacheBytes = cuda.quantizedWeightCacheBytes();
            long baseAllocated = cuda.allocatedVramBytes();
            long baseActive = cuda.activeAllocationCount();

            QuantizedWeight big = q8Weight(rows, cols, 14);
            float[] bigX = input(cols, 15);
            long rawSize = big.rawSizeBytes();
            long failuresBefore = cuda.allocationFailureCount();

            for (int round = 0; round < 2; round++) {
                // 1. Allocation failure before kernel launch (impossible request).
                long f0 = freeDeviceBytes();
                IllegalStateException huge = assertThrows(IllegalStateException.class, () ->
                        cuda.allocateDevice(f0 + (4L << 30)));
                assertTrue(huge.getMessage().contains("allocation failed"), huge.toString());
                assertEquals(baseAllocated, cuda.allocatedVramBytes(), "huge allocation altered accounting");
                assertEquals(baseActive, cuda.activeAllocationCount(), "huge allocation changed active count");
                assertRmsNormMatches(cuda, x, normW, expectedNorm);

                // 2. Allocation failure during quantized upload (raw allocation fails;
                // cache eviction is allowed as a recovery attempt, but accounting must stay exact).
                long targetUploadFail = rawSize / 2L;
                FreeBlocker blocker = new FreeBlocker(cuda);
                blocker.reserveTo(targetUploadFail);
                try {
                    long before = cuda.allocatedVramBytes();
                    long activeBefore = cuda.activeAllocationCount();
                    assertThrows(IllegalStateException.class, () ->
                            cuda.matmulQuantized(FloatTensor.of(bigX, 1, cols), big));
                    int entries = cuda.quantizedWeightCacheEntries();
                    assertTrue(entries == 0 || entries == 1, "unexpected cache entry count " + entries);
                    long expectedCacheBytes = entries == 0 ? 0L : cacheBytes;
                    assertEquals(expectedCacheBytes, cuda.quantizedWeightCacheBytes(),
                            "cache accounting inconsistent after upload OOM");
                    long expectedAllocated = before - (entries == 1 ? 0L : cacheBytes);
                    assertEquals(expectedAllocated, cuda.allocatedVramBytes(),
                            "upload failure leaked device memory");
                    long expectedActive = activeBefore - (entries == 1 ? 0L : 1L);
                    assertEquals(expectedActive, cuda.activeAllocationCount(),
                            "upload failure leaked an active allocation");
                } finally {
                    blocker.close();
                }
                // Restore the cached entry if OOM recovery evicted it, and verify output identity.
                FloatTensor cachedOut = cuda.matmulQuantized(FloatTensor.of(smallX, 1, 1024), cachedSmall);
                assertArrayEquals(expectedCached, cachedOut.data(), 1e-6f,
                        "cached weight corrupted after upload OOM");
                assertEquals(1, cuda.quantizedWeightCacheEntries(), "cached weight not restored");
                assertEquals(cacheBytes, cuda.quantizedWeightCacheBytes());
                assertEquals(baseAllocated, cuda.allocatedVramBytes());
                assertRmsNormMatches(cuda, x, normW, expectedNorm);

                // 3. Allocation failure during repack (raw allocation succeeds).
                long targetRepackFail = (rawSize * 17L) / 10L;
                FreeBlocker blocker2 = new FreeBlocker(cuda);
                blocker2.reserveTo(targetRepackFail);
                try {
                    long before = cuda.allocatedVramBytes();
                    long activeBefore = cuda.activeAllocationCount();
                    assertThrows(IllegalStateException.class, () ->
                            cuda.matmulQuantized(FloatTensor.of(bigX, 1, cols), big));
                    assertEquals(before, cuda.allocatedVramBytes(), "repack failure leaked memory");
                    assertEquals(activeBefore, cuda.activeAllocationCount(), "repack failure changed active count");
                    assertEquals(1, cuda.quantizedWeightCacheEntries(), "repack failure changed cache entries");
                    assertEquals(cacheBytes, cuda.quantizedWeightCacheBytes());
                } finally {
                    blocker2.close();
                }
                assertRmsNormMatches(cuda, x, normW, expectedNorm);
            }
            assertTrue(cuda.allocationFailureCount() > failuresBefore, "OOM failures not counted");

            // 4. Kernel launch failure must propagate and leave the context usable.
            assertThrows(IllegalStateException.class, () ->
                    cuda.launchRaw(cuda.fnRmsnorm(), new long[40], new int[0], 1, 1, 1, 1, 0));
            assertRmsNormMatches(cuda, x, normW, expectedNorm);
            assertEquals(1, cuda.quantizedWeightCacheEntries(), "cache entries changed after failures");
            assertEquals(cacheBytes, cuda.quantizedWeightCacheBytes(), "cache bytes changed after failures");
            assertEquals(baseAllocated, cuda.allocatedVramBytes());
            assertEquals(baseActive, cuda.activeAllocationCount());
            assertEquals(0L, cuda.cleanupFailureCount(), "cleanup failures recorded during OOM recovery");
            System.out.printf(Locale.ROOT,
                    "ALLOC_TEST E rounds=2 baseAllocated=%d endAllocated=%d baseActive=%d "
                            + "endActive=%d cacheEntries=%d cacheBytes=%d allocFailures=%d "
                            + "cleanupFailures=%d freeBytes=%d%n",
                    baseAllocated, cuda.allocatedVramBytes(), baseActive,
                    cuda.activeAllocationCount(), cuda.quantizedWeightCacheEntries(),
                    cuda.quantizedWeightCacheBytes(), cuda.allocationFailureCount(),
                    cuda.cleanupFailureCount(), freeDeviceBytes());
        } finally {
            cuda.close();
            assertEquals(0L, cuda.allocatedVramBytes());
            assertEquals(0L, cuda.activeAllocationCount());
            assertEquals(0L, cuda.cleanupFailureCount());
        }
    }

    private static void assertRmsNormMatches(CudaBackend cuda, FloatTensor x, float[] w, float[] expected) {
        FloatTensor got = cuda.rmsNorm(x, w, 1e-5f);
        assertArrayEquals(expected, got.data(), 1e-5f, "RMSNorm output mismatch after failure");
    }

    // ---- Test F: concurrent inference, allocation and cache eviction ----

    @Test
    void concurrentAllocationAndEvictionHaveNoRaces() throws Exception {
        CudaBackend cuda = newBackend();
        ai.enr.compute.cpu.CpuBackend cpu = new ai.enr.compute.cpu.CpuBackend(1);
        try {
            int rows = 2048, cols = 1024;
            QuantizedWeight[] weights = new QuantizedWeight[8];
            for (int i = 0; i < weights.length; i++) {
                weights[i] = q8Weight(rows, cols, 20 + i);
            }
            float[] x = input(cols, 30);
            float[][] expected = new float[weights.length][];
            for (int i = 0; i < weights.length; i++) {
                expected[i] = cpu.matmulQuantized(FloatTensor.of(x, 1, cols), weights[i]).data().clone();
                assertFinite(expected[i], "expected weight " + i);
            }
            warmScratchClass(cuda, (long) cols * 4L);
            warmScratchClass(cuda, (long) rows * 4L);
            warmScratchClass(cuda, 4096L);
            assumeCacheCapacity(cuda, 8L * ONE_MB);
            // Shrink the cache budget so concurrent uploads force eviction churn.
            long reserve = reserveBytes(cuda);
            long targetFree = reserve + 4L * ONE_MB;
            FreeBlocker blocker = new FreeBlocker(cuda);
            blocker.reserveTo(targetFree);
            long blockerReq = blocker.total;
            try {
                int threads = 3;
                ExecutorService pool = Executors.newFixedThreadPool(threads);
                CountDownLatch go = new CountDownLatch(1);
                AtomicInteger failures = new AtomicInteger();
                List<Future<?>> futures = new ArrayList<>();
                for (int t = 0; t < threads; t++) {
                    final int tid = t;
                    futures.add(pool.submit((Callable<Void>) () -> {
                        go.await();
                        try {
                            for (int i = 0; i < 40; i++) {
                                int wi = (tid + i) % weights.length;
                                FloatTensor y = cuda.matmulQuantized(
                                        FloatTensor.of(x, 1, cols), weights[wi]);
                                float[] got = y.data();
                                if (got.length != expected[wi].length) {
                                    failures.incrementAndGet();
                                    continue;
                                }
                                for (int k = 0; k < got.length; k++) {
                                    if (!Float.isFinite(got[k])
                                            || Math.abs(got[k] - expected[wi][k]) > 1e-3f) {
                                        failures.incrementAndGet();
                                        break;
                                    }
                                }
                                long p = cuda.uploadRawFloats(new float[1024]);
                                cuda.freeDevicePtr(p, 4096L);
                            }
                        } catch (Throwable e) {
                            failures.incrementAndGet();
                            System.err.println("CONCURRENT_ALLOCATION_FAILURE tid=" + tid + " " + e);
                        }
                        return null;
                    }));
                }
                go.countDown();
                for (Future<?> f : futures) {
                    f.get(120, TimeUnit.SECONDS);
                }
                pool.shutdownNow();
                assertEquals(0, failures.get(), "concurrent allocation/eviction failures");
                assertTrue(cuda.allocatedVramBytes() >= blockerReq,
                        "allocated bytes below blocker baseline");
                assertTrue(cuda.quantizedWeightCacheEntries() <= weights.length,
                        "cache entry count exceeded bounds");
                assertEquals(0L, cuda.cleanupFailureCount(),
                        "cleanup failures during concurrent allocation");
                System.out.printf(Locale.ROOT,
                        "ALLOC_TEST F blocker=%d requests=%d failures=%d allocated=%d active=%d "
                                + "cacheEntries=%d cacheBytes=%d cleanupFailures=%d freeBytes=%d%n",
                        blockerReq, threads * 40, failures.get(), cuda.allocatedVramBytes(),
                        cuda.activeAllocationCount(), cuda.quantizedWeightCacheEntries(),
                        cuda.quantizedWeightCacheBytes(), cuda.cleanupFailureCount(),
                        freeDeviceBytes());
                // Post-stress sanity: every weight still computes correctly.
                for (int i = 0; i < weights.length; i++) {
                    FloatTensor y = cuda.matmulQuantized(FloatTensor.of(x, 1, cols), weights[i]);
                    assertArrayEquals(expected[i], y.data(), 1e-3f,
                            "post-concurrency output mismatch for weight " + i);
                }
            } finally {
                blocker.close();
            }
        } finally {
            cpu.close();
            cuda.close();
            assertEquals(0L, cuda.allocatedVramBytes());
            assertEquals(0L, cuda.activeAllocationCount());
            assertEquals(0L, cuda.cleanupFailureCount());
        }
    }

    // ---- Test G: model load/infer/unload/reload exact reclamation ----

    @Test
    @EnabledIfSystemProperty(named = "enr.lifecycle.model.path", matches = ".+")
    void modelLoadUnloadReloadReclaimsAllDeviceMemory() throws Exception {
        Path path = Path.of(System.getProperty("enr.lifecycle.model.path"));
        Assumptions.assumeTrue(Files.exists(path), "model not present: " + path);
        long modelBytes = Files.size(path);
        CudaBackend probe = newBackend();
        try {
            Assumptions.assumeTrue(freeDeviceBytes() > modelBytes + (512L << 20),
                    "insufficient free VRAM for model lifecycle test");
        } finally {
            probe.close();
        }
        RuntimeConfig runtimeConfig = RuntimeConfig.builder()
                .preferredBackend("cuda")
                .defaultMaxTokens(2)
                .requestTimeoutSeconds(300)
                .build();
        EnrRuntime runtime = new EnrRuntime(runtimeConfig);
        try {
            for (int cycle = 0; cycle < 3; cycle++) {
                ModelInstance instance = runtime.loadModel(path, "alloc-lifecycle-" + cycle, "cuda");
                var opts = new EnrRuntime.InferenceOptions(2,
                        ai.enr.inference.sample.SamplingConfig.defaults(), Set.of(), null, 300);
                var result = runtime.infer(instance.id(), "The capital of France is", opts, null);
                assertFalse(result.failed(), "inference failed cycle " + cycle + ": " + result.error());
                CudaBackend backend = (CudaBackend) instance.backend();
                assertTrue(backend.allocatedVramBytes() >= 0);
                runtime.unloadModel(instance.id(), true);
                assertTrue(backend.isClosed(), "backend not closed cycle " + cycle);
                assertEquals(0L, backend.allocatedVramBytes(),
                        "VRAM not reclaimed after unload cycle " + cycle);
                assertEquals(0L, backend.activeAllocationCount(),
                        "active allocations remain after unload cycle " + cycle);
                assertEquals(0L, backend.cleanupFailureCount(),
                        "cleanup failures on unload cycle " + cycle);
                System.out.printf(Locale.ROOT,
                        "ALLOC_TEST G cycle=%d modelBytes=%d allocated=%d active=%d "
                                + "cleanupFailures=%d closed=true%n",
                        cycle, Files.size(path), backend.allocatedVramBytes(),
                        backend.activeAllocationCount(), backend.cleanupFailureCount());
            }
        } finally {
            runtime.shutdown();
        }
    }

    // ---- Test H: SM120 real-model regression and output identity ----

    @Test
    @EnabledIfSystemProperty(named = "enr.sm120.model.path", matches = ".+")
    @SuppressWarnings("unchecked")
    void sm120RealModelExecutionSelectionAndLeakRegression() throws Exception {
        Path path = Path.of(System.getProperty("enr.sm120.model.path"));
        Assumptions.assumeTrue(Files.exists(path), "model not present: " + path);
        long modelBytes = Files.size(path);
        CudaBackend probe = newBackend();
        try {
            long free = freeDeviceBytes();
            Assumptions.assumeTrue(free > modelBytes + (2L << 30),
                    "insufficient free VRAM for SM120 real-model regression: free="
                            + free + " model=" + modelBytes);
        } finally {
            probe.close();
        }
        String previous = System.getProperty("enr.gpu.sm120.enabled");
        try {
            List<Integer> genericTokens = runSm120Model(path, false, false);
            List<Integer> specializedTokens = runSm120Model(path, true, true);
            assertEquals(genericTokens, specializedTokens,
                    "SM120 specialized tokens differ from generic tokens");
        } finally {
            if (previous == null) {
                System.clearProperty("enr.gpu.sm120.enabled");
            } else {
                System.setProperty("enr.gpu.sm120.enabled", previous);
            }
        }
    }

    private static List<Integer> runSm120Model(Path path, boolean sm120, boolean verifySm120)
            throws Exception {
        System.setProperty("enr.gpu.sm120.enabled", Boolean.toString(sm120));
        LoadedModel model = ModelSources.open(path);
        Architecture arch = model.architecture();
        TransformerConfig config = TransformerConfig.from(arch);
        EvoBpeTokenizer tok = new EvoBpeTokenizer(
                model.tokenizer().tokenToId(), model.tokenizer().bosTokenId(),
                model.tokenizer().eosTokenId(), model.tokenizer().unkTokenId(),
                model.tokenizer().padTokenId(), model.tokenizer().merges(),
                model.tokenizer().tokenTypes(), model.tokenizer().preTokenizer(),
                model.tokenizer().addSpacePrefix());
        int[] prompt = tok.encodeToArray("The capital of France is");
        if (prompt.length == 0) {
            prompt = new int[]{1};
        }
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        ModelInstance instance = null;
        try {
            instance = new ModelInstance("sm120-reg-" + sm120, path, model, cuda);
            // Hybrid executors initialize CUDA modules lazily on first execution,
            // unlike the fused dense path which initializes in ModelInstance.
            cuda.ensureFusedReady();
            assertEquals(sm120, cuda.sm120ModuleAvailable(),
                    "SM120 module availability mismatch");
            var decodeSelection = cuda.planQuantMatvec(GgufQuant.GGML_TYPE_Q8_0,
                    arch.dModel(), arch.dModel());
            if (sm120) {
                assertEquals("sm120.gemv_q8_0_split_exact", decodeSelection.kernelId(),
                        "SM120 decode kernel not selected");
                assertEquals("sm120.gemv_q8_0_batch_exact_split",
                        cuda.planQuantMatmul(GgufQuant.GGML_TYPE_Q8_0, arch.dModel(),
                                arch.dModel(), 8).kernelId(),
                        "SM120 batch kernel not selected for eligible seq=8");
                assertEquals("generic.gemv_q8_0_split_exact",
                        cuda.planQuantMatvec(GgufQuant.GGML_TYPE_Q8_0, 512, 512).kernelId(),
                        "SM120 eligibility threshold changed");
            } else {
                assertEquals("generic.gemv_q8_0_split_exact", decodeSelection.kernelId(),
                        "generic decode kernel not selected when SM120 disabled");
            }
            Transformer t = instance.transformer();
            KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(),
                    config.headDim(), Math.max(256, prompt.length + 32));
            cuda.beginKernelProfile();
            float[] logits = t.forward(prompt, kv);
            List<Integer> tokens = new ArrayList<>();
            int next = argmax(logits);
            tokens.add(next);
            for (int i = 0; i < 3; i++) {
                logits = t.forward(new int[]{next}, kv);
                next = argmax(logits);
                tokens.add(next);
            }
            Map<String, double[]> profile = cuda.endKernelProfile();
            if (verifySm120) {
                assertTrue(profile.containsKey("sm120_gemv_q8_0_split_exact"),
                        "SM120 decode kernel did not execute: " + profile.keySet());
            } else {
                assertFalse(profile.keySet().stream().anyMatch(k -> k.startsWith("sm120_")),
                        "SM120 kernel executed while disabled: " + profile.keySet());
                assertTrue(profile.containsKey("gemv_q8_0_split_exact"),
                        "generic decode kernel did not execute: " + profile.keySet());
            }
            t.releaseSession(kv);
            t.releaseAllSessions();
            long steady = cuda.allocatedVramBytes();
            // Repeated sessions must not grow device allocations.
            for (int i = 0; i < 3; i++) {
                KVCache repeat = new KVCache(config.numBlocks(), config.numKvHeads(),
                        config.headDim(), Math.max(256, prompt.length + 8));
                t.forward(prompt, repeat);
                t.releaseSession(repeat);
            }
            t.releaseAllSessions();
            assertEquals(steady, cuda.allocatedVramBytes(), "per-request allocation leak");
            instance.close();
            instance = null;
            assertEquals(0L, cuda.allocatedVramBytes(), "VRAM not reclaimed after model close");
            assertEquals(0L, cuda.activeAllocationCount(), "active allocations remain after close");
            assertEquals(0L, cuda.cleanupFailureCount(), "cleanup failures after model close");
            System.out.printf(Locale.ROOT,
                    "ALLOC_TEST H sm120=%s moduleAvailable=%s tokens=%s steadyVram=%d closed=true%n",
                    sm120, cuda.sm120ModuleAvailable(), tokens, steady);
            return tokens;
        } finally {
            if (instance != null) {
                try { instance.close(); } catch (RuntimeException ignored) {}
            }
            cuda.close();
            try { model.releaseHostCaches(); } catch (RuntimeException ignored) {}
        }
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
