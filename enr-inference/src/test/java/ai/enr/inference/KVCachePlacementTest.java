package ai.enr.inference;

import ai.enr.compute.DeviceKvBackend;
import ai.enr.loader.plan.ModelMemoryPlanner.KvPlacement;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Verifies that KV placement configuration changes actual storage and
 * execution: device buffers are allocated, only newly appended tokens are
 * uploaded, attention executes against the device buffers, hybrid placement
 * splits layers, growth copies on device, failures roll back, and clear
 * releases all buffers.
 */
class KVCachePlacementTest {

    private static final int HEADS = 2;
    private static final int HEAD_DIM = 4;

    private static final class FakeBuffer implements DeviceKvBackend.DeviceKvBuffer {
        final long ptr;
        final float[] data;
        volatile boolean freed;

        FakeBuffer(long ptr, int elements) {
            this.ptr = ptr;
            this.data = new float[elements];
        }

        @Override public long devicePointer() { return ptr; }
        @Override public long bytes() { return (long) data.length * 4L; }
        @Override public int elementCapacity() { return data.length; }
        @Override public boolean isFreed() { return freed; }
    }

    private static final class FakeBackend implements DeviceKvBackend {
        boolean available = true;
        boolean supportsIndexed;
        int allocationCalls;
        int allocationAttempts;
        int failAtAllocationAttempt = -1;
        int freeCalls;
        int uploadCalls;
        long uploadedElements;
        int maxUploadElements;
        int copyCalls;
        int copyElements;
        int uploadAttempts;
        int failUploadOnCall = -1;
        int copyAttempts;
        int failCopyOnCall = -1;
        int attentionCalls;
        long lastKeyPtr;
        long lastValuePtr;
        Object[] lastIndices;
        final List<FakeBuffer> active = new ArrayList<>();
        long nextPtr = 1000;

        @Override public boolean deviceKvAvailable() { return available; }

        @Override
        public DeviceKvBuffer allocateDeviceKv(long bytes) {
            allocationAttempts++;
            if (failAtAllocationAttempt > 0 && allocationAttempts == failAtAllocationAttempt) {
                throw new IllegalStateException("injected device KV allocation failure");
            }
            int elements = (int) ((bytes + 3L) / 4L);
            FakeBuffer b = new FakeBuffer(nextPtr, elements);
            nextPtr += Math.max(64L, bytes);
            active.add(b);
            allocationCalls++;
            return b;
        }

        @Override
        public void uploadDeviceKv(DeviceKvBuffer target, int elementOffset,
                                   float[] source, int sourceOffset, int count) {
            uploadAttempts++;
            if (failUploadOnCall > 0 && uploadAttempts == failUploadOnCall) {
                throw new IllegalStateException("injected device KV upload failure");
            }
            FakeBuffer b = (FakeBuffer) target;
            assertFalse(b.freed, "upload into freed buffer");
            assertTrue(elementOffset + count <= b.data.length);
            System.arraycopy(source, sourceOffset, b.data, elementOffset, count);
            uploadCalls++;
            uploadedElements += count;
            maxUploadElements = Math.max(maxUploadElements, count);
        }

        @Override
        public void copyDeviceKv(DeviceKvBuffer source, int sourceElementOffset,
                                 DeviceKvBuffer target, int targetElementOffset, int count) {
            copyAttempts++;
            if (failCopyOnCall > 0 && copyAttempts == failCopyOnCall) {
                throw new IllegalStateException("injected device KV copy failure");
            }
            FakeBuffer s = (FakeBuffer) source;
            FakeBuffer d = (FakeBuffer) target;
            assertFalse(s.freed, "copy from freed buffer");
            assertFalse(d.freed, "copy into freed buffer");
            System.arraycopy(s.data, sourceElementOffset, d.data, targetElementOffset, count);
            copyCalls++;
            copyElements += count;
        }

        @Override
        public void freeDeviceKv(DeviceKvBuffer buffer) {
            FakeBuffer b = (FakeBuffer) buffer;
            if (b.freed) {
                return;
            }
            b.freed = true;
            active.remove(b);
            freeCalls++;
        }

        @Override
        public float[] attentionDeviceKv(DeviceKvBuffer keys, DeviceKvBuffer values, float[] q,
                                         int seq, int heads, int kvHeads, int headDim,
                                         int kvLen, int pos0, float scale) {
            FakeBuffer k = (FakeBuffer) keys;
            FakeBuffer v = (FakeBuffer) values;
            assertFalse(k.freed, "attention with freed key buffer");
            assertFalse(v.freed, "attention with freed value buffer");
            assertTrue((long) kvLen * kvHeads * headDim <= k.elementCapacity(),
                    "device key buffer too small for kvLen");
            assertTrue((long) kvLen * kvHeads * headDim <= v.elementCapacity(),
                    "device value buffer too small for kvLen");
            attentionCalls++;
            lastKeyPtr = k.ptr;
            lastValuePtr = v.ptr;
            return new float[seq * heads * headDim];
        }

        @Override
        public float[] attentionDeviceKvIndexed(DeviceKvBuffer keys, DeviceKvBuffer values,
                                                int[] indices, float[] q, int seq, int heads,
                                                int kvHeads, int headDim, int kvLen, int pos0,
                                                float scale) {
            if (!supportsIndexed) {
                return DeviceKvBackend.super.attentionDeviceKvIndexed(keys, values, indices, q,
                        seq, heads, kvHeads, headDim, kvLen, pos0, scale);
            }
            attentionCalls++;
            lastIndices = new Object[]{indices != null ? indices.clone() : null, kvLen, pos0};
            return new float[seq * heads * headDim];
        }

        @Override public boolean supportsIndexedDeviceKv() { return supportsIndexed; }
    }

    private static float[] range(int count, float base) {
        float[] a = new float[count];
        for (int i = 0; i < count; i++) {
            a[i] = base + i;
        }
        return a;
    }

    @Test
    void devicePlacementUsesDeviceStorageAndUploadsOnlyNewTokens() {
        FakeBackend backend = new FakeBackend();
        KVCache kv = new KVCache(1, HEADS, HEAD_DIM, HEAD_DIM, 100, 4, 2.0f,
                KvPlacement.GPU_RESIDENT, 0, backend);

        int elements = HEADS * HEAD_DIM;
        kv.append(0, range(2 * elements, 1.0f), range(2 * elements, 101.0f), 2);
        assertEquals(4, kv.capacity());
        assertEquals(2, kv.size());
        assertTrue(kv.isDeviceLayer(0));
        assertEquals(KvPlacement.GPU_RESIDENT, kv.effectivePlacement());
        assertEquals(0, kv.hostAllocatedBytes());
        assertEquals(2L * 4 * elements * 4L, kv.gpuAllocatedBytes());
        assertEquals(kv.gpuAllocatedBytes(), kv.allocatedBytes());
        assertThrows(IllegalStateException.class, () -> kv.keyCache(0),
                "device KV must not expose a host mirror");
        assertThrows(IllegalStateException.class, () -> kv.valueCache(0));

        // Second append forces capacity 4 -> 8; only the 3 new tokens are uploaded,
        // while growth copies the existing capacity on device.
        kv.append(0, range(3 * elements, 500.0f), range(3 * elements, 700.0f), 3);
        assertEquals(8, kv.capacity());
        assertEquals(5, kv.size());
        assertEquals(4, backend.uploadCalls, "one key and one value upload per token batch");
        assertEquals(2L * (2 + 3) * elements, backend.uploadedElements);
        assertEquals(3 * elements, backend.maxUploadElements,
                "upload must cover only newly appended tokens, never the full cache");
        assertEquals(2, backend.copyCalls, "key and value copied on device growth");
        assertEquals(2L * 4 * elements, backend.copyElements);
        assertEquals(2, backend.active.size(), "old buffers freed after growth commit");
        assertEquals(2, backend.freeCalls);
        assertEquals(2L * 8 * elements * 4L, kv.gpuAllocatedBytes());

        float[] q = new float[HEADS * HEAD_DIM];
        var out = kv.attentionDevice(0, q, 1, HEADS, HEADS, HEAD_DIM, 5, 4, 0.5f);
        assertEquals(HEADS * HEAD_DIM, out.length);
        assertEquals(1, backend.attentionCalls);
        assertTrue(backend.active.get(0).ptr == backend.lastKeyPtr
                || backend.active.get(1).ptr == backend.lastKeyPtr);
        assertTrue(backend.active.get(0).ptr == backend.lastValuePtr
                || backend.active.get(1).ptr == backend.lastValuePtr);

        String metrics = kv.metrics().toString();
        assertTrue(metrics.contains("GPU_RESIDENT"));
        assertTrue(metrics.contains("allocated_bytes"));
        kv.clear();
        assertTrue(backend.active.isEmpty(), "clear must release every device KV buffer");
        assertEquals(0, kv.allocatedBytes());
        assertEquals(0, kv.deviceLayerCount());
    }

    @Test
    void hostPlacementDoesNotAllocateDeviceStorage() {
        FakeBackend backend = new FakeBackend();
        KVCache kv = KVCache.withHeadDimsPlaced(1, HEADS, HEAD_DIM, HEAD_DIM, 64,
                KvPlacement.HOST_RESIDENT, 0, backend);
        int elements = HEADS * HEAD_DIM;
        kv.append(0, range(elements, 1), range(elements, 2), 1);
        assertEquals(0, backend.allocationCalls);
        assertFalse(kv.isDeviceLayer(0));
        assertEquals(KvPlacement.HOST_RESIDENT, kv.effectivePlacement());
        assertNotNull(kv.keyCache(0));
        assertEquals(0, kv.gpuAllocatedBytes());
        assertTrue(kv.hostAllocatedBytes() > 0);
        assertThrows(IllegalStateException.class,
                () -> kv.attentionDevice(0, new float[elements], 1, HEADS, HEADS, HEAD_DIM, 1, 0, 0.5f));
    }

    @Test
    void gpuPlacementWithoutAvailableBackendFailsExplicitly() {
        assertThrows(IllegalStateException.class, () -> KVCache.withHeadDimsPlaced(
                1, HEADS, HEAD_DIM, HEAD_DIM, 64, KvPlacement.GPU_RESIDENT, 0, null));
        FakeBackend unavailable = new FakeBackend();
        unavailable.available = false;
        assertThrows(IllegalStateException.class, () -> KVCache.withHeadDimsPlaced(
                1, HEADS, HEAD_DIM, HEAD_DIM, 64, KvPlacement.GPU_RESIDENT, 0, unavailable));
        assertThrows(IllegalStateException.class, () -> KVCache.withHeadDimsPlaced(
                2, HEADS, HEAD_DIM, HEAD_DIM, 64, KvPlacement.HYBRID, 1, unavailable));
        // HYBRID with zero GPU layers is host-only and requires no device backend.
        KVCache host = KVCache.withHeadDimsPlaced(2, HEADS, HEAD_DIM, HEAD_DIM, 64,
                KvPlacement.HYBRID, 0, null);
        assertNotNull(host);
    }

    @Test
    void hybridPlacementSplitsLayersAndPreservesPerLayerStorage() {
        FakeBackend backend = new FakeBackend();
        int layers = 4;
        KVCache kv = new KVCache(layers, HEADS, HEAD_DIM, HEAD_DIM, 16, 4, 2.0f,
                KvPlacement.HYBRID, 2, backend);
        int elements = HEADS * HEAD_DIM;
        float[][] firstKeys = new float[layers][];
        for (int token = 0; token < 2; token++) {
            for (int layer = 0; layer < layers; layer++) {
                float[] k = range(elements, token * 1000f + layer * 100f);
                float[] v = range(elements, token * 1000f + layer * 100f + 50f);
                kv.append(layer, k, v, 1);
                if (token == 0) {
                    firstKeys[layer] = k;
                }
            }
        }
        assertEquals(2, kv.size());
        assertEquals(2, kv.deviceLayerCount());
        assertEquals(2, kv.hostLayerCount());
        assertEquals(KvPlacement.HYBRID, kv.effectivePlacement());
        assertTrue(kv.isDeviceLayer(0));
        assertTrue(kv.isDeviceLayer(1));
        assertFalse(kv.isDeviceLayer(2));
        assertFalse(kv.isDeviceLayer(3));
        assertThrows(IllegalStateException.class, () -> kv.keyCache(0));
        assertNotNull(kv.keyCache(2));
        assertEquals(firstKeys[2][0], kv.keyCache(2)[0], 0f);
        assertEquals(4, backend.active.size(), "two device layers x key+value");
        assertTrue(kv.gpuAllocatedBytes() > 0);
        assertTrue(kv.hostAllocatedBytes() > 0);
        assertEquals(kv.gpuAllocatedBytes() + kv.hostAllocatedBytes(), kv.allocatedBytes());

        float[] q = new float[elements];
        kv.attentionDevice(1, q, 1, HEADS, HEADS, HEAD_DIM, 2, 1, 0.5f);
        assertEquals(1, backend.attentionCalls);
        assertThrows(IllegalStateException.class,
                () -> kv.attentionDevice(2, q, 1, HEADS, HEADS, HEAD_DIM, 2, 1, 0.5f));

        kv.clear();
        assertTrue(backend.active.isEmpty());
        assertEquals(0, kv.hostLayerCount());
        assertEquals(0, kv.deviceLayerCount());
    }

    @Test
    void deviceGrowthFailureRollsBackWithoutLeakingOrLosingData() {
        FakeBackend backend = new FakeBackend();
        KVCache kv = new KVCache(1, HEADS, HEAD_DIM, HEAD_DIM, 100, 4, 2.0f,
                KvPlacement.GPU_RESIDENT, 0, backend);
        int elements = HEADS * HEAD_DIM;
        kv.append(0, range(2 * elements, 10f), range(2 * elements, 20f), 2);
        assertEquals(4, kv.capacity());
        assertEquals(2, backend.active.size());
        int freedBefore = backend.freeCalls;
        // Next grow allocates key then value; fail the second allocation.
        backend.failAtAllocationAttempt = backend.allocationAttempts + 2;
        assertThrows(IllegalStateException.class,
                () -> kv.append(0, range(3 * elements, 30f), range(3 * elements, 40f), 3));
        assertEquals(4, kv.capacity(), "failed growth must keep the previous capacity");
        assertEquals(2, kv.size(), "failed growth must not advance sequence length");
        assertEquals(2, backend.active.size(), "rolled-back growth must not leak buffers");
        assertEquals(freedBefore + 1, backend.freeCalls, "partially allocated new buffer freed");
        assertTrue(kv.isDeviceLayer(0));
        // Existing buffers still hold the original two tokens and can be attended.
        assertEquals(1, kv.attentionDevice(0, new float[elements], 1, HEADS, HEADS,
                HEAD_DIM, 2, 1, 0.5f).length / (HEADS * HEAD_DIM));
        // A subsequent normal append succeeds with the preserved state.
        kv.append(0, range(elements, 50f), range(elements, 60f), 1);
        assertEquals(3, kv.size());
        assertEquals(4, kv.capacity());
        kv.clear();
        assertTrue(backend.active.isEmpty());
    }

    @Test
    void initialDeviceAllocationFailureIsExplicitAndRetryable() {
        FakeBackend backend = new FakeBackend();
        KVCache kv = new KVCache(1, HEADS, HEAD_DIM, HEAD_DIM, 100, 4, 2.0f,
                KvPlacement.GPU_RESIDENT, 0, backend);
        int elements = HEADS * HEAD_DIM;
        backend.failAtAllocationAttempt = 1;
        IllegalStateException err = assertThrows(IllegalStateException.class,
                () -> kv.append(0, range(elements, 1), range(elements, 2), 1));
        assertTrue(err.getMessage().contains("Device KV allocation failed"), err.getMessage());
        assertTrue(backend.active.isEmpty(), "failed allocation must leave no device buffer");
        assertFalse(kv.isDeviceLayer(0));
        assertEquals(0, kv.size());
        assertEquals(0, kv.allocatedBytes());

        // The same cache can be retried once the device allocation succeeds.
        kv.append(0, range(elements, 1), range(elements, 2), 1);
        assertEquals(1, kv.size());
        assertTrue(kv.isDeviceLayer(0));
        assertEquals(2, backend.active.size());
        assertEquals(elements, kv.attentionDevice(0, new float[elements], 1, HEADS, HEADS,
                HEAD_DIM, 1, 0, 0.5f).length);
        kv.clear();
        assertTrue(backend.active.isEmpty());
    }

    @Test
    void deviceUploadFailureLeavesSequenceConsistentAndNoLeakedBuffers() {
        FakeBackend backend = new FakeBackend();
        KVCache kv = new KVCache(1, HEADS, HEAD_DIM, HEAD_DIM, 100, 4, 2.0f,
                KvPlacement.GPU_RESIDENT, 0, backend);
        int elements = HEADS * HEAD_DIM;
        kv.append(0, range(elements, 1), range(elements, 2), 1);
        int activeBefore = backend.active.size();
        // Next append uploads key then value; fail the second (value) upload.
        backend.failUploadOnCall = backend.uploadAttempts + 2;
        assertThrows(IllegalStateException.class,
                () -> kv.append(0, range(elements, 10), range(elements, 20), 1));
        assertEquals(1, kv.size(), "failed upload must not advance sequence length");
        assertEquals(activeBefore, backend.active.size(), "no extra device buffer allocated");
        // Existing tokens remain attendable and a later append succeeds.
        assertEquals(elements, kv.attentionDevice(0, new float[elements], 1, HEADS, HEADS,
                HEAD_DIM, 1, 0, 0.5f).length);
        backend.failUploadOnCall = -1;
        kv.append(0, range(elements, 30), range(elements, 40), 1);
        assertEquals(2, kv.size());
        kv.clear();
        assertTrue(backend.active.isEmpty());
    }

    @Test
    void deviceCopyFailureDuringGrowthRollsBackAndPreservesState() {
        FakeBackend backend = new FakeBackend();
        KVCache kv = new KVCache(1, HEADS, HEAD_DIM, HEAD_DIM, 100, 4, 2.0f,
                KvPlacement.GPU_RESIDENT, 0, backend);
        int elements = HEADS * HEAD_DIM;
        kv.append(0, range(2 * elements, 1), range(2 * elements, 2), 2);
        assertEquals(4, kv.capacity());
        assertEquals(2, backend.active.size());
        int freedBefore = backend.freeCalls;
        backend.failCopyOnCall = backend.copyAttempts + 1;
        assertThrows(IllegalStateException.class,
                () -> kv.append(0, range(3 * elements, 10), range(3 * elements, 20), 3));
        assertEquals(4, kv.capacity(), "failed growth keeps previous capacity");
        assertEquals(2, kv.size(), "failed growth does not advance sequence length");
        assertEquals(2, backend.active.size(), "new buffers allocated for failed growth were freed");
        assertEquals(freedBefore + 2, backend.freeCalls, "new key+value buffers freed on rollback");
        assertEquals(elements, kv.attentionDevice(0, new float[elements], 1, HEADS, HEADS,
                HEAD_DIM, 2, 1, 0.5f).length);
        backend.failCopyOnCall = -1;
        kv.append(0, range(3 * elements, 30), range(3 * elements, 40), 3);
        assertEquals(8, kv.capacity());
        assertEquals(5, kv.size());
        kv.clear();
        assertTrue(backend.active.isEmpty());
    }

    @Test
    void indexedDeviceAttentionRequiresBackendCapability() {
        FakeBackend backend = new FakeBackend();
        KVCache kv = new KVCache(1, HEADS, HEAD_DIM, HEAD_DIM, 16, 4, 2.0f,
                KvPlacement.GPU_RESIDENT, 0, backend);
        int elements = HEADS * HEAD_DIM;
        kv.append(0, range(elements, 1), range(elements, 2), 1);
        assertFalse(kv.supportsIndexedDeviceAttention());
        assertThrows(UnsupportedOperationException.class,
                () -> kv.attentionDeviceIndexed(0, new float[elements], new int[]{0}, 1,
                        HEADS, HEADS, HEAD_DIM, 1, 0, 0.5f));
        backend.supportsIndexed = true;
        assertTrue(kv.supportsIndexedDeviceAttention());
        kv.attentionDeviceIndexed(0, new float[elements], new int[]{0}, 1,
                HEADS, HEADS, HEAD_DIM, 1, 0, 0.5f);
        assertEquals(1, backend.attentionCalls);
        assertArrayEquals(new int[]{0}, (int[]) backend.lastIndices[0]);
    }
}
