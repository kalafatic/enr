package ai.enr.compute.cuda;

import ai.enr.compute.DeviceKvBackend;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Real CUDA test for device-resident KV storage: explicit allocation, upload of
 * new tokens, direct kernel attention, indexed sparse-cell attention, device
 * growth copy, free on cleanup and backend metrics.
 */
class CudaDeviceKvTest {

    private static float[] randomArray(Random rnd, int n) {
        float[] a = new float[n];
        for (int i = 0; i < n; i++) {
            a[i] = rnd.nextFloat() * 2f - 1f;
        }
        return a;
    }

    @Test
    void deviceKvStorageAttentionAndMetricsMatchHostKernel() {
        CudaBackend backend = new CudaBackend();
        Assumptions.assumeTrue(backend.deviceInfo().available() && backend.deviceKvAvailable(),
                "CUDA device with device KV support required");
        DeviceKvBackend.DeviceKvBuffer keys = null;
        DeviceKvBackend.DeviceKvBuffer values = null;
        try {
            int heads = 4;
            int kvHeads = 2;
            int headDim = 8;
            int capacity = 4;
            int kvLen = 3;
            int pos0 = 2;
            int keyCap = capacity * kvHeads * headDim;
            int valueCap = keyCap;
            Random rnd = new Random(7);
            float[] hostK = randomArray(rnd, kvLen * kvHeads * headDim);
            float[] hostV = randomArray(rnd, kvLen * kvHeads * headDim);
            float[] q = randomArray(rnd, heads * headDim);
            float scale = 1.0f / (float) Math.sqrt(headDim);

            keys = backend.allocateDeviceKv((long) keyCap * 4L);
            values = backend.allocateDeviceKv((long) valueCap * 4L);
            backend.uploadDeviceKv(keys, 0, hostK, 0, hostK.length);
            backend.uploadDeviceKv(values, 0, hostV, 0, hostV.length);

            float[] deviceOut = backend.attentionDeviceKv(keys, values, q, 1, heads, kvHeads,
                    headDim, kvLen, pos0, scale);
            float[] hostOut = backend.attentionHybrid(q, hostK, hostV, 1, heads, kvHeads,
                    headDim, kvLen, pos0, scale);
            assertArrayEquals(hostOut, deviceOut, 1e-5f,
                    "device-KV attention must match the shared hybrid_attention kernel");

            // Indexed selected-cell attention: cells {0, 2} with query at pos 2.
            int[] indices = {0, 2};
            float[] compactK = new float[2 * kvHeads * headDim];
            float[] compactV = new float[2 * kvHeads * headDim];
            for (int c = 0; c < 2; c++) {
                System.arraycopy(hostK, indices[c] * kvHeads * headDim,
                        compactK, c * kvHeads * headDim, kvHeads * headDim);
                System.arraycopy(hostV, indices[c] * kvHeads * headDim,
                        compactV, c * kvHeads * headDim, kvHeads * headDim);
            }
            float[] indexedOut = backend.attentionDeviceKvIndexed(keys, values, indices, q, 1,
                    heads, kvHeads, headDim, 2, pos0, scale);
            // Compact host cache with pos0=1 is causally equivalent (both cells visible).
            float[] compactOut = backend.attentionHybrid(q, compactK, compactV, 1, heads,
                    kvHeads, headDim, 2, 1, scale);
            assertArrayEquals(compactOut, indexedOut, 1e-5f,
                    "indexed device-KV attention must match over the selected cells");

            // Capacity growth copies the preserved prefix device-to-device.
            DeviceKvBackend.DeviceKvBuffer grownK =
                    backend.allocateDeviceKv((long) 8 * kvHeads * headDim * 4L);
            backend.copyDeviceKv(keys, 0, grownK, 0, hostK.length);
            backend.freeDeviceKv(keys);
            keys = grownK;

            var metrics = backend.metrics();
            assertTrue(metrics.get("device_kv_allocations") >= 3, metrics.toString());
            assertTrue(metrics.get("device_kv_uploads") >= 2, metrics.toString());
            assertEquals(2L * hostK.length * 4L, metrics.get("device_kv_upload_bytes").longValue());
            assertTrue(metrics.get("device_kv_copies") >= 1, metrics.toString());
            assertEquals((long) hostK.length * 4L, metrics.get("device_kv_copy_bytes").longValue());
            assertEquals(2L, metrics.get("device_kv_active_buffers").longValue());
            assertTrue(metrics.get("host_to_device_bytes") > 0, metrics.toString());
        } finally {
            if (keys != null) {
                backend.freeDeviceKv(keys);
            }
            if (values != null) {
                backend.freeDeviceKv(values);
            }
            assertEquals(0L, backend.deviceKvActiveBuffers(),
                    "freeDeviceKv must release all device KV buffers");
            backend.close();
        }
    }

    @Test
    void closeReleasesUnfreedDeviceKvBuffers() {
        CudaBackend backend = new CudaBackend();
        Assumptions.assumeTrue(backend.deviceInfo().available() && backend.deviceKvAvailable(),
                "CUDA device with device KV support required");
        DeviceKvBackend.DeviceKvBuffer buf = backend.allocateDeviceKv(256L);
        assertEquals(1L, backend.deviceKvActiveBuffers());
        backend.close();
        assertTrue(buf.isFreed(), "backend close must release remaining device KV buffers");
    }
}
