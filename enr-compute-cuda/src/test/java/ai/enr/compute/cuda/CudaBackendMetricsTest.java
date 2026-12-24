package ai.enr.compute.cuda;

import ai.enr.compute.DeviceType;
import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Verifies transfer and quantized-weight cache counters measured inside CudaBackend. */
class CudaBackendMetricsTest {

    @Test
    void countsHostToDeviceTransfersAndCacheHits() {
        CudaBackend backend = new CudaBackend();
        Assumptions.assumeTrue(backend.deviceInfo().available()
                && backend.deviceInfo().type() == DeviceType.CUDA, "CUDA device required");
        try {
            int type = GgufQuant.GGML_TYPE_Q4_K;
            int cols = 256;
            int rows = 2;
            long bytes = GgufQuant.rowSizeBytes(type, (long) rows * cols);
            byte[] data = new byte[(int) bytes];
            QuantizedWeight w = new QuantizedWeight(type, rows, cols, data);
            FloatTensor x = FloatTensor.of(new float[cols], 1, cols);

            FloatTensor y1 = backend.matmulQuantized(x, w);
            FloatTensor y2 = backend.matmulQuantized(x, w);
            assertEquals(rows, (int) y1.shape()[1]);
            assertEquals(rows, (int) y2.shape()[1]);

            var m = backend.metrics();
            assertTrue(m.get("host_to_device_bytes") > 0, "H2D bytes must be counted: " + m);
            assertTrue(m.get("host_to_device_transfers") > 0, "H2D transfers counted: " + m);
            assertEquals(1L, m.get("quantized_weight_cache_misses").longValue(),
                    "first matmul uploads the weight once: " + m);
            assertEquals(1L, m.get("quantized_weight_cache_hits").longValue(),
                    "second matmul on the same weight hits the cache: " + m);
            assertEquals(1L, m.get("quantized_weight_cache_entries").longValue(),
                    "cache occupancy after reuse: " + m);
            assertEquals(w.rawSizeBytes(), m.get("quantized_weight_cache_bytes").longValue(),
                    "cache bytes reflect the cached weight: " + m);
            assertEquals(0L, m.get("quantized_weight_cache_evictions").longValue(), m.toString());
            assertEquals(0L, m.get("quantized_weight_cache_leases").longValue(),
                    "operation leases are released after each matmul: " + m);
            assertEquals(0L, m.get("transfer_failures").longValue(), m.toString());
            assertTrue(m.get("host_to_device_bytes_per_second") != null, m.toString());
            assertTrue(m.get("peak_allocated_vram_bytes") > 0, "VRAM accounting: " + m);
            assertTrue(m.get("allocation_failures") >= 0, m.toString());
        } finally {
            backend.close();
        }
    }
}
