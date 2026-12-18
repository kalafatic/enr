package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import ai.enr.compute.cuda.CudaDriver;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

/**
 * Per-primitive cost of the CUDA driver calls used by the hybrid decode path:
 * device alloc/free, H2D/D2H copies at activation sizes, and context sync.
 * These numbers attribute the non-kernel ("other") share of decode time
 * measured by {@link MimoDecodeProfileTest}.
 */
class CudaDriverPrimitiveCostTest {

    @Test
    void measurePrimitiveCosts() throws Throwable {
        CudaBackend probe = new CudaBackend();
        Assumptions.assumeTrue(probe.deviceInfo().available(), "no CUDA");
        // Bind the CUDA context to this test thread (production does this in
        // CudaBackend.bindContext); direct driver calls need it current.
        long warm = probe.uploadRawFloats(new float[64]);
        probe.downloadFloats(warm, 64);
        int[] sizes = {4096, 16384, 65536, 262144}; // floats
        int n = 500;
        try (Arena arena = Arena.ofShared()) {
            for (int floats : sizes) {
                int bytes = floats * 4;
                long dev = CudaDriver.cuMemAlloc(arena, bytes);
                MemorySegment host = arena.allocate(bytes, 16);
                // warm
                for (int i = 0; i < 50; i++) {
                    CudaDriver.cuMemcpyHtoD(dev, host, bytes);
                    CudaDriver.cuMemcpyDtoH(host, dev, bytes);
                }
                long[] scratch = new long[n];
                long t0 = System.nanoTime();
                for (int i = 0; i < n; i++) {
                    scratch[i] = CudaDriver.cuMemAlloc(arena, bytes);
                }
                double allocUs = (System.nanoTime() - t0) / 1000.0 / n;

                t0 = System.nanoTime();
                for (int i = 0; i < n; i++) {
                    CudaDriver.cuMemFree(scratch[i]);
                }
                double freeUs = (System.nanoTime() - t0) / 1000.0 / n;

                t0 = System.nanoTime();
                for (int i = 0; i < n; i++) {
                    CudaDriver.cuMemcpyHtoD(dev, host, bytes);
                }
                double h2dUs = (System.nanoTime() - t0) / 1000.0 / n;

                t0 = System.nanoTime();
                for (int i = 0; i < n; i++) {
                    CudaDriver.cuMemcpyDtoH(host, dev, bytes);
                }
                double d2hUs = (System.nanoTime() - t0) / 1000.0 / n;

                t0 = System.nanoTime();
                for (int i = 0; i < n; i++) {
                    CudaDriver.cuCtxSynchronize();
                }
                double syncUs = (System.nanoTime() - t0) / 1000.0 / n;

                System.out.printf("bytes=%7d alloc_us=%6.1f free_us=%6.1f h2d_us=%6.1f "
                                + "d2h_us=%6.1f sync_us=%6.1f%n",
                        bytes, allocUs, freeUs, h2dUs, d2hUs, syncUs);
                CudaDriver.cuMemFree(dev);
            }
        }
    }
}
