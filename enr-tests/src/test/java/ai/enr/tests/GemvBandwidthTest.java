package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.util.Map;
import java.util.Random;

/**
 * Roofline for the decode GEMV: measures achieved Q8 weight bandwidth of the
 * production {@code gemv_q8_0_warp} path versus a pure device-to-device copy
 * ceiling, plus the fixed per-call host cost (upload/download) of
 * {@code matmulQuantized}. Informs whether decode is bandwidth-bound or
 * host-overhead-bound.
 */
class GemvBandwidthTest {

    @Test
    void measureQ8GemmBandwidth() throws Throwable {
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        Random rnd = new Random(7);
        int[][] shapes = {
                {4096, 4096},   // square
                {12288, 4096},  // ffn gate/up (rows, cols)
                {4096, 12288},  // ffn down
                {4096, 1024},   // narrow projection
                {512, 4096},    // small row count
                {248320, 4096}, // vocabulary head (read once per decode step)
        };
        for (int[] s : shapes) {
            int out = s[0], in = s[1];
            byte[] raw = new byte[out * (in / 32) * 34];
            for (int i = 0; i < raw.length; i++) {
                raw[i] = (byte) rnd.nextInt(256);
            }
            QuantizedWeight qw = new QuantizedWeight(GgufQuant.GGML_TYPE_Q8_0, out, in, raw);
            FloatTensor x = new FloatTensor(new long[]{1, in}, random(in));
            // warm-up + resident weight upload
            cuda.matmulQuantized(x, qw);
            int reps = 200;
            cuda.beginKernelProfile();
            long t0 = System.nanoTime();
            for (int i = 0; i < reps; i++) {
                cuda.matmulQuantized(x, qw);
            }
            long wallMs = (System.nanoTime() - t0) / 1_000_000L;
            Map<String, double[]> prof = cuda.endKernelProfile();
            double kernelMs = 0, hostMs = 0, calls = 0;
            for (double[] st : prof.values()) {
                kernelMs += st[1];
                hostMs += st[2];
                calls += st[0];
            }
            double weightBytes = (double) out * in * 1.0625;
            double gbs = weightBytes / (kernelMs / 1000.0) / 1e9;
            System.out.printf("out=%5d in=%5d  kernel_ms/call=%7.3f  host_ms/call=%6.3f "
                            + " wall_ms/call=%6.3f  achieved_GBps=%6.1f  weight_MB=%6.0f "
                            + " raw{kernelMs=%.1f hostMs=%.1f calls=%.0f wallMs=%d}%n",
                    out, in, kernelMs / calls, hostMs / calls,
                    (double) wallMs / reps, gbs, weightBytes / 1e6,
                    kernelMs, hostMs, calls, wallMs);
        }

        // Pure D2D copy ceiling for comparison (same device, same size class).
        long bytes = 64L << 20;
        java.lang.foreign.Arena copyArena = java.lang.foreign.Arena.ofShared();
        long src = ai.enr.compute.cuda.CudaDriver.cuMemAlloc(copyArena, bytes);
        long dst = ai.enr.compute.cuda.CudaDriver.cuMemAlloc(copyArena, bytes);
        int reps = 2000;
        for (int i = 0; i < 100; i++) {
            ai.enr.compute.cuda.CudaDriver.cuMemcpyDtoD(dst, src, bytes);
        }
        long t0 = System.nanoTime();
        for (int i = 0; i < reps; i++) {
            ai.enr.compute.cuda.CudaDriver.cuMemcpyDtoD(dst, src, bytes);
        }
        double ms = (System.nanoTime() - t0) / 1e6;
        System.out.printf("DtoD copy: %.0f MB in %.1f ms -> %.0f GB/s%n",
                bytes / 1e6, ms, bytes * reps / (ms / 1000.0) / 1e9);
        ai.enr.compute.cuda.CudaDriver.cuMemFree(src);
        ai.enr.compute.cuda.CudaDriver.cuMemFree(dst);
        copyArena.close();
    }

    private static float[] random(int n) {
        Random rnd = new Random(11);
        float[] f = new float[n];
        for (int i = 0; i < n; i++) {
            f[i] = rnd.nextFloat();
        }
        return f;
    }
}
