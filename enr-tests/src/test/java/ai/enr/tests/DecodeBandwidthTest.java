package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;

/** Measures per-kernel decode bandwidth of the fused warp GEMV kernels. */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class DecodeBandwidthTest {
    @Test
    void measure() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        try {
            cuda.ensureFusedReady();
            for (String name : new String[]{"blk.0.attn_q.weight", "blk.0.attn_k.weight",
                    "blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "token_embd.weight"}) {
                QuantizedWeight qw = model.requireTensor(name).quantizedWeight();
                int in = qw.cols(), out = qw.rows();
                float[] x = new float[in];
                long dx = cuda.uploadRawFloats(x);
                long dw = cuda.quantizedWeightDevicePtr(qw);
                long dy = cuda.allocateDevice((long) out * 4L);
                long fn = qw.ggmlType() == 12 ? cuda.fnGemvQ4KWarp() : cuda.fnGemvQ6KWarp();
                long wbytes = (long) out * (in / 256) * (qw.ggmlType() == 12 ? 144 : 210);
                for (int i = 0; i < 3; i++) {
                    cuda.launchRaw(fn, new long[]{dx, dw, dy}, new int[]{in, out},
                            (out + 7) / 8, 1, 256, 1, 0);
                    cuda.syncDevice();
                }
                int reps = 50;
                long t0 = System.nanoTime();
                for (int i = 0; i < reps; i++) {
                    cuda.launchRaw(fn, new long[]{dx, dw, dy}, new int[]{in, out},
                            (out + 7) / 8, 1, 256, 1, 0);
                }
                cuda.syncDevice();
                double ms = (System.nanoTime() - t0) / 1e6 / reps;
                System.out.printf("%s out=%d in=%d type=%d async_ms=%.3f GB/s=%.1f%n",
                        name, out, in, qw.ggmlType(), ms, wbytes / 1e9 / (ms / 1000.0));
                cuda.freeDevicePtr(dx, in * 4L);
                cuda.freeDevicePtr(dy, (long) out * 4L);
            }
        } finally {
            cuda.close();
        }
    }
}
