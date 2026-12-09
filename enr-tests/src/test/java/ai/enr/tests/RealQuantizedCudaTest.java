package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.compute.cuda.CudaBackend;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.api.TensorEntry;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/** Compares CUDA vs CPU quantized GEMV on the REAL llama3.2 weights (gated). */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class RealQuantizedCudaTest {

    @Test
    void realWeightsMatchCpu() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        CpuBackend cpu = new CpuBackend(1);
        Random rnd = new Random(1);
        int checked = 0;
        int failed = 0;
        try {
            for (TensorEntry t : model.tensors()) {
                QuantizedWeight w = t.quantizedWeight();
                if (w == null) continue;
                int in = w.cols();
                float[] xd = new float[in];
                for (int i = 0; i < in; i++) xd[i] = (float) rnd.nextGaussian();
                FloatTensor x = FloatTensor.of(xd, 1, in);
                FloatTensor c = cuda.matmulQuantized(x, w);
                FloatTensor r = cpu.matmulQuantized(x, w);
                float maxAbs = 0f, maxDiff = 0f;
                for (int i = 0; i < r.data().length; i++) {
                    maxAbs = Math.max(maxAbs, Math.abs(r.data()[i]));
                    maxDiff = Math.max(maxDiff, Math.abs(c.data()[i] - r.data()[i]));
                }
                boolean ok = maxDiff <= 1e-3f * Math.max(maxAbs, 1f);
                if (!ok) {
                    failed++;
                    if (failed <= 20) {
                        System.out.println("MISMATCH " + t.name() + " type=" + w.ggmlType()
                                + " out=" + w.rows() + " in=" + in + " maxDiff=" + maxDiff + " maxAbs=" + maxAbs);
                    }
                }
                checked++;
            }
        } finally {
            cuda.close();
            cpu.close();
        }
        System.out.println("checked " + checked + " tensors, " + failed + " mismatches");
        assertEquals(0, failed, failed + " quantized tensors mismatched CUDA vs CPU");
    }
}
