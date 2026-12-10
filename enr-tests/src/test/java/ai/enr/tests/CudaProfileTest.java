package ai.enr.tests;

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

/** Times individual CUDA quantized GEMVs and the full forward pass (gated). */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class CudaProfileTest {

    @Test
    void profile() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        try {
            // individual GEMVs (warm + time)
            for (String name : new String[]{"blk.0.attn_q.weight", "blk.0.attn_k.weight",
                    "blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "token_embd.weight"}) {
                TensorEntry t = model.tensor(name).orElse(null);
                if (t == null) continue;
                QuantizedWeight w = t.quantizedWeight();
                if (w == null) continue;
                int in = w.cols();
                float[] xd = new float[in];
                Random rnd = new Random(3);
                for (int i = 0; i < in; i++) xd[i] = (float) rnd.nextGaussian();
                FloatTensor x = FloatTensor.of(xd, 1, in);
                cuda.matmulQuantized(x, w); // warm (upload + cache)
                long t0 = System.nanoTime();
                cuda.matmulQuantized(x, w);
                long ms = (System.nanoTime() - t0) / 1_000_000;
                System.out.printf("gemv %-24s %d x %d (type %d) -> %d ms%n",
                        name, w.rows(), w.cols(), w.ggmlType(), ms);
            }
        } finally {
            cuda.close();
        }
    }
}
