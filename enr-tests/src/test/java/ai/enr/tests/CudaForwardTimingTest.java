package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.Transformer;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;

/** Times the full CUDA forward pass (decode) and a CPU comparison (gated). */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class CudaForwardTimingTest {

    @Test
    void time() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        TransformerConfig config = TransformerConfig.from(model.architecture());
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        try {
            Transformer t = new Transformer(config, new ModelWeights(model), cuda);
            int[] ids = {128000, 12366};
            KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), 64);
            // prefill 2 tokens
            t.forward(ids, kv);
            // decode 1 token, timed, 5 reps
            long[] times = new long[5];
            for (int i = 0; i < 5; i++) {
                long t0 = System.nanoTime();
                t.forward(new int[]{12366}, kv);
                times[i] = (System.nanoTime() - t0) / 1_000_000;
            }
            System.out.print("decode times (ms): ");
            long sum = 0;
            for (long x : times) { System.out.print(x + " "); sum += x; }
            System.out.println(" avg=" + (sum / times.length) + "ms");
        } finally {
            cuda.close();
        }
    }
}
