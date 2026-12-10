package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.Transformer;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertTrue;

/** Full-model decode past the initial KV capacity to exercise geometric growth (gated). */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class GpuLongContextTest {

    @Test
    void kvGrowthPreservesCorrectness() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        TransformerConfig config = TransformerConfig.from(model.architecture());
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        CpuBackend cpu = new CpuBackend(1);
        try {
            GpuTransformer fused = new GpuTransformer(config, new ModelWeights(model), cuda);
            assertTrue(fused.fused(), "fused not active");
            Transformer ref = new Transformer(config, new ModelWeights(model), cpu);

            int steps = 300; // exercises 256 -> 512 KV growth
            KVCache kvF = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), 4096);
            KVCache kvC = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), 4096);

            int[] prompt = {128000};
            float[] lf = fused.forward(prompt, kvF);
            float[] lc = ref.forward(prompt, kvC);
            int tok = argmax(lc);
            for (int i = 1; i <= steps; i++) {
                lf = fused.forward(new int[]{tok}, kvF);
                lc = ref.forward(new int[]{tok}, kvC);
                if (i % 50 == 0) {
                    double d = maxDiff(lf, lc);
                    System.out.println("step " + i + " maxDiff=" + d + " argmax " + argmax(lf) + " vs " + argmax(lc));
                    assertTrue(d < 5e-2, "divergence at step " + i + ": " + d);
                }
                tok = argmax(lc);
            }
        } finally {
            cuda.close();
        }
    }

    private static int argmax(float[] v) {
        int m = 0;
        for (int i = 1; i < v.length; i++) if (v[i] > v[m]) m = i;
        return m;
    }

    private static double maxDiff(float[] a, float[] b) {
        double m = 0;
        for (int i = 0; i < Math.min(a.length, b.length); i++) m = Math.max(m, Math.abs((double) a[i] - b[i]));
        return m;
    }
}
