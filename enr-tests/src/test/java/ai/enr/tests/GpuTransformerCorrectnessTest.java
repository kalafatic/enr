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

/** Verifies the fused GPU-resident transformer against the CPU reference (gated). */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class GpuTransformerCorrectnessTest {

    @Test
    void fusedMatchesCpu() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        TransformerConfig config = TransformerConfig.from(model.architecture());

        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        CpuBackend cpu = new CpuBackend();
        try {
            GpuTransformer fused = new GpuTransformer(config, new ModelWeights(model), cuda);
            assertTrue(fused.fused(), "model not fused (check quant types / RoPE / tied embeddings)");
            Transformer reference = new Transformer(config, new ModelWeights(model), cpu);

            int maxTokens = 24;
            KVCache kvF = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), 64);
            KVCache kvC = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), 64);

            int[] prompt = {128000};
            float[] logitsF = fused.forward(prompt, kvF);
            float[] logitsC = reference.forward(prompt, kvC);
            report("prefill", logitsF, logitsC);

            int next = argmax(logitsC);
            for (int i = 0; i < maxTokens; i++) {
                logitsF = fused.forward(new int[]{next}, kvF);
                logitsC = reference.forward(new int[]{next}, kvC);
                report("step " + i + " (tok " + next + ")", logitsF, logitsC);
                next = argmax(logitsC);
            }
        } finally {
            cuda.close();
        }
    }

    private static void report(String label, float[] a, float[] b) {
        int n = Math.min(a.length, b.length);
        double maxDiff = 0.0;
        int argA = 0, argB = 0;
        for (int i = 0; i < n; i++) {
            double d = Math.abs((double) a[i] - (double) b[i]);
            if (d > maxDiff) {
                maxDiff = d;
            }
            if (a[i] > a[argA]) {
                argA = i;
            }
            if (b[i] > b[argB]) {
                argB = i;
            }
        }
        System.out.printf("%-28s maxDiff=%.6e argmax %d vs %d (%s)%n",
                label, maxDiff, argA, argB, argA == argB ? "MATCH" : "DIFF");
        assertTrue(maxDiff < 5e-2, label + " logits diverge: " + maxDiff);
    }

    private static int argmax(float[] v) {
        int m = 0;
        for (int i = 1; i < v.length; i++) {
            if (v[i] > v[m]) {
                m = i;
            }
        }
        return m;
    }
}
