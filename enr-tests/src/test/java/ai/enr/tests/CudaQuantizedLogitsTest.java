package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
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

/** Compares CUDA vs CPU for hidden states and logits, layer divergence isolation (gated). */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class CudaQuantizedLogitsTest {

    @Test
    void cudaMatchesCpu() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        TransformerConfig config = TransformerConfig.from(model.architecture());
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        CpuBackend cpu = new CpuBackend(1);
        Transformer tc = new Transformer(config, new ModelWeights(model), cuda);
        Transformer tp = new Transformer(config, new ModelWeights(model), cpu);

        int[] ids = {128000, 12366, 198, 9, 12366};
        KVCache kc = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), 64);
        KVCache kp = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), 64);

        float[] hc = tc.forwardHidden(ids, kc);
        float[] hp = tp.forwardHidden(ids, kp);
        System.out.println("HIDDEN cuda vs cpu: maxDiff=" + maxDiff(hc, hp) + " len=" + hc.length);

        float[] lc = tc.forward(ids, kc);
        float[] lp = tp.forward(ids, kp);
        System.out.println("LOGITS cuda vs cpu: maxDiff=" + maxDiff(lc, lp) + " len=" + lc.length
                + " argmaxCuda=" + argmax(lc) + " argmaxCpu=" + argmax(lp));

        cuda.close();
        cpu.close();
    }

    private static float maxDiff(float[] a, float[] b) {
        float m = 0f;
        for (int i = 0; i < a.length; i++) {
            m = Math.max(m, Math.abs(a[i] - b[i]));
        }
        return m;
    }

    private static int argmax(float[] v) {
        int best = 0;
        for (int i = 1; i < v.length; i++) {
            if (v[i] > v[best]) best = i;
        }
        return best;
    }
}
