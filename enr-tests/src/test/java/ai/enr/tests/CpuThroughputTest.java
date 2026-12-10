package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.Transformer;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;

/** CPU decode throughput on the reference model (gated). */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class CpuThroughputTest {

    @Test
    void cpuThroughput() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        TransformerConfig config = TransformerConfig.from(model.architecture());
        CpuBackend cpu = new CpuBackend();
        Transformer t = new Transformer(config, new ModelWeights(model), cpu);
        KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), 64);
        int[] prompt = {128000};
        float[] logits = t.forward(prompt, kv);
        for (int i = 0; i < 3; i++) {
            logits = t.forward(new int[]{argmax(logits)}, kv);
        }
        int steps = 16;
        long t0 = System.nanoTime();
        for (int i = 0; i < steps; i++) {
            logits = t.forward(new int[]{argmax(logits)}, kv);
        }
        long ms = (System.nanoTime() - t0) / 1_000_000;
        System.out.println("CPU decode " + steps + " tokens in " + ms + " ms = "
                + String.format("%.1f", steps * 1000.0 / ms) + " tok/s");
    }

    private static int argmax(float[] v) {
        int m = 0;
        for (int i = 1; i < v.length; i++) if (v[i] > v[m]) m = i;
        return m;
    }
}
