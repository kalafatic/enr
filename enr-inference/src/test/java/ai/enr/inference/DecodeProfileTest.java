package ai.enr.inference;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;

/** Temporary decode-phase profiling (gated by -Denr.model.path). */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class DecodeProfileTest {

    @Test
    void profileDecode() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        TransformerConfig config = TransformerConfig.from(model.architecture());
        CpuBackend backend = new CpuBackend();
        System.out.println("workers=" + backend.workers());
        Transformer transformer = new Transformer(config, new ModelWeights(model), backend);
        KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), 4096);

        // warm + prefill with 4 tokens
        transformer.forward(new int[]{128000, 12366, 198, 9}, kv);
        // a few decode steps, timed individually
        for (int i = 0; i < 5; i++) {
            long t0 = System.nanoTime();
            float[] logits = transformer.forward(new int[]{12366}, kv);
            long ms = (System.nanoTime() - t0) / 1_000_000;
            System.out.println("decode step " + i + ": " + ms + " ms");
        }
        backend.close();
    }
}
