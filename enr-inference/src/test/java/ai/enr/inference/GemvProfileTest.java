package ai.enr.inference;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.api.TensorEntry;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;

/** Times individual quantized GEMVs for a real model (gated by -Denr.model.path). */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class GemvProfileTest {

    @Test
    void profileGemvs() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        TransformerConfig config = TransformerConfig.from(model.architecture());
        ModelWeights weights = new ModelWeights(model);

        for (String name : new String[]{"blk.0.attn_q.weight", "blk.0.attn_k.weight",
                "blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "token_embd.weight"}) {
            TensorEntry t = model.tensor(name).orElse(null);
            if (t == null) {
                System.out.println(name + ": MISSING");
                continue;
            }
            QuantizedWeight w = t.quantizedWeight();
            if (w == null) {
                System.out.println(name + ": F32 (not quantized)");
                continue;
            }
            int in = w.cols();
            FloatTensor x = FloatTensor.of(new float[in], 1, in);
            CpuBackend single = new CpuBackend(1);
            CpuBackend multi = new CpuBackend(64);
            // warm both
            single.matmulQuantized(x, w);
            multi.matmulQuantized(x, w);
            long t0 = System.nanoTime();
            single.matmulQuantized(x, w);
            long t1 = System.nanoTime();
            multi.matmulQuantized(x, w);
            long t2 = System.nanoTime();
            System.out.printf("%s: %d x %d -> single=%dms multi=%dms%n", name, w.rows(), w.cols(),
                    (t1 - t0) / 1_000_000, (t2 - t1) / 1_000_000);
            single.close();
            multi.close();
        }
    }
}
