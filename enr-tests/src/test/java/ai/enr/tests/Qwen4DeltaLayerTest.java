package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.Qwen4Transformer;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.gguf.GgufReader;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Executes a real Qwen4 trunk delta layer (hyper-connections + Gated DeltaNet +
 * quantized 256-expert top-8 MoE + shared expert) on the actual GGUF weights.
 */
@EnabledIfSystemProperty(named = "enr.qwen4.path", matches = ".+")
class Qwen4DeltaLayerTest {

    @Test
    void deltaLayerRunsOnRealWeights() throws Exception {
        Path path = Path.of(System.getProperty("enr.qwen4.path"));
        Assumptions.assumeTrue(Files.exists(path), "Qwen4 GGUF not present");

        LoadedModel model = new GgufReader().read(path, false);
        var arch = model.architecture();
        ModelWeights weights = new ModelWeights(model);
        Qwen4Transformer t = new Qwen4Transformer(arch, weights, new CpuBackend());

        QuantizedWeight emb = weights.quantizedWeight("token_embd.weight");
        float[] e = new float[arch.dModel()];
        emb.getRow(846, e);
        float[] res = t.initResidual(e);
        assertEquals(arch.dModel() * arch.hcCount(), res.length);

        Qwen4Transformer.State state = new Qwen4Transformer.State(arch.numBlocks(),
                arch.ssmTimeStepRank(), arch.ssmStateSize(),
                arch.ssmInnerSize() / arch.ssmTimeStepRank(), arch.ssmConvKernel(),
                arch.ssmGroupCount() * arch.ssmStateSize() * 2 + arch.ssmInnerSize());

        long t0 = System.currentTimeMillis();
        float[] out = t.deltaLayer(res, 0, state);
        long ms = System.currentTimeMillis() - t0;
        System.out.println("qwen4 delta layer 0 on real weights: " + ms + " ms, len=" + out.length);
        assertEquals(res.length, out.length);
        double sum = 0, maxAbs = 0;
        for (float v : out) {
            if (!Float.isFinite(v)) {
                fail("non-finite activation in delta layer output");
            }
            sum += Math.abs(v);
            maxAbs = Math.max(maxAbs, Math.abs(v));
        }
        System.out.println("mean|out|=" + (sum / out.length) + " max|out|=" + maxAbs);
        assertTrue(maxAbs > 0, "layer produced all-zero output");
    }
}
