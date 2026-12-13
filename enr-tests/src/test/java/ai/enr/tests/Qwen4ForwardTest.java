package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.inference.KVCache;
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
 * Full Qwen4 trunk forward on the real GGUF: embedding → 40 hybrid layers
 * (HyperConnection + DeltaNet/attention + quantized MoE) → output head → logits.
 */
@EnabledIfSystemProperty(named = "enr.qwen4.path", matches = ".+")
class Qwen4ForwardTest {

    @Test
    void fullForwardProducesFiniteLogits() throws Exception {
        Path path = Path.of(System.getProperty("enr.qwen4.path"));
        Assumptions.assumeTrue(Files.exists(path), "Qwen4 GGUF not present");

        LoadedModel model = new GgufReader().read(path, false);
        var arch = model.architecture();
        ModelWeights weights = new ModelWeights(model);
        Qwen4Transformer t = new Qwen4Transformer(arch, weights, new CpuBackend());
        int trunk = t.trunkLayerCount();

        KVCache kv = new KVCache(trunk, arch.numKvHeads(), arch.keyLength(), 2048);
        int ssmConvDim = arch.ssmGroupCount() * arch.ssmStateSize() * 2 + arch.ssmInnerSize();
        int pleHist = (arch.pleConvKernel() - 1) * arch.pleNgramSize();
        int hcDim = arch.dModel() * arch.hcCount();
        Qwen4Transformer.State st = new Qwen4Transformer.State(trunk,
                arch.ssmTimeStepRank(), arch.ssmStateSize(),
                arch.ssmInnerSize() / arch.ssmTimeStepRank(), arch.ssmConvKernel(),
                ssmConvDim, pleHist, hcDim);

        // two plain token ids (content-independent finiteness check)
        int[] prompt = {846, 198};
        long t0 = System.currentTimeMillis();
        float[] logits = t.forward(prompt, kv, st);
        long ms = System.currentTimeMillis() - t0;
        System.out.println("qwen4 full forward (" + prompt.length + " tokens, " + trunk
                + " layers) = " + ms + " ms, vocab=" + logits.length);
        assertEquals(arch.vocabSize(), logits.length);
        int argmax = 0;
        double maxAbs = 0;
        for (int i = 0; i < logits.length; i++) {
            if (!Float.isFinite(logits[i])) {
                fail("non-finite logit at " + i);
            }
            maxAbs = Math.max(maxAbs, Math.abs(logits[i]));
            if (logits[i] > logits[argmax]) {
                argmax = i;
            }
        }
        System.out.println("argmax=" + argmax + " max|logit|=" + maxAbs);
        assertTrue(maxAbs > 0, "all-zero logits");
    }
}
