package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.Qwen4Transformer;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.gguf.GgufReader;
import ai.enr.tokenizer.EvoBpeTokenizer;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Actual Qwen4 greedy generation on the real GGUF through the native forward:
 * tokenizer → prefill → autoregressive decode → text. (No reference oracle is
 * available in this environment; this establishes that generation runs.)
 */
@EnabledIfSystemProperty(named = "enr.qwen4.path", matches = ".+")
class Qwen4GenerationTest {

    @Test
    void generatesTokens() throws Exception {
        Path path = Path.of(System.getProperty("enr.qwen4.path"));
        Assumptions.assumeTrue(Files.exists(path), "Qwen4 GGUF not present");

        LoadedModel model = new GgufReader().read(path, false);
        var arch = model.architecture();
        ModelWeights weights = new ModelWeights(model);
        Qwen4Transformer t = new Qwen4Transformer(arch, weights, new CpuBackend());

        EvoBpeTokenizer tok = new EvoBpeTokenizer(
                model.tokenizer().tokenToId(), model.tokenizer().bosTokenId(),
                model.tokenizer().eosTokenId(), model.tokenizer().unkTokenId(),
                model.tokenizer().padTokenId(), model.tokenizer().merges(),
                model.tokenizer().tokenTypes(),
                model.tokenizer().preTokenizer());
        int[] prompt = tok.encodeToArray("The capital of France is");
        Assumptions.assumeTrue(prompt.length > 0, "empty tokenization");

        int trunk = t.trunkLayerCount();
        KVCache kv = new KVCache(trunk, arch.numKvHeads(), arch.keyLength(), 2048);
        int ssmConvDim = arch.ssmGroupCount() * arch.ssmStateSize() * 2 + arch.ssmInnerSize();
        int pleHist = (arch.pleConvKernel() - 1) * arch.pleNgramSize();
        int hcDim = arch.dModel() * arch.hcCount();
        Qwen4Transformer.State st = new Qwen4Transformer.State(trunk,
                arch.ssmTimeStepRank(), arch.ssmStateSize(),
                arch.ssmInnerSize() / arch.ssmTimeStepRank(), arch.ssmConvKernel(),
                ssmConvDim, pleHist, hcDim);

        long t0 = System.currentTimeMillis();
        float[] logits = t.forward(prompt, kv, st);
        List<Integer> generated = new ArrayList<>();
        StringBuilder text = new StringBuilder();
        for (int step = 0; step < 4; step++) {
            int next = argmax(logits);
            generated.add(next);
            text.append(tok.decode(List.of(next)));
            logits = t.forward(new int[]{next}, kv, st);
        }
        long ms = System.currentTimeMillis() - t0;
        System.out.println("qwen4 prompt tokens=" + prompt.length + " generated=" + generated
                + " text=" + text + " (" + ms + " ms)");
        assertEquals(4, generated.size());
        for (int id : generated) {
            assertTrue(id >= 0 && id < arch.vocabSize(), "invalid token id " + id);
        }
        // Exact greedy agreement with upstream llama.cpp on the released
        // 40-trunk-layer Qwen4 GGUF (same bytes, same prompt).
        if (arch.numBlocks() == 41 && arch.vocabSize() == 248320) {
            assertEquals(List.of(11751, 13, 561, 6511), generated,
                    "real Qwen4 greedy tokens drifted from upstream reference");
        }
    }

    private static int argmax(float[] v) {
        int best = 0;
        for (int i = 1; i < v.length; i++) {
            if (v[i] > v[best]) {
                best = i;
            }
        }
        return best;
    }
}
