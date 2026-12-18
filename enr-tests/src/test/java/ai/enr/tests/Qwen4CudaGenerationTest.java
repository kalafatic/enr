package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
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
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/** Real Qwen4 end-to-end generation through the CUDA backend (gated on -Denr.qwen4.path). */
@EnabledIfSystemProperty(named = "enr.qwen4.path", matches = ".+")
class Qwen4CudaGenerationTest {

    @Test
    void cudaGeneratesTokens() throws Exception {
        Path path = Path.of(System.getProperty("enr.qwen4.path"));
        Assumptions.assumeTrue(Files.exists(path), "Qwen4 GGUF not present");
        LoadedModel model = new GgufReader().read(path, false);
        var arch = model.architecture();
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        try {
            Qwen4Transformer t = new Qwen4Transformer(arch, new ModelWeights(model), cuda);
            EvoBpeTokenizer tok = new EvoBpeTokenizer(
                    model.tokenizer().tokenToId(), model.tokenizer().bosTokenId(),
                    model.tokenizer().eosTokenId(), model.tokenizer().unkTokenId(),
                    model.tokenizer().padTokenId(), model.tokenizer().merges(),
                    model.tokenizer().tokenTypes(), model.tokenizer().preTokenizer());
            int[] prompt = tok.encodeToArray("The capital of France is");
            int trunk = t.trunkLayerCount();
            KVCache kv = new KVCache(trunk, arch.numKvHeads(), arch.keyLength(), 2048);
            int ssmConvDim = arch.ssmGroupCount() * arch.ssmStateSize() * 2 + arch.ssmInnerSize();
            int pleHist = (arch.pleConvKernel() - 1) * arch.pleNgramSize();
            int hcDim = arch.dModel() * arch.hcCount();
            Qwen4Transformer.State st = new Qwen4Transformer.State(trunk,
                    arch.ssmTimeStepRank(), arch.ssmStateSize(),
                    arch.ssmInnerSize() / arch.ssmTimeStepRank(), arch.ssmConvKernel(),
                    ssmConvDim, pleHist, hcDim);
            float[] logits = t.forward(prompt, kv, st);
            List<Integer> generated = new ArrayList<>();
            StringBuilder text = new StringBuilder();
            for (int step = 0; step < 4; step++) {
                int next = argmax(logits);
                generated.add(next);
                text.append(tok.decode(List.of(next)));
                logits = t.forward(new int[]{next}, kv, st);
            }
            System.out.println("qwen4 CUDA generated=" + generated + " text=" + text
                    + " fallbacks=" + t.cpuFallbackCounts());
            assertEquals(4, generated.size());
            assertTrue(t.cpuFallbackCounts().isEmpty(), "CUDA path fell back: " + t.cpuFallbackCounts());
            t.releaseAllSessions();
        } finally {
            cuda.close();
        }
    }

    private static int argmax(float[] v) {
        int best = 0;
        for (int i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
        return best;
    }
}
