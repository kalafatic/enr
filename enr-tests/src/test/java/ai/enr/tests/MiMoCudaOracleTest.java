package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.HybridTransformer;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.gguf.GgufReader;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Real MiMo (qwen35) CUDA-path validation against the captured llama.cpp
 * reference token ids. Exercises multi-token prefill and single-token decode
 * through HybridTransformer with HybridKernels GPU dispatch.
 */
@EnabledIfSystemProperty(named = "enr.mimo.path", matches = ".+")
class MiMoCudaOracleTest {

    private static final int[] PROMPT = {
            248045, 846, 198, 760, 6511, 314, 9338, 369, 248046, 248045, 74455, 198};
    private static final int[] EXPECTED = {
            248068, 248069, 57590, 13, 10838, 229, 104, 9008, 229, 115};

    @Test
    void cudaPathMatchesReferenceTokens() throws Exception {
        Path path = Path.of(System.getProperty("enr.mimo.path"));
        Assumptions.assumeTrue(Files.exists(path), "MiMo GGUF not present");
        LoadedModel model = new GgufReader().read(path, false);
        var arch = model.architecture();
        TransformerConfig config = TransformerConfig.from(arch);
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        try {
            HybridTransformer t = new HybridTransformer(arch, config, new ModelWeights(model), cuda);
            KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(),
                    config.maxSeqLen());
            long t0 = System.currentTimeMillis();
            float[] logits = t.forward(PROMPT, kv);
            System.out.println("MiMo CUDA prefill ms=" + (System.currentTimeMillis() - t0));
            for (int step = 0; step < EXPECTED.length; step++) {
                int argmax = argmax(logits);
                assertEquals(EXPECTED[step], argmax, "CUDA greedy token " + step);
                if (step + 1 < EXPECTED.length) {
                    logits = t.forward(new int[]{EXPECTED[step]}, kv);
                }
            }
            Map<String, Long> fb = t.cpuFallbackCounts();
            assertTrue(fb.isEmpty(), "MiMo CUDA path fell back to CPU: " + fb);
            t.releaseSession(kv);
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
