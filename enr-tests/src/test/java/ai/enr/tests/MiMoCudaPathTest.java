package ai.enr.tests;

import ai.enr.compute.ComputeBackend;
import ai.enr.compute.cpu.CpuBackend;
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

import static org.junit.jupiter.api.Assertions.*;

/**
 * Exercises the MiMo forward pass with the CUDA backend (Q8_0 projections run
 * through the new gemv_q8_0 kernel; the hybrid state ops use the portable
 * primitives) and checks numerical agreement with the CPU path and the reference
 * first token.
 */
@EnabledIfSystemProperty(named = "enr.mimo.path", matches = ".+")
class MiMoCudaPathTest {

    private static final int[] PROMPT = {
            248045, 846, 198, 760, 6511, 314, 9338, 369, 248046, 248045, 74455, 198};

    @Test
    void cudaBackendMatchesCpuLogits() throws Exception {
        Path path = Path.of(System.getProperty("enr.mimo.path"));
        Assumptions.assumeTrue(Files.exists(path), "MiMo GGUF not present");
        LoadedModel model = new GgufReader().read(path, false);
        var arch = model.architecture();
        TransformerConfig config = TransformerConfig.from(arch);

        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        System.out.println("cuda device: " + cuda.deviceInfo().name());

        ModelWeights weights = new ModelWeights(model);
        HybridTransformer cudaT = new HybridTransformer(arch, config, weights, cuda);
        KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), config.maxSeqLen());
        long t0 = System.currentTimeMillis();
        float[] cudaLogits = cudaT.forward(PROMPT, kv);
        System.out.println("cuda prefill ms = " + (System.currentTimeMillis() - t0));

        ModelWeights weights2 = new ModelWeights(model);
        HybridTransformer cpuT = new HybridTransformer(arch, config, weights2, new CpuBackend());
        KVCache kv2 = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), config.maxSeqLen());
        float[] cpuLogits = cpuT.forward(PROMPT, kv2);

        assertEquals(248068, argmax(cudaLogits), "CUDA first token must match reference");
        double maxDiff = 0;
        for (int i = 0; i < cudaLogits.length; i++) {
            maxDiff = Math.max(maxDiff, Math.abs(cudaLogits[i] - cpuLogits[i]));
        }
        System.out.println("cuda vs cpu max|logit diff| = " + maxDiff);
        assertTrue(maxDiff < 1e-2, "CUDA logits diverge from CPU: " + maxDiff);
        cuda.close();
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
