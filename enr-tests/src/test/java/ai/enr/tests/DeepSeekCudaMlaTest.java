package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.DeepSeekTransformer;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.api.LoadedModel;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Synthetic (not real-model) DeepSeek MLA/MoE validation on the shared CUDA
 * backend: MLA absorption runs on the GPU kernel, logits must match CPU, no
 * mla_decode CPU fallback is recorded on CUDA, and multi-token/incremental
 * decode stay consistent.
 */
class DeepSeekCudaMlaTest {

    @Test
    void cudaMlaMatchesCpuAndUsesGpuKernel() {
        LoadedModel model = DeepSeekFixtures.eagerModel();
        TransformerConfig config = TransformerConfig.from(model.architecture());

        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        try {
            DeepSeekTransformer cudaT = new DeepSeekTransformer(model.architecture(), config,
                    new ModelWeights(model), cuda);
            DeepSeekTransformer cpuT = new DeepSeekTransformer(model.architecture(), config,
                    new ModelWeights(model), new CpuBackend());
            KVCache kvCuda = new KVCache(config.numBlocks(), config.numKvHeads(),
                    config.headDim(), DeepSeekFixtures.MAX_SEQ);
            KVCache kvCpu = new KVCache(config.numBlocks(), config.numKvHeads(),
                    config.headDim(), DeepSeekFixtures.MAX_SEQ);

            float[] cudaLogits = cudaT.forward(new int[]{3, 4, 5}, kvCuda);
            float[] cpuLogits = cpuT.forward(new int[]{3, 4, 5}, kvCpu);
            assertEquals(cpuLogits.length, cudaLogits.length);
            double maxDiff = 0;
            for (int i = 0; i < cudaLogits.length; i++) {
                assertTrue(Float.isFinite(cudaLogits[i]), "non-finite CUDA logit");
                maxDiff = Math.max(maxDiff, Math.abs(cudaLogits[i] - cpuLogits[i]));
            }
            System.out.println("DeepSeek CUDA vs CPU max|logit diff| = " + maxDiff);
            assertTrue(maxDiff < 2e-3, "CUDA MLA logits diverge from CPU: " + maxDiff);
            Map<String, Long> fb = cudaT.cpuFallbackCounts();
            assertTrue(fb.getOrDefault("mla_decode", 0L) == 0L,
                    "CUDA MLA path must not fall back to CPU: " + fb);

            // Incremental decode must remain consistent with the CUDA prefill state.
            float[] next = cudaT.forward(new int[]{6}, kvCuda);
            float[] nextCpu = cpuT.forward(new int[]{6}, kvCpu);
            double decDiff = 0;
            for (int i = 0; i < next.length; i++) {
                decDiff = Math.max(decDiff, Math.abs(next[i] - nextCpu[i]));
            }
            assertTrue(decDiff < 2e-3, "CUDA incremental decode diverges: " + decDiff);
            cudaT.releaseAllSessions();
        } finally {
            cuda.close();
        }
    }
}
