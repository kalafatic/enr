package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.Transformer;
import ai.enr.inference.TransformerConfig;
import ai.enr.inference.arch.ArchitectureAdapter;
import ai.enr.inference.arch.ArchitectureRegistry;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.gguf.GgufReader;
import ai.enr.runtime.GpuTransformer;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Real-model DeepSeek V1 MoE validation on the shared CUDA backend. The fused
 * dense path explicitly declines MoE; execution uses the inherited shared
 * Transformer orchestration with CudaBackend matrix/attention/norm/activation/
 * expert primitives (softmax routing, shared expert, dense lead block).
 */
class DeepSeekV1RealModelCudaTest {

    @Test
    void deepSeekV1CudaMatchesCpuAndLlamaCppOracle() throws Exception {
        String p = System.getProperty("enr.deepseekv1.cuda.path");
        Assumptions.assumeTrue(p != null && !p.isBlank(), "enr.deepseekv1.cuda.path not configured");
        Path path = Path.of(p);
        Assumptions.assumeTrue(Files.exists(path), "missing model " + path);

        LoadedModel model = new GgufReader().read(path, false);
        var arch = model.architecture();
        assertEquals("deepseek", arch.family());
        ArchitectureAdapter adapter = ArchitectureRegistry.withBuiltins().find(arch.family()).orElseThrow();
        TransformerConfig config = TransformerConfig.from(arch);
        int[] prompt = {100000, 549, 6077, 280, 7239, 317};
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        try {
            GpuTransformer cudaT = new GpuTransformer(config, new ModelWeights(model), cuda,
                    adapter.denseTransformerLayout(), adapter.denseTransformerSpec(arch));
            assertFalse(cudaT.fused(), "MoE must remain explicit non-fused shared path");
            assertNotNull(cudaT.fallbackReason());
            KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(),
                    Math.max(config.maxSeqLen(), 512));
            long t0 = System.nanoTime();
            float[] logits = cudaT.forward(prompt, kv);
            double prefillMs = (System.nanoTime() - t0) / 1e6;
            int n = logits.length;
            for (float f : logits) assertTrue(Float.isFinite(f), "non-finite logit");
            int first = argmax(logits);
            System.out.printf("deepseek cuda prefill=%.1fms first=%d%n", prefillMs, first);
            assertEquals(8913, first, "DeepSeek V1 CUDA first token vs llama.cpp");

            long t1 = System.nanoTime();
            float[] secondLogits = cudaT.forward(new int[]{first}, kv);
            double decodeMs = (System.nanoTime() - t1) / 1e6;
            int second = argmax(secondLogits);
            System.out.printf("deepseek cuda decode=%.1fms second=%d%n", decodeMs, second);
            assertEquals(11, second, "DeepSeek V1 CUDA second token vs llama.cpp");
            assertTrue(cudaT.cpuFallbackCounts().isEmpty(),
                    "DeepSeek V1 CUDA fallbacks: " + cudaT.cpuFallbackCounts());

            CpuBackend cpu = new CpuBackend(1);
            try {
                Transformer cpuT = new Transformer(config, new ModelWeights(model), cpu,
                        adapter.denseTransformerLayout(), adapter.denseTransformerSpec(arch));
                KVCache kvCpu = new KVCache(config.numBlocks(), config.numKvHeads(),
                        config.headDim(), Math.max(config.maxSeqLen(), 512));
                long t2 = System.nanoTime();
                float[] cpuLogits = cpuT.forward(prompt, kvCpu);
                System.out.printf("deepseek cpu prefill=%.1fms first=%d%n",
                        (System.nanoTime() - t2) / 1e6, argmax(cpuLogits));
                double maxDiff = 0, sq = 0, refSq = 0;
                for (int i = 0; i < n; i++) {
                    double d = (double) logits[i] - cpuLogits[i];
                    maxDiff = Math.max(maxDiff, Math.abs(d));
                    sq += d * d;
                    refSq += (double) cpuLogits[i] * cpuLogits[i];
                }
                double rel = Math.sqrt(sq / Math.max(refSq, 1e-30));
                System.out.printf("deepseek cuda-vs-cpu maxAbsDiff=%.4e relRms=%.4e%n", maxDiff, rel);
                assertEquals(argmax(cpuLogits), first, "CUDA/CPU argmax mismatch");
                assertTrue(rel < 5e-2, "DeepSeek V1 CUDA/CPU relRms too large: " + rel);
            } finally {
                cpu.close();
            }
            cudaT.releaseSession(kv);
            cudaT.releaseAllSessions();
        } finally {
            cuda.close();
            model.releaseHostCaches();
        }
    }

    private static int argmax(float[] v) {
        int best = 0;
        for (int i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
        return best;
    }
}
