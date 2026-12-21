package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.NemotronHTransformer;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.gguf.GgufReader;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Real-model Nvidia Nemotron-H hybrid validation on the shared CUDA backend:
 * Mamba-2 selective SSM kernels, NoPE full-attention backend path, ReLU² FFN
 * and persistent recurrent state, compared against the CPU reference and the
 * llama.cpp greedy oracle.
 */
class NemotronHRealModelCudaTest {

    @Test
    void nemotronH8BCudaMatchesCpuAndLlamaCppOracle() throws Exception {
        String p = System.getProperty("enr.nemotronh.cuda.path");
        Assumptions.assumeTrue(p != null && !p.isBlank(), "enr.nemotronh.cuda.path not configured");
        Path path = Path.of(p);
        Assumptions.assumeTrue(Files.exists(path), "missing model " + path);

        LoadedModel model = new GgufReader().read(path, false);
        var arch = model.architecture();
        assertEquals("nemotron_h", arch.family());
        TransformerConfig config = TransformerConfig.from(arch);
        int[] prompt = {1, 1784, 8961, 1307, 5498, 1395};
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        try {
            NemotronHTransformer cudaT = new NemotronHTransformer(arch, config,
                    new ModelWeights(model), cuda);
            KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(),
                    config.headDim(), Math.max(64, config.maxSeqLen()));
            long t0 = System.nanoTime();
            float[] logits = cudaT.forward(prompt, kv);
            double prefillMs = (System.nanoTime() - t0) / 1e6;
            assertFinite(logits);
            int first = argmax(logits);
            System.out.printf("nemotronh cuda prefill=%.1fms first=%d%n", prefillMs, first);
            assertEquals(6993, first, "first greedy token must match llama.cpp oracle");

            long t1 = System.nanoTime();
            float[] next = cudaT.forward(new int[]{first}, kv);
            double decodeMs = (System.nanoTime() - t1) / 1e6;
            assertFinite(next);
            int second = argmax(next);
            System.out.printf("nemotronh cuda decode=%.1fms second=%d%n", decodeMs, second);
            assertEquals(1046, second, "second greedy token must match llama.cpp oracle");

            // CPU reference agreement.
            CpuBackend cpu = new CpuBackend();
            try {
                NemotronHTransformer cpuT = new NemotronHTransformer(arch, config,
                        new ModelWeights(model), cpu);
                KVCache kvCpu = new KVCache(config.numBlocks(), config.numKvHeads(),
                        config.headDim(), Math.max(64, config.maxSeqLen()));
                float[] cpuLogits = cpuT.forward(prompt, kvCpu);
                double maxDiff = maxAbsDiff(logits, cpuLogits);
                double rel = relRms(logits, cpuLogits);
                System.out.printf("nemotronh cuda-vs-cpu maxAbsDiff=%.4e relRms=%.4e%n", maxDiff, rel);
                assertEquals(argmax(cpuLogits), first, "CUDA/CPU argmax mismatch");
                assertTrue(rel < 5e-2, "Nemotron-H CUDA/CPU relative RMS too large: " + rel);
                cpuT.releaseAllSessions();
            } finally {
                cpu.close();
            }

            // Recurrent state reset determinism after session clear.
            kv.clear();
            float[] again = cudaT.forward(prompt, kv);
            assertArrayEquals(logits, again, 1e-3f, "Nemotron-H CUDA reset determinism");
            cudaT.releaseSession(kv);
            cudaT.releaseAllSessions();
        } finally {
            cuda.close();
            model.releaseHostCaches();
        }
    }

    private static void assertFinite(float[] v) {
        for (float f : v) assertTrue(Float.isFinite(f), "non-finite logit");
    }

    private static int argmax(float[] v) {
        int best = 0;
        for (int i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
        return best;
    }

    private static double maxAbsDiff(float[] a, float[] b) {
        double m = 0;
        for (int i = 0; i < a.length; i++) m = Math.max(m, Math.abs((double) a[i] - b[i]));
        return m;
    }

    private static double relRms(float[] a, float[] b) {
        double num = 0, den = 0;
        for (int i = 0; i < a.length; i++) {
            double d = (double) a[i] - b[i];
            num += d * d;
            den += (double) b[i] * b[i];
        }
        return Math.sqrt(num / Math.max(den, 1e-30));
    }
}
