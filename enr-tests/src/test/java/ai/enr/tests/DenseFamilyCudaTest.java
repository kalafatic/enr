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
 * Real-model CUDA validation of the spec-extended shared dense executor:
 * prefill, incremental decode, batched-vs-sequential parity, CPU reference
 * agreement and greedy oracle token comparison for dense extension families.
 * Every test is gated on its model property.
 */
class DenseFamilyCudaTest {

    private static final int[] PROMPT_GEMMA3 = {2, 818, 5279, 529, 7001, 563};
    private static final int[] PROMPT_GEMMA2 = {2, 651, 6037, 576, 6081, 603};
    private static final int[] PROMPT_GEMMA = {2, 714, 6037, 576, 6081, 603};
    private static final int[] PROMPT_PHI2 = {464, 3139, 286, 4881, 318};
    private static final int[] PROMPT_PHI3 = {1, 450, 7483, 310, 3444, 338};
    private static final int[] PROMPT_NEMOTRON = {2, 1401, 5614, 1299, 6451, 1336};

    @Test
    void qwen3SmallCuda() throws Exception {
        verify("enr.qwen3.small.cuda.path", new int[]{785, 6722, 315, 9625, 374},
                12095, 13, "qwen3");
    }

    @Test
    void gemma3Cuda() throws Exception {
        verify("enr.gemma3.cuda.path", PROMPT_GEMMA3, 9079, 236761, "gemma3");
    }

    @Test
    void gemma2Cuda() throws Exception {
        verify("enr.gemma2.cuda.path", PROMPT_GEMMA2, 235292, 109, "gemma2");
    }

    @Test
    void gemmaCuda() throws Exception {
        verify("enr.gemma.cuda.path", PROMPT_GEMMA, 7127, 235265, "gemma");
    }

    @Test
    void phi2Cuda() throws Exception {
        verify("enr.phi2.cuda.path", PROMPT_PHI2, 6342, 13, "phi2");
    }

    @Test
    void phi3Cuda() throws Exception {
        verify("enr.phi3.cuda.path", PROMPT_PHI3, 3681, 29889, "phi3");
    }

    @Test
    void nemotronCuda() throws Exception {
        verify("enr.nemotron.cuda.path", PROMPT_NEMOTRON, 8045, 252327, "nemotron");
    }

    private static void verify(String property, int[] prompt, int expectedFirst, int expectedSecond,
                               String family) throws Exception {
        String value = System.getProperty(property);
        Assumptions.assumeTrue(value != null && !value.isBlank(), property + " not configured");
        Path path = Path.of(value);
        Assumptions.assumeTrue(Files.exists(path), "missing model " + path);

        LoadedModel model = new GgufReader().read(path, false);
        var arch = model.architecture();
        assertEquals(family, arch.family());
        ArchitectureAdapter adapter = ArchitectureRegistry.withBuiltins().find(arch.family()).orElseThrow();
        TransformerConfig config = TransformerConfig.from(arch);
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        try {
            GpuTransformer gpu = new GpuTransformer(config, new ModelWeights(model), cuda,
                    adapter.denseTransformerLayout(), adapter.denseTransformerSpec(arch));
            assertTrue(gpu.fused(), family + " not fused: " + gpu.fallbackReason());
            long l0 = System.nanoTime();
            gpu.ensureReadyForInference();
            double loadMs = (System.nanoTime() - l0) / 1e6;
            long afterWarm = cuda.allocatedVramBytes();
            System.out.printf("%s cuda load=%.1fms vram=%.1fMB%n",
                    family, loadMs, afterWarm / (1024.0 * 1024.0));

            KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(),
                    Math.max(config.maxSeqLen(), 512));
            long t0 = System.nanoTime();
            float[] logits = gpu.forward(prompt, kv);
            double prefillMs = (System.nanoTime() - t0) / 1e6;
            assertFinite(logits);
            int first = argmax(logits);
            System.out.printf("%s cuda prefill=%.1fms (%.2f tok/s) first=%d%n",
                    family, prefillMs, prompt.length * 1000.0 / Math.max(prefillMs, 1e-9), first);
            assertEquals(expectedFirst, first, family + " first greedy token");

            long t1 = System.nanoTime();
            float[] secondLogits = gpu.forward(new int[]{first}, kv);
            double decodeMs = (System.nanoTime() - t1) / 1e6;
            assertFinite(secondLogits);
            int second = argmax(secondLogits);
            System.out.printf("%s cuda decode=%.1fms (%.2f tok/s) second=%d%n",
                    family, decodeMs, 1000.0 / Math.max(decodeMs, 1e-9), second);
            if (expectedSecond >= 0) {
                assertEquals(expectedSecond, second, family + " second greedy token");
            }

            // CPU reference agreement on the same prompt.
            Transformer cpu = new Transformer(config, new ModelWeights(model), new CpuBackend(1),
                    adapter.denseTransformerLayout(), adapter.denseTransformerSpec(arch));
            KVCache kvCpu = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(),
                    Math.max(config.maxSeqLen(), 512));
            float[] cpuLogits = cpu.forward(prompt, kvCpu);
            double cpuDiff = maxAbsDiff(logits, cpuLogits);
            double relRms = relRms(logits, cpuLogits);

            // Batched prefill must agree with the sequential decode path.
            KVCache kvSeq = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(),
                    Math.max(config.maxSeqLen(), 512));
            float[] seqLogits = gpu.forwardSequential(prompt, kvSeq);
            double seqDiff = maxAbsDiff(logits, seqLogits);
            double seqRelRms = relRms(logits, seqLogits);
            double seqCpuDiff = maxAbsDiff(seqLogits, cpuLogits);
            double seqCpuRelRms = relRms(seqLogits, cpuLogits);
            System.out.printf("%s cuda batch-vs-seq maxDiff=%.3e relRms=%.3e argmax %d vs %d%n",
                    family, seqDiff, seqRelRms, first, argmax(seqLogits));
            System.out.printf("%s cuda-vs-cpu maxAbsDiff=%.4e relRms=%.4e seq-vs-cpu maxAbsDiff=%.4e relRms=%.4e%n",
                    family, cpuDiff, relRms, seqCpuDiff, seqCpuRelRms);
            assertLogitsAgree(family + " batch-vs-seq", logits, seqLogits);
            assertLogitsAgree(family + " cuda-vs-cpu", logits, cpuLogits);
            assertLogitsAgree(family + " seq-vs-cpu", seqLogits, cpuLogits);

            // Greedy fast path and determinism.
            int greedy = gpu.greedyToken(prompt, new KVCache(config.numBlocks(), config.numKvHeads(),
                    config.headDim(), Math.max(config.maxSeqLen(), 256)));
            assertEquals(first, greedy, family + " greedyToken mismatch");
            Map<String, Long> fb = cpu.cpuFallbackCounts();
            // CPU reference fallbacks are expected; the fused GPU path has no host fallback map.
            System.out.println(family + " cpuReferenceFallbacks=" + fb);
            assertTrue(gpu.cpuFallbackCounts().isEmpty(),
                    family + " fused path recorded CPU fallbacks: " + gpu.cpuFallbackCounts());
            gpu.releaseSession(kv);
            gpu.releaseSession(kvSeq);
            gpu.releaseAllSessions();
            assertEquals(0, gpu.liveSessionCount(), family + " session leak");
            assertEquals(0L, gpu.sessionDeviceBytes(), family + " session device bytes leak");
            assertEquals(afterWarm, cuda.allocatedVramBytes(),
                    family + " VRAM not reclaimed after session release");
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

    private static void assertLogitsAgree(String label, float[] a, float[] b) {
        assertEquals(argmax(b), argmax(a), label + " argmax diverged");
        double maxDiff = 0, maxAbs = 0;
        for (int i = 0; i < a.length; i++) {
            maxDiff = Math.max(maxDiff, Math.abs((double) a[i] - b[i]));
            maxAbs = Math.max(maxAbs, Math.abs((double) b[i]));
        }
        double rel = relRms(a, b);
        assertTrue(maxDiff <= 0.08 * Math.max(maxAbs, 1.0) + 0.5,
                label + " maxDiff=" + maxDiff + " maxAbs=" + maxAbs);
        assertTrue(rel < 0.02, label + " relRms=" + rel);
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
