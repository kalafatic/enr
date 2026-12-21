package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.NemotronHTransformer;
import ai.enr.inference.TransformerConfig;
import ai.enr.inference.arch.ArchitectureDescriptor;
import ai.enr.inference.arch.ArchitectureRegistry;
import ai.enr.inference.arch.ExecutionPlanner;
import ai.enr.inference.arch.GgufModelView;
import ai.enr.inference.arch.ModelIntrospector;
import ai.enr.inference.arch.RuntimeCapabilities;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.gguf.GgufReader;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

/** Real-model verification for NVIDIA Nemotron-H hybrid Mamba2/attention/MLP. */
class NemotronHRealModelTest {

    @Test
    void nemotronH8BInferenceMatchesLlamaCppGreedy() throws Exception {
        String p = System.getProperty("enr.nemotronh.path");
        Assumptions.assumeTrue(p != null && !p.isBlank(), "enr.nemotronh.path not configured");
        Path path = Path.of(p);
        Assumptions.assumeTrue(Files.exists(path), "missing model " + path);

        LoadedModel model = new GgufReader().read(path, false);
        var arch = model.architecture();
        assertEquals("nemotron_h", arch.family());
        ArchitectureDescriptor d = new ModelIntrospector().introspect(path).descriptor();
        assertTrue(new ExecutionPlanner().plan(d, RuntimeCapabilities.current()).executable());
        assertTrue(d.requiredCapabilities().contains(ArchitectureDescriptor.Capability.MAMBA2_SSM));
        assertTrue(d.requiredCapabilities().contains(ArchitectureDescriptor.Capability.ATTENTION_GQA));
        assertTrue(d.requiredCapabilities().contains(ArchitectureDescriptor.Capability.RELU_SQUARED_FFN));
        assertTrue(d.layerMixers().stream().anyMatch(
                k -> k == ArchitectureDescriptor.TokenMixerKind.LINEAR_ATTENTION_MAMBA2));
        assertTrue(d.layerMixers().stream().anyMatch(
                k -> k == ArchitectureDescriptor.TokenMixerKind.FULL_ATTENTION));
        assertTrue(d.layerMixers().stream().anyMatch(
                k -> k == ArchitectureDescriptor.TokenMixerKind.MLP_ONLY));
        assertTrue(NemotronHTransformer.supports(arch));

        TransformerConfig config = TransformerConfig.from(arch);
        int[] prompt = {1, 1784, 8961, 1307, 5498, 1395};
        CpuBackend cpu = new CpuBackend();
        try {
            NemotronHTransformer t = new NemotronHTransformer(arch, config,
                    new ModelWeights(model), cpu);
            KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(),
                    config.headDim(), Math.max(64, config.maxSeqLen()));
            long t0 = System.nanoTime();
            float[] logits = t.forward(prompt, kv);
            double ms = (System.nanoTime() - t0) / 1e6;
            assertEquals(arch.vocabSize(), logits.length);
            for (float f : logits) assertTrue(Float.isFinite(f));
            int first = argmax(logits);
            System.out.printf("nemotronh prefill=%.1fms argmax=%d%n", ms, first);
            assertEquals(6993, first, "greedy next token must match llama.cpp oracle");

            long t1 = System.nanoTime();
            float[] next = t.forward(new int[]{first}, kv);
            double decodeMs = (System.nanoTime() - t1) / 1e6;
            for (float f : next) assertTrue(Float.isFinite(f));
            int second = argmax(next);
            System.out.printf("nemotronh decode=%.1fms argmax=%d%n", decodeMs, second);
            assertEquals(1046, second, "second greedy token must match llama.cpp oracle");

            // Fresh session reset determinism on the short prompt.
            kv.clear();
            float[] again = t.forward(prompt, kv);
            assertArrayEquals(logits, again, 1e-4f);
            t.releaseAllSessions();
        } finally {
            cpu.close();
            model.releaseHostCaches();
        }
    }

    private static int argmax(float[] v) {
        int best = 0;
        for (int i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
        return best;
    }
}
