package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.Transformer;
import ai.enr.inference.TransformerConfig;
import ai.enr.inference.arch.ArchitectureAdapter;
import ai.enr.inference.arch.ArchitectureDescriptor;
import ai.enr.inference.arch.ArchitectureRegistry;
import ai.enr.inference.arch.ExecutionPlanner;
import ai.enr.inference.arch.RuntimeCapabilities;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.gguf.GgufReader;
import ai.enr.tokenizer.EvoBpeTokenizer;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Real-model verification for the shared dense executor extensions (Gemma,
 * Gemma2, Gemma3, Phi2, Phi3, Nemotron). Each test is gated on its artifact
 * property so default builds stay offline; configured tests load the real
 * quantized GGUF, check descriptor/plan, execute a real forward/decode and
 * verify finite logits and incremental/fresh parity.
 */
class DenseFamilyRealModelTest {

    @Test
    void llama3RegressionRealModel() throws Exception {
        run("enr.llama.path", new int[]{128000, 791, 6864, 315, 9822, 374}, 12366);
    }

    @Test
    void qwen2RegressionRealModel() throws Exception {
        run("enr.qwen2.path", new int[]{785, 6722, 315, 9625, 374}, 12095);
    }

    @Test
    void qwen3RegressionRealModel() throws Exception {
        run("enr.qwen3.path", new int[]{785, 6722, 315, 9625, 374}, 12095);
    }

    @Test
    void gemma3RealModel() throws Exception {
        run("enr.gemma3.path", new int[]{2, 818, 5279, 529, 7001, 563}, 9079);
    }

    @Test
    void gemma2RealModel() throws Exception {
        run("enr.gemma2.path", new int[]{2, 651, 6037, 576, 6081, 603}, 235292);
    }

    @Test
    void gemmaRealModel() throws Exception {
        run("enr.gemma.path", new int[]{2, 714, 6037, 576, 6081, 603}, 7127);
    }

    @Test
    void phi2RealModel() throws Exception {
        run("enr.phi2.path", new int[]{464, 3139, 286, 4881, 318}, 6342);
    }

    @Test
    void phi3RealModel() throws Exception {
        run("enr.phi3.path", new int[]{1, 450, 7483, 310, 3444, 338}, 3681);
    }

    @Test
    void deepSeekV1RealModel() throws Exception {
        run("enr.deepseekv1.path", new int[]{100000, 549, 6077, 280, 7239, 317}, 8913);
    }

    @Test
    void nemotronRealModel() throws Exception {
        run("enr.nemotron.path", new int[]{2, 1401, 5614, 1299, 6451, 1336}, 1276);
    }

    private static void run(String property, int[] explicitPrompt, int expectedFirst) throws Exception {
        String value = System.getProperty(property);
        Assumptions.assumeTrue(value != null && !value.isBlank(), property + " not configured");
        Path path = Path.of(value);
        Assumptions.assumeTrue(Files.exists(path), "missing model " + path);

        LoadedModel model = new GgufReader().read(path, false);
        var arch = model.architecture();
        ArchitectureAdapter adapter = ArchitectureRegistry.withBuiltins().find(arch.family()).orElseThrow();
        ArchitectureDescriptor descriptor = new ai.enr.inference.arch.ModelIntrospector().introspect(path).descriptor();
        assertEquals(arch.family(), descriptor.family());
        var plan = new ExecutionPlanner().plan(descriptor, RuntimeCapabilities.current());
        assertTrue(plan.executable(), "planner rejected " + arch.family() + ": " + plan.missing());

        TransformerConfig config = TransformerConfig.from(arch);
        EvoBpeTokenizer tok = new EvoBpeTokenizer(
                model.tokenizer().tokenToId(), model.tokenizer().bosTokenId(),
                model.tokenizer().eosTokenId(), model.tokenizer().unkTokenId(),
                model.tokenizer().padTokenId(), model.tokenizer().merges(),
                model.tokenizer().tokenTypes(), model.tokenizer().preTokenizer());
        int[] prompt = explicitPrompt;
        String override = System.getProperty("enr.prompt.ids");
        if (override != null && !override.isBlank()) {
            String[] parts = override.split(",");
            prompt = new int[parts.length];
            for (int i = 0; i < parts.length; i++) prompt[i] = Integer.parseInt(parts[i].trim());
        }
        if (prompt == null && !model.tokenizer().merges().isEmpty()) {
            prompt = tok.encodeToArray("The capital of France is");
        }
        if (prompt == null) {
            // SentencePiece vocabularies are not yet tokenized by EvoBpeTokenizer.
            // Use a small vocabulary-derived prompt so real forward execution is
            // still exercised; the numerical reference tests cover semantics.
            prompt = new int[]{model.tokenizer().bosTokenId(), 1, 2};
        }
        for (int id : prompt) {
            assertTrue(id >= 0 && id < arch.vocabSize(), "token id out of range: " + id);
        }

        CpuBackend cpu = new CpuBackend();
        try {
            Transformer t = new Transformer(config, new ModelWeights(model), cpu,
                    adapter.denseTransformerLayout(), adapter.denseTransformerSpec(arch));
            KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(),
                    Math.max(config.maxSeqLen(), 64));
            long t0 = System.nanoTime();
            float[] logits = t.forward(prompt, kv);
            double prefillMs = (System.nanoTime() - t0) / 1e6;
            assertEquals(arch.vocabSize(), logits.length);
            assertFinite(logits);
            int first = argmax(logits);
            System.out.printf("%s prefill=%.1fms argmax=%d token=%s%n", arch.family(), prefillMs,
                    first, tokenText(model, first));
            if (expectedFirst >= 0) {
                assertEquals(expectedFirst, first,
                        arch.family() + " greedy next token must match llama.cpp oracle");
            }
            if (System.getProperty("enr.dump.logits") != null) {
                String p = System.getProperty("enr.dump.logits");
                byte order[] = new byte[logits.length * 4];
                java.nio.ByteBuffer bb = java.nio.ByteBuffer.wrap(order).order(java.nio.ByteOrder.LITTLE_ENDIAN);
                for (float f : logits) bb.putFloat(f);
                Files.write(Path.of(p), order);
                int[] orderIdx = new int[logits.length];
                for (int i = 0; i < orderIdx.length; i++) orderIdx[i] = i;
                Integer[] top = new Integer[] {0,1,2,3,4};
                for (int i = 0; i < top.length; i++) {
                    int best = -1; float bv = Float.NEGATIVE_INFINITY;
                    for (int j = 0; j < logits.length; j++) {
                        boolean used = false;
                        for (int k = 0; k < i; k++) if (top[k] == j) used = true;
                        if (!used && logits[j] > bv) { bv = logits[j]; best = j; }
                    }
                    top[i] = best;
                    System.out.printf("top%d id=%d logit=%.7f token=%s%n", i, best, bv, tokenText(model, best));
                }
            }

            int[] secondPrompt = new int[]{first};
            long t1 = System.nanoTime();
            float[] inc = t.forward(secondPrompt, kv);
            double decodeMs = (System.nanoTime() - t1) / 1e6;
            assertFinite(inc);
            int second = argmax(inc);
            System.out.printf("%s decode=%.1fms argmax=%d token=%s%n", arch.family(), decodeMs,
                    second, tokenText(model, second));

            // Incremental logits must match a fresh full-prefix forward.
            Transformer t2 = new Transformer(config, new ModelWeights(model), cpu,
                    adapter.denseTransformerLayout(), adapter.denseTransformerSpec(arch));
            KVCache kv2 = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(),
                    Math.max(config.maxSeqLen(), 64));
            int[] fullPrompt = new int[prompt.length + 1];
            System.arraycopy(prompt, 0, fullPrompt, 0, prompt.length);
            fullPrompt[prompt.length] = first;
            float[] full = t2.forward(fullPrompt, kv2);
            float maxDiff = maxAbsDiff(full, inc);
            System.out.printf("%s incremental-vs-fresh maxDiff=%.3e%n", arch.family(), maxDiff);
            assertTrue(maxDiff < 5e-3f, "incremental/fresh mismatch " + maxDiff);
        } finally {
            cpu.close();
            model.releaseHostCaches();
        }
    }

    private static String tokenText(LoadedModel model, int id) {
        String text = model.tokenizer().tokenToId().entrySet().stream()
                .filter(e -> e.getValue() == id).map(java.util.Map.Entry::getKey).findFirst().orElse("?");
        return text.replace("▁", "_");
    }

    private static void assertFinite(float[] v) {
        for (float f : v) {
            assertTrue(Float.isFinite(f), "non-finite logit");
        }
    }

    private static int argmax(float[] v) {
        int best = 0;
        for (int i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
        return best;
    }

    private static float maxAbsDiff(float[] a, float[] b) {
        float max = 0f;
        for (int i = 0; i < a.length; i++) max = Math.max(max, Math.abs(a[i] - b[i]));
        return max;
    }
}
