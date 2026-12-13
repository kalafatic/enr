package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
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
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Real-model acceptance of the native MiMo ({@code qwen35}) hybrid executor
 * against an Ollama/llama.cpp reference oracle.
 *
 * <p>The prompt and expected continuation are exact token ids captured from the
 * reference runtime (llama.cpp b12177 via Ollama 0.40.16), so tokenizer and
 * chat-template differences cannot confound the comparison: the transformer is
 * given the same 12-token prompt and must reproduce the reference greedy
 * continuation token-for-token.</p>
 *
 * <p>This test validates the GGUF's <em>tiled</em> value-head ordering (grouped
 * HF order {@code [G0_v0, G0_v1, G1_v0, ...]} vs ggml's {@code [G0_v0, G1_v0,
 * ..., G0_v1, ...]}), the Gated DeltaNet recurrence and conv state, gated
 * attention, partial M-RoPE, and the dense SwiGLU MLP.</p>
 *
 * <p>Gated on {@code -Denr.mimo.path}; never runs in the default suite.</p>
 */
@EnabledIfSystemProperty(named = "enr.mimo.path", matches = ".+")
class MiMoHybridOracleTest {

    // Captured from `ollama /api/generate` on the same GGUF with
    // temperature=0, top_k=1, top_p=1, repeat_penalty=1 (greedy).
    // Prompt: "<|im_start|>user\nThe capital of France is<|im_end|><|im_start|>assistant\n"
    private static final int[] PROMPT = {
            248045, 846, 198, 760, 6511, 314, 9338, 369, 248046, 248045, 74455, 198};
    private static final int[] EXPECTED = {
            248068, 248069, 57590, 13, 10838, 229, 104, 9008, 229, 115};

    @Test
    void realModelMatchesReferenceOracleTokenForToken() throws Exception {
        Path path = Path.of(System.getProperty("enr.mimo.path"));
        Assumptions.assumeTrue(Files.exists(path), "MiMo GGUF not present");

        long t0 = System.currentTimeMillis();
        LoadedModel model = new GgufReader().read(path, false);
        var arch = model.architecture();
        System.out.println("arch = " + arch);
        assertTrue(HybridTransformer.supports(arch), "MiMo must be supported by the hybrid executor");
        assertEquals("qwen35", arch.family());
        assertEquals(32, arch.numBlocks());
        assertEquals(4, arch.fullAttentionInterval());
        assertEquals(128, arch.ssmStateSize());
        assertEquals(32, arch.ssmTimeStepRank());
        assertEquals(64, arch.ropeDim());
        System.out.println("load+parse ms = " + (System.currentTimeMillis() - t0));

        TransformerConfig config = TransformerConfig.from(arch);
        ModelWeights weights = new ModelWeights(model);
        CpuBackend backend = new CpuBackend();
        HybridTransformer transformer = new HybridTransformer(arch, config, weights, backend);
        KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), config.maxSeqLen());

        long tForward = System.currentTimeMillis();
        float[] logits = transformer.forward(PROMPT, kv);
        System.out.println("prefill (" + PROMPT.length + " tokens) ms = "
                + (System.currentTimeMillis() - tForward));

        List<Integer> generated = new ArrayList<>();
        for (int step = 0; step < EXPECTED.length; step++) {
            int argmax = argmax(logits);
            generated.add(argmax);
            System.out.println("step " + step + " native=" + argmax + " expected=" + EXPECTED[step]
                    + " top3=" + top3(logits));
            assertEquals(EXPECTED[step], argmax, "greedy token " + step + " (generated " + generated + ")");
            logits = transformer.forward(new int[]{EXPECTED[step]}, kv);
        }
        backend.close();
    }

    @Test
    void runtimeGeneratesReferenceCompletion() throws Exception {
        Path path = Path.of(System.getProperty("enr.mimo.path"));
        Assumptions.assumeTrue(Files.exists(path), "MiMo GGUF not present");
        ai.enr.runtime.RuntimeConfig config = ai.enr.runtime.RuntimeConfig.builder()
                .preferredBackend("cpu")
                .defaultMaxTokens(16)
                .requestTimeoutSeconds(600)
                .build();
        ai.enr.runtime.EnrRuntime runtime = new ai.enr.runtime.EnrRuntime(config);
        try {
            ai.enr.runtime.ModelInstance model = runtime.loadModel(path, "cpu");
            assertTrue(model.transformer() instanceof HybridTransformer,
                    "hybrid executor not selected: " + model.transformer().getClass());
            String templated = "<|im_start|>user\nThe capital of France is"
                    + "<|im_end|><|im_start|>assistant\n";
            int[] ids = model.tokenizer().encodeToArray(templated);
            System.out.println("runtime prompt tokens (" + ids.length + ") = " + java.util.Arrays.toString(ids));
            var options = new ai.enr.runtime.EnrRuntime.InferenceOptions(10,
                    ai.enr.inference.sample.SamplingConfig.defaults(), java.util.Set.of(), null, 600);
            var result = runtime.infer(model.id(), templated, options, null);
            System.out.println("runtime text = " + result.text() + " tokens = " + result.tokenIds()
                    + " reason = " + result.reason() + " error = " + result.error());
            assertFalse(result.failed(), "runtime inference failed: " + result.error());
            assertEquals("<think></think>Paris. 🇫🇷", result.text());
        } finally {
            runtime.shutdown();
        }
    }

    @Test
    void decodeMatchesFreshPrefillOfSameSequence() throws Exception {
        Path path = Path.of(System.getProperty("enr.mimo.path"));
        Assumptions.assumeTrue(Files.exists(path), "MiMo GGUF not present");

        LoadedModel model = new GgufReader().read(path, false);
        var arch = model.architecture();
        TransformerConfig config = TransformerConfig.from(arch);
        ModelWeights weights = new ModelWeights(model);
        CpuBackend backend = new CpuBackend();
        HybridTransformer transformer = new HybridTransformer(arch, config, weights, backend);

        // A: prefill prompt, then decode one token using carried KV + recurrence.
        KVCache kvA = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), config.maxSeqLen());
        transformer.forward(PROMPT, kvA);
        assertEquals(PROMPT.length, kvA.size());
        float[] logitsDecode = transformer.forward(new int[]{EXPECTED[0]}, kvA);
        assertEquals(PROMPT.length + 1, kvA.size());

        // B: fresh prefill of prompt + same token.
        KVCache kvB = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), config.maxSeqLen());
        int[] extended = java.util.Arrays.copyOf(PROMPT, PROMPT.length + 1);
        extended[PROMPT.length] = EXPECTED[0];
        float[] logitsPrefill = transformer.forward(extended, kvB);

        double maxAbs = 0;
        for (int i = 0; i < logitsDecode.length; i++) {
            maxAbs = Math.max(maxAbs, Math.abs(logitsDecode[i] - logitsPrefill[i]));
        }
        System.out.println("decode vs fresh-prefill max|diff| = " + maxAbs);
        assertTrue(maxAbs < 0.05, "decode path diverges from fresh prefill: maxAbs=" + maxAbs);
        backend.close();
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

    private static String top3(float[] v) {
        Integer[] idx = new Integer[v.length];
        for (int i = 0; i < v.length; i++) {
            idx[i] = i;
        }
        java.util.Arrays.sort(idx, (a, b) -> Float.compare(v[b], v[a]));
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < 3; i++) {
            if (i > 0) {
                sb.append(", ");
            }
            sb.append(idx[i]).append(':').append(String.format("%.2f", v[idx[i]]));
        }
        return sb.append(']').toString();
    }
}
