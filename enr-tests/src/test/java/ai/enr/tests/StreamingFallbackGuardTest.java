package ai.enr.tests;

import ai.enr.core.json.JsonObject;
import ai.enr.core.tensor.DType;
import ai.enr.loader.api.Architecture;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.api.ModelFormat;
import ai.enr.loader.api.TensorEntry;
import ai.enr.loader.api.TensorStores;
import ai.enr.loader.api.TokenizerInfo;
import ai.enr.loader.evo.EvoModelWriter;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.EnrManager;
import ai.enr.manager.provider.ChatMessage;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Fallback must never start after streaming has begun — including when the only
 * emitted payload is reasoning_content/thinking (content is empty in that case).
 * Uses a small deterministic EVO model that emits {@code <think>a</think>}; the
 * consumer aborts on the reasoning chunk, and the configured mock Ollama
 * fallback must not be called.
 */
class StreamingFallbackGuardTest {

    @TempDir
    Path tempDir;

    private static LoadedModel reasoningModel() {
        int vocab = 8;
        int dModel = 8;
        int dff = 8;
        int blocks = 1;
        String[] tokens = {"<unk>", "<s>", "</s>", "<think>", "a", "b", "c", "d"};

        Architecture arch = new Architecture()
                .family("llama")
                .vocabSize(vocab)
                .dModel(dModel)
                .numHeads(2)
                .numKvHeads(2)
                .numBlocks(blocks)
                .dff(dff)
                .maxSeqLen(64)
                .normType("rms_norm")
                .normEps(1e-5f)
                .activationType("swiglu")
                .positionalEncoding("sinusoidal");

        TokenizerInfo tok = new TokenizerInfo().type("BPE").vocabSize(vocab)
                .bosTokenId(1).eosTokenId(2).unkTokenId(0).padTokenId(0);
        for (int i = 0; i < tokens.length; i++) {
            tok.addToken(tokens[i], i);
        }

        List<TensorEntry> tensors = new ArrayList<>();
        int[] id = {0};
        float[] emb = new float[vocab * dModel];
        for (int j = 0; j < vocab; j++) {
            emb[j * dModel + j] = 10.0f;
        }
        tensors.add(tensor(id, "token_embd.weight", new long[]{vocab, dModel}, emb));

        for (int b = 0; b < blocks; b++) {
            String p = "blk." + b + ".";
            tensors.add(tensor(id, p + "attn_norm.weight", new long[]{dModel}, ones(dModel)));
            tensors.add(tensor(id, p + "attn_q.weight", new long[]{dModel, dModel}, new float[dModel * dModel]));
            tensors.add(tensor(id, p + "attn_k.weight", new long[]{dModel, dModel}, new float[dModel * dModel]));
            tensors.add(tensor(id, p + "attn_v.weight", new long[]{dModel, dModel}, new float[dModel * dModel]));
            tensors.add(tensor(id, p + "attn_output.weight", new long[]{dModel, dModel}, new float[dModel * dModel]));
            tensors.add(tensor(id, p + "ffn_norm.weight", new long[]{dModel}, ones(dModel)));
            tensors.add(tensor(id, p + "ffn_gate.weight", new long[]{dModel, dff}, new float[dModel * dff]));
            tensors.add(tensor(id, p + "ffn_up.weight", new long[]{dModel, dff}, new float[dModel * dff]));
            tensors.add(tensor(id, p + "ffn_down.weight", new long[]{dff, dModel}, new float[dff * dModel]));
        }
        tensors.add(tensor(id, "output_norm.weight", new long[]{dModel}, ones(dModel)));
        float[] output = new float[dModel * vocab];
        for (int j = 0; j < dModel; j++) {
            // Next token after any prompt (incl. space/unk) is <think> (3);
            // after <think> (dim 3) it is 'a' (4); after 'a' (dim 4) it is </s> (2).
            int target = j == 3 ? 4 : (j == 4 ? 2 : 3);
            output[j * vocab + target] = 100.0f;
        }
        tensors.add(tensor(id, "output.weight", new long[]{dModel, vocab}, output));

        return new LoadedModel(ModelFormat.EVO_V2, "2.0", "think-model", 0, "",
                arch, tok, new LinkedHashMap<>(), tensors);
    }

    private static float[] ones(int n) {
        float[] a = new float[n];
        java.util.Arrays.fill(a, 1.0f);
        return a;
    }

    private static TensorEntry tensor(int[] id, String name, long[] shape, float[] data) {
        return new TensorEntry(id[0]++, name, DType.F32, shape, 0, 0,
                data.length * 4L, data.length * 4L, 1, TensorStores.checksumOfFloats(data),
                TensorStores.eager(data));
    }

    @Test
    void reasoningChunkBeforeFailureDoesNotTriggerOllamaFallback() throws Exception {
        Path source = tempDir.resolve("think-source.evo");
        new EvoModelWriter().write(source, reasoningModel());

        try (MockServers.OllamaMock ollama = new MockServers.OllamaMock()) {
            ollama.installed.add("think-model");
            ollama.chatContent = "fallback-content-must-not-be-streamed";
            JsonObject providers = new JsonObject();
            providers.put("ollama.endpoint", ollama.baseUrl());
            EnrConfig config = EnrConfig.builder()
                    .host("127.0.0.1")
                    .port(0)
                    .dataDir(tempDir.resolve("data"))
                    .modelsDir(tempDir.resolve("models"))
                    .logDir(tempDir.resolve("logs"))
                    .ollamaModelsDir(tempDir.resolve("ollama-models"))
                    .modelProviders(providers)
                    .preferredBackend("cpu")
                    .defaultMaxTokens(6)
                    .providerMode("AUTO")
                    .allowProviderFallback(true)
                    .build();
            try (EnrManager manager = new EnrManager(config)) {
                manager.backendManager().probe();
                assertTrue(manager.backendManager().ollamaAvailable(),
                        "mock Ollama must be visible for fallback eligibility");
                manager.store().importModel(source, "think-model");

                List<JsonObject> chunks = new ArrayList<>();
                manager.chatStream("think-model",
                        List.of(ChatMessage.of("user", "d")),
                        new EnrManager.ChatOptions(6, 0f, 1f, 0, 1f, 42L, List.of(),
                                true, null, null, "AUTO"),
                        chunk -> {
                            chunks.add(chunk);
                            if (!chunk.getString("reasoning_content", "").isEmpty()) {
                                throw new IllegalStateException("consumer aborted after reasoning");
                            }
                        });

                assertEquals(0, ollama.chatCalls,
                        "provider fallback must not run after a reasoning chunk was streamed");
                assertTrue(chunks.stream().anyMatch(c ->
                                !c.getString("reasoning_content", "").isEmpty()),
                        "test must have streamed a reasoning chunk: " + chunks);
                JsonObject last = chunks.get(chunks.size() - 1);
                assertTrue(last.getBoolean("done", false), last.toString());
                assertEquals("error", last.getString("finish_reason", ""), last.toString());
                assertTrue(last.getString("error", "").contains("consumer aborted"),
                        last.toString());
                assertTrue(chunks.stream().noneMatch(c ->
                                c.getString("content", "").contains("fallback-content")),
                        "fallback provider content leaked into stream: " + chunks);
            }
        }
    }
}
