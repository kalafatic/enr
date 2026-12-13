package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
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
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Multi-prompt acceptance of the native MiMo ({@code qwen35}) executor against
 * greedy token ids and per-step top-k log-probabilities captured from the
 * llama.cpp/Ollama reference.
 *
 * <p>Each step is evaluated on the <em>reference prefix</em> (the expected token
 * is fed back), so a divergence at one position does not cascade. A divergence
 * is classified as a <b>near-tie</b> only when both hold:</p>
 * <ul>
 *   <li>the reference's own top-1 margin at that step is ≤ the numerical
 *       tolerance ({@code -Denr.mimo.margin}, default 0.10 nats), and</li>
 *   <li>the native token is one of the reference's top-k alternatives.</li>
 * </ul>
 * <p>Any other divergence is <b>structural</b> and fails the test. This keeps the
 * tolerance tied to the reference distribution rather than merely relaxing the
 * assertion.</p>
 *
 * <p>Gated on {@code -Denr.mimo.cases}. Compared tokens per case:
 * {@code -Denr.mimo.maxCompare} (default 64).</p>
 */
@EnabledIfSystemProperty(named = "enr.mimo.cases", matches = ".+")
class MiMoMultiPromptOracleTest {

    @Test
    void matchesReferenceGreedyTokensAcrossPrompts() throws Exception {
        Path modelPath = Path.of(System.getProperty("enr.mimo.path"));
        Path casesPath = Path.of(System.getProperty("enr.mimo.cases"));
        Assumptions.assumeTrue(Files.exists(modelPath), "MiMo GGUF not present");
        Assumptions.assumeTrue(Files.exists(casesPath), "Cases file not present");
        int maxCompare = Integer.getInteger("enr.mimo.maxCompare", 64);
        double marginTol = Double.parseDouble(System.getProperty("enr.mimo.margin", "0.10"));

        LoadedModel model = new GgufReader().read(modelPath, false);
        var arch = model.architecture();
        TransformerConfig config = TransformerConfig.from(arch);
        ModelWeights weights = new ModelWeights(model);
        CpuBackend backend = new CpuBackend();
        HybridTransformer transformer = new HybridTransformer(arch, config, weights, backend);

        Map<Integer, String> idToText = new HashMap<>();
        model.tokenizer().tokenToId().forEach((text, id) -> idToText.put(id, text));

        JsonArray cases = Json.parseArray(Files.readString(casesPath));
        List<String> structural = new ArrayList<>();
        long total = 0;
        long exact = 0;
        long nearTies = 0;

        for (int c = 0; c < cases.size(); c++) {
            JsonObject o = cases.getObject(c);
            String name = o.getString("name");
            int[] prompt = toIntArray(o.getArray("prompt_ids"));
            int[] expected = toIntArray(o.getArray("generated_ids"));
            JsonArray tops = o.has("top") ? o.getArray("top") : new JsonArray();
            int n = Math.min(expected.length, maxCompare);
            if (n == 0) {
                continue;
            }

            KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), config.maxSeqLen());
            long t0 = System.currentTimeMillis();
            float[] logits = transformer.forward(prompt, kv);
            long prefillMs = System.currentTimeMillis() - t0;

            int caseExact = 0;
            int caseNear = 0;
            StringBuilder notes = new StringBuilder();
            long decodeStart = System.currentTimeMillis();
            for (int i = 0; i < n; i++) {
                int argmax = argmax(logits);
                total++;
                if (argmax == expected[i]) {
                    exact++;
                    caseExact++;
                } else {
                    double margin = referenceMargin(tops, i);
                    String nativeText = normalize(idToText.get(argmax));
                    boolean alternative = referenceContains(tops, i, nativeText);
                    if (margin <= marginTol && alternative) {
                        nearTies++;
                        caseNear++;
                    } else {
                        structural.add(String.format("%s step %d native=%d(%s) oracle=%d margin=%.3f alt=%s",
                                name, i, argmax, nativeText, expected[i], margin, alternative));
                    }
                    if (notes.length() < 400) {
                        notes.append(String.format(" | step%d margin=%.3f native=%s top=%s",
                                i, margin, nativeText, topText(logits, idToText, 3)));
                    }
                }
                logits = transformer.forward(new int[]{expected[i]}, kv);
            }
            long decodeMs = System.currentTimeMillis() - decodeStart;
            System.out.printf(
                    "%-13s prompt=%-4d compared=%-4d exact=%-4d nearTie=%-3d prefill=%dms decode=%dms (%.2f tok/s)%s%n",
                    name, prompt.length, n, caseExact, caseNear, prefillMs, decodeMs,
                    decodeMs == 0 ? 0.0 : (n * 1000.0 / decodeMs), notes);
        }

        double exactRatio = total == 0 ? 0.0 : (double) exact / total;
        double toleratedRatio = total == 0 ? 0.0 : (double) (exact + nearTies) / total;
        System.out.printf("TOTAL compared=%d exact=%d nearTie=%d structural=%d exactRatio=%.4f toleratedRatio=%.4f%n",
                total, exact, nearTies, structural.size(), exactRatio, toleratedRatio);
        backend.close();
        assertTrue(structural.isEmpty(), "Structural mismatches: " + structural);
    }

    private static double referenceMargin(JsonArray tops, int step) {
        if (step >= tops.size()) {
            return Double.POSITIVE_INFINITY;
        }
        return tops.getObject(step).getDouble("margin", Double.POSITIVE_INFINITY);
    }

    private static boolean referenceContains(JsonArray tops, int step, String normalizedNative) {
        if (step >= tops.size()) {
            return false;
        }
        JsonArray alts = tops.getObject(step).getArray("alts");
        for (int j = 0; j < alts.size(); j++) {
            if (normalize(alts.getString(j)).equals(normalizedNative)) {
                return true;
            }
        }
        return false;
    }

    /** Normalizes the byte-level BPE markers used in the GGUF vocab to plain text. */
    private static String normalize(String s) {
        if (s == null) {
            return "";
        }
        return s.replace('\u0120', ' ').replace('\u010A', '\n');
    }

    private static int[] toIntArray(JsonArray a) {
        int[] out = new int[a.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = a.getInt(i);
        }
        return out;
    }

    private static String topText(float[] logits, Map<Integer, String> idToText, int k) {
        Integer[] idx = new Integer[logits.length];
        for (int i = 0; i < idx.length; i++) {
            idx[i] = i;
        }
        java.util.Arrays.sort(idx, (a, b) -> Float.compare(logits[b], logits[a]));
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < k; i++) {
            if (i > 0) {
                sb.append(", ");
            }
            sb.append(idx[i]).append(":'").append(normalize(idToText.get(idx[i])))
                    .append("':").append(String.format("%.2f", logits[idx[i]]));
        }
        return sb.append(']').toString();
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
