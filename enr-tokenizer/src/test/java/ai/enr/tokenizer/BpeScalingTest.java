package ai.enr.tokenizer;

import org.junit.jupiter.api.Test;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Correctness + scaling tests for the priority-queue byte-level BPE encoder.
 * Compares the optimized merge implementation against the former full-scan
 * reference semantics and verifies long prompts encode in linear/log-linear time.
 */
class BpeScalingTest {

    private static final char[] BYTE_TO_CHAR = new char[256];
    private static final Map<Character, Integer> CHAR_TO_BYTE = new LinkedHashMap<>();
    private static final String ALPHABET =
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";

    static {
        // Same bytes_to_unicode table as EvoBpeTokenizer.
        List<Integer> bs = new ArrayList<>();
        List<Integer> cs = new ArrayList<>();
        int[] direct = {33, 126, 161, 172, 174, 255};
        for (int b = 33; b <= 126; b++) { bs.add(b); cs.add(b); }
        for (int b = 161; b <= 172; b++) { bs.add(b); cs.add(b); }
        for (int b = 174; b <= 255; b++) { bs.add(b); cs.add(b); }
        int n = 0;
        boolean[] used = new boolean[256];
        for (int b : bs) used[b] = true;
        for (int b = 0; b < 256; b++) {
            if (!used[b]) { bs.add(b); cs.add(256 + n++); }
        }
        for (int i = 0; i < 256; i++) {
            BYTE_TO_CHAR[bs.get(i)] = (char) cs.get(i).intValue();
            CHAR_TO_BYTE.put((char) cs.get(i).intValue(), bs.get(i));
        }
    }

    private static EvoBpeTokenizer tokenizer(int merges) {
        Map<String, Integer> vocab = new LinkedHashMap<>();
        int id = 0;
        for (int b = 0; b < 256; b++) {
            vocab.put(String.valueOf(BYTE_TO_CHAR[b]), id++);
        }
        List<String> mergeList = new ArrayList<>();
        // Learn deterministic merges over the alphabet: aa, ab..., then triples.
        for (char c1 : ALPHABET.toCharArray()) {
            for (char c2 : ALPHABET.toCharArray()) {
                if (mergeList.size() >= merges) break;
                String a = String.valueOf(BYTE_TO_CHAR[(byte) c1]);
                String b = String.valueOf(BYTE_TO_CHAR[(byte) c2]);
                String joined = a + b;
                if (!vocab.containsKey(joined)) {
                    vocab.put(joined, id++);
                }
                mergeList.add(a + " " + b);
            }
        }
        // Also merge common 3/4-grams if room.
        for (char c1 : ALPHABET.toCharArray()) {
            String a = String.valueOf(BYTE_TO_CHAR[(byte) c1]);
            for (char c2 : ALPHABET.toCharArray()) {
                if (mergeList.size() >= merges) break;
                String b = String.valueOf(BYTE_TO_CHAR[(byte) c2]);
                String ab = a + b;
                for (char c3 : "etaoinshrdlu".toCharArray()) {
                    if (mergeList.size() >= merges) break;
                    String c = String.valueOf(BYTE_TO_CHAR[(byte) c3]);
                    String abc = ab + c;
                    if (!vocab.containsKey(abc)) {
                        vocab.put(abc, id++);
                    }
                    if (vocab.containsKey(ab)) {
                        mergeList.add(ab + " " + c);
                    }
                }
            }
        }
        return new EvoBpeTokenizer(vocab, 0, 0, 0, 0, mergeList, null);
    }

    /** Reference implementation matching the former full-scan merge loop. */
    private static List<Integer> naiveEncode(String text, Map<String, Integer> vocab,
                                             Map<String, Integer> mergeRanks) {
        byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
        List<String> symbols = new ArrayList<>(bytes.length);
        for (byte b : bytes) {
            symbols.add(String.valueOf(BYTE_TO_CHAR[b & 0xFF]));
        }
        while (symbols.size() >= 2) {
            int bestRank = Integer.MAX_VALUE;
            int bestIdx = -1;
            for (int i = 0; i < symbols.size() - 1; i++) {
                Integer rank = mergeRanks.get(symbols.get(i) + " " + symbols.get(i + 1));
                if (rank != null && rank < bestRank) {
                    bestRank = rank;
                    bestIdx = i;
                }
            }
            if (bestIdx < 0) break;
            symbols.set(bestIdx, symbols.get(bestIdx) + symbols.get(bestIdx + 1));
            symbols.remove(bestIdx + 1);
        }
        List<Integer> ids = new ArrayList<>();
        for (String symbol : symbols) {
            ids.add(vocab.get(symbol));
        }
        return ids;
    }

    @Test
    void optimizedBpeMatchesReferenceOnDeterministicCorpus() {
        EvoBpeTokenizer tok = tokenizer(512);
        Map<String, Integer> ranks = new LinkedHashMap<>();
        int rank = 0;
        // Recover merge ranks from tokenizer merges isn't exposed; build from same vocab? Expose via encode module not needed:
        // create a separate tokenizer-like merge table from the known prefix of merges.
        Map<String, Integer> vocab = tok.vocab();
        List<String> merges = new ArrayList<>();
        // Recreate exactly the prefix of merges in the same order as tokenizer(int).
        int limit = 512;
        for (char c1 : ALPHABET.toCharArray()) {
            for (char c2 : ALPHABET.toCharArray()) {
                if (merges.size() >= limit) break;
                String a = String.valueOf(BYTE_TO_CHAR[(byte) c1]);
                String b = String.valueOf(BYTE_TO_CHAR[(byte) c2]);
                merges.add(a + " " + b);
            }
        }
        for (char c1 : ALPHABET.toCharArray()) {
            String a = String.valueOf(BYTE_TO_CHAR[(byte) c1]);
            for (char c2 : ALPHABET.toCharArray()) {
                if (merges.size() >= limit) break;
                String b = String.valueOf(BYTE_TO_CHAR[(byte) c2]);
                String ab = a + b;
                for (char c3 : "etaoinshrdlu".toCharArray()) {
                    if (merges.size() >= limit) break;
                    String c = String.valueOf(BYTE_TO_CHAR[(byte) c3]);
                    if (vocab.containsKey(ab)) {
                        if (vocab.containsKey(ab + c)) {
                            merges.add(ab + " " + c);
                        }
                    }
                }
            }
        }
        for (String m : merges) ranks.putIfAbsent(m, rank++);

        Random rnd = new Random(12345);
        for (int t = 0; t < 40; t++) {
            int len = 1 + rnd.nextInt(220);
            StringBuilder sb = new StringBuilder(len);
            for (int i = 0; i < len; i++) {
                sb.append(ALPHABET.charAt(rnd.nextInt(ALPHABET.length())));
            }
            String text = sb.toString();
            assertEquals(naiveEncode(text, vocab, ranks), tok.encode(text),
                    "text=" + text.substring(0, Math.min(50, text.length())));
        }
    }

    @Test
    void longPromptScalingIsNotQuadratic() {
        EvoBpeTokenizer tok = tokenizer(512);
        StringBuilder unit = new StringBuilder();
        for (int i = 0; i < 1000; i++) {
            unit.append("the quick brown fox jumps over the lazy dog ");
        }
        String base = unit.toString();
        long t1_4k = time(tok, base.repeat(4));
        long t8k = time(tok, base.repeat(8));
        long t32k = time(tok, base.repeat(32));
        System.out.println("tokenizer ms: 4k=" + t1_4k + " 8k=" + t8k + " 32k=" + t32k);
        assertTrue(t32k < 4000, "32k-byte prompt encoding too slow: " + t32k + " ms");
        // Linear-ish scaling: 8x input must not be anywhere near 64x time.
        // Use a generous wall-clock floor to avoid noise on very fast machines.
        double ratio = Math.max(1.0, t32k) / Math.max(1.0, t8k);
        assertTrue(ratio < 12.0, "non-linear scaling detected: 8k=" + t8k + "ms 32k=" + t32k + "ms");
    }

    private static long time(EvoBpeTokenizer tok, String text) {
        tok.encode(text); // warm
        long best = Long.MAX_VALUE;
        for (int i = 0; i < 3; i++) {
            long t0 = System.nanoTime();
            tok.encode(text);
            best = Math.min(best, (System.nanoTime() - t0) / 1_000_000);
        }
        return best;
    }
}
