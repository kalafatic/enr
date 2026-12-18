package ai.enr.tokenizer;

import org.junit.jupiter.api.Test;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;

/** Verifies the llama-bpe pre-tokenizer split matches llama.cpp digit/space rules. */
class LlamaBpePretokenizerTest {

    private static final int SPACE = 220;
    private static final int D2 = 17;
    private static final int D3 = 18;
    private static final int D4 = 19;
    private static final int D7 = 22;
    private static final int D9 = 24;

    private static EvoBpeTokenizer tokenizer(String pre) {
        Map<String, Integer> v = new LinkedHashMap<>();
        v.put("\u0120", SPACE);
        v.put("0", 15);
        v.put("2", D2);
        v.put("3", D3);
        v.put("4", D4);
        v.put("7", D7);
        v.put("9", D9);
        v.put("20", 508);
        v.put("23", 1419);
        v.put("202", 2366);
        v.put("27", 1544);
        v.put("274", 16590);
        v.put("49", 2491);
        // Same relative priority as the real llama3.2 Q4_K merges.
        List<String> merges = List.of(
                "2 0", "2 3", "2 7", "4 9", "20 2", "27 4", "7 4");
        return new EvoBpeTokenizer(v, -1, -1, -1, -1, merges, null, pre);
    }

    @Test
    void llamaBpeSplitsDigitsIntoAtMostThree() {
        EvoBpeTokenizer t = tokenizer("llama-bpe");
        // "2023" pre-splits into "202" + "3", so BPE yields 202 then 3.
        assertEquals(List.of(2366, D3), t.encode("2023"));
        // "2749" -> "274" + "9".
        assertEquals(List.of(16590, D9), t.encode("2749"));
        // Leading space before digits is a separate whitespace pre-token.
        assertEquals(List.of(SPACE, 2366, D3), t.encode(" 2023"));
    }

    @Test
    void rawBpeWithoutPreTokenizerPreservesLegacyMerges() {
        EvoBpeTokenizer t = tokenizer("");
        // Legacy byte-level path merges 2+0 -> 20, then 2+3 -> 23.
        assertEquals(List.of(508, 1419), t.encode("2023"));
        assertEquals(List.of(1544, 2491), t.encode("2749"));
    }
}
