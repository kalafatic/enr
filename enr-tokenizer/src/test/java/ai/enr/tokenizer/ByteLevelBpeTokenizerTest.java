package ai.enr.tokenizer;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

/** Byte-level BPE (llama/gpt2) encode/decode round-trip. */
class ByteLevelBpeTokenizerTest {

    @Test
    void encodesWithMergesAndDecodesBack() {
        Map<String, Integer> vocab = new LinkedHashMap<>();
        vocab.put("Ġ", 220);          // space marker (bytes_to_unicode)
        vocab.put("a", 64);
        vocab.put("Ġa", 245);         // merged token " a"
        vocab.put("Write", 9083);
        vocab.put("Ċ", 185);          // newline byte
        vocab.put("```", 10252);
        vocab.put("python", 11364);
        List<String> merges = List.of("Ġ a"); // "Ġ" + "a" -> "Ġa"

        EvoBpeTokenizer t = new EvoBpeTokenizer(vocab, -1, -1, -1, -1, merges, null);

        // " a" should merge to a single token Ġa (id 245)
        List<Integer> ids = t.encode(" a");
        assertEquals(List.of(245), ids);

        // decode maps byte-level unicode chars back to bytes
        assertEquals("\n", t.decode(List.of(185)));
        assertEquals("```python", t.decode(List.of(10252, 11364)));
        assertEquals("\n```python", t.decode(List.of(185, 10252, 11364)));
    }
}
