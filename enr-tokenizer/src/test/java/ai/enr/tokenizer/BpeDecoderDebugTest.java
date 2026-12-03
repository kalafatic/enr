package ai.enr.tokenizer;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

/** BPE decode: byte-level unicode chars must map back to their original bytes. */
class BpeDecoderDebugTest {

    @Test
    void byteLevelDecode() {
        Map<String, Integer> vocab = new LinkedHashMap<>();
        vocab.put("Ċ", 185);          // newline (0x0A) via bytes_to_unicode
        vocab.put("```", 10252);
        vocab.put("python", 11364);
        vocab.put("Python", 28607);
        EvoBpeTokenizer t = new EvoBpeTokenizer(vocab, -1, -1, -1, -1, List.of("Ġ a"), null);
        assertEquals("\n", t.decode(List.of(185)));
        assertEquals("```python", t.decode(List.of(10252, 11364)));
        assertEquals("\n```python", t.decode(List.of(185, 10252, 11364)));
    }
}
