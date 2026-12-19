package ai.enr.loader.gguf;

import ai.enr.core.gguf.GgufQuant;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/** Public dequantization entry points validate block divisibility and payload length. */
class GgufQuantInputValidationTest {

    @Test
    void rejectsTruncatedQuantizedPayload() {
        byte[] truncated = new byte[17];
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                () -> GgufQuant.dequantize(GgufQuant.GGML_TYPE_Q4_0, truncated, 32));
        assertTrue(e.getMessage().contains("Truncated"), e.getMessage());
    }

    @Test
    void rejectsElementCountNotMultipleOfBlockSize() {
        byte[] block = new byte[18];
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                () -> GgufQuant.dequantize(GgufQuant.GGML_TYPE_Q4_0, block, 16));
        assertTrue(e.getMessage().contains("not a multiple of block size"), e.getMessage());
    }

    @Test
    void acceptsExactBlockPayloadAndRejectsUndersizedFloatPayload() {
        byte[] block = new byte[18];
        assertEquals(32, GgufQuant.dequantize(GgufQuant.GGML_TYPE_Q4_0, block, 32).length);
        assertThrows(IllegalArgumentException.class,
                () -> GgufQuant.dequantize(GgufQuant.GGML_TYPE_F16, new byte[62], 32));
        float[] values = GgufQuant.dequantize(GgufQuant.GGML_TYPE_Q8_0,
                new byte[34], 32);
        for (float v : values) assertTrue(Float.isFinite(v));
    }
}
