package ai.enr.loader.gguf;

import ai.enr.core.gguf.GgufQuant;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Row-mapping policy for large 2-D quantized tensors: only a payload larger
 * than a Java {@code byte[]} is forced into lazy row access. Large but
 * byte-array-representable weights (e.g. MiMo's Q8_0 embedding/output) must
 * stay on the packed quantized path consumed by the quantized matmul.
 */
class GgufRowMappingPolicyTest {

    @Test
    void mimoScaleQ8_0EmbeddingRemainsPackedQuantized() {
        // MiMo-V2.6 248320 x 4096 Q8_0 embedding/output: 1,017,118,720 elements,
        // ~1.08 GB packed bytes — fits a byte[] and must not be row-mapped.
        long elements = 248_320L * 4096L;
        assertFalse(GgufReader.requiresRowMapping(GgufQuant.GGML_TYPE_Q8_0, elements));
    }

    @Test
    void qwen4PleTableIsRowMapped() {
        // Qwen4 per_layer_token_embd: 128 x 160003584 Q5_0 (type 6), ~14 GB.
        long elements = 160_003_584L * 128L;
        assertTrue(GgufReader.requiresRowMapping(GgufQuant.GGML_TYPE_Q5_0, elements));
    }

    @Test
    void boundaryIsByteArrayCapacity() {
        int type = GgufQuant.GGML_TYPE_Q8_0;
        long blockSize = GgufQuant.blockSize(type);
        long blockBytes = GgufQuant.blockBytes(type);
        long maxBlocks = (Integer.MAX_VALUE - 8L) / blockBytes;
        assertFalse(GgufReader.requiresRowMapping(type, maxBlocks * blockSize));
        assertTrue(GgufReader.requiresRowMapping(type, (maxBlocks + 1) * blockSize));
    }
}
