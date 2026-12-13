package ai.enr.tests;

import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.inference.ModelWeights;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.gguf.GgufReader;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Real-model Qwen4 loading: verifies the GGUF loads without whole-model F32
 * expansion and that packed 3-D MoE expert slices are addressable in their
 * original quantized form.
 */
@EnabledIfSystemProperty(named = "enr.qwen4.path", matches = ".+")
class Qwen4LoadTest {

    @Test
    void loadsPackedAndAddressesExpertSlices() throws Exception {
        Path path = Path.of(System.getProperty("enr.qwen4.path"));
        Assumptions.assumeTrue(Files.exists(path), "Qwen4 GGUF not present");

        long t0 = System.currentTimeMillis();
        LoadedModel model = new GgufReader().read(path, false);
        long loadMs = System.currentTimeMillis() - t0;
        var arch = model.architecture();
        System.out.println("qwen4 arch = " + arch + " tensors=" + model.tensors().size()
                + " loadMs=" + loadMs);

        assertEquals("qwen4exp", arch.family());
        assertEquals(41, arch.numBlocks());
        assertEquals(256, arch.expertCount());
        assertEquals(8, arch.expertUsedCount());
        assertEquals(4, arch.hcCount());
        assertEquals(256, arch.hcLowRank());
        assertEquals(4, arch.indexerHeadCount());
        assertEquals(1, arch.nextnPredictLayers());
        assertEquals(3, arch.pleNgramSize());

        ModelWeights weights = new ModelWeights(model);
        assertTrue(weights.hasTensor("blk.0.ffn_gate_exps.weight"));

        // expert 0 of a [nEmb=2048, nFfn=512, nExpert=256] gate tensor: rows=512, cols=2048
        QuantizedWeight e0 = weights.expertQuantized("blk.0.ffn_gate_exps.weight", 0, 512, 2048);
        assertNotNull(e0);
        assertEquals(512, e0.rows());
        assertEquals(2048, e0.cols());
        assertEquals(0, e0.byteOffset());
        float[] deq = e0.dequantize();
        assertEquals(512 * 2048, deq.length);
        for (float v : deq) {
            if (!Float.isFinite(v)) {
                fail("non-finite expert weight");
            }
        }

        // expert 1 must start at the block-aligned byte offset for Q4_K
        int elementsPerExpert = 2048 * 512;
        int expectedByteOffset = (elementsPerExpert / 256) * 144;
        QuantizedWeight e1 = weights.expertQuantized("blk.0.ffn_gate_exps.weight", elementsPerExpert, 512, 2048);
        assertEquals(expectedByteOffset, e1.byteOffset());

        // a down-projection expert: [nFfn=512, nEmb=2048, nExpert=256] -> rows=2048, cols=512
        QuantizedWeight d0 = weights.expertQuantized("blk.0.ffn_down_exps.weight", 0, 2048, 512);
        assertNotNull(d0);
        assertEquals(2048, d0.rows());
        assertEquals(512, d0.cols());

        // row-level access (bounded: one dequantized row, not the whole expert)
        float[] row = new float[2048];
        e0.getRow(0, row);
        float[] expected = new float[2048];
        System.arraycopy(deq, 0, expected, 0, 2048);
        for (int i = 0; i < 2048; i++) {
            assertEquals(expected[i], row[i], 1e-5f, "row0 element " + i);
        }
        System.out.println("packed expert load OK; sample=" + row[0]);
    }
}
