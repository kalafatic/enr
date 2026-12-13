package ai.enr.tests;

import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.inference.MoeBlock;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Verifies the packed-quantized routed-expert path used by DeepSeek: expert
 * SwiGLU execution over Q8_0 slices must match the F32 reference within the
 * quantization bound, without expanding whole expert tensors to F32.
 */
class MoeBlockQuantizedTest {

    @Test
    void q8_0RoutedExpertsMatchDequantizedReference() {
        int nEmb = 32;
        int nFfn = 64;
        int nExperts = 3;
        Random rnd = new Random(99);
        float[][][] gate = random(rnd, nExperts, nFfn, nEmb);
        float[][][] up = random(rnd, nExperts, nFfn, nEmb);
        float[][][] down = random(rnd, nExperts, nEmb, nFfn);

        // Packed expert order [expert][out][in], as in the GGUF 3-D expert tensors.
        float[] gateFlat = flattenExperts(gate);
        float[] upFlat = flattenExperts(up);
        float[] downFlat = flattenExperts(down);

        int[] idx = {0, 2};
        float[] weights = {0.6f, 0.4f};
        float[] x = random(rnd, 1, 1, nEmb)[0][0];

        float[] expected = MoeBlock.routedExperts(x, nEmb, nFfn, upFlat, gateFlat, downFlat,
                idx, weights);

        QuantizedWeight[] gateQ = new QuantizedWeight[idx.length];
        QuantizedWeight[] upQ = new QuantizedWeight[idx.length];
        QuantizedWeight[] downQ = new QuantizedWeight[idx.length];
        for (int s = 0; s < idx.length; s++) {
            gateQ[s] = q8_0(gate[idx[s]], nFfn, nEmb);
            upQ[s] = q8_0(up[idx[s]], nFfn, nEmb);
            downQ[s] = q8_0(down[idx[s]], nEmb, nFfn);
        }
        float[] actual = MoeBlock.routedExpertsQuantized(x, nEmb, nFfn, gateQ, upQ, downQ,
                idx, weights);

        float maxAbs = 0f;
        for (float v : expected) {
            maxAbs = Math.max(maxAbs, Math.abs(v));
        }
        float maxDiff = 0f;
        for (int i = 0; i < expected.length; i++) {
            assertTrue(Float.isFinite(actual[i]), "non-finite quantized output");
            maxDiff = Math.max(maxDiff, Math.abs(actual[i] - expected[i]));
        }
        // Q8_0 block scale error is <= 0.5 * (max/127) per element; allow a small
        // multiple for the compounded gate/up/down error.
        assertTrue(maxDiff <= 0.02f * Math.max(maxAbs, 1e-3f),
                "Q8_0 expert path deviates from F32 reference by " + maxDiff
                        + " (maxAbs " + maxAbs + ")");
    }

    @Test
    void gemvQuantizedMatchesExplicitDot() {
        int rows = 8;
        int cols = 64;
        Random rnd = new Random(7);
        float[][] w = random(rnd, 1, rows, cols)[0];
        float[] x = random(rnd, 1, 1, cols)[0][0];
        QuantizedWeight q = q8_0(w, rows, cols);

        float[] out = new float[rows];
        MoeBlock.gemvQuantized(q, x, out);

        float[] ref = new float[cols];
        for (int r = 0; r < rows; r++) {
            q.getRow(r, ref);
            double acc = 0;
            for (int c = 0; c < cols; c++) {
                acc += ref[c] * x[c];
            }
            assertEquals((float) acc, out[r], 1e-6f, "row " + r);
        }
    }

    private static float[][][] random(Random rnd, int d0, int d1, int d2) {
        float[][][] a = new float[d0][d1][d2];
        for (int i = 0; i < d0; i++) {
            for (int j = 0; j < d1; j++) {
                for (int k = 0; k < d2; k++) {
                    a[i][j][k] = (float) (rnd.nextGaussian() * 0.2);
                }
            }
        }
        return a;
    }

    private static float[] flattenExperts(float[][][] w) {
        int experts = w.length;
        int outer = w[0].length;
        int inner = w[0][0].length;
        float[] out = new float[experts * outer * inner];
        for (int e = 0; e < experts; e++) {
            for (int o = 0; o < outer; o++) {
                System.arraycopy(w[e][o], 0, out, (e * outer + o) * inner, inner);
            }
        }
        return out;
    }

    /** Encodes a {@code [rows][cols]} F32 weight as GGML Q8_0 blocks. */
    private static QuantizedWeight q8_0(float[][] w, int rows, int cols) {
        int blocksPerRow = cols / GgufQuant.blockSize(GgufQuant.GGML_TYPE_Q8_0);
        int blockBytes = GgufQuant.blockBytes(GgufQuant.GGML_TYPE_Q8_0);
        ByteBuffer bb = ByteBuffer.allocate(rows * blocksPerRow * blockBytes)
                .order(ByteOrder.LITTLE_ENDIAN);
        for (int r = 0; r < rows; r++) {
            for (int b = 0; b < blocksPerRow; b++) {
                int off = b * GgufQuant.blockSize(GgufQuant.GGML_TYPE_Q8_0);
                float max = 0f;
                for (int i = 0; i < 32; i++) {
                    max = Math.max(max, Math.abs(w[r][off + i]));
                }
                float d = max > 0f ? max / 127f : 1f;
                bb.putShort(Float.floatToFloat16(d));
                for (int i = 0; i < 32; i++) {
                    int q = Math.round(w[r][off + i] / d);
                    bb.put((byte) Math.max(-127, Math.min(127, q)));
                }
            }
        }
        return new QuantizedWeight(GgufQuant.GGML_TYPE_Q8_0, rows, cols, bb.array());
    }
}
