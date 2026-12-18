package ai.enr.compute.cpu;

import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

/** Regression test: packed expert slices must honour QuantizedWeight.byteOffset. */
class QuantizedSliceMatmulTest {

    private static byte[] q8Block(float scale, int... values) {
        byte[] b = new byte[34];
        short h = floatToHalf(scale);
        b[0] = (byte) (h & 0xff);
        b[1] = (byte) ((h >> 8) & 0xff);
        for (int i = 0; i < 32; i++) {
            b[2 + i] = (byte) (i < values.length ? values[i] : 0);
        }
        return b;
    }

    @Test
    void sliceOffsetIsAppliedToQuantizedMatmul() {
        byte[] first = q8Block(1.0f, 1, 1, 1, 1);
        byte[] second = q8Block(2.0f, 2, 2, 2, 2);
        byte[] packed = new byte[first.length + second.length];
        System.arraycopy(first, 0, packed, 0, first.length);
        System.arraycopy(second, 0, packed, first.length, second.length);

        QuantizedWeight slice = new QuantizedWeight(GgufQuant.GGML_TYPE_Q8_0, 1, 32,
                packed, first.length);
        float[] x = new float[32];
        for (int i = 0; i < 4; i++) x[i] = 1f;
        FloatTensor y = new CpuBackend(1).matmulQuantized(FloatTensor.of(x, 1, 32), slice);
        // scale=2 * sum(2 * 1) over four ones = 16; ignoring offset would give 8.
        assertEquals(16f, y.data()[0], 1e-4f);
    }

    private static short floatToHalf(float f) {
        int bits = Float.floatToRawIntBits(f);
        int sign = (bits >>> 16) & 0x8000;
        int exp = (bits >>> 23) & 0xff;
        int mant = bits & 0x7fffff;
        int e = exp - 127 + 15;
        if (e <= 0) return (short) sign;
        int rounded = (mant >>> 13) + ((mant >>> 12) & 1);
        if (rounded > 0x3ff) { e++; rounded = 0; }
        return (short) (sign | (e << 10) | rounded);
    }
}
