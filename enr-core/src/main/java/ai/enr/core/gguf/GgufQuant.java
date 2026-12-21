package ai.enr.core.gguf;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;

/**
 * GGML/GGUF quantized tensor dequantization.
 *
 * <p>Decodes the block-wise quantization formats used by llama.cpp GGUF exports
 * into plain IEEE-754 {@code float[]} values, so the existing F32 inference path
 * can execute quantized Ollama/Forge models unchanged. Layouts and formulas are
 * a faithful port of the reference implementations in llama.cpp
 * {@code ggml/src/ggml-common.h} and {@code ggml/src/ggml-quants.c}.</p>
 *
 * <p><b>License notice.</b> Ported from llama.cpp (https://github.com/ggml-org/llama.cpp)
 * under the MIT License, Copyright (c) 2023-2026 The ggml authors
 * (see the upstream {@code LICENSE} file). The port preserves the block layout
 * and dequantization formulas of {@code dequantize_row_q4_K}, {@code _q6_K},
 * {@code _q8_0}, etc., and {@code get_scale_min_k4}.</p>
 *
 * <p>Supported types (GGML type codes): F16 (1), Q4_0 (2), Q4_1 (3), Q5_0 (6),
 * Q5_1 (7), Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14). F32 (0) is handled by
 * the memory-mapped F32 path in the GGUF reader, not here.</p>
 */
public final class GgufQuant {

    public static final int GGML_TYPE_F32 = 0;
    public static final int GGML_TYPE_F16 = 1;
    public static final int GGML_TYPE_Q4_0 = 2;
    public static final int GGML_TYPE_Q4_1 = 3;
    public static final int GGML_TYPE_Q5_0 = 6;
    public static final int GGML_TYPE_Q5_1 = 7;
    public static final int GGML_TYPE_Q8_0 = 8;
    public static final int GGML_TYPE_Q2_K = 10;
    public static final int GGML_TYPE_Q3_K = 11;
    public static final int GGML_TYPE_Q4_K = 12;
    public static final int GGML_TYPE_Q5_K = 13;
    public static final int GGML_TYPE_Q6_K = 14;
    public static final int GGML_TYPE_IQ4_NL = 20;
    public static final int GGML_TYPE_BF16 = 30;
    private static final int QK4_NL = 32;
    private static final int[] KVALUES_IQ4NL = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };

    private static final int QK = 32;   // simple-quant block size
    private static final int QK_K = 256; // K-quant super-block size

    private GgufQuant() {
    }

    /**
     * Returns whether the given GGML type code is dequantizable by this class.
     */
    public static boolean isSupported(int ggmlType) {
        return ggmlType == GGML_TYPE_F16 || rowSizeBytes(ggmlType, 32) >= 0;
    }

    /**
     * Returns the on-disk byte size of a tensor of {@code elementCount} elements
     * stored with the given GGML type, or -1 if the type is unsupported.
     */
    public static long rowSizeBytes(int ggmlType, long elementCount) {
        return switch (ggmlType) {
            case GGML_TYPE_F16, GGML_TYPE_BF16 -> elementCount * 2L;
            case GGML_TYPE_Q4_0 -> elementCount / QK * 18L;
            case GGML_TYPE_Q4_1 -> elementCount / QK * 20L;
            case GGML_TYPE_Q5_0 -> elementCount / QK * 22L;
            case GGML_TYPE_Q5_1 -> elementCount / QK * 24L;
            case GGML_TYPE_Q8_0 -> elementCount / QK * 34L;
            case GGML_TYPE_Q2_K -> elementCount / QK_K * 84L;
            case GGML_TYPE_Q3_K -> elementCount / QK_K * 110L;
            case GGML_TYPE_Q4_K -> elementCount / QK_K * 144L;
            case GGML_TYPE_Q5_K -> elementCount / QK_K * 176L;
            case GGML_TYPE_Q6_K -> elementCount / QK_K * 210L;
            case GGML_TYPE_IQ4_NL -> elementCount / QK4_NL * 18L;
            default -> -1L;
        };
    }

    /**
     * Reads {@code elementCount} elements of the given GGML type from
     * {@code file} starting at {@code dataOffset}, dequantizing them to F32.
     */
    public static float[] readAndDequantize(Path file, long dataOffset, int ggmlType, long elementCount) {
        byte[] raw = readRaw(file, dataOffset, ggmlType, elementCount);
        return dequantize(ggmlType, raw, elementCount);
    }

    /**
     * Reads the raw quantized bytes for a tensor of the given type, without
     * dequantizing. Used by the quantized-store path to keep weights in their
     * original packed form.
     */
    public static byte[] readRaw(Path file, long dataOffset, int ggmlType, long elementCount) {
        long rawSize = rowSizeBytes(ggmlType, elementCount);
        if (rawSize < 0) {
            throw new IllegalStateException("Unsupported GGML quantized type " + ggmlType);
        }
        return readBytes(file, dataOffset, rawSize);
    }

    private static byte[] readBytes(Path file, long dataOffset, long length) {
        if (length > Integer.MAX_VALUE - 8) {
            throw new IllegalStateException("GGUF tensor payload too large to read: " + length + " bytes");
        }
        byte[] bytes = new byte[(int) length];
        try (FileChannel channel = FileChannel.open(file, StandardOpenOption.READ)) {
            ByteBuffer buffer = ByteBuffer.wrap(bytes);
            long pos = dataOffset;
            while (buffer.hasRemaining()) {
                int read = channel.read(buffer, pos);
                if (read < 0) {
                    break;
                }
                pos += read;
            }
            if (buffer.hasRemaining()) {
                throw new IllegalStateException("GGUF tensor data truncated at offset " + dataOffset
                        + " (needed " + length + " bytes)");
            }
            return bytes;
        } catch (IOException e) {
            throw new IllegalStateException("Failed to read GGUF tensor data from " + file + ": " + e.getMessage(), e);
        }
    }

    /**
     * Dequantizes {@code raw} (already read from disk) into {@code elementCount}
     * F32 values.
     */
    /**
     * Dequantizes a slice of {@code raw} starting at {@code byteOffset}, used for
     * per-expert views of a packed multi-dimensional quantized tensor.
     */
    public static float[] dequantize(int ggmlType, byte[] raw, int byteOffset, long elementCount) {
        if (byteOffset == 0) {
            return dequantize(ggmlType, raw, elementCount);
        }
        int bytes = (int) rowSizeBytes(ggmlType, elementCount);
        byte[] slice = java.util.Arrays.copyOfRange(raw, byteOffset, byteOffset + bytes);
        return dequantize(ggmlType, slice, elementCount);
    }

    public static float[] dequantize(int ggmlType, byte[] raw, long elementCount) {
        if (elementCount < 0) {
            throw new IllegalArgumentException("Negative element count: " + elementCount);
        }
        if (elementCount > Integer.MAX_VALUE - 8) {
            throw new IllegalStateException("GGUF tensor too large for float[] storage: " + elementCount);
        }
        long requiredBytes = rowSizeBytes(ggmlType, elementCount);
        if (requiredBytes < 0) {
            throw new IllegalStateException("Unsupported GGML quantized type " + ggmlType);
        }
        if (ggmlType != GGML_TYPE_F16 && ggmlType != GGML_TYPE_BF16
                && elementCount % blockSize(ggmlType) != 0) {
            throw new IllegalArgumentException("Element count " + elementCount
                    + " is not a multiple of block size " + blockSize(ggmlType)
                    + " for GGML type " + ggmlType);
        }
        if (raw == null || raw.length < requiredBytes) {
            throw new IllegalArgumentException("Truncated GGML tensor payload for type " + ggmlType
                    + ": required " + requiredBytes + " bytes, got "
                    + (raw == null ? 0 : raw.length));
        }
        if (elementCount == 0) {
            return new float[0];
        }
        int n = (int) elementCount;
        return switch (ggmlType) {
            case GGML_TYPE_F16 -> dequantizeF16(raw, n);
            case GGML_TYPE_BF16 -> dequantizeBf16(raw, n);
            case GGML_TYPE_Q4_0 -> dequantizeQ4_0(raw, n);
            case GGML_TYPE_Q4_1 -> dequantizeQ4_1(raw, n);
            case GGML_TYPE_Q5_0 -> dequantizeQ5_0(raw, n);
            case GGML_TYPE_Q5_1 -> dequantizeQ5_1(raw, n);
            case GGML_TYPE_Q8_0 -> dequantizeQ8_0(raw, n);
            case GGML_TYPE_Q2_K -> dequantizeQ2_K(raw, n);
            case GGML_TYPE_Q3_K -> dequantizeQ3_K(raw, n);
            case GGML_TYPE_Q4_K -> dequantizeQ4_K(raw, n);
            case GGML_TYPE_Q5_K -> dequantizeQ5_K(raw, n);
            case GGML_TYPE_Q6_K -> dequantizeQ6_K(raw, n);
            case GGML_TYPE_IQ4_NL -> dequantizeIq4Nl(raw, n);
            default -> throw new IllegalStateException("Unsupported GGML quantized type " + ggmlType);
        };
    }

    /**
     * Block size in elements for a quantized type. F16 is treated as 32-element
     * "blocks" (64 raw bytes) for uniform tiling in the quantized matmul.
     */
    public static int blockSize(int ggmlType) {
        return switch (ggmlType) {
            case GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0,
                    GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL -> QK;
            case GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K -> QK_K;
            default -> throw new IllegalStateException("Unsupported GGML quantized type " + ggmlType);
        };
    }

    /** Raw byte size of one block for a quantized type. */
    public static int blockBytes(int ggmlType) {
        return switch (ggmlType) {
            case GGML_TYPE_F16, GGML_TYPE_BF16 -> QK * 2;
            case GGML_TYPE_Q4_0 -> 18;
            case GGML_TYPE_Q4_1 -> 20;
            case GGML_TYPE_Q5_0 -> 22;
            case GGML_TYPE_Q5_1 -> 24;
            case GGML_TYPE_Q8_0 -> 34;
            case GGML_TYPE_Q2_K -> 84;
            case GGML_TYPE_Q3_K -> 110;
            case GGML_TYPE_Q4_K -> 144;
            case GGML_TYPE_Q5_K -> 176;
            case GGML_TYPE_Q6_K -> 210;
            case GGML_TYPE_IQ4_NL -> 18;
            default -> throw new IllegalStateException("Unsupported GGML quantized type " + ggmlType);
        };
    }

    /**
     * Dequantizes a single block of {@link #blockSize(int)} elements, starting at
     * {@code rawOff} in {@code raw}, writing F32 values into {@code dst} at
     * {@code dstOff}. Used by the quantized matmul to avoid materializing the
     * full weight as F32.
     */
    public static void dequantizeBlock(float[] dst, int dstOff, byte[] raw, int rawOff, int ggmlType) {        switch (ggmlType) {
            case GGML_TYPE_F16 -> dequantizeBlockF16(dst, dstOff, raw, rawOff);
            case GGML_TYPE_BF16 -> dequantizeBlockBf16(dst, dstOff, raw, rawOff);
            case GGML_TYPE_Q4_0 -> dequantizeBlockQ4_0(dst, dstOff, raw, rawOff);
            case GGML_TYPE_Q4_1 -> dequantizeBlockQ4_1(dst, dstOff, raw, rawOff);
            case GGML_TYPE_Q5_0 -> dequantizeBlockQ5_0(dst, dstOff, raw, rawOff);
            case GGML_TYPE_Q5_1 -> dequantizeBlockQ5_1(dst, dstOff, raw, rawOff);
            case GGML_TYPE_Q8_0 -> dequantizeBlockQ8_0(dst, dstOff, raw, rawOff);
            case GGML_TYPE_Q2_K -> dequantizeBlockQ2_K(dst, dstOff, raw, rawOff);
            case GGML_TYPE_Q3_K -> dequantizeBlockQ3_K(dst, dstOff, raw, rawOff);
            case GGML_TYPE_Q4_K -> dequantizeBlockQ4_K(dst, dstOff, raw, rawOff);
            case GGML_TYPE_Q5_K -> dequantizeBlockQ5_K(dst, dstOff, raw, rawOff);
            case GGML_TYPE_Q6_K -> dequantizeBlockQ6_K(dst, dstOff, raw, rawOff);
            case GGML_TYPE_IQ4_NL -> dequantizeBlockIq4Nl(dst, dstOff, raw, rawOff);
            default -> throw new IllegalStateException("Unsupported GGML quantized type " + ggmlType);
        }
    }

    /**
     * Fused scalar dot product of {@code x} with one Q6_K super-block (256
     * elements), mirroring {@link #dequantizeBlockQ6_K} without the intermediate
     * F32 buffer.
     */
    public static float dotQ6_K(float[] x, int xOff, byte[] raw, int rawOff) {
        int qlBase = rawOff;
        int qhBase = rawOff + 128;
        int scBase = rawOff + 192;
        float d = fp16ToFp32(readU16(raw, rawOff + 208));
        float acc = 0f;
        for (int half = 0; half < 2; half++) {
            int ql = qlBase + half * 64;
            int qh = qhBase + half * 32;
            int sc = scBase + half * 8;
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int qb = raw[qh + l] & 0xFF;
                int qll = raw[ql + l] & 0xFF;
                int qll32 = raw[ql + l + 32] & 0xFF;
                int q1 = ((qll & 0xF) | (((qb >> 0) & 3) << 4)) - 32;
                int q2 = ((qll32 & 0xF) | (((qb >> 2) & 3) << 4)) - 32;
                int q3 = ((qll >> 4) | (((qb >> 4) & 3) << 4)) - 32;
                int q4 = ((qll32 >> 4) | (((qb >> 6) & 3) << 4)) - 32;
                int base = half * 128 + l;
                acc += x[xOff + base] * d * (byte) raw[sc + is] * q1
                        + x[xOff + base + 32] * d * (byte) raw[sc + is + 2] * q2
                        + x[xOff + base + 64] * d * (byte) raw[sc + is + 4] * q3
                        + x[xOff + base + 96] * d * (byte) raw[sc + is + 6] * q4;
            }
        }
        return acc;
    }

    private static void dequantizeBlockF16(float[] dst, int dstOff, byte[] raw, int off) {
        for (int j = 0; j < QK; j++) {
            dst[dstOff + j] = fp16ToFp32(readU16(raw, off + j * 2));
        }
    }

    /**
     * Fused scalar dot product of {@code x} with one Q4_K super-block (256
     * elements) without materializing the dequantized values. Returns
     * {@code Σ x[k] · dequantized[k]}. Used by the single-token GEMV path to
     * skip the dequantize-to-buffer round trip.
     */
    public static float dotQ4_K(float[] x, int xOff, byte[] raw, int rawOff) {
        float d = fp16ToFp32(readU16(raw, rawOff));
        float dmin = fp16ToFp32(readU16(raw, rawOff + 2));
        int sBase = rawOff + 4;
        int qBase = rawOff + 16;
        float acc = 0f;
        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            int sm0 = scaleMinK4(is, raw, sBase);
            float d1 = d * (sm0 & 0xFF);
            float m1 = dmin * ((sm0 >> 8) & 0xFF);
            int sm1 = scaleMinK4(is + 1, raw, sBase);
            float d2 = d * (sm1 & 0xFF);
            float m2 = dmin * ((sm1 >> 8) & 0xFF);
            float dotLow = 0f, sumLow = 0f, dotHigh = 0f, sumHigh = 0f;
            for (int l = 0; l < 32; l++) {
                int b = raw[qBase + l] & 0xFF;
                float xl = x[xOff + j + l];
                float xh = x[xOff + j + 32 + l];
                dotLow += xl * (b & 0xF);
                sumLow += xl;
                dotHigh += xh * (b >> 4);
                sumHigh += xh;
            }
            acc += d1 * dotLow - m1 * sumLow + d2 * dotHigh - m2 * sumHigh;
            qBase += 32;
            is += 2;
        }
        return acc;
    }

    private static void dequantizeBlockQ4_0(float[] dst, int dstOff, byte[] raw, int off) {
        float d = fp16ToFp32(readU16(raw, off));
        for (int j = 0; j < QK / 2; j++) {
            int b = raw[off + 2 + j] & 0xFF;
            dst[dstOff + j] = ((b & 0x0F) - 8) * d;
            dst[dstOff + j + QK / 2] = ((b >> 4) - 8) * d;
        }
    }

    private static void dequantizeBlockQ4_1(float[] dst, int dstOff, byte[] raw, int off) {
        float d = fp16ToFp32(readU16(raw, off));
        float m = fp16ToFp32(readU16(raw, off + 2));
        for (int j = 0; j < QK / 2; j++) {
            int b = raw[off + 4 + j] & 0xFF;
            dst[dstOff + j] = (b & 0x0F) * d + m;
            dst[dstOff + j + QK / 2] = (b >> 4) * d + m;
        }
    }

    private static void dequantizeBlockQ5_0(float[] dst, int dstOff, byte[] raw, int off) {
        float d = fp16ToFp32(readU16(raw, off));
        int qh = readU32(raw, off + 2);
        for (int j = 0; j < QK / 2; j++) {
            int b = raw[off + 6 + j] & 0xFF;
            int x0 = ((b & 0x0F) | (((qh >> j) & 1) << 4)) - 16;
            int x1 = ((b >> 4) | (((qh >> (j + 16)) & 1) << 4)) - 16;
            dst[dstOff + j] = x0 * d;
            dst[dstOff + j + QK / 2] = x1 * d;
        }
    }

    private static void dequantizeBlockQ5_1(float[] dst, int dstOff, byte[] raw, int off) {
        float d = fp16ToFp32(readU16(raw, off));
        float m = fp16ToFp32(readU16(raw, off + 2));
        int qh = readU32(raw, off + 4);
        for (int j = 0; j < QK / 2; j++) {
            int b = raw[off + 8 + j] & 0xFF;
            int x0 = (b & 0x0F) | (((qh >> j) & 1) << 4);
            int x1 = (b >> 4) | (((qh >> (j + 16)) & 1) << 4);
            dst[dstOff + j] = x0 * d + m;
            dst[dstOff + j + QK / 2] = x1 * d + m;
        }
    }

    private static void dequantizeBlockQ8_0(float[] dst, int dstOff, byte[] raw, int off) {
        float d = fp16ToFp32(readU16(raw, off));
        for (int j = 0; j < QK; j++) {
            dst[dstOff + j] = (byte) raw[off + 2 + j] * d;
        }
    }

    /** Q2_K super-block: scales[16] + qs[64] + d(fp16) + dmin(fp16). */
    private static void dequantizeBlockQ2_K(float[] dst, int dstOff, byte[] raw, int off) {
        float d = fp16ToFp32(readU16(raw, off + 80));
        float min = fp16ToFp32(readU16(raw, off + 82));
        int qOff = off + 16;
        int is = 0;
        for (int n = 0; n < QK_K; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                int sc = raw[off + is++] & 0xFF;
                float dl = d * (sc & 0xF);
                float ml = min * (sc >>> 4);
                int base = dstOff + n + j * 32;
                for (int l = 0; l < 16; l++) {
                    dst[base + l] = dl * (((raw[qOff + l] & 0xFF) >>> shift) & 3) - ml;
                }
                sc = raw[off + is++] & 0xFF;
                dl = d * (sc & 0xF);
                ml = min * (sc >>> 4);
                for (int l = 0; l < 16; l++) {
                    dst[base + 16 + l] = dl * (((raw[qOff + 16 + l] & 0xFF) >>> shift) & 3) - ml;
                }
                shift += 2;
            }
            qOff += 32;
        }
    }

    /** Q3_K super-block: hmask[32] + qs[64] + scales[12] + d(fp16). */
    private static void dequantizeBlockQ3_K(float[] dst, int dstOff, byte[] raw, int off) {
        float d = fp16ToFp32(readU16(raw, off + 108));
        int hmOff = off;
        int qOff = off + 32;
        int scOff = off + 96;

        // Unpack the 16 6-bit scales from 12 bytes (llama.cpp bit twiddling).
        int kmask1 = 0x03030303;
        int kmask2 = 0x0f0f0f0f;
        int a0 = readU32(raw, scOff);
        int a1 = readU32(raw, scOff + 4);
        int tmp = readU32(raw, scOff + 8);
        int a2 = ((a0 >>> 4) & kmask2) | (((tmp >>> 4) & kmask1) << 4);
        int a3 = ((a1 >>> 4) & kmask2) | (((tmp >>> 6) & kmask1) << 4);
        a0 = (a0 & kmask2) | (((tmp >>> 0) & kmask1) << 4);
        a1 = (a1 & kmask2) | (((tmp >>> 2) & kmask1) << 4);

        int m = 1;
        int is = 0;
        for (int n = 0; n < QK_K; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                float dl = d * (int8Byte(is < 4 ? a0 : is < 8 ? a1 : is < 12 ? a2 : a3, is) - 32);
                is++;
                int base = dstOff + n + j * 32;
                for (int l = 0; l < 16; l++) {
                    int qv = ((raw[qOff + l] & 0xFF) >>> shift) & 3;
                    int hm = (raw[hmOff + l] & m) != 0 ? 0 : 4;
                    dst[base + l] = dl * (qv - hm);
                }
                dl = d * (int8Byte(is < 4 ? a0 : is < 8 ? a1 : is < 12 ? a2 : a3, is) - 32);
                is++;
                for (int l = 0; l < 16; l++) {
                    int qv = ((raw[qOff + 16 + l] & 0xFF) >>> shift) & 3;
                    int hm = (raw[hmOff + 16 + l] & m) != 0 ? 0 : 4;
                    dst[base + 16 + l] = dl * (qv - hm);
                }
                shift += 2;
                m <<= 1;
            }
            qOff += 32;
        }
    }

    /** Extracts a signed byte (int8) at byte index {@code idx} from a 32-bit word. */
    private static int int8Byte(int word, int idx) {
        int b = (word >>> (idx & 3) * 8) & 0xFF;
        return (b & 0x80) != 0 ? b - 256 : b;
    }

    private static void dequantizeBlockQ4_K(float[] dst, int dstOff, byte[] raw, int off) {
        float d = fp16ToFp32(readU16(raw, off));
        float dmin = fp16ToFp32(readU16(raw, off + 2));
        int sBase = off + 4;
        int qBase = off + 16;
        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            int sm0 = scaleMinK4(is, raw, sBase);
            float d1 = d * (sm0 & 0xFF);
            float m1 = dmin * ((sm0 >> 8) & 0xFF);
            int sm1 = scaleMinK4(is + 1, raw, sBase);
            float d2 = d * (sm1 & 0xFF);
            float m2 = dmin * ((sm1 >> 8) & 0xFF);
            for (int l = 0; l < 32; l++) {
                int b = raw[qBase + l] & 0xFF;
                dst[dstOff + j + l] = d1 * (b & 0xF) - m1;
                dst[dstOff + j + l + 32] = d2 * (b >> 4) - m2;
            }
            qBase += 32;
            is += 2;
        }
    }

    private static void dequantizeBlockQ5_K(float[] dst, int dstOff, byte[] raw, int off) {
        float d = fp16ToFp32(readU16(raw, off));
        float dmin = fp16ToFp32(readU16(raw, off + 2));
        int sBase = off + 4;
        int qhBase = off + 16;
        int qlBase = off + 48;
        int is = 0;
        int u1 = 1;
        int u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            int sm0 = scaleMinK4(is, raw, sBase);
            float d1 = d * (sm0 & 0xFF);
            float m1 = dmin * ((sm0 >> 8) & 0xFF);
            int sm1 = scaleMinK4(is + 1, raw, sBase);
            float d2 = d * (sm1 & 0xFF);
            float m2 = dmin * ((sm1 >> 8) & 0xFF);
            for (int l = 0; l < 32; l++) {
                int ql = raw[qlBase + l] & 0xFF;
                int qh = raw[qhBase + l] & 0xFF;
                int v0 = (ql & 0xF) + ((qh & u1) != 0 ? 16 : 0);
                int v1 = (ql >> 4) + ((qh & u2) != 0 ? 16 : 0);
                dst[dstOff + j + l] = d1 * v0 - m1;
                dst[dstOff + j + l + 32] = d2 * v1 - m2;
            }
            qlBase += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }

    /** IQ4_NL: fp16 scale + 16 packed nibble bytes per 32-element block. */
    private static void dequantizeBlockIq4Nl(float[] dst, int dstOff, byte[] raw, int off) {
        float d = fp16ToFp32(readU16(raw, off));
        for (int j = 0; j < 16; j++) {
            int b = raw[off + 2 + j] & 0xFF;
            dst[dstOff + j] = d * KVALUES_IQ4NL[b & 0xF];
            dst[dstOff + 16 + j] = d * KVALUES_IQ4NL[b >> 4];
        }
    }

    private static float[] dequantizeIq4Nl(byte[] raw, int n) {
        float[] out = new float[n];
        for (int i = 0; i < n; i += QK4_NL) {
            int off = (i / QK4_NL) * 18;
            dequantizeBlockIq4Nl(out, i, raw, off);
        }
        return out;
    }

    private static void dequantizeBlockQ6_K(float[] dst, int dstOff, byte[] raw, int off) {
        int qlBase = off;
        int qhBase = off + 128;
        int scBase = off + 192;
        float d = fp16ToFp32(readU16(raw, off + 208));
        for (int half = 0; half < 2; half++) {
            int ql = qlBase + half * 64;
            int qh = qhBase + half * 32;
            int sc = scBase + half * 8;
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int qb = raw[qh + l] & 0xFF;
                int qll = raw[ql + l] & 0xFF;
                int qll32 = raw[ql + l + 32] & 0xFF;
                int q1 = ((qll & 0xF) | (((qb >> 0) & 3) << 4)) - 32;
                int q2 = ((qll32 & 0xF) | (((qb >> 2) & 3) << 4)) - 32;
                int q3 = ((qll >> 4) | (((qb >> 4) & 3) << 4)) - 32;
                int q4 = ((qll32 >> 4) | (((qb >> 6) & 3) << 4)) - 32;
                int base = half * 128 + l;
                dst[dstOff + base] = d * (byte) raw[sc + is] * q1;
                dst[dstOff + base + 32] = d * (byte) raw[sc + is + 2] * q2;
                dst[dstOff + base + 64] = d * (byte) raw[sc + is + 4] * q3;
                dst[dstOff + base + 96] = d * (byte) raw[sc + is + 6] * q4;
            }
        }
    }

    private static float[] dequantizeF16(byte[] raw, int n) {
        float[] out = new float[n];
        for (int i = 0; i < n; i++) {
            out[i] = fp16ToFp32(readU16(raw, i * 2));
        }
        return out;
    }

    /** BF16 (bfloat16) is the high 16 bits of an IEEE-754 F32. */
    public static float bf16ToFp32(int b) {
        return Float.intBitsToFloat((b & 0xFFFF) << 16);
    }

    private static float[] dequantizeBf16(byte[] raw, int n) {
        float[] out = new float[n];
        for (int i = 0; i < n; i++) {
            out[i] = bf16ToFp32(readU16(raw, i * 2));
        }
        return out;
    }

    private static void dequantizeBlockBf16(float[] dst, int dstOff, byte[] raw, int off) {
        for (int j = 0; j < QK; j++) {
            dst[dstOff + j] = bf16ToFp32(readU16(raw, off + j * 2));
        }
    }

    private static float[] dequantizeQ4_0(byte[] raw, int n) {
        float[] out = new float[n];
        int off = 0;
        for (int i = 0; i < n; i += QK) {
            float d = fp16ToFp32(readU16(raw, off));
            off += 2;
            for (int j = 0; j < QK / 2; j++) {
                int b = raw[off + j] & 0xFF;
                out[i + j] = (b & 0x0F) - 8;
                out[i + j + QK / 2] = (b >> 4) - 8;
            }
            for (int j = 0; j < QK; j++) {
                out[i + j] *= d;
            }
            off += QK / 2;
        }
        return out;
    }

    private static float[] dequantizeQ4_1(byte[] raw, int n) {
        float[] out = new float[n];
        int off = 0;
        for (int i = 0; i < n; i += QK) {
            float d = fp16ToFp32(readU16(raw, off));
            float m = fp16ToFp32(readU16(raw, off + 2));
            off += 4;
            for (int j = 0; j < QK / 2; j++) {
                int b = raw[off + j] & 0xFF;
                out[i + j] = (b & 0x0F) * d + m;
                out[i + j + QK / 2] = (b >> 4) * d + m;
            }
            off += QK / 2;
        }
        return out;
    }

    private static float[] dequantizeQ5_0(byte[] raw, int n) {
        float[] out = new float[n];
        int off = 0;
        for (int i = 0; i < n; i += QK) {
            float d = fp16ToFp32(readU16(raw, off));
            int qh = readU32(raw, off + 2);
            off += 6;
            for (int j = 0; j < QK / 2; j++) {
                int b = raw[off + j] & 0xFF;
                int x0 = ((b & 0x0F) | (((qh >> j) & 1) << 4)) - 16;
                int x1 = ((b >> 4) | (((qh >> (j + 16)) & 1) << 4)) - 16;
                out[i + j] = x0 * d;
                out[i + j + QK / 2] = x1 * d;
            }
            off += QK / 2;
        }
        return out;
    }

    private static float[] dequantizeQ5_1(byte[] raw, int n) {
        float[] out = new float[n];
        int off = 0;
        for (int i = 0; i < n; i += QK) {
            float d = fp16ToFp32(readU16(raw, off));
            float m = fp16ToFp32(readU16(raw, off + 2));
            int qh = readU32(raw, off + 4);
            off += 8;
            for (int j = 0; j < QK / 2; j++) {
                int b = raw[off + j] & 0xFF;
                int x0 = (b & 0x0F) | (((qh >> j) & 1) << 4);
                int x1 = (b >> 4) | (((qh >> (j + 16)) & 1) << 4);
                out[i + j] = x0 * d + m;
                out[i + j + QK / 2] = x1 * d + m;
            }
            off += QK / 2;
        }
        return out;
    }

    private static float[] dequantizeQ8_0(byte[] raw, int n) {
        float[] out = new float[n];
        int off = 0;
        for (int i = 0; i < n; i += QK) {
            float d = fp16ToFp32(readU16(raw, off));
            off += 2;
            for (int j = 0; j < QK; j++) {
                out[i + j] = (byte) raw[off + j] * d;
            }
            off += QK;
        }
        return out;
    }

    private static float[] dequantizeQ2_K(byte[] raw, int n) {
        float[] out = new float[n];
        int off = 0;
        for (int i = 0; i < n; i += QK_K) {
            dequantizeBlockQ2_K(out, i, raw, off);
            off += 84;
        }
        return out;
    }

    private static float[] dequantizeQ3_K(byte[] raw, int n) {
        float[] out = new float[n];
        int off = 0;
        for (int i = 0; i < n; i += QK_K) {
            dequantizeBlockQ3_K(out, i, raw, off);
            off += 110;
        }
        return out;
    }

    private static float[] dequantizeQ4_K(byte[] raw, int n) {
        float[] out = new float[n];
        int off = 0;
        for (int i = 0; i < n; i += QK_K) {
            float d = fp16ToFp32(readU16(raw, off));
            float dmin = fp16ToFp32(readU16(raw, off + 2));
            int sBase = off + 4;
            int qBase = off + 4 + 12;
            int is = 0;
            for (int j = 0; j < QK_K; j += 64) {
                int sm0 = scaleMinK4(is, raw, sBase);
                float d1 = d * (sm0 & 0xFF);
                float m1 = dmin * ((sm0 >> 8) & 0xFF);
                int sm1 = scaleMinK4(is + 1, raw, sBase);
                float d2 = d * (sm1 & 0xFF);
                float m2 = dmin * ((sm1 >> 8) & 0xFF);
                for (int l = 0; l < 32; l++) {
                    int b = raw[qBase + l] & 0xFF;
                    out[i + j + l] = d1 * (b & 0xF) - m1;
                    out[i + j + l + 32] = d2 * (b >> 4) - m2;
                }
                qBase += 32;
                is += 2;
            }
            off += 4 + 12 + QK_K / 2;
        }
        return out;
    }

    private static float[] dequantizeQ5_K(byte[] raw, int n) {
        float[] out = new float[n];
        int off = 0;
        for (int i = 0; i < n; i += QK_K) {
            float d = fp16ToFp32(readU16(raw, off));
            float dmin = fp16ToFp32(readU16(raw, off + 2));
            int sBase = off + 4;
            int qhBase = off + 4 + 12;
            int qlBase = off + 4 + 12 + QK_K / 8;
            int is = 0;
            int u1 = 1;
            int u2 = 2;
            for (int j = 0; j < QK_K; j += 64) {
                int sm0 = scaleMinK4(is, raw, sBase);
                float d1 = d * (sm0 & 0xFF);
                float m1 = dmin * ((sm0 >> 8) & 0xFF);
                int sm1 = scaleMinK4(is + 1, raw, sBase);
                float d2 = d * (sm1 & 0xFF);
                float m2 = dmin * ((sm1 >> 8) & 0xFF);
                for (int l = 0; l < 32; l++) {
                    int ql = raw[qlBase + l] & 0xFF;
                    int qh = raw[qhBase + l] & 0xFF;
                    int v0 = (ql & 0xF) + ((qh & u1) != 0 ? 16 : 0);
                    int v1 = (ql >> 4) + ((qh & u2) != 0 ? 16 : 0);
                    out[i + j + l] = d1 * v0 - m1;
                    out[i + j + l + 32] = d2 * v1 - m2;
                }
                qlBase += 32;
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
            off += 4 + 12 + QK_K / 8 + QK_K / 2;
        }
        return out;
    }

    private static float[] dequantizeQ6_K(byte[] raw, int n) {
        float[] out = new float[n];
        int off = 0;
        for (int i = 0; i < n; i += QK_K) {
            int qlBase = off;
            int qhBase = off + QK_K / 2;
            int scBase = off + QK_K / 2 + QK_K / 4;
            float d = fp16ToFp32(readU16(raw, off + QK_K / 2 + QK_K / 4 + QK_K / 16));
            for (int half = 0; half < 2; half++) {
                int ql = qlBase + half * 64;
                int qh = qhBase + half * 32;
                int sc = scBase + half * 8;
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int qb = raw[qh + l] & 0xFF;
                    int qll = raw[ql + l] & 0xFF;
                    int qll32 = raw[ql + l + 32] & 0xFF;
                    int q1 = ((qll & 0xF) | (((qb >> 0) & 3) << 4)) - 32;
                    int q2 = ((qll32 & 0xF) | (((qb >> 2) & 3) << 4)) - 32;
                    int q3 = ((qll >> 4) | (((qb >> 4) & 3) << 4)) - 32;
                    int q4 = ((qll32 >> 4) | (((qb >> 6) & 3) << 4)) - 32;
                    out[i + half * 128 + l] = d * (byte) raw[sc + is] * q1;
                    out[i + half * 128 + l + 32] = d * (byte) raw[sc + is + 2] * q2;
                    out[i + half * 128 + l + 64] = d * (byte) raw[sc + is + 4] * q3;
                    out[i + half * 128 + l + 96] = d * (byte) raw[sc + is + 6] * q4;
                }
            }
            off += QK_K / 2 + QK_K / 4 + QK_K / 16 + 2;
        }
        return out;
    }

    /**
     * Decodes one of the eight 6-bit scale/min pairs packed into the 12-byte
     * {@code scales} array of a Q4_K/Q5_K super-block. Returns {@code (m << 8) | d}.
     */
    public static int scaleMinK4(int j, byte[] raw, int base) {
        int d;
        int m;
        if (j < 4) {
            d = raw[base + j] & 63;
            m = raw[base + j + 4] & 63;
        } else {
            int qj4 = raw[base + j + 4] & 0xFF;
            d = (qj4 & 0xF) | (((raw[base + j - 4] & 0xFF) >> 6) << 4);
            m = (qj4 >> 4) | (((raw[base + j] & 0xFF) >> 6) << 4);
        }
        return (m << 8) | d;
    }

    /**
     * IEEE 754 binary16 to binary32 conversion, ported exactly from
     * llama.cpp {@code ggml_half_to_bits} (including subnormals, Inf and NaN).
     */
    public static float fp16ToFp32(int h) {
        int sign = (h & 0x8000) << 16;
        int exponent = (h >> 10) & 0x1F;
        int mantissa = h & 0x3FF;
        int bits;
        if (exponent == 0) {
            if (mantissa == 0) {
                bits = sign;
            } else {
                // Subnormal: value = mantissa * 2^-24. Normalise the mantissa so the
                // leading 1 sits at bit 10, tracking the exponent accordingly.
                int e = 1;
                while ((mantissa & 0x400) == 0) {
                    mantissa <<= 1;
                    e--;
                }
                mantissa &= 0x3FF;
                bits = sign | ((e + 127 - 15) << 23) | (mantissa << 13);
            }
        } else if (exponent == 31) {
            bits = sign | 0x7F800000 | (mantissa << 13);
        } else {
            bits = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
        }
        return Float.intBitsToFloat(bits);
    }

    private static int readU16(byte[] raw, int off) {
        return (raw[off] & 0xFF) | ((raw[off + 1] & 0xFF) << 8);
    }

    private static int readU32(byte[] raw, int off) {
        return (raw[off] & 0xFF)
                | ((raw[off + 1] & 0xFF) << 8)
                | ((raw[off + 2] & 0xFF) << 16)
                | ((raw[off + 3] & 0xFF) << 24);
    }
}
