package ai.enr.manager.store;

import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;

import java.io.BufferedInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Lightweight GGUF v2/v3 header reader used to validate a downloaded or
 * imported GGUF and to extract display metadata (architecture, parameter
 * count, context length and file type) without loading the full model. It
 * mirrors the header layout consumed by {@code ai.enr.loader.gguf.GgufReader}
 * and rejects files that are not well-formed GGUFs, so a corrupt or truncated
 * artifact is caught at registration time rather than at first inference.
 */
public final class GgufInspector {

    private static final int MAGIC = 0x46554747; // "GGUF" little-endian

    private GgufInspector() {
    }

    /**
     * Validates the GGUF header and returns the extracted metadata. Throws
     * {@link IOException} when {@code file} is not a readable GGUF v2/v3.
     */
    public static JsonObject inspect(Path file) throws IOException {
        try (InputStream fis = Files.newInputStream(file);
             BufferedInputStream bis = new BufferedInputStream(fis, 1 << 14)) {
            LittleEndian in = new LittleEndian(bis);
            int magic = in.readInt();
            if (magic != MAGIC) {
                throw new IOException("Not a GGUF file (bad magic): " + file);
            }
            int version = in.readInt();
            if (version < 2 || version > 3) {
                throw new IOException("Unsupported GGUF version " + version
                        + " (supported: 2, 3)");
            }
            long tensorCount = in.readLong();
            long kvCount = in.readLong();
            if (tensorCount < 0 || tensorCount > 1_000_000
                    || kvCount < 0 || kvCount > 1_000_000) {
                throw new IOException("GGUF header counts out of range: tensors="
                        + tensorCount + ", kv=" + kvCount);
            }
            Map<String, Object> kv = new LinkedHashMap<>();
            for (long i = 0; i < kvCount; i++) {
                String key = in.readString();
                if (key.isEmpty()) {
                    throw new IOException("GGUF metadata key " + i + " is empty");
                }
                if (kv.containsKey(key)) {
                    throw new IOException("Duplicate GGUF metadata key: " + key);
                }
                int type = in.readInt();
                kv.put(key, readValue(in, type));
            }
            long totalElements = 0;
            int dominantType = -1;
            int dominantCount = 0;
            Map<Integer, Integer> typeCounts = new LinkedHashMap<>();
            Map<Integer, Integer> allTypeCounts = new LinkedHashMap<>();
            Map<Integer, Integer> matrixTypeCounts = new LinkedHashMap<>();
            Set<Integer> unsupportedTypes = new java.util.TreeSet<>();
            Set<String> tensorNames = new HashSet<>();
            for (long i = 0; i < tensorCount; i++) {
                String name = in.readString();
                if (name.isEmpty()) {
                    throw new IOException("GGUF tensor " + i + " has an empty name");
                }
                if (!tensorNames.add(name)) {
                    throw new IOException("Duplicate GGUF tensor name: " + name);
                }
                int nDims = in.readInt();
                if (nDims < 1 || nDims > 8) {
                    throw new IOException("GGUF tensor " + name + " has invalid dim count " + nDims);
                }
                long elements = 1;
                for (int d = 0; d < nDims; d++) {
                    long dim = in.readLong();
                    if (dim <= 0) {
                        throw new IOException("GGUF tensor " + name
                                + " has non-positive dimension " + dim);
                    }
                    if (elements > Long.MAX_VALUE / dim) {
                        throw new IOException("GGUF tensor " + name + " element count overflows");
                    }
                    elements *= dim;
                }
                if (totalElements > Long.MAX_VALUE - elements) {
                    throw new IOException("GGUF total element count overflows");
                }
                int ggmlType = in.readInt();
                long offset = in.readLong(); // offset
                if (offset < 0) {
                    throw new IOException("GGUF tensor " + name + " has negative offset " + offset);
                }
                totalElements += elements;
                allTypeCounts.merge(ggmlType, 1, Integer::sum);
                if (nDims >= 2) {
                    matrixTypeCounts.merge(ggmlType, 1, Integer::sum);
                }
                if (ggmlType != GgufQuant.GGML_TYPE_F32 && !GgufQuant.isSupported(ggmlType)) {
                    unsupportedTypes.add(ggmlType);
                }
                if (ggmlType != GgufQuant.GGML_TYPE_F32) {
                    int count = typeCounts.merge(ggmlType, 1, Integer::sum);
                    if (count > dominantCount) {
                        dominantCount = count;
                        dominantType = ggmlType;
                    }
                }
            }
            return toJson(kv, version, tensorCount, totalElements, dominantType,
                    allTypeCounts, matrixTypeCounts, unsupportedTypes);
        }
    }

    private static JsonObject toJson(Map<String, Object> kv, int version, long tensorCount,
                                     long totalElements, int dominantType,
                                     Map<Integer, Integer> allTypeCounts,
                                     Map<Integer, Integer> matrixTypeCounts,
                                     Set<Integer> unsupportedTypes) {
        String architecture = kvString(kv, "general.architecture");
        String prefix = metadataPrefix(architecture);
        long contextLength = kvLong(kv, prefix + ".context_length",
                kvLong(kv, "general.context_length", 0));
        long parameterCount = kvLong(kv, "general.parameter_count", totalElements);
        long embeddingLength = kvLong(kv, prefix + ".embedding_length", 0);
        long headCount = kvLong(kv, prefix + ".attention.head_count", 0);
        long kvHeadCount = kvLong(kv, prefix + ".attention.head_count_kv", headCount);
        long blockCount = kvLong(kv, prefix + ".block_count", 0);
        long feedForwardLength = kvLong(kv, prefix + ".feed_forward_length", 0);
        long vocabSize = kvLong(kv, prefix + ".vocab_size", 0);

        JsonObject meta = new JsonObject();
        meta.put("architecture", architecture);
        meta.put("parameter_count", parameterCount);
        meta.put("context_length", contextLength);
        // Dominant non-F32 tensor type when present; otherwise fall back to the
        // metadata file_type (e.g. an all-F32 model reports "F32").
        int quantType = dominantType >= 0 ? dominantType : (int) kvLong(kv, "general.file_type", -1);
        meta.put("file_type", fileTypeLabel(quantType));
        meta.put("gguf_version", version);
        meta.put("tensor_count", tensorCount);
        meta.put("embedding_length", embeddingLength);
        meta.put("head_count", headCount);
        meta.put("head_count_kv", kvHeadCount);
        meta.put("block_count", blockCount);
        meta.put("feed_forward_length", feedForwardLength);
        meta.put("vocab_size", vocabSize);
        JsonObject allTypes = new JsonObject();
        for (Map.Entry<Integer, Integer> e : allTypeCounts.entrySet()) {
            allTypes.put(fileTypeLabel(e.getKey()), e.getValue());
        }
        meta.put("tensor_types", allTypes);
        JsonObject matrixTypes = new JsonObject();
        for (Map.Entry<Integer, Integer> e : matrixTypeCounts.entrySet()) {
            matrixTypes.put(fileTypeLabel(e.getKey()), e.getValue());
        }
        meta.put("matrix_weight_types", matrixTypes);
        JsonArray unsupported = new JsonArray();
        for (Integer type : unsupportedTypes) {
            unsupported.add(fileTypeLabel(type));
        }
        meta.put("unsupported_tensor_types", unsupported);
        return meta;
    }

    /**
     * Metadata key prefix for the supported transformer families. Matches the
     * prefixing rules in {@code GgufReader}: llama-layout families share the
     * {@code llama.*} namespace; the Qwen/Yi families keep their own.
     */
    private static String metadataPrefix(String family) {
        return switch (family == null ? "" : family) {
            case "llama", "mistral", "stablelm" -> "llama";
            case "qwen2", "qwen3", "yi", "internlm2" -> family;
            default -> family == null ? "general" : family;
        };
    }

    private static String fileTypeLabel(long fileType) {
        return switch ((int) fileType) {
            case GgufQuant.GGML_TYPE_F32 -> "F32";
            case GgufQuant.GGML_TYPE_F16 -> "F16";
            case GgufQuant.GGML_TYPE_Q4_0 -> "Q4_0";
            case GgufQuant.GGML_TYPE_Q4_1 -> "Q4_1";
            case GgufQuant.GGML_TYPE_Q5_0 -> "Q5_0";
            case GgufQuant.GGML_TYPE_Q5_1 -> "Q5_1";
            case GgufQuant.GGML_TYPE_Q8_0 -> "Q8_0";
            case GgufQuant.GGML_TYPE_Q2_K -> "Q2_K";
            case GgufQuant.GGML_TYPE_Q3_K -> "Q3_K";
            case GgufQuant.GGML_TYPE_Q4_K -> "Q4_K";
            case GgufQuant.GGML_TYPE_Q5_K -> "Q5_K";
            case GgufQuant.GGML_TYPE_Q6_K -> "Q6_K";
            case GgufQuant.GGML_TYPE_IQ4_NL -> "IQ4_NL";
            case GgufQuant.GGML_TYPE_BF16 -> "BF16";
            default -> fileType >= 0 ? "type-" + fileType : "";
        };
    }

    private static Object readValue(LittleEndian in, int type) throws IOException {
        return switch (type) {
            case 0 -> (long) in.readUnsignedByte();
            case 1 -> (long) in.readSignedByte();
            case 2 -> (long) in.readUnsignedShort();
            case 3 -> (long) in.readSignedShort();
            case 4 -> (long) in.readUnsignedInt();
            case 5 -> (long) in.readSignedInt();
            case 6 -> in.readFloat();
            case 7 -> (long) in.readUnsignedByte() != 0 ? Boolean.TRUE : Boolean.FALSE;
            case 8 -> in.readString();
            case 9 -> {
                int elementType = in.readInt();
                long length = in.readLong();
                if (length < 0 || length > 1_000_000) {
                    throw new IOException("GGUF array length out of range: " + length);
                }
                List<Object> array = new ArrayList<>((int) length);
                for (long i = 0; i < length; i++) {
                    array.add(readValue(in, elementType));
                }
                yield array;
            }
            case 10, 11 -> in.readLong();
            case 12 -> in.readDouble();
            default -> throw new IOException("Unsupported GGUF metadata value type " + type);
        };
    }

    private static String kvString(Map<String, Object> kv, String key) {
        Object v = kv.get(key);
        return v instanceof String s ? s : "";
    }

    private static long kvLong(Map<String, Object> kv, String key, long defaultValue) {
        Object v = kv.get(key);
        if (v instanceof Number n) {
            return n.longValue();
        }
        if (v instanceof Boolean b) {
            return b ? 1 : 0;
        }
        return defaultValue;
    }

    /** Little-endian byte reader matching the GGUF wire format. */
    private static final class LittleEndian {
        private final InputStream in;

        LittleEndian(InputStream in) {
            this.in = in;
        }

        int readInt() throws IOException {
            int b0 = in.read();
            int b1 = in.read();
            int b2 = in.read();
            int b3 = in.read();
            if ((b0 | b1 | b2 | b3) < 0) {
                throw new IOException("Unexpected end of GGUF header");
            }
            return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }

        long readLong() throws IOException {
            long lo = readInt() & 0xFFFFFFFFL;
            long hi = readInt() & 0xFFFFFFFFL;
            return lo | (hi << 32);
        }

        int readUnsignedByte() throws IOException {
            int v = in.read();
            if (v < 0) {
                throw new IOException("Unexpected end of GGUF header");
            }
            return v;
        }

        int readSignedByte() throws IOException {
            return (byte) readUnsignedByte();
        }

        int readUnsignedShort() throws IOException {
            int b0 = readUnsignedByte();
            int b1 = readUnsignedByte();
            return b0 | (b1 << 8);
        }

        int readSignedShort() throws IOException {
            return (short) readUnsignedShort();
        }

        long readUnsignedInt() throws IOException {
            return readInt() & 0xFFFFFFFFL;
        }

        int readSignedInt() throws IOException {
            return readInt();
        }

        float readFloat() throws IOException {
            return Float.intBitsToFloat(readInt());
        }

        double readDouble() throws IOException {
            return Double.longBitsToDouble(readLong());
        }

        String readString() throws IOException {
            long len = readLong();
            if (len < 0 || len > 1 << 30) {
                throw new IOException("Invalid GGUF string length: " + len);
            }
            byte[] bytes = new byte[(int) len];
            int read = 0;
            while (read < bytes.length) {
                int n = in.read(bytes, read, bytes.length - read);
                if (n < 0) {
                    throw new IOException("Unexpected end of GGUF header");
                }
                read += n;
            }
            return new String(bytes, java.nio.charset.StandardCharsets.UTF_8);
        }
    }
}
