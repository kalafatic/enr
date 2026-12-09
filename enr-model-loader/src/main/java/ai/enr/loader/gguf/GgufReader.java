package ai.enr.loader.gguf;

import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.io.EndianIO;
import ai.enr.core.tensor.DType;
import ai.enr.loader.api.Architecture;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.api.LoadException;
import ai.enr.loader.api.ModelFormat;
import ai.enr.loader.api.TensorEntry;
import ai.enr.loader.api.TensorStore;
import ai.enr.loader.api.TensorStores;
import ai.enr.loader.api.TokenizerInfo;

import java.io.BufferedInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * GGUF v2/v3 reader for Darwin Forge exported models (llama architecture family).
 *
 * Tensor layout conventions (empirically verified against llama.cpp execution
 * of the real evo.gguf / tiny-evo.gguf exports):
 *   - token_embd.weight [d_model, vocab]: canonical = flat reshaped to [vocab, d_model]
 *   - all other 2D weights [d0, d1]: canonical = flat reshaped to [d1, d0], transposed
 *   - 1D norm weights: as-is
 */
public final class GgufReader {

    public LoadedModel read(Path path, boolean verifyChecksums) throws LoadException {
        try (InputStream fis = Files.newInputStream(path);
             BufferedInputStream bis = new BufferedInputStream(fis, 1 << 16)) {
            LittleEndian in = new LittleEndian(bis);

            int magic = in.readInt();
            if (magic != 0x46554747) { // "GGUF" little-endian
                throw new LoadException("Not a GGUF file (bad magic): " + path);
            }
            int version = in.readInt();
            if (version < 2 || version > 3) {
                throw new LoadException("Unsupported GGUF version " + version + " (supported: 2, 3)");
            }
            long tensorCount = in.readLong();
            long kvCount = in.readLong();
            if (tensorCount < 0 || tensorCount > 1_000_000 || kvCount < 0 || kvCount > 1_000_000) {
                throw new LoadException("GGUF header counts out of range: tensors=" + tensorCount + ", kv=" + kvCount);
            }

            Map<String, Object> kv = new LinkedHashMap<>();
            for (long i = 0; i < kvCount; i++) {
                String key = in.readString();
                int type = in.readInt();
                Object value = readValue(in, type);
                kv.put(key, value);
            }

            String archFamily = kvString(kv, "general.architecture", "unknown");
            String prefix = metadataPrefix(archFamily);
            if (prefix == null) {
                throw new LoadException("Unsupported GGUF architecture family: '" + archFamily
                        + "' (supported: " + supportedFamilies() + ")");
            }

            Architecture architecture = parseArchitecture(kv, prefix, archFamily);
            TokenizerInfo tokenizer = parseTokenizer(kv, prefix);

            record TensorInfo(String name, long[] dims, int ggmlType, long offset) {
            }
            List<TensorInfo> infos = new ArrayList<>();
            for (long i = 0; i < tensorCount; i++) {
                String name = in.readString();
                int nDims = in.readInt();
                if (nDims < 1 || nDims > 8) {
                    throw new LoadException("GGUF tensor " + name + " has invalid dim count " + nDims);
                }
                long[] dims = new long[nDims];
                for (int d = 0; d < nDims; d++) {
                    dims[d] = in.readLong();
                }
                int ggmlType = in.readInt();
                long offset = in.readLong();
                infos.add(new TensorInfo(name, dims, ggmlType, offset));
            }

            // Tied embeddings: llama-family models without a separate
            // output.weight reuse token_embd.weight for the output projection.
            boolean hasOutputWeight = false;
            for (TensorInfo info : infos) {
                if ("output.weight".equals(info.name())) {
                    hasOutputWeight = true;
                    break;
                }
            }
            if (!hasOutputWeight) {
                architecture.embeddingTied(true);
            }

            long alignment = kvLong(kv, "general.alignment", 32);
            long tensorDataSectionStart = alignUp(in.position(), alignment);
            long fileSize = Files.size(path);

            List<TensorEntry> tensors = new ArrayList<>();
            for (int i = 0; i < infos.size(); i++) {
                TensorInfo info = infos.get(i);
                long elementCount = 1;
                for (long d : info.dims) {
                    elementCount *= d;
                }
                int ggmlType = info.ggmlType;
                DType dtype;
                long uncompressedSize;
                long compressedSize;
                if (ggmlType == GgufQuant.GGML_TYPE_F32) {
                    dtype = DType.F32;
                    uncompressedSize = elementCount * 4L;
                    compressedSize = uncompressedSize;
                } else if (GgufQuant.isSupported(ggmlType)) {
                    // Half-precision or block-quantized tensor: dequantized lazily to F32.
                    dtype = DType.F32;
                    uncompressedSize = elementCount * 4L;
                    compressedSize = GgufQuant.rowSizeBytes(ggmlType, elementCount);
                } else {
                    throw new LoadException("Tensor " + info.name + " uses unsupported GGML type " + ggmlType);
                }
                long dataOffset = tensorDataSectionStart + info.offset;
                if (dataOffset < 0 || dataOffset >= fileSize) {
                    throw new LoadException("GGUF tensor " + info.name + " has invalid data offset " + dataOffset);
                }

                String canonicalName = info.name;
                long[] canonicalShape = canonicalShape(info.name, info.dims);
                boolean transpose = needsTranspose(info.name, info.dims);

                TensorStore store;
                if (ggmlType == GgufQuant.GGML_TYPE_F32) {
                    store = TensorStores.mmapLittleEndian(path, dataOffset, elementCount,
                            TensorStores.DTypeLe.F32);
                    if (transpose) {
                        store = TensorStores.transpose(store, info.dims[1], info.dims[0]);
                    }
                } else if (info.dims.length == 2) {
                    // Quantized 2D weight: keep packed, laid out [dims[1]][dims[0]]
                    // (output-major), consumed directly by the quantized matmul.
                    store = TensorStores.quantized(path, dataOffset, ggmlType, elementCount,
                            (int) info.dims[1], (int) info.dims[0], transpose);
                } else {
                    final int type = ggmlType;
                    final long offset = dataOffset;
                    final long count = elementCount;
                    store = TensorStores.lazy(() -> GgufQuant.readAndDequantize(path, offset, type, count));
                }
                TensorEntry entry = new TensorEntry(i, canonicalName, dtype, canonicalShape, 0,
                        dataOffset, compressedSize, uncompressedSize, 0, "", store);
                tensors.add(entry);

                if (verifyChecksums && ggmlType == GgufQuant.GGML_TYPE_F32) {
                    entry.loadFloats();
                }
            }

            architecture.validate();
            String name = kvString(kv, "general.name", fileNameOf(path));
            ModelFormat format = version == 3 ? ModelFormat.GGUF_V3 : ModelFormat.GGUF_V2;
            return new LoadedModel(format, String.valueOf(version), name, 0, "",
                    architecture, tokenizer, Map.of("gguf_version", String.valueOf(version)), tensors);
        } catch (LoadException e) {
            throw e;
        } catch (IOException e) {
            throw new LoadException("Failed to read GGUF file " + path + ": " + e.getMessage(), e);
        }
    }

    private static String fileNameOf(Path path) {
        String file = path.getFileName().toString();
        int dot = file.lastIndexOf('.');
        return dot > 0 ? file.substring(0, dot) : file;
    }

    /**
     * Returns the canonical (EVO-layout) shape for a GGUF tensor.
     * token_embd: [vocab, d_model]; everything else keeps dims order but data is transposed.
     */
    private long[] canonicalShape(String name, long[] dims) {
        if ("token_embd.weight".equals(name) && dims.length == 2) {
            return new long[]{dims[1], dims[0]};
        }
        return dims.clone();
    }

    private boolean needsTranspose(String name, long[] dims) {
        if (dims.length != 2) {
            return false;
        }
        return !"token_embd.weight".equals(name);
    }

    /**
     * Metadata key prefix for "llama-layout" families — RMSNorm + SwiGLU FFN +
     * interleaved RoPE with the canonical {@code token_embd / blk.N.attn_* /
     * blk.N.ffn_* / output_norm} tensor names. These families share the same
     * transformer executor and differ only in their metadata namespace and
     * per-model hyperparameters. Returns {@code null} for unsupported families.
     */
    private static String metadataPrefix(String family) {
        return switch (family) {
            case "llama", "mistral", "stablelm" -> "llama"; // reuse llama.* keys
            case "qwen2", "qwen3", "yi", "internlm2" -> family;
            default -> null;
        };
    }

    private static String supportedFamilies() {
        return "llama, mistral, stablelm, qwen2, qwen3, yi, internlm2";
    }

    private Architecture parseArchitecture(Map<String, Object> kv, String prefix, String family)
            throws LoadException {
        int vocabSize = (int) kvLong(kv, prefix + ".vocab_size", 0);
        if (vocabSize <= 0) {
            // Some real-world exports (e.g. Ollama library models) omit
            // <arch>.vocab_size; the vocabulary length is authoritative.
            Object tokens = kv.get("tokenizer.ggml.tokens");
            if (tokens instanceof List<?> list) {
                vocabSize = list.size();
            }
        }
        int dModel = (int) kvLong(kv, prefix + ".embedding_length", 0);
        int dff = (int) kvLong(kv, prefix + ".feed_forward_length", 0);
        int numBlocks = (int) kvLong(kv, prefix + ".block_count", 0);
        int numHeads = (int) kvLong(kv, prefix + ".attention.head_count", 0);
        int numKvHeads = (int) kvLong(kv, prefix + ".attention.head_count_kv", numHeads);
        int context = (int) kvLong(kv, prefix + ".context_length", 0);
        float normEps = (float) kvDouble(kv, prefix + ".attention.layer_norm_rms_epsilon", 1e-5);
        float ropeTheta = (float) kvDouble(kv, prefix + ".rope.freq_base", 10000.0);
        long ropeDim = kvLong(kv, prefix + ".rope.dimension_count", 0);

        if (vocabSize <= 0 || dModel <= 0 || numHeads <= 0) {
            throw new LoadException("GGUF metadata missing required " + prefix + ".* architecture fields");
        }
        Architecture arch = new Architecture()
                .family(family)
                .vocabSize(vocabSize)
                .dModel(dModel)
                .numHeads(numHeads)
                .numKvHeads(numKvHeads)
                .numBlocks(numBlocks)
                .dff(dff)
                .maxSeqLen(context > 0 ? context : 2048)
                .normType("rms_norm")
                .normEps(normEps)
                .activationType("swiglu")
                .positionalEncoding("rope")
                .ropeTheta(ropeTheta);
        if (ropeDim > 0) {
            arch.ropeDim((int) ropeDim);
        }
        // Linear RoPE scaling (legacy key + the newer scaling.factor form).
        // freq_scale = 1/factor; e.g. deepseek-coder scale_linear=4 => 0.25.
        float ropeScale = (float) kvDouble(kv, prefix + ".rope.scale_linear", 0.0);
        if (ropeScale <= 0.0f) {
            ropeScale = (float) kvDouble(kv, prefix + ".rope.scaling.factor", 0.0);
        }
        if (ropeScale > 0.0f) {
            arch.ropeFreqScale(1.0f / ropeScale);
        }
        return arch;
    }

    private TokenizerInfo parseTokenizer(Map<String, Object> kv, String prefix) {
        TokenizerInfo tok = new TokenizerInfo().type("BPE");
        int vocabSize = (int) kvLong(kv, prefix + ".vocab_size", 0);
        Object tokenListObj = kv.get("tokenizer.ggml.tokens");
        if (vocabSize <= 0 && tokenListObj instanceof List<?> tokensList) {
            vocabSize = tokensList.size();
        }
        tok.vocabSize(vocabSize);
        tok.bosTokenId((int) kvLong(kv, "tokenizer.ggml.bos_token_id", 1));
        tok.eosTokenId((int) kvLong(kv, "tokenizer.ggml.eos_token_id", 2));
        tok.unkTokenId((int) kvLong(kv, "tokenizer.ggml.unknown_token_id", 0));
        tok.padTokenId((int) kvLong(kv, "tokenizer.ggml.padding_token_id", 0));
        tok.chatTemplate(kvString(kv, "tokenizer.chat_template", ""));

        Object tokensObj = kv.get("tokenizer.ggml.tokens");
        if (tokensObj instanceof List<?> tokens) {
            for (int i = 0; i < tokens.size(); i++) {
                Object t = tokens.get(i);
                if (t instanceof String s) {
                    tok.addToken(s, i);
                }
            }
        }

        Object mergesObj = kv.get("tokenizer.ggml.merges");
        if (mergesObj instanceof List<?> mergesList) {
            for (Object m : mergesList) {
                if (m instanceof String s) {
                    tok.addMerge(s);
                }
            }
        }
        Object tokenTypeObj = kv.get("tokenizer.ggml.token_type");
        if (tokenTypeObj instanceof List<?> typeList) {
            byte[] types = new byte[typeList.size()];
            for (int i = 0; i < typeList.size(); i++) {
                Object t = typeList.get(i);
                types[i] = (byte) (t instanceof Number n ? n.longValue() : 1);
            }
            tok.tokenTypes(types);
        }

        tok.ensureSpecialTokens();
        return tok;
    }

    private Object readValue(LittleEndian in, int type) throws IOException, LoadException {
        return switch (type) {
            case 0, 1 -> (long) in.readUnsignedByteOrByte(type);
            case 2, 3 -> (long) in.readUnsignedShortOrShort(type);
            case 4, 5 -> (long) in.readUnsignedIntOrInt(type);
            case 6 -> in.readFloat();
            case 7 -> in.readBoolean();
            case 8 -> in.readString();
            case 9 -> {
                int elementType = in.readInt();
                long length = in.readLong();
                if (length < 0 || length > 1_000_000) {
                    throw new LoadException("GGUF array length out of range: " + length);
                }
                List<Object> array = new ArrayList<>((int) length);
                for (long i = 0; i < length; i++) {
                    array.add(readValue(in, elementType));
                }
                yield array;
            }
            case 10, 11 -> in.readLong();
            case 12 -> in.readDouble();
            default -> throw new LoadException("Unsupported GGUF metadata value type " + type);
        };
    }

    private String kvString(Map<String, Object> kv, String key, String defaultValue) {
        Object v = kv.get(key);
        return v instanceof String s ? s : defaultValue;
    }

    private long kvLong(Map<String, Object> kv, String key, long defaultValue) {
        Object v = kv.get(key);
        if (v instanceof Number n) {
            return n.longValue();
        }
        if (v instanceof Boolean b) {
            return b ? 1 : 0;
        }
        return defaultValue;
    }

    private double kvDouble(Map<String, Object> kv, String key, double defaultValue) {
        Object v = kv.get(key);
        if (v instanceof Number n) {
            return n.doubleValue();
        }
        return defaultValue;
    }

    private static long alignUp(long value, long alignment) {
        if (alignment <= 0) {
            return value;
        }
        return (value + alignment - 1) / alignment * alignment;
    }

    private static final class LittleEndian {
        private final InputStream in;
        private long position;

        LittleEndian(InputStream in) {
            this.in = in;
        }

        long position() {
            return position;
        }

        int readInt() throws IOException {
            byte[] b = in.readNBytes(4);
            if (b.length != 4) {
                throw new IOException("Unexpected EOF");
            }
            position += 4;
            return EndianIO.readLittleEndianInt(b, 0);
        }

        long readLong() throws IOException {
            byte[] b = in.readNBytes(8);
            if (b.length != 8) {
                throw new IOException("Unexpected EOF");
            }
            position += 8;
            return EndianIO.readLittleEndianLong(b, 0);
        }

        float readFloat() throws IOException {
            return Float.intBitsToFloat(readInt());
        }

        double readDouble() throws IOException {
            return Double.longBitsToDouble(readLong());
        }

        boolean readBoolean() throws IOException {
            int v = in.read();
            if (v < 0) {
                throw new IOException("Unexpected EOF");
            }
            position++;
            return v != 0;
        }

        String readString() throws IOException {
            long len = readLong();
            if (len < 0 || len > (1 << 30)) {
                throw new IOException("Invalid GGUF string length: " + len);
            }
            byte[] bytes = in.readNBytes((int) len);
            if (bytes.length != len) {
                throw new IOException("Unexpected EOF in GGUF string");
            }
            position += len;
            return new String(bytes, StandardCharsets.UTF_8);
        }

        long readUnsignedByteOrByte(int type) throws IOException {
            int v = in.read();
            if (v < 0) {
                throw new IOException("Unexpected EOF");
            }
            position++;
            return type == 0 ? v : (byte) v;
        }

        long readUnsignedShortOrShort(int type) throws IOException {
            byte[] b = in.readNBytes(2);
            if (b.length != 2) {
                throw new IOException("Unexpected EOF");
            }
            position += 2;
            int v = EndianIO.readLittleEndianInt(new byte[]{b[0], b[1], 0, 0}, 0);
            return type == 2 ? v : (short) v;
        }

        long readUnsignedIntOrInt(int type) throws IOException {
            int v = readInt();
            return type == 4 ? Integer.toUnsignedLong(v) : v;
        }
    }
}
