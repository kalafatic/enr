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
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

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

    /** Raw GGUF metadata + tensor names, for architecture introspection before execution. */
    public record GgufMetadata(Map<String, Object> kv, List<String> tensorNames) {
    }

    /**
     * Reads only the GGUF header (metadata + tensor names) without applying the
     * execution-support gate. Architecture adapters use this to recognize and
     * describe a model before deciding whether it is executable.
     */
    public GgufMetadata inspect(Path path) throws LoadException {
        try (InputStream fis = Files.newInputStream(path);
             BufferedInputStream bis = new BufferedInputStream(fis, 1 << 16)) {
            LittleEndian in = new LittleEndian(bis);
            int magic = in.readInt();
            if (magic != 0x46554747) {
                throw new LoadException("Not a GGUF file (bad magic): " + path);
            }
            int version = in.readInt();
            if (version < 2 || version > 3) {
                throw new LoadException("Unsupported GGUF version " + version);
            }
            long tensorCount = in.readLong();
            long kvCount = in.readLong();
            validateHeaderCounts(tensorCount, kvCount);
            Map<String, Object> kv = new LinkedHashMap<>();
            for (long i = 0; i < kvCount; i++) {
                String key = in.readString();
                if (key.isEmpty()) {
                    throw new LoadException("GGUF metadata key " + i + " is empty");
                }
                if (kv.containsKey(key)) {
                    throw new LoadException("Duplicate GGUF metadata key: " + key);
                }
                int type = in.readInt();
                kv.put(key, readValue(in, type));
            }
            List<String> names = new ArrayList<>();
            Set<String> seenNames = new HashSet<>();
            for (long i = 0; i < tensorCount; i++) {
                String name = in.readString();
                if (name.isEmpty()) {
                    throw new LoadException("GGUF tensor " + i + " has an empty name");
                }
                if (!seenNames.add(name)) {
                    throw new LoadException("Duplicate GGUF tensor name: " + name);
                }
                int nDims = in.readInt();
                if (nDims < 1 || nDims > 8) {
                    throw new LoadException("GGUF tensor " + name + " has invalid dim count " + nDims);
                }
                long elements = 1L;
                for (int d = 0; d < nDims; d++) {
                    long dim = in.readLong();
                    if (dim <= 0) {
                        throw new LoadException("GGUF tensor " + name + " has non-positive dimension " + dim);
                    }
                    elements = checkedElementCount(elements, dim, name);
                }
                in.readInt();  // ggml type
                in.readLong(); // offset
                names.add(name);
            }
            return new GgufMetadata(kv, names);
        } catch (IOException e) {
            throw new LoadException("Failed to inspect GGUF " + path + ": " + e.getMessage(), e);
        }
    }

    /** One tensor's location within a (possibly split) GGUF file set. */
    private record TensorInfo(String name, long[] dims, int ggmlType, long offset,
                              Path shardPath, long shardDataStart, long shardFileSize) {
    }

    /** Parsed header (metadata + tensor infos) of a single GGUF file. */
    private record HeaderRead(Map<String, Object> kv, List<TensorInfo> infos, int version,
                              long alignment, int splitNo, int splitCount, int splitTensorsCount) {
    }

    /**
     * Reads one GGUF file's metadata and tensor-info table and computes its
     * tensor data section start and file size. Used for the first file and,
     * when {@code split.count > 1}, for every additional shard.
     */
    private HeaderRead readFileHeader(Path path) throws LoadException, IOException {
        try (InputStream fis = Files.newInputStream(path);
             BufferedInputStream bis = new BufferedInputStream(fis, 1 << 16)) {
            LittleEndian in = new LittleEndian(bis);
            int magic = in.readInt();
            if (magic != 0x46554747) { // "GGUF" little-endian
                throw new LoadException("Not a GGUF file (bad magic): " + path);
            }
            int version = in.readInt();
            if (version < 2 || version > 3) {
                throw new LoadException("Unsupported GGUF version " + version
                        + " (supported: 2, 3): " + path);
            }
            long tensorCount = in.readLong();
            long kvCount = in.readLong();
            validateHeaderCounts(tensorCount, kvCount);

            Map<String, Object> kv = new LinkedHashMap<>();
            for (long i = 0; i < kvCount; i++) {
                String key = in.readString();
                if (key.isEmpty()) {
                    throw new LoadException("GGUF metadata key " + i + " is empty");
                }
                if (kv.containsKey(key)) {
                    throw new LoadException("Duplicate GGUF metadata key: " + key);
                }
                int type = in.readInt();
                kv.put(key, readValue(in, type));
            }

            long alignment = kvLong(kv, "general.alignment", 32);
            if (alignment <= 0 || (alignment & (alignment - 1)) != 0) {
                throw new LoadException("Invalid GGUF alignment " + alignment
                        + " (must be a positive power of two)");
            }

            List<TensorInfo> infos = new ArrayList<>((int) tensorCount);
            Set<String> tensorNames = new HashSet<>();
            for (long i = 0; i < tensorCount; i++) {
                String name = in.readString();
                if (name.isEmpty()) {
                    throw new LoadException("GGUF tensor " + i + " has an empty name");
                }
                if (!tensorNames.add(name)) {
                    throw new LoadException("Duplicate GGUF tensor name: " + name);
                }
                int nDims = in.readInt();
                if (nDims < 1 || nDims > 8) {
                    throw new LoadException("GGUF tensor " + name + " has invalid dim count " + nDims);
                }
                long[] dims = new long[nDims];
                long elements = 1L;
                for (int d = 0; d < nDims; d++) {
                    dims[d] = in.readLong();
                    if (dims[d] <= 0) {
                        throw new LoadException("GGUF tensor " + name
                                + " has non-positive dimension " + dims[d]);
                    }
                    elements = checkedElementCount(elements, dims[d], name);
                }
                int ggmlType = in.readInt();
                long offset = in.readLong();
                if (offset < 0) {
                    throw new LoadException("GGUF tensor " + name + " has negative data offset " + offset);
                }
                if (elements > Long.MAX_VALUE / 4L) {
                    throw new LoadException("GGUF tensor " + name + " element count overflows byte size: " + elements);
                }
                if (ggmlType != GgufQuant.GGML_TYPE_F32) {
                    if (!GgufQuant.isSupported(ggmlType)) {
                        throw new LoadException("Tensor " + name + " uses unsupported GGML type " + ggmlType);
                    }
                    if (requiresBlockDivisibility(ggmlType)) {
                        int blockSize = GgufQuant.blockSize(ggmlType);
                        if (dims[0] % blockSize != 0) {
                            throw new LoadException("GGUF tensor " + name + " row length " + dims[0]
                                    + " is not a multiple of block size " + blockSize
                                    + " for GGML type " + ggmlType);
                        }
                    }
                }
                infos.add(new TensorInfo(name, dims, ggmlType, offset, path, 0L, 0L));
            }

            long dataSectionStart = infos.isEmpty() ? in.position() : alignUp(in.position(), alignment);
            long fileSize = Files.size(path);
            if (dataSectionStart < 0 || dataSectionStart > fileSize) {
                throw new LoadException("GGUF tensor data section start " + dataSectionStart
                        + " is outside file size " + fileSize);
            }

            List<TensorInfo> owned = new ArrayList<>(infos.size());
            for (TensorInfo info : infos) {
                owned.add(new TensorInfo(info.name, info.dims, info.ggmlType, info.offset,
                        path, dataSectionStart, fileSize));
            }

            return new HeaderRead(kv, owned, version, alignment,
                    GgufSplit.splitNo(kv), GgufSplit.splitCount(kv), GgufSplit.splitTensorsCount(kv));
        }
    }

    public LoadedModel read(Path path, boolean verifyChecksums) throws LoadException {
        try {
            HeaderRead main = readFileHeader(path);

            Map<String, Object> kv = main.kv;
            String archFamily = kvString(kv, "general.architecture", "unknown");
            String prefix = metadataPrefix(archFamily);
            if (prefix == null) {
                throw new LoadException("Unsupported GGUF architecture family: '" + archFamily
                        + "'" + unsupportedFamilyHint(archFamily)
                        + " (supported: " + supportedFamilies() + ")");
            }
            prefix = resolveMetadataPrefix(kv, prefix, archFamily);

            Architecture architecture = parseArchitecture(kv, prefix, archFamily);
            TokenizerInfo tokenizer = parseTokenizer(kv, prefix);

            // Reassemble split (sharded) GGUF files into one logical model. Each
            // tensor is owned by exactly one shard; tensors are never
            // concatenated as ordinary bytes.
            List<TensorInfo> infos = new ArrayList<>(main.infos);
            if (main.splitCount > 1) {
                if (main.splitNo != 0) {
                    throw new LoadException("GGUF split must be loaded from the first shard (split.no="
                            + main.splitNo + "): " + path);
                }
                List<Path> shards = GgufSplit.discoverShards(path, main.splitCount);
                Set<String> seen = new HashSet<>();
                for (TensorInfo info : infos) {
                    seen.add(info.name);
                }
                for (int shardIdx = 1; shardIdx < shards.size(); shardIdx++) {
                    HeaderRead shard = readFileHeader(shards.get(shardIdx));
                    if (shard.splitCount != main.splitCount) {
                        throw new LoadException("GGUF split count mismatch in shard "
                                + shards.get(shardIdx) + ": expected " + main.splitCount
                                + ", got " + shard.splitCount);
                    }
                    if (shard.splitNo != shardIdx) {
                        throw new LoadException("GGUF split index mismatch in shard "
                                + shards.get(shardIdx) + ": expected " + shardIdx
                                + ", got " + shard.splitNo);
                    }
                    for (TensorInfo info : shard.infos) {
                        if (!seen.add(info.name)) {
                            throw new LoadException("Duplicate GGUF tensor across shards: " + info.name);
                        }
                        infos.add(info);
                    }
                }
                int expected = main.splitTensorsCount;
                if (expected > 0 && infos.size() != expected) {
                    throw new LoadException("GGUF split.tensors.count mismatch: expected " + expected
                            + " tensors, found " + infos.size());
                }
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

            long alignment = main.alignment;

            List<TensorEntry> tensors = new ArrayList<>();
            for (int i = 0; i < infos.size(); i++) {
                TensorInfo info = infos.get(i);
                long elementCount = 1;
                for (long d : info.dims) {
                    elementCount = checkedElementCount(elementCount, d, info.name);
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
                    if (compressedSize < 0) {
                        throw new LoadException("Tensor " + info.name + " has unsupported quantized size");
                    }
                } else {
                    throw new LoadException("Tensor " + info.name + " uses unsupported GGML type " + ggmlType);
                }
                if (info.offset % alignment != 0) {
                    throw new LoadException("GGUF tensor " + info.name + " offset " + info.offset
                            + " is not aligned to " + alignment);
                }
                long dataOffset;
                try {
                    dataOffset = Math.addExact(info.shardDataStart, info.offset);
                } catch (ArithmeticException e) {
                    throw new LoadException("GGUF tensor " + info.name + " data offset overflows");
                }
                long fileSize = info.shardFileSize;
                if (dataOffset < 0 || dataOffset >= fileSize) {
                    throw new LoadException("GGUF tensor " + info.name + " has invalid data offset " + dataOffset);
                }
                if (compressedSize > fileSize - dataOffset) {
                    throw new LoadException("GGUF tensor " + info.name + " payload exceeds file size: offset "
                            + dataOffset + ", size " + compressedSize + ", file size " + fileSize);
                }

                String canonicalName = info.name;
                long[] canonicalShape = canonicalShape(info.name, info.dims);
                boolean transpose = needsTranspose(info.name, info.dims);
                Path shardPath = info.shardPath;

                TensorStore store;
                if (ggmlType == GgufQuant.GGML_TYPE_F32) {
                    store = TensorStores.mmapLittleEndian(shardPath, dataOffset, elementCount,
                            TensorStores.DTypeLe.F32);
                    if (transpose) {
                        store = TensorStores.transpose(store, info.dims[1], info.dims[0]);
                    }
                } else if (info.dims.length == 2) {
                    // Quantized 2D weight: keep packed, laid out [dims[1]][dims[0]]
                    // (output-major), consumed directly by the quantized matmul.
                    if (requiresRowMapping(ggmlType, elementCount)) {
                        store = TensorStores.rowMapped(shardPath, dataOffset, ggmlType, elementCount,
                                (int) info.dims[1], (int) info.dims[0]);
                    } else {
                        store = TensorStores.quantized(shardPath, dataOffset, ggmlType, elementCount,
                                (int) info.dims[1], (int) info.dims[0], transpose);
                    }
                } else if (GgufQuant.isSupported(ggmlType)) {
                    // 3-D quantized tensor (e.g. MoE expert weights): keep the packed
                    // blocks and expose per-expert 2-D views on demand.
                    store = TensorStores.packed(shardPath, dataOffset, ggmlType, elementCount);
                } else {
                    final int type = ggmlType;
                    final long offset = dataOffset;
                    final long count = elementCount;
                    store = TensorStores.lazy(() -> GgufQuant.readAndDequantize(shardPath, offset, type, count));
                }
                TensorEntry entry = new TensorEntry(i, canonicalName, dtype, canonicalShape, 0,
                        dataOffset, compressedSize, uncompressedSize, 0, "", store, ggmlType);
                tensors.add(entry);

                if (verifyChecksums && ggmlType == GgufQuant.GGML_TYPE_F32) {
                    entry.loadFloats();
                }
            }

            architecture.validate();
            String name = kvString(kv, "general.name", fileNameOf(path));
            ModelFormat format = main.version == 3 ? ModelFormat.GGUF_V3 : ModelFormat.GGUF_V2;
            return new LoadedModel(format, String.valueOf(main.version), name, 0, "",
                    architecture, tokenizer, Map.of("gguf_version", String.valueOf(main.version)), tensors);
        } catch (LoadException e) {
            throw e;
        } catch (IOException e) {
            throw new LoadException("Failed to read GGUF file " + path + ": " + e.getMessage(), e);
        }
    }

    private static void validateHeaderCounts(long tensorCount, long kvCount) throws LoadException {
        if (tensorCount < 0 || tensorCount > 1_000_000 || kvCount < 0 || kvCount > 1_000_000) {
            throw new LoadException("GGUF header counts out of range: tensors=" + tensorCount
                    + ", kv=" + kvCount);
        }
    }

    private static long checkedElementCount(long current, long dimension, String name)
            throws LoadException {
        if (current <= 0 || dimension <= 0 || current > Long.MAX_VALUE / dimension) {
            throw new LoadException("GGUF tensor " + name + " element count overflows");
        }
        return current * dimension;
    }

    private static boolean requiresBlockDivisibility(int ggmlType) {
        return ggmlType != GgufQuant.GGML_TYPE_F16 && ggmlType != GgufQuant.GGML_TYPE_BF16;
    }

    private static String fileNameOf(Path path) {
        String file = path.getFileName().toString();
        int dot = file.lastIndexOf('.');
        return dot > 0 ? file.substring(0, dot) : file;
    }

    /**
     * A 2-D quantized tensor requires lazy row-mapped access only when its packed
     * GGUF payload cannot fit in a Java {@code byte[]}. Smaller (even multi-GB)
     * weights remain on the packed {@code QuantizedWeight} path.
     */
    static boolean requiresRowMapping(int ggmlType, long elementCount) {
        long rawSize = GgufQuant.rowSizeBytes(ggmlType, elementCount);
        return rawSize < 0 || rawSize > (Integer.MAX_VALUE - 8L);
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
     * Supported GGUF family to metadata namespace map. Llama-layout legacy
     * exports share the {@code llama.*} namespace; remaining families keep their
     * own namespace. One table drives both lookup and the supported-family
     * error list so they cannot drift apart.
     */
    private static final Map<String, String> FAMILY_METADATA_PREFIX = familyMetadataPrefixes();

    private static Map<String, String> familyMetadataPrefixes() {
        Map<String, String> m = new LinkedHashMap<>();
        m.put("llama", "llama");
        m.put("mistral", "llama"); // legacy llama.* key namespace
        m.put("stablelm", "llama");
        for (String family : List.of("qwen2", "qwen3", "yi", "internlm2")) {
            m.put(family, family);
        }
        // Hybrid Qwen3.5 / Qwen3-Next and Qwen4 experimental hybrids.
        for (String family : List.of("qwen35", "qwen3next", "qwen3_5", "qwen4exp")) {
            m.put(family, family);
        }
        // DeepSeek native and standard dense/hybrid families.
        for (String family : List.of("deepseek", "deepseek2",
                "gemma", "gemma2", "gemma3", "phi2", "phi3", "phimoe", "nemotron",
                "mimo2", "nemotron_h", "nemotron_h_moe")) {
            m.put(family, family);
        }
        return java.util.Collections.unmodifiableMap(m);
    }

    /** Metadata key prefix for supported GGUF families. */
    private static String metadataPrefix(String family) {
        return FAMILY_METADATA_PREFIX.get(family);
    }

    private static String resolveMetadataPrefix(Map<String, Object> kv, String configured, String family) {
        if (kv.containsKey(configured + ".embedding_length")
                || kv.containsKey(configured + ".block_count")) {
            return configured;
        }
        if (kv.containsKey(family + ".embedding_length")
                || kv.containsKey(family + ".block_count")) {
            return family;
        }
        for (String key : kv.keySet()) {
            if (!key.endsWith(".embedding_length")) {
                continue;
            }
            String candidate = key.substring(0, key.length() - ".embedding_length".length());
            if (kv.containsKey(candidate + ".block_count")) {
                return candidate;
            }
        }
        return configured;
    }

    private static String supportedFamilies() {
        return String.join(", ", FAMILY_METADATA_PREFIX.keySet());
    }

    /**
     * A precise hint for known-but-unimplemented architecture families so the
     * failure explains itself instead of surfacing as a later tensor error.
     */
    private static String unsupportedFamilyHint(String family) {
        return switch (family) {
            case "deepseek2-ocr", "deepseek32", "deepseek4", "deepseek41" ->
                    " (this DeepSeek variant has architecture semantics not yet implemented)";
            case "gemma3n", "gemma4", "gemma-embedding" ->
                    " (this Gemma variant has topology not yet implemented)";
            default -> "";
        };
    }

    private Architecture parseArchitecture(Map<String, Object> kv, String prefix, String family)
            throws LoadException {
        int vocabSize = kvInt(kv, prefix + ".vocab_size", 0);
        if (vocabSize <= 0) {
            // Some real-world exports (e.g. Ollama library models) omit
            // <arch>.vocab_size; the vocabulary length is authoritative.
            Object tokens = kv.get("tokenizer.ggml.tokens");
            if (tokens instanceof List<?> list) {
                vocabSize = list.size();
            }
        }
        int dModel = kvInt(kv, prefix + ".embedding_length", 0);
        int[] headArr = kvIntScalarOrArray(kv, prefix + ".attention.head_count");
        int numHeads = headArr.length == 0 ? 0 : (headArr.length == 1 ? headArr[0] : maxPositive(headArr));
        int[] ffArr = kvIntScalarOrArray(kv, prefix + ".feed_forward_length");
        int dff = ffArr.length == 0 ? 0 : (ffArr.length == 1 ? ffArr[0] : maxPositive(ffArr));
        int numBlocks = kvInt(kv, prefix + ".block_count", 0);
        int[] kvHeadArr = kvIntScalarOrArray(kv, prefix + ".attention.head_count_kv");
        int numKvHeads = kvHeadArr.length == 0 ? numHeads
                : (kvHeadArr.length == 1 ? kvHeadArr[0] : maxPositive(kvHeadArr));
        int context = kvInt(kv, prefix + ".context_length", 0);
        boolean hasRmsEps = kv.containsKey(prefix + ".attention.layer_norm_rms_epsilon");
        boolean hasLnEps = kv.containsKey(prefix + ".attention.layer_norm_epsilon");
        float normEps = hasRmsEps
                ? (float) kvDouble(kv, prefix + ".attention.layer_norm_rms_epsilon", 1e-5)
                : hasLnEps
                        ? (float) kvDouble(kv, prefix + ".attention.layer_norm_epsilon", 1e-5)
                        : 1e-5f;
        float ropeTheta = (float) kvDouble(kv, prefix + ".rope.freq_base", 10000.0);
        long ropeDim = kvLong(kv, prefix + ".rope.dimension_count", 0);

        if (vocabSize <= 0 || dModel <= 0 || numHeads <= 0) {
            throw new LoadException("GGUF metadata missing required " + prefix + ".* architecture fields");
        }
        if (numKvHeads < 0) {
            throw new LoadException("GGUF metadata has invalid " + prefix
                    + ".attention.head_count_kv: " + numKvHeads);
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
                .normType(hasRmsEps || !hasLnEps ? "rms_norm" : "layer_norm")
                .normEps(normEps)
                .activationType("swiglu")
                .positionalEncoding("rope")
                .ropeTheta(ropeTheta);
        if (ropeDim > 0) {
            arch.ropeDim((int) ropeDim);
        }
        if (headArr.length > 1) {
            arch.headCountLayers(headArr);
        }
        if (kvHeadArr.length > 1) {
            arch.headCountKvLayers(kvHeadArr);
        }
        if (ffArr.length > 1) {
            arch.feedForwardLayers(ffArr);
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

        // Hybrid Qwen3.5/Qwen3-Next metadata. Only populated when present, so
        // standard transformer families are unaffected.
        long keyLength = kvLong(kv, prefix + ".attention.key_length", 0);
        if (keyLength > 0) {
            arch.keyLength((int) keyLength);
        }
        long valueLength = kvLong(kv, prefix + ".attention.value_length", 0);
        if (valueLength > 0) {
            arch.valueLength((int) valueLength);
        }
        int fullAttentionInterval = (int) kvLong(kv, prefix + ".full_attention_interval", 0);
        if (fullAttentionInterval > 0) {
            arch.fullAttentionInterval(fullAttentionInterval);
        }
        int ssmConv = (int) kvLong(kv, prefix + ".ssm.conv_kernel", 0);
        int ssmState = (int) kvLong(kv, prefix + ".ssm.state_size", 0);
        int ssmGroups = (int) kvLong(kv, prefix + ".ssm.group_count", 0);
        int ssmInner = (int) kvLong(kv, prefix + ".ssm.inner_size", 0);
        int ssmDtRank = (int) kvLong(kv, prefix + ".ssm.time_step_rank", 0);
        if (ssmConv > 0) arch.ssmConvKernel(ssmConv);
        if (ssmState > 0) arch.ssmStateSize(ssmState);
        if (ssmGroups > 0) arch.ssmGroupCount(ssmGroups);
        if (ssmInner > 0) arch.ssmInnerSize(ssmInner);
        if (ssmDtRank > 0) arch.ssmTimeStepRank(ssmDtRank);
        arch.ropeSections(kvIntArray(kv, prefix + ".rope.dimension_sections"));
        if ("nemotron_h".equals(family) || "nemotron_h_moe".equals(family)) {
            arch.positionalEncoding("none");
        }
        boolean[] recurrentLayers = kvBoolArray(kv, prefix + ".attention.recurrent_layers");
        if (recurrentLayers.length > 0) {
            arch.recurrentLayers(recurrentLayers);
        }

        // Shared MoE metadata (Qwen4, MiMo2, DeepSeek V1/V2, Nemotron-H).
        int experts = (int) kvLong(kv, prefix + ".expert_count", 0);
        if (experts > 0) {
            arch.expertCount(experts);
            arch.expertUsedCount((int) kvLong(kv, prefix + ".expert_used_count", 0));
            arch.expertFfnLength((int) kvLong(kv, prefix + ".expert_feed_forward_length", 0));
            arch.expertSharedFfnLength((int) kvLong(kv, prefix + ".expert_shared_feed_forward_length", 0));
        }
        arch.expertSharedCount((int) kvLong(kv, prefix + ".expert_shared_count", 0));
        arch.expertGroupCount((int) kvLong(kv, prefix + ".expert_group_count", 0));
        arch.expertGroupUsedCount((int) kvLong(kv, prefix + ".expert_group_used_count", 0));
        arch.expertWeightsScale((float) kvDouble(kv, prefix + ".expert_weights_scale", 0.0));
        arch.expertWeightsNorm(kvLong(kv, prefix + ".expert_weights_norm", 0) != 0);
        arch.expertGatingFunc((int) kvLong(kv, prefix + ".expert_gating_func", -1));
        arch.leadingDenseBlockCount((int) kvLong(kv, prefix + ".leading_dense_block_count", 0));
        arch.moeLatentSize((int) kvLong(kv, prefix + ".moe_latent_size", 0));

        // Qwen4 (qwen4exp): hyper-connections, QSA indexer, PLE, MTP metadata.
        int hc = (int) kvLong(kv, prefix + ".hyper_connection.count", 0);
        if (hc > 0) {
            arch.hcCount(hc);
            arch.hcLowRank((int) kvLong(kv, prefix + ".hyper_connection.low_rank", 0));
        }
        int idxHeads = (int) kvLong(kv, prefix + ".attention.indexer.head_count", 0);
        if (idxHeads > 0) {
            arch.indexerHeadCount(idxHeads);
            arch.indexerKeyLength((int) kvLong(kv, prefix + ".attention.indexer.key_length", 0));
            arch.indexerTopK((int) kvLong(kv, prefix + ".attention.indexer.top_k", 0));
        }
        arch.nextnPredictLayers((int) kvLong(kv, prefix + ".nextn_predict_layers", 0));
        arch.embeddingLengthPerLayerInput((int) kvLong(kv, prefix + ".embedding_length_per_layer_input", 0));
        int pleNgram = (int) kvLong(kv, prefix + ".ple.ngram_size", 0);
        if (pleNgram > 0) {
            arch.pleNgramSize(pleNgram);
            arch.pleHeadsPerNgram((int) kvLong(kv, prefix + ".ple.heads_per_ngram", 0));
            arch.pleConvKernel((int) kvLong(kv, prefix + ".ple.conv_kernel", 0));
        }
        arch.pleLayers(kvIntArray(kv, prefix + ".ple.layers"));
        arch.pleHeadOffsets(kvIntArray(kv, prefix + ".ple.head_offsets"));
        arch.pleHeadVocabSizes(kvIntArray(kv, prefix + ".ple.head_vocab_sizes"));
        arch.pleLayerMultipliers(kvLongArray(kv, prefix + ".ple.layer_multipliers"));
        arch.pleEosTokenId((int) kvLong(kv, prefix + ".ple.eos_token_id", -1));
        arch.compressRatios(kvIntArray(kv, prefix + ".attention.compress_ratios"));

        // DeepSeek MLA metadata (deepseek2) and shared DeepSeek rope/temperature keys.
        int keyMla = (int) kvLong(kv, prefix + ".attention.key_length_mla", 0);
        int valueMla = (int) kvLong(kv, prefix + ".attention.value_length_mla", 0);
        int kvLora = (int) kvLong(kv, prefix + ".attention.kv_lora_rank", 0);
        if (kvLora > 0) {
            arch.kvLoraRank(kvLora);
            arch.qLoraRank((int) kvLong(kv, prefix + ".attention.q_lora_rank", 0));
            if (keyMla > 0) {
                arch.keyLength(keyMla);
            }
            if (valueMla > 0) {
                arch.valueLength(valueMla);
                arch.vHeadDim(valueMla);
            } else if (arch.valueLength() > 0) {
                arch.vHeadDim(arch.valueLength());
            }
        }
        arch.ropeScalingType(kvString(kv, prefix + ".rope.scaling.type", ""));
        arch.ropeYarnLogMul((float) kvDouble(kv, prefix + ".rope.scaling.yarn_log_multiplier", 0.0));
        arch.ropeYarnExtFactor((float) kvDouble(kv, prefix + ".rope.scaling.yarn_ext_factor", 0.0));
        arch.ropeYarnBetaFast((float) kvDouble(kv, prefix + ".rope.scaling.yarn_beta_fast", 0.0));
        arch.ropeYarnBetaSlow((float) kvDouble(kv, prefix + ".rope.scaling.yarn_beta_slow", 0.0));
        arch.attentionTempScale((float) kvDouble(kv, prefix + ".attention.temperature_scale", 0.0));
        arch.attentionTempLength((int) kvLong(kv, prefix + ".attention.temperature_length", 0));

        // Dense attention/FFN extensions (Gemma2/3, MiMo2, etc.).
        arch.attentionValueScale((float) kvDouble(kv, prefix + ".attention.value_scale", 1.0));
        arch.attentionLogitSoftcap((float) kvDouble(kv, prefix + ".attn_logit_softcapping", 0.0));
        arch.finalLogitSoftcap((float) kvDouble(kv, prefix + ".final_logit_softcapping", 0.0));
        int sw = (int) kvLong(kv, prefix + ".attention.sliding_window", 0);
        if (sw > 0) {
            arch.slidingWindow(sw);
        }
        Object swPattern = kv.get(prefix + ".attention.sliding_window_pattern");
        if (swPattern instanceof Number n && n.longValue() > 0) {
            arch.slidingWindowPattern((int) n.longValue());
        } else if (swPattern instanceof List<?> list) {
            boolean[] pattern = new boolean[list.size()];
            for (int i = 0; i < list.size(); i++) {
                Object o = list.get(i);
                pattern[i] = o instanceof Boolean b ? b : o instanceof Number n && n.longValue() != 0;
            }
            if (pattern.length > 0) {
                arch.slidingWindowLayers(pattern);
            }
        }
        float swTheta = (float) kvDouble(kv, prefix + ".rope.freq_base_swa", 0.0);
        if (swTheta > 0f) {
            arch.slidingWindowRopeTheta(swTheta);
        }
        return arch;
    }

    /** Reads a metadata value that may be a scalar or an array as an int array. */
    private int[] kvIntScalarOrArray(Map<String, Object> kv, String key) throws LoadException {
        Object v = kv.get(key);
        if (v instanceof Number n) {
            long value = n.longValue();
            if (value < Integer.MIN_VALUE || value > Integer.MAX_VALUE) {
                throw new LoadException("GGUF metadata " + key + " is out of range: " + value);
            }
            return new int[]{(int) value};
        }
        if (!(v instanceof List<?> list)) {
            return new int[0];
        }
        int[] out = new int[list.size()];
        for (int i = 0; i < list.size(); i++) {
            Object o = list.get(i);
            if (!(o instanceof Number n)) {
                throw new LoadException("GGUF metadata array " + key + " contains a non-number");
            }
            long value = n.longValue();
            if (value < Integer.MIN_VALUE || value > Integer.MAX_VALUE) {
                throw new LoadException("GGUF metadata " + key + " element is out of range: " + value);
            }
            out[i] = (int) value;
        }
        return out;
    }

    private static int maxPositive(int[] values) {
        int max = 0;
        for (int v : values) {
            if (v > max) {
                max = v;
            }
        }
        return max;
    }

    /** Copies a 64-bit metadata list (e.g. PLE layer multipliers) into a long array. */
    private long[] kvLongArray(Map<String, Object> kv, String key) {
        Object v = kv.get(key);
        if (!(v instanceof List<?> list)) {
            return new long[0];
        }
        long[] out = new long[list.size()];
        for (int i = 0; i < list.size(); i++) {
            Object o = list.get(i);
            out[i] = o instanceof Number n ? n.longValue() : 0;
        }
        return out;
    }

    /** Copies an integer metadata list (e.g. rope dimension sections) into an int array. */
    private int[] kvIntArray(Map<String, Object> kv, String key) {
        Object v = kv.get(key);
        if (!(v instanceof List<?> list)) {
            return new int[0];
        }
        int[] out = new int[list.size()];
        for (int i = 0; i < list.size(); i++) {
            Object o = list.get(i);
            out[i] = o instanceof Number n ? n.intValue() : 0;
        }
        return out;
    }

    /** Copies a boolean metadata list (e.g. attention.recurrent_layers) into a boolean array. */
    private boolean[] kvBoolArray(Map<String, Object> kv, String key) {
        Object v = kv.get(key);
        if (!(v instanceof List<?> list)) {
            return new boolean[0];
        }
        boolean[] out = new boolean[list.size()];
        for (int i = 0; i < list.size(); i++) {
            Object o = list.get(i);
            out[i] = o instanceof Boolean b ? b : o instanceof Number n && n.longValue() != 0;
        }
        return out;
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
        tok.preTokenizer(kvString(kv, "tokenizer.ggml.pre", ""));
        tok.chatTemplate(kvString(kv, "tokenizer.chat_template", ""));
        Object addSpace = kv.get("tokenizer.ggml.add_space_prefix");
        if (addSpace instanceof Boolean b) {
            tok.addSpacePrefix(b);
        } else if (addSpace instanceof Number n) {
            tok.addSpacePrefix(n.longValue() != 0);
        }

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

    private static int kvInt(Map<String, Object> kv, String key, int defaultValue)
            throws LoadException {
        Object v = kv.get(key);
        if (!(v instanceof Number n)) {
            return defaultValue;
        }
        long value = n.longValue();
        if (value < Integer.MIN_VALUE || value > Integer.MAX_VALUE) {
            throw new LoadException("GGUF metadata " + key + " is out of range: " + value);
        }
        return (int) value;
    }

    private static long alignUp(long value, long alignment) throws LoadException {
        long remainder = value % alignment;
        if (remainder == 0) {
            return value;
        }
        long add = alignment - remainder;
        if (value > Long.MAX_VALUE - add) {
            throw new LoadException("GGUF alignment overflow");
        }
        return value + add;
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
