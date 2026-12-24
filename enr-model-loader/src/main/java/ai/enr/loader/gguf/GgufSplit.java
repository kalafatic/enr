package ai.enr.loader.gguf;

import ai.enr.loader.api.LoadException;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * GGUF split (shard) file discovery and metadata access.
 *
 * <p>Follows the llama.cpp split convention: a sharded GGUF repository is stored
 * as N files named {@code <prefix>-00001-of-000NN.gguf} … {@code <prefix>-000NN-of-000NN.gguf}.
 * Each shard is a complete, standalone GGUF carrying the full metadata key/value
 * table but only the tensors it owns; {@code split.count} (uint16) and
 * {@code split.no} (uint16) identify the shard set and this shard's 0-based index,
 * and {@code split.tensors.count} (uint32) states the total tensor count across
 * the whole set. Tensors must not be concatenated as ordinary bytes; the loader
 * maps each tensor to its owning shard.
 */
public final class GgufSplit {

    /** Shard file name suffix, e.g. {@code -00001-of-00004.gguf} (1-based index, 5 digits). */
    private static final Pattern SHARD_SUFFIX =
            Pattern.compile("-(\\d{5})-of-(\\d{5})\\.gguf$");

    private GgufSplit() {
    }

    /** {@code split.count} metadata (uint16), or 1 when absent (single-file GGUF). */
    public static int splitCount(Map<String, Object> kv) {
        Object v = kv.get("split.count");
        return v instanceof Number n ? n.intValue() : 1;
    }

    /** {@code split.no} metadata (uint16, 0-based), or 0 when absent. */
    public static int splitNo(Map<String, Object> kv) {
        Object v = kv.get("split.no");
        return v instanceof Number n ? n.intValue() : 0;
    }

    /** {@code split.tensors.count} metadata (uint32), or -1 when absent. */
    public static int splitTensorsCount(Map<String, Object> kv) {
        Object v = kv.get("split.tensors.count");
        return v instanceof Number n ? n.intValue() : -1;
    }

    /**
     * Derives the shard-set prefix from the first shard's file name and returns
     * the ordered list of all shard files for the given count. The first file must
     * already follow the {@code <prefix>-00001-of-000NN.gguf} naming.
     */
    public static List<Path> discoverShards(Path firstFile, int count) throws LoadException {
        if (count < 1) {
            throw new LoadException("Invalid GGUF split.count: " + count);
        }
        String fileName = firstFile.getFileName().toString();
        Matcher m = SHARD_SUFFIX.matcher(fileName);
        if (!m.find()) {
            throw new LoadException("GGUF split file name does not follow '<prefix>-00001-of-000NN.gguf': "
                    + fileName);
        }
        int no = Integer.parseInt(m.group(1));
        int total = Integer.parseInt(m.group(2));
        if (no != 1 || total != count) {
            throw new LoadException("GGUF split file name mismatch: '" + fileName
                    + "' expected index 00001 of " + String.format("%05d", count));
        }
        String prefix = fileName.substring(0, m.start());
        Path dir = firstFile.getParent();
        List<Path> shards = new ArrayList<>(count);
        for (int i = 0; i < count; i++) {
            String name = String.format("%s-%05d-of-%05d.gguf", prefix, i + 1, count);
            shards.add(dir == null ? Path.of(name) : dir.resolve(name));
        }
        return shards;
    }
}
