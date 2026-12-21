package ai.enr.inference.arch;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Read-only view over a GGUF's metadata + tensor names. Architecture adapters
 * consume this to recognize and describe a model without depending on the GGUF
 * reader's internals or on execution-time tensor loading.
 */
public final class GgufModelView {

    private final Map<String, Object> kv;
    private final Set<String> tensors;
    private final String resolvedPrefix;

    public GgufModelView(Map<String, Object> kv, List<String> tensorNames) {
        this.kv = kv;
        this.tensors = new LinkedHashSet<>(tensorNames);
        this.resolvedPrefix = resolveMetadataPrefix(kv, architecture());
    }

    /** Archive metadata prefix: the family itself, or a shared prefix such as {@code llama}. */
    private String metadataKey(String key) {
        if (kv.containsKey(key) || !key.startsWith(architecture() + ".")
                || resolvedPrefix == null || resolvedPrefix.equals(architecture())) {
            return key;
        }
        String alias = resolvedPrefix + key.substring(architecture().length());
        return kv.containsKey(alias) ? alias : key;
    }

    private static String resolveMetadataPrefix(Map<String, Object> kv, String family) {
        if (kv.containsKey(family + ".embedding_length") || kv.containsKey(family + ".block_count")) {
            return family;
        }
        // Some historic exports carry a different metadata namespace than the
        // general.architecture string (for example mistral/llama). Prefer a
        // namespace that has both embedding_length and block_count.
        for (String key : kv.keySet()) {
            if (!key.endsWith(".embedding_length")) {
                continue;
            }
            String prefix = key.substring(0, key.length() - ".embedding_length".length());
            if (kv.containsKey(prefix + ".block_count")) {
                if ("llama".equals(prefix)) {
                    return prefix;
                }
            }
        }
        for (String key : kv.keySet()) {
            if (!key.endsWith(".embedding_length")) {
                continue;
            }
            String prefix = key.substring(0, key.length() - ".embedding_length".length());
            if (kv.containsKey(prefix + ".block_count")) {
                return prefix;
            }
        }
        return family;
    }

    public String architecture() {
        return string("general.architecture", "unknown");
    }

    public String string(String key, String def) {
        Object v = kv.get(metadataKey(key));
        return v instanceof String s ? s : def;
    }

    public long lng(String key, long def) {
        Object v = kv.get(metadataKey(key));
        return v instanceof Number n ? n.longValue() : def;
    }

    public double dbl(String key, double def) {
        Object v = kv.get(metadataKey(key));
        return v instanceof Number n ? n.doubleValue() : def;
    }

    /**
     * Typed metadata accessors relative to the model's architecture namespace.
     * They apply the same metadata-prefix alias resolution as {@link #lng(String, long)}
     * and centralize the field names/defaults used by architecture adapters.
     */
    public int fieldInt(String suffix, int def) {
        return (int) lng(architecture() + "." + suffix, def);
    }

    public long fieldLong(String suffix, long def) {
        return lng(architecture() + "." + suffix, def);
    }

    public double fieldDouble(String suffix, double def) {
        return dbl(architecture() + "." + suffix, def);
    }

    public float fieldFloat(String suffix, float def) {
        return (float) fieldDouble(suffix, def);
    }

    /**
     * Reads a metadata value that may be a scalar or an array as an int array,
     * matching the GGUF metadata encoding used by per-layer head/FFN arrays.
     */
    public int[] intArrayOrScalarField(String suffix) {
        Object v = kv.get(metadataKey(architecture() + "." + suffix));
        if (v instanceof Number n) {
            return new int[]{n.intValue()};
        }
        if (v instanceof List<?> list) {
            int[] out = new int[list.size()];
            for (int i = 0; i < list.size(); i++) {
                Object o = list.get(i);
                out[i] = o instanceof Number n ? n.intValue() : 0;
            }
            return out;
        }
        return new int[0];
    }

    public static int maxPositive(int[] values) {
        int max = 0;
        for (int value : values) {
            if (value > max) {
                max = value;
            }
        }
        return max;
    }

    public static int layerValue(int[] values, int layer, int fallback) {
        if (values.length == 1) {
            return values[0];
        }
        if (layer >= 0 && layer < values.length) {
            return values[layer];
        }
        return fallback;
    }

    public int tokenizerVocabSize() {
        return listSize("tokenizer.ggml.tokens");
    }

    public int embeddingLength() {
        return fieldInt("embedding_length", 0);
    }

    public int headCount() {
        return fieldInt("attention.head_count", 0);
    }

    public int blockCount() {
        return fieldInt("block_count", 0);
    }

    public int feedForwardLength() {
        return fieldInt("feed_forward_length", 0);
    }

    public int contextLength(int fallback) {
        return fieldInt("context_length", fallback);
    }

    public float normEps(float fallback) {
        float rms = fieldFloat("attention.layer_norm_rms_epsilon", Float.NaN);
        if (!Float.isNaN(rms)) {
            return rms;
        }
        return fieldFloat("attention.layer_norm_epsilon", fallback);
    }

    public float ropeTheta(float fallback) {
        return fieldFloat("rope.freq_base", fallback);
    }

    public int keyLength(int fallback) {
        return fieldInt("attention.key_length", fallback);
    }

    public int valueLength(int fallback) {
        return fieldInt("attention.value_length", fallback);
    }

    public int ropeDimensionCount(int fallback) {
        return fieldInt("rope.dimension_count", fallback);
    }

    public int nextnPredictLayers() {
        return fieldInt("nextn_predict_layers", 0);
    }

    /** Linear RoPE frequency scale: 1/factor for {@code rope.scale_linear} or scaling.factor. */
    public float ropeFreqScale() {
        double scale = fieldDouble("rope.scale_linear", 0.0);
        if (scale <= 0.0) {
            scale = fieldDouble("rope.scaling.factor", 0.0);
        }
        return scale > 0.0 ? (float) (1.0 / scale) : 1.0f;
    }

    /** Integer list (e.g. rope sections); empty when absent. */
    public List<Integer> intList(String key) {
        Object v = kv.get(metadataKey(key));
        List<Integer> out = new ArrayList<>();
        if (v instanceof List<?> list) {
            for (Object o : list) {
                if (o instanceof Number n) {
                    out.add(n.intValue());
                }
            }
        }
        return out;
    }

    /** Integer list for an architecture-relative field suffix. */
    public List<Integer> intListField(String suffix) {
        return intList(architecture() + "." + suffix);
    }

    /** Boolean list for an architecture-relative field suffix. */
    public List<Boolean> boolListField(String suffix) {
        return boolList(architecture() + "." + suffix);
    }

    /** Boolean list (e.g. attention.recurrent_layers); empty when absent. */
    public List<Boolean> boolList(String key) {
        Object v = kv.get(metadataKey(key));
        List<Boolean> out = new ArrayList<>();
        if (v instanceof List<?> list) {
            for (Object o : list) {
                if (o instanceof Boolean b) {
                    out.add(b);
                } else if (o instanceof Number n) {
                    out.add(n.longValue() != 0);
                }
            }
        }
        return out;
    }

    public boolean hasTensor(String name) {
        return tensors.contains(name);
    }

    /** Size of a metadata list (e.g. the tokenizer vocabulary), or 0 when absent. */
    public int listSize(String key) {
        Object v = kv.get(metadataKey(key));
        return v instanceof List<?> l ? l.size() : 0;
    }

    public String tensorPrefix(String prefix) {
        for (String t : tensors) {
            if (t.startsWith(prefix)) {
                return t;
            }
        }
        return null;
    }

    public Map<String, Object> raw() {
        return kv;
    }

    public Set<String> tensorNames() {
        return tensors;
    }
}
