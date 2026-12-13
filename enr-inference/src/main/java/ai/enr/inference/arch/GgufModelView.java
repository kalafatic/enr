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

    public GgufModelView(Map<String, Object> kv, List<String> tensorNames) {
        this.kv = kv;
        this.tensors = new LinkedHashSet<>(tensorNames);
    }

    public String architecture() {
        return string("general.architecture", "unknown");
    }

    public String string(String key, String def) {
        Object v = kv.get(key);
        return v instanceof String s ? s : def;
    }

    public long lng(String key, long def) {
        Object v = kv.get(key);
        return v instanceof Number n ? n.longValue() : def;
    }

    public double dbl(String key, double def) {
        Object v = kv.get(key);
        return v instanceof Number n ? n.doubleValue() : def;
    }

    /** Integer list (e.g. rope sections); empty when absent. */
    public List<Integer> intList(String key) {
        Object v = kv.get(key);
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

    public boolean hasTensor(String name) {
        return tensors.contains(name);
    }

    /** Size of a metadata list (e.g. the tokenizer vocabulary), or 0 when absent. */
    public int listSize(String key) {
        Object v = kv.get(key);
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
