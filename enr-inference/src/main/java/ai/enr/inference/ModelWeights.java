package ai.enr.inference;

import ai.enr.core.tensor.FloatTensor;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.api.TensorEntry;

import java.util.HashMap;
import java.util.Map;

/**
 * Lazily materialized canonical weight registry bound to a LoadedModel.
 * Weights are converted to canonical EVO layout by the loader; this class
 * caches FloatTensor views for the inference engine.
 */
public final class ModelWeights {

    private final LoadedModel model;
    private final Map<String, FloatTensor> cache = new HashMap<>();
    private volatile ai.enr.inference.hybrid.HybridPlacementContext placement;

    public ModelWeights(LoadedModel model) {
        this.model = model;
    }

    /**
     * Binds the placement context produced from the memory plan. Materialized F32
     * weight tensors are registered by identity so the hybrid backend can route
     * them to the planned device.
     */
    public void bindPlacement(ai.enr.inference.hybrid.HybridPlacementContext placement) {
        this.placement = placement;
        synchronized (cache) {
            for (Map.Entry<String, FloatTensor> e : cache.entrySet()) {
                if (placement != null) {
                    placement.registerF32(e.getKey(), e.getValue());
                }
            }
        }
    }

    public FloatTensor get(String name) {
        FloatTensor cached = cache.get(name);
        if (cached != null) {
            return cached;
        }
        synchronized (cache) {
            cached = cache.get(name);
            if (cached != null) {
                return cached;
            }
            TensorEntry entry = model.tensor(name).orElseThrow(
                    () -> new IllegalStateException("Missing tensor: " + name + " in model " + model.name()));
            float[] data = entry.loadFloats();
            FloatTensor tensor = new FloatTensor(entry.shape(), data);
            cache.put(name, tensor);
            if (placement != null) {
                placement.registerF32(name, tensor);
            }
            return tensor;
        }
    }

    /**
     * Like {@link #get(String)} but returns {@code null} instead of throwing
     * when the tensor is absent (used for optional architecture-specific
     * tensors such as Qwen's attention biases).
     */
    public FloatTensor getOptional(String name) {
        FloatTensor cached = cache.get(name);
        if (cached != null) {
            return cached;
        }
        synchronized (cache) {
            cached = cache.get(name);
            if (cached != null) {
                return cached;
            }
            TensorEntry entry = model.tensor(name).orElse(null);
            if (entry == null) {
                return null;
            }
            float[] data = entry.loadFloats();
            FloatTensor tensor = new FloatTensor(entry.shape(), data);
            cache.put(name, tensor);
            if (placement != null) {
                placement.registerF32(name, tensor);
            }
            return tensor;
        }
    }

    /**
     * Returns the quantized weight for a tensor if it is stored in its original
     * GGUF quantized form, otherwise {@code null} (F32 path). Quantized weights
     * are not F32-expanded and are not cached here.
     */
    public ai.enr.core.tensor.QuantizedWeight quantizedWeight(String name) {
        TensorEntry entry = model.tensor(name).orElseThrow(
                () -> new IllegalStateException("Missing tensor: " + name + " in model " + model.name()));
        return entry.quantizedWeight();
    }

    /**
     * Returns one 2-D slice (e.g. one expert) of a packed multi-dimensional
     * quantized tensor, keeping the weights in their compressed GGUF form.
     */
    public ai.enr.core.tensor.QuantizedWeight expertQuantized(String name, int elementOffset,
                                                              int rows, int cols) {
        TensorEntry entry = model.tensor(name).orElseThrow(
                () -> new IllegalStateException("Missing tensor: " + name + " in model " + model.name()));
        return entry.quantizedWeightSlice(elementOffset, rows, cols);
    }

    public boolean hasTensor(String name) {
        return model.tensor(name).isPresent();
    }

    /** Whether a tensor is stored as packed blocks that expose per-expert 2-D slices. */
    public boolean supportsQuantizedSlices(String name) {
        TensorEntry entry = model.tensor(name).orElse(null);
        return entry != null && entry.quantizedWeightSlice(0, 1, 1) != null;
    }

    /** Dequantizes one output row of a tensor, reading only that row when supported. */
    public void getRow(String name, int row, float[] out) {
        TensorEntry entry = model.tensor(name).orElseThrow(
                () -> new IllegalStateException("Missing tensor: " + name + " in model " + model.name()));
        entry.getRow(row, out);
    }

    public LoadedModel model() {
        return model;
    }

    public void release(String name) {
        synchronized (cache) {
            cache.remove(name);
        }
    }

    /** Clears cached F32 tensor views on model unload. */
    public void clearCache() {
        synchronized (cache) {
            cache.clear();
        }
    }

    public int loadedTensorCount() {
        synchronized (cache) {
            return cache.size();
        }
    }

    public long loadedBytes() {
        synchronized (cache) {
            long total = 0;
            for (FloatTensor t : cache.values()) {
                total += t.size() * 4L;
            }
            return total;
        }
    }
}
