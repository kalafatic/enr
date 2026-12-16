package ai.enr.loader.api;

import ai.enr.core.tensor.QuantizedWeight;

public interface TensorStore {

    float[] loadFloats();

    boolean isLoaded();

    /**
     * Returns the underlying quantized weight if this store keeps the tensor in
     * its original GGUF quantized form, otherwise {@code null}. Quantized stores
     * still support {@link #loadFloats()} (full dequantization) as a reference.
     */
    default QuantizedWeight quantizedWeight() {
        return null;
    }

    /**
     * Returns a packed view of one 2-D slice (e.g. one expert) inside a
     * multi-dimensional quantized tensor, or {@code null} when this store does
     * not support it. {@code elementOffset} is measured in elements from the
     * start of the tensor in GGUF (ne0-fastest) order.
     */
    default QuantizedWeight quantizedWeightSlice(int elementOffset, int rows, int cols) {
        return null;
    }

    /**
     * Dequantizes one output row into {@code out}. The default materializes the
     * full quantized weight; stores backed by very large tensors override this to
     * read only the requested row.
     */
    default void getRow(int row, float[] out) {
        QuantizedWeight w = quantizedWeight();
        if (w == null) {
            throw new IllegalStateException("Store does not support row access");
        }
        w.getRow(row, out);
    }

    /** Drops host-side materialized caches on model unload (default: nothing cached). */
    default void releaseCaches() {
    }
}
