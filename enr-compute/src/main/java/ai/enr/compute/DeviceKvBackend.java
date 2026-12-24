package ai.enr.compute;

/**
 * Optional backend capability for device-resident attention KV storage.
 *
 * <p>Implementations own device allocations and execute causal grouped-query
 * attention directly against device KV buffers, so a device-placed KV cache is
 * not mirrored on the host and attention does not re-upload the full prefix on
 * every token. Host-only backends simply do not implement this interface; a
 * requested device placement then fails explicitly instead of silently falling
 * back to host memory.</p>
 */
public interface DeviceKvBackend {

    /** Whether device-resident KV allocation and attention are usable. */
    boolean deviceKvAvailable();

    /** Allocates a device KV buffer of at least {@code bytes} bytes. */
    DeviceKvBuffer allocateDeviceKv(long bytes);

    /**
     * Copies a host float range into a device KV buffer at {@code elementOffset}
     * (elements are 32-bit floats relative to the buffer start).
     */
    void uploadDeviceKv(DeviceKvBuffer target, int elementOffset,
                        float[] source, int sourceOffset, int count);

    /** Copies a float range between two device KV buffers (used on capacity growth). */
    void copyDeviceKv(DeviceKvBuffer source, int sourceElementOffset,
                      DeviceKvBuffer target, int targetElementOffset, int count);

    /** Releases a device KV buffer. Idempotent. */
    void freeDeviceKv(DeviceKvBuffer buffer);

    /**
     * Causal GQA attention over device-resident KV cache.
     *
     * <p>{@code q} is token-major {@code [seq][heads][headDim]}; the device
     * key/value buffers hold {@code [capacity][kvHeads][headDim]}; the result is
     * token-major {@code [seq][heads][headDim]}. {@code kvLen} is the number of
     * valid prefix cells and {@code pos0} the absolute position of the first
     * query token.</p>
     */
    float[] attentionDeviceKv(DeviceKvBuffer keys, DeviceKvBuffer values, float[] q,
                              int seq, int heads, int kvHeads, int headDim,
                              int kvLen, int pos0, float scale);

    /**
     * Causal GQA attention over an explicitly selected subset of device KV cells
     * (Qwen4 QSA sparse attention). {@code indices} has {@code kvLen} entries
     * naming cache cells in ascending logical position; selection is supported
     * only when {@link #supportsIndexedDeviceKv()} is true.
     */
    default float[] attentionDeviceKvIndexed(DeviceKvBuffer keys, DeviceKvBuffer values,
                                             int[] indices, float[] q, int seq, int heads,
                                             int kvHeads, int headDim, int kvLen, int pos0,
                                             float scale) {
        throw new UnsupportedOperationException("Indexed device KV attention unsupported");
    }

    /** Whether {@link #attentionDeviceKvIndexed} is implemented. */
    default boolean supportsIndexedDeviceKv() {
        return false;
    }

    /** Opaque handle for a device KV allocation. */
    interface DeviceKvBuffer {
        /** Raw device pointer (may be implementation-specific). */
        long devicePointer();

        /** Allocated size in bytes. */
        long bytes();

        /** Capacity in 32-bit float elements. */
        int elementCapacity();

        /** Whether the buffer has been released. */
        boolean isFreed();
    }
}
