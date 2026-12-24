package ai.enr.inference;

import ai.enr.compute.DeviceKvBackend;
import ai.enr.compute.DeviceKvBackend.DeviceKvBuffer;
import ai.enr.core.json.JsonObject;
import ai.enr.loader.plan.ModelMemoryPlanner.KvPlacement;

/**
 * Per-session KV cache with dynamic, geometric growth. Session-private: one
 * instance per generation session, never shared between concurrent requests.
 *
 * <p>Storage is allocated lazily and grows with the actual sequence length, not
 * the model's theoretical maximum context window. Each layer starts unallocated;
 * on the first append a small initial capacity is reserved, and when the running
 * sequence outgrows it the cache doubles (or jumps directly to the required size
 * for a large prefill), copying preserved K/V values. Layout per layer:
 * {@code [kvSeqLen][kvHead][headDim]}.</p>
 *
 * <p>Layers can be host-resident ({@code float[]}) or device-resident through a
 * {@link DeviceKvBackend}. In device layers only newly appended tokens are
 * uploaded to the device buffer; attention executes directly against the device
 * buffer and the host does not retain a mirror copy. A {@code HYBRID} placement
 * assigns the first configured number of attention layers to the device and the
 * remainder to the host; the per-layer decision is applied at first append and
 * preserved for the lifetime of the session.</p>
 */
public final class KVCache {

    private static final int DEFAULT_INITIAL_CAPACITY = 256;
    private static final float DEFAULT_GROWTH_FACTOR = 2.0f;

    private final int numLayers;
    private final int numKvHeads;
    private final int keyHeadDim;
    private final int valueHeadDim;
    private final int maxCapacity;
    private final int initialCapacity;
    private final float growthFactor;
    private final KvPlacement requestedPlacement;
    private final int gpuLayerLimit;
    private final DeviceKvBackend deviceBackend;
    private final float[][] keyCaches;
    private final float[][] valueCaches;
    private final DeviceKvBuffer[] deviceKeys;
    private final DeviceKvBuffer[] deviceValues;
    private final boolean[] deviceLayer;
    private int deviceLayerCount;
    private int hostLayerCount;
    private int size;
    private int capacity;

    public KVCache(int numLayers, int numKvHeads, int headDim, int maxCapacity) {
        this(numLayers, numKvHeads, headDim, headDim, maxCapacity,
                Math.min(maxCapacity, DEFAULT_INITIAL_CAPACITY), DEFAULT_GROWTH_FACTOR);
    }

    public KVCache(int numLayers, int numKvHeads, int headDim, int maxCapacity, int initialCapacity) {
        this(numLayers, numKvHeads, headDim, headDim, maxCapacity, initialCapacity, DEFAULT_GROWTH_FACTOR);
    }

    public KVCache(int numLayers, int numKvHeads, int headDim, int maxCapacity,
                   int initialCapacity, float growthFactor) {
        this(numLayers, numKvHeads, headDim, headDim, maxCapacity, initialCapacity, growthFactor);
    }

    /** KV cache with distinct key and value head dimensions (e.g. MiMo2). */
    public static KVCache withHeadDims(int numLayers, int numKvHeads,
                                       int keyHeadDim, int valueHeadDim, int maxCapacity) {
        return new KVCache(numLayers, numKvHeads, keyHeadDim, valueHeadDim, maxCapacity,
                Math.min(maxCapacity, DEFAULT_INITIAL_CAPACITY), DEFAULT_GROWTH_FACTOR);
    }

    /**
     * KV cache with an explicit placement policy. {@code gpuLayers} is the
     * number of attention layers placed on the device for {@code HYBRID} (ignored
     * for {@code GPU_RESIDENT}/{@code HOST_RESIDENT}); a GPU placement requires
     * an available {@link DeviceKvBackend} and fails explicitly otherwise.
     */
    public static KVCache withHeadDimsPlaced(int numLayers, int numKvHeads,
                                             int keyHeadDim, int valueHeadDim, int maxCapacity,
                                             KvPlacement placement, int gpuLayers,
                                             DeviceKvBackend backend) {
        return new KVCache(numLayers, numKvHeads, keyHeadDim, valueHeadDim, maxCapacity,
                Math.min(maxCapacity, DEFAULT_INITIAL_CAPACITY), DEFAULT_GROWTH_FACTOR,
                placement, gpuLayers, backend);
    }

    public KVCache(int numLayers, int numKvHeads, int keyHeadDim, int valueHeadDim,
                   int maxCapacity, int initialCapacity, float growthFactor) {
        this(numLayers, numKvHeads, keyHeadDim, valueHeadDim, maxCapacity, initialCapacity,
                growthFactor, KvPlacement.HOST_RESIDENT, 0, null);
    }

    public KVCache(int numLayers, int numKvHeads, int keyHeadDim, int valueHeadDim,
                   int maxCapacity, int initialCapacity, float growthFactor,
                   KvPlacement placement, int gpuLayers, DeviceKvBackend backend) {
        if (numLayers <= 0 || numKvHeads <= 0 || keyHeadDim <= 0 || valueHeadDim <= 0
                || maxCapacity <= 0) {
            throw new IllegalArgumentException("Invalid KV cache dimensions");
        }
        KvPlacement effectiveRequest = placement == null ? KvPlacement.HOST_RESIDENT : placement;
        int limit = effectiveRequest == KvPlacement.GPU_RESIDENT
                ? Integer.MAX_VALUE : Math.max(0, gpuLayers);
        if (effectiveRequest == KvPlacement.GPU_RESIDENT
                || (effectiveRequest == KvPlacement.HYBRID && limit > 0)) {
            if (backend == null || !backend.deviceKvAvailable()) {
                throw new IllegalStateException("KV placement " + effectiveRequest
                        + " requested but no device KV backend is available");
            }
        }
        this.numLayers = numLayers;
        this.numKvHeads = numKvHeads;
        this.keyHeadDim = keyHeadDim;
        this.valueHeadDim = valueHeadDim;
        this.maxCapacity = maxCapacity;
        this.initialCapacity = Math.max(1, Math.min(initialCapacity, maxCapacity));
        this.growthFactor = growthFactor <= 1.0f ? DEFAULT_GROWTH_FACTOR : growthFactor;
        this.requestedPlacement = effectiveRequest;
        this.gpuLayerLimit = limit;
        this.deviceBackend = backend;
        this.keyCaches = new float[numLayers][];
        this.valueCaches = new float[numLayers][];
        this.deviceKeys = new DeviceKvBuffer[numLayers];
        this.deviceValues = new DeviceKvBuffer[numLayers];
        this.deviceLayer = new boolean[numLayers];
        this.deviceLayerCount = 0;
        this.hostLayerCount = 0;
        this.size = 0;
        this.capacity = 0;
    }

    public int numKvHeads() {
        return numKvHeads;
    }

    public int keyHeadDim() {
        return keyHeadDim;
    }

    public int valueHeadDim() {
        return valueHeadDim;
    }

    /** Number of tokens currently stored. */
    public int size() {
        return size;
    }

    /** Currently allocated token capacity (0 until the first append). */
    public int capacity() {
        return capacity;
    }

    /** Hard upper bound on token capacity (the configured context window). */
    public int maxCapacity() {
        return maxCapacity;
    }

    public boolean isEmpty() {
        return size == 0;
    }

    /** Requested KV placement policy supplied at construction. */
    public KvPlacement requestedPlacement() {
        return requestedPlacement;
    }

    /**
     * Effective placement of the storage actually in use: GPU when all allocated
     * layers are device-resident, HYBRID when both device and host layers were
     * allocated, otherwise host (or the requested policy before allocation).
     */
    public KvPlacement effectivePlacement() {
        if (deviceLayerCount > 0 && hostLayerCount > 0) {
            return KvPlacement.HYBRID;
        }
        if (deviceLayerCount > 0) {
            return KvPlacement.GPU_RESIDENT;
        }
        if (hostLayerCount > 0) {
            return KvPlacement.HOST_RESIDENT;
        }
        return requestedPlacement;
    }

    /** Whether the given layer's KV storage is device-resident. */
    public boolean isDeviceLayer(int layer) {
        return layer >= 0 && layer < numLayers && deviceLayer[layer];
    }

    /** Number of layers whose KV storage is device-resident. */
    public int deviceLayerCount() {
        return deviceLayerCount;
    }

    /** Number of layers whose KV storage is host-resident. */
    public int hostLayerCount() {
        return hostLayerCount;
    }

    private boolean assignDeviceForNewLayer() {
        if (requestedPlacement == KvPlacement.GPU_RESIDENT) {
            return true;
        }
        return requestedPlacement == KvPlacement.HYBRID && deviceLayerCount < gpuLayerLimit;
    }

    /**
     * Appends {@code tokenCount} tokens' keys/values for the given layer,
     * growing storage as needed. Layout per layer: [kvSeqLen][kvHead][headDim].
     */
    public void append(int layer, float[] keys, float[] values, int tokenCount) {
        if (layer < 0 || layer >= numLayers) {
            throw new IllegalArgumentException("Invalid KV layer " + layer);
        }
        int required = size + tokenCount;
        if (required > maxCapacity) {
            throw new IllegalStateException("KV cache capacity exceeded: required " + required
                    + " tokens, configured max " + maxCapacity);
        }
        boolean firstAppend = keyCaches[layer] == null && deviceKeys[layer] == null;
        if (required > capacity) {
            grow(required);
        }
        if (firstAppend) {
            deviceLayer[layer] = assignDeviceForNewLayer();
        }
        int keyElements = numKvHeads * keyHeadDim;
        int valueElements = numKvHeads * valueHeadDim;
        if (keys.length != tokenCount * keyElements || values.length != tokenCount * valueElements) {
            throw new IllegalArgumentException("KV append size mismatch: tokens=" + tokenCount
                    + ", keys=" + keys.length + " (expected " + tokenCount * keyElements
                    + "), values=" + values.length + " (expected " + tokenCount * valueElements + ")");
        }
        if (isDeviceLayer(layer)) {
            if (deviceKeys[layer] == null) {
                allocateDeviceLayer(layer);
            }
            deviceBackend.uploadDeviceKv(deviceKeys[layer], size * keyElements,
                    keys, 0, keys.length);
            deviceBackend.uploadDeviceKv(deviceValues[layer], size * valueElements,
                    values, 0, values.length);
        } else {
            float[] keyCache = keyCaches[layer];
            if (keyCache == null) {
                keyCache = new float[keyElements * capacity];
                keyCaches[layer] = keyCache;
                valueCaches[layer] = new float[valueElements * capacity];
                hostLayerCount++;
            }
            System.arraycopy(keys, 0, keyCache, size * keyElements, keys.length);
            System.arraycopy(values, 0, valueCaches[layer], size * valueElements, values.length);
        }
        if (layer == numLayers - 1) {
            size += tokenCount;
        }
    }

    private void allocateDeviceLayer(int layer) {
        long keyElements = (long) numKvHeads * capacity * keyHeadDim;
        long valueElements = (long) numKvHeads * capacity * valueHeadDim;
        if (keyElements > Integer.MAX_VALUE || valueElements > Integer.MAX_VALUE) {
            deviceLayer[layer] = false;
            throw new IllegalStateException("Device KV layer too large: keyElements="
                    + keyElements + " valueElements=" + valueElements);
        }
        DeviceKvBuffer keyBuf = null;
        DeviceKvBuffer valBuf = null;
        try {
            keyBuf = deviceBackend.allocateDeviceKv(keyElements * 4L);
            valBuf = deviceBackend.allocateDeviceKv(valueElements * 4L);
        } catch (RuntimeException | Error e) {
            if (keyBuf != null && !keyBuf.isFreed()) {
                try { deviceBackend.freeDeviceKv(keyBuf); } catch (RuntimeException ignored) {}
            }
            if (valBuf != null && !valBuf.isFreed()) {
                try { deviceBackend.freeDeviceKv(valBuf); } catch (RuntimeException ignored) {}
            }
            deviceLayer[layer] = false;
            throw new IllegalStateException("Device KV allocation failed for layer " + layer
                    + " (" + (keyElements + valueElements) * 4L + " bytes): " + e.getMessage(), e);
        }
        deviceKeys[layer] = keyBuf;
        deviceValues[layer] = valBuf;
        deviceLayerCount++;
    }

    /**
     * Grows all allocated layers to the new capacity, preserving existing K/V
     * values. New buffers are allocated for every layer first; only after all
     * allocations and copies succeed are old buffers replaced and released, so a
     * failure leaves the previous capacity and contents intact.
     */
    private void grow(int required) {
        int newCapacity = computeNewCapacity(required);
        int oldKeyElements = numKvHeads * capacity * keyHeadDim;
        int oldValueElements = numKvHeads * capacity * valueHeadDim;
        int newKeyElements = numKvHeads * newCapacity * keyHeadDim;
        int newValueElements = numKvHeads * newCapacity * valueHeadDim;
        float[][] newHostK = new float[numLayers][];
        float[][] newHostV = new float[numLayers][];
        DeviceKvBuffer[] newDevK = new DeviceKvBuffer[numLayers];
        DeviceKvBuffer[] newDevV = new DeviceKvBuffer[numLayers];
        try {
            for (int layer = 0; layer < numLayers; layer++) {
                if (isDeviceLayer(layer) && deviceKeys[layer] != null) {
                    DeviceKvBuffer nk = deviceBackend.allocateDeviceKv((long) newKeyElements * 4L);
                    newDevK[layer] = nk;
                    DeviceKvBuffer nv = deviceBackend.allocateDeviceKv((long) newValueElements * 4L);
                    newDevV[layer] = nv;
                    if (capacity > 0) {
                        deviceBackend.copyDeviceKv(deviceKeys[layer], 0, nk, 0, oldKeyElements);
                        deviceBackend.copyDeviceKv(deviceValues[layer], 0, nv, 0, oldValueElements);
                    }
                } else if (keyCaches[layer] != null) {
                    float[] newK = new float[newKeyElements];
                    float[] newV = new float[newValueElements];
                    if (capacity > 0) {
                        System.arraycopy(keyCaches[layer], 0, newK, 0, oldKeyElements);
                        System.arraycopy(valueCaches[layer], 0, newV, 0, oldValueElements);
                    }
                    newHostK[layer] = newK;
                    newHostV[layer] = newV;
                }
            }
        } catch (RuntimeException | Error e) {
            releaseNewDeviceBuffers(newDevK, newDevV);
            if (e instanceof OutOfMemoryError) {
                throw new IllegalStateException("KV cache growth to " + newCapacity
                        + " tokens failed (out of memory); required " + required, e);
            }
            if (e instanceof RuntimeException re) {
                throw re;
            }
            throw new IllegalStateException("KV cache growth to " + newCapacity
                    + " tokens failed: " + e.getMessage(), e);
        }
        // Commit: swap in the new buffers, then release the old ones.
        for (int layer = 0; layer < numLayers; layer++) {
            if (isDeviceLayer(layer) && newDevK[layer] != null) {
                DeviceKvBuffer oldK = deviceKeys[layer];
                DeviceKvBuffer oldV = deviceValues[layer];
                deviceKeys[layer] = newDevK[layer];
                deviceValues[layer] = newDevV[layer];
                releaseBuffer(oldK);
                releaseBuffer(oldV);
            } else if (newHostK[layer] != null) {
                keyCaches[layer] = newHostK[layer];
                valueCaches[layer] = newHostV[layer];
            }
        }
        capacity = newCapacity;
    }

    private void releaseNewDeviceBuffers(DeviceKvBuffer[] newDevK, DeviceKvBuffer[] newDevV) {
        for (int layer = 0; layer < numLayers; layer++) {
            releaseBuffer(newDevK[layer]);
            releaseBuffer(newDevV[layer]);
        }
    }

    private void releaseBuffer(DeviceKvBuffer buffer) {
        if (buffer == null || buffer.isFreed()) {
            return;
        }
        deviceBackend.freeDeviceKv(buffer);
    }

    /** Geometric growth: double (or jump to the required size for a large prefill). */
    private int computeNewCapacity(int required) {
        int grown = (int) Math.ceil(capacity * growthFactor);
        if (grown < initialCapacity) {
            grown = initialCapacity;
        }
        if (grown < required) {
            grown = required;
        }
        return Math.min(grown, maxCapacity);
    }

    /**
     * Host key buffer for {@code layer}. Throws when the layer is device-resident
     * (use {@link #attentionDevice} / device buffer accessors) so device KV is
     * never silently treated as host storage.
     */
    public float[] keyCache(int layer) {
        if (isDeviceLayer(layer)) {
            throw new IllegalStateException("KV layer " + layer
                    + " is device-resident; host mirror is not available");
        }
        return keyCaches[layer];
    }

    /** Host value buffer for {@code layer}; throws when device-resident. */
    public float[] valueCache(int layer) {
        if (isDeviceLayer(layer)) {
            throw new IllegalStateException("KV layer " + layer
                    + " is device-resident; host mirror is not available");
        }
        return valueCaches[layer];
    }

    /** Device key buffer handle for a device-resident layer. */
    public DeviceKvBuffer deviceKeyBuffer(int layer) {
        return deviceKeys[layer];
    }

    /** Device value buffer handle for a device-resident layer. */
    public DeviceKvBuffer deviceValueBuffer(int layer) {
        return deviceValues[layer];
    }

    /** Whether indexed (sparse-selected) device KV attention is supported. */
    public boolean supportsIndexedDeviceAttention() {
        return deviceBackend != null && deviceBackend.supportsIndexedDeviceKv();
    }

    /** Executes causal GQA attention against a device-resident layer's KV buffers. */
    public float[] attentionDevice(int layer, float[] q, int seq, int heads, int kvHeads,
                                   int headDim, int kvLen, int pos0, float scale) {
        if (!isDeviceLayer(layer)) {
            throw new IllegalStateException("KV layer " + layer + " is not device-resident");
        }
        if (deviceBackend == null) {
            throw new IllegalStateException("Device KV backend unavailable");
        }
        return deviceBackend.attentionDeviceKv(deviceKeys[layer], deviceValues[layer],
                q, seq, heads, kvHeads, headDim, kvLen, pos0, scale);
    }

    /** Executes indexed/sparse-selected device KV attention for a device layer. */
    public float[] attentionDeviceIndexed(int layer, float[] q, int[] indices, int seq,
                                          int heads, int kvHeads, int headDim, int kvLen,
                                          int pos0, float scale) {
        if (!isDeviceLayer(layer)) {
            throw new IllegalStateException("KV layer " + layer + " is not device-resident");
        }
        if (deviceBackend == null) {
            throw new IllegalStateException("Device KV backend unavailable");
        }
        return deviceBackend.attentionDeviceKvIndexed(deviceKeys[layer], deviceValues[layer],
                indices, q, seq, heads, kvHeads, headDim, kvLen, pos0, scale);
    }

    /** Releases all buffers and resets the sequence and capacity. */
    public void clear() {
        RuntimeException first = null;
        for (int i = 0; i < numLayers; i++) {
            DeviceKvBuffer dk = deviceKeys[i];
            DeviceKvBuffer dv = deviceValues[i];
            try {
                releaseBuffer(dk);
            } catch (RuntimeException e) {
                if (first == null) first = e;
            }
            try {
                releaseBuffer(dv);
            } catch (RuntimeException e) {
                if (first == null) first = e;
            }
            deviceKeys[i] = null;
            deviceValues[i] = null;
            deviceLayer[i] = false;
            keyCaches[i] = null;
            valueCaches[i] = null;
        }
        deviceLayerCount = 0;
        hostLayerCount = 0;
        size = 0;
        capacity = 0;
        if (first != null) {
            throw first;
        }
    }

    /** Bytes currently allocated for host-resident key and value storage. */
    public long hostAllocatedBytes() {
        return (long) hostLayerCount * numKvHeads * capacity
                * (keyHeadDim + valueHeadDim) * 4L;
    }

    /** Bytes currently allocated for device-resident key and value storage. */
    public long gpuAllocatedBytes() {
        long total = 0;
        for (int i = 0; i < numLayers; i++) {
            DeviceKvBuffer dk = deviceKeys[i];
            DeviceKvBuffer dv = deviceValues[i];
            if (dk != null && !dk.isFreed()) {
                total += dk.bytes();
            }
            if (dv != null && !dv.isFreed()) {
                total += dv.bytes();
            }
        }
        return total;
    }

    /** Bytes currently allocated across host and device KV storage. */
    public long allocatedBytes() {
        return hostAllocatedBytes() + gpuAllocatedBytes();
    }

    /** Bytes that would be allocated at the configured maximum context window. */
    public long maxBytes() {
        return (long) numLayers * numKvHeads * maxCapacity
                * (keyHeadDim + valueHeadDim) * 4L;
    }

    /** Actual KV placement, layer counts and memory usage as machine-readable metrics. */
    public JsonObject metrics() {
        JsonObject o = new JsonObject();
        o.put("requested_placement", requestedPlacement.name());
        o.put("placement", effectivePlacement().name());
        o.put("gpu_layers", deviceLayerCount);
        o.put("host_layers", hostLayerCount);
        o.put("capacity_tokens", capacity);
        o.put("sequence_tokens", size);
        o.put("max_capacity_tokens", maxCapacity);
        o.put("allocated_bytes", allocatedBytes());
        o.put("gpu_bytes", gpuAllocatedBytes());
        o.put("host_bytes", hostAllocatedBytes());
        return o;
    }

    /** @deprecated use {@link #allocatedBytes()} for the live footprint. */
    @Deprecated
    public long estimatedBytes() {
        return allocatedBytes();
    }
}
