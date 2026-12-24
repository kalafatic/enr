package ai.enr.inference.hybrid;

import ai.enr.core.tensor.FloatTensor;
import ai.enr.loader.plan.ModelMemoryPlanner;
import ai.enr.loader.plan.ModelMemoryPlanner.TensorPlacement;

import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Optional;

/**
 * Runtime placement context shared between model weights and the
 * {@link HybridComputeBackend}. It holds the planned placement of every model
 * tensor (keyed by tensor name) and resolves the placement of the actual weight
 * objects passed to backend operations.
 *
 * <p>Quantized weights carry their tensor name directly ({@link
 * ai.enr.core.tensor.QuantizedWeight#source()}); F32 weights are registered by
 * {@code ModelWeights} when materialized, keyed by object identity.</p>
 */
public final class HybridPlacementContext {

    private final Map<String, TensorPlacement> placementByTensor;
    private final long expertCacheBytes;
    private final Map<FloatTensor, String> f32Sources =
            Collections.synchronizedMap(new IdentityHashMap<>());

    private HybridPlacementContext(Map<String, TensorPlacement> placementByTensor,
                                   long expertCacheBytes) {
        this.placementByTensor = Collections.unmodifiableMap(new LinkedHashMap<>(placementByTensor));
        this.expertCacheBytes = expertCacheBytes;
    }

    public static HybridPlacementContext fromPlan(ModelMemoryPlanner.Plan plan) {
        Map<String, TensorPlacement> map = new LinkedHashMap<>();
        for (ModelMemoryPlanner.TensorPlan t : plan.tensors()) {
            map.put(t.name(), t.placement());
        }
        return new HybridPlacementContext(map, plan.expertCacheBytes());
    }

    /** Context with an active GPU expert cache budget (used by synthetic tests). */
    public static HybridPlacementContext of(Map<String, TensorPlacement> placementByTensor) {
        return new HybridPlacementContext(placementByTensor == null ? Map.of() : placementByTensor,
                Long.MAX_VALUE);
    }

    public static HybridPlacementContext of(Map<String, TensorPlacement> placementByTensor,
                                            long expertCacheBytes) {
        return new HybridPlacementContext(placementByTensor == null ? Map.of() : placementByTensor,
                expertCacheBytes);
    }

    /** Device bytes available for streamed MoE expert caching; 0 disables GPU streaming. */
    public long expertCacheBytes() {
        return expertCacheBytes;
    }

    /** Records that a materialized F32 tensor object corresponds to a model tensor name. */
    public void registerF32(String name, FloatTensor tensor) {
        if (name != null && tensor != null) {
            f32Sources.put(tensor, name);
        }
    }

    public Map<String, TensorPlacement> placements() {
        return placementByTensor;
    }

    public Optional<TensorPlacement> placementOfSource(String source) {
        if (source == null) {
            return Optional.empty();
        }
        return Optional.ofNullable(placementByTensor.get(source));
    }

    public Optional<TensorPlacement> placementOfF32(FloatTensor tensor) {
        if (tensor == null) {
            return Optional.empty();
        }
        String name = f32Sources.get(tensor);
        return placementOfSource(name);
    }

    public long count(TensorPlacement placement) {
        long n = 0;
        for (TensorPlacement p : placementByTensor.values()) {
            if (p == placement) {
                n++;
            }
        }
        return n;
    }
}
