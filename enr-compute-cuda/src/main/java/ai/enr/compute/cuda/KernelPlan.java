package ai.enr.compute.cuda;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Predicate;

/**
 * Planning-time cache of kernel selections for one backend/model. Each unique
 * {@link KernelQuery} is resolved once against the capability snapshot and
 * registry; execution paths reuse the immutable selection without rescanning
 * the registry on every launch.
 */
public final class KernelPlan {

    private final GpuCapabilities capabilities;
    private final KernelRegistry registry;
    private final Predicate<KernelDescriptor> runtimeAvailable;
    private final ConcurrentHashMap<KernelQuery, KernelSelection> selections =
            new ConcurrentHashMap<>();

    public KernelPlan(GpuCapabilities capabilities, KernelRegistry registry,
                      Predicate<KernelDescriptor> runtimeAvailable) {
        this.capabilities = capabilities;
        this.registry = registry;
        this.runtimeAvailable = runtimeAvailable;
    }

    public GpuCapabilities capabilities() {
        return capabilities;
    }

    public KernelRegistry registry() {
        return registry;
    }

    public KernelSelection select(KernelQuery query) {
        KernelSelection existing = selections.get(query);
        if (existing != null) {
            return existing;
        }
        KernelSelection computed = registry.select(capabilities, query, runtimeAvailable);
        KernelSelection raced = selections.putIfAbsent(query, computed);
        return raced != null ? raced : computed;
    }

    public KernelSelection selectRequired(KernelQuery query) {
        KernelSelection selection = select(query);
        if (!selection.available()) {
            throw new KernelRegistry.KernelUnavailableException(selection.reason(), selection);
        }
        return selection;
    }

    /** Number of distinct queries planned so far (diagnostics/tests). */
    public int plannedQueries() {
        return selections.size();
    }

    public Map<KernelQuery, KernelSelection> snapshot() {
        return Map.copyOf(selections);
    }

    public void invalidate() {
        selections.clear();
    }
}
