package ai.enr.inference.arch;

import ai.enr.loader.api.LoadException;
import ai.enr.loader.gguf.GgufReader;
import java.nio.file.Path;

/**
 * Entry point for architecture introspection: reads a GGUF's metadata (without
 * applying the execution-support gate), recognizes it through the
 * {@link ArchitectureRegistry}, and returns an {@link ExecutionPlan} that states
 * whether the shared engine can execute it and — if not — exactly which
 * capabilities are missing and why.
 */
public final class ModelIntrospector {

    private final ArchitectureRegistry registry;
    private final ExecutionPlanner planner;
    private final RuntimeCapabilities runtime;

    public ModelIntrospector() {
        this(ArchitectureRegistry.withBuiltins(), new ExecutionPlanner(), RuntimeCapabilities.current());
    }

    public ModelIntrospector(ArchitectureRegistry registry, ExecutionPlanner planner, RuntimeCapabilities runtime) {
        this.registry = registry;
        this.planner = planner;
        this.runtime = runtime;
    }

    public ArchitectureRegistry registry() {
        return registry;
    }

    public ExecutionPlan introspect(Path path) throws LoadException {
        GgufReader.GgufMetadata metadata = new GgufReader().inspect(path);
        GgufModelView view = new GgufModelView(metadata.kv(), metadata.tensorNames());
        ArchitectureAdapter adapter = registry.find(view.architecture()).orElseThrow(() ->
                new IllegalArgumentException("No architecture adapter registered for family '"
                        + view.architecture() + "'"));
        ArchitectureDescriptor descriptor = adapter.describe(view);
        return planner.plan(descriptor, runtime, adapter.supportStatus());
    }
}
