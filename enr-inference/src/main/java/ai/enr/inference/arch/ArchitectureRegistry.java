package ai.enr.inference.arch;

import java.util.ArrayList;
import java.util.List;
import java.util.Optional;

/**
 * Registry of architecture adapters. New architectures are added by registering
 * a new {@link ArchitectureAdapter}; no other adapter or the engine needs to change.
 */
public final class ArchitectureRegistry {

    private final List<ArchitectureAdapter> adapters = new ArrayList<>();

    /** Registry pre-populated with the built-in adapters. */
    public static ArchitectureRegistry withBuiltins() {
        ArchitectureRegistry registry = new ArchitectureRegistry();
        registry.register(new Llama3Adapter());
        registry.register(new Qwen2Adapter());
        registry.register(new Qwen3Adapter());
        registry.register(new LlamaLayoutAdapter());
        registry.register(new Qwen35Adapter());
        registry.register(new Qwen4ExpAdapter());
        registry.register(new DeepSeekAdapter());
        return registry;
    }

    public void register(ArchitectureAdapter adapter) {
        adapters.add(adapter);
    }

    public Optional<ArchitectureAdapter> find(String family) {
        for (ArchitectureAdapter adapter : adapters) {
            if (adapter.recognizes(family)) {
                return Optional.of(adapter);
            }
        }
        return Optional.empty();
    }

    public boolean recognizes(String family) {
        return find(family).isPresent();
    }

    /** Describes a model via the adapter that recognizes its family. */
    public ArchitectureDescriptor describe(GgufModelView view) {
        String family = view.architecture();
        ArchitectureAdapter adapter = find(family).orElseThrow(() ->
                new IllegalArgumentException("No architecture adapter registered for family '" + family + "'"));
        return adapter.describe(view);
    }

    public List<String> families() {
        List<String> ids = new ArrayList<>();
        for (ArchitectureAdapter adapter : adapters) {
            ids.add(adapter.id());
        }
        return ids;
    }
}
