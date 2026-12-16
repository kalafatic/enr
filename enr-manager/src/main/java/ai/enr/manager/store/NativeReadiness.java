package ai.enr.manager.store;

import ai.enr.inference.arch.ArchitectureDescriptor;
import ai.enr.inference.arch.ExecutionPlan;
import ai.enr.inference.arch.ModelIntrospector;
import ai.enr.loader.api.LoadException;
import ai.enr.loader.gguf.GgufReader;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Native execution readiness for one local model artifact, derived from the
 * shared architecture framework: architecture recognition plus the
 * {@link ExecutionPlan} produced by the {@link ModelIntrospector}. This is the
 * single readiness signal used by routing, diagnostics and the UI — a model is
 * only treated as natively executable when its architecture is recognized and
 * every required capability is implemented by the shared engine.
 */
public record NativeReadiness(String architecture, boolean executable, List<String> missing,
                              String reason) {

    public static NativeReadiness missingArtifact() {
        return new NativeReadiness("", false, List.of(), "model artifact is missing");
    }

    public static NativeReadiness legacyEvo() {
        return new NativeReadiness("evo", true, List.of(),
                "legacy EVO native container (GGUF planner not applicable)");
    }

    /** Evaluates native readiness for a GGUF artifact via the architecture planner. */
    public static NativeReadiness evaluate(Path file, String format) {
        if (file == null || !Files.isRegularFile(file)) {
            return missingArtifact();
        }
        if (!"gguf".equalsIgnoreCase(format)) {
            return legacyEvo();
        }
        try {
            ExecutionPlan plan = new ModelIntrospector().introspect(file);
            ArchitectureDescriptor descriptor = plan.descriptor();
            List<String> missing = new ArrayList<>();
            for (ExecutionPlan.MissingCapability gap : plan.missing()) {
                missing.add(gap.capability().name() + ": " + gap.reason());
            }
            String reason = plan.executable()
                    ? "architecture '" + descriptor.family() + "' is executable by the ENR native engine"
                    : "architecture '" + descriptor.family() + "' is not executable: missing "
                            + String.join("; ", missing);
            return new NativeReadiness(descriptor.family(), plan.executable(), missing, reason);
        } catch (Exception e) {
            String arch = peekArchitecture(file);
            String reason = e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage();
            return new NativeReadiness(arch, false, List.of(), reason);
        }
    }

    /** Best-effort architecture family from GGUF metadata when planning fails. */
    private static String peekArchitecture(Path file) {
        try {
            GgufReader.GgufMetadata metadata = new GgufReader().inspect(file);
            Object arch = metadata.kv().get("general.architecture");
            return arch == null ? "" : String.valueOf(arch);
        } catch (Exception e) {
            return "";
        }
    }
}
