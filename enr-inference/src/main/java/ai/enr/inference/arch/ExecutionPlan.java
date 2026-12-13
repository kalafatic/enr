package ai.enr.inference.arch;

import ai.enr.inference.arch.ArchitectureDescriptor.Capability;
import java.util.List;

/**
 * The result of planning execution of a recognized architecture against the
 * engine's capabilities: whether it is executable end-to-end, and, if not, the
 * precise list of missing capabilities with reasons. Unsupported operations are
 * never silently approximated — they surface here as explicit gaps.
 */
public record ExecutionPlan(ArchitectureDescriptor descriptor, boolean executable,
                            List<MissingCapability> missing) {

    public record MissingCapability(Capability capability, String reason) {
    }
}
