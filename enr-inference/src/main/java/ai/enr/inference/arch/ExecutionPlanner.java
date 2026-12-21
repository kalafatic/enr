package ai.enr.inference.arch;

import ai.enr.inference.arch.ArchitectureDescriptor.Capability;
import ai.enr.inference.arch.ExecutionPlan.MissingCapability;
import java.util.ArrayList;
import java.util.List;

/**
 * Builds an {@link ExecutionPlan} from an architecture descriptor and the
 * engine's {@link RuntimeCapabilities}. This is where recognition meets execution:
 * a recognized architecture is only executable if every required capability is
 * present, otherwise every gap is reported explicitly.
 */
public final class ExecutionPlanner {

    public ExecutionPlan plan(ArchitectureDescriptor descriptor, RuntimeCapabilities runtime) {
        return plan(descriptor, runtime, ArchitectureAdapter.SupportStatus.EXPERIMENTAL);
    }

    public ExecutionPlan plan(ArchitectureDescriptor descriptor, RuntimeCapabilities runtime,
                              ArchitectureAdapter.SupportStatus supportStatus) {
        List<MissingCapability> missing = new ArrayList<>();
        for (Capability capability : descriptor.requiredCapabilities()) {
            if (runtime.executable().contains(capability)) {
                continue;
            }
            String reason = runtime.primitivesImplemented().contains(capability)
                    ? "primitive implemented and numerically verified; layer wiring pending"
                    : "not implemented in the shared execution engine";
            missing.add(new MissingCapability(capability, reason));
        }
        return new ExecutionPlan(descriptor, missing.isEmpty(), List.copyOf(missing),
                supportStatus == null ? ArchitectureAdapter.SupportStatus.EXPERIMENTAL : supportStatus);
    }
}
