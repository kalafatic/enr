package ai.enr.compute.cuda;

import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.Objects;
import java.util.Set;

/**
 * Declarative kernel registration entry. A descriptor identifies the module
 * resource and device function symbol plus all compatibility constraints used
 * by {@link KernelRegistry} at planning time.
 */
public record KernelDescriptor(
        String id,
        KernelOp op,
        KernelTier tier,
        String moduleResource,
        String functionName,
        GpuProfile targetProfile,
        int minComputeCapabilityMajor,
        int minComputeCapabilityMinor,
        Set<Integer> quantTypes,
        int minInDim,
        int maxInDim,
        int minOutDim,
        int maxOutDim,
        int requiredAlignment,
        Set<ExecutionMode> modes,
        int minSeqLen,
        int maxSeqLen,
        int minBatchSize,
        int maxBatchSize,
        int minContextLength,
        int maxContextLength,
        long minAvailableVramBytes,
        boolean requiresFp16,
        boolean requiresFp16TensorCores,
        boolean requiresInt8TensorCores,
        boolean requiresDp4a,
        boolean requiresCudaGraphs,
        int priority,
        boolean enabled) {

    public KernelDescriptor {
        Objects.requireNonNull(id, "id");
        Objects.requireNonNull(op, "op");
        Objects.requireNonNull(tier, "tier");
        Objects.requireNonNull(moduleResource, "moduleResource");
        Objects.requireNonNull(functionName, "functionName");
        quantTypes = quantTypes == null
                ? Set.of() : Collections.unmodifiableSet(new LinkedHashSet<>(quantTypes));
        modes = modes == null || modes.isEmpty()
                ? Set.of(ExecutionMode.DECODE, ExecutionMode.PREFILL, ExecutionMode.GENERIC)
                : Collections.unmodifiableSet(new LinkedHashSet<>(modes));
        if (tier == KernelTier.EXACT_ARCH || tier == KernelTier.COMPATIBLE_FAMILY) {
            if (targetProfile == null || targetProfile == GpuProfile.GENERIC_CUDA
                    || targetProfile == GpuProfile.UNKNOWN) {
                throw new IllegalArgumentException(
                        "Architecture-tier kernel requires a concrete target profile: " + id);
            }
        }
        if (minComputeCapabilityMajor < 0 || minComputeCapabilityMinor < 0) {
            throw new IllegalArgumentException("Negative compute capability in " + id);
        }
        if (maxInDim > 0 && maxInDim < minInDim) {
            throw new IllegalArgumentException("maxInDim < minInDim in " + id);
        }
        if (maxOutDim > 0 && maxOutDim < minOutDim) {
            throw new IllegalArgumentException("maxOutDim < minOutDim in " + id);
        }
        if (maxSeqLen > 0 && maxSeqLen < minSeqLen) {
            throw new IllegalArgumentException("maxSeqLen < minSeqLen in " + id);
        }
        if (maxBatchSize > 0 && maxBatchSize < minBatchSize) {
            throw new IllegalArgumentException("maxBatchSize < minBatchSize in " + id);
        }
        if (maxContextLength > 0 && maxContextLength < minContextLength) {
            throw new IllegalArgumentException("maxContextLength < minContextLength in " + id);
        }
    }

    public static Builder builder(String id, KernelOp op, KernelTier tier,
                                   String moduleResource, String functionName) {
        return new Builder(id, op, tier, moduleResource, functionName);
    }

    /** Human-readable target requirement, for diagnostics. */
    public String targetDescription() {
        if (targetProfile != null && tier != KernelTier.GENERIC_CUDA) {
            return targetProfile.name() + " (" + targetProfile.target() + ")";
        }
        return "generic CUDA >= " + minComputeCapabilityMajor + "."
                + minComputeCapabilityMinor;
    }

    public static final class Builder {
        private final String id;
        private final KernelOp op;
        private final KernelTier tier;
        private final String moduleResource;
        private final String functionName;
        private GpuProfile targetProfile;
        private int minCCMajor;
        private int minCCMinor;
        private final Set<Integer> quantTypes = new LinkedHashSet<>();
        private int minInDim;
        private int maxInDim;
        private int minOutDim;
        private int maxOutDim;
        private int requiredAlignment;
        private final Set<ExecutionMode> modes = new LinkedHashSet<>(Set.of(
                ExecutionMode.DECODE, ExecutionMode.PREFILL, ExecutionMode.GENERIC));
        private int minSeqLen = 1;
        private int maxSeqLen;
        private int minBatchSize = 1;
        private int maxBatchSize;
        private int minContextLength;
        private int maxContextLength;
        private long minAvailableVramBytes;
        private boolean requiresFp16;
        private boolean requiresFp16TensorCores;
        private boolean requiresInt8TensorCores;
        private boolean requiresDp4a;
        private boolean requiresCudaGraphs;
        private int priority;
        private boolean enabled = true;

        private Builder(String id, KernelOp op, KernelTier tier,
                        String moduleResource, String functionName) {
            this.id = id;
            this.op = op;
            this.tier = tier;
            this.moduleResource = moduleResource;
            this.functionName = functionName;
        }

        public Builder targetProfile(GpuProfile value) {
            this.targetProfile = value;
            return this;
        }

        public Builder minComputeCapability(int major, int minor) {
            this.minCCMajor = major;
            this.minCCMinor = minor;
            return this;
        }

        public Builder quantTypes(int... values) {
            quantTypes.clear();
            for (int v : values) {
                quantTypes.add(v);
            }
            return this;
        }

        public Builder inDimRange(int minIn, int maxIn) {
            this.minInDim = minIn;
            this.maxInDim = maxIn;
            return this;
        }

        public Builder outDimRange(int minOut, int maxOut) {
            this.minOutDim = minOut;
            this.maxOutDim = maxOut;
            return this;
        }

        public Builder requiredAlignment(int value) {
            this.requiredAlignment = value;
            return this;
        }

        public Builder modes(ExecutionMode... values) {
            modes.clear();
            Collections.addAll(modes, values);
            return this;
        }

        public Builder seqRange(int minSeq, int maxSeq) {
            this.minSeqLen = minSeq;
            this.maxSeqLen = maxSeq;
            return this;
        }

        public Builder batchRange(int minBatch, int maxBatch) {
            this.minBatchSize = minBatch;
            this.maxBatchSize = maxBatch;
            return this;
        }

        public Builder contextRange(int minContext, int maxContext) {
            this.minContextLength = minContext;
            this.maxContextLength = maxContext;
            return this;
        }

        public Builder minAvailableVramBytes(long value) {
            this.minAvailableVramBytes = value;
            return this;
        }

        public Builder requiresFp16(boolean value) {
            this.requiresFp16 = value;
            return this;
        }

        public Builder requiresFp16TensorCores(boolean value) {
            this.requiresFp16TensorCores = value;
            return this;
        }

        public Builder requiresInt8TensorCores(boolean value) {
            this.requiresInt8TensorCores = value;
            return this;
        }

        public Builder requiresDp4a(boolean value) {
            this.requiresDp4a = value;
            return this;
        }

        public Builder requiresCudaGraphs(boolean value) {
            this.requiresCudaGraphs = value;
            return this;
        }

        public Builder priority(int value) {
            this.priority = value;
            return this;
        }

        public Builder enabled(boolean value) {
            this.enabled = value;
            return this;
        }

        public KernelDescriptor build() {
            return new KernelDescriptor(id, op, tier, moduleResource, functionName,
                    targetProfile, minCCMajor, minCCMinor, quantTypes,
                    minInDim, maxInDim, minOutDim, maxOutDim, requiredAlignment,
                    modes, minSeqLen, maxSeqLen, minBatchSize, maxBatchSize,
                    minContextLength, maxContextLength,
                    minAvailableVramBytes, requiresFp16, requiresFp16TensorCores,
                    requiresInt8TensorCores, requiresDp4a, requiresCudaGraphs,
                    priority, enabled);
        }
    }
}
