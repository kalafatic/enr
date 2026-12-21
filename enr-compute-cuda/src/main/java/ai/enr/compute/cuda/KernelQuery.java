package ai.enr.compute.cuda;

/**
 * Complete selection request for one kernel invocation plan. All dimensions,
 * quantization/type, batch/sequence, context length, execution mode, memory
 * demand and required feature set participate in selection.
 */
public record KernelQuery(
        KernelOp op,
        int ggmlType,
        int inDim,
        int outDim,
        int seqLen,
        int batchSize,
        int headDim,
        int heads,
        int kvHeads,
        int contextLength,
        int nkey,
        ExecutionMode mode,
        long requiredVramBytes,
        long availableVramBytes,
        boolean requiresFp16,
        boolean requiresFp16TensorCores,
        boolean requiresInt8TensorCores,
        boolean requiresDp4a,
        boolean requiresCudaGraphs) {

    public KernelQuery {
        if (op == null) {
            throw new IllegalArgumentException("op is required");
        }
        if (mode == null) {
            mode = ExecutionMode.fromSequenceLength(seqLen);
        }
    }

    public static Builder builder(KernelOp op) {
        return new Builder(op);
    }

    public static final class Builder {
        private final KernelOp op;
        private int ggmlType = -1;
        private int inDim;
        private int outDim;
        private int seqLen = 1;
        private int batchSize = 1;
        private int headDim;
        private int heads;
        private int kvHeads;
        private int contextLength;
        private int nkey;
        private ExecutionMode mode;
        private long requiredVramBytes;
        private long availableVramBytes;
        private boolean requiresFp16;
        private boolean requiresFp16TensorCores;
        private boolean requiresInt8TensorCores;
        private boolean requiresDp4a;
        private boolean requiresCudaGraphs;

        private Builder(KernelOp op) {
            this.op = op;
        }

        public Builder ggmlType(int value) {
            this.ggmlType = value;
            return this;
        }

        public Builder inDim(int value) {
            this.inDim = value;
            return this;
        }

        public Builder outDim(int value) {
            this.outDim = value;
            return this;
        }

        public Builder seqLen(int value) {
            this.seqLen = value;
            if (value > 1) {
                this.batchSize = Math.max(this.batchSize, value);
            }
            return this;
        }

        public Builder batchSize(int value) {
            this.batchSize = value;
            return this;
        }

        public Builder headDim(int value) {
            this.headDim = value;
            return this;
        }

        public Builder heads(int value) {
            this.heads = value;
            return this;
        }

        public Builder kvHeads(int value) {
            this.kvHeads = value;
            return this;
        }

        public Builder contextLength(int value) {
            this.contextLength = value;
            return this;
        }

        public Builder nkey(int value) {
            this.nkey = value;
            return this;
        }

        public Builder mode(ExecutionMode value) {
            this.mode = value;
            return this;
        }

        public Builder requiredVramBytes(long value) {
            this.requiredVramBytes = value;
            return this;
        }

        public Builder availableVramBytes(long value) {
            this.availableVramBytes = value;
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

        public KernelQuery build() {
            return new KernelQuery(op, ggmlType, inDim, outDim, seqLen, batchSize,
                    headDim, heads, kvHeads, contextLength, nkey, mode,
                    requiredVramBytes, availableVramBytes, requiresFp16,
                    requiresFp16TensorCores, requiresInt8TensorCores,
                    requiresDp4a, requiresCudaGraphs);
        }
    }
}
