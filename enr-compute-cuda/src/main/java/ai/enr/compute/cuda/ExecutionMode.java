package ai.enr.compute.cuda;

/** Execution phase of a kernel request. */
public enum ExecutionMode {
    DECODE,
    PREFILL,
    GENERIC;

    public static ExecutionMode fromSequenceLength(int seqLen) {
        if (seqLen <= 0) {
            return GENERIC;
        }
        return seqLen == 1 ? DECODE : PREFILL;
    }
}
