package ai.enr.compute.cuda;

/**
 * Kernel operation kinds tracked by the CUDA kernel registry. New operations
 * can be added without changing the selection algorithm.
 */
public enum KernelOp {
    MATMUL_F32,
    MATMUL_F16,
    QUANT_MATVEC,
    QUANT_MATVEC_ADD,
    QUANT_MATVEC_QKV,
    QUANT_MATVEC_MMVQ,
    QUANT_MATMUL,
    QUANT_REPACK,
    DEQUANT,
    RMSNORM,
    RMSNORM_GATED,
    RMSNORM_PROJECTION_FUSION,
    ROPE,
    ROPE_HYBRID,
    ROPE_FUSED_QKV,
    KV_APPEND,
    ATTENTION_PREFILL,
    ATTENTION_DECODE,
    ATTENTION_HYBRID,
    MLA_DECODE,
    MLP_FUSION,
    ACTIVATION,
    EMBEDDING,
    ARGMAX,
    CUDA_GRAPH,
    PREFIX_CACHE,
    PROMPT_LOOKUP,
    STRUCTURED_OUTPUT,
    CODING_CONTEXT,
    MISC
}
