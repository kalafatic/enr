package ai.enr.compute.cuda;

import ai.enr.core.gguf.GgufQuant;

import java.util.ArrayList;
import java.util.List;

/**
 * Built-in kernel registrations for the existing PTX modules plus the isolated
 * Blackwell SM120 specialization module.
 *
 * <p>All existing generic CUDA kernels remain registered as the reference and
 * fallback tier. Their minimum compute capability reflects the PTX target of
 * the resource they live in (the base module targets sm_90, the specialized
 * prefill/hybrid/quant/fused modules target sm_120). The SM120 module is a
 * separately compiled resource and is registered only in the exact-architecture
 * tier.</p>
 */
public final class GpuKernelDescriptors {

    public static final String BASE_PTX = "/ai/enr/compute/cuda/enr_kernels.ptx";
    public static final String QUANT_PTX = "/ai/enr/compute/cuda/enr_quant_kernels.ptx";
    public static final String FUSED_PTX = "/ai/enr/compute/cuda/fused_kernels.ptx";
    public static final String HYBRID_PTX = "/ai/enr/compute/cuda/enr_hybrid_kernels.ptx";
    public static final String PREFILL_PTX = "/ai/enr/compute/cuda/enr_prefill_kernels.ptx";
    public static final String SM120_PTX = "/ai/enr/compute/cuda/enr_sm120_kernels.ptx";

    private static final int Q8_0 = GgufQuant.GGML_TYPE_Q8_0;
    private static final int Q4_K = GgufQuant.GGML_TYPE_Q4_K;
    private static final int Q6_K = GgufQuant.GGML_TYPE_Q6_K;
    private static final int Q5_K = GgufQuant.GGML_TYPE_Q5_K;
    private static final int Q2_K = GgufQuant.GGML_TYPE_Q2_K;
    private static final int Q3_K = GgufQuant.GGML_TYPE_Q3_K;
    private static final int IQ4_NL = GgufQuant.GGML_TYPE_IQ4_NL;

    private GpuKernelDescriptors() {
    }

    public static List<KernelDescriptor> all(boolean sm120Enabled) {
        List<KernelDescriptor> out = new ArrayList<>(128);
        addBase(out);
        addQuant(out);
        addFused(out);
        addHybrid(out);
        addPrefill(out);
        addSm120(out, sm120Enabled);
        return out;
    }

    // ---- helpers ----

    private static KernelDescriptor.Builder generic(String id, KernelOp op,
                                                    String resource, String function) {
        return KernelDescriptor.builder(id, op, KernelTier.GENERIC_CUDA, resource, function)
                .targetProfile(GpuProfile.GENERIC_CUDA);
    }

    private static KernelDescriptor.Builder sm120(String id, KernelOp op, String function,
                                                  boolean enabled) {
        return KernelDescriptor.builder(id, op, KernelTier.EXACT_ARCH, SM120_PTX, function)
                .targetProfile(GpuProfile.BLACKWELL_SM120)
                .minComputeCapability(12, 0)
                .enabled(enabled);
    }

    private static void add(KernelDescriptor.Builder builder, List<KernelDescriptor> out,
                            int priority) {
        out.add(builder.priority(priority).build());
    }

    // ---- base module (PTX target sm_90) ----

    private static void addBase(List<KernelDescriptor> out) {
        add(generic("generic.matmul_f32", KernelOp.MATMUL_F32, BASE_PTX, "matmul")
                .minComputeCapability(9, 0)
                .modes(ExecutionMode.DECODE, ExecutionMode.PREFILL, ExecutionMode.GENERIC), out, 70);
        add(generic("generic.matmul_t_f32", KernelOp.MATMUL_F32, BASE_PTX, "matmulT")
                .minComputeCapability(9, 0)
                .modes(ExecutionMode.DECODE, ExecutionMode.PREFILL, ExecutionMode.GENERIC), out, 60);
        add(generic("generic.rmsnorm", KernelOp.RMSNORM, BASE_PTX, "rmsnorm")
                .minComputeCapability(9, 0)
                .modes(ExecutionMode.DECODE, ExecutionMode.PREFILL, ExecutionMode.GENERIC), out, 70);
        add(generic("generic.silu_mul", KernelOp.ACTIVATION, BASE_PTX, "silu_mul")
                .minComputeCapability(9, 0), out, 60);
        add(generic("generic.add", KernelOp.ACTIVATION, BASE_PTX, "add")
                .minComputeCapability(9, 0), out, 50);
        add(generic("generic.mul", KernelOp.ACTIVATION, BASE_PTX, "mul")
                .minComputeCapability(9, 0), out, 50);
        add(generic("generic.softmax_masked", KernelOp.ACTIVATION, BASE_PTX, "softmax_rows_masked")
                .minComputeCapability(9, 0), out, 50);
        add(generic("generic.scale_inplace", KernelOp.ACTIVATION, BASE_PTX, "scale_inplace")
                .minComputeCapability(9, 0), out, 40);
    }

    // ---- quant module (PTX target sm_120) ----

    private static void addQuant(List<KernelDescriptor> out) {
        add(generic("generic.gemv_q4_k_basic", KernelOp.QUANT_MATVEC, QUANT_PTX, "gemv_q4_k")
                .minComputeCapability(12, 0).quantTypes(Q4_K).requiredAlignment(256), out, 20);
        add(generic("generic.gemv_q6_k_basic", KernelOp.QUANT_MATVEC, QUANT_PTX, "gemv_q6_k")
                .minComputeCapability(12, 0).quantTypes(Q6_K).requiredAlignment(256), out, 20);
    }

    // ---- fused module (PTX target sm_120) ----

    private static void addFused(List<KernelDescriptor> out) {
        add(generic("generic.gemv_q4_k_fast", KernelOp.QUANT_MATVEC, FUSED_PTX, "gemv_q4_k")
                .minComputeCapability(12, 0).quantTypes(Q4_K).requiredAlignment(256), out, 25);
        add(generic("generic.gemv_q6_k_fast", KernelOp.QUANT_MATVEC, FUSED_PTX, "gemv_q6_k")
                .minComputeCapability(12, 0).quantTypes(Q6_K).requiredAlignment(256), out, 25);
        add(generic("generic.rope", KernelOp.ROPE, FUSED_PTX, "rope")
                .minComputeCapability(12, 0), out, 40);
        add(generic("generic.kv_append", KernelOp.KV_APPEND, FUSED_PTX, "kv_append")
                .minComputeCapability(12, 0).modes(ExecutionMode.DECODE), out, 45);
        add(generic("generic.attention_decode", KernelOp.ATTENTION_DECODE, FUSED_PTX,
                "attention_decode").minComputeCapability(12, 0)
                .modes(ExecutionMode.DECODE).seqRange(1, 1), out, 50);
        add(generic("generic.add_inplace", KernelOp.ACTIVATION, FUSED_PTX, "add_inplace")
                .minComputeCapability(12, 0), out, 55);
        add(generic("generic.deq_block", KernelOp.DEQUANT, FUSED_PTX, "deq_block")
                .minComputeCapability(12, 0), out, 10);
        add(generic("generic.embedding", KernelOp.EMBEDDING, FUSED_PTX, "embedding")
                .minComputeCapability(12, 0), out, 40);
    }

    // ---- hybrid module (PTX target sm_120) ----

    private static void addHybrid(List<KernelDescriptor> out) {
        add(generic("generic.gemv_q8_0_warp34", KernelOp.QUANT_MATVEC, HYBRID_PTX, "gemv_q8_0")
                .minComputeCapability(12, 0).quantTypes(Q8_0).requiredAlignment(32), out, 30);
        add(generic("hybrid.delta_rule", KernelOp.MISC, HYBRID_PTX, "delta_rule_recurrent")
                .minComputeCapability(12, 0), out, 60);
        add(generic("hybrid.delta_rule_batch", KernelOp.MISC, HYBRID_PTX, "delta_rule_batch")
                .minComputeCapability(12, 0), out, 60);
        add(generic("hybrid.conv1d", KernelOp.MISC, HYBRID_PTX, "conv1d_causal_silu")
                .minComputeCapability(12, 0), out, 60);
        add(generic("hybrid.conv1d_batch", KernelOp.MISC, HYBRID_PTX, "conv1d_batch_causal_silu")
                .minComputeCapability(12, 0), out, 60);
        add(generic("hybrid.rope_half", KernelOp.ROPE_HYBRID, HYBRID_PTX, "rope_half")
                .minComputeCapability(12, 0), out, 55);
        add(generic("hybrid.rope_half_batch", KernelOp.ROPE_HYBRID, HYBRID_PTX, "rope_half_batch")
                .minComputeCapability(12, 0), out, 65);
        add(generic("hybrid.sigmoid_mul", KernelOp.ACTIVATION, HYBRID_PTX, "sigmoid_mul")
                .minComputeCapability(12, 0), out, 55);
        add(generic("hybrid.rmsnorm_gated_silu", KernelOp.RMSNORM_GATED, HYBRID_PTX,
                "rmsnorm_gated_silu").minComputeCapability(12, 0), out, 65);
        add(generic("hybrid.rmsnorm_gated_sigmoid", KernelOp.RMSNORM_GATED, HYBRID_PTX,
                "rmsnorm_gated_sigmoid").minComputeCapability(12, 0), out, 65);
        add(generic("hybrid.attention", KernelOp.ATTENTION_HYBRID, HYBRID_PTX,
                "hybrid_attention").minComputeCapability(12, 0), out, 70);
        add(generic("hybrid.qkv_gather", KernelOp.MISC, HYBRID_PTX, "qkv_gather")
                .minComputeCapability(12, 0), out, 50);
        add(generic("hybrid.ssm_gate_activation", KernelOp.ACTIVATION, HYBRID_PTX,
                "ssm_gate_activation").minComputeCapability(12, 0), out, 55);
        add(generic("hybrid.mamba2_conv", KernelOp.MISC, HYBRID_PTX, "mamba2_conv_batch")
                .minComputeCapability(12, 0), out, 60);
        add(generic("hybrid.mamba2_scan", KernelOp.MISC, HYBRID_PTX, "mamba2_scan_batch")
                .minComputeCapability(12, 0), out, 60);
        add(generic("hybrid.mamba2_group_norm", KernelOp.MISC, HYBRID_PTX, "mamba2_group_norm")
                .minComputeCapability(12, 0), out, 60);
    }

    // ---- prefill module (PTX target sm_120) ----

    private static void addPrefill(List<KernelDescriptor> out) {
        // Quantized decode GEMV (warp-per-row).
        add(generic("generic.gemv_q4_k_warp", KernelOp.QUANT_MATVEC, PREFILL_PTX,
                "gemv_q4_k_warp").minComputeCapability(12, 0).quantTypes(Q4_K)
                .requiredAlignment(256).modes(ExecutionMode.DECODE).seqRange(1, 1), out, 50);
        add(generic("generic.gemv_q6_k_warp", KernelOp.QUANT_MATVEC, PREFILL_PTX,
                "gemv_q6_k_warp").minComputeCapability(12, 0).quantTypes(Q6_K)
                .requiredAlignment(256).modes(ExecutionMode.DECODE).seqRange(1, 1), out, 50);
        add(generic("generic.gemv_q8_0_split_exact", KernelOp.QUANT_MATVEC, PREFILL_PTX,
                "gemv_q8_0_split_exact").minComputeCapability(12, 0).quantTypes(Q8_0)
                .requiredAlignment(32).modes(ExecutionMode.DECODE).seqRange(1, 1), out, 50);
        add(generic("generic.gemv_q5_k_warp", KernelOp.QUANT_MATVEC, PREFILL_PTX,
                "gemv_q5_k_warp").minComputeCapability(12, 0).quantTypes(Q5_K)
                .requiredAlignment(256).modes(ExecutionMode.DECODE).seqRange(1, 1), out, 45);
        add(generic("generic.gemv_extra_warp_q2", KernelOp.QUANT_MATVEC, PREFILL_PTX,
                "gemv_extra_warp").minComputeCapability(12, 0).quantTypes(Q2_K)
                .requiredAlignment(256).modes(ExecutionMode.DECODE).seqRange(1, 1), out, 40);
        add(generic("generic.gemv_extra_warp_q3", KernelOp.QUANT_MATVEC, PREFILL_PTX,
                "gemv_extra_warp").minComputeCapability(12, 0).quantTypes(Q3_K)
                .requiredAlignment(256).modes(ExecutionMode.DECODE).seqRange(1, 1), out, 40);
        add(generic("generic.gemv_extra_warp_iq4", KernelOp.QUANT_MATVEC, PREFILL_PTX,
                "gemv_extra_warp").minComputeCapability(12, 0).quantTypes(IQ4_NL)
                .requiredAlignment(32).modes(ExecutionMode.DECODE).seqRange(1, 1), out, 40);
        add(generic("generic.gemv_q4_k_row2", KernelOp.QUANT_MATVEC, PREFILL_PTX,
                "gemv_q4_k_row2").minComputeCapability(12, 0).quantTypes(Q4_K)
                .requiredAlignment(256).modes(ExecutionMode.DECODE).seqRange(1, 1), out, 35);
        add(generic("generic.gemv_q6_k_row2", KernelOp.QUANT_MATVEC, PREFILL_PTX,
                "gemv_q6_k_row2").minComputeCapability(12, 0).quantTypes(Q6_K)
                .requiredAlignment(256).modes(ExecutionMode.DECODE).seqRange(1, 1), out, 35);
        add(generic("generic.mmvq_q4_k", KernelOp.QUANT_MATVEC_MMVQ, PREFILL_PTX, "mmvq_q4_k")
                .minComputeCapability(12, 0).quantTypes(Q4_K).requiredAlignment(256)
                .modes(ExecutionMode.DECODE).seqRange(1, 1), out, 55);
        add(generic("generic.mmvq_q6_k", KernelOp.QUANT_MATVEC_MMVQ, PREFILL_PTX, "mmvq_q6_k")
                .minComputeCapability(12, 0).quantTypes(Q6_K).requiredAlignment(256)
                .modes(ExecutionMode.DECODE).seqRange(1, 1), out, 55);

        // Quantized prefill GEMM / batch GEMV.
        add(generic("generic.gemv_q4_k_batch", KernelOp.QUANT_MATMUL, PREFILL_PTX,
                "gemv_q4_k_batch").minComputeCapability(12, 0).quantTypes(Q4_K)
                .requiredAlignment(256).modes(ExecutionMode.PREFILL).seqRange(2, 0), out, 30);
        add(generic("generic.gemv_q6_k_batch", KernelOp.QUANT_MATMUL, PREFILL_PTX,
                "gemv_q6_k_batch").minComputeCapability(12, 0).quantTypes(Q6_K)
                .requiredAlignment(256).modes(ExecutionMode.PREFILL).seqRange(2, 0), out, 30);
        add(generic("generic.gemv_q8_0_batch_exact_split", KernelOp.QUANT_MATMUL, PREFILL_PTX,
                "gemv_q8_0_batch_exact_split").minComputeCapability(12, 0).quantTypes(Q8_0)
                .requiredAlignment(32).modes(ExecutionMode.PREFILL).seqRange(2, 0), out, 40);
        add(generic("generic.gemv_q5_k_batch", KernelOp.QUANT_MATMUL, PREFILL_PTX,
                "gemv_q5_k_batch").minComputeCapability(12, 0).quantTypes(Q5_K)
                .requiredAlignment(256).modes(ExecutionMode.PREFILL).seqRange(2, 0), out, 30);
        add(generic("generic.gemv_extra_batch_q2", KernelOp.QUANT_MATMUL, PREFILL_PTX,
                "gemv_extra_batch").minComputeCapability(12, 0).quantTypes(Q2_K)
                .requiredAlignment(256).modes(ExecutionMode.PREFILL).seqRange(2, 0), out, 25);
        add(generic("generic.gemv_extra_batch_q3", KernelOp.QUANT_MATMUL, PREFILL_PTX,
                "gemv_extra_batch").minComputeCapability(12, 0).quantTypes(Q3_K)
                .requiredAlignment(256).modes(ExecutionMode.PREFILL).seqRange(2, 0), out, 25);
        add(generic("generic.gemv_extra_batch_iq4", KernelOp.QUANT_MATMUL, PREFILL_PTX,
                "gemv_extra_batch").minComputeCapability(12, 0).quantTypes(IQ4_NL)
                .requiredAlignment(32).modes(ExecutionMode.PREFILL).seqRange(2, 0), out, 25);
        add(generic("generic.gemm_q4_k_mmq", KernelOp.QUANT_MATMUL, PREFILL_PTX,
                "gemm_q4_k_mmq").minComputeCapability(12, 0).quantTypes(Q4_K)
                .requiredAlignment(256).modes(ExecutionMode.PREFILL).seqRange(16, 0)
                .requiresDp4a(true), out, 70);
        add(generic("generic.gemm_q4_k_mmq_mma", KernelOp.QUANT_MATMUL, PREFILL_PTX,
                "gemm_q4_k_mmq_mma").minComputeCapability(12, 0).quantTypes(Q4_K)
                .requiredAlignment(256).modes(ExecutionMode.PREFILL).seqRange(2, 0)
                .requiresInt8TensorCores(true), out, 90);
        add(generic("generic.gemm_q6_k_mmq_mma", KernelOp.QUANT_MATMUL, PREFILL_PTX,
                "gemm_q6_k_mmq_mma").minComputeCapability(12, 0).quantTypes(Q6_K)
                .requiredAlignment(256).modes(ExecutionMode.PREFILL).seqRange(2, 0)
                .requiresInt8TensorCores(true), out, 90);
        add(generic("generic.gemm_q4_k_mma", KernelOp.QUANT_MATMUL, PREFILL_PTX,
                "gemm_q4_k_mma").minComputeCapability(12, 0).quantTypes(Q4_K)
                .requiredAlignment(256).modes(ExecutionMode.PREFILL).seqRange(2, 0)
                .requiresFp16TensorCores(true), out, 60);
        add(generic("generic.gemm_q6_k_mma", KernelOp.QUANT_MATMUL, PREFILL_PTX,
                "gemm_q6_k_mma").minComputeCapability(12, 0).quantTypes(Q6_K)
                .requiredAlignment(256).modes(ExecutionMode.PREFILL).seqRange(2, 0)
                .requiresFp16TensorCores(true), out, 60);
        add(generic("generic.gemm_f16_mma", KernelOp.MATMUL_F16, PREFILL_PTX,
                "gemm_f16_mma").minComputeCapability(12, 0).requiredAlignment(256)
                .modes(ExecutionMode.PREFILL).seqRange(2, 0)
                .requiresFp16TensorCores(true), out, 60);

        // Dequantization.
        add(generic("generic.dequant_q4_k_to_f16", KernelOp.DEQUANT, PREFILL_PTX,
                "dequant_q4_k_to_f16").minComputeCapability(12, 0).quantTypes(Q4_K)
                .requiredAlignment(256), out, 50);
        add(generic("generic.dequant_q6_k_to_f16", KernelOp.DEQUANT, PREFILL_PTX,
                "dequant_q6_k_to_f16").minComputeCapability(12, 0).quantTypes(Q6_K)
                .requiredAlignment(256), out, 50);
        add(generic("generic.dequant_q8_0_split_to_f16", KernelOp.DEQUANT, PREFILL_PTX,
                "dequant_q8_0_split_to_f16").minComputeCapability(12, 0).quantTypes(Q8_0)
                .requiredAlignment(32), out, 50);
        add(generic("generic.repack_q8_0_split", KernelOp.QUANT_REPACK, PREFILL_PTX,
                "repack_q8_0_split").minComputeCapability(12, 0).quantTypes(Q8_0)
                .requiredAlignment(32), out, 50);

        // Attention prefill / decode.
        add(generic("generic.attention_prefill", KernelOp.ATTENTION_PREFILL, PREFILL_PTX,
                "attention_prefill").minComputeCapability(12, 0)
                .inDimRange(32, 128).requiredAlignment(32)
                .modes(ExecutionMode.PREFILL).seqRange(2, 0), out, 40);
        add(generic("generic.attention_prefill_mma", KernelOp.ATTENTION_PREFILL, PREFILL_PTX,
                "attention_prefill_mma").minComputeCapability(12, 0)
                .inDimRange(128, 128).requiredAlignment(128)
                .modes(ExecutionMode.PREFILL).seqRange(2, 0)
                .requiresFp16TensorCores(true), out, 85);
        add(generic("generic.attention_prefill_mma_mw", KernelOp.ATTENTION_PREFILL, PREFILL_PTX,
                "attention_prefill_mma_mw").minComputeCapability(12, 0)
                .inDimRange(128, 128).requiredAlignment(128)
                .modes(ExecutionMode.PREFILL).seqRange(2, 0)
                .requiresFp16TensorCores(true), out, 95);
        add(generic("generic.attention_prefill_ext", KernelOp.ATTENTION_PREFILL, PREFILL_PTX,
                "attention_prefill_ext").minComputeCapability(12, 0)
                .inDimRange(1, 256).modes(ExecutionMode.PREFILL).seqRange(2, 0), out, 60);
        add(generic("generic.attention_decode_warps", KernelOp.ATTENTION_DECODE, PREFILL_PTX,
                "attention_decode_warps").minComputeCapability(12, 0)
                .inDimRange(32, 128).requiredAlignment(32)
                .modes(ExecutionMode.DECODE).seqRange(1, 1), out, 80);
        add(generic("generic.attention_decode_warps_f16", KernelOp.ATTENTION_DECODE, PREFILL_PTX,
                "attention_decode_warps_f16").minComputeCapability(12, 0)
                .inDimRange(32, 128).requiredAlignment(32).requiresFp16(true)
                .modes(ExecutionMode.DECODE).seqRange(1, 1), out, 78);
        add(generic("generic.attention_decode_ext", KernelOp.ATTENTION_DECODE, PREFILL_PTX,
                "attention_decode_ext").minComputeCapability(12, 0)
                .inDimRange(1, 256).modes(ExecutionMode.DECODE).seqRange(1, 1), out, 75);
        add(generic("generic.mla_decode", KernelOp.MLA_DECODE, PREFILL_PTX, "mla_decode")
                .minComputeCapability(12, 0).modes(ExecutionMode.DECODE).seqRange(1, 1),
                out, 70);

        // RMSNorm, activation and embedding kernels from the prefill module.
        add(generic("generic.row_norm", KernelOp.RMSNORM, PREFILL_PTX, "row_norm")
                .minComputeCapability(12, 0), out, 65);
        add(generic("generic.rmsnorm_heads_batch", KernelOp.RMSNORM, PREFILL_PTX,
                "rmsnorm_heads_batch").minComputeCapability(12, 0), out, 60);
        add(generic("generic.gated_activation", KernelOp.ACTIVATION, PREFILL_PTX,
                "gated_activation").minComputeCapability(12, 0), out, 65);
        add(generic("generic.inplace_activation", KernelOp.ACTIVATION, PREFILL_PTX,
                "inplace_activation").minComputeCapability(12, 0), out, 65);
        add(generic("generic.silu_mul_quantize_mmq", KernelOp.ACTIVATION, PREFILL_PTX,
                "silu_mul_quantize_mmq").minComputeCapability(12, 0).requiredAlignment(256)
                .modes(ExecutionMode.PREFILL), out, 70);
        add(generic("generic.add_bias_vec", KernelOp.ACTIVATION, PREFILL_PTX, "add_bias_vec")
                .minComputeCapability(12, 0), out, 60);
        add(generic("generic.logit_softcap", KernelOp.ACTIVATION, PREFILL_PTX, "logit_softcap")
                .minComputeCapability(12, 0), out, 60);
        add(generic("generic.embedding_batch_q4_k", KernelOp.EMBEDDING, PREFILL_PTX,
                "embedding_batch_q4_k").minComputeCapability(12, 0).quantTypes(Q4_K)
                .requiredAlignment(256).modes(ExecutionMode.PREFILL), out, 60);
        add(generic("generic.embedding_batch_q6_k", KernelOp.EMBEDDING, PREFILL_PTX,
                "embedding_batch_q6_k").minComputeCapability(12, 0).quantTypes(Q6_K)
                .requiredAlignment(256).modes(ExecutionMode.PREFILL), out, 60);
        add(generic("generic.embedding_batch_q8_0_split", KernelOp.EMBEDDING, PREFILL_PTX,
                "embedding_batch_q8_0_split").minComputeCapability(12, 0).quantTypes(Q8_0)
                .requiredAlignment(32).modes(ExecutionMode.PREFILL), out, 60);
        add(generic("generic.embedding_dyn", KernelOp.EMBEDDING, PREFILL_PTX, "embedding_dyn")
                .minComputeCapability(12, 0), out, 55);
        add(generic("generic.embedding_q8_0_split", KernelOp.EMBEDDING, PREFILL_PTX,
                "embedding_q8_0_split").minComputeCapability(12, 0).quantTypes(Q8_0)
                .requiredAlignment(32).modes(ExecutionMode.DECODE), out, 60);
        add(generic("generic.embedding_q5_k", KernelOp.EMBEDDING, PREFILL_PTX, "embedding_q5_k")
                .minComputeCapability(12, 0).quantTypes(Q5_K).requiredAlignment(256)
                .modes(ExecutionMode.DECODE), out, 55);
        add(generic("generic.embedding_extra", KernelOp.EMBEDDING, PREFILL_PTX, "embedding_extra")
                .minComputeCapability(12, 0).modes(ExecutionMode.DECODE), out, 50);
        add(generic("generic.argmax_f32", KernelOp.ARGMAX, PREFILL_PTX, "argmax_f32")
                .minComputeCapability(12, 0).modes(ExecutionMode.DECODE), out, 60);

        // Fused projection / RoPE / KV / MLP helpers.
        add(generic("generic.gemv_q4_k_qkv", KernelOp.QUANT_MATVEC_QKV, PREFILL_PTX,
                "gemv_q4_k_qkv").minComputeCapability(12, 0).quantTypes(Q4_K)
                .requiredAlignment(256).modes(ExecutionMode.DECODE).seqRange(1, 1), out, 60);
        add(generic("generic.gemv_q6_k_qkv", KernelOp.QUANT_MATVEC_QKV, PREFILL_PTX,
                "gemv_q6_k_qkv").minComputeCapability(12, 0).quantTypes(Q6_K)
                .requiredAlignment(256).modes(ExecutionMode.DECODE).seqRange(1, 1), out, 60);
        add(generic("generic.gemv_q4_k_add", KernelOp.QUANT_MATVEC_ADD, PREFILL_PTX,
                "gemv_q4_k_add").minComputeCapability(12, 0).quantTypes(Q4_K)
                .requiredAlignment(256).modes(ExecutionMode.DECODE).seqRange(1, 1), out, 62);
        add(generic("generic.gemv_q6_k_add", KernelOp.QUANT_MATVEC_ADD, PREFILL_PTX,
                "gemv_q6_k_add").minComputeCapability(12, 0).quantTypes(Q6_K)
                .requiredAlignment(256).modes(ExecutionMode.DECODE).seqRange(1, 1), out, 62);
        add(generic("generic.gate_up_silu_q4_k", KernelOp.MLP_FUSION, PREFILL_PTX,
                "gate_up_silu_q4_k").minComputeCapability(12, 0).quantTypes(Q4_K)
                .requiredAlignment(256).modes(ExecutionMode.DECODE), out, 60);
        add(generic("generic.gate_up_silu_q6_k", KernelOp.MLP_FUSION, PREFILL_PTX,
                "gate_up_silu_q6_k").minComputeCapability(12, 0).quantTypes(Q6_K)
                .requiredAlignment(256).modes(ExecutionMode.DECODE), out, 60);
        add(generic("generic.rope_llama_dual", KernelOp.ROPE, PREFILL_PTX, "rope_llama_dual")
                .minComputeCapability(12, 0).modes(ExecutionMode.DECODE), out, 60);
        add(generic("generic.rope_llama_dual_dyn", KernelOp.ROPE, PREFILL_PTX,
                "rope_llama_dual_dyn").minComputeCapability(12, 0), out, 55);
        add(generic("generic.rope_llama_batch", KernelOp.ROPE, PREFILL_PTX, "rope_llama_batch")
                .minComputeCapability(12, 0).modes(ExecutionMode.PREFILL), out, 80);
        add(generic("generic.kv_append_batch", KernelOp.KV_APPEND, PREFILL_PTX,
                "kv_append_batch").minComputeCapability(12, 0)
                .modes(ExecutionMode.PREFILL), out, 80);
        add(generic("generic.kv_append_batch_f16", KernelOp.KV_APPEND, PREFILL_PTX,
                "kv_append_batch_f16").minComputeCapability(12, 0).requiresFp16(true)
                .modes(ExecutionMode.PREFILL), out, 79);
        add(generic("generic.qkv_rope_fused", KernelOp.ROPE_FUSED_QKV, PREFILL_PTX,
                "qkv_rope_fused").minComputeCapability(12, 0).quantTypes(Q4_K, Q6_K)
                .requiredAlignment(256).modes(ExecutionMode.DECODE), out, 70);
        add(generic("generic.qkv_rope_fused_dyn", KernelOp.ROPE_FUSED_QKV, PREFILL_PTX,
                "qkv_rope_fused_dyn").minComputeCapability(12, 0)
                .quantTypes(Q4_K, Q6_K).requiredAlignment(256), out, 75);
        add(generic("generic.gemv_q4_k_dp4a", KernelOp.QUANT_MATVEC, PREFILL_PTX,
                "gemv_q4_k_dp4a").minComputeCapability(12, 0).quantTypes(Q4_K)
                .requiredAlignment(256).modes(ExecutionMode.DECODE).seqRange(1, 1)
                .requiresDp4a(true), out, 40);
        add(generic("generic.gate_up_silu_q4_k_dp4a", KernelOp.MLP_FUSION, PREFILL_PTX,
                "gate_up_silu_q4_k_dp4a").minComputeCapability(12, 0).quantTypes(Q4_K)
                .requiredAlignment(256).modes(ExecutionMode.DECODE)
                .requiresDp4a(true), out, 40);
        add(generic("generic.gate_up_silu_q4_k_shared", KernelOp.MLP_FUSION, PREFILL_PTX,
                "gate_up_silu_q4_k_shared").minComputeCapability(12, 0).quantTypes(Q4_K)
                .requiredAlignment(256).modes(ExecutionMode.DECODE), out, 55);
        add(generic("generic.gemv_q4_k_shared", KernelOp.QUANT_MATVEC, PREFILL_PTX,
                "gemv_q4_k_shared").minComputeCapability(12, 0).quantTypes(Q4_K)
                .requiredAlignment(256).modes(ExecutionMode.DECODE).seqRange(1, 1), out, 38);
    }

    // ---- isolated Blackwell SM120 specialization module ----

    private static void addSm120(List<KernelDescriptor> out, boolean enabled) {
        add(sm120("sm120.gemv_q8_0_split_exact", KernelOp.QUANT_MATVEC,
                "sm120_gemv_q8_0_split_exact", enabled)
                .quantTypes(Q8_0).inDimRange(1024, 0).outDimRange(1024, 0)
                .requiredAlignment(32)
                .modes(ExecutionMode.DECODE).seqRange(1, 1), out, 100);
        // The batch specialization was measured neutral/slower for very small
        // token counts (seq <= 4) under contention, so it is restricted to the
        // measured-faster batch range; smaller batches keep the generic kernel.
        add(sm120("sm120.gemv_q8_0_batch_exact_split", KernelOp.QUANT_MATMUL,
                "sm120_gemv_q8_0_batch_exact_split", enabled)
                .quantTypes(Q8_0).inDimRange(1024, 0).outDimRange(1024, 0)
                .requiredAlignment(32)
                .modes(ExecutionMode.PREFILL).seqRange(8, 0), out, 100);
    }
}
