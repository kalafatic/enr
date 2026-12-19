# ENR Llama Optimization Report

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126`

## Current state

Llama runs the device-resident fused `GpuTransformer` (Q4_K/Q6_K dequant + FP16 MMA, fused QKV+RoPE, tiled flash attention `attention_prefill`/`attention_decode_warps`). Frozen clean benchmark: decode 70.8–86.8% of Ollama; warm TTFT 148–722%; prefill 8.9–32.3%; 32K TTFT 54.07 s vs 7.49 s.

## DP4A evaluation

`prefill_kernels.cu` contains DP4A decode paths (`gemv_q4_k_dp4a`, `gate_up_silu_q4_k_dp4a(_shared)`, `gemv_q4_k_row2`, `gemv_q4_k_shared`) gated off by default (`enr.dp4a.gate`/`enr.dp4a.add`).

**Status: BLOCKED (not benchmarked).** DP4A throughput and, critically, its numerical drift against the 24-step oracle (`5.435944e-05` reference, test tolerance 5e-2) were not measured this phase — the GPU was intermittently held by an unrelated process, and the phase budget was spent on the MIMO decode attempt. The tolerance is not to be weakened; DP4A may only be default-enabled if it passes the existing oracle and the 20-prompt quality suite.

## Status

- Llama source change: **NOT_IMPLEMENTED**.
- Llama numerical/quality preservation: **REAL_MODEL_VERIFIED** (24-step `5.435944e-05`, argmax MATCH; quality 17/20 = Ollama).
- Acceptance (≥90% decode, ≥90% prefill, TTFT ≤1.25×): **NOT_MET**.
