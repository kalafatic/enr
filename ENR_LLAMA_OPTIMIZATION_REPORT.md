# ENR Llama Optimization Report

**Date:** 2026-12-17 · **Repository:** `/home/petr/git/enr-221126` · **Java 25**

## Objective

Optimize Llama 3.2 3B independently of Qwen/MIMO: decode toward ≥90% of Ollama, and long-context prefill (32K TTFT ~54 s vs Ollama ~7.5 s).

## Current state (inspected)

- Llama runs the device-resident fused path `GpuTransformer` (`enr-runtime/.../GpuTransformer.java`), selected via the STANDARD executor kind. It already has: batched prompt prefill (`prefillBatched`), fused QKV+RoPE, tiled flash attention (`attention_prefill`, `attention_decode_warps`), Q4_K/Q6_K dequant+FP16 MMA (`dequant_q4_k_to_f16` + `gemm_f16_mma`), and DP4A variants (`gemv_q4_k_dp4a`, `gate_up_silu_q4_k_dp4a(_shared)`, `gemv_q4_k_row2`, `gemv_q4_k_shared`) gated off by default (`enr.dp4a.gate` / `enr.dp4a.add`, default false).
- Frozen clean benchmark: Llama ENR decode 191.6–211.5 tok/s vs Ollama 272.2–274.2 (70.4–77.1%); equivalent-length 70.8–86.8%; TTFT 1.48×–7.22×; prompt processing 8.9–32.3%; concurrency-4 69.6%.

## Implemented in this phase

None — no Llama source was modified (the instruction is to optimize Llama independently and to regress nothing).

## Verification performed

- Re-ran the gated Llama numerical gate on the real llama3.2:3b blob earlier this session (clean GPU, before environmental contention): `GpuTransformerCorrectnessTest` → prefill `2.384186e-05`, steps 0–23 max `5.435944e-05` (step 23; test tolerance 5e-2), argmax MATCH every step. **REAL_MODEL_VERIFIED** (numerical), unchanged.
- Full default suite → **469 tests, 0 failures, 0 errors, 55 skipped**.

## Investigated, not yet measured

- The DP4A Q4_K decode paths (`gemv_q4_k_dp4a` etc.) exist in `prefill_kernels.cu` but default off. Measuring their decode throughput and, critically, their numerical drift against the `GpuTransformerCorrectnessTest` gate (must stay ≤ 5e-2, ideally matching the exact `5.435944e-05` reference) is the intended next step; it is **BLOCKED** this session because the GPU was held by an unrelated Eclipse JVM at ~94% SM. The tolerance is not to be weakened; DP4A would only be default-enabled if it passes the existing gate and the 20-prompt quality suite.

## Status

- Llama code change: **NOT_IMPLEMENTED**.
- Llama numerical/quality preservation: **REAL_MODEL_VERIFIED** (unchanged).
- DP4A / long-context prefill optimization: **BLOCKED** (environmental GPU contention for measurement; source not modified).

## Remaining gaps (unchanged, from frozen benchmark)

Decode 70.4–77.1% of Ollama; 32K TTFT 54.07 s vs 7.49 s (7.22×) driven by attention scaling; prompt processing 8.9% at 32K; concurrency-4 69.6% (serialized forward lock).
