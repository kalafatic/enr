# ENR GPU Profile

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126` · **Mode:** verification

## Contamination

Kernel launch/bandwidth/utilization measured under the foreign Eclipse GPU load are contaminated; per-kernel **times** from CUDA events remain accurate (they bracket a single kernel), but wall-clock "other", utilization and bandwidth are not. Frozen clean profile from 2026-12-17 is the reference.

## MIMO/Qwen35 decode — per-operation profile (frozen clean, `/tmp/opencode/profile4.log`)

- 64-step decode: 2561.7 ms (24.98 tok/s); kernel 1519.8 ms (59.3%), host launch 104.5 ms (4.1%), other 937.3 ms (36.6%); 28,800 kernel launches (~450/step).
- Top kernel: `gemv_q8_0_warp` — 15,936 calls, 1326.2 ms (~86.7 µs/call, ~20.7 ms/step) = ~87% of kernel time. Then `delta_rule_batch`, `rmsnorm`, `rmsnorm_gated_silu`, `conv1d_batch_causal_silu`, `silu_mul`, `rope_half_batch`, `hybrid_attention` (small).
- Q8 GEMV roofline (isolated): 4096² 286 GB/s, 12288×4096 453 GB/s, 4096×12288 411 GB/s, vocab head 248320×4096 544 GB/s; DtoD ceiling 722 GB/s.

## MIMO warm-forward kernel breakdown (frozen clean, `MiMoVerify`)

- 450 kernels / 57.5 ms; `gemv_q8_0_batch_exact` 248 calls / 47.9 ms (dominant), `gemv_q8_0_warp` 1, `delta_rule_batch` 24, `rmsnorm` 65, `rmsnorm_gated_silu` 24, `conv1d_batch_causal_silu` 24, `silu_mul` 32, `rope_half_batch` 16, `hybrid_attention` 8, `sigmoid_mul` 8. `fallbacks={}` (no CPU fallback).

## Llama prefill op breakdown (frozen clean, `EnrPrefillBreakdown`)

- 1024 tokens: wall 209.1 ms — projection/GEMM 144.4 ms, attention 51.4 ms, norm/activation 5.7 ms, KV write 0.28 ms, rope 1.08 ms, host launch 3.6 ms, non-kernel 6.6 ms.

## Top bottlenecks (ranked by end-to-end contribution)

1. MIMO `gemv_q8_0_warp` decode GEMV (~87% of kernel time).
2. MIMO host-side "other" (~15.6 ms/step: per-op H2D/D2D + launch/sync + Java allocation).
3. Llama Q4_K dequant/GEMM (decode) and attention scaling (long prefill).
4. MIMO prefill attention/GEMM + host orchestration (unchanged).
5. Serialized per-model forward lock (no concurrency scaling).
6. MIMO Java-heap weight residency + transient intermediates (~30.6 GB prefill peak).

## Status

GPU profiling: **PARTIAL** — kernel-level attribution is accurate (frozen clean profile); utilization/bandwidth/H2D-D2H byte counts for the current session are **CONTAMINATED** and were not re-measured cleanly.
