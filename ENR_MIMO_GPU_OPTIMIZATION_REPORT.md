# ENR MIMO GPU Optimization Report

**Date:** 2026-12-17 · **Repository:** `/home/petr/git/enr-221126` · **Java 25**

## Objective

Reduce the MIMO/Qwen35 (Q8_0) decode/prefill gap vs Ollama and the ~30 GB Java heap, preserving the numerical references.

## Reference (frozen baseline, prior clean runs)

- Decode 64-step profile (`/tmp/opencode/profile4.log`, clean): total 2561.7 ms (24.98 tok/s); kernel 1519.8 ms (59.3%), host launch 104.5 ms (4.1%), other 937.3 ms (36.6%); `gemv_q8_0_warp` 15,936 calls / 1326.2 ms (~86.7 µs/call, ~20.7 ms/step). 28,800 kernel launches/64 steps (~450/step).
- Per-token Q8 GEMV dispatch: 248 quantized matmuls/token (120 delta `qkv/gate/alpha/beta/ssm_out`, 32 attention `q/k/v/o`, 96 MLP gate/up/down, 1 output head). The 96 MLP matmuls are already fused by `denseMlpQ8` (`gemvPath` at `seq==1`); the 120 delta projections + 32 attention projections remain per-op.
- Ollama MIMO decode ≈ 84–86 tok/s (clean benchmark); ENR 24.7–29.4 tok/s → 29–34% of Ollama.
- Prefill: ENR 512/1024 TTFT 2.99 s / 5.70 s vs Ollama 0.257 s / 0.334 s (11.6× / 17.0×).

## Implemented in this phase

1. **Amortized resident-buffer sweep** (`CudaBackend`): full `expungeResidentBuffers` scan moved off the per-lookup hot path (every 64 accesses). See `ENR_RUNTIME_REMEDIATION_REPORT.md`.

## Investigated and quantified (production path, not synthetic)

- Decode host overhead ("other" ≈ 15.6 ms/step on the clean baseline) is dominated by per-op H2D/D2D round-trips on the delta-net projections + per-op launch/synchronization + Java `float[]` allocation/`arraycopy` between primitives, **not** by recurrent-state transfers (those are already device-resident via `residentStatePtr`) and **not** by weight bytes (quantized weights are cached resident).
- Java-heap driver analysis: (a) the F32 `token_embd.weight` and `output.weight` are materialized on the host (`embed()` and `matmul("output.weight")` read F32 tensors; for a 248,320-vocab model that is ~4 GB each); (b) per-chunk transient `float[]` intermediates (`qkv/z/alpha/beta/convOut/qExp/kExp/v/core` and MLP `gate/up/h`) are large but GC-reclaimable; (c) 512-token chunking bounds per-chunk live set but not the host weight residency. Peak used-heap ~30.6 GB during prefill (jstat) is consistent with weights + transient churn, not a per-request leak.

## Status

- Numerical references preserved: **REAL_MODEL_VERIFIED** (`2.193450927734375E-5`, `3.0279159545898438E-5`, greedy oracle; 0 test failures).
- Throughput delta: **BENCHMARK_VERIFIED = NO / BLOCKED** — decode measurement contaminated by an unrelated Eclipse JVM at 93–95% GPU SM; the prior clean profile remains the reference.
- Deep GEMV/prefill/host-overhead fusion (the identified next lever — a device-resident delta-net block analogous to `denseMlpQ8`): **NOT_IMPLEMENTED**.
- Memory reduction (avoid host materialization of F32 embeddings/output or stream them): **NOT_IMPLEMENTED**.

## Remaining bottlenecks (quantified, from the frozen clean profile)

- Kernel ≈ 23.7 ms/step (58–59%): `gemv_q8_0_warp` ≈ 20.7 ms/step across ~249 launches; Q8 weight traffic ≈ 7.5–9 GB/step at 280–544 GB/s achieved vs 722 GB/s D2D ceiling.
- Host ≈ 15.6 ms/step: per-op H2D/D2D + launch/sync + Java allocation.
- Prefill: attention/GEMM + host orchestration (unchanged; no prefill kernel work in this phase).
