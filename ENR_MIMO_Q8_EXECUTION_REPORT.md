# ENR MIMO Q8 Execution Report

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126` · **Target:** RTX 5070 Ti (sm_120), CUDA 13.2, Java 25

## A. What was implemented

A new, llama.cpp-inspired **DP4A Q8_0 execution provider** for MIMO decode:

- **Kernel** `gemv_q8_0_dp4a` in `enr-compute-cuda/src/main/cuda/prefill_kernels.cu` — one warp per output row; 4-element dot products and weight sums via the existing `dp4a_s8` integer instruction; Q8_0 weight bytes read as two aligned `uint16` loads (`get_int_b2` style); per-4-element activation scale/offset applied per block.
- **Dispatch** in `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java`: `matmulQuantized` now takes the DP4A branch for `Q8_0 && seqLen == 1 && in % 32 == 0` when `q8Dp4aEnabled` (system property `enr.mimo.dp4a` / env `ENR_MIMO_DP4A`, **default false**), calling the existing `quantize_q8_0` kernel (int8 activation quantization) then `gemv_q8_0_dp4a`.

## B. llama.cpp comparison

Studied `vecdotq.cuh` (`vec_dot_q8_0_q8_1`, `get_int_b2`, `ggml_cuda_dp4a`). Reused conceptually: DP4A integer dot products + on-the-fly int8 activation quantization. Adapted: ENR's existing `quantize_q8_0` (per-4-element affine groups) and `dp4a_s8`. Not reused: the Q8_1 offset correction is folded into ENR's affine group offset; the exact float path is retained as the default/fallback.

## C. Provider architecture

- `Q8_NATIVE` (existing float-exact `gemv_q8_0_warp`) — **default**.
- `Q8_DP4A` (new) — selectable via `-Denr.mimo.dp4a=true`, lossy, greedy-token-correct.

No new runtime/model-loader/scheduler/session services were introduced; the provider is a kernel + a dispatch branch inside the existing `CudaBackend`.

## D. Weight representation

Unchanged: Q8_0 GGUF blocks remain on the device in their source layout (34-byte blocks). The DP4A path quantizes only the **activation** (per call), which is released immediately. No duplicate model weights.

## E. CUDA implementation

`gemv_q8_0_dp4a`: 8 warps/block, warp-per-row, 4 blocks per iteration (4 groups of 8 lanes), each lane = one 4-element activation group; `dp4a_s8(xq, qw)` for the dot, `dp4a_s8(0x01010101, qw)` for the weight sum, `acc += d * (off*sumW + sx*dot)`, warp reduction.

## F. Host overhead

Unchanged vs baseline (same upload/download). See benchmark.

## G. Performance (clean GPU, 64-step decode profile)

| Path | tok/s | kernel ms | gemv(dp4a) | quantize | gemv(warp, MLP) |
|---|---|---|---|---|---|
| Q8_NATIVE (baseline) | 22.37 | 1553.8 | — | — | 1338.7 |
| Q8_DP4A | 23.41–24.02 | 1584.9–1588.4 | 586.4–588.5 | 69.2–75.4 | 734.9–735.0 |

**Result: +5–7% decode (22.37 → ~23.4–24.0 tok/s).** The gain is modest because the GEMV is memory-bandwidth-bound, not compute-bound: DP4A removes arithmetic but not the ~330–540 GB/s weight-streaming ceiling. The 96 fused-MLP GEMVs (`denseMlpQ8`, the largest ~4.6 GB/step of traffic) still run `gemv_q8_0_warp`.

## H. Numerical correctness

- Greedy oracle (`MiMoCudaOracleTest`): **5/5 tokens match** with DP4A.
- CUDA-vs-CPU (`MiMoCudaPathTest`): `2.193450927734375E-5` (exact) → **`0.0156`** with DP4A — exceeds the 1e-2 tolerance (lossy by design). The exact path (default) still passes all gates (5/5).
- `decode vs fresh-prefill` (`MiMoHybridOracleTest`): `3.0279159545898438E-5` (unchanged; CPU-oracle path).

## I. Memory and stability

Full suite **469 tests / 0 failures / 0 errors / 55 skipped** with the provider present (gated off). No OOM, no leak; per-call activation buffers released.

## J. Remaining limitations (measured)

1. Q8_0 GEMV is memory-bandwidth-bound; DP4A and repacking-style changes yield only marginal gains. Ollama's ≈660 GB/s vs ENR ≈330–540 GB/s remains the core decode gap.
2. The fused MLP (`denseMlpQ8`) is still on `gemv_q8_0_warp`.
3. DP4A is lossy (CUDA-vs-CPU 1.56e-2) — intentionally not the default.
