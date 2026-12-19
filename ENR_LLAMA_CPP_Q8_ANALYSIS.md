# ENR llama.cpp Q8 Analysis

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126`

## 1. Files examined (actual source)

- `ggml/src/ggml-cuda/vecdotq.cuh` — quantized vector-dot helpers. The Q8_0 path is `vec_dot_q8_0_q8_1` (`VDR_Q8_0_Q8_1_MMVQ = 2`, `VDR_Q8_0_Q8_1_MMQ = 8`), which:
  - loads 4 Q8_0 weight bytes via `get_int_b2` (two aligned `uint16` loads, because the Q8_0 `qs` sits at a 2-byte-aligned offset), and
  - computes the 4-element dot product with **`ggml_cuda_dp4a`** (the `dp4a.s32.s32` integer dot-product instruction) against a **Q8_1-quantized activation** (`int8`), applying the per-block scale `d8_0`/`d8_1` once at the end.
- The Q8_1 activation quantization (`quantize_row_q8_1`) quantizes the float activation to `int8` with a per-block scale, so the mat-vec runs in integer arithmetic.
- `get_int_b2` / `get_int_b4` — 2-byte vs 4-byte aligned int loads; Q8_0 uses `b2` (34-byte block → `qs` at `+2`), Q4_K/Q6_K use `b4`.

## 2. Key algorithmic difference vs ENR

| | llama.cpp | ENR `gemv_q8_0_warp` |
|---|---|---|
| dot product | **DP4A integer** (4×8-bit MAC/instruction) | 4 float FMA + 4 `cvt.s8→f32` sign extensions |
| activation | **quantized to int8 Q8_1** on the fly | float (exact) |
| weight load | 2× `uint16` (`get_int_b2`) | 4× `uint8` |
| scale handling | applied once per block in float | applied once per block in float |
| numerics | lossy (int8 activation) | float-exact |

ENR already had the full DP4A machinery for **Q4_K** (`dp4a_s8` intrinsic + `quantize_q8_0` + `gemv_q4_k_dp4a` in `prefill_kernels.cu`, wired in `GpuTransformer` behind `enr.dp4a.gate/add`), but **no Q8_0 DP4A path**.

## 3. What was implemented

A `gemv_q8_0_dp4a` kernel (Q8_0 weights × `quantize_q8_0` int8 activation) and a gated dispatch in `CudaBackend.matmulQuantized` (`-Denr.mimo.dp4a`/`ENR_MIMO_DP4A`, default **off**). See `ENR_MIMO_Q8_EXECUTION_REPORT.md`.

## 4. Techniques suitable / not suitable

- **Suitable:** DP4A integer dot-product with on-the-fly activation quantization (implemented, verified).
- **Not sufficient alone:** repacking Q8_0 into an aligned layout. The GEMV is **memory-bandwidth-bound** (~330–540 GB/s achieved vs 722 GB/s D2D ceiling; Ollama ≈660 GB/s), so reducing *compute* (DP4A) yields only a marginal gain. The measured DP4A result confirms this (see benchmark).

## 5. Expected memory overhead

Zero (no repacking; the Q8_0 weights stay in their GGUF layout). The DP4A path allocates only a per-call `int8` activation buffer (`in` bytes) + per-4-element scale/offset (`in` floats), released per call.

## 6. Numerical accuracy

DP4A + int8 activation quantization is **lossy**: measured MIMO CUDA-vs-CPU max logit diff rises from `2.193450927734375E-5` (exact) to `0.0156` (DP4A), while the greedy token oracle still matches (5/5). This is why the exact path remains the default.

## 7. Benchmark plan

Isolated GEMV (GemvBandwidthTest), full decode (`MimoDecodeProfileTest`), greedy oracle (`MiMoCudaOracleTest`), CUDA-vs-CPU (`MiMoCudaPathTest`), prefill, and Ollama comparison — with the provider selected via `-Denr.mimo.dp4a=true` and the exact path as the control.
