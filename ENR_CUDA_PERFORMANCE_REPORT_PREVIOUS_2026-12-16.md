# ENR CUDA Performance Report

**Date:** 2026-12-16  
**Repository:** `/home/petr/git/enr-221126`  
**GPU:** NVIDIA GeForce RTX 5070 Ti (Blackwell, compute capability 12.0 / `sm_120`), 16,303 MiB, driver 595.112.07 (driver reports CUDA Version 13.2)  
**Runtime:** Java 25, FFM CUDA Driver API, checked-in PTX loaded by `CudaBackend`  
**PTX compiler:** NVRTC 12.9 from the local nvidia-cuda-nvrtc tooling (`scripts/compile_prefill_ptx.py`, `scripts/compile_hybrid_ptx.py`), target `sm_120`, PTX ISA 8.8; the CUDA 13.2 driver JIT-loads and executes the `sm_120` PTX  
**Primary artifact:** `llama3.2:3b` SHA-256 `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`  
**Final end-to-end comparison:** `ENR_FINAL_BENCHMARK_REPORT.md`

---

## 1. Executive Summary

The previous remediation added correct batched prefill, vectorised decode and
deterministic GPU lifecycle handling, but end-to-end performance remained well
below Ollama. Profiling the actual kernels showed three dominant issues:

1. **Prefill matrix-matrix multiply ran on FP32 CUDA cores at only ~4.1 TFLOP/s**
   because every weight value was dequantized once per 16-token tile and the
   inner loop issued one shared load per FMA.
2. **Prefill attention was an unoptimised per-key online-softmax loop** with a
   warp reduction and two `expf` calls per query/key pair; at 8,192 context it
   cost ~294 ms per layer (~8.2 s of a 28-layer forward).
3. **Decode attention and QKV/RoPE were launch-heavy and under-parallelised**:
   decode used 28 separate attention+KV-append launches, mixed-quant layers
   split QKV into 3 launches, and separate RoPE launches; the Q8_0 kernel used
   one scalar thread per output element (10.9 GB/s on the MiMo tensor test).

This task implemented:

- Tensor-core `mma.sync.aligned.m16n8k16` FP16-input/FP32-accumulate prefill
  GEMM (`gemm_f16_mma`) with reusable Q4_K/Q6_K/Q8_0-to-FP16 conversion buffers.
- A tiled/pre-tokenized prefill attention rewrite with transposed K shared
  staging, lane-per-key dot products, SFU `ex2.approx` softmax, and shuffle-
  broadcast probability/value accumulation.
- A 1024-thread-per-head warp-parallel decode attention kernel with fused KV
  cache append (24 head blocks, 32 warps each, GQA shared cache reads).
- Fused QKV+RoPE decode kernel (pair-row projection with mixed Q4_K/Q6_K support),
  fused gate+up+SiLU, fused residual GEMV, and fused KV append.
- Fast Q8_0 warp decode and exact FP32 token-tiled Q8_0 batch GEMV; Q8_0
  FP16 conversion + MMA GEMM kernels implemented and unit-tested (not wired
  into production `matmulQuantized`, which remains exact FP32 for Q8).
- Slice-aware, bounded-LRU quantized weight device cache; reusable conversion
  scratch; per-kernel CUDA-event/host-launch profiler and kernel attribute
  queries.

Key measured effects (full comparison in `ENR_FINAL_BENCHMARK_REPORT.md`):

| Operation | Before this task | After this task | Improvement |
|---|---:|---:|---:|
| Prefill 2048 tokens (`PrefillPerformanceTest`) | 3,424 ms | **478 ms** | **7.2×** |
| Prefill 1024 tokens | 1,559 ms | **206 ms** | **7.6×** |
| Prefill 512 tokens | 744 ms | **112 ms** | **6.6×** |
| Prefill 128 tokens | 180 ms | **51 ms** | **3.5×** |
| Attention prefill 8K (per layer) | 293.9 ms | **104.8 ms** | **2.8×** |
| Attention decode 2K context (per layer) | 199 µs | **29 µs** | **6.8×** |
| Decode attention 32–128 context | ~20–42 µs | **~5.8 µs** | **3.5–7×** |
| Decode throughput (isolated warm) | ~166 tok/s (v2) | **~204 tok/s** | **1.23×** |
| Q8_0 GEMV (MiMo tensor) | 10.9 GB/s | **125.9 GB/s** | **11.5×** |
| GEMM throughput (Q4_K/Q6_K FP16 MMA) | ~4.1 TF/s FP32 | **~44–50 TF/s** | **~11–12×** |
| QKV+RoPE decode | 1.17 ms/tok | **0.70 ms/tok** | **1.67×** |
| Attention decode (per token, short ctx) | 0.72 ms | **0.30 ms** | **2.4×** |

These gains are real kernel-level measurements on the RTX 5070 Ti. They do not
yet reach all original 90%/110% end-to-end acceptance targets; the remaining
bottlenecks are quantified in §7 and the final benchmark report.

---

## 2. Quantized Formats and Execution Strategy

| GGML format | Local model usage | Decode strategy | Prefill strategy | Numerical behavior / tolerance |
|---|---|---|---|---|
| Q4_K (12) | Llama 3.2 3B (q/k/v/o/gate/up), Qwen4 dense + experts | Warp-per-row block decode (`gemv_q4_k_warp`), fused QKV+RoPE (`qkv_rope_fused`), fused gate+up+SiLU, fused residual add. Block-wise dequant on the fly; original bytes unchanged. | Convert matrix once per prefill chunk to reusable FP16 scratch (`dequant_q4_k_to_f16`), then `gemm_f16_mma` (`mma.sync` m16n8k16, FP32 accum), 128-token tiles. | Prefill FP16 operand rounding; measured prefill logit max diff 5.7e-3 vs sequential FP32; decode path matches CPU within ~5e-5 on Llama correctness gate. `PrefillKernelsTest` batch FP32 reference path max diff ≤5.4e-7. |
| Q6_K (14) | Llama 3.2 3B `token_embd` + `ffn_down`; Qwen4 `output`/some matrices | Warp-per-row block decode (`gemv_q6_k_warp`), fused residual add; tied logits use same warp GEMV. | Convert once to FP16 scratch (`dequant_q6_k_to_f16`) then FP16 MMA GEMM. | Prefill FP16 operand tolerance; decode matches CPU. |
| Q8_0 (8) | MiMo Q8_0 (9.5 GB), some Qwen4 tensors | Warp-per-row 4-block/iteration decode (`gemv_q8_0_warp`, 11.5× over scalar kernel). | Public `matmulQuantized`: exact FP32 token-tiled kernel (`gemv_q8_0_batch_exact`) for seq>1, preserving strict 1e-3 CPU-equivalence tests (this is the path used by MiMo). `dequant_q8_0_to_f16` + `gemm_f16_mma` exists and is unit-tested (seq16 max diff 3.6e-4 vs CPU) but is not wired into production Q8 `matmulQuantized`; only Q4_K/Q6_K fused `GpuTransformer` prefill uses FP16 MMA. | Exact path ≤1e-3; Q8 FP16 conversion is experimental/test-only (no production Q8 Tensor Core claim). |
| Q5_K (13), Q4_0/1, Q5_0/1 | Not present in primary local models | Not implemented in fused CUDA fast path; explicit fallback/unsupported | Same | **NOT IMPLEMENTED as fast kernel** — no claim of acceleration; generic CPU/fallback path remains explicit. |
| F16 (1) / BF16 (30) | Qwen4 small indexer/PLE tensors (22 BF16 + 1 F16), standard GGUF F16 models | Loader dequantizes to F32; shared `CudaBackend.matmul` FP32 tiled kernel / CPU fallback | Shared FP32 tiled matmul; no BF16/FP16 tensor-core GEMM implemented yet. | Exact FP32 path; BF16/F16 tensor-core acceleration is a remaining gap. |
| F32 (0) | Norms, SSM scalars, synthetic fixtures | Shared FP32 elementwise / matmul kernels | Same | Exact FP32. |

> Tensor Core path evidence: `enr-compute-cuda/src/main/cuda/prefill_kernels.cu`
> contains `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` inline PTX;
> generated `enr_prefill_kernels.ptx` contains the instruction and declares
> `.version 8.8`, `.target sm_120`. It is executed only for `sm_120`-JIT-loaded
> PTX; numerical tests and kernel event timings confirm the instruction path
> produces correct results. Exact Tensor Core utilisation **cannot be measured**
> on this host because `ncu`/`nsys` are not installed; no utilisation percentage
> is claimed.

---

## 3. Prefill / Attention Profiling and Changes

### 3.1 Measured baseline bottleneck breakdown

Before the rewrite (`CudaOpProfile` / `PrefillPerformanceTest` on the RTX 5070 Ti):

| Operation | Baseline measurement |
|---|---:|
| `gemv_q4_k_batch` seq16, q 3072×3072 | 0.0868 ms, 3.48 TF/s |
| `gemv_q4_k_batch` seq128, q | 0.588 ms, 4.11 TF/s |
| `gemv_q4_k_batch` seq128, gate 8192×3072 | 1.554 ms, 4.15 TF/s |
| `gemv_q6_k_batch` seq128, down 3072×8192 | 1.503 ms, 4.29 TF/s |
| `attention_prefill` seq 256 (per layer) | 0.468 ms |
| `attention_prefill` seq 1024 (per layer) | 5.146 ms |
| `attention_prefill` seq 4096 (per layer) | 74.956 ms |
| `attention_prefill` seq 8192 (per layer) | 293.878 ms |

The FP32 batch kernel's inner loop loaded shared memory `x` twice per shared
weight decode per token (`2 loads : 2 FMA`), limiting throughput to ~4 TF/s and
repeated full weight dequantization every 16 tokens.

### 3.2 Tensor-core prefill GEMM (`gemm_f16_mma`)

- Matrix is converted once per prefill chunk into a reusable row-major FP16
  scratch buffer; original quantized bytes remain the authoritative model
  storage in the host GGUF/QuantizedWeight cache.
- Kernel tile: `M=128 tokens × N=64 outputs`, 8 warps; each warp computes one
  `m16n8k16` N-tile across 8 token sub-tiles; K processed in chunks of 64.
- Shared memory: A `[128][72]` FP16 + W `[64][72]` FP16 = 27,648 bytes with
  padding stride 72 to eliminate bank conflicts; 8 warps cooperate on coalesced
  FP16 tile staging; accumulators stay in FP32 registers.
- Achieved throughput (MmaPerfProfile, warm):

| Matrix (seq=2048, fp16 MMA) | Time | TFLOP/s |
|---|---:|---:|
| q 3072×3072 | 0.794 ms | 48.7 |
| gate 8192×3072 | 2.094 ms | 49.2 |
| down 3072×8192 | 2.183 ms | 47.2 |

At seq=128, q/gate/down achieved 27.4 / 41.0 / 18.9 TF/s respectively (small-M
grid occupancy/tail effects), versus 3.5 / 4.1 / 3.6 TF/s FP32 baseline.

### 3.3 Conversion kernel optimisation

The first conversion kernel (one thread per 64-element chunk) achieved only
~54 GB/s output because each tensor store was scattered across lanes. The final
kernel maps one 256-thread block per output row, one thread per element within
each 256-element superblock, producing coalesced 512-byte row writes:

| Conversion | Initial | Optimised |
|---|---:|---:|
| `dequant_q4_k_to_f16` (q 3072×3072) | 0.347 ms (54 GB/s out) | **0.0417 ms (452 GB/s out)** |
| `dequant_q4_k_to_f16` (gate 8192×3072) | 0.903 ms (56 GB/s) | **0.1825 ms (276 GB/s)** |
| `dequant_q6_k_to_f16` (down 3072×8192) | 0.942 ms (53 GB/s) | **0.2142 ms (235 GB/s)** |

Conversion is invoked once per matrix per prefill chunk (prefill chunk cap was
raised from 256 to 2048 tokens to amortize it; two 2048-token chunks cover 4K,
four cover 8K).

### 3.4 Tiled causal prefill attention rewrite

Old kernel: block per head, 8 warps × 2 query slots; every key did a per-lane
dot, warp reduction, up to two `expf`, and online max update per key.

New `attention_prefill` (`Q_TILE=16`, `K_TILE=32`):
- Query tile and K/V tile staged in shared memory; K is transposed with stride
  `K_TILE+1` so each lane owns one key and reads `K[d][lane]` conflict-free.
- Phase 1 computes each query/key dot as a direct per-lane loop over `headDim`
  with no warp reduction; causal mask applied per query.
- Phase 2 broadcasts each key probability with `__shfl_sync` and accumulates V
  with lanes split over head dimensions (no reductions); online-softmax state
  is updated once per K-tile, alpha scaling skipped when max does not increase,
  and softmax exponent uses SFU `ex2.approx` (observed max attention diff vs
  CPU reference 2.98e-8 in `PrefillKernelsTest`).
- Shared memory: `(headDim*33 + 32*headDim + 16*headDim) * 4` bytes (41,472 B
  for headDim=128).

Results (per layer, warm):

| Sequence | Before | After | Speed-up |
|---:|---:|---:|---:|
| 256 | 0.468 ms | 0.165 ms | 2.8× |
| 1024 | 5.146 ms | 1.833 ms | 2.8× |
| 4096 | 74.956 ms | 26.755 ms | 2.8× |
| 8192 | 293.878 ms | 104.800 ms | 2.8× |

### 3.5 End-to-end prefill effect (`PrefillPerformanceTest`, real llama3.2:3b)

| Tokens | Baseline | Current |
|---:|---:|---:|
| 128 | 180 ms | 51 ms (2,510 tok/s) |
| 512 | 744 ms | 112 ms (4,571 tok/s) |
| 1024 | 1,559 ms | 206 ms (4,971 tok/s) |
| 2048 | 3,424 ms | 478 ms (4,285 tok/s) |

16K/32K prefill and long-context final benchmark numbers are recorded in
`ENR_FINAL_BENCHMARK_REPORT.md`.

---

## 4. Decode Profiling and Changes

### 4.1 Per-op timing/instrumentation

Added to `CudaBackend`:
- `beginKernelProfile()` / `endKernelProfile()`: records CUDA events around every
  `launchRaw` kernel and host-side FFM parameter-fill + `cuLaunchKernel` time;
  returns per-op `{calls, kernelMs, hostLaunchMs}` with zero overhead when
  disabled.
- `kernelAttribute(attribute, function)`: `cuFuncGetAttribute` wrapper used to
  report register/local/shared usage (e.g. decode kernels: 37–48 registers, no
  local spills; `gemm_f16_mma`: 128 registers).
- Function-name registry for all prefill/hybrid kernels.
- Reused `LaunchScratch` FFM storage and shared no-sync `launchRaw` path (the
  private `launch` previously allocated an Arena per kernel and called
  `cuCtxSynchronize` after every launch; this was a major host/prefill overhead
  for non-fused models).

Representative decode profile (llama3.2:3b, 28 layers, warm; profile events add
~0.3 ms/token over unprofiled wall time, values are per output token):

| Op | Calls/tok | Kernel ms/tok | Notes |
|---|---:|---:|---|
| `gate_up_silu_q4_k` | 28 | 1.69–1.76 | two Q4_K weight streams per row; compute/dequant limited |
| `gemv_q4_k_add` | 42 | 0.93–1.14 | attn output + 14 Q4_K down layers |
| `qkv_rope_fused` | 28 | **0.70** | replaces separate QKV (1 or 3 launches) + rope; mixed Q4_K/Q6_K |
| `gemv_q6_k_add` | 14 | 0.52 | 14 Q6_K down layers |
| `gemv_q6_k_warp` (logits) | 1 | 0.46 | tied token_embd, ~708 GB/s |
| `rmsnorm` | 57 | 0.39 | 2 per layer + final |
| `attention_decode_warps` | 28 | 0.30 | includes fused KV cache append |
| `embedding` | 1 | 0.02 | |
| **Total kernel time** | | **~4.8–5.3** | unprofiled decode ~4.8–4.9 ms/token (~204 tok/s in isolated loop) |

Host launch overhead measured ~0.8 ms/token over ~255 launches, largely
overlapped with GPU work in the single stream.

### 4.2 Decode attention and fused KV append

Old fused `attention_decode` (one 256-thread block per head, scalar shared
tiling) measured ~42 µs at kvLen=32 (cold), 19.5 µs at 128, 50 µs at 512,
199 µs at 2048.

New `attention_decode_warps`:
- One block per query head, **1024 threads / 32 warps per head**; each warp
  processes a strided key subset with online softmax in registers (coalesced
  K/V loads; `ex2.approx`); partial `(m, l, O)` states are combined in shared
  memory.
- Fuses KV cache append for the new token: the first head of each GQA group
  writes the new K/V into the layer cache; all heads read the new key directly
  from the K/V projection buffers, so no cross-block sync is needed and the
  separate kv_append launch is removed.
- Measured latency: 5.8 µs at kvLen=32/128, 9.6 µs at 512, 16.3 µs at 1024,
  29.4 µs at 2048 (vs old ~42/20/50/199 µs; at 2048 ~6.8× faster).

### 4.3 Fused QKV + RoPE

`qkv_rope_fused` computes two adjacent output rows per warp (one RoPE pair),
sharing x loads between the pair; it handles mixed per-matrix Q4_K/Q6_K types
in one launch and applies interleaved RoPE (q and k) inside the kernel. This
replaced the old all-same fused QKV / mixed 3-launch fallback plus a separate
`rope_llama_dual` launch. Profile time 0.70 ms/token vs ~1.17 ms/token combined
baseline.

### 4.4 Evaluated decode optimisations that were rejected

All experimental alternatives were measured and kept out of the default path:

1. **Shared-x decode GEMV** (`gemv_q4_k_shared`, gate/up shared): no win
   (0.0483 ms vs 0.0491 ms for gate/up; add 0.0132 vs 0.0121 ms; plain GEMV
   0.0275 vs 0.0245 ms) — Q4_K decode is dequant/instruction-bound, not x-load
   bound.
2. **Pair-row residual GEMV** (two rows per warp): slower (0.0396 ms vs
   0.0292 ms for Q6_K down; 0.0309 vs 0.0249 ms Q4 gate) due to reduced block
   parallelism/higher register pressure.
3. **DP4A activation-quantised Q4_K kernels** (`quantize_q8_0` + `gemv_q4_k_dp4a*`
   + `gate_up_silu_q4_k_dp4a`): symmetric per4/per32 activation quantisation
   improved gate/up kernel throughput ~14–27% but produced logit deviations up
   to 0.105 > existing 0.05 correctness gate; affine per4 quantisation reduced
   error (prefill max diff 9.2e-3; 23-step max 0.0616) and add-only affine
   passed (max 0.0355) but was slower overall after quantisation launches.
   These functions remain available only behind default-off test toggles
   (`ENR_DP4A_GATE`/`ENR_DP4A_ADD`) and are **not used by default**; strict
   numerical correctness is preserved.

Decode throughput is still limited by the FP32 dequant+FMA instruction path of
Q4_K kernels (~450–570 GB/s effective vs ~700 GB/s for Q8/Q6 large matrices).
Further gains require a higher-accuracy quantized-activation dot strategy or
pre-dequantized/tensor-core decode scheme; not claimed as complete.

---

## 5. Q8_0, MiMo/Qwen4/DeepSeek Shared CUDA Paths

### 5.1 Q8_0

- `gemv_q8_0_warp`: warp-per-row decode, four 32-element blocks per iteration
  with 8 lanes per block and one final warp reduction; measured 0.0354 ms vs
  0.4079 ms old scalar kernel on `blk.3.attn_k.weight` (1024×4096, 4.5 MB),
  11.5× speedup; exact numerical match at seq=1.
- `gemv_q8_0_batch_exact`: FP32 token-tiled exact matmul for public
  `ComputeBackend.matmulQuantized` (used for all seq>1 Q8 calls; preserves
  1e-3 CPU-equivalence tests and is the final MiMo path).
- `dequant_q8_0_to_f16` + `gemm_f16_mma`: FP16 conversion/tensor-core kernels
  implemented and unit-tested (seq16 max diff 3.6e-4 vs CPU); they are not
  selected by the public Q8 `matmulQuantized` path, which stays exact FP32.

### 5.2 MiMo / Qwen35 CUDA architecture ops

Added `HybridKernels` extension interface in `enr-compute` and CUDA
implementations in `hybrid_kernels.cu` / `CudaBackend`:
- `delta_rule_batch`: batched Gated DeltaNet recurrence (L tokens, H heads,
  Dk/Dv, l2norm + qscale, state updated in place) — replaces CPU double loops.
- `conv1d_batch_causal_silu`: batched causal depthwise conv with carry state.
- `rmsnorm_gated_silu` / `rmsnorm_gated_sigmoid`: per-head RMSNorm + gates.
- `rope_half_batch`: batched partial rotate-half RoPE.
- `sigmoid_mul`, `swiGlu`: attention gating and dense SwiGLU.
- `HybridTransformer` dispatches these when the backend implements
  `HybridKernels`; CPU fallbacks are counted per op
  (`HybridTransformer.cpuFallbackCounts()`), and the real MiMo CUDA oracle test
  confirms an empty fallback map for the GPU path.

Measured real MiMo CUDA path on the final build (`MiMoCudaOracleTest`,
`MiMoCudaPathTest`, `MiMoProfile`, 12-token prompt):
- `MiMoCudaOracleTest`: **10/10 reference greedy tokens exact**; prefill 18.34 s
  cold; tracked `cpuFallbackCounts()` empty.
- `MiMoCudaPathTest`: CUDA vs CPU **max|logit diff| = 1.72e-5** (<1e-2 gate),
  first token `248068` exact; cold prefill 16.14 s.
- `MiMoProfile` final build: first cold forward **17.36 s**, warm second
  forward **303 ms** (argmax 248068 both). Profiled GPU kernel sum across two
  forwards was 130.45 ms (~65 ms/forward): `gemv_q8_0_batch_exact` 107.12 ms
  (496 calls; exact FP32 Q8 path), `delta_rule_batch` 6.60 ms,
  `rmsnorm` 6.13 ms, `gemv_q8_0_warp` 4.27 ms, gated norm/conv/rope/silu/gating
  ~6 ms. The remaining cold-forward time is host lazy GGUF read/materialization
  and upload of the 9.5 GB Q8_0 file.
- Remaining limitation: host-side orchestration/transfers still exist between
  per-op GPU kernels (g/beta prep, head expansion/reorder loops, q/k RMSNorm,
  layout copies), preventing a fully device-resident hybrid graph; no silent
  fallback for the accelerated ops.

### 5.3 DeepSeek MLA CUDA execution

Added `MlaKernels` extension interface and `mla_decode` CUDA kernel:
- One block per head: `qAbs = qNope @ wkB` in shared memory, warp-parallel
  scores over latent `kvC` + decoupled `kPe`, block softmax, latent weighted
  sum, `wvB` projection.
- `DeepSeekTransformer` dispatches to `mlaKernels.mlaDecode` when available and
  records `cpuFallbackCounts()` `mla_decode` otherwise; MLA weight matrices are
  uploaded/cached by array identity.
- Synthetic real-fixture validation `DeepSeekCudaMlaTest`: CUDA vs CPU
  max|logit diff| **1.49e-8**, no `mla_decode` CPU fallback, incremental decode
  consistent. Real split-layout DeepSeek validation remains **BLOCKED** (no
  local artifact; legacy `attn_kv_b` explicitly unsupported).

### 5.4 Qwen4 end-to-end generation

- Fixed `Qwen4Transformer.hcCombine` duplicate residual accumulation bug (two
  identical `res += blockOut*w` lines).
- Fixed `CpuBackend.matmulQuantized` ignoring `QuantizedWeight.byteOffset` for
  packed expert slices (previously made CPU Qwen4 generation incoherent;
  regression test `QuantizedSliceMatmulTest` added).
- Qwen4 now dispatches conv1d, gated delta rule, sigmoid-gated RMSNorm, partial
  RoPE, attention gating, shared-expert SwiGLU and attention core through shared
  hybrid/backend paths when CUDA is available, with `cpuFallbackCounts()`.
- Real 34 GB Qwen4 artifact verified end-to-end:
  - CPU (`Qwen4GenerationTest`): prompt "The capital of France is" generates
    `[11751,13,561,6511]` → text `" Paris. The capital"` in ~40 s.
  - CUDA (`Qwen4CudaGenerationTest`, final JUnit **PASS** in 26.39 s): same 4
    tokens/text; `fallbacks={}`. Final profiling run (`Qwen4CudaGen`): prompt 5
    tokens, cold prefill **25.51 s** (lazy dense weight upload + expert slice
    setup), decode steps 415/475/421/337 ms, VRAM **4.18 GB**.
  - `Qwen4LoadTest`, `Qwen4DeltaLayerTest`, `Qwen4ForwardTest` PASS; full
    end-to-end generation verified on CPU, CUDA and production runtime.

---

## 6. GPU Memory, Weight Cache and Instrumentation

- **Slice-aware cache:** `CudaBackend.uploadQuantized` now uses
  `(byte[] identity, byteOffset, rows, cols, ggmlType)` keys and uploads only
  the slice bytes (`rawSizeBytes()`), fixing expert-slice OOM and repeated full
  tensor uploads.
- **Bounded LRU cache:** cache size capped at `min(totalMemory*3/4, 12 GiB)`
  and further limited by actual free device memory minus a 0.5–2 GiB reserve
  (`effectiveWeightCacheLimit()` using `cuMemGetInfo`). Least-recently-used
  weights are evicted before growth and retried on `cuMemAlloc` failure, so an
  external GPU allocation cannot be starved by the resident weight cache;
  conversion scratch is reused across calls (`ensureConversionScratch`) and
  freed on close.
- **GpuTransformer sessions:** existing deterministic KV/scratch ownership
  preserved; prefill temporary buffers (`x/tmp/q/attn/k/v/gate/up/h` + FP16
  weight scratch) allocated once per call and freed in `finally`. KV growth
  uses `growthCapacity`: small decode growth keeps 25% headroom, while a large
  prefill jump (≥4096 tokens) allocates `needed + max(512, needed/8)` upfront
  (12.5% headroom) so the next decode token does not copy old+new multi-GB KV
  buffers. `GpuGrowthCapacityTest` covers the policy; 32K final benchmark
  completed with 10,990 MiB peak and no OOM.
- **Attributes recorded:** Q4/Q6 decode 37–40 regs, fused QKV 48, decode
  attention 46, prefill attention 56, batch GEMV 52–56, FP16 MMA 128 regs
  (maxThreads 512), Q8 warp 40 regs, no local spills.
- **Allocation safety:** conversion scratch allocation failure, cache-limit
  free-memory accounting and LRU eviction/retry on allocation failure are
  handled; MiMo and Qwen4 CUDA tests pass under both free and externally
  occupied GPU memory; Qwen4 generation runs with bounded VRAM (~4.2 GB).

### 6.1 Instrumentation contract

`CudaBackend` exposes `beginKernelProfile()`, `endKernelProfile()` (map op →
`{calls, kernelMs, hostLaunchMs}`), `kernelAttribute(attr, fn)`, and
`isKernelProfileEnabled()`. The profiler is disabled by default and adds no
allocation in normal execution. It was used to produce the per-op tables in
this report. Host-side `launchRaw` uses reusable FFM scratch; high-level
`launch` now shares the same path without per-kernel `cuCtxSynchronize`.

---

## 7. Remaining CUDA Performance Bottlenecks and Limitations

1. **Llama decode** is still ~204 tok/s isolated (~73% of Ollama's ~272–278
   tok/s), short of the 90% target. Profiling attributes most time to Q4_K
   gate/up and output/down GEMV dequant+FMA instruction throughput (~450–570
   GB/s effective), plus ~0.8 ms/token host launch overhead across ~255
   kernels. A high-accuracy quantised-activation dot (or higher-throughput
   pre-dequantised decode representation) is required for further large gains;
   our evaluated dp4a variants failed strict numerical gates or were slower.
2. **Prefill** improved 3.5–7.2×; 2,048-token warm prefill is 478 ms, and
   long-context attention remains O(n²) per chunk at ~105 ms/layer at 8K
   before final chunking. Tensor Core throughput reaches
   ~47–50 TF/s per GEMM, but conversion and attention still leave a gap to the
   original ≤110% TTFT / ≤125% 8K targets; see final benchmark report.
3. **Concurrency** remains safely serialized by `gpuLock`; aggregate throughput
   improves with single-stream decode speed but does not claim parallel GPU
   execution.
4. **Formats:** Q5_K/Q4_0/Q5_0 and BF16/F16 tensor-core GEMM are not
   implemented in the fast CUDA path; Q8_0 uses the exact FP32 batch kernel for
   all public seq>1 calls (FP16 conversion+MMA kernels are unit-tested but not
   wired into production).
5. **MIMO/Qwen35** architecture-specific ops are GPU-dispatched, but the
   executor still orchestrates host arrays/transfers per op; a fully
   device-resident hybrid graph is future work. Cold 9.5 GB model materialisation
   dominates first-request time (17.36 s) due to lazy GGUF reads/upload; warm
   forward is 303 ms.
6. **DeepSeek** GPU MLA synthetic equivalence is verified (1.49e-8); real
   split-layout model validation is BLOCKED by local artifact availability,
   and legacy combined `attn_kv_b` remains explicitly unsupported.
7. **Qwen4** dense/expert Q4_K/Q6_K weights are bounded-cache GPU accelerated;
   the 34 GB model's cold prefill remains ~25.5 s and decode ~0.34–0.48 s/token
   in our test due to host orchestration and expert slice materialization; MTP
   and QSA indexer beyond top-k 2048 remain unsupported by design.
