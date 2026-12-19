# ENR — Native MMQ Port and Multi-Architecture Prefill Optimization

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126` · **Branch:** `master` @ `c7904bc` (no Git mutations)

---

## 1. Executive summary

This phase studied llama.cpp's quantized **MMQ** (prefill GEMM) implementation and ported the **Q4_K DP4A MMQ** path into ENR's shared CUDA backend: Q8_1 activation quantization + direct Q4_K weight read + `dp4a` dot products + per-scale/min application, using the upstream `load_tiles_q4_K` / `vec_dot_q4_K_q8_1_impl_mmq` / `write_back_dp4a` algorithm and tile/warp mapping.

**Result (honest):**
- The port is **numerically correct** (argmax matches the exact FP16 path; generated text identical on 3 prompts; max logit diff 0.115, expected Q8_1 per-32-block int8 precision).
- It is **slower than ENR's existing FP16 tensor-core MMA path** on this GPU (prefill 1027 vs 4443 tok/s at 4096 tokens, ~4.3×), so it is **opt-in only** (`-Denr.prefill.mmq=true`), and the default prefill path remains the existing `gemm_f16_mma` (no regression).
- **Why:** the upstream llama.cpp **sm_120 (Blackwell)** fast MMQ path is the **INT8 tensor-core MMA** variant (`vec_dot_q8_1_q8_1_mma` + `ldmatrix` + `write_back_mma`, `mma.m16n8k32.s8`). The DP4A variant ported here (llama.cpp's Pascal/non-MMA fallback) runs on CUDA cores and cannot beat ENR's FP16 tensor-core MMA. The INT8-MMA port is the remaining large step.

**Also completed:** exhaustive FP16 verification (all 65536 patterns) and the ggml-authors MIT copyright notice in `GgufQuant.java`.

---

## 2. Upstream revisions and files inspected

| Repo | Revision | Files |
|---|---|---|
| `/home/petr/git/llama.cpp` | `eb25b7263e1604b4382295563f5a924002d6f87c` (2026-08-25) | `ggml/src/ggml-cuda/mmq.cuh`, `mmq-vec-dot.cuh`, `mmq-load-tiles.cuh`, `mma.cuh`, `quantize.cu`, `vecdotq.cuh`, `mmq-config-{ampere,blackwell}.cuh`, `ggml/src/ggml-quants.c`, `ggml/src/ggml-common.h` |
| `/home/petr/llama.cpp` | `65091386227039bfb81ee3426537656e3b4a3f83` (2026-08-14) | cross-check |

### Upstream MMQ algorithm (documented from source)
- **Activation:** quantized to Q8_1 (`block_q8_1`: `half2(d, s)` + 32 int8; `quantize_q8_1`/`quantize_mmq_q8_1` in `quantize.cu`). `d = amax/127`, `s = sum(raw x)`, `q = round(x/d)`.
- **Weight:** Q4_K block read directly (144 bytes: `d`, `dmin`, `scales[12]`, `qs[128]`); `load_tiles_q4_K` stages it into shared (`x_qs` + `x_dm`/`x_sc`).
- **Tile/warp org:** `I=128` output rows, `J` tokens, `256` threads (8 warps); warp→token, lane→row (`j = j0 + threadIdx.y`, `i = i0 + threadIdx.x`).
- **Dot product:**
  - **DP4A path** (Pascal / fallback): `vec_dot_q4_K_q8_1_impl_mmq` → `dp4a((v[j]>>4i)&0x0F0F0F0F, u[i*QI8_1+j])`, then `d_w*d_act*sc*sumi - dmin_w*s_act*m`.
  - **INT8-MMA path** (Turing+/sm_120): `vec_dot_q8_1_q8_1_mma` uses `ldmatrix` + `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`, plus `write_back_mma`. This is the path llama.cpp uses on the RTX 5070 Ti.
- **Dispatch:** `mmq-config-blackwell.cuh` handles FP4 only and falls back to `mmq-config-ampere.cuh` for Q4_K/Q6_K; Q4_K/Q6_K MMQ config I=128, nthreads=256, sram layout Q8_1/Q6_K, K_vram=256.

---

## 3. Source-level provenance

| ENR implementation | Upstream source | Provenance |
|---|---|---|
| `quantize_x_q8_1` (prefill_kernels.cu) | `quantize_q8_1` (ggml-cuda/quantize.cu) + `block_q8_1` (ggml-common.h) + `quantize_row_q8_1` (ggml-quants.c) | **ADAPTED_PORT** |
| `gemm_q4_k_mmq` (prefill_kernels.cu) | `load_tiles_q4_K` (mmq-load-tiles.cuh) + `vec_dot_q4_K_q8_1_impl_mmq` (vecdotq.cuh) + `mul_mat_q` warp/lane mapping + `write_back_dp4a` (mmq.cuh) | **ADAPTED_PORT** |
| `h2f`, `dp4a_s8_acc` (helper) | `ggml_cuda_dp4a` (`__dp4a`), hardware `cvt.f32.f16` | adaptation |
| Prior: `f16_to_f32` branchless, `attention_prefill_mma`, `GgufQuant` dequant, `scale_min_k4` | (previous phases) | DIRECT_PORT/ADAPTED_PORT |

The DP4A MMQ kernel preserves the upstream algorithm: Q8_1 quantization, Q4_K block-without-dequant read, the `dp4a` dot formula, the `dm4.x*sumf_d - dm4.y*sumf_m` scale/min application, and the warp/lane tile mapping.

---

## 4. OOP integration and shared vs architecture-specific ownership

- **Shared CUDA infrastructure:** `quantize_x_q8_1` and `gemm_q4_k_mmq` live in the shared `prefill_kernels.cu`, loaded by `CudaBackend` (`fnQuantizeXQ8_1`, `fnGemmQ4KMmq`), selectable by any standard dense-decoder adapter (Llama3/Qwen2/Qwen3/LlamaLayout) with Q4_K weights. No Llama-specific assumptions in the dispatch (`GpuTransformer.gemvBatch` checks `Q4_K`, `in%256==0`, `seq>=16`).
- **Adapter-owned:** weight layout/tensor mapping (unchanged); architecture topology.
- **Opt-in gate:** `-Denr.prefill.mmq=true` (default false, to avoid regressing the fast FP16-MMA path).

---

## 5. Correctness results

| Check | Result |
|---|---|
| Full reactor `mvn -o test` | **338 tests, 0 failures, 0 errors, 47 skipped — BUILD SUCCESS** |
| `LlamaQualityRegressionTest` (BPE + COBALT-2749) | PASS |
| `RealQuantizedCudaTest` (CUDA vs CPU Q4_K/Q6_K) | 197 tensors, 0 mismatches |
| `AdapterIsolationTest` (7) | PASS |
| MMQ vs FP16-MMA logits (512 tokens) | argmax match (50); maxDiff 0.115 (Q8_1 int8 precision), maxAbs 5.87 |
| MMQ-on generated text (3 prompts) | **identical** to FP16-MMA (capital/poem/quantum) |

### Exhaustive FP16 conversion verification (all 65536 patterns)
| Category | Count | Bit-identical | Mismatch |
|---|---:|---:|---:|
| finite normal | 61440 | 61440 | 0 |
| subnormal | 2046 | 2046 | 0 |
| signed zero | 2 | 2 | 0 |
| infinity | 2 | 2 | 0 |
| quiet NaN | 1024 | 1024 | 0 |
| signaling NaN | 1022 | 0 | 1022 |
| **total** | **65536** | **64514** | **1022** |

**NaN policy:** the branchless conversion returns quiet NaN for signaling-NaN inputs (sets mantissa bit 22) where the prior branchy code preserved the raw NaN; all 2046 NaN inputs are NaN in both and equal ignoring bit 22. All non-NaN inputs are bit-identical.

`GgufQuant.java` now carries the ggml-authors MIT notice (verified against llama.cpp's `LICENSE`).

---

## 6. Before/after performance (RTX 5070 Ti, clean GPU)

### Prefill tok/s
| Tokens | FP16-MMA (default) | DP4A-MMQ (opt-in) | Ollama |
|---:|---:|---:|---:|
| 128 | 2909 | 921 | ~11488 |
| 512 | 5278 | 1069 | ~18331 |
| 1024 | 5988 | 1105 | ~25268 |
| 4096 | 4443 | 1027 | ~17832 |
| 8192 | 3090 | 931 | — |

DP4A-MMQ is ~4.3–5.4× slower than FP16-MMA. The default is FP16-MMA; decode unchanged (256/248/237/219 tok/s @32/128/512/1024; no regression).

### 4096-prefill kernel breakdown (MMQ off, default)
| Kernel | ms |
|---|---:|
| `gemm_f16_mma` | ~481 |
| `attention_prefill_mma` | ~382 |
| `dequant_q4_k_to_f16` | ~25 |
| total | ~922 ms (4443 tok/s) |

---

## 7. Multi-architecture regression

Full reactor 338/0/0/47; Llama3 (real model) quality/numerics pass; adapter isolation (Llama3/Qwen2/Qwen3/LlamaLayout/Qwen35/Qwen4/DeepSeek) pass; MIMO unchanged (42.5 tok/s). Qwen2/Qwen3 only have unit/synthetic tests (no real-model artifacts available) — not claimed as real-model verified.

## 8. CUDA memory / lifecycle

100 LOAD→INFERENCE→UNLOAD cycles: 0 failures, weights freed each cycle, shared context alive, VRAM returns to 1291→ baseline at shutdown (residual ~4–6 MiB/cycle is the driver's compiled-module cache, not weights). No lifecycle change this phase.

---

## 9. Remaining bottleneck and next step

Prefill GEMM is the remaining gap vs llama.cpp/Ollama. The ported **DP4A** MMQ cannot beat ENR's FP16 tensor-core MMA; the upstream **sm_120 MMQ** is the **INT8 tensor-core MMA** variant (`ldmatrix` + `mma.m16n8k32.s8` + `write_back_mma`, Q8_1 MMQ layout + the `load_tiles_q4_K` MMA data layout with interleaved nibbles). Porting that (and the Q6_K variant) is the concrete next step to reach llama.cpp prefill throughput.

Secondary levers (not implemented, measured earlier): multi-warp flash attention (current 1-warp/block ~50% occupancy), CUDA Graphs (decode ~16% host-launch overhead).

---

## 10. Files changed

- `enr-compute-cuda/src/main/cuda/prefill_kernels.cu` — `dp4a_s8_acc`, `h2f`, `quantize_x_q8_1`, `gemm_q4_k_mmq`.
- `enr-compute-cuda/.../enr_prefill_kernels.ptx` — regenerated (NVRTC, sm_120).
- `enr-compute-cuda/.../CudaBackend.java` — `fnQuantizeXQ8_1`, `fnGemmQ4KMmq` fields/loads/names/accessors.
- `enr-runtime/.../GpuTransformer.java` — `useMmq` toggle (default false), Q8_1 scratch buffers, Q4_K MMQ dispatch.
- `enr-core/.../GgufQuant.java` — ggml-authors MIT copyright notice.

## 11. Reproducible commands

```
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64
python3 scripts/compile_prefill_ptx.py
mvn -o -pl enr-core,enr-compute-cuda,enr-runtime -am install -DskipTests
mvn -o test -Dmaven.repo.local=/home/petr/.m2/repository
mvn -o -pl enr-tests test -Dtest=LlamaQualityRegressionTest,RealQuantizedCudaTest \
   -Denr.model.path=/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf
# MMQ A/B (opt-in):
java -Xmx16g -Denr.prefill.mmq=true -cp "$CP" /tmp/opencode/LlamaMmqCheck.java
java -Xmx16g -cp "$CP" /tmp/opencode/LlamaFullBench.java
```
