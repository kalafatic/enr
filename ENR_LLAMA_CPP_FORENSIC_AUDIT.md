# ENR — Forensic Source-Code Audit: llama.cpp / llama2.c Reuse, Provenance and Engineering Deviations

**Date:** 2026-12-18 · **Audit type:** READ-ONLY (no production code modified) · **Repo:** `/home/petr/git/enr-221126`

---

## 1. Executive summary

The central question — *"did ENR genuinely reuse/port llama.cpp and llama2.c, or independently invent and optimize?"* — has a **clear, evidence-based answer**:

**ENR genuinely ported the CPU-side quantization layer, but independently invented most of the GPU-side CUDA execution.**

- **Genuine direct port (verified):** the entire quantized *dequantization* layer (`GgufQuant.java` — Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K) and the K-quant scale extraction (`scale_min_k4`) are line-for-line translations of llama.cpp `ggml-quants.c` (`dequantize_row_q4_K` etc. and `get_scale_min_k4`). The file header's "faithful port" claim is **true**.
- **Independently invented (verified):** the CUDA GEMV/GEMM/attention kernels (`gemv_q4_k_warp`, `gemv_q8_0_split_exact`, `attention_prefill`, `attention_decode_warps`, RMSNorm/RoPE/SwiGLU/fusion kernels) are separately written. The Q4_K/Q6_K GEMV *layout* is ported but the *math* is ENR's float-FMA, not llama.cpp's DP4A. The attention is a custom tiled implementation, **not** llama.cpp's flash attention.
- **Consequence (measured):** this provenance gap directly explains the performance deficit. Decode ≈73% of Ollama (float-FMA GEMV is roughly equivalent to DP4A — both memory-bound — so the gap is modest), but **prefill ≈13–31%** because ENR's custom `attention_prefill` (~0.9 TFLOP/s, 58% of prefill) is far slower than llama.cpp's flash attention, which was **not ported**.

llama2.c is **not present locally** (only `run.c` was previously fetched from the web); it was used correctly as an algorithmic/numerical reference, not as a code source (it is CPU-only FP32, with nothing to port for CUDA).

---

## 2. Repository and source identification

| Repository | Path | Version / revision | License |
|---|---|---|---|
| ENR | `/home/petr/git/enr-221126` | `master` @ `c7904bc` (2026-12-18), plus uncommitted working-tree changes | (project license) |
| llama.cpp (copy 1) | `/home/petr/git/llama.cpp` | commit `eb25b7263e1604b4382295563f5a924002d6f87c` (2026-08-25), tag `b10618` | MIT — "Copyright (c) 2023-2026 The ggml authors" |
| llama.cpp (copy 2) | `/home/petr/llama.cpp` | commit `65091386227039bfb81ee3426537656e3b4a3f83` (2026-08-14) | MIT |
| llama2.c | **not present locally** | only `run.c` fetched from `github.com/karpathy/llama2.c` in a prior session | MIT |

Key llama.cpp source files inspected: `ggml/src/ggml-quants.c`, `ggml/src/ggml-impl.h`, `ggml/src/ggml-common.h`, `ggml/src/ggml-cuda/vecdotq.cuh`, `mmvq.cuh`, `mmq.cuh`, `mmq-vec-dot.cuh`, `fattn.cuh`, `norm.cu`, `softmax.cu`, `rope.cuh`, `convert.cu`. (Version-note: both local llama.cpp copies are from 2026-08; the prior development phase also fetched `vecdotq.cuh`/`mmvq.cuh` from `master` via web — the `get_int_b2/b4`, DP4A and MMVQ structure is stable across both.)

---

## 3. Requirements-compliance table

| Requirement | Classification | Evidence |
|---|---|---|
| Study llama.cpp source deeply | **VERIFIED** | Prior deliverables (`ENR_LLAMA_CPP_Q8_ANALYSIS.md`, `ENR_COMPARATIVE_RUNTIME_RESEARCH.md`) cite exact `vecdotq.cuh`/`mmvq.cuh` functions; source is present locally and was read |
| Study llama2.c source | **PARTIAL** | `run.c` read; repo not cloned locally; used as numerical reference only |
| Reuse/port proven implementations | **PARTIAL** | Dequantization DIRECT_PORT; CUDA kernels NOT ported (float-FMA/naive attention) |
| Native ENR execution (no Ollama wrapper) | **VERIFIED** | `GpuTransformer`/`HybridTransformer` execute natively; no Ollama in the forward path |
| Independent architecture adapters | **VERIFIED** | `Llama3Adapter`/`Qwen2Adapter`/`Qwen3Adapter`/`Qwen35Adapter`/`Qwen4ExpAdapter`/`DeepSeekAdapter`; `AdapterIsolationTest` passes |
| CUDA execution | **VERIFIED** | shared `CudaBackend`; fused GPU forward |
| Persistent CUDA context across model unload | **VERIFIED** (recently implemented) | 100-cycle LOAD/UNLOAD, 0 failures, context shared |
| Performance ≥90% of llama.cpp/Ollama | **NOT_IMPLEMENTED** | decode ≈73%, prefill ≈13–31% |
| Numerical correctness vs reference | **VERIFIED** | 197 tensors / 0 CPU-GPU mismatches (the ported dequant is bit-consistent) |

---

## 4. Implementation provenance matrix

| ENR component (file) | Reference (llama.cpp) | Provenance | Algorithm / layout / strategy | Reuse evidence |
|---|---|---|---|---|
| `GgufQuant.dequantizeQ4_K` (enr-core `GgufQuant.java`) | `dequantize_row_q4_K` (ggml-quants.c) | **DIRECT_PORT** | `d1*(q&0xF)-m1`, `d2*(q>>4)-m2`; `d`/`dmin` fp16; `get_scale_min_k4` | Identical formula, block layout and naming (`scaleMinK4`) |
| `GgufQuant.dequantizeQ6_K`, Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q2_K/Q3_K/Q5_K | `dequantize_row_q6_K` etc. | **DIRECT_PORT** | identical block decode | header "faithful port … ggml-quants.c" confirmed |
| `scale_min_k4` (prefill_kernels.cu) / `GgufQuant.scaleMinK4` | `get_scale_min_k4` (ggml-quants.c:880) | **DIRECT_PORT** | 6-bit scale/min packing `(q[j]&63)`, `(q[j+4]&0xF)|((q[j-4]>>6)<<4)` | bit-for-bit identical |
| `f16_to_f32` (hybrid_kernels.cu, prefill_kernels.cu) | `ggml_compute_fp16_to_fp32` (ggml-impl.h:384) | **INDEPENDENT** | ENR: branchy if/else + denormal while-loop; llama.cpp: branchless magic-mask | different algorithm; ENR version less efficient |
| `gemv_q4_k_warp` + `dot_q4k_row_partial` (prefill_kernels.cu) | `vec_dot_q4_K_q8_1` (vecdotq.cuh) | **REFERENCE_INSPIRED** | layout/scale ported; math = float-FMA (ENR) vs DP4A (llama.cpp) | same 144-byte block; different dot product |
| `gemv_q6_k_warp` + `dot_q6k_row_partial` | `vec_dot_q6_K_q8_1` (vecdotq.cuh) | **REFERENCE_INSPIRED** | same 210-byte block; float-FMA vs DP4A | layout ported, math independent |
| `gemv_q8_0_split_exact` + `repack_q8_0_split` (+batch/dequant variants) | *(none for GEMV)* | **INDEPENDENT** | byte-exact split of 34-byte block → `[int8 data \| fp16 scales]`; llama.cpp uses 34-byte + DP4A (MMVQ), no split | no llama.cpp GEMV equivalent; concept related to `mmq.cuh` separated-scale format |
| `attention_prefill` (prefill_kernels.cu) | `fattn*.cuh` (flash attention) | **INDEPENDENT** | ENR custom tiled causal attention (~0.9 TFLOP/s) vs llama.cpp flash attention | not ported; this is the prefill gap |
| `attention_decode_warps` / `hybrid_attention` | llama.cpp decode attention | **INDEPENDENT** | custom warp reduction | not ported |
| `rmsnorm`, `silu_mul`, `rope_llama_batch`, `kv_append_batch`, `gate_up_silu_q4_k`, `qkv_rope_fused` | `norm.cu`, `softmax.cu`, `rope.cuh`, … | **INDEPENDENT** | ENR-specific fusions | no direct correspondence |
| `GgufReader.java` (GGUF v2/v3 parser) | `gguf.cpp` (format definition) | **REFERENCE_INSPIRED** | Java reimplementation of the GGUF format; "empirically verified against llama.cpp execution" | format ported, parser written fresh |
| Java runtime (adapters, memory, scheduling, session) | — | **INDEPENDENT** | no llama.cpp equivalent | — |
| MIMO/Qwen4/DeepSeek kernels | (partial MLA in llama.cpp) | **INDEPENDENT / NO_EQUIVALENT** | ENR-specific hybrid/MLA | — |

---

## 5. Execution-path comparison (decode + prefill)

| Stage | ENR | llama.cpp | Notes |
|---|---|---|---|
| Load / GGUF | Java `GgufReader` + `GgufQuant` | `gguf.cpp` + `ggml` backend | ENR parser is REFERENCE_INSPIRED; dequant is a direct port |
| Weight residency | lazy per-weight upload, LRU cache, shared context (now persistent) | graph buffers + memory pools | ENR independently equivalent |
| Decode GEMV | `gemv_q4_k_warp` (float-FMA) | `mul_mat_vec_q` (MMVQ, DP4A) | ENR ≈483 GB/s vs ≈522 GB/s |
| Prefill GEMM | `dequant_q4_k_to_f16` + `gemm_f16_mma` | MMQ (tensor-core, separated scales) | ENR dequant→FP16 MMA is a reasonable but independently-built path |
| Prefill attention | `attention_prefill` (custom tiled) | `fattn` (flash attention) | **largest gap** — ENR ~0.9 TFLOP/s |
| Decode attention | `attention_decode_warps` | flash-decode | ENR custom |
| KV cache | per-session device buffers, `grow()` re-alloc | paged/blocked | ENR simpler (no paging) |
| Sync | single default stream, sync once per token | multi-stream + events + graphs | ENR simpler |

---

## 6. Quantization and CUDA kernel comparison

- **Q4_K / Q6_K / Q8_0 block layouts** are identical to llama.cpp (they *are* the GGUF format), so ENR's byte layouts are correct by definition.
- **Dequantization** is a faithful DIRECT_PORT (numerically equivalent — this is why the 197-tensor CPU/GPU check shows 0 mismatches).
- **GEMV dot product** differs: ENR float-FMA vs llama.cpp DP4A. Measured DP4A in ENR is +5–6% decode and *lossy* (int8 activation); because the Q4_K GEMV is memory-bound (≈483 GB/s, 67% of the copy ceiling), the compute difference is minor — this is **not** the primary gap.
- **Q8_0 split layout**: ENR's byte-exact repack (34-byte → separate `int8 data` + `fp16 scales`) has **no llama.cpp decode-GEMV equivalent** (llama.cpp reads the 34-byte block via `get_int_b2` + DP4A). The *concept* (separate scales from data) exists in llama.cpp's MMQ tensor-core format (`mmq.cuh`: "block_q8_1_mmq has 128 8-bit ints + 4 32-bit scales"), so the principle is not novel, but the specific GEMV split is ENR-original. **The same principle could have been (and still can be) applied to Q4_K/Q6_K** rather than re-deriving it — llama.cpp's MMQ already demonstrates separated-scale packing for those formats.

---

## 7. GEMV / GEMM comparison and the root-cause of the gap

- **Decode (≈73%):** ENR Q4_K GEMV float-FMA ≈483 GB/s vs llama.cpp DP4A ≈522 GB/s. Both are memory-bound on the already-16-byte-aligned 144/210-byte blocks. The gap is modest (~8% kernel-level) and is compounded by the 11.7% host-launch overhead and the Q6_K vocab projection. DP4A was measured (+5–6%) but is lossy, so it does **not** close the gap — the fix is bandwidth/layout, not the dot-product instruction.
- **Prefill (≈13–31%):** the dominant cost is `attention_prefill` (58%, ~0.9 TFLOP/s) — a custom tiled O(seq²) attention that underutilizes tensor cores — plus `gemm_f16_mma` (36%). llama.cpp's flash attention (`fattn.cuh`) is the missing implementation. **This is the clearest case of independent reinvention where porting would directly close the gap.**

---

## 8. Attention and KV cache

- **Attention:** ENR has three separately-written kernels (`attention_prefill`, `attention_decode_warps`, `hybrid_attention`); none is ported from llama.cpp's `fattn*` family. GQA (24/8 heads) is handled, RoPE theta=500000 is read from metadata (correct), but the prefill attention is the measured bottleneck.
- **KV cache:** ENR uses per-session contiguous device buffers with `grow()` re-allocation (copy-on-grow). llama.cpp uses paged/blocked allocation. ENR's simpler design is functionally correct but less memory-fragmentation-resistant for long contexts; it is an INDEPENDENT implementation.

---

## 9. Memory management and lifecycle

- **Persistent shared CUDA context:** now implemented (`CudaBackend.acquireSharedContext` / `destroySharedContext`); verified by 100 LOAD/UNLOAD cycles (0 failures, weights freed, context identity stable). This is ENR-specific (no llama.cpp port) and satisfies the lifecycle requirement.
- **Weight caches, scratch pool, resident buffers:** ENR-original (size-classed pool + LRU weight cache). No llama.cpp memory-pool port.
- **Residual ~4–6 MiB/cycle** after unload is attributed to the CUDA driver's compiled-module (PTX→SASS) cache, not a model-weight leak.

---

## 10. Scheduling and concurrency

- ENR uses a per-model `gpuLock` (serializes all device work for a model) and a single default CUDA stream. llama.cpp uses multi-stream scheduling + CUDA graphs + continuous batching. ENR's serialization is a **functional simplification**, not a port; it is the reason concurrency does not scale (measured ~2× at 2 sessions, ~4× at 4 — serialized). This is an avoidable difference, but removing the lock requires correct stream/ownership work.

---

## 11. Independent verification of previous performance claims

| Claim | Status |
|---|---|
| Llama 3.2 3B Q4_K_M native inference works | **Reproduced** (fused, correct output) |
| Decode ≈73% of Ollama | **Reproduced** (209/199/193/179 vs 273 tok/s) |
| Prefill 2462–4900 tok/s | **Reproduced** (128/512/1024/4096/8192) |
| 197 tensors / 0 CPU-GPU mismatches | **Reproduced** (`RealQuantizedCudaTest`) |
| 20 (and 100) LOAD/UNLOAD without leak | **Reproduced** (weights freed; ~4–6 MiB/cycle driver-cache residual) |
| Q8_0 split-layout improvement | **Reproduced** (557→735 GB/s GEMV, bit-exact) |
| Q4_K/Q6_K kernel profiling | **Reproduced** (gate_up_silu_q4_k 210.8 ms, attention_prefill 769.5 ms, gemm_f16_mma 482 ms) |
| Full Maven reactor green | **Reproduced** (338 tests, 0 failures, 47 skipped) |
| Adapter isolation (Llama3/Qwen2/Qwen3) | **Reproduced** (AdapterIsolationTest passes) |

**Benchmark comparability caveats found:** (a) the Ollama prefill reference used a repeated-token prompt that BPE-merges to far fewer tokens, so the "prompt tokens" columns are not apples-to-apples — the prefill ratio (13–31%) is therefore approximate and should be re-measured with a non-repeating prompt; (b) prior reports used a single-run decode number (273 tok/s) rather than a median of ≥5 repetitions.

---

## 12. Adapter isolation audit

- `ArchitectureRegistry.withBuiltins()` registers: `Llama3Adapter` (llama), `Qwen2Adapter` (qwen2), `Qwen3Adapter` (qwen3), `LlamaLayoutAdapter` (mistral/stablelm/yi/internlm2), `Qwen35Adapter`, `Qwen4ExpAdapter`, `DeepSeekAdapter`. Each `recognizes()` a disjoint family set (verified by `AdapterIsolationTest`). The shared topology description is one `static` method (`LlamaLayoutAdapter.describeStandardLlamaLayout`), so Llama/Qwen2/Qwen3 differ only in identity — genuine isolation, not deep inheritance. Executor selection is single-point (`ArchitectureExecutors.create`). No hidden cross-adapter dependencies were found.

---

## 13. License and reuse assessment

- **llama.cpp:** MIT (ggml authors). Direct porting, adaptation, and reimplementation are all permitted with retention of the copyright notice. ENR's `GgufQuant.java` is a direct port; the header acknowledges llama.cpp but **does not reproduce the MIT copyright line** — for strict compliance the `GgufQuant.java` header should add the "Copyright (c) 2023-2026 The ggml authors" notice (it is MIT, so this is the only obligation).
- **llama2.c:** MIT (karpathy). Not ported (used as a numerical reference only); no obligation triggered.
- No verbatim llama.cpp CUDA code is present in ENR's `.cu` files (the kernels are separate float-FMA implementations); the ported material is the *algorithmic dequantization*, which is MIT and portable.

---

## 14. Identified unnecessary reinvention

1. **Prefill attention** (`attention_prefill`) — a custom tiled O(seq²) kernel at ~0.9 TFLOP/s where llama.cpp's flash attention (`fattn.cuh`, MIT) exists. **This is the single highest-impact reinvention** and the direct cause of the 13–31% prefill deficit. The reference was available locally and was not ported.
2. **Q4_K/Q6_K decode GEMV** — re-derived as float-FMA; llama.cpp's DP4A version was measured to be only +5–6% (lossy), so this reinvention is *defensible* (near-equal), but the separated-scale layout principle was re-derived independently when llama.cpp's `mmq.cuh` already demonstrates it.
3. **f16_to_f32** — a branchy denormal-loop conversion where llama.cpp's branchless `ggml_compute_fp16_to_fp32` is faster; trivial to replace, marginal impact.
4. **KV-cache `grow()` re-allocation** — ENR's copy-on-grow vs llama.cpp's paged cache; functionally fine, but a re-derived solution.

---

## 15. Prioritized porting recommendations

| Priority | ENR component | Reference (llama.cpp) | Weakness | Action | Expected impact | Risk |
|---|---|---|---|---|---|---|
| 1 | `attention_prefill` | `fattn.cuh` (flash attention) | 58% of prefill at ~0.9 TFLOP/s | ADAPT EXISTING IMPLEMENTATION (port flash-attention tiling for GQA) | closes most of the prefill gap (13–31% → much higher) | medium (numerics: softmax order) |
| 2 | Q4_K/Q6_K GEMV layout | `mmq.cuh` separated-scale packing | 483 GB/s (67% ceiling) | ADAPT (separated-scale repack for 4/6-bit, like the Q8_0 split) | decode ≈73% → higher | medium (memory + bit-exactness) |
| 3 | Decode host-launch overhead | llama.cpp CUDA graphs | 11.7% host time | ADAPT (CUDA graphs for the stable decode loop) | ~10% decode | low-medium |
| 4 | `f16_to_f32` | `ggml_compute_fp16_to_fp32` (ggml-impl.h:384) | branchy denormal loop | DIRECT PORT (branchless) | marginal kernel speedup | negligible |
| 5 | KV cache | llama.cpp paged KV | copy-on-grow fragmentation | RESEARCH REQUIRED (measure before adopting) | long-context memory | medium |
| 6 | Per-model `gpuLock` | llama.cpp multi-stream | serialized concurrency | RESEARCH REQUIRED (stream ownership first) | aggregate throughput | high |

---

## 16. Exact source references

- llama.cpp `ggml/src/ggml-quants.c`: `get_scale_min_k4` (line 880), `dequantize_row_q4_K` (~line 1540), `dequantize_row_q6_K` (~line 1690).
- llama.cpp `ggml/src/ggml-impl.h`: `ggml_compute_fp16_to_fp32` (line 384).
- llama.cpp `ggml/src/ggml-cuda/vecdotq.cuh`: `vec_dot_q4_K_q8_1`, `vec_dot_q6_K_q8_1`, `vec_dot_q8_0_q8_1`, `get_int_b2/b4`.
- llama.cpp `ggml/src/ggml-cuda/mmq.cuh` / `mmq-vec-dot.cuh`: MMQ separated-scale tensor-core format.
- llama.cpp `ggml/src/ggml-cuda/fattn.cuh`, `fattn-tile.cuh`, `fattn-mma-f16.cuh`: flash attention.
- ENR `enr-core/.../gguf/GgufQuant.java`: dequantization (direct port).
- ENR `enr-compute-cuda/src/main/cuda/prefill_kernels.cu`: `scale_min_k4` (line 37), `dot_q4k_row_partial` (82), `dot_q6k_row_partial` (120), `gemv_q4_k_warp` (166), `gemv_q6_k_warp` (180), `gemv_q4_k_batch` (200), `gemv_q8_0_split_exact`, `repack_q8_0_split`, `attention_prefill` (457), `gemm_f16_mma`.
- ENR `enr-compute-cuda/src/main/cuda/hybrid_kernels.cu`: `f16_to_f32` (7), `delta_rule_batch`, `qkv_gather`, `rmsnorm_gated_silu`, `hybrid_attention`.
- ENR `enr-compute-cuda/.../CudaBackend.java`: `acquireSharedContext`, `destroySharedContext`, `close()`, `uploadQuantized`, `repackQ8_0`.
- llama2.c `run.c` (fetched from web; not local): `matmul`, `rmsnorm`, `softmax`, `forward`, KV-cache arrays, RoPE, sampling.

---

## 17. Evidence gaps and unresolved questions

1. **Exact provenance of the fused kernels** (`qkv_rope_fused`, `gate_up_silu_q4_k`, `gemv_q4_k_add`): no direct llama.cpp counterpart; whether they were "inspired" by any reference is unverifiable (no commit messages — the ENR git history is single-letter commits `x`, `C`, `k`, …).
2. **Whether llama.cpp's `fattn`/`mmq` were examined before ENR wrote `attention_prefill`/the Q8_0 split:** not determinable from the repository (no design notes); the prior reports claim study but the code does not demonstrate a port.
3. **Prefill ratio precision:** the Ollama prefill reference used a token-merging prompt; an apples-to-apples re-measure (non-repeating prompt, ≥5 reps) is required before quoting exact ratios.
4. **Which llama.cpp version the dequantization was ported from:** the formula is stable across versions, but the exact source revision is not recorded.

---

## 18. Final conclusion

ENR's engineering is a **hybrid**: the quantization/dequantization layer is a genuine, faithful **direct port** of llama.cpp (the original "study and reuse" requirement was correctly followed there), but the **CUDA execution layer was largely independently invented** — float-FMA GEMV instead of DP4A, a custom attention instead of flash attention, and a re-derived separated-scale repack. This independence is not categorically wrong (some of it is defensible — the float-FMA GEMV is near-equal to DP4A, and the Q8_0 split is a genuine improvement), but it directly explains the measured performance gap: the prefill deficit is the cost of not porting llama.cpp's flash attention, and the remaining decode gap is the cost of the re-derived Q4_K/Q6_K layout.

The highest-value, lowest-risk correction is to **port llama.cpp's flash-attention tiling for prefill** (MIT, locally available), followed by applying the already-proven separated-scale principle to Q4_K/Q6_K.
