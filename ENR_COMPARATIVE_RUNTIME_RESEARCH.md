# ENR — Comparative External Runtime Research and Optimization

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126` · **Branch:** `master` @ `c7904bc` (no Git mutations)

**References inspected (source, not documentation):**
- `llama2.c` (karpathy) — `run.c` (fetched from `master`).
- `llama.cpp` (ggml-org) — `ggml/src/ggml-cuda/vecdotq.cuh`, `ggml/src/ggml-cuda/mmvq.cuh` (fetched from `master`).

Internet access was available; both files were retrieved and analysed directly.

---

## 1. ENR architecture and implementation findings (established from source)

ENR is a Java 25, Eclipse/OSGi-direction, single shared inference runtime with:
- **One shared CUDA backend** (`ai.enr.compute.cuda.CudaBackend`) owning context, memory pool (size-classed scratch pool + LRU quantized-weight cache + weak-keyed float cache + resident per-session state buffers), kernel dispatch, and a single default stream.
- **Architecture adapters** (`ArchitectureRegistry` → `ArchitectureAdapter` with cohesive capability interfaces); `HybridTransformer` (Qwen35/MiMo) and `GpuTransformer` (Llama) are executors that compose shared primitives.
- **Quantized execution:** Q8_0 (default exact), Q4_K/Q6_K; GGUF parsing, lazy weight materialization, per-weight device upload with caching.
- **GPU-resident decode** for MIMO via fused `deltaBlockQ8Decode` (norm+mixer+residual+norm+MLP+residual in one device sequence), plus `denseMlpQ8`, `deltaNetQ8Decode`.

The current MIMO decode path (before this phase) was: `gemv_q8_0_warp` (34-byte Q8_0 layout, one warp per output row) accounting for ~66% of decode time.

---

## 2. llama2.c source-level analysis

`run.c` is a **pure-C, CPU-only, FP32 reference implementation**. Key facts (verified from source):

| Area | llama2.c implementation |
|---|---|
| `matmul` | `W(d,n) @ x(n) -> xout(d)`, FP32 row-major, `#pragma omp parallel for` over the `d` output rows. Single-threaded per row. |
| Weight loading | `mmap` the checkpoint file (zero-copy), `memory_map_weights` offsets pointers into the mapping; tied embeddings via `wcls = shared_weights ? token_embedding_table : ptr`. |
| KV cache | `(n_layers, seq_len, kv_dim)` contiguous `float` arrays, statically allocated to `seq_len` at build time (no paging/growth). |
| RoPE | `freq = 1/powf(10000, head_dim/head_size)`; complex rotate of q and k. |
| Norm/activations | RMSNorm (`ss/size + 1e-5`), softmax (max-subtracted), SwiGLU (`silu(w1x)*w3x`). |
| Tokenizer | BPE sentencepiece + byte-fallback, `vocab_scores` merge loop. |
| Sampling | argmax / multinomial / top-p (xorshift64* RNG). |
| Concurrency | None (single request); OpenMP only over heads and matmul rows. |
| GPU | None. Quantization: none (FP32 only). |

**Value to ENR:** llama2.c is a *numerical/algorithmic* oracle (FP32 accumulation order, RoPE, RMSNorm, SwiGLU, tied embeddings), not a performance reference. ENR already matches its numerics (the exact `Q8_NATIVE` path is FP32-accumulating and matches CPU/llama.cpp oracles token-for-token).

---

## 3. llama.cpp source-level analysis

`vecdotq.cuh` + `mmvq.cuh` (verified from source):

- **Q8_0 GEMV (`vec_dot_q8_0_q8_1`, MMVQ path):** weights read via `get_int_b2` (two 2-byte-aligned `uint16` loads packed into an `int`, because the Q8_0 `qs` sits at a 2-byte-aligned offset), dot product via **`ggml_cuda_dp4a`** against a **Q8_1 int8-quantized activation** (per-32-block scale), `VDR_Q8_0_Q8_1_MMVQ = 2` (each thread processes 2 blocks). Activation read via `get_int_b4` (4-byte-aligned `uint32`).
- **Q8_0 layout:** `block_q8_0 = { half d; int8_t qs[32]; }` → **34 bytes, identical to ENR's GGUF layout**. llama.cpp does **not** repack Q8_0 for CUDA.
- **`mmvq.cuh`:** `MMVQ_MAX_BATCH_SIZE = 8` — decode/small-batch uses the vectorized GEMV; larger batches use GEMM (tensor-core) kernels.
- The broader runtime (not re-analysed here) uses a graph-based scheduler, CUDA memory pools, multi-stream/multi-model, paged KV cache — production infrastructure well beyond llama2.c.

**Key measured conclusion:** llama.cpp's Q8_0 decode GEMV uses the *same 34-byte misaligned layout* as ENR, but with DP4A + `get_int_b2`. ENR already implemented and measured a DP4A path (`gemv_q8_0_dp4a`): **neutral-to-worse on real tensors** (the GEMV is memory-bandwidth/access bound, not compute bound), and **lossy** (CUDA-vs-CPU 0.0156). Therefore llama.cpp's DP4A approach is not the source of ENR's decode gap.

---

## 4. Comparative architecture and algorithm matrix

| Area | llama2.c | llama.cpp | ENR (before this phase) | Recommended ENR approach |
|---|---|---|---|---|
| Runtime scope | single CPU process | graph scheduler, multi-model, pools | single shared runtime + adapters | keep ENR (already equivalent) |
| Weight loading | mmap (zero-copy) | ggml backend + conversion | lazy GGUF + per-weight upload cache | keep (lazy upload already avoids full materialization) |
| Quantization | none (FP32) | Q4/Q8/K/IQ, DP4A | Q8_0 exact + Q4_K/Q6_K (+gated DP4A) | keep exact default; **repack Q8_0 aligned** |
| Q8_0 GEMV | n/a | DP4A + `get_int_b2`, 34-byte layout | `gemv_q8_0_warp`, float FMA, 34-byte layout | **aligned split layout (implemented)** |
| Decode GEMV bandwidth (RTX 5070 Ti) | n/a | ≈660 GB/s (est.) | 557 GB/s | **735 GB/s (split_exact, bit-exact)** |
| KV cache | static per-layer | paged/blocked, multi-stream | per-layer contiguous, per-session | keep layout; **INVESTIGATE** paging for long ctx |
| Recurrent state (MiMo) | n/a | n/a | per-session resident device buffers | keep (ENR-only) |
| Concurrency | none | multi-stream, multi-request | per-model serialization lock | **INVESTIGATE** safe stream parallelism |
| Numerical reference | FP32 oracle | int8 DP4A (lossy) | FP32-accumulating exact | keep (llama2.c-style exact) |
| Sampling | CPU argmax/top-p | CPU/GPU | CPU | keep |

---

## 5. Identified ENR inefficiencies and root causes (measured, not speculated)

1. **Q8_0 GEMV misalignment (the dominant decode cost).** `gemv_q8_0_warp` reads the 34-byte block layout (32 i8 + 2-byte f16 scale), so weight reads are 2-byte-aligned, the interleaved scale breaks contiguity, and each lane reads only 4 bytes. Measured: **557 GB/s** on a 4096×12288 matrix vs a **671–723 GB/s** device-to-device copy ceiling. A uint16-packed variant on the *same* layout measured **556 GB/s** → the alignment/contiguity, not the load width, is the bottleneck.
2. **Host↔device round-trips** (41.1% "other" at baseline) — resolved in the prior fusion phase (→ 16.9%).
3. **Residual stream still host-resident** — 24 D2H/H2D + `syncDevice` per token across delta blocks (remaining).
4. **Full-attention layers unfused** — 8 layers × ~7–8 round-trips each (remaining).
5. **Concurrency serialized** by the per-model execution lock (correctness-compatible, but limits throughput) (remaining).

---

## 6. ADOPT / ADAPT / REJECT / INVESTIGATE decisions

| Decision | Item | Rationale (evidence) |
|---|---|---|
| **ADOPT** | Aligned split-layout Q8_0 repack + `gemv_q8_0_split_exact` | Measured 557→735 GB/s (+32%), **0 ULP bit-exact** (identical accumulation order), memory-neutral (same total bytes). Implemented. |
| **REJECT** | llama.cpp DP4A (`gemv_q8_0_dp4a`) | Measured neutral-to-worse on real tensors; lossy (0.0156); strictly dominated by the bit-exact split path. Dispatch removed. |
| **REJECT** | llama2.c OpenMP FP32 GEMV / CPU-only runtime | CPU-only, no GPU; ENR's CUDA path is the target. |
| **ADAPT** | llama2.c numerical reference (RoPE/RMSNorm/SwiGLU/FP32 matmul order) | Already the ENR exact-path reference; preserved bit-exactly. |
| **INVESTIGATE** | 8-byte-granularity split GEMV (`gemv_q8_0_split`) | Reaches 924 GB/s but changes accumulation order (max 2560 ULP over 12288 outputs). Kept compiled; not dispatched. Requires an explicit error budget if ever adopted. |
| **INVESTIGATE** | llama.cpp paged KV cache + multi-stream scheduling | Would help long-context and concurrency; needs ownership/stream-dependency proof first. |
| **REJECT** | llama2.c `mmap` weight loading | ENR's lazy GGUF upload already avoids full materialization and supports quantization slices. |
| **ADAPT** | llama.cpp small-batch GEMV / large-batch GEMM split | ENR already does this (`gemv_q8_0_split_exact` for seq==1; `dequant_q8_0_split_to_f16` + `gemm_f16_mma` for seq≥32). |

---

## 7. Implemented improvements and exact modified files

### Production code
- `enr-compute-cuda/src/main/cuda/prefill_kernels.cu` — added kernels:
  - `repack_q8_0_split` — repacks 34-byte Q8_0 blocks → `[int8 data | fp16 scales]` (same total bytes).
  - `gemv_q8_0_split_exact` — decode GEMV, 32-byte-aligned uint32 loads, **identical accumulation order to `gemv_q8_0_warp`** (bit-exact).
  - `gemv_q8_0_batch_exact_split` — prefill seq∈[2,31] exact batch, same lane mapping (bit-exact).
  - `dequant_q8_0_split_to_f16` — prefill seq≥32 dequant for FP16 MMA (bit-identical fp16 output).
  - (benchmark-only, not dispatched) `gemv_q8_0_warp_b2`, `gemv_q8_0_split` (8-byte).
- `enr-compute-cuda/src/main/resources/ai/enr/compute/cuda/enr_prefill_kernels.ptx` — regenerated (sm_120).
- `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java`:
  - New kernel fields/loads/names (`fnRepackQ8_0`, `fnGemvQ8_0SplitExact`, `fnGemvQ8_0BatchExactSplit`, `fnDequantQ8_0SplitF16`).
  - `repackQ8_0(rawPtr, rawSize, rows, cols)` — device repack + `syncDevice` + free raw, cache the same-sized split buffer.
  - `gemvQ8_0Split(x, w, y, in, out)` — launches the split GEMV with the scale at `w + out*in`.
  - `uploadQuantized` — repacks Q8_0 on first upload (memory-neutral; raw freed after sync).
  - `matmulQuantized`, `denseMlpQ8`, `deltaNetQ8Decode`, `deltaBlockQ8Decode` — all Q8_0 GEMV/dequant call sites switched to the split kernels.
  - Removed the Q8_0 DP4A dispatch (superseded).

### Documentation / benchmark artifacts
- `ENR_MIMO_EXECUTION_BENCHMARK.json`, `.csv` — new `repacked_q8_split` config + notes.
- `ENR_FINAL_PERFORMANCE_PARITY_REPORT.md` — decode figures, milestone, and boundaries updated.
- `ENR_COMPARATIVE_RUNTIME_RESEARCH.md` — this report.

---

## 8. Build and test results

- `mvn -o -pl enr-compute-cuda -am install -DskipTests` → **BUILD SUCCESS** (Java 25).
- `mvn -o test` (full reactor) → **BUILD SUCCESS**; enr-tests **337 tests, 0 failures, 0 errors, 47 skipped**; other modules 16/19/20/42/11 tests, 0 failures.
- MIMO gated tests (`MiMoCudaPathTest`, `MiMoCudaOracleTest`, `MiMoHybridOracleTest`, `MiMoMultiPromptOracleTest`) → **all pass**.

---

## 9. Numerical correctness results

| Check | Result |
|---|---|
| Fused vs non-fused bitwise (248320 logits, 64 steps) | **0 bit mismatches, 0 ULP (BIT_EXACT)** |
| `gemv_q8_0_split_exact` vs `gemv_q8_0_warp` (microbenchmark) | **0 mismatches, 0 ULP** |
| `gemv_q8_0_split` (8-byte, non-adopted) vs `warp` | 161/12288 mismatches, max 2560 ULP |
| MIMO CUDA-vs-CPU max logit diff | **2.193450927734375E-5 (unchanged)** |
| MIMO decode-vs-fresh-prefill max diff | **3.0279159545898438E-5 (unchanged)** |
| Greedy token oracle | **5/5 (unchanged)** |

The aligned split repack preserves the exact numerical references **bit-for-bit** because the accumulation order and per-block dot products are identical to the previous exact path.

---

## 10. Before/after performance measurements (clean GPU, 0% util verified)

Decode (production, no profiler), tok/s:

| steps | device-gate (before) | repacked-Q8-split (after) | Δ |
|---|---|---|---|
| 32 | 35.32 | **43.24** | +22.4% |
| 128 | 34.97 | **41.90** | +19.8% |
| 512 | 33.35 | **39.83** | +19.4% |
| 1024 | 30.85 | **37.27** | +20.8% |

GEMV microbenchmark (4096×12288 ffn-gate shape): **557 → 735 GB/s (+32%)**; copy ceiling 671–723 GB/s.

Profile attribution (64 steps): `gemv_q8_0_split_exact` 989.66 ms (was 1300.40 ms for `gemv_q8_0_warp`), kernel 73.4%, other 18.9%, profiled 39.66 tok/s.

Prefill (512–4096): ≈151–163 tok/s — **unchanged** (decode-only GEMV change; prefill uses dequant+MMA).

**Cumulative MIMO decode improvement over the whole optimization phase: 22.37 → 41.9 tok/s (+87%)**, reaching **~50% of Ollama decode** (Ollama ≈84–86 tok/s on the same model/hardware).

---

## 11. GPU memory LOAD/UNLOAD verification

- **Peak VRAM during inference:** 8151 MB (repacked) vs 8155 MB (raw baseline) → the repack is **memory-neutral** (34 bytes → 32 data + 2 scale = same total per block; raw freed after `syncDevice`).
- **Unload:** `CudaBackend.close()` clears `quantWeightCache`/`deviceCache`/resident buffers, flushes the scratch pool, and destroys the CUDA context (`cuCtxDestroy` releases all model-owned device memory). GPU returns to the pre-load 1259 MiB baseline after every run (verified with `nvidia-smi`).
- The repack is bounded: the largest weight (`output.weight`, ~1.08 GB raw) briefly needs raw+split (~2.16 GB) during repack, well within the 16 GB budget; repacking is per-weight and lazy.

---

## 12. Remaining limitations and unresolved defects

1. **MIMO decode ~50% of Ollama** — the 50% intermediate milestone is met; ≥90% still unmet. Remaining cost is the residual-stream round-trips (18.9% "other") and the GEMV at 735 GB/s (vs 924 GB/s achievable only with a non-bit-exact accumulation order).
2. **Prefill gap** — prefill is unchanged (~150 tok/s; Ollama prefill gap remains from the prior phase).
3. **Concurrency serialized** — per-model lock; no per-session CUDA streams yet.
4. **DeepSeek MLA real-model defect** — CUDA 201 / CPU garbage (unresolved, from prior phase).
5. **Cold concurrent CUDA 201/709** — unresolved.
6. **Qwen4** — partial verification only.

---

## 13. Exact next technical recommendations

1. **Device-resident residual stream** across consecutive delta blocks (remove the 24 per-token D2H/H2D + `syncDevice`; handle the prior `deltaNetQ8` corruption root cause carefully). Estimated → ~45 tok/s.
2. **Full-attention layer fusion** (8 layers) — requires a double-precision per-head RMSNorm device kernel for bit-exactness.
3. **8-byte-granularity GEMV with an explicit error budget** — `gemv_q8_0_split` reaches 924 GB/s but is non-bit-exact (max 2560 ULP); only adopt if the accumulated end-to-end logit drift stays within a defined, independently-verified budget.
4. **Prefill optimization** — larger MMA tiles / chunked attention; prefill is currently unchanged and remains a gap vs Ollama.
5. **Concurrency** — establish per-session CUDA stream ownership and narrow the per-model lock where provably safe.
6. **Paged/blocked KV cache** (ADAPT from llama.cpp) for long-context memory efficiency, keeping the shared runtime owning allocation and adapters owning layout.

---

## Evidence classification

- **Verified facts / measured results:** all bandwidth, tok/s, ULP, and numerical-reference figures above (measured this phase on RTX 5070 Ti, clean GPU).
- **Source-code observations:** llama2.c `run.c`, llama.cpp `vecdotq.cuh`/`mmvq.cuh`, ENR `CudaBackend`/`HybridTransformer`/kernels (read directly).
- **Estimates:** "Ollama ≈660 GB/s effective Q8 bandwidth" and "Ollama ≈84–86 tok/s decode" are prior-phase measurements, not re-measured this phase.
- **Hypotheses (unverified):** that paged KV cache or multi-stream scheduling would close the concurrency/long-context gaps (no implementation yet).
- **Unresolved:** DeepSeek MLA, cold concurrency CUDA errors, Qwen4 full suite.
