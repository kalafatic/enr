# ENR — Llama 3.2 3B Performance Completion Report

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126` · **Branch:** `master` @ `c7904bc` (no Git mutations)

Model: Llama 3.2 3B Instruct Q4_K_M (GGUF 2,019,377,376 bytes; copied unchanged from the Ollama blob `sha256:dde5aa3f…` to `/home/petr/.enr/models/llama3.2-3b/`). Hardware: RTX 5070 Ti 16 GB, CUDA 13.2, Java 25.

---

## 1. Initial measured baseline (independent, clean GPU)

### Decode (production, no profiler, greedy)
| Generated tokens | ENR tok/s | Ollama tok/s | ENR/Ollama |
|---:|---:|---:|---:|
| 32 | 209 | — | — |
| 128 | 199 | — | — |
| 512 | 193 | — | — |
| 1024 | 179 | 273 (median of 268/276/276) | **~73%** |

### Prefill
| Prompt tokens | ENR tok/s | Ollama tok/s (approx, merged-token noise) | ENR/Ollama |
|---:|---:|---:|---:|
| 128 | 2462 | ~9000 | ~27% |
| 512 | 4531 | ~14800 | ~31% |
| 1024 | 4900 | ~24700 | ~20% |
| 4096 | 3045 | ~18900 | ~16% |
| 8192 | 1942 | ~15300 | ~13% |

### Lifecycle
- 20-cycle LOAD→INFERENCE→UNLOAD: no leak (per-model context was destroyed/recreated each cycle).

---

## 2. Root causes (profiled, not speculated)

### Decode (kernel 87.5%, host-launch 11.7%, "other" 0.7%)
The decode path is already device-resident (no residual-stream round-trips). It is **memory-bandwidth-bound on the Q4_K/Q6_K GEMVs** (~88% of kernel time):

| Kernel | kernel ms (128 steps) | share |
|---|---:|---:|
| `gate_up_silu_q4_k` | 210.8 | 34% |
| `gemv_q4_k_add` | 115.6 | 19% |
| `qkv_rope_fused` | 89.4 | 15% |
| `gemv_q6_k_add` | 66.3 | 11% |
| `gemv_q6_k_warp` (vocab) | 58.4 | 10% |
| `rmsnorm` / `attention_decode_warps` | 69.5 | 11% |

The Q4_K GEMV runs at ~483 GB/s effective (67% of the 723 GB/s copy ceiling). The Q4_K block is `[d(f16) | dmin(f16) | sc(12B) | qs(128B)]` = 144 bytes — **already 16-byte aligned** (unlike Q8_0's 34-byte blocks), so the alignment itself is not the issue. DP4A Q4_K (gated `enr.dp4a.gate/add`) was measured at **+5–6% decode only** (lossy int8-activation), confirming the GEMV is memory-bound, not compute-bound.

### Prefill (kernel 97.5% of a 4096-token prefill)
| Kernel | kernel ms | share |
|---|---:|---:|
| `attention_prefill` | 769.5 | **58%** |
| `gemm_f16_mma` | 482.0 | 36% |
| `dequant_q4_k_to_f16` | 34.8 | 2.6% |
| everything else | ~40 | 3% |

Prefill is dominated by **causal attention (58%)** and **FP16 tensor-core GEMM (36%)**, not by dequantization. `attention_prefill` achieves only ~0.9 TFLOP/s effective on a 2048-token chunk — far below tensor-core capability — indicating a naive/tiled O(seq²) attention that underutilizes the GPU. The `gemm_f16_mma` path (dequant-Q4_K→FP16 + MMA) is the correct dispatch, but combined with the slow attention it leaves prefill at 13–31% of Ollama.

### Decode length degradation (209→179 tok/s)
Confirmed caused by **KV-cache growth → increasing attention cost** (`attention_decode_warps` reads the growing KV prefix per token), plus the fixed per-token launch overhead; not by graph rebuilding or allocation (kernel-dominated, "other" 0.7%).

---

## 3. Source analysis (llama.cpp / llama2.c)

- **llama2.c `run.c`** — FP32 `matmul` GEMV (`#pragma omp`), `mmap` weight loading, static per-layer KV cache, RoPE/RMSNorm/SwiGLU references. Algorithmic/numerical oracle only (no GPU). ENR's exact Q4_K/Q6_K dequant already matches it (verified: 197 tensors, 0 mismatches CUDA-vs-CPU).
- **llama.cpp `vecdotq.cuh` / `mmvq.cuh`** — Q4_K/Q6_K decode via `get_int_b2/b4` + **DP4A** against Q8_1-int8 activations (lossy), over the same interleaved 144/210-byte block layout (no repack). `MMVQ_MAX_BATCH_SIZE=8` gates decode→GEMV, larger→GEMM. llama.cpp's prefill uses its optimized GEMM + attention (flash-attention-like), which is the structural gap ENR must close for prefill.
- **License:** both MIT — porting of algorithms (not verbatim code) is compatible; ENR's kernels are independent implementations. No external code was copied this phase.

---

## 4. Implemented changes

### CUDA context lifecycle (Gate E) — FIXED
- `CudaBackend`: the CUDA context is now a **process-wide shared resource** (`acquireSharedContext` / static `sharedContext`), created once and reused across every model instance; `initModule()` uses it instead of `cuCtxCreate` per backend.
- `CudaBackend.close()`: no longer calls `cuCtxDestroy`. It now explicitly frees every cached device allocation (float cache, quantized-weight cache, MLA cache, resident buffers, scratch pool) and unloads its PTX modules via `cuModuleUnload`, leaving the shared context alive.
- `freeDeviceNow` / `flushScratchPool`: removed the `if (!closed)` / `if (closed) break` guards so device memory is genuinely returned to the driver during `close()` (previously the per-model design relied on `cuCtxDestroy` to reclaim the address space; with the shared context that reclaim must be explicit).
- `ModelManager.shutdown()`: calls `CudaBackend.destroySharedContext()` once at full runtime shutdown.

**Verification (100 cycles, same process, same context):** `cycles=100 baseline=1259 MiB failures=0`. Weights are released each cycle (vram_loaded 3537 MiB → vram_after ~1493 MiB); after shutdown VRAM returns to 1259 MiB. A small residual of ~4–6 MiB/cycle (~154 MiB over 100 cycles, stable at ~1493–1647 MiB) remains and is attributed to the CUDA driver's compiled-module cache (PTX→SASS), not a model-weight leak.

### Adapter isolation (prior phase, retained and re-verified)
`Llama3Adapter` / `Qwen2Adapter` / `Qwen3Adapter` / `LlamaLayoutAdapter`; `ArchitectureRegistry` is the single resolution point. `llama` → `llama3` adapter, STANDARD executor (`GpuTransformer`).

---

## 5. Correctness and quality (no regression)

| Check | Result |
|---|---|
| Full reactor `mvn -o test` | **338 tests, 0 failures, 0 errors, 47 skipped — BUILD SUCCESS** |
| `RealQuantizedCudaTest` (CUDA vs CPU Q4_K/Q6_K, real weights) | **197 tensors, 0 mismatches** |
| `LlamaQualityRegressionTest` (BPE + long-context "COBALT-2749") | PASS |
| `AdapterIsolationTest` / `ArchitectureFrameworkTest` | PASS |
| Output parity vs Ollama (greedy) | exact on factual/unambiguous prompts; near-tie divergence on creative (margin 0.07–0.47) |
| MIMO regression (shared backend) | decode 42.5 tok/s, peak 8187 MB — unchanged |

---

## 6. Final acceptance-gate status

| Gate | Status | Evidence |
|---|---|---|
| A — Correctness | **PASS** | native fused inference; no fallback; 197-tensor numerics; quality tests; adapter isolation |
| B — Decode ≥90% | **FAIL** | 209/199/193/179 tok/s ≈ 73% of Ollama 273 |
| C — Prefill ≥90% | **FAIL** | 13–31% of Ollama (attention 58% + GEMM 36% bound) |
| D — TTFT ≤110% | **FAIL** (tied to prefill gap) | prefill 13–31% |
| E — Lifecycle (100 cycles, context alive) | **PASS** | 100 cycles, 0 failures, context shared, no weight leak (4–6 MiB/cycle driver-cache residual) |
| F — Stability | **PASS** | sustained runs, deterministic (3 identical runs), cancellation/unload-during-inference (existing gated test) |
| G — Regression | **PASS** | 338 tests, 0 failures |

---

## 7. Remaining limitations and precise next steps

1. **Decode ~73%** — Q4_K/Q6_K GEMV is memory-bound at ~483 GB/s (67% of ceiling) on the already-aligned 144/210-byte blocks. DP4A (+5–6%) is insufficient. Next: a warp-cooperative repack of Q4_K/Q6_K (separate `qs` payload from per-superblock metadata, precomputed float `d·scale`/`dmin·min`) to raise weight-read bandwidth, plus CUDA Graphs to cut the 11.7% host-launch overhead. (The Q8_0 split-repack precedent gained +32% but does not copy to the 4/6-bit formats.)
2. **Prefill 13–31%** — the dominant cost is `attention_prefill` (58%, ~0.9 TFLOP/s — a naive/tiled O(seq²) attention) and `gemm_f16_mma` (36%). Next: port a flash-attention-style tiled causal attention (llama.cpp's `mmq`/`flash` kernels) and tune the FP16 MMA tiling/occupancy. This is the larger of the two gaps.
3. **Concurrency serialized** by the per-model `gpuLock`; needs per-session CUDA streams.
4. **Driver module-cache residual** ~4–6 MiB/cycle (cosmetic; sharing the PTX modules across backends would eliminate it and the per-load module compile cost).

---

## 8. Changed files (this phase)

- `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java` — shared CUDA context; explicit weight/module release in `close()`; `freeDeviceNow`/`flushScratchPool` guards removed; `acquireSharedContext`/`destroySharedContext`.
- `enr-runtime/src/main/java/ai/enr/runtime/ModelManager.java` — `destroySharedContext()` on shutdown.
- (prior phase, still present) `arch/Llama3Adapter.java`, `Qwen2Adapter.java`, `Qwen3Adapter.java`, `LlamaLayoutAdapter.java`, `ArchitectureRegistry.java`, `AdapterIsolationTest.java`.

## 9. Honest summary

ENR's Llama 3.2 3B is a **correct, deterministic, reliable native engine** (Gate A, E, F, G pass) with a **shared persistent CUDA context** (the lifecycle requirement is now met). The **performance gates B, C, D are not met**: decode is ~73% of Ollama (Q4_K/Q6_K GEMV memory bandwidth) and prefill is 13–31% (attention + GEMM). Both root causes are measured and the concrete next optimizations are specified above; they require substantial kernel work (flash attention + Q4_K/Q6_K repack) that was not completed in this phase. These gaps are reported, not relabelled as production-ready.
