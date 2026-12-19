# ENR — Blackwell (sm_120) Multi-Warp Flash Attention Optimization Report

**Date:** 2026-12-18 · **Repository:** `/home/petr/git/enr-221126` · **Branch:** `master` @ `c7904bc` (no Git mutations)
**Hardware:** NVIDIA GeForce RTX 5070 Ti (sm_120), 70 SMs, 15,841 MB usable, 102,400 B max shared/SM, 65,536 regs/SM, 1,536 max threads/SM, SM clock attribute 2,482 MHz (max 3,090 MHz)
**Model:** `Llama-3.2-3B-Instruct-Q4_K_M.gguf` (24 query heads, 8 KV heads, head dim 128, 28 layers)
**Java:** OpenJDK 25
**Upstream reference:** `/home/petr/git/llama.cpp` @ `eb25b7263e1604b4382295563f5a924002d6f87c` (2026-08-25)

Result labels used throughout: **MEASURED**, **DERIVED**, **ESTIMATED**, **NOT VERIFIED**.

---

## 1. Executive summary

ENR's prefill attention was optimized with a genuine multi-warp FP16-MMA online-softmax Flash Attention kernel in the shared CUDA backend:

- **Algorithm:** query-row-parallel multi-warp blocks. All warps in a block cooperatively stage one K/V tile in shared memory; each warp owns 16 query rows and its own complete online-softmax state (row max, row sum, FP32 V accumulator). No cross-warp softmax reduction/combination is required.
- **Configurations implemented and measured:** 1 warp (existing baseline), 2, 4, 8 warps per block; key tiles 16, 32 and 64 (all with D=128, causal, GQA/MHA).
- **Selected default:** **8 warps/block (query tile = 128 rows), key tile = 32, D = 128**, via `-Denr.prefill.attention.warps` (default 8) and `-Denr.prefill.attention.ktile` (default 32).
- **Correctness:** selected 8-warp/K-32 kernel is **bit-identical** to the existing one-warp kernel (max abs error 0, relRMS 0 across all tested lengths 1–8192, partial tiles, GQA/MHA, `pos0 > 0`, small/large score scales, and full-model logits at 512/2048/4096). Greedy generated text is identical on all prompts.
- **Performance (MEASURED, full model):**

| Length | Old one-warp attention | Selected 8-warp/K-32 attention | Attention speedup | Old prefill wall | New prefill wall | New prefill tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0.968 ms | 0.548 ms | 1.77× | 21.405 ms | 21.045 ms | 6,082 |
| 512 | 6.764 ms | 2.212 ms | 3.06× | 51.895 ms | 47.308 ms | 10,823 |
| 1024 | 22.185 ms | 5.968 ms | 3.72× | 98.555 ms | 82.747 ms | 12,375 |
| 2048 | 88.473 ms | 19.642 ms | 4.50× | 234.839 ms | 166.790 ms | 12,279 |
| 4096 | 377.297 ms | **72.480 ms** | **5.21×** | 662.518 ms | **360.798 ms** | **11,353** |
| 8192 | 1,572.301 ms | **280.465 ms** | **5.61×** | 2,135.584 ms | **850.723 ms** | **9,629** |

- The 1.5× attention-kernel target at 4096 tokens is exceeded (**5.21×**), with a **1.84×** end-to-end prefill wall improvement at 4096 and **2.51×** at 8192.
- INT8-MMA MMQ remains the default and unchanged (GEMM kernel times at 4096: Q4_K 188.25 ms, Q6_K 47.37 ms, quantize 11.92 ms; previously 185.54/46.89/12.35 ms, within run-to-run noise).
- Full Maven reactor: **342 tests, 0 failures, 0 errors, 47 skipped — BUILD SUCCESS**; gated real-model suite: **24 tests, 0 failures/errors/skips**; MiMo real-model tests: **4 tests, 0 failures**.

**Final status: VERIFIED WITH LIMITATIONS** (see Section 14: no Nsight Compute hardware counters; Qwen4 real-model tests not run; lifecycle residual-VRAM harness `RESULT=FAIL` investigated and characterized but not eliminated/changed).

---

## 2. Initial bottleneck analysis

### 2.1 Current one-warp kernel (baseline) — MEASURED

Inspected `attention_prefill_mma` in `enr-compute-cuda/src/main/cuda/prefill_kernels.cu` (prior phase implementation):

| Property | Value | Label |
|---|---|---|
| Thread/block mapping | 1 warp (32 threads) per block; grid `(ceil(seq/16), heads)` | MEASURED (source) |
| Query tile | FA_Q = 16 rows | MEASURED (source) |
| Key tile | FA_K = 32 keys | MEASURED (source) |
| Warps per block | 1 | MEASURED (source) |
| Registers / spills | 128 regs/thread, 0 B local spill | MEASURED (`cuFuncGetAttribute`) |
| Shared memory | 24,576 B static per block (Q 4,352 B + K 8,704 B + V^T 10,240 B + P 1,280 B) | MEASURED (source/attribute) |
| Occupancy | **4 blocks/SM = 4 warps/SM** (128 threads/SM = 8.3% of 1,536); shared-memory-limited (4×24,576 = 98,304 B ≤ 102,400 B; 5 blocks impossible) | MEASURED (`cuOccupancyMaxActiveBlocksPerMultiprocessor`) |
| Theoretically possible blocks/SM | blocks limited to 4 by shared memory; register limit would allow 16 (128×32=4,096 regs/block, 65,536/SM) | DERIVED |
| Synchronization | `__syncwarp()` only: after Q staging; 3 per key-tile iteration (after K/V staging, before PV, after PV) | MEASURED (source) |
| Warp communication | row max/rowsum reductions via `__shfl_xor_sync` offsets 1 and 2 within quad-thread groups | MEASURED (source) |
| Tensor Core instruction path | `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` for both QK^T and PV; operands graded to FP16 (Q/K/V/P), FP32 accumulation; `EX2` via `ex2.approx.ftz.f32` | MEASURED (source) |
| Warp compute per key tile | 32 QK MMA + 32 PV MMA = 64 MMA per `(16 q × 32 k)` tile | DERIVED from source |
| Global memory access pattern | Each block reads Q (16×128 floats = 8 KB) once, then for every key tile reads K and V tiles (32×128 floats each = 32 KB/tile, 256 scalar loads/lane/tile), converts FP32→FP16 and writes shared | MEASURED (source) |
| K/V reuse | Only 16 query rows reuse each staged K/V tile; every 16-query block re-reads all preceding K/V from global | DERIVED |

### 2.2 Dominant costs — DERIVED from source + MEASURED baseline timings

1. **Low active-warp occupancy.** Only 4 warps/SM = 1 warp per SM warp scheduler, caused by 24 KB static shared per 32-thread block. Global loads and MMA latency cannot be hidden.
2. **Redundant K/V global traffic.** For the 4096-token prefill (two 2048-token chunks, 28 layers, 24 heads, causal):
   - total query-key pairs = `5.6385×10⁹` (DERIVED: `24 heads × 28 layers × [2048·2049/2 + 2048·(2048+2049+2048)/2]`);
   - each 16-query × 32-key warp tile loads 32,768 B of FP32 K/V from global;
   - total tile-warps = `5.6385×10⁹ / (16×32) = 11,012,736`, so K/V global requests ≈ **360.9 GB** (DERIVED);
   - over the measured 377.30 ms attention time this is **≈ 957 GB/s effective request rate** — at/above the RTX 5070 Ti HBM peak (~896 GB/s), so the baseline is strongly memory-traffic/latency limited (some requests likely served by L2 under GQA, but the request rate is still saturated).
3. **Per-thread staging cost.** With one warp, every lane performs 128 K + 128 V scalar FP32 loads + `cvt.f32.f16` conversions per 32-key tile (256 loads/conversions vs 64 MMA instructions per warp-tile).
4. **Synchronization was not the primary bottleneck.** Baseline uses only warp-local syncs; adding block-wide syncs in the multi-warp kernel did not erase the gain: at equal 8 warps/SM occupancy, doubling query tile from 64 to 128 rows (4→8 warps/block) reduced 4096 attention from 83.30 ms to 72.48 ms (−13%); halving key-tile sync count with K=64 (8 warps) reduced it only a further 6.0% (72.48→68.10 ms). The dominant factors are **K/V traffic/staging amortization and active warps/SM**.

### 2.3 Measured baseline timing (5 reps, clean GPU 1,259 MiB, 0% util)

| Length | Attention kernel median (ms) | Min–max | σ | Total prefill wall median (ms) | tok/s |
|---:|---:|---:|---:|---:|---:|
| 128 | 0.968 | 0.966–1.016 | 0.020 | 21.405 | 5,980 |
| 512 | 6.764 | 6.742–6.768 | 0.010 | 51.895 | 9,866 |
| 1024 | 22.185 | 22.112–22.263 | 0.055 | 98.555 | 10,390 |
| 2048 | 88.473 | 88.197–88.504 | 0.114 | 234.839 | 8,721 |
| 4096 | 377.297 | 377.234–377.377 | 0.048 | 662.518 | 6,182 |
| 8192 | 1,572.301 | 1,571.867–1,572.431 | 0.205 | 2,135.584 | 3,836 |

At 4096 the baseline attention FLOP count (2·MACs over query-key pairs, QK + PV) is ≈ 2.887 TFLOP (DERIVED), giving ≈ 7.65 TFLOPS effective (DERIVED) and ≈ 1.87 G `m16n8k16` MMA/s (DERIVED).

---

## 3. Upstream llama.cpp provenance and exact source revision

**Revision inspected:** `/home/petr/git/llama.cpp` @ `eb25b7263e1604b4382295563f5a924002d6f87c`.

**Files inspected:**
- `ggml/src/ggml-cuda/fattn-mma-f16.cuh` — `fattn_mma_config`, `ggml_cuda_fattn_mma_get_config_{ampere,turing,blackwell?}`, `flash_attn_ext_f16_load_tile`, `flash_attn_ext_f16_iter`, `flash_attn_ext_f16_process_tile`, `flash_attn_ext_f16` kernel, `mma_tile_sizes`.
- `ggml/src/ggml-cuda/fattn.cu` — `ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2` / `switch_ncols1`, `ggml_cuda_flash_attn_ext_mma_f16`, `ggml_cuda_get_best_fattn_kernel`.
- `ggml/src/ggml-cuda/mma.cuh` — FP16 `tile<16,8,half2>`, `tile<16,4,half2>`, `mma` `m16n8k16` f16/f32 variants, `get_half2`/`get_transposed`/`movmatrix`.
- `ggml/src/ggml-cuda/fattn-common.cuh` — `FATTN_KQ_STRIDE`, shared infrastructure.

### 3.1 Exact dispatch path for sm_120 / D=128 (DERIVED from source)

1. **Kernel selection:** `ggml_cuda_get_best_fattn_kernel` returns `BEST_FATTN_KERNEL_MMA_F16` for sm_120 when `turing_mma_available(cc)` is true (and `Q->ne[0] != 40, 72`), except single-token/quantized edge cases that select `VEC` (decode path) — for prefill batches the MMA F16 kernel is selected (`fattn.cu:465-500`).
2. **Config:** `ggml_cuda_fattn_mma_get_config(DKQ=128, DV=128, ncols, cc)` tests `ampere_mma_available(cc)` first (`fattn-mma-f16.cuh:231-240`). On sm_120 `highest_compiled_arch >= 800`, so the **Ampere table** is selected (not Turing):
   - `DKQ=DV=128, ncols ∈ {16,32,64}`: `nthreads=128` (4 warps), `occupancy=2`, `nbatch_fa=64` keys per tile, `nbatch_K2=64`, `nbatch_V2=64`, `nbatch_combine=64`, `nstages_target=2`, `Q_in_reg=true`;
   - `ncols=8`: `nbatch_fa=128`.
3. **Column/warp decomposition:** `switch_ncols2` applies GQA specialization (`gqa_ratio > 4 → ncols2=8`, `>2 → 4`, `>1 → 2`, else `1` when `use_gqa_opt`; for Llama3.2 3B `gqa_ratio = 24/8 = 3`). `switch_ncols1` selects `ncols1` from `Q->ne[1]` (`ne[1] <= 8/ncols2`, `<=16/ncols2`, `<=32/ncols2` else `64/ncols2`), giving `ncols = ncols1*ncols2` up to 64 for large prefill. Inside the kernel (`fattn-mma-f16.cuh:561-565`):
   - `cols_per_warp = T_B_KQ::I = 16`;
   - `np = cols_per_warp > ncols ? nwarps : nwarps*cols_per_warp/ncols`.
   - For the large-batch Llama3 case `ncols=64`, `nwarps=4`, `cols_per_warp=16` → **`np=1`**, i.e. each of the 4 warps owns 16 distinct query columns and all warps share the staged K/V tile (`nbatch_fa=64`). For smaller `ncols` (≤32), `np>1`: multiple warps split the K tile and combine partial softmax/accumulators.
4. **Kernel behavior:** `flash_attn_ext_f16_process_tile`/`flash_attn_ext_f16_iter` stage K/V into shared (with cp.async double-buffering when `nstages>1`; `nstages = cp_async_available && ncols2>=2 ? 2 : 0`), keep Q in registers (`Q_in_reg=true`), compute `KQ` via `load_ldmatrix` + `mma` (`tile<16,8,half2>` A/B, `tile<16,16,float>` C), apply online softmax (`expf`, row max/rowsum shuffles/combine), convert P via `get_transposed(get_half2(KQ_C))` + `movmatrix` into MMA B fragments, accumulate PV with `mma` using `T_C_VKQ = tile<16,4,half2>` (FP16 accumulation on Turing/Ampere), and combine/write back via shared memory; the top-level kernel also uses stream-k block partitioning with `dst_meta`/fixup buffers (`fattn-mma-f16.cuh:1703-1890`).

### 3.2 Provenance / adaptation comparison

| Aspect | Upstream `fattn-mma-f16.cuh` | ENR implementation this phase |
|---|---|---|
| FP16 MMA instructions for QK^T and PV | `mma.m16n8k16` f16 | Same (`mma_m16n8k16` `.f32.f16.f16.f32`) [DIRECT algorithmic reuse from existing ENR kernel/upstream] |
| Online softmax | running max, rowsum rescaling, `expf`, causal mask, tile iteration | Same mathematical online softmax (ENR uses existing `ex2.approx.ftz.f32` `fast_exp` and existing `-1e30` masking) |
| Shared K/V staging | K/V staged in shared, cp.async 2-stage when applicable | Shared K/V staged cooperatively by block threads; synchronous loads (no cp.async pipeline) |
| Parallel decomposition | 4 warps/block; for large batch `ncols=64`/`np=1` each warp owns 16 query columns; for small ncols `np>1` warps split K | 2/4/8 warps/block; every warp owns 16 query rows (`np=1` always; query tile = 16·warps); query columns are sequence rows of one head (no GQA ncols2 grouping) |
| Key tile | `nbatch_fa=64` | `NKEY=32` selected (16/64 also implemented/measured) |
| Q storage | Q in registers (`Q_in_reg=true`) | Q in per-warp shared `sQ` (16×136 fp16) |
| P storage / transpose | register half2 + `movmatrix` transpose | per-warp shared `sP` (16×(NKEY+8) fp16) |
| PV accumulation precision | FP16 (`half2`) accumulator for `VKQ_C` on Turing/Ampere | FP32 accumulators (same as ENR's existing attention kernels; better precision, preserves ENR baseline) |
| Block scheduling | stream-k across blocks + fixup | simple data-parallel grid over query tiles × heads |
| KV cache / shapes | generic multi-dim tensor API, masks, ALiBi, sinks, logit softcap, GQA grouping | ENR's dense causal float32 KV cache, D=128, standard GQA/MHA; unsupported shapes fall back |

ENR's implementation preserves the upstream Flash Attention MMA strategy (FP16 tensor-core QK/PV, online softmax, causal tiling, shared KV staging) and extends it with the query-row multi-warp mapping selected from our measurements; it is not a line-by-line port of the upstream kernel and does not reproduce upstream's register-transpose/stream-k/GQA-column specializations.

---

## 4. Selected multi-warp algorithm

**Query-row-parallel multi-warp online softmax:**

- A block covers `16 × nwarps` consecutive query tokens of one head (default `nwarps=8` → 128 query rows).
- All `nthreads = 32 × nwarps` threads cooperatively load one K/V tile (`NKEY` keys × D=128) from the KV cache to shared memory:
  `for (idx = threadIdx.x; idx < NKEY*128; idx += blockDim.x)` converts FP32→FP16 into `sK[key][dim]` and transposed `sVt[dim][key]`; keys beyond `maxAbs` are zero-filled.
- `__syncthreads()` makes the tile visible; each warp then independently computes its own 16 query rows:
  - QK^T: `m16n8k16` MMA over 128 dims, `NT = NKEY/8` N-tiles;
  - scale + causal mask (`kc <= qposG/qposG8 && kc <= maxAbs`, where `qpos = pos0 + qBaseW + row`);
  - per-row tile max (quad shuffles offsets 1, 2), online max update with numerically stable rescaling `alpha = exp(m_old - m_new)` (0 when no prior finite max), `l = l·alpha + pSum`;
  - `p = exp(s - m)` (masked scores yield 0), stage FP16 probabilities to this warp's private `sP`, `__syncwarp()`;
  - PV: `m16n8k16` MMA accumulated into FP32 `o0/o1/o2/o3[16]` (128 output dims = 16 N-tiles × 2 K-steps of 16), rescaling previous accumulators by `alpha` when max changes.
- After PV, `__syncthreads()` ensures all warps finished reading `sK/sVt` before the next key tile overwrites them.
- Final normalization `out = o / l` (0 if `l<=0`) written only for valid rows `r < nq` (`nq = clamp(seq - qBaseW, 0, 16)`).
- **No cross-warp softmax or accumulator combination** is needed: each warp owns its query rows end-to-end, so online softmax rescaling stays warp-local exactly as in the baseline; block-wide synchronization is only for shared K/V tile lifecycle.
- Partial query tiles, partial key tiles, arbitrary sequence lengths, `pos0 > 0` prefix KV, causal boundary, GQA (`heads % kvHeads == 0`), D=128, and final incomplete tile are handled by bounds/mask guards.

### Why not split-K across warps
Splitting K across warps would require combining partial `(max, rowsum, O)` states across warps with correct rescaling (`O = Σ O_w · exp(m_w - m)/Σ l_w · ...`), adding per-tile or epilogue shared reductions. Query-row partitioning avoids any reduction and additionally divides global K/V traffic and staging work by `nwarps`. The measured gains (Section 6) confirm this is the better fit for ENR's memory/occupancy-limited baseline.

### Warp/key-tile alternatives measured

- **Warps:** 1 (baseline), 2, 4, 8. 2 warps → 3 blocks/SM = 6 warps/SM; 4 warps → 2 blocks/SM = 8 warps/SM; 8 warps → 1 block/SM = 8 warps/SM (all with K=32). 8 warps wins at 1024–8192; 4 warps is marginally lower attention time at 128/512 (0.493 vs 0.548 ms; 2.139 vs 2.212 ms) but wall-time difference is noise and 8 warps is best overall, so fixed default = 8.
- **Key tiles:** 16, 32, 64 (at 4096 prefill, profile totals; MEASURED):
  - 8 warps K=16: attention 81.10 ms, wall 368–371 ms; shared 51,456 B, 8 warps/SM;
  - 8 warps K=32: attention 72.19–72.48 ms, wall 359–362 ms; shared 64,000 B, 8 warps/SM;
  - 8 warps K=64: attention 67.80–68.10 ms, wall 353–357 ms; shared 89,088 B, 8 warps/SM;
  - 4 warps K=16: attention 72.96 ms (shared 30,976 B → 3 blocks = 12 warps/SM), 4 warps K=64: 123.83 ms (1 block = 4 warps/SM).
- **Selected K=32** despite K=64's ~6% attention / ~1.4% end-to-end gain, because K=32 is bit-identical to the verified one-warp baseline while K=64 reorders key-tile accumulation (per-layer max abs diff ≤1.8e-4, relRMS ~6e-5; full-model logits diff up to 0.21, relRMS 1.6–3.1%, though argmax and text unchanged). The requirement to not change numerical behavior for speed, plus the small gain, favors K=32. K=16/K=64 remain selectable for A/B via `-Denr.prefill.attention.ktile=16|64`.

---

## 5. Kernel mapping and tile configuration (selected)

**Kernel:** `attention_prefill_mma_mw` (template `attention_prefill_mma_mw_impl<32>` in `prefill_kernels.cu`; exports `attention_prefill_mma_mw16`, `attention_prefill_mma_mw` (32), `attention_prefill_mma_mw64`).

| Parameter | Selected value |
|---|---|
| D (head dim) | 128 |
| Query rows / warp | 16 (`FA_Q=16`), 16 query rows distributed as 2 rows (`group`, `group+8`) per lane group |
| Warps / block | 8 (256 threads) |
| Query tile / block | 128 rows (`16 × 8`) |
| Key tile (`NKEY`) | 32 keys |
| Grid | `(ceil(seq / 128), heads)` |
| Block | `(256, 1, 1)` |
| Dynamic shared / block | 64,000 B = `(8·16·136 + 32·136 + 128·40 + 8·16·40) × 2` |
| Shared layout | `sQ` = `nwarps·[16][136]` fp16 (Q, row stride 136 halves = 128+8 padding); `sK` = `[32][136]` fp16; `sVt` = `[128][40]` fp16 (V transposed, stride 40); `sP` = `nwarps·[16][40]` fp16 (private per warp, stride 40) |
| Warp/lane mapping | lane = `threadIdx.x & 31`; warp = `threadIdx.x >> 5`; fragment mapping `group = lane>>2`, `tig = lane&3`; MMA A/B/C `m16n8k16` layout (rows `group`, `group+8`, cols `tig*2`, `tig*2+1`) |
| Synchronization | 2× `__syncthreads()` per key-tile iteration (after cooperative K/V staging, and after PV before next staging) + 1× `__syncwarp()` between P staging and PV; `__syncwarp()` after private Q staging |
| Causal mask | `kc = kt + col`; masked unless `kc <= pos0 + qBaseW + row && kc <= maxAbs`; masked score −1e30, probability 0 |
| Partial handling | `maxAbs = pos0 + qBase + nqBlock − 1`; keys > maxAbs zero-filled; rows `r >= nq` skipped on output; whole block returns if `nqBlock <= 0` |
| Accumulation | QK^T: FP32 `mma .f32.f16.f16.f32`; PV: FP32 `o0..o3[16]` accumulators with `mma .f32.f16.f16.f32`; softmax/rowsum FP32; Q/K/V/P operands FP16 (RN conversion) |
| Numerics vs baseline | Per-warp arithmetic order identical to one-warp kernel for K=32 → bit-identical outputs (MEASURED). K=16/64 differ only in key-tile accumulation order (tiny, validated in tests). |

**Capability contract** (`CudaBackend.supportsMultiWarpAttention(int headDim, int heads, int kvHeads)`): requires backend available, `headDim == 128`, `heads > 0`, `kvHeads > 0`, and `heads % kvHeads == 0` (standard dense causal GQA/MHA). `GpuTransformer.attentionPrefill` only dispatches the multi-warp kernel when `useMmaAttention` is true, `attentionWarps > 1`, and this capability returns true. Otherwise it uses the retained one-warp MMA kernel (`attention_prefill_mma`, D=128) or the existing non-MMA `attention_prefill` fallback for other head dims. The kernel shared-memory size is exposed by `CudaBackend.multiWarpAttentionSharedBytes(nwarps, nkey)` and matches the host launch.

---

## 6. Before/after performance tables

### 6.1 Methodology (all results below are MEASURED unless noted)

- GPU clean baseline: 1,259 MiB used, 0% utilization; no competing GPU processes. Benchmarks executed sequentially with no concurrent GPU workloads. (One earlier lifecycle/full-bench pair that overlapped with a Maven test process was discarded and rerun clean; only clean values are reported.)
- Same model artifact, same GPU, same Java 25, default INT8-MMA MMQ unchanged (`-Denr.prefill.mmq.mma=true`), fresh 16,384-capacity session per repetition, 1 warmup per configuration, same token IDs `2716 + i%11`, 5 independent repetitions per `(config, length)`.
- Attention kernel time from CUDA event profiler (`beginKernelProfile`/`endKernelProfile`), total prefill wall from `System.nanoTime` around `GpuTransformer.forward(ids, kv)`.
- Configurations: `warps = 1` (existing one-warp kernel), `2`, `4`, `8` (new kernel, K=32 for the warp sweep). All values in ms except tok/s.

### 6.2 Attention kernel time (median [min–max], σ) and total prefill wall / tok/s

**1 warp (existing baseline):**

| Length | Attention med [min–max] σ | Wall med [min–max] σ | tok/s |
|---:|---|---|---:|
| 128 | 0.968 [0.966–1.016] σ0.020 | 21.405 [21.034–29.961] σ3.615 | 5,980 |
| 512 | 6.764 [6.742–6.768] σ0.010 | 51.895 [51.604–52.770] σ0.469 | 9,866 |
| 1024 | 22.185 [22.112–22.263] σ0.055 | 98.555 [97.956–109.844] σ4.518 | 10,390 |
| 2048 | 88.473 [88.197–88.504] σ0.114 | 234.839 [233.386–235.068] σ0.613 | 8,721 |
| 4096 | 377.297 [377.234–377.377] σ0.048 | 662.518 [662.184–664.201] σ0.740 | 6,182 |
| 8192 | 1,572.301 [1,571.867–1,572.431] σ0.205 | 2,135.584 [2,134.470–2,136.039] σ0.567 | 3,836 |

**2 warps (K=32):**

| Length | Attention med [min–max] σ | Wall med [min–max] σ | tok/s |
|---:|---|---|---:|
| 128 | 0.658 [0.656–0.708] σ0.020 | 20.967 [20.657–24.913] σ1.632 | 6,105 |
| 512 | 3.469 [3.455–3.471] σ0.007 | 48.954 [48.609–54.357] σ2.200 | 10,459 |
| 1024 | 10.271 [10.206–10.274] σ0.027 | 86.478 [86.440–86.701] σ0.118 | 11,841 |
| 2048 | 39.833 [39.806–39.958] σ0.055 | 186.499 [185.820–186.788] σ0.358 | 10,981 |
| 4096 | 156.268 [156.155–156.511] σ0.117 | 442.908 [441.986–443.251] σ0.430 | 9,248 |
| 8192 | 582.243 [581.758–582.755] σ0.316 | 1,150.779 [1,147.398–1,151.018] σ1.373 | 7,119 |

**4 warps (K=32):**

| Length | Attention med [min–max] σ | Wall med [min–max] σ | tok/s |
|---:|---|---|---:|
| 128 | 0.493 [0.489–0.517] σ0.010 | 20.783 [20.646–24.952] σ1.687 | 6,159 |
| 512 | 2.139 [2.113–2.143] σ0.011 | 47.405 [47.226–47.966] σ0.267 | 10,801 |
| 1024 | 6.190 [6.154–6.204] σ0.020 | 82.785 [82.330–82.914] σ0.220 | 12,369 |
| 2048 | 21.837 [21.818–21.842] σ0.010 | 169.054 [168.729–169.174] σ0.157 | 12,114 |
| 4096 | 83.295 [83.214–83.446] σ0.078 | 371.603 [370.461–373.637] σ1.029 | 11,023 |
| 8192 | 327.983 [327.775–328.217] σ0.141 | 898.401 [896.228–898.841] σ0.955 | 9,118 |

**8 warps (K=32, selected default):**

| Length | Attention med [min–max] σ | Wall med [min–max] σ | tok/s |
|---:|---|---|---:|
| 128 | 0.548 [0.546–1.097] σ0.220 | 21.045 [20.716–27.327] σ2.842 | 6,082 |
| 512 | 2.212 [2.207–2.352] σ0.057 | 47.308 [47.125–48.491] σ0.538 | 10,823 |
| 1024 | 5.968 [5.942–6.108] σ0.059 | 82.747 [82.121–83.043] σ0.318 | 12,375 |
| 2048 | 19.642 [19.609–19.648] σ0.015 | 166.790 [166.389–166.971] σ0.210 | 12,279 |
| 4096 | **72.480 [72.439–72.534] σ0.039** | **360.798 [359.617–360.927] σ0.490** | **11,353** |
| 8192 | **280.465 [280.405–280.546] σ0.047** | **850.723 [848.563–851.016] σ0.898** | **9,629** |

Note: at length 128 the 8-warp attention max of 1.097 ms (one rep) is a launch/scheduling outlier; median is stable (σ of median-level samples ~0.002–0.02); total prefill wall includes substantial non-attention work (~20 ms at 128).

### 6.3 Speedups (MEASURED)

| Length | Attention speedup (w8 vs w1) | Wall speedup (w8 vs w1) | Attention speedup (w4 vs w1) |
|---:|---:|---:|---:|
| 128 | 1.77× | 1.02× | 1.96× |
| 512 | 3.06× | 1.10× | 3.16× |
| 1024 | 3.72× | 1.19× | 3.58× |
| 2048 | 4.50× | 1.41× | 4.05× |
| 4096 | **5.21×** | **1.84×** | 4.53× |
| 8192 | **5.61×** | **2.51×** | 4.79× |

### 6.4 Full benchmark (`LlamaFullBench`, default = 8 warps/K32, clean GPU)

- Prefill: 128 → 18 ms / 7,111 tok/s; 512 → 45 ms / 11,378 tok/s; 1024 → 79 ms / 12,962 tok/s; 4096 → 353 ms / 11,603 tok/s; 8192 → 838 ms / 9,776 tok/s [MEASURED].
- Decode (unchanged path): 32 → 253.97 tok/s (126 ms); 128 → 247.58 (517 ms); 512 → 237.48 (2,156 ms); 1024 → 220.98 (4,634 ms) [MEASURED]; prior phase values 251.97/238.81/234.54/219.70 → no regression.
- Concurrency 1/2/4 sessions (16 decode tokens each): wall 83 / 153 / 306 ms [MEASURED].
- Peak VRAM: 1,918 MB [MEASURED].

### 6.5 Key-tile comparison at 4096 (profile totals, MEASURED)

| Config | Attention ms | Wall ms | Dynamic shared | Blocks/SM (warps/SM) |
|---|---:|---:|---:|---|
| 8 warps, K=16 | 81.10 | 368–371 | 51,456 B | 1 (8) |
| 8 warps, K=32 | 72.25–72.48 | 359–362 | 64,000 B | 1 (8) |
| 8 warps, K=64 | 67.80–68.10 | 353–357 | 89,088 B | 1 (8) |
| 4 warps, K=16 | 72.96 | 362 | 30,976 B | 3 (12) |
| 4 warps, K=64 | 123.83 | 411 | 62,464 B | 1 (4) |

Full-length 8-warp K=64 (MEASURED, 5 reps): attention 0.543 / 2.097 / 5.625 / 18.476 / 68.099 / 262.519 ms at 128/512/1024/2048/4096/8192; wall 21.095 / 47.315 / 82.403 / 167.901 / 355.936 / 831.773 ms; tok/s 6,068 / 10,821 / 12,427 / 12,198 / 11,508 / 9,849.

---

## 7. Numerical correctness results

### 7.1 Independent reference and test coverage

The independent reference is a CPU FP32 implementation in Java (`MultiWarpAttentionTest.cpuRef`, also used by `/tmp/opencode/AttnMmaCheck.java`): full softmax dot-product attention over causal prefix keys `0..pos0+r` in double precision accumulation, applied to the exact KV cache layout built by `kv_append_batch`. Tested configurations (all **MEASURED**):

- Sequence lengths **128, 512, 1024, 4096, 8192** (required set) with GQA 2:1 for ≤1024 and MHA 1:1 for long lengths;
- Partial tiles / boundaries: seq 1, 37 (partial query/key), 130 with `pos0=17`, 129 with `pos0=31`, 257, MHA 4/4, GQA 4/2;
- Input distributions: standard normal, large scores (q/k scale ×8), small scores (q/k scale ×0.05);
- Determinism: identical repeated launches asserted bit-identical;
- All outputs checked finite; max abs error, max relative error (denominator floored at 1e-2), relative RMS, and per-row argmax agreement measured; selected kernel compared against both CPU reference and the existing one-warp kernel.

### 7.2 Kernel-level metrics — multi-warp K=32 (selected) vs CPU reference and one-warp kernel

Selected 8-warp/K-32 vs existing one-warp kernel: **maxAbs = 0.0000e+00, relRMS = 0.0000e+00, argmax 100% for every tested case** (bit-identical; asserted with `assertArrayEquals(..., 0.0f)` in `MultiWarpAttentionTest`). Metrics vs CPU reference (same values for one-warp and selected multi-warp since bit-identical):

| Case | maxAbs | maxRel (floor 1e-2) | relRMS | argmax rows | finite |
|---|---:|---:|---:|---:|---:|
| len 128, heads 2, kv 1 | 9.3460e-4 | 4.2547e-2 | 3.2821e-4 | 256/256 | 32,768/32,768 |
| len 512, heads 2, kv 1 | 9.5894e-4 | 6.3242e-2 | 3.6541e-4 | 1,024/1,024 | 131,072/131,072 |
| len 1024, heads 2, kv 1 | 9.7901e-4 | 4.5721e-2 | 3.5526e-4 | 2,048/2,048 | 262,144/262,144 |
| len 4096, heads 1, kv 1 | 8.5258e-4 | 6.3370e-2 | 3.8239e-4 | 4,093/4,096 | 524,288/524,288 |
| len 8192, heads 1, kv 1 | 9.7203e-4 | 3.0742e-2 | 3.7576e-4 | 8,187/8,192 | 1,048,576/1,048,576 |
| len 4096, pos0 137, heads 1 | 2.5579e-4 | 1.4317e-2 | 4.1264e-4 | 4,095/4,096 | 524,288/524,288 |
| len 130, pos0 17, GQA 4/2, scale ×8 | 5.5849e-2 | 2.8351e+0 | 2.3611e-3 | 519/520 | 66,560/66,560 |
| len 37, GQA 4/2, scale ×0.05 | 8.5568e-4 | 2.5479e-2 | 2.4088e-4 | 148/148 | 18,944/18,944 |

Interpretation: differences from CPU FP32 reference are the expected FP16-operand MMA precision (existing one-warp kernel has the same magnitude); the large-score case (×8, peaked softmax) has larger absolute error (5.6e-2) and relRMS 2.36e-3, still small; argmax disagreement vs CPU occurs only on near-tied synthetic rows (and is identical for the old and new kernels). Selected multi-warp vs one-warp is exact.

### 7.3 Alternative key-tile variants (MEASURED, `/tmp/opencode/AttnMmaCheck.java` + `MultiWarpAttentionTest`)

- K=16 (8 warps) vs one-warp: maxAbs 2.34e-4..3.13e-4, relRMS 3.9e-6..8.3e-5, argmax ≥ 8,191/8,192 (near-tie only); vs CPU passes JUnit tolerances.
- K=64 (8 warps) vs one-warp: maxAbs 0..2.73e-4, relRMS 0..6.2e-5, argmax ≥ 8,191/8,192; vs CPU passes JUnit tolerances.
- K=32 (8 warps): bit-identical to one-warp (maxAbs 0). Determinism verified for all three.

### 7.4 Full-model validation

- **Logits vs established baseline** (same model, new default 8-warp/K32 vs old one-warp; 512/2048/4096 random-token prefills): **maxAbs = 0.0000e+00, relRMS = 0.0000e+00, argmax match, 128,256/128,256 finite** at all three lengths [MEASURED]. This is expected because the selected kernel is bit-identical to the old attention kernel at every call.
- **Greedy generated text** (3 prompts, full prefill + 96-token decode, same prompts as LlamaGen): identical old vs new; exact outputs:
  - "The capital of France is Paris."
  - "Whiskers twitch, eyes shine bright,\nFur as soft as moonlit night.\nShe purrs and curls up tight,\nA ball of fur, a gentle sight.\n\nHer little nose sniffs the air,\nAs she watches with curious care.\nA hunter's instincts, wild and free,\nA feline queen, a sight to see."
  - "Quantum computing is a revolutionary technology that uses the principles of quantum mechanics to perform calculations and operations on data that are exponentially faster and more complex than those possible with classical computers."
- For reference, if K=64 were selected, logits would differ from baseline by maxAbs 0.136/0.249/0.208 and relRMS 1.84e-2/3.06e-2/1.56e-2 at 512/2048/4096 (argmax and generated text still identical) — another reason K=32 was selected as default to preserve exact numerical behavior [MEASURED].

---

## 8. Profiling and occupancy results

### 8.1 Kernel attributes and occupancy (MEASURED via `cuFuncGetAttribute` / `cuOccupancyMaxActiveBlocksPerMultiprocessor`)

| Kernel / config | Regs/thread | Local spill | Shared/block | Blocks/SM | Warps/SM | Threads/SM (of 1,536) | Theoretical limit |
|---|---:|---:|---:|---:|---:|---:|---|
| `attention_prefill_mma` (1 warp) | 128 | 0 B | 24,576 B static | **4** | **4** | 128 (8.3%) | shared-limited (98,304 ≤ 102,400; 5×>limit); regs would allow 16 blocks |
| `attention_prefill_mma_mw` warps=2, K=32 | 122 | 0 B | 30,208 B | 3 | 6 | 192 (12.5%) | shared-limited (90,624) |
| `attention_prefill_mma_mw` warps=4, K=32 | 122 | 0 B | 41,472 B | 2 | 8 | 256 (16.7%) | shared-limited (82,944; 3×124,416>limit) |
| `attention_prefill_mma_mw` **warps=8, K=32 (selected)** | **122** | **0 B** | **64,000 B** | **1** | **8** | **256 (16.7%)** | shared-limited (2×128,000 > 102,400); regs 31,232 ≤ 65,536 |
| `attention_prefill_mma_mw16` warps=4, K=16 | 124 | 0 B | 30,976 B | 3 | 12 | 384 (25%) | shared-limited (92,928) |
| `attention_prefill_mma_mw16` warps=8, K=16 | 124 | 0 B | 51,456 B | 1 | 8 | 256 | shared-limited |
| `attention_prefill_mma_mw64` warps=8, K=64 | 148 | 0 B | 89,088 B | 1 | 8 | 256 | shared-limited |
| `attention_prefill_mma_mw64` warps=4, K=64 | 148 | 0 B | 62,464 B | 1 | 4 | 128 | shared-limited |

Selected kernel doubles active warps/SM from 4 to 8 (2 warps per scheduler) and increases query-tile reuse from 16 to 128 rows (8×).

### 8.2 Tensor Core instruction throughput (DERIVED)

- At 4096 prefill: 5.6385×10⁹ query-key pairs; QK+PV MACs = 256 per pair → 1.443×10¹² MACs → 704.8×10⁶ `mma.m16n8k16` instructions (2,048 MACs each).
- Old kernel (377.30 ms): 1.868 G MMA/s, ≈7.65 TFLOPS effective, 0.0108 MMA/cycle/SM at 2.482 GHz / 70 SMs.
- Selected new kernel (72.48 ms): **9.73 G MMA/s**, **≈39.8 TFLOPS effective**, **0.056 MMA/cycle/SM** (5.21× increase).
- **Hardware-counter utilization (SM/TC pipe active %, tensor pipe utilization, stall reasons) is NOT VERIFIED**: Nsight Compute (`ncu`/`nsys`) is not installed on this machine; no hardware counter measurements are claimed.

### 8.3 Global-memory traffic (DERIVED from source/tile counts)

- K/V global reads at 4096 prefill: old = 11,012,736 warp-tiles × 32,768 B = **360.9 GB**; new (8 warps) = 1,376,592 block-tiles × 32,768 B = **45.1 GB** (**8× reduction**). Q reads = 1.409 GB both; output writes = 1.409 GB both.
- Effective requested bandwidth: old ≈ 957 GB/s over 377 ms; new ≈ (45.1+1.4+1.4) GB / 72.5 ms ≈ **662 GB/s** (request-level; actual HBM traffic/L2 hit rate not measured without hardware counters). New kernel is no longer at the HBM request-rate ceiling and is limited by a mix of shared/MMA/softmax/load work.

### 8.4 Shared-memory traffic and synchronization (DERIVED / ESTIMATED)

- Per warp per key tile (16 queries × 32 keys): shared reads ≈ 49,152 B (Q fragments 16,384 B, K fragments 8,192 B, P fragments 16,384 B, V fragments 8,192 B) + P staging writes 1,024 B ≈ **50,176 B**; K/V staging writes = 16,384 B per block-tile (written once, shared by all warps). Old: staging 16,384 B per warp-tile; new: 16,384 B per 8-warp block-tile. Aggregate shared traffic at 4096: old ≈ 733 GB (over 377 ms ≈ 1.94 TB/s), new ≈ 575 GB (over 72.5 ms ≈ 7.9 TB/s) — much higher aggregate rate enabled by 8 active warps/SM.
- Synchronization: old has 3 `__syncwarp()` per key tile per warp-tile (≈33M warp syncs total at 4096); new has 2 `__syncthreads()` + 1 `__syncwarp()` per block key-tile (≈2.75M block barriers + 1.38M warp syncs). Block barriers are heavier per event but count is 8× lower. K=64 halves the barrier count and improves attention by ~6% (72.5→68.1 ms), indicating synchronization/per-tile overhead is ~6% of attention time, not the dominant cost.
- Host/kernel launch overhead: MEASURED profiler host time for attention = 0.38 ms over 56 launches at 4096 (≈6.8 µs/launch, ~0.1% of prefill wall); old was 0.40 ms.
- Output/write-back traffic is included in the 1.409 GB output estimate; no separate write-back breakdown was measured.

### 8.5 Why the selected configuration is faster

1. **8× less K/V traffic and staging work** by sharing one staged K/V tile across 128 query rows (8 warps) instead of 16 rows (1 warp): 360.9→45.1 GB (DERIVED), confirmed by the step-wise speedups at equal occupancy (4→8 warps, 64→128 query rows: 83.3→72.5 ms).
2. **2× active warps/SM** (4→8), improving latency hiding for global loads, shared loads, and MMA latency.
3. **No cross-warp softmax combine** overhead (query-row partition keeps online-softmax state warp-local) and no unnecessary block sync inside the per-warp compute section.
4. **Exact numerical preservation** for the selected K=32 tile: same per-warp arithmetic order as the baseline, avoiding any semantic change for ~1.4% end-to-end gain that K=64 would offer.

---

## 9. Full-model inference results

- Model: `Llama-3.2-3B-Instruct-Q4_K_M.gguf`; full model prefill through `GpuTransformer.forward` with INT8-MMA MMQ default unchanged.
- **Logits vs baseline:** maxAbs 0, relRMS 0, argmax match at 512, 2048, 4096 tokens (MEASURED, Section 7.4).
- **Greedy text:** identical across old/new on 3 prompts (exact strings in Section 7.4); `LlamaGen` final outputs match previous baseline text.
- **Quality regression suite:** `LlamaQualityRegressionTest` (2 tests) PASS; `RealQuantizedCudaTest` PASS; `GpuTransformerCorrectnessTest` PASS; `CudaQuantizedLogitsTest` PASS; `PrefillKernelsTest` PASS; `GpuPrefillAndLifecycleTest` PASS; `LongContextAttentionTest` PASS (decode attention at 128..16384 context, checked separately).
- **MMQ unchanged/active:** `MmqMmaNumericalTest` PASS; profile at 4096 default shows `gemm_q4_k_mmq_mma` 188.25 ms, `gemm_q6_k_mmq_mma` 47.37 ms, `quantize_x_mmq_q8_1` 11.92 ms (previous phase 185.54/46.89/12.35 ms); `enr.prefill.mmq.mma` default remains `true`; MMQ code untouched.

---

## 10. Full Maven and regression test results

MEASURED on the final source:

| Test scope | Result |
|---|---|
| CUDA PTX compilation (`scripts/compile_prefill_ptx.py`, sm_120) | SUCCESS — wrote `enr_prefill_kernels.ptx` (1,293,741 bytes) |
| Full Maven reactor (`mvn -o test`) | **342 tests, 0 failures, 0 errors, 47 skipped — BUILD SUCCESS** (82 test reports; includes new `MultiWarpAttentionTest` 3 tests) |
| Gated real-model suite (Llama3.2 3B model): `LlamaQualityRegressionTest` (2), `RealQuantizedCudaTest` (1), `GpuPrefillAndLifecycleTest` (1), `GpuTransformerCorrectnessTest` (1), `CudaQuantizedLogitsTest` (1), `PrefillKernelsTest` (6), `AdapterIsolationTest` (7), `MmqMmaNumericalTest` (1), `MultiWarpAttentionTest` (3), `LongContextAttentionTest` (1) | **24 tests, 0 failures, 0 errors, 0 skipped — BUILD SUCCESS** |
| MiMo real-model (`MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0`): `MiMoCudaPathTest` (1), `MiMoMemoryAndConcurrencyTest` (2), `MimoDecodeProfileTest` (1) | **4 tests, 0 failures, 0 errors — BUILD SUCCESS** |
| New attention numerical/regression test `MultiWarpAttentionTest` | 3 tests PASS (lengths 128/512/1024/4096/8192 vs CPU; partial tiles/boundaries/distributions/GQA/MHA; determinism; K16/K64 variants; capability contract; bit-identical selected kernel) |
| Decode regression (`LlamaFullBench` default) | No regression: 253.97 / 247.58 / 237.48 / 220.98 tok/s @ 32/128/512/1024 (previous 251.97 / 238.81 / 234.54 / 219.70) |
| MMQ numerical test | PASS (`MmqMmaNumericalTest`) |
| Qwen4 real-model tests (`-Denr.qwen4.path`) | NOT VERIFIED — model is 36 GB (56B MoE), exceeds GPU VRAM; Qwen4 transformer path is unchanged by this phase |
| Qwen2/Qwen3 real-model tests | NOT VERIFIED — no real model artifacts available; synthetic/unit and adapter-isolation tests pass |

No existing numerical tolerance was weakened or removed. The new test's FP16-MMA tolerance relative to the FP32 CPU reference (`relRMS < 5e-3`, `maxAbs < 0.2`) is documented in the test Javadoc and enforced separately from the bit-identical requirement (`assertArrayEquals(..., 0.0f)`) against the baseline kernel.

---

## 11. Architecture compatibility and isolation

- **Shared infrastructure only:** the kernel lives in the existing shared `prefill_kernels.cu` / `enr_prefill_kernels.ptx` and is loaded through the existing `CudaBackend` shared CUDA context. No second runtime, context, scheduler, memory manager or attention service was introduced.
- **Explicit capability contract:** `CudaBackend.supportsMultiWarpAttention(headDim, heads, kvHeads)` returns true only for `headDim == 128`, positive `heads`/`kvHeads`, and integral `heads % kvHeads == 0` (standard dense causal attention with GQA/MHA). `GpuTransformer.attentionPrefill` uses this contract; for unsupported shapes or `attentionWarps == 1` it falls back to the existing verified one-warp `attention_prefill_mma` (headDim 128) or the existing `attention_prefill` non-MMA kernel for other head dims. No silent incompatible execution.
- **Preserved execution paths:** only `GpuTransformer` (standard dense decoder prefill attention) is changed. Hybrid/MiMo (`HybridTransformer`), Qwen4 (`Qwen4Transformer`), DeepSeek MLA, DeltaNet and decode attention kernels are untouched; MiMo real-model tests pass; adapter isolation tests pass; DeepSeek/MLA fixtures pass in the reactor. Attention D=128 is the only optimized path; all others stay on their existing verified implementations.
- **Configuration properties:** `-Denr.prefill.attention.warps=1|2|4|8` (default 8), `-Denr.prefill.attention.ktile=16|32|64` (default 32); existing `-Denr.prefill.attention.mma=false` still selects the old non-MMA attention fallback. `-Denr.prefill.mmq.mma` default remains `true` and was not modified.
- **Existing uncommitted changes preserved:** previous-phase modifications (INT8-MMA MMQ, GgufQuant notice, `GpuPrefillAndLifecycleTest` tolerance from the MMQ phase, hybrid/Qwen/ModelManager/AdapterIsolation changes, reports, `THIRD_PARTY_NOTICES.md`, `ENR_BLACKWELL_INT8_MMQ_PORTING_REPORT.md`) remain intact; no Git state-mutating commands were executed.

---

## 12. Lifecycle results

### 12.1 Official 100-cycle harness — MEASURED (clean GPU)

`/tmp/opencode/LlamaLoadUnload100.java` (100 cycles LOAD → inference → UNLOAD with shared CUDA context):

```
cycles=100 baseline=1259 min_after=1493 max_after=1647 failures=0 avg_load_ms=1594 avg_unload_ms=216
RESULT=FAIL
after_shutdown_vram_mib=1259
```

The harness's `RESULT=FAIL` is retained and **not** relabeled PASS: its assertion is `maxAfter <= base + 200 MiB` (1,459 MiB), while observed post-unload VRAM is 1,493–1,647 MiB. No inference failures occurred, and after `runtime.shutdown()` VRAM returns exactly to baseline (1,259 MiB).

### 12.2 Investigation of the residual (MEASURED)

Additional diagnostic harnesses:

- **Module load/unload only** (`/tmp/opencode/ModuleCycleDiag.java` phase A, 20 cycles, `new CudaBackend(); ensureFusedReady(); close()`): VRAM fixed at **1,487 MiB (+228 MiB over baseline)** on cycles 1,2,3,4,5,10,20 — no per-cycle growth. This is the shared CUDA context + driver module/JIT residency for the PTX modules.
- **Kernel-launch-only cycles** (`/tmp/opencode/KernelCycleDiag.java`, 20 cycles of backend create + module load + `matmul` launch + close): also fixed at **1,487 MiB (+228 MiB)**, no growth.
- **Model load + inference + unload cycles** (`/tmp/opencode/LifecycleResidual.java`, 100 cycles through `EnrRuntime`, and `ModuleCycleDiag` phase B, 20 cycles via direct `CudaBackend`/`GpuTransformer`):
  - cycle 1: +234 MiB (1,493); cycle 5: +258 (1,517); cycle 10: +286 (1,545); cycle 20: +318 (1,577); cycle 25: +322 (1,581); cycle 50: +344 (1,603); cycle 75: +366 (1,625); cycle 100: +388 (1,647).
  - `CudaBackend.allocatedVramBytes()`: before close 2,071,541,760 B (weights + sessions/scratch); after session release 2,011,772,928 B (weights still in per-backend upload cache); `CudaBackend.close()` explicitly frees quantized weight caches, resident buffers, scratch pool, staging host memory and unloads PTX modules, resetting tracked allocation to 0. There is **no ~2 GB model-weight accumulation**: each cycle frees its model allocations and returns to the context-level residue.
  - Growth while the shared context lives is ~6 MiB/cycle in the first ~10 cycles then ~0.9 MiB/cycle (cycle 25→100: +66 MiB over 75 cycles), total +154 MiB over 100 cycles; it is context/driver-managed memory that is returned completely when `EnrRuntime.shutdown()` destroys the shared context (after shutdown = 1,259 MiB exact). The values match the previous phase's measurement (min_after 1,493 / max_after 1,647), and phase A/C prove the attention kernel/module path itself is not the source. The exact driver-side reason (allocator fragmentation/caching of repeated ~2 GB weight upload/free churn) could not be inspected without driver-internal counters — **NOT VERIFIED** at that level.
- **Classification:** the +228 MiB fixed component is the shared CUDA context + module JIT residency; the additional slow growth during model inference cycles is context-level driver allocation behavior, not model-owned memory (all tracked allocations freed, weights not retained, context destroy returns to baseline). The strict harness threshold still reports `RESULT=FAIL`; this is a known limitation carried over from the previous phase and is disclosed, not hidden.

---

## 13. Files changed

This phase (all preserved as uncommitted changes; no Git operations):

- `enr-compute-cuda/src/main/cuda/prefill_kernels.cu` — added templated multi-warp Flash Attention MMA kernel `attention_prefill_mma_mw_impl<NKEY>` and exports `attention_prefill_mma_mw` (NKEY=32), `attention_prefill_mma_mw16`, `attention_prefill_mma_mw64`; existing `attention_prefill_mma` (one-warp) left unchanged.
- `enr-compute-cuda/src/main/resources/ai/enr/compute/cuda/enr_prefill_kernels.ptx` — regenerated for sm_120 (1,293,741 bytes).
- `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaDriver.java` — added `cuFuncSetAttribute` binding and `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` constant.
- `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java` — registers multi-warp attention functions (`fnAttentionPrefillMmaMw`, `fnAttentionPrefillMmaMw16`, `fnAttentionPrefillMmaMw64`), sets max dynamic shared memory (64,000 / 51,456 / 89,088 B), adds `supportsMultiWarpAttention(...)` and `multiWarpAttentionSharedBytes(nwarps, nkey)`.
- `enr-runtime/src/main/java/ai/enr/runtime/GpuTransformer.java` — adds `attentionWarps` (default 8), `attentionKeyTile` (default 32), property handling, capability-gated multi-warp dispatch, retained one-warp and non-MMA fallbacks.
- `enr-tests/src/test/java/ai/enr/tests/MultiWarpAttentionTest.java` — new 3-test numerical/determinism/capability regression test.
- `ENR_BLACKWELL_MULTI_WARP_FLASH_ATTENTION_REPORT.md` — this report.

Not changed this phase (preserved prior uncommitted work): `GpuPrefillAndLifecycleTest.java` (previous MMQ phase tolerance update), `GgufQuant.java`, `THIRD_PARTY_NOTICES.md`, `ENR_BLACKWELL_INT8_MMQ_PORTING_REPORT.md`, `hybrid_kernels.cu`, `HybridTransformer.java`, `ArchitectureRegistry.java`, `LlamaLayoutAdapter.java`, `ModelManager.java`, `AdapterIsolationTest.java`, `HybridKernels.java`, and other pre-existing modified files.

---

## 14. Known limitations

1. **No hardware performance counters.** `ncu`/`nsys` are not installed; occupancy/register/shared attributes are measured via CUDA driver APIs, but SM/TC pipe utilization, actual HBM bytes, L2 hit rate, and stall breakdown are **NOT VERIFIED** and only derived analytically (clearly labeled DERIVED).
2. **Attention still 20% of 4096 prefill** (72.5 ms of 360.8 ms; GEMM MMQ ~236 ms + others); further prefill speedups require GEMM or further attention/softmax work, not covered here.
3. **Key-tile variants:** K=16 and K=64 are selectable experimental configurations; K=64 changes numerical accumulation order (small per-layer difference; full-model logits differ even though argmax/text match) and was not selected. K=16/K=64 are covered by `MultiWarpAttentionTest` at a representative case; full-length regression was run only for selected K=32.
4. **No GQA head-group sharing:** the new kernel processes one query head per block; upstream shares K/V across GQA head groups (`ncols2`). That could further reduce K/V traffic for Llama3 (3 query heads per KV head) and remains a future optimization.
5. **No cp.async pipeline, no stream-k, no register-transposed P:** shared P and synchronous loads preserved; upstream's pipelined/transposed variants were not ported.
6. **Qwen4 real-model tests not run** (36 GB model), Qwen2/Qwen3 have synthetic/coverage tests only; their paths are unchanged and isolated from this kernel.
7. **Lifecycle residual-VRAM `RESULT=FAIL`:** left unchanged; root cause of the slow context-level growth (~0.9–6 MiB/cycle while context alive) is not fully identified at driver level; all model-owned memory is freed and context shutdown returns to baseline.
8. **No llama.cpp CUDA performance benchmark in this phase**; upstream was used only for source-level provenance/algorithm verification.

---

## 15. Reproduction commands

```bash
export JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64
export PATH="$JAVA_HOME/bin:$PATH"

# 1. CUDA PTX compile (sm_120)
python3 scripts/compile_prefill_ptx.py

# 2. Build changed modules
mvn -o -q -pl enr-compute-cuda,enr-runtime -am install \
  -Dmaven.repo.local=/home/petr/.m2/repository -DskipTests

# 3. Full Maven reactor
mvn -o test -Dmaven.repo.local=/home/petr/.m2/repository

# 4. Gated real-model regression suite
MODEL=/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf
mvn -o -pl enr-tests test -Dmaven.repo.local=/home/petr/.m2/repository \
  -Dtest=LlamaQualityRegressionTest,RealQuantizedCudaTest,GpuPrefillAndLifecycleTest,GpuTransformerCorrectnessTest,CudaQuantizedLogitsTest,PrefillKernelsTest,AdapterIsolationTest,MmqMmaNumericalTest,MultiWarpAttentionTest,LongContextAttentionTest \
  -Denr.model.path="$MODEL" -DfailIfNoTests=false

# 5. MiMo regression
MIMO=/home/petr/.enr/models/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf
mvn -o -pl enr-tests test -Dmaven.repo.local=/home/petr/.m2/repository \
  -Dtest=MiMoCudaPathTest,MiMoMemoryAndConcurrencyTest,MimoDecodeProfileTest \
  -Denr.mimo.path="$MIMO" -Denr.model.path="$MIMO" -DfailIfNoTests=false

# 6. Standalone harnesses (not part of the repository)
CP="enr-cli/target/classes:$(find /home/petr/.m2/repository/ai/enr -name '*-2.6.12-SNAPSHOT.jar' | grep -v '/enr-cli-' | tr '\n' ':')"
java -Xmx16g -cp "$CP" /tmp/opencode/AttnMmaCheck.java correctness   # vs CPU + old, all configs/shapes
java -Xmx16g -cp "$CP" /tmp/opencode/AttnMmaCheck.java timing      # isolated kernel timings warps 1/2/4/8
java -Xmx16g -cp "$CP" /tmp/opencode/AttnMetrics.java             # full metrics incl. 128..8192 CPU ref
java -Xmx16g -cp "$CP" /tmp/opencode/AttnModelCheck.java          # full-model logits/text old vs new
java -Xmx16g -Denr.prefill.attention.warps=1 -cp "$CP" /tmp/opencode/AttnBench.java   # baseline sweep
java -Xmx16g -Denr.prefill.attention.warps=8 -cp "$CP" /tmp/opencode/AttnBench.java   # selected sweep
java -Xmx16g -Denr.prefill.attention.warps=8 -Denr.prefill.attention.ktile=64 -cp "$CP" /tmp/opencode/AttnBench.java
java -Xmx16g -Denr.prefill.attention.warps=4 -Denr.prefill.attention.ktile=16 -cp "$CP" /tmp/opencode/LlamaPrefillProfile.java
java -Xmx16g -cp "$CP" /tmp/opencode/LlamaFullBench.java          # decode/prefill/concurrency/VRAM
java -Xmx16g -cp "$CP" /tmp/opencode/LlamaLoadUnload100.java      # official 100-cycle harness
java -Xmx16g -cp "$CP" /tmp/opencode/LifecycleResidual.java       # per-cycle VRAM trace
java -Xmx16g -cp "$CP" /tmp/opencode/ModuleCycleDiag.java         # module-only vs model+infer cycles
java -Xmx8g  -cp "$CP" /tmp/opencode/KernelCycleDiag.java         # module load + kernel launch cycles
java --enable-native-access=ALL-UNNAMED -cp "$CP" /tmp/opencode/AttnAttrs.java  # regs/shared/occupancy
java -Xmx16g -cp "$CP" /tmp/opencode/LlamaPrefillProfile.java     # per-kernel 4096 attribution
java -Xmx16g -cp "$CP" /tmp/opencode/LlamaGen.java                # greedy text

# Properties: attentionWarps default 8 (1|2|4|8), attentionKeyTile default 32 (16|32|64)
# Old non-MMA fallback still selectable with -Denr.prefill.attention.mma=false
```

---

## Final conclusion

**VERIFIED WITH LIMITATIONS.**

The multi-warp Flash Attention kernel is implemented in ENR's shared CUDA backend, numerically validated against an independent FP32 reference and the existing one-warp kernel (selected configuration is bit-identical), preserves causal masking/partial tiles/GQA/`pos0` boundaries and all architecture/isolation paths, passes the full Maven reactor (342/0/0/47), gated real-model tests (24/0/0/0) and MiMo regression (4/0/0/0), keeps INT8-MMA MMQ enabled and unchanged, preserves decode throughput, and delivers a repeatable **5.21× attention-kernel speedup at 4096 tokens** (**377.3 → 72.5 ms**) and **1.84× end-to-end prefill improvement** (**662.5 → 360.8 ms**, 6,182 → 11,353 tok/s), with **5.61× attention / 2.51× prefill** at 8192 tokens. Limitations are the absence of hardware-counter profiling, not running real Qwen4 model tests, and the pre-existing context-level lifecycle VRAM residual (`RESULT=FAIL` under strict +200 MiB threshold) which was investigated and characterized but not altered.
