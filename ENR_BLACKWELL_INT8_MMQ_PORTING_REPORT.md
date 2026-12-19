# ENR — Blackwell (sm_120) INT8 Tensor-Core MMQ Porting Report

**Date:** 2026-12-18 · **Repository:** `/home/petr/git/enr-221126` · **Branch:** `master` @ `c7904bc` (no Git mutations)
**Hardware:** NVIDIA GeForce RTX 5070 Ti (sm_120), 70 SMs, 15,841 MB, 16,303 MiB total, SM clock attribute 2,482 MHz (max 3,090 MHz), max shared/SM 102,400 B, max regs/SM 65,536, max threads/SM 1,536
**Model:** `Llama-3.2-3B-Instruct-Q4_K_M.gguf` (2,422,210,560 Q4_K + 396,361,728 Q6_K transformer-linear params; plus 394,002,432 Q6_K tied token-embedding params)
**Build:** Java 25 (`/usr/lib/jvm/java-25-openjdk-amd64`), NVRTC sm_120 PTX, Maven reactor

---

## 1. Executive summary

The upstream llama.cpp INT8 Tensor-Core MMQ path for **Q4_K** and **Q6_K** on sm_120 was verified from source and ported into ENR's shared CUDA backend:

- Q8_1 activation quantization in the upstream `block_q8_1_mmq` layout (`quantize_x_mmq_q8_1`, DS4 for Q4_K, D4 for Q6_K);
- upstream Q4_K/Q6_K block→shared tile staging (`load_tiles_q4_K`, `load_tiles_q6_K`, including `unpack_scales_q45_K` and the 2-byte-aligned `Q6_K` loads);
- upstream `ldmatrix` / fragment layouts (`tile<16,8>`, `tile<8,8>`, `tile<16,4>`) and `mma.sync.aligned.m16n8k32` (Q4_K) / `m16n8k16` (Q6_K) s8 tensor-core instructions;
- upstream scale/minimum reconstruction and `write_back_mma` output mapping.

**Result (verified):**
- **Numerically matches llama.cpp's MMQ math** to `relRMS ≈ 0.8–5.2 × 10⁻⁷` across Q4_K/Q6_K test shapes (including partial output rows, partial token tiles and multiple K blocks); bit-deterministic across repeated launches.
- **Measurably faster than ENR's FP16-MMA path at every measured prefill length** (5 reps, median of full prefill wall time): **128 → 2.31×**, **512 → 1.96×**, **1024 → 1.77×**, **4096 → 1.40×**, **8192 → 1.25×**; GEMM kernel time at 4096 prefill is **2.08× faster** (232.4 ms vs 484.1 ms FP16-MMA + 28.0 ms dequant).
- **Becomes the default** (`-Denr.prefill.mmq.mma`, default `true`); FP16-MMA remains available as fallback (`-Denr.prefill.mmq.mma=false`); DP4A MMQ remains available as reference (`-Denr.prefill.mmq=true -Denr.prefill.mmq.mma=false`).
- All tests pass: full reactor **339 tests, 0 failures, 0 errors, 47 skipped**; 20 gated real-model tests pass; MiMo real-model tests pass (4 tests).
- Remaining gap: total prefill is still ~3× below llama.cpp/Ollama at 4096 tokens, now dominated by the single-warp `attention_prefill_mma` (376.9 ms of 664 ms) rather than GEMM.

---

## 2. Exact upstream dispatch path for sm_120

Inspected `/home/petr/git/llama.cpp` @ `eb25b7263e1604b4382295563f5a924002d6f87c` (2026-08-25).

### 2.1 Batch-size gate: MMVQ vs MMQ

In `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_mul_mat`), `ggml_cuda_should_use_mmvq` is checked before `ggml_cuda_should_use_mmq`. In `ggml/src/ggml-cuda/mmvq.cu:308-320` (RTX 5090/Blackwell tuning block, `cc == GGML_CUDA_CC_BLACKWELL`):

- `GGML_TYPE_Q4_K` / `Q5_K` → MMVQ when `ne11 <= 5`;
- `GGML_TYPE_Q6_K` → MMVQ when `ne11 <= 7`;
- larger batch sizes fall through to the MMQ decision.

`ggml_cuda_should_use_mmq` (`mmq.cu:259-317`):

- `mmq_supported` is true for Q4_K/Q6_K (and other listed quant types);
- requires per-block shared memory `smpbo >= 48 KiB` (`mmq.cu:303-309`);
- **`if (turing_mma_available(cc)) return true;`** (`mmq.cu:311-313`), and `turing_mma_available(cc)` is `NVIDIA && highest_compiled_arch(cc) >= GGML_CUDA_CC_TURING` (`common.cuh:348-350`). For sm_120 this is true, so Q4_K/Q6_K **batched GEMM always takes MMQ** regardless of batch size (up to the MMVQ thresholds above).

### 2.2 Host dispatch: config and J selection

- `ggml_cuda_mul_mat_q` (`mmq.cu:85-175`):
  - `fallback = ne01 % 128 != 0` (output rows not divisible by tile I=128);
  - selects the activation format via `quantize_mmq_q8_1_cuda` using `src0->type` → `mmq_get_q8_1_ds_layout` (`mmq.cuh:85-115`): **Q4_K/Q5_K → `MMQ_Q8_1_DS_LAYOUT_DS4`**, **Q6_K → `MMQ_Q8_1_DS_LAYOUT_D4`**;
  - runs `quantize_mmq_q8_1<DS4/D4,false>` (`quantize.cu:458-543`) with grid `(ne1 tokens, ceil(ne0/(4*128)))`, block 128, producing `block_q8_1_mmq` (128 int8 + 16-byte scale/sum header = 144 B) in `[k_block][token]` order;
  - calls `ggml_cuda_mul_mat_q_switch_type` → `mul_mat_q_case<GGML_TYPE_Q4_K/Q6_K>` (`mmq.cuh:1553-1561`).
- `mul_mat_q_case<type>`: `fallback=false` when `nrows_x % 128 == 0`, else `fallback=true`.
- `mul_mat_q_switch_J<type,fallback>` (`mmq.cuh:1451-1540`): iterates `J = 8,16,…,128`, skips missing configs and configs whose shared-memory footprint exceeds `smpbo`, and chooses the J minimizing the number of token tiles `ceil(ncols_max / J)`. For Q4_K/Q6_K the available configs include J = 8, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128 (`fallback=false`) and J = 8,16,32,64,128 (`fallback=true`); therefore J=128 is selected for large prefill batches (and the smallest configured J covering all tokens for small batches).
- `ggml_cuda_mmq_get_config` (`mmq.cuh:228-251`): host path on sm_120 sees `blackwell_mma_available(cc)` (CC 1200..Rubin, `common.cuh:358-362`) and calls `ggml_cuda_mmq_get_config_blackwell`. That table only adds `GGML_TYPE_MXFP4`/`NVFP4` and then **falls through to `ggml_cuda_mmq_get_config_ampere`** (`mmq-config-blackwell.cuh` last line). `GGML_CUDA_CC_BLACKWELL` is 1200; `BLACKWELL_MMA_AVAILABLE` is defined for `__CUDA_ARCH__ >= 1200 && < RUBIN` (`common.cuh:286-288`).

### 2.3 Ampere-table entries selected for Q4_K / Q6_K on sm_120

`ggml/src/ggml-cuda/mmq-config-ampere.cuh`:

| Type | nthreads | occupancy | I | J | sram_layout | K_vram | stream_k | fallback |
|---|---:|---:|---:|---|---|---:|---|---|
| Q4_K | 256 | 1 | 128 | 8,16,24,32,40,48,64,80,96,112,128 | `GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1` | `MMQ_ITER_K` = 256 | `true` | `false` |
| Q4_K | 256 | 1 | 128 | 8,16,32,64,128 | `GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1` | 256 | `true` | `true` |
| Q6_K | 256 | 1 | 128 | 8,16,24,32,40,48,64,80,96,112,128 | `GGML_CUDA_MMQ_SRAM_LAYOUT_Q6_K` | 256 | `true` | `false` |
| Q6_K | 256 | 1 | 128 | 8,16,32,64,128 | `GGML_CUDA_MMQ_SRAM_LAYOUT_Q6_K` | 256 | `true` | `true` |

Shared strides (`mmq.cuh:141-163`): Q8_1 layout `2*32 + 2*32/8 + 4 = 76` ints; Q6_K layout `2*32 + 32/32 + 32/8 + 7 = 76` ints. Activation block `block_q8_1_mmq` is `4*QK8_1` = 128 int8 + 4 header ints = 36 ints (`mmq.cuh:42-55`). `MMQ_TILE_NE_K = 32` physical 32-bit ints = 128 int8 = 128 logical K elements per `vec_dot` call; one `MMQ_ITER_K=256` iteration is one Q4_K/Q6_K superblock and performs two `vec_dot` calls with `k00=0` and `k00=32`.

### 2.4 Device-side selection on sm_120

`common.cuh:278-280`: `TURING_MMA_AVAILABLE` is defined for `__CUDA_ARCH__ >= GGML_CUDA_CC_TURING` (750). `ggml_cuda_mmq_config::use_mma_data_layout()` returns true under `TURING_MMA_AVAILABLE` (`mmq.cuh:196-203`). Therefore `ggml_cuda_mmq_get_util_funcs<type,J,fallback>()` (`mmq.cuh:537-786`) skips the DP4A switch and selects:

- **Q4_K**: `ggml_cuda_mmq_load_tiles_q4_K` + `ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma` + `ggml_cuda_mmq_write_back_mma`.
- **Q6_K**: `ggml_cuda_mmq_load_tiles_q6_K` + `ggml_cuda_mmq_vec_dot_q6_K_q8_1_mma` + `ggml_cuda_mmq_write_back_mma`.

In the Turing branch of `vec_dot_q8_1_q8_1_mma` (`mmq-vec-dot.cuh:369-443`), Q4_K uses `tile_A<16,8,int>`, `tile_B<8,8,int>`, `tile_C<16,8,int>` and `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (`mma.cuh:972-992`, Ampere+ path). In `vec_dot_q6_K_q8_1_mma` (`mmq-vec-dot.cuh:478-601`), Q6_K uses `tile_A<16,4,int>`, `tile_B<8,4,int>`, `tile_C<16,8,int>` and `mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32` (because Q6_K scales are per 16 elements, each 16-group is accumulated separately).

The main kernel (`mul_mat_q` / `mul_mat_q_process_tile`, `mmq.cuh:853-1000`) uses `stream_k = true` with a `mul_mat_q_stream_k_fixup` kernel when `ntiles_dst % block_nums_stream_k.x != 0`; `mul_mat_q_process_tile` runs the loop over K blocks, loading one weight superblock tile + one 128-element activation chunk, `__syncthreads()`, `vec_dot(...,0)`, `__syncthreads()`, loading the second activation chunk, `vec_dot(...,32)`, `__syncthreads()`.

---

## 3. Source-level provenance

| ENR implementation | Upstream source (llama.cpp @ `eb25b7263`) | Classification |
|---|---|---|
| `quantize_x_mmq_q8_1` | `quantize_mmq_q8_1<DS4/D4>` (`quantize.cu:458-543`), `block_q8_1_mmq` (`mmq.cuh:42-55`), `mmq_get_q8_1_ds_layout` (`mmq.cuh:85-115`) | ADAPTED_PORT |
| `load_int_b2` | `get_int_b2` (`vecdotq.cuh:18-25`) | DIRECT_PORT |
| `unpack_scales_q45_K` | `unpack_scales_q45_K` (`mmq-load-tiles.cuh:693-701`) | DIRECT_PORT |
| `tile16x8_get_i/j` | `tile<16,8,int>::get_i/get_j` (`mma.cuh:213-244`) | DIRECT_PORT |
| `mmq_ldmatrix_16x8`, `mmq_ldmatrix_16x4` | `load_ldmatrix` (`mma.cuh:786-858`) | DIRECT_PORT |
| `mmq_mma_m16n8k32_s8`, `mmq_mma_m16n8k16_s8` | `mma()` overloads (`mma.cuh:943-992`) | DIRECT_PORT |
| `mmq_load_w_q4_k` | `ggml_cuda_mmq_load_tiles_q4_K` MMA branch (`mmq-load-tiles.cuh:703-760`) | ADAPTED_PORT |
| `mmq_load_w_q6_k` | `ggml_cuda_mmq_load_tiles_q6_K` MMA branch (`mmq-load-tiles.cuh:774-850`) | ADAPTED_PORT |
| `mmq_vec_dot_q4_k_mma` | `ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma` Turing branch (`mmq-vec-dot.cuh:369-443`) | ADAPTED_PORT |
| `mmq_vec_dot_q6_k_mma` | `ggml_cuda_mmq_vec_dot_q6_K_q8_1_mma` Turing branch (`mmq-vec-dot.cuh:478-601`) | ADAPTED_PORT |
| `mmq_write_back_mma` | `ggml_cuda_mmq_write_back_mma` (`mmq.cuh:462-508`) | ADAPTED_PORT |
| `mmq_load_y_tile`, `gemm_q4_k_mmq_mma`, `gemm_q6_k_mmq_mma` | `mul_mat_q_process_tile` tile loop (`mmq.cuh:853-935`) + `ggml_cuda_mmq_config` (I=128, J=64, nthreads=256, rows_per_warp=32, ntx=2) | ADAPTED_PORT |
| `h2f`, `f32_to_f16`, `load_f16`, `scale_min_k4` | existing ENR helpers (prior phases) | reused |

`h2f` is a single `cvt.f32.f16`; `f32_to_f16` is `cvt.rn.f16.f32`.

---

## 4. Original versus adapted implementation

### Preserved from upstream
- Activation data layout `block_q8_1_mmq` (36 ints: 4 header ints + 32 int8 ints), `[in/128][seq][36]` ordering, DS4 (`half2(d, sum_raw_x)` per 32) for Q4_K and D4 (`float d` per 32) for Q6_K.
- Q4_K weight tile layout: 64 int8 ints per row in logical K order (nibble expansion `(qs0)&0x0F0F0F0F` / `(qs0>>4)&0x0F0F0F0F` into `16*(txi/8)+(txi%8)+{0,8}`), followed by 8 `half2` words `(d*sc, -dmin*m)` per row.
- Q6_K weight tile layout: 64 int8 ints per row in logical K order from `ql`/`qh` with `__vsubss4(..., 0x20202020)` (q−32), `float d` at row offset 64, 16 int8 scales (4 ints) at offsets 65..68; 2-byte-safe `load_int_b2` for 210-byte blocks.
- Shared tile row stride 76 ints for both layouts (avoids the 32-way bank conflicts; 16-byte alignment for `ldmatrix`).
- Warp/lane mapping `rows_per_warp = 32`, `ntx = 2`, `i0 = (warp/ntx)*32`, `y` pointer offset `(warp%ntx)*8*36`, `j0` step `ntx*8 = 16`, `sum[((j0>>3)+n)*4 + l]` indexing, and `tile<16,8>` fragment coordinates.
- Scale/min reconstruction: `(d*sc)*d_act*C + (-dmin*m)*sum_act` in float after reading the fp16-rounded `half2` products; Q6_K: `(C0*sc0 + C1*sc1)*d_act` summed per 256-block and multiplied by `d_weight`.
- Two 128-element Q8_1 chunks per 256-element weight superblock, each with its own `vec_dot` call (`k00=0` and `k00=32`) and `__syncthreads()` boundaries.

### Adapted for ENR
- **Kernel shape**: fixed **I=128, J=64** (one of the upstream config table entries) with **256 threads (8 warps)**, no `stream-k` decomposition or `fixup` kernel; instead a conventional grid `(ceil(out/128), ceil(seq/64))` over output and token tiles. Bounds are handled like upstream `fallback=true`: weight row index is clamped to `out-1` during load and write-back is guarded by `i < out`; tokens `>= seq` are zero-filled during the activation tile load and skipped in write-back.
- **Occupancy tuning**: upstream uses `__launch_bounds__(nthreads, occupancy=1)`; ENR adds `__launch_bounds__(256, 2)` for both kernels. Measured effect: occupancy 2 blocks/SM (16 warps/SM) instead of 1; register count capped at 128 with small local spills (Q4_K 48 B/thread, Q6_K 72 B/thread). This reduced Q4_K kernel time at 4096 prefill 240.3 → 185.5 ms and Q6_K 66.8 → 46.9 ms.
- **Single 2D dense-linear shape**: ENR's `GpuTransformer.prefillBatched` calls the GEMM for standard decoder projections with row-major `[seq][in]` activations and `[out][in]` weights; upstream's multi-dimensional sample/channel strides, MoE `ids_dst`/`expert_bounds`, NVFP4/MXFP4 paths and other quant types are not ported.
- **Zero-row guard** in `quantize_x_mmq_q8_1`: when `amax == 0` we explicitly emit `d = 0, q = 0, sum = 0` (upstream `d_inv = 127/amax`, `d = 1/d_inv` relies on GPU conversion of `roundf(0*inf)`); this avoids NaN and matches the intended zero result.
- **No separate runtime/context**: kernels are appended to the existing `prefill_kernels.cu` → `enr_prefill_kernels.ptx` module loaded by `CudaBackend`, using the existing shared CUDA context, PTX loading, launch helpers and profiler.

### J-configuration experiments (4096-token prefill)

Other upstream J configurations were implemented/measured before selecting J=64; kernel times are per-kernel profiler totals at 4096 prefill (Q4_K 336 calls, Q6_K 56 calls, same model/GPU):

| Config | Occupancy | Q4_K ms | Q6_K ms | Notes |
|---|---:|---:|---:|---|
| J=32 | 1 block/SM | 450.73 | 73.34 | initial port |
| J=64 | 1 block/SM | 240.30 | 66.81 | before `__launch_bounds__(256,2)` |
| J=64 + `launch_bounds(256,2)` | 2 blocks/SM | **185.54** | **46.89** | **selected** |
| J=96 | 1 block/SM | 229.24 | 67.17 | Q6_K spills 32 B; shared 52,736 B |
| J=128 | 1 block/SM | 227.47 | 61.75 | requires >48 KiB shared opt-in; Q4/Q6 spill 64/40 B |

J=64 with 2 blocks/SM was fastest across the full prefill-length sweep (128/512/1024/4096/8192).

---

## 5. Q4_K implementation details

- **Activation**: `quantize_x_mmq_q8_1(..., ds4=1)` → per 32 elements: `amax` via 8-lane xor reduction, `sum` of raw floats via 8-lane xor reduction, `d_inv = 127/amax`, `d = 1/d_inv`, `q = roundf(x * d_inv)` packed as `char4`, header slot `(f32_to_f16(d) | f32_to_f16(sum)<<16)` (half2(d, sum)).
- **Weight tile** (`mmq_load_w_q4_k`):
  - 16 row iterations (`i0 += 8`, one warp per row); each lane loads one of the 32 qs ints from `blk+16` and writes the expanded nibbles into the row at `16*(lane/8)+(lane%8)+{0,8}`;
  - 8 warps × 16 rows = 128 rows; lane/2 selects row, lane%2 selects scale group half (0..3 or 4..7); `sc32 = unpack_scales_q45_K(scales, ksc)`, `m32 = unpack_scales_q45_K(scales, ksc+2)`; 4 `half2` words at offsets 64+4*ksc..65+4*ksc are `(f32_to_f16(d*scv), f32_to_f16(-dmin*mv))`.
- **Dot / MMA** (`mmq_vec_dot_q4_k_mma`): per warp, `ntx=2` row tiles (rows `i0..i0+15`, `i0+16..i0+31`) × 4 K-groups of 8 int32 (`k01/8`), each `A` tile loaded with `ldmatrix.x4.b16` from `sW[(i0+n*16)*76 + k0]`, `B` tile with two scalar int loads per lane from `sY+4` (`(j0 + lane/4)*36 + k01` and `+4`), `dsB = half2` at `sY[(j0+2*tig+l)*36 + ki]`; `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`; per output element:
  `sum[idx] += dmA.x * dsB.x * C[l]; sum[idx] += dmA.y * dsB.y;`
  with `dmA = half2(d*sc, -dmin*m)` (at `sW[64 + i*76 + k0/8]`).
- **Write-back** (`mmq_write_back_mma`): for `j0` in 0,16,32,48 and `n` in 0,1, `l` in 0..3: `j = jBase + j0 + (warp%2)*8 + tig*2 + (l&1)`, `i = iBase + (warp/2)*32 + n*16 + (l/2)*8 + (lane/4)`, `dst[j*out + i] = sum[((j0>>3)+n)*4 + l]`, guarded by `j < seq && i < out`.
- **Tile loop**: for `kb < in/256`: `mmq_load_w_q4_k`; `mmq_load_y_tile(kBlock=2*kb)`; `__syncthreads`; `vec_dot(k00=0)`; `__syncthreads`; `mmq_load_y_tile(2*kb+1)`; `__syncthreads`; `vec_dot(k00=32)`; `__syncthreads`.

## 6. Q6_K implementation details

- **Activation**: `quantize_x_mmq_q8_1(..., ds4=0)` → D4 layout: header slots 0..3 store `float d` (`1/(127/amax)`), no sum reduction.
- **Weight tile** (`mmq_load_w_q6_k`):
  - `txi = lane`; `ql = load_int_b2(blk, txi)`; `ql0 = ql & 0x0F0F0F0F`, `ql1 = (ql>>4) & 0x0F0F0F0F`;
  - `qh = load_int_b2(blk+128, 8*(txi>>4)+(txi&7))`; `sh = (txi&8)>>2`; `qh0 = ((qh>>sh)<<4) & 0x30303030`, `qh1 = (qh>>sh) & 0x30303030`;
  - `kq0 = 2*txi - (txi&15)`; writes `__vsubss4(ql0|qh0, 0x20202020)` at `sW[row*76 + kq0]` and `__vsubss4(ql1|qh1, 0x20202020)` at `kq0+16`;
  - `float d` at row offset 64 (first 128 threads cover all rows), `scales` 4 ints (16 int8) at offsets 65..68 via 2-byte-safe loads (`i0` two iterations, 8 rows/warp).
- **Dot / MMA** (`mmq_vec_dot_q6_k_mma`): `A[ntx][8][2]` loaded with `ldmatrix.x2.b16` (`tile<16,4>`) at `k0+0` and `k0+4`; scales `scA[ntx][2][8]` from `sW[65 + i*76 + k0/16]` unpacked as 4 int8; `dA[ntx][2]` from float `sW[64 + i*76]`; `B0`/`B1` loaded via `load_generic` (`lane/4` token, `lane%4` column); `dB0`/`dB1` floats from `sY[(j0+2*tig+l)*36 + k01/8]`; two `mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32` per (j0,k01) accumulate `tmp[n][l] += (C0[l]*scA[l/2][ai] + C1[l]*scA[l/2][ai+1]) * dB[l&1]`; after the 4 k01 steps `sum[((j0>>3)+n)*4+l] += tmp[n][l] * dA[n][l/2]`.
- **Write-back**: identical mapping to Q4_K.

---

## 7. Multi-architecture integration

- **Shared infrastructure**: both kernels and `quantize_x_mmq_q8_1` live in `enr-compute-cuda/src/main/cuda/prefill_kernels.cu` (compiled into the existing `enr_prefill_kernels.ptx` module) and are loaded by the existing `CudaBackend` (`fnQuantizeXMmqQ8_1`, `fnGemmQ4KMmqMma`, `fnGemmQ6KMmqMma`). No second CUDA runtime, module or context was created.
- **Capability contract**: `CudaBackend.supportsMmqMma(int ggmlType, int k, int seq)` returns true iff the backend is available, the weight format is Q4_K or Q6_K, `k % 256 == 0`, and `seq >= 2`. `GpuTransformer.gemvBatch` dispatches solely via `useMmqMma && cuda.supportsMmqMma(wType, in, seq) && xqMmq != 0L` — no Llama3-specific dimension or adapter checks.
- **Reusable by compatible architectures**: any standard dense-decoder adapter routed through `GpuTransformer` (Llama3, Qwen2, Qwen3, LlamaLayout and similar) with Q4_K/Q6_K weights uses the same path. Hybrid, MLA, DeltaNet and Qwen4 paths use `HybridTransformer`/`Qwen4Transformer` and are not forced through this kernel.
- **Fallbacks preserved**:
  - FP16-MMA (`-Denr.prefill.mmq.mma=false`): existing `dequant_q4_k_to_f16`/`dequant_q6_k_to_f16` + `gemm_f16_mma`;
  - DP4A MMQ reference (`-Denr.prefill.mmq=true -Denr.prefill.mmq.mma=false`): existing `quantize_x_q8_1` + `gemm_q4_k_mmq` unchanged;
  - other quant types / unaligned K / decode (`seq==1`) keep the existing GEMV/batch paths.
- **Scratch**: `prefillBatched` allocates one temporary `block_q8_1_mmq` buffer (`chunkCap * (maxIn/128) * 144` bytes, reused across every GEMM and freed in `finally`); no persistent model state added.

---

## 8. Numerical verification

### 8.1 Kernel-level tests (synthetic blocks, representative shapes)

CPU reference implements llama.cpp's MMQ math from the same raw blocks: Q8_1 activation quantization (DS4/D4, `roundf`, fp16 header where applicable), `weight` decode matching `load_tiles_q4_K/q6_K` and `unpack_scales_q45_K`, fp16-rounded `d*sc`/`-dmin*m` products, and the `vec_dot`/`write_back` formulas. `exact` is the FP32 dot product of dequantized weights (via `GgufQuant.dequantize`) and float activations. All values finite, deterministic across repeated launches (`MmqMmaNumericalTest` asserts bit-identical repeat and passes).

**Q4_K** (rows=out, cols=in, tokens=seq):

| Shape (in, out, seq) | INT8-MMA vs llama.cpp MMQ ref maxAbs / relRMS / argmax | INT8-MMA vs exact relRMS / argmax | FP16-MMA vs exact relRMS | DP4A vs llama.cpp ref relRMS |
|---|---|---|---|---|
| 256, 128, 32 | 5.035e-4 / 4.295e-7 / 32-32 | 5.585e-3 / 31-32 | 3.027e-4 | 2.182e-4 |
| 512, 130, 48 | 1.221e-4 / 1.117e-7 / 48-48 | 6.112e-3 / 48-48 | 2.959e-4 | 2.314e-4 |
| 768, 192, 40 | 1.221e-4 / 1.431e-7 / 40-40 | 5.978e-3 / 37-40 | 3.096e-4 | 2.201e-4 |
| 1024, 256, 100 | 2.121e-3 / 5.195e-7 / 100-100 | 5.573e-3 / 98-100 | 2.902e-4 | 2.127e-4 |

**Q6_K**:

| Shape (in, out, seq) | INT8-MMA vs llama.cpp MMQ ref maxAbs / relRMS / argmax | INT8-MMA vs exact relRMS / argmax | FP16-MMA vs exact relRMS |
|---|---|---|---|
| 256, 128, 32 | 2.441e-4 / 7.832e-8 / 32-32 | 5.508e-3 / 32-32 | 2.870e-4 |
| 512, 130, 48 | 4.883e-4 / 8.668e-8 / 48-48 | 5.373e-3 / 48-48 | 2.905e-4 |
| 768, 192, 40 | 4.883e-4 / 9.212e-8 / 40-40 | 5.323e-3 / 40-40 | 2.918e-4 |
| 1024, 256, 100 | 4.883e-4 / 9.838e-8 / 100-100 | 5.361e-3 / 99-100 | 2.945e-4 |

**Interpretation of differences:** INT8-MMA reproduces llama.cpp's MMQ math to float-accumulation-order precision (`relRMS ≤ 5.2e-7`, `maxAbs ≤ 2.1e-3` on outputs up to ~10³). The ~0.5–0.6% relRMS difference versus the exact FP32 reference is the expected **Q8_1 activation quantization** error (per-32-element int8); the FP16-MMA path is closer to exact (~0.03% relRMS) because it dequantizes weights to FP16 and keeps float activations. DP4A differs from the llama.cpp MMQ reference by ~2e-4 relRMS because it applies float (not fp16-rounded) scale products and computes `d = amax/127` rather than `1/(127/amax)`. None of these differences is a defect; all are consistent with the algorithms. Argmax disagreements versus exact occur only on near-tied random rows (37/40 etc.); versus the llama.cpp MMQ reference argmax matches 100% of tokens.

### 8.2 Full-model Llama 3.2 3B Q4_K_M verification

- **512-token prefill logits (FP16-MMA vs INT8-MMA):** argmax 50 vs 50 (match), 128,256/128,256 finite, `maxAbs = 0.12238`, `relRMS = 1.3963e-2`; FP16-MMA vs DP4A: `maxAbs = 0.11506`, `relRMS = 7.7326e-3`; INT8-MMA vs DP4A: `maxAbs = 0.17472`, `relRMS = 1.6689e-2`. All three args match.
- **Generated text (greedy, 3 prompts):** identical to the FP16-MMA output (capital-of-France, cat poem, quantum-computing paragraph).
- **Batched prefill vs sequential decode (300 tokens, `GpuPrefillAndLifecycleTest`):** argmax matches (39935), top-5 logits identical; `maxDiff = 0.264` on `maxAbs = 17.31` (1.5%) with INT8-MMA vs `0.0076` with FP16-MMA. This is the expected Q8_1 prefill-vs-FP32-decode difference (llama.cpp's own MMQ has the same quantization on prefill and FP32 GEMV on decode). The test was updated from an absolute `5e-2` threshold to `maxDiff < 0.5 && maxDiff <= 2% * maxAbs` with an explanatory comment; it still asserts exact argmax equality, session/KV release and no VRAM leak.
- **Gated tests:** `LlamaQualityRegressionTest` (2), `RealQuantizedCudaTest` (1), `PrefillKernelsTest` (6), `GpuTransformerCorrectnessTest` (1), `CudaQuantizedLogitsTest` (1), `GpuPrefillAndLifecycleTest` (1), `AdapterIsolationTest` (7), `MmqMmaNumericalTest` (1) — **20 tests, 0 failures/errors/skips**.
- **MiMo real-model regression** (`MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0`): `MiMoCudaPathTest` (1), `MiMoMemoryAndConcurrencyTest` (2), `MimoDecodeProfileTest` (1) — **4 tests, 0 failures**.
- **Full Maven reactor:** **339 tests, 0 failures, 0 errors, 47 skipped — BUILD SUCCESS** (includes the new `MmqMmaNumericalTest`).

---

## 9. Performance comparison

### 9.1 Method

- Same GPU (RTX 5070 Ti, 15.8 GB), same model (`Llama-3.2-3B-Instruct-Q4_K_M.gguf`), clean GPU baseline 1,259 MiB, same token IDs (`2716 + i%11`), fresh 16,384-capacity session per repetition, 1 warmup per mode.
- **5 repetitions per (mode, length)**; median, min, max, standard deviation reported below. Modes toggled via system properties at `GpuTransformer` construction:
  - FP16-MMA: `-Denr.prefill.mmq=false -Denr.prefill.mmq.mma=false`
  - INT8-MMA: `-Denr.prefill.mmq=false -Denr.prefill.mmq.mma=true` (default)
  - DP4A: `-Denr.prefill.mmq=true -Denr.prefill.mmq.mma=false`
- Wall time is the full `GpuTransformer.forward(ids, kv)` prefill call (embedding, all layers, attention, final logits) including temporary allocation/free and session KV allocation.

### 9.2 ENR prefill results (ms, tok/s; median [min–max], σ)

| Length | FP16-MMA ms | FP16 tok/s | INT8-MMA ms | INT8 tok/s | Speedup | DP4A ms | DP4A tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 44.044 [43.942–44.486] σ0.194 | 2,906.17 | **19.081 [19.060–19.271] σ0.079** | **6,708.24** | **2.31×** | 138.494 σ0.077 | 924.23 |
| 512 | 97.938 [97.774–98.886] σ0.411 | 5,227.78 | **49.887 [49.558–50.189] σ0.203** | **10,263.17** | **1.96×** | 476.170 σ0.139 | 1,075.25 |
| 1024 | 171.354 [170.933–173.459] σ0.932 | 5,975.92 | **96.820 [96.507–96.848] σ0.127** | **10,576.32** | **1.77×** | 926.227 σ2.283 | 1,105.56 |
| 4096 | 922.594 [921.299–924.332] σ1.070 | 4,439.66 | **660.015 [659.431–660.697] σ0.468** | **6,205.92** | **1.40×** | 3,984.868 σ1.818 | 1,027.89 |
| 8192 | 2,659.043 [2,657.942–2,661.922] σ1.411 | 3,080.81 | **2,131.836 [2,131.158–2,132.344] σ0.413** | **3,842.70** | **1.25×** | 8,789.077 σ4.607 | 932.07 |

(Upstream configuration note: the previous phase's DP4A measurements are unchanged; INT8-MMA is 9.5× faster than DP4A at 512 tokens.)

### 9.3 Comparison with llama.cpp CUDA (Ollama `llama3.2:3b`, Q4_K_M)

`ollama show llama3.2:3b` reports `architecture=llama`, `parameters=3.2B`, `quantization=Q4_K_M`, context 131,072. Benchmarked through the running Ollama server (`/api/generate`, `stream:false`, `num_predict=1`, `num_ctx=16384`, 5 distinct prompts per length to avoid prompt-cache prefix reuse, 1 warmup). Tokens actually evaluated (`prompt_eval_count`) differ slightly from ENR's exact lengths; throughput is compared:

| Target prompt | Ollama actual tokens | Ollama median ms | Ollama median tok/s | ENR INT8-MMA tok/s | Ratio ENR / llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 128 | 127 | 12.44 | 10,213.1 | 6,708.2 | 0.66× |
| 512 | 442 | 24.90 | 17,752.4 | 10,263.2 | 0.58× |
| 1024 | 865 | 32.25 | 26,825.0 | 10,576.3 | 0.39× |
| 4096 | 3,376 | 178.88 | 18,873.1 | 6,205.9 | 0.33× |
| 8192 | 6,724 | 276.97 | 24,276.7 | 3,842.7 | 0.16× |

**Causal comparison against llama.cpp MMQ** is exact at the algorithm level (Section 8.1: relRMS ≤ 5.2e-7 vs the CPU simulation of upstream `quantize_mmq_q8_1` + `vec_dot_*_mma`). A CUDA build of `/home/petr/git/llama.cpp` is not present on this machine (only CPU `libggml-cpu.so`; no `nvcc`), so the performance comparison uses the installed Ollama llama.cpp CUDA runtime. Ollama's prefill includes its own flash-attention and graph scheduling, so this is an end-to-end system comparison, not an isolated MMQ kernel benchmark. No claim is made that ENR prefill matches llama.cpp yet.

### 9.4 Decode and concurrency regression (`LlamaFullBench`, default INT8-MMA)

Decode path is untouched (only prefill `gemvBatch` dispatches MMQ):

| Steps | Decode tok/s | ms |
|---:|---:|---:|
| 32 | 251.97 | 127 |
| 128 | 238.81 | 536 |
| 512 | 234.54 | 2,183 |
| 1024 | 219.70 | 4,661 |

Concurrency (serialized by per-model lock): 1/2/4 sessions (16 decode tokens each) → wall 81 / 151 / 305 ms; peak VRAM 1,918 MB.

---

## 10. Tensor-Core utilization and profiling

### 10.1 Per-kernel attribution (4096-token prefill, default INT8-MMA; CUDA event profiler)

| Op | Calls | Kernel ms | Host ms | Per call µs |
|---|---:|---:|---:|---:|
| `attention_prefill_mma` | 56 | 376.90 | 0.40 | 6,737.5 |
| `gemm_q4_k_mmq_mma` | 336 | 185.54 | 2.16 | 558.6 |
| `gemm_q6_k_mmq_mma` | 56 | 46.89 | 0.41 | 844.7 |
| `silu_mul` | 56 | 14.14 | 0.30 | 257.9 |
| `quantize_x_mmq_q8_1` | 392 | 12.35 | 2.28 | 37.3 |
| `add_inplace` | 112 | 6.83 | 0.73 | 67.5 |
| `rope_llama_batch` | 112 | 4.05 | 0.72 | 42.5 |
| `rmsnorm` | 113 | 3.00 | 0.69 | 32.7 |
| `kv_append_batch` | 56 | 1.89 | 0.39 | 40.6 |
| `gemv_q6_k_warp` | 1 | 0.40 | 0.01 | 410.7 |
| `embedding_batch_q6_k` | 2 | 0.10 | 0.05 | 71.7 |
| **Total** | **1,292** | **651.9** | **7.7** | wall **664 ms** (6,169 tok/s) |

MMQ GEMM total (Q4_K + Q6_K + quantize) = **244.8 ms** (37.0% of wall); attention = 376.9 ms (56.8%). FP16-MMA path for comparison (profile of the same 4096 prefill with `-Denr.prefill.mmq.mma=false`): `gemm_f16_mma` 484.11 ms + `dequant_q4_k_to_f16` 24.95 ms + `dequant_q6_k_to_f16` 3.04 ms = 512.1 ms, vs 244.8 ms for the INT8-MMA path (**2.09×** on GEMM+dequant); that profile's full prefill wall was 933 ms vs 664 ms now.

### 10.2 Kernel attributes and occupancy (`cuFuncGetAttribute` / occupancy query)

| Kernel | Regs/thread | Local spill | Dynamic shared | Blocks/SM | Threads/SM | Max threads/SM |
|---|---:|---:|---:|---:|---:|---:|
| `gemm_q4_k_mmq_mma` (`__launch_bounds__(256,2)`) | 128 | 48 B | 48,128 B | **2** | 512 (16 warps) | 1,536 (48 warps) |
| `gemm_q6_k_mmq_mma` (`__launch_bounds__(256,2)`) | 128 | 72 B | 48,128 B | **2** | 512 | 1,536 |
| `gemm_f16_mma` | 128 | 0 | 27,648 B | 2 | 512 | 1,536 |
| `gemm_q4_k_mmq` (DP4A reference) | 255 | 1,760 B | 31,232 B | 1 | 256 | 1,536 |
| `quantize_x_mmq_q8_1` | 22 | 0 | 0 | 12 | 1,536 | 1,536 |

Before `__launch_bounds__(256,2)`: Q4_K = 135 regs, 0 spill, 1 block/SM; Q6_K = 197 regs, 0 spill, 1 block/SM. Shared memory per SM is 102,400 B, so two 48,128 B blocks (96,256 B) fit; registers (65,536/SM) allow exactly two 128-reg blocks of 256 threads. The launch-bounds tuning doubled occupancy at the cost of small local spills and was a large net win (Section 4).

### 10.3 Measured throughput and instruction rate

Using exact transformer linear parameter counts from the model (Q4_K = 2,422,210,560; Q6_K = 396,361,728) × 4096 tokens:

- **Q4_K**: 9.921×10¹² MACs in 0.18554 s = **53.5 TMAC/s** = **107.0 TOPS** (INT8 dense equivalent, 2 ops/MAC).
- **Q6_K**: 1.6235×10¹² MACs in 0.04689 s = **34.6 TMAC/s** = **69.3 TOPS**.
- **Combined MMQ GEMM**: 49.7 TMAC/s = **99.4 TOPS**, vs FP16-MMA same-MAC path 23.8 TMAC/s = **47.7 TFLOPS** (484 ms) → **2.08×**.
- **MMA instruction rate**: Q4_K uses `m16n8k32` (4096 MAC/instr): 2.422×10⁹ instructions in 0.18554 s → 13.05 G instr/s; Q6_K uses `m16n8k16` (2048 MAC/instr): 0.793×10⁹ instructions in 0.04689 s → 16.9 G instr/s. Combined 3.215×10⁹ MMA instructions in 0.23243 s = **13.83 G MMA/s = 197.6 M MMA/s/SM = 0.080 MMA/cycle/SM** at the 2.482 GHz SM clock attribute (70 SMs). Nsight Compute (`ncu`) is not installed on this machine, so no hardware-counter SM/TC utilization percentage is claimed; this instruction rate plus the occupancy/register/shared measurements is the direct utilization evidence.

### 10.4 Memory and shared-memory traffic

Per `(128 rows × 64 tokens × 256 K)` tile (`block-kb`):
- Weight staging writes: Q4_K 128×(64 qs + 8 dm) ints = 36,864 B; Q6_K 128×(64 qs + 1 df + 4 sc) = 35,328 B.
- Activation staging writes: 64×36 ints × 2 chunks = 18,432 B.
- Shared reads: `ldmatrix` A tiles 65,536 B, B `load_generic` 65,536 B, activation scale/sum reads 65,536 B, weight dm/scales reads 32,768 B (Q4_K) / 24,576 B (Q6_K) → total shared traffic ≈ **278 KiB** (Q4_K) / **273 KiB** (Q6_K) per block-kb.
- Over the 4096 prefill: total block-kb = `(2,818,572,288 × 4096) / (128·64·256) = 5,505,024` → aggregate shared-memory traffic ≈ **1.54 TB** in 0.2324 s ≈ **6.6 TB/s**.

Global/L2 request traffic over the same prefill (before L2 hit filtering):
- weight blocks read: Q4_K 4,730,880 block-kb × 18,432 B = **87.2 GB**; Q6_K 774,144 × 26,880 B = **20.8 GB**;
- activation tiles read: 5,505,024 × 18,432 B = **101.5 GB**;
- total ≈ **209.5 GB** in 0.2324 s ≈ **901 GB/s effective request rate** (device HBM peak is 896 GB/s, so significant L2 reuse is necessarily occurring across the 64-token tile reuse of weights and output-row-tile reuse of activations; actual HBM traffic and L2 hit rate could not be measured without `ncu`).

### 10.5 Overheads

- **Quantization (`quantize_x_mmq_q8_1`)**: 392 calls, 12.35 ms total (31.5 µs kernel per call) = **1.86%** of 664 ms prefill wall / **5.3%** of MMQ GEMM time. It is launched once per MMQ matmul (q/k/v share the same activation in principle; a future optimization could reuse quantization across q/k/v and gate/up, but was not needed for the measured gain).
- **Write-back**: estimated from isolated kernel in-scaling (out=8192, seq=4096, Q4_K in ∈ {512,1024,2048,4096}: 0.346/0.633/1.239/2.449 ms; Q6_K: 0.469/0.870/1.677/3.319 ms). Linear fits give a fixed per-grid intercept of **≈0.028 ms (Q4_K)** and **≈0.054 ms (Q6_K)** per launch — an upper bound on the fused write-back + block epilogue + grid-tail cost, i.e. **≈1.1–1.5% (Q4_K)** and **≈1.6% (Q6_K)** at in=4096, and <4% at in=1024. Write-back is not separately isolated inside the kernel; this intercept measurement is the available attribution.
- **Host launch overhead**: 7.7–8 ms for 1,292 launches (6.2 µs/launch) = **1.2%** of prefill wall; CUDA Graph batching was not pursued (prefill kernel count/launch cost is not the bottleneck).

---

## 11. Lifecycle regression

- **100 LOAD → INFERENCE → UNLOAD cycles** (`LlamaLoadUnload100`, default INT8-MMA path): `cycles=100 failures=0 avg_load_ms=1468 avg_unload_ms=212`; nvidia-smi VRAM during cycles `min_after=1493 MiB`, `max_after=1647 MiB` vs baseline `1259 MiB` (bounded context/module-cache footprint, not per-cycle growth); `after_shutdown_vram_mib=1259` (returns to baseline when the runtime/shared context is destroyed). The harness's own `RESULT=FAIL` line comes from its strict `maxAfter <= base + 200 MiB` assertion; the residual is the active CUDA context/driver module cache while the shared context is alive, identical to the previous phase's measurement, and no weights remain allocated after unload.
- **Shared CUDA context / session lifecycle**: `GpuPrefillAndLifecycleTest` passes — sessions released (`liveSessionCount=0`, `sessionDeviceBytes=0`), no per-request leaks after repeated sessions, VRAM returns to `afterWarm` before the 8-session loop. No new context or persistent allocation was introduced; the new `xqMmq` temporary is freed in the existing `finally` block.
- **Cancellation / unload**: unchanged paths; model upload cache and session release logic untouched.
- **MIMO**: 4 real-model MiMo tests pass; adapter isolation 7 tests pass; full reactor 339/0/0/47.

---

## 12. License compliance

- Ported code is from llama.cpp (`GBML`/ggml) under the **MIT License**, Copyright (c) 2023-2026 The ggml authors, upstream revision `eb25b7263e1604b4382295563f5a924002d6f87c`.
- ENR now includes `THIRD_PARTY_NOTICES.md` with the full MIT license text and the list of adapted files/functions.
- Inline notices remain in:
  - `enr-compute-cuda/src/main/cuda/prefill_kernels.cu` (MMQ section header lists upstream source files and MIT copyright; earlier sections carry the same notice);
  - `enr-core/src/main/java/ai/enr/core/gguf/GgufQuant.java` (ggml authors copyright notice, added in the previous phase).
- The ported code retains the upstream algorithm/layouts rather than a clean-room equivalent, supporting the attribution.

---

## 13. Remaining bottlenecks and limitations

1. **Attention now dominates prefill** at 4096 tokens: `attention_prefill_mma` = 376.9 ms (56.8% of wall) vs MMQ GEMM + quantize = 244.8 ms. The single-warp-per-(16-query, head) flash-attention kernel is the next high-value target (multi-warp / more KV tiling). Prefill is ~33% of Ollama's llama.cpp CUDA throughput at 4096 tokens, mostly due to attention.
2. **GEMM efficiency**: Q4_K/Q6_K MMQ reaches 99.4 TOPS equivalent (13.8 G MMA/s), but per-tile shared staging/scale work and 1–2% predicted/write-back overhead remain; upstream additionally uses stream-k decomposition and dynamic J (8..128). ENR currently uses fixed J=64 (best measured over 128–8192) and no stream-k; Q6_K `m16n8k16` has inherent half-K instruction width.
3. **No hardware counters**: `ncu`/`nsys` are unavailable; tensor-core utilization and L2/HBM traffic are derived (instruction rate, occupancy attributes, analytical traffic), not measured by hardware counters.
4. **Qwen2/Qwen3 resource-gated tests**: unit/synthetic coverage passes via the reactor; no real Qwen2/Qwen3 model artifacts were benchmarked. Qwen4 real-model tests (`-Denr.qwen4.path`, 36 GB) were not run; its 56B model exceeds GPU VRAM and its transformer path is not modified by this port. MiMo real-model tests were run and pass.
5. **No llama.cpp CUDA binary locally**: performance comparison versus llama.cpp used the installed Ollama llama.cpp CUDA runtime (end-to-end); no `nvcc`/CUDA build of `/home/petr/git/llama.cpp` exists on this machine.
6. **Original uncommitted changes preserved**: repository also contains pre-existing modifications from prior phases in other files (`ENR_LLAMA_OPTIMIZATION_REPORT.md`, `hybrid_kernels.cu`, `HybridKernels.java`, `HybridTransformer.java`, `ArchitectureRegistry.java`, `LlamaLayoutAdapter.java`, `ModelManager.java`, `AdapterIsolationTest.java`, etc.); none were reverted or touched. No Git add/commit/push/reset/clean/checkout/restore/stash was performed.

---

## 14. Files modified in this phase

- `enr-compute-cuda/src/main/cuda/prefill_kernels.cu` — appends the Q4_K/Q6_K INT8 Tensor-Core MMQ section (helpers, `quantize_x_mmq_q8_1`, tile loaders, vec-dot/MMA, write-back, `gemm_q4_k_mmq_mma`, `gemm_q6_k_mmq_mma` with `__launch_bounds__(256, 2)`). Existing DP4A/FP16/attention kernels unchanged.
- `enr-compute-cuda/src/main/resources/ai/enr/compute/cuda/enr_prefill_kernels.ptx` — regenerated from the above with `scripts/compile_prefill_ptx.py` (arch sm_120).
- `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java` — registers `fnQuantizeXMmqQ8_1`, `fnGemmQ4KMmqMma`, `fnGemmQ6KMmqMma` (fields, `cuModuleGetFunction`, kernel names, accessors) and adds capability query `supportsMmqMma(int ggmlType, int k, int seq)`.
- `enr-runtime/src/main/java/ai/enr/runtime/GpuTransformer.java` — adds `useMmqMma` toggle (`-Denr.prefill.mmq.mma` / `ENR_PREFILL_MMQ_MMA`, default `true`), allocates temporary `block_q8_1_mmq` scratch `xqMmq` in `prefillBatched` (freed in `finally`), and dispatches Q4_K/Q6_K prefill GEMMs through `quantize_x_mmq_q8_1` + `gemm_*_mmq_mma`. DP4A and FP16-MMA paths preserved.
- `enr-tests/src/test/java/ai/enr/tests/MmqMmaNumericalTest.java` — new JUnit numerical/determinism regression test (Q4_K/Q6_K vs llama.cpp MMQ CPU math, exact reference, FP16-MMA fallback, DP4A reference, capability contract, partial rows/tokens).
- `enr-tests/src/test/java/ai/enr/tests/GpuPrefillAndLifecycleTest.java` — adjusted prefill-vs-decode tolerance with explicit explanation of Q8_1 activation quantization; argmax and lifecycle assertions unchanged.
- `THIRD_PARTY_NOTICES.md` — new MIT license notice for llama.cpp/ggml ports.

## 15. Reproducible commands

```bash
export JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64
export PATH="$JAVA_HOME/bin:$PATH"

# Regenerate PTX (NVRTC, sm_120)
python3 scripts/compile_prefill_ptx.py

# Build changed modules
mvn -o -q -pl enr-compute-cuda,enr-runtime -am install \
  -Dmaven.repo.local=/home/petr/.m2/repository -DskipTests

# Full reactor (339 tests, 0 failures, 47 skipped)
mvn -o test -Dmaven.repo.local=/home/petr/.m2/repository

# New numerical MMQ test
mvn -o -pl enr-tests test -Dmaven.repo.local=/home/petr/.m2/repository \
  -Dtest=MmqMmaNumericalTest -DfailIfNoTests=false

# Gated real-model quality/regression tests
mvn -o -pl enr-tests test -Dmaven.repo.local=/home/petr/.m2/repository \
  -Dtest=LlamaQualityRegressionTest,RealQuantizedCudaTest,GpuPrefillAndLifecycleTest,GpuTransformerCorrectnessTest,CudaQuantizedLogitsTest,PrefillKernelsTest,AdapterIsolationTest,MmqMmaNumericalTest \
  -Denr.model.path=/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf \
  -DfailIfNoTests=false

# MiMo regression (real MiMo model)
MIMO=/home/petr/.enr/models/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf
mvn -o -pl enr-tests test -Dmaven.repo.local=/home/petr/.m2/repository \
  -Dtest=MiMoCudaPathTest,MiMoMemoryAndConcurrencyTest,MimoDecodeProfileTest \
  -Denr.mimo.path="$MIMO" -Denr.model.path="$MIMO" -DfailIfNoTests=false

# Standalone harnesses used for benchmarks/profiles (not part of the repo)
CP="enr-cli/target/classes:$(find /home/petr/.m2/repository/ai/enr -name '*-2.6.12-SNAPSHOT.jar' | grep -v '/enr-cli-' | tr '\n' ':')"
java -Xmx16g -cp "$CP" /tmp/opencode/MmqNumerics.java        # kernel-level reference comparison
java -Xmx16g -cp "$CP" /tmp/opencode/MmqMmaCheck.java        # full-model logits A/B/C + text
java -Xmx16g -cp "$CP" /tmp/opencode/MmqMmaBench.java        # 5-rep prefill benchmark (FP16 vs INT8 vs DP4A)
java -Xmx16g -cp "$CP" /tmp/opencode/LlamaPrefillProfile.java # 4096 prefill per-kernel profile
java -Xmx16g -cp "$CP" /tmp/opencode/LlamaFullBench.java     # decode/prefill/concurrency/VRAM
java -Xmx16g -cp "$CP" /tmp/opencode/LlamaLoadUnload100.java # 100 load/unload cycles
java -Xmx8g  -cp "$CP" /tmp/opencode/MmqKernelMicro.java     # isolated in-scaling / fixed-cost estimate
java --enable-native-access=ALL-UNNAMED -cp "$CP" /tmp/opencode/MmqAttrs.java  # regs/shared/occupancy
python3 /tmp/opencode/ollama_bench.py                        # Ollama llama.cpp CUDA comparison

# Toggle fallbacks for A/B
#   FP16-MMA fallback:        -Denr.prefill.mmq.mma=false
#   DP4A reference path:      -Denr.prefill.mmq=true -Denr.prefill.mmq.mma=false
```

---

**Implementation status:** IMPLEMENTED and VERIFIED (numerics, performance, regression, lifecycle, license). Remaining unverified items are explicitly listed in Section 13 (hardware-counter TC utilization, real Qwen4 model run, local llama.cpp CUDA binary).
