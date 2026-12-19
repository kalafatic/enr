# ENR Llama3Adapter Reference-Based Optimization Report

**Date:** 2026-12-19  
**Repository:** `/home/petr/git/enr-221126` (HEAD `c7904bc0e4c18c5a515b6eef7a373021c34173c4`, pre-existing uncommitted work preserved; no Git commit/push/reset/clean/checkout)  
**Reference repositories/services inspected:**  
- llama.cpp `/home/petr/git/llama.cpp` @ `eb25b7263e1604b4382295563f5a924002d6f87c` (read-only)  
- Ollama 0.40.16 (`/usr/local/lib/ollama/llama-server`, runner `0.9.0-dev build 1 commit 6c01da627`, bundled `cuda_v13/libggml-cuda.so`; read-only)  
- ENR production/isolated services and model artifacts preserved unchanged; only isolated benchmark server on port `28793` used.  
**Model:** `/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf` — SHA-256 `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`, 2,019,377,376 bytes; Ollama blob is byte-identical.  
**GPU:** NVIDIA GeForce RTX 5070 Ti; `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 70`; PTX target `sm_120`.  
**Java:** OpenJDK 25.0.5.1; Maven reactor and cuda tests executed with `JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64`.  
**Evidence root (preserved in repo):** `ENR_LLAMA3_REFERENCE_OPTIMIZATION_EVIDENCE_2026-12-19/` (also original working copies in `/tmp/opencode/enr_ref_opt_2026-12-19/`).  
**Final source timestamp:** 2026-12-19 16:45:18 +01:00 (`prefill_kernels.cu` / PTX); full Maven reactor log 16:46:58; gated real-model suite log 16:48:34; final API benchmark run 16:53:34; final profiles 16:54. No source changes after the final build/tests.

---

## 1. Executive Summary

**Implemented and verified:** a reusable, upstream-matched **stream-K work decomposition for the shared INT8-Tensor-Core MMQ prefill GEMM** (`Q4_K`/`Q6_K`, J=64 tile), with the llama.cpp `mmq.cuh` partial-tile `tmp_fixup` buffer and `mul_mat_q_stream_k_fixup` kernel, plus the upstream SM-wave efficiency rule (`< 90%` → stream-K) and launch grid sized to ENR's J=64 resident block capacity (`nsm * occupancy 2 = 140`). Old tiled kernels and public test-facing symbols/signatures remain intact as the fallback. Because the change lives in the shared prefill CUDA kernels and shared `GpuTransformer` execution path, future standard dense adapters (Qwen2/Qwen3) can reuse it without a Llama-specific engine; no Qwen4/MiMo/DeepSeek adapter was modified.

**Measured short-prefill result (preserved simple benchmark methodology, same prompts/config/order):**
- Prefill target **128 tokens**: ENR API median **6,831.61 → 8,780.65 tok/s run 2 (+28.53%)** and **9,073.14 tok/s run 1 (+32.81%)**; kernel profile at 128 tokens improved **17.81 → 13.49 ms (-24.3%)** in controlled same-binary A/B, and steady-state profile wall **20.26 → 16.09 ms (-20.6%)** (profile includes launch/event overhead).
- Prefill target **512** (actual benchmark prompts 517–519 tokens, which activates stream-K because `ceil(517/64)=9` token tiles): **10,791.99 → 11,385.44 tok/s run 2 (+5.50%)**, run 1 **11,340.35 (+5.08%)**.
- Prefill targets **1024–8192**: stream-K is intentionally not selected (tile-wave efficiency ≥ 90%; calls remain 507); measured differences are ≤1% and within run noise. 8192 remains attention/GEMM-bound (~0.87–0.88× Ollama).
- **Decode:** production decode code path is unchanged; measured API medians are within run-to-run noise of baseline (observed ratios 0.936–0.985× Ollama; e.g., run 2 32/128/256/512/1024 = 258.92/250.22/257.60/244.67/244.71 tok/s vs baseline 257.02/247.58/253.13/253.17/242.98). No decode improvement is claimed.

**Rejected evidence-based trials (not in production):** J=128 MMQ token tile (regressed prefill due occupancy/register pressure/spills, preserved patch), paired-row gate/up decode dot reuse (gate_up kernel **45.20 → 47.26 µs/call**, total 161.99 → 169.38 ms per 128 decode tokens, reverted), and enabling the existing opt-in DP4A decode path (decode 128: 247.3 → 227.8 tok/s; 256: 243.4 → 208.2 tok/s).

**Correctness/lifecycle verification:**
- Full Maven reactor: **BUILD SUCCESS — 522 tests run, 0 failures, 0 errors, 65 skipped** (`logs/mvn_final.log`).
- Gated real-model CUDA suite: **all selected classes passed (25 test cases across 12 classes, 0 failures/errors)** (`logs/gated_final.log`); includes new stream-K numerical/determinism checks in `MmqMmaNumericalTest`, 300-token batched-vs-sequential prefill check (argmax 39935 vs 39935; maxDiff 0.2446678876876831 within tolerance), split-decode parity unchanged (`5.68389892578125E-4`), quality regression answer `COBALT-2749`, lifecycle VRAM exact (`vram_after_warm == vram_after_release == vram_after_8_sessions == 2011772928` bytes).
- Both final API benchmark runs: 118 records each, every HTTP response 200, zero errors, identical prompt token counts per pair, exact model artifact equivalence (`exact_same_artifact_bytes=true`), `Llama3Adapter` `STANDARD` executor, CUDA native, no fallback.

---

## 2. Baseline and Revisions

**Preserved baseline artifacts:** `ENR_LLAMA3_OLLAMA_SIMPLE_BENCHMARK.md`, `.json`, `/tmp/opencode/enr_simple_bench_2026-12-19/raw/benchmark_raw.json` (copy at `ENR_LLAMA3_REFERENCE_OPTIMIZATION_EVIDENCE_2026-12-19/raw/baseline_benchmark_raw.json`). Baseline benchmark ran 16:14:06–16:16:17 with the same script/methodology later reused for the final run. Baseline CUDA-event profiles were reproduced before any source edit at 16:30 (`raw/baseline_prefill_profile.json`, `raw/baseline_decode_profile.json`).

| Revision | Time | Change | Result / decision |
|---|---|---|---|
| R0 | 16:14–16:16 | Preserved baseline benchmark | Baseline API medians recorded (Section 13) |
| R1 | 16:30 | Baseline kernel profiles / source comparison | MMQ GEMM 81–88% of short-prefill kernel; decode GEMV ~80% of decode kernel |
| R2 | 16:33–16:34 | Isolated trial: J=128 tiled MMQ variants | **Rejected/reverted**: 128 wall 24.83→29.1 ms; 8192 kernel 709.8→868.9 ms (Q4 370.7→500.1 ms); artifact `raw/step1_j128_trial.patch`, profile `raw/step1_prefill_profile.json` |
| R3 | 16:38–16:42 | Implement stream-K MMQ + fixup + host dispatch + test extension | Kept after controlled A/B and full tests |
| R4 | 16:43 | Trial: existing DP4A decode flags | **Rejected/reverted (flags remain default false)**: decode slower (logs `quick_default.log`, `quick_dp4a.log`) |
| R5 | 16:44–16:45 | Trial: gate/up paired-row dot reuse | **Rejected/reverted**: gate_up kernel +4.6% (profile `raw/dec_gatepair_profile.json`) |
| R6 | 16:45–16:48 | Final PTX regenerate, full Maven reactor, gated CUDA suite | Passing; no source changes afterward |
| R7 | 16:48–16:54 | Final API benchmark run 1 + run 2, final profiles | Both raw runs and profiles preserved |

---

## 3. Provenance Matrix

| ENR component / area | Reference source (exact function/file) | ENR location | Ported / adapted / reused / rejected | Evidence / notes |
|---|---|---|---|---|
| Stream-K MMQ work partition, continuous K-block assignment, partial tile write to `tmp_fixup`, `mul_mat_q_stream_k_fixup` | llama.cpp `ggml/src/ggml-cuda/mmq.cuh` `mul_mat_q` (line 948), `mul_mat_q_process_tile` (868), `mul_mat_q_stream_k_fixup` (1235), `launch_mul_mat_q` (1388); lines 1435–1446 efficiency/grid/fixup sizing and 1463 fixup launch; `mmq-config-ampere.cuh` lines 160/161/168/172/195/206 (`stream_k=true`, I=128, 256 threads, occupancy 1, K_vram=256) | `enr-compute-cuda/src/main/cuda/prefill_kernels.cu`: `mmq_write_back_fixup_mma`, `gemm_{q4,q6}_k_mmq_mma_tile`, `gemm_mmq_mma_stream_k_impl`, `gemm_{q4,q6}_k_mmq_mma_stream_k[_add]`, `gemm_mmq_stream_k_fixup`; `GpuTransformer.mmqStreamKPlan/launchMmqStreamK`; `CudaBackend` handles/registry | **Ported + adapted**: algorithm matches upstream; J fixed to ENR's 64 kernel; launch grid uses resident capacity `nsm * 2` because ENR J=64 is compiled `__launch_bounds__(256,2)` whereas upstream Q4_K/Q6_K configs target occupancy 1; efficiency threshold still uses SM count per upstream | Controlled A/B `raw/tune_no-sk.json` vs `raw/tune_occ140.json`; final profile `raw/prefill_final_profile.json`; tests `MmqMmaNumericalTest` |
| MMQ tile load / MMA dot / write-back / shared-memory layout / activation quantization | llama.cpp `mmq-load-tiles.cuh`, `mmq-vec-dot.cuh`, `mma.cuh`, `quantize.cu` (`block_q8_1_mmq`, DS4/D4), existing ENR ports | `prefill_kernels.cu` `mmq_load_w_q4_k/q6_k`, `mmq_load_y_tile`, `mmq_vec_dot_q4_k_mma`, `mmq_vec_dot_q6_k_mma`, `mmq_write_back_mma`, `quantize_x_mmq_q8_1`, `silu_mul_quantize_mmq`; existing tiled `gemm_*_mmq_mma[_add]` | **Reused unchanged**: stream-K calls the exact same tile math so numerical behavior and old symbols/tests are preserved | `MmqMmaNumericalTest` old + new stream-K assertions |
| J=128 token tile | llama.cpp `mmq.cuh:1470` `mul_mat_q_switch_J`; `mmq-config-ampere.cuh` J=128 cases | Trial patch in `raw/step1_j128_trial.patch` (reverted) | **Rejected**: register pressure (255 regs, 72 B local Q4 / 24 B local Q6) and occupancy-1 drop outweighed weight reuse on this ENR kernel structure | `raw/step1_prefill_profile.json`; not present in final source |
| CUDA graph capture/replay | llama.cpp `ggml-cuda.cu` `ggml_cuda_graph_evaluate_and_capture` (4012), `ggml_backend_cuda_graph_compute` (4247); Ollama journal `USE_GRAPHS = 1`, `graphs reused = 9716`, `graph reallocs = 0 / 0`, `sched_reserve graph nodes = 877`; bundled `libggml-cuda.so` imports `cudaGraphInstantiate/ExecUpdate/Launch` | Not implemented; host-launch gap measured in `GpuTransformer` single default stream | **Identified, not ported in this task**: would require stable capture buffers and dynamic token/position parameter update across kernels; remains main host-side bottleneck | `raw/source_provenance_refs.txt`, `logs/ollama_runner_evidence.log`, `logs/ollama_libggml_cuda_symbols.txt` |
| Fusion of RMSNorm / GLU+MMVQ / residual ops | llama.cpp `ggml-cuda.cu` `ggml_cuda_can_fuse` (3025, 3962–3977), `ggml_cuda_should_fuse_mul_mat_vec_q` (1787), `mmvq.cu:546` fused GLU MMVQ; `ggml/src/llama-graph.cpp`; ENR already fuses QKV+RoPE, gate/up+SiLU, SwiGLU+MMQ quantization, residual-add MMQ | `prefill_kernels.cu` existing fused kernels; trial pair-dot gate/up reverted | **Reused existing**; new gate/up pair-dot adaptation **rejected** (slower) | `raw/dec_gatepair_profile.json`; original fused kernels retained |
| Decode MMVQ / DP4A quantized activation | llama.cpp `mmvq.cu` `mul_mat_vec_q` (546), `ggml_cuda_mul_mat_vec_q` (1249), `vecdotq.cuh`, `quantize.cu`; Ollama runner CUDA/FA config | ENR existing `gemv_q4_k_warp/q6_k_warp`, fused `qkv_rope_fused`, `gate_up_silu_*`, `gemv_q4_k_add/q6_k_add`; existing opt-in `gemv_q4_k_dp4a*`/`gate_up_silu_q4_k_dp4a` flags `enr.dp4a.gate`/`enr.dp4a.add` default false | **No production decode change**; existing DP4A flags measured slower and remain off | `logs/quick_default.log`, `logs/quick_dp4a.log`, `raw/dec_final_profile.json` |
| Ollama serving/runner behavior | Ollama 0.40.16 service; runner CLI observed `--flash-attn auto -b 2048 -ub 2048 --context-shift --keep 4`, `USE_GRAPHS=1`, `FA_QUANTS=...`, `graphs reused`, bundled `mul_mat_q_case`/`mul_mat_q_switch_J` symbols | Isolated ENR benchmark server on `28793`; production Ollama `11434` untouched | **Reference only**; no llama.cpp/Ollama source changes, no service rebuild/restart/reconfigure | `logs/ollama_runner_evidence.log`, `logs/ollama_libggml_cuda_symbols.txt`, baseline/final benchmark JSON |

---

## 4. Short-Prefill Root Cause

### 4.1 Measured baseline profile (original code, before edits)

CUDA-event profiling (`EnrProfilePrefill`, one run per prompt after a 64-token warm-up; profiling adds event/launch overhead):

| Prompt tokens | Wall ms | Kernel ms | Host launch ms | Calls | Q4+Q6 MMQ ms | MMQ share of kernel | Attention ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 24.83 | 19.17 | 4.50 | 507 | 15.59 | 81.3% | 0.69 |
| 256 | 26.20 | 23.91 | 3.11 | 507 | 20.75 | 86.8% | 1.17 |
| 512 | 45.58 | 39.73 | 3.16 | 507 | 34.82 | 87.6% | 2.03 |
| 1024 | 77.53 | 71.59 | 3.28 | 507 | 61.07 | 85.3% | 5.35 |
| 2048 | 152.10 | 145.85 | 2.22 | 507 | 118.72 | 81.4% | 15.82 |
| 8192 | 719.00 | 709.76 | 2.21 | 507 | 462.05 | 65.1% | 183.40 |

At prompt 128 the kernel breakdown was: `gemm_q4_k_mmq_mma` 7.394 ms/126 calls, `gemm_q4_k_mmq_mma_add` 3.528 ms/42, `gemm_q6_k_mmq_mma_add` 3.434 ms/14, `gemm_q6_k_mmq_mma` 1.232 ms/14, attention 0.685 ms/28, rmsnorm 0.680 ms/57, kv append 0.664 ms/28, quantize 0.548 ms/112, logits GEMV 0.396 ms/1, RoPE 0.392 ms/56, fused SiLU+quantize 0.147 ms/28.

### 4.2 Structural defect: under-filled tiled grid for short token batches

The shared MMQ kernel uses fixed `I=128` output rows and `J=64` tokens, launching a 2-D tiled grid `ceil(out/128) × ceil(seq/64)`. Llama 3.2 3B shapes are `d_model=3072`, `kv_dim=1024`, `d_ff=8192`; with 70 SMs (occupancy-2 kernel capacity = 140 blocks), tile counts and upstream-style wave efficiency (`100*ntiles / (nsm * ceil(ntiles/nsm))`) are:

| Projection shape group | Tiles at 128 tokens (`ntx=2`) | Efficiency/waves | Tiles at 517 tokens (`ntx=9`) | Efficiency/waves | Tiles at 1025 tokens (`ntx=17`) | Efficiency/waves |
|---|---:|---:|---:|---:|---:|---:|
| Q / O / D (`out=3072/3072`, `in=3072/8192`) | 48 | 68.6% / 1 | 216 | 77.1% / 4 | 408 | 97.1% / 6 |
| K / V (`out=1024`) | 16 | 22.9% / 1 | 72 | 51.4% / 2 | 136 | 97.1% / 2 |
| Gate / Up (`out=8192`) | 128 | 91.4% / 2 | 576 | 91.4% / 9 | 1088 | 97.1% / 16 |

At 128 tokens, Q/O/D and K/V launch only 48 and 16 blocks on a 70-SM device (the tiled path blocks 70 SMs from being occupied even though the J=64 kernel supports 2 blocks/SM), while gate/up already has 128 tiled blocks. At 517 tokens, the non-multiple token count pushes Q/O/D and K/V below the 90% threshold, while gate/up stays tiled. At 1024/1025+ tokens, all GEMMs are ≥97% wave-efficient, so stream-K would add fixup overhead without fill benefit and is intentionally not selected.

### 4.3 Implemented fix and measured effect

`GpuTransformer.mmqStreamKPlan` follows llama.cpp's `launch_mul_mat_q` rule: compute `ntiles`, `waves=ceil(ntiles/sms)`, and use stream-K only when `100*ntiles/(sms*waves) < 90` (and `seq >= 64`, `smCount > 0`, fixup buffer available). The launch grid is `min(2*sms, ntiles*(in/256)) = <=140`, matching the J=64 kernel's `__launch_bounds__(256,2)` resident capacity. Each block gets a contiguous range of total work units (`ntiles * inBlocks`); partial tile sums go to `tmp_fixup[blockIdx.x][J][I]` and are added by `gemm_mmq_stream_k_fixup` when `ntiles % blocks != 0`. The existing tiled kernels remain the fallback and test symbols are preserved.

**Controlled same-binary A/B** (warm-up 64, repeated prompts; `tune_no-sk` = stream-K dispatch disabled, `tune_occ140` = final stream-K with 140-block grid, `tune_nsm70` = 70-block grid; medians exclude the first clock-ramp repetition for 128/256; values in ms):

| Prompt / config | Calls | Kernel median ms | Wall median ms | Change vs no-SK |
|---|---:|---:|---:|---:|
| 128 no-SK | 507 | 17.81 | 20.26 | — |
| 128 stream-K, grid 140 (kept) | 647 | 13.49 | 16.63 | **-24.3% kernel / -17.9% wall** |
| 128 stream-K, grid 70 (rejected grid) | 647 | 14.68 | 17.87 | -17.6% kernel / -11.8% wall |
| 256 no-SK | 507 | 24.00 | 26.63 | — |
| 256 stream-K, grid 140 | 647 | 21.13 | 23.86 | **-12.0% kernel / -10.4% wall** |
| 256 stream-K, grid 70 | 647 | 24.89 | 27.72 | +3.7% kernel (worse) |
| 512 exact no-SK | 507 | 40.02 | 47.10 | — |
| 512 exact grid 140 (SK inactive, efficiency 91.4%) | 507 | 39.89–44.71 (one noisy run; median 40.34) | 46.02–54.11 | No SK path; no causal claim |

Final profile (`raw/prefill_final_profile.json`, steady repetitions) shows:
- **128 tokens**: wall **16.093 ms**, kernel **13.415 ms**, host launch sum **4.077 ms**, 647 calls. Ops (ms): tiled `gemm_q4_k_mmq_mma` 3.938/56 (gate/up), `gemm_q4_k_mmq_mma_stream_k_add` 2.227/42, `gemm_q4_k_mmq_mma_stream_k` 1.708/70, `gemm_q6_k_mmq_mma_stream_k_add` 1.590/14, `gemm_mmq_stream_k_fixup` 1.301/140, attention 0.628/28, quantize 0.420/112, logits GEMV 0.397/1, `gemm_q6_k_mmq_mma_stream_k` 0.33/14, rmsnorm 0.32/57, RoPE 0.27/56.
- **517 tokens**: wall **47.016 ms**, kernel **41.476 ms**, host 2.511 ms, 647 calls; tiled gate/up 15.602/56; SK add/plain/fixup 7.859+5.871+5.258+0.853 + fixup 1.059; attention 2.039.
- **1025 tokens**: wall 79.600 ms, kernel 74.077 ms, host 1.893 ms, **507 calls** (no stream-K; unchanged tiled path).

The 140 extra fixup launches per short prefill explain why the kernel gain (-24%) is larger than the wall/API gain (~19–33% API at 128 depending run); fixup itself is 1.30 ms at 128 and 1.06 ms at 517, and host launch time is ~4.1 ms at 128 (Section 6 and Section 14).

---

## 5. Decode Root Cause

Baseline decode profiling (`EnrProfileDecode`, 128 generated tokens after a 44-token prompt; profile includes event/host overhead; `raw/baseline_decode_profile.json`):

| Kernel (decode path) | Calls (profile) | Kernel ms (128 tokens) | ms/token (amortized) | µs/call |
|---|---:|---:|---:|---:|
| `gate_up_silu_q4_k` | 3,584 | 161.99 | 1.266 | 45.20 |
| `gemv_q4_k_add` | 5,376 | 99.12 | 0.774 | 18.44 |
| `qkv_rope_fused` | 3,584 | 80.42 | 0.628 | 22.44 |
| `gemv_q6_k_add` | 1,792 | 53.08 | 0.415 | 29.62 |
| `gemv_q6_k_warp` (logits, q6 rows) | 129 | 49.43 | 0.386 | 383.22 |
| `attention_decode_warps_f16` (and split kernels at ≥192 KV) | 3,584 | 38.53 | 0.301 | 10.75 |
| `rmsnorm` (57 per token, includes 1 prefill) | 7,353 | 36.22 | 0.283 | 4.93 |
| **Total profile kernel** | **25,979** | **535.71** | **4.185** | — |
| Wall decode (profile, includes host/events) | — | 620.77 | 4.850 | — |

At generation 1024 (`raw/baseline_decode_profile.json`), grouped split-KV attention totals ~0.51 ms/token (`attention_decode_gqa_split_g3` 375.2 ms + `combine` 104.6 ms + `warps_f16` 46.4 ms over 1024 generated tokens, profile), while Q4/Q6 weight-streaming GEMV remains the largest component (~80% of decode kernel time). Decode is memory-bandwidth/latency bound on quantized weight streaming, with per-token launch overhead from ~200–215 kernel launches/token (57 rmsnorm + 28 gate/up + 42 add + 28 qkv + attention + logits) and no CUDA graph reuse.

**Reference comparison:** llama.cpp/Ollama decode uses MMVQ (`mmvq.cu:546`) with quantized `Q8_1` activations and DP4A/integer vector dot, fused GLU in the same matvec kernel (`ggml-cuda.cu:1787`, `3599–3798`), and CUDA graph replay (`ggml-cuda.cu:4012/4247`; Ollama runner logs `USE_GRAPHS = 1`, `graphs reused = 9716`, `graph reallocs = 0/0`). ENR's decode GEMV kernels use FP32 activations and FP32 dequantized dot products (existing `gemv_q4_k_warp/q6_k_warp`, `qkv_rope_fused`, `gate_up_silu_*`); the existing opt-in DP4A kernels (`enr.dp4a.gate`/`enr.dp4a.add`) add a separate `quantize_q8_0` launch and were measured **slower**: `QuickBench` decode 128/256 = **247.3/243.4 tok/s default** vs **227.8/208.2 tok/s with DP4A** (`raw`/logs `quick_default.log`, `quick_dp4a.log`). A paired-row gate/up trial using the existing `dot_q4k_pair/dot_q6k_pair` helpers (reusing FP32 activation loads) was measured **slower** in profile: `gate_up_silu_q4_k` **45.20 → 47.26 µs/call**, 161.99 → 169.38 ms over 3,584 calls (`raw/dec_gatepair_profile.json`), and was reverted.

**Final decode state:** unchanged source path; `raw/dec_final_profile.json` confirms per-call kernel times match baseline (`gate_up_silu_q4_k` 45.20 → 45.23 µs; `gemv_q4_k_add` 18.44 → 18.42 µs; `qkv` 22.44 → 20.29 µs at decode128 / fluctuating; `gemv_q6_k_warp` 383.22 → 383.31 µs at decode128). The remaining decode gap to Ollama is a launch/CUDA-graph and quantized-activation vector-dot gap, not a regression; no decode speedup is claimed in this task.

---

## 6. Host vs GPU Breakdown

Profiling definitions: wall = `System.nanoTime()` around `GpuTransformer.forward`; kernel = sum of CUDA event elapsed times per kernel; host = sum of `launchRaw` host durations (includes FFM launch-parameter preparation and `cuLaunchKernel`, not event creation). When profiling is enabled, every launch creates/records two events, inflating both host and wall relative to unprofiled API measurements. `nsys`/`ncu` are unavailable; hardware performance counters are NOT VERIFIED.

| Measurement | Wall ms | Kernel ms | Host/launch ms | Calls | Notes |
|---|---:|---:|---:|---:|---|
| Baseline prefill 128 | 24.83 | 19.17 | 4.50 | 507 | first-run clock ramp; steady no-SK profile wall 20.26/kernel 17.81 |
| Final prefill 128 steady | 16.09 | 13.41 | 4.08 | 647 | +140 fixup launches; kernel -24%, host ~25% of wall |
| Baseline prefill 512 | 45.58 | 39.73 | 3.16 | 507 | steady no-SK ~47.1 wall/40.0 kernel |
| Final prefill 517 | 47.02 | 41.48 | 2.51 | 647 | SK Q/K/V/O/D active; gate/up tiled dominates |
| Baseline prefill 1024 | 77.53 | 71.59 | 3.28 | 507 | final 1025: 79.60/74.08/1.89/507 |
| Baseline prefill 8192 | 719.00 | 709.76 | 2.21 | 507 | GPU-bound; attention 183.4 ms |
| Baseline decode 128 (profile) | 620.77 | 535.71 | 88.58 | 25,979 | ~4.85 wall/4.19 kernel ms/token under profiling; API ~3.9–4.0 ms/token |
| Final decode 128 (profile) | 642.5 | 538.5 | — | 25,979 | per-kernel times equivalent (Section 5); wall difference run noise |

The final source changes add `140` fixup launches only when stream-K is selected; they do not add any launch on the long-prefill paths or decode path. Host launch cost + CUDA graph absence is the main measured reason short-prefill wall improvement (19–33% API) trails the kernel improvement (-24% kernel at 128), and is the largest unaddressed decode/launch opportunity.

---

## 7. Kernel Comparison

| Area | ENR implementation (final) | llama.cpp / Ollama reference | Comparison / status |
|---|---|---|---|
| Prefill Q4_K/Q6_K GEMM | `gemm_{q4,q6}_k_mmq_mma[_add]` tiled J=64, I=128, 256 threads, occupancy 2 (`__launch_bounds__(256,2)`); **new** `gemm_{q4,q6}_k_mmq_mma_stream_k[_add]` with `mul_mat_q_stream_k_fixup`; 140-block grid, efficiency threshold 90% | `mmq.cuh` J-select up to 128, stream-k for Q4_K/Q6_K (`stream_k=true`), `I=128`, 256 threads, occupancy 1, `K_vram=256`, fixup kernel; Ollama runner `USE_GRAPHS=1` | ENR now matches upstream stream-K decomposition and 90% efficiency rule; ENR retains J=64 occupancy-2 tiled kernel (J=128 trial regressed due 255 regs/local spills); ENR lacks J selection and CUDA graph |
| Prefill activation quant | `quantize_x_mmq_q8_1` DS4/D4, shared for Q/K and gate/up; `silu_mul_quantize_mmq` fused | `quantize_mmq_q8_1`, `block_q8_1_mmq` layout | Reused/already matched |
| Prefill attention | `attention_prefill_mma_mw16_f16` (F16 KV, NKEY16, multi-warp MMA) from prior work | `flash_attn_ext` / Ollama `--flash-attn auto`, FA quant formats listed in runner (`q4_0-q4_0,q8_0-q8_0,f16-f16,bf16-bf16`) | ENR attention 2.04 ms at 517, 183.4 ms at 8192 baseline; long-context attention remains significant bottleneck; not changed here |
| Decode GEMV / MMVQ | FP32 activation + FP32 dequant dot; `qkv_rope_fused`, `gate_up_silu_q4_k/q6_k`, `gemv_q4_k_add/q6_k_add`, `gemv_q6_k_warp`; 8 warps/block, 1 row/warp; existing opt-in DP4A path offline default | `mmvq.cu` `mul_mat_vec_q` quantized Q8_1 activations + integer vector dot, fused GLU, device-specific warps/rows table; CUDA graph replay | ENR decode path unchanged; existing DP4A opt-in slower in measured A/B; paired gate/up dot reuse slower and reverted |
| Fusion | Existing fused QKV+RoPE, gate/up+SiLU, SwiGLU+MMQ quantize, residual-add MMQ; prefill attention fused Q/K/V stage | `ggml_cuda_can_fuse` RMSNorm+MUL/ADD/ROPE; GLU+MMVQ fusion `ggml_cuda_should_fuse_mul_mat_vec_q` | ENR fusions preserved; proposed decode RMSNorm fusion/other prior rejected variants remain out; paired gate/up trial rejected |
| Host/launch/graphs | One FFM `cuLaunchKernel` per op on default stream; 507 calls long prefill, 647 short SK prefill, ~200+ calls decode token | `ggml-cuda.cu` CUDA graph capture/replay; Ollama `graphs reused=9716`, `graph reallocs=0`; bundled `cudaGraphInstantiate/ExecUpdate/Launch` imports | Main remaining host-side gap; not implemented due dynamic per-request buffers/tokens/positions and capture/update complexity; identified in Section 14 |
| Context/serving | Isolated ENR server port 28793, CUDA native, no fallback; model bytes identical | Ollama 11434, runner `--no-webui --offline --flash-attn auto -b 2048 -ub 2048 --context-shift --keep 4`; service 0.40.16 | Measurement conditions preserved; production services untouched |

---

## 8. Reused Methods and Components

- **Reused ENR tile kernels/math unchanged:** `mmq_load_w_q4_k`, `mmq_load_w_q6_k`, `mmq_load_y_tile<J>`, `mmq_vec_dot_q4_k_mma<J>`, `mmq_vec_dot_q6_k_mma<J>`, `mmq_write_back_mma<J, ADD>`, existing `gemm_q4_k_mmq_mma[_add]`, `gemm_q6_k_mmq_mma[_add]` (all old entry-point symbols/signatures and test contract preserved). Stream-K calls these on a K-block sub-range; no duplicate MMA implementation or math variant was created.
- **Reused activation quantization/fusion:** `quantize_x_mmq_q8_1`, `quantizeMmqBatch`, Q/K and gate/up activation reuse, `silu_mul_quantize_mmq`, `gemm_*_mmq_mma_add` residual accumulation.
- **Reused runtime/backend infrastructure:** `GpuTransformer` shared standard executor, `CudaBackend.launchRaw`/kernel registry/profile hooks/`kernelNames`, `CudaDriver` FFM bindings, `CudaBackend.ensureFusedReady`/shared context, `FusedSession` scratch/KV lifecycle, `gpuLock`, existing `MmqMmaNumericalTest` reference generators and test structure.
- **Reused upstream algorithm rather than inventing a variant:** stream-K continuous `(tile, K-block)` coordinate (`kbc`), `while (kb0_stop == inBlocks)` full-tile direct write and final partial `tmp_fixup` write, `wrote_beginning_of_tile`/`did_not_write_last` fixup predicates, and 90% wave-efficiency rule are direct ports of `mmq.cuh`; only J/occupancy/grid parameterization and ENR 2-D row-major destination layout are adapted.
- **No duplicate services/managers/engines/contexts:** no new runtime, scheduler, allocator, KV cache, adapter, or Llama-specific engine was added. `CudaDriver.cuDeviceGetAttribute` is an added binding for the existing driver API, not a parallel device system.

---

## 9. Modifications (Exact Files and Changes)

| File | Change |
|---|---|
| `enr-compute-cuda/src/main/cuda/prefill_kernels.cu` | Appended stream-K MMQ implementation after existing tiled kernels: `mmq_write_back_fixup_mma`, `gemm_q4_k_mmq_mma_tile`, `gemm_q6_k_mmq_mma_tile`, `gemm_mmq_mma_stream_k_impl`, exported kernels `gemm_q4_k_mmq_mma_stream_k`, `gemm_q6_k_mmq_mma_stream_k`, `gemm_q4_k_mmq_mma_stream_k_add`, `gemm_q6_k_mmq_mma_stream_k_add`, and `gemm_mmq_stream_k_fixup`; all existing old kernels untouched. Rejected J=128 and gate/up pair variants are absent in final file. |
| `enr-compute-cuda/src/main/resources/ai/enr/compute/cuda/enr_prefill_kernels.ptx` | Regenerated with `python3 scripts/compile_prefill_ptx.py` (sm_120, 2,865,095 bytes after final revert). |
| `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaDriver.java` | Added FFM binding for `cuDeviceGetAttribute` and constant `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16` (returns integer attribute for device). |
| `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java` | Stores device `smCount` queried during init; added `smCount()` and `mmqMmaSharedBytes(int j)` helpers; added handles/registration/`kernelNames`/getters for the five new stream-K/fixup kernels. |
| `enr-runtime/src/main/java/ai/enr/runtime/GpuTransformer.java` | Allocates tracked `mmqFixup` scratch in `prefillBatched` when `useMmqMma && smCount()>0` (capacity `smCount()*2` slots of `64*128` floats; freed in existing `finally`); adds `mmqStreamKPlan` (seq≥64, efficiency<90% vs SM waves, grid `min(2*smCount, totalWork)`, fixup-needed flag), `launchMmqStreamK`, dispatches SK in `gemvBatchMmq`/`gemvBatchMmqAdd`, propagates `mmqFixup` through `gemvBatchPrepared`/`gemvBatch`; preserves old tiled kernels as fallback; decode path untouched. |
| `enr-tests/src/test/java/ai/enr/tests/MmqMmaNumericalTest.java` | Extended existing test with direct stream-K comparison/determinism over the existing Q4_K/Q6_K shapes and block counts (split and divisible), preserving old tiled/FP16/DP4A checks. |
| `ENR_LLAMA3_REFERENCE_BASED_OPTIMIZATION_REPORT.md` / `.json` | This report and machine-readable summary (new). |
| `ENR_LLAMA3_REFERENCE_OPTIMIZATION_EVIDENCE_2026-12-19/` | New preserved raw/evidence directory: baseline and final benchmark JSON/raw records, profiles, phase logs, source provenance refs, Ollama runner evidence, patches, scripts, source hashes, manifest (`54` evidence files + manifest). |

**No changes** were made to llama.cpp or Ollama source/binaries/services, Qwen2/Qwen3/Qwen4/MiMo/DeepSeek adapters, model files, quantization, benchmark prompts, production ENR port 28780, or Ollama port 11434 configuration; no Git mutations were performed. Pre-existing uncommitted worktree changes were preserved.

---

## 10. Architecture Impact

- **Shared standard transformer runtime preserved:** the optimization is inside the shared `prefill_kernels.cu` / `CudaBackend` / `GpuTransformer` path used by standard dense adapters (`Llama3Adapter`, future Qwen2/Qwen3), not a separate Llama engine. The existing tiled MMQ kernel remains the fallback for unsupported/small shapes and for all `efficiency >= 90%` cases; no API/public behavior changed.
- **Capability/shape gating:** stream-K activates only when `supportsMmqMma(type, K, seq)` holds (`Q4_K/Q6_K`, `K % 256 == 0`, `seq >= 2`), `useMmqMma` is enabled, `seq >= 64`, `smCount > 0`, and the tiled grid wave efficiency is `< 90%`. Unsupported adapters/shapes and CPU fallback paths are unchanged.
- **Memory/lifecycle:** the fixup scratch is bounded (`<= smCount*2 * 64 * 128 * 4` bytes ≈ 4.6 MiB on this device) and allocated within the existing per-prefill tracked allocation list; released deterministically with all other prefill temporaries. No persistent device state, no context/session/registry duplication.
- **Concurrency/stream semantics:** all new kernels launch on the existing default stream under the existing `gpuLock`; no new synchronization or scheduler. Multi-request concurrency remains serialized as before (no batching/engine change), and no regression was introduced.
- **Compatibility:** old kernel entry-point names/signatures retained for direct numerical tests and fallback; `gpuLock`-protected `prefillBatched` retains chunking (`prefillChunkMax`), session growth, KV precision, and fallback contracts.

---

## 11. Numerical Correctness

- **Tile math unchanged:** stream-K calls the same shared-memory weight tile load, activation tile load, `ldmatrix`+`s8` MMA vector dot, and write-back used by the existing tiled kernels. Only the K-block partition and partial-sum combination order differ; direct writes preserve `ADD` (`dst +=`) residual semantics and fixup adds previous partials (`dst +=`), so residual-add O/down projections retain the original residual.
- **Direct kernel test (`MmqMmaNumericalTest`, extended):**
  - For Q4_K and Q6_K shapes `{in=256,out=128,seq=32}`, `{512,130,48}`, `{768,192,100}`, compares tiled INT8-MMA vs stream-K (both split `blocks=min(37, tiles*inBlocks)` and `blocks=tiles`) with tolerance relRMS `<=0.00001`, argmax agreement 100%, finite values, and bit-identical repeated stream-K runs (determinism). The existing checks against llama.cpp MMQ CPU reference (`relRMS <= 1e-5`), exact dequantized reference, FP16-MMA, and DP4A reference all still pass. Test result: **1 test run, 0 failures/errors**.
- **Real-model prefill (`GpuPrefillAndLifecycleTest`):** 300-token prompt (256 + 44 chunks, stream-K active for Q/K/V/O/D) batched prefill vs sequential fused path: `maxDiff=0.2446678876876831`, argmax `39935` vs `39935`; test assertion requires `maxDiff < 0.5` and `maxDiff <= 0.02*max(|logits|)`; passed. Baseline prior value was `0.220296...`; the small increase is consistent with changed FP32 K-block accumulation order (Q8_1 quantization noise is the dominant 1.5%-scale component). This is a **conditional numerical tolerance, not bitwise identity** with tiled/sequential order.
- **Quality/regression:** `LlamaQualityRegressionTest` answered `COBALT-2749` identically; `PrefillKernelsTest` 6/6; `GqaDecodeSplitAttentionTest` 100 greedy tokens identical, `maxAbsLogitDiff=5.68389892578125E-4` (unchanged); `RealQuantizedCudaTest`, `MultiWarpAttentionTest`, `GpuAcceptanceTest` passed.
- **Benchmark correctness:** both final benchmark JSON runs contain 118 raw records, all HTTP 200, zero `error` fields; prompt token counts match baseline per target/pair; model artifact SHA-256 matches Ollama blob exactly; adapter probe confirms `Llama3Adapter` `STANDARD` executor, CUDA native, no fallback. No model/quantization/prompt changes were made.

---

## 12. Lifecycle and Concurrency

- **Session/VRAM lifecycle:** `mmqFixup` is allocated via `allocTracked` in `prefillBatched` with all prefill buffers and freed in the existing `finally` loop; no persistent cache or leak. `GpuPrefillAndLifecycleTest` reported `vram_after_warm=2011772928`, `vram_after_release=2011772928`, `vram_after_8_sessions=2011772928` (exact equality), `liveSessionCount=0`, `sessionDeviceBytes=0`.
- **Unload/reload and concurrent tests:** `GpuUnloadDuringInferenceTest` (1/1), `GpuConcurrentTest` (1/1), `CudaContextLifecycleTest` (2/2), `CriticalRemediationRealGpuTest` (5/5), `GpuAcceptanceTest` (1/1) all passed in the gated suite. No new shared mutable state was added beyond read-only `smCount`/function handles initialized under existing `ensureReady` synchronization.
- **Concurrency scope:** the existing single default stream and per-model `gpuLock` remain unchanged; this task did not add multi-session batching and does not claim concurrency improvement. Single-request benchmark methodology is unchanged. No production service was restarted/reconfigured; only the isolated server on 28793 was launched/stopped by the preserved benchmark script, and existing ENR 28780 / Ollama 11434 remained up (verified in raw JSON `existing_enr_28780_untouched` and `ollama_service_version_after`).

---

## 13. Before/After Benchmark

### 13.1 Method (identical to preserved baseline)

- Same model bytes (`Llama-3.2-3B-Instruct-Q4_K_M.gguf`, SHA-256 `dde5aa...ccdff`; Ollama blob identical), same explicit Llama-3.2 prompts, same system prompt/user prompt, same cache-busting prefix per `(target, rep)`, temp 0, top_p 1.0, top_k 0, repeat_penalty 1.0, seed 42, 5 reps per target alternating ENR→Ollama on even reps and Ollama→ENR on odd reps, both models loaded together (`primary_loaded` ~10.6 GiB), isolated ENR server port 28793 with unchanged config `enr.yaml`, Ollama production service port 11434 (model unloaded/reloaded by API lifecycle step as in baseline; service not restarted/reconfigured). Decode: ENR `/api/v1/chat` vs Ollama `/api/chat`; prefill: ENR `/api/v1/inference` vs Ollama `/api/generate raw:true` with identical Llama template and unique nonce; throughput formulas unchanged (`actual tokens / engine-reported duration`).
- `run2` is the preserved `raw/benchmark_raw.json` (16:51–16:53); `run1` preserved as `raw/benchmark_raw_run1.json` (16:48–16:50). Baseline is preserved `raw/baseline_benchmark_raw.json` (16:14–16:16).

### 13.2 Decode API medians (tokens/s; 5 complete reps each; code path unchanged)

| Target tokens | Baseline ENR | Run 1 ENR | Run 2 ENR | Run 2 vs baseline | Baseline Ollama | Run 1 Ollama | Run 2 Ollama | Run 2 ENR/Ollama |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 257.02 | 256.66 | 258.92 | +0.74% | 258.49 | 264.52 | 263.72 | 0.9818 |
| 128 | 247.58 | 257.68 | 250.22 | +1.07% | 268.37 | 236.71 | 264.87 | 0.9447 |
| 256 | 253.13 | 248.44 | 257.60 | +1.77% | 265.02 | 264.65 | 261.52 | 0.9850 |
| 512 | 253.17 | 246.54 | 244.67 | -3.36% | 260.66 | 257.90 | 261.29 | 0.9364 |
| 1024 | 242.98 | 238.56 | 244.71 | +0.71% | 258.64 | 257.86 | 257.43 | 0.9506 |

Decode percentages fluctuate run-to-run (baseline stdev 2.8–7.2 tok/s; run 2 stdev 1.9–8.2; Ollama run 1 128-token median 236.71 has stdev 20.5). Final per-kernel profile confirms no decode kernel slowdown (Section 5); **no decode improvement is claimed**, and the residual gap to Ollama (run 2 ratios 0.936–0.985×) remains due to decode path/launch/graph differences.

### 13.3 Prefill API medians (tokens/s; 5 complete reps each)

| Target tokens | Baseline ENR | Run 1 ENR | Run 2 ENR | Run 2 vs baseline (Run 1) | Baseline Ollama | Run 2 Ollama | Run 2 ENR/Ollama |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 (actual 125–128) | 6,831.61 | 9,073.14 | **8,780.65** | **+28.53% (+32.81%)** | 9,264.02 | 8,174.21* | 1.0742 |
| 512 (actual 517–519) | 10,791.99 | 11,340.35 | **11,385.44** | **+5.50% (+5.08%)** | 13,275.13 | 13,260.09 | 0.8586 |
| 1024 (actual 1024–1026) | 13,054.17 | 12,950.20 | 12,929.35 | -0.96% (-0.80%) | 14,590.22 | 14,586.06 | 0.8864 |
| 2048 (actual 2035–2037) | 13,262.95 | 13,325.08 | 13,299.56 | +0.28% (+0.47%) | 13,521.50 | 13,532.65 | 0.9828 |
| 4096 (actual 4058–4062) | 12,546.92 | 12,544.99 | 12,544.05 | -0.02% (-0.02%) | 13,786.59 | 13,628.78 | 0.9204 |
| 8192 (actual 8153–8157) | 11,053.51 | 11,086.12 | 11,041.33 | -0.11% (+0.29%) | 12,613.44 | 12,622.50 | 0.8747 |

\* Run 2 Ollama prefill-128 median was depressed by a single slow rep (run 1 median 9,128.45; baseline 9,264.02); the run 2 same-run ratio 1.0742 is therefore not used as the primary claim. ENR absolute improvement is consistent across both runs (+28.53%/+32.81%), and controlled CUDA-event A/B confirms the causal kernel/wall gain at 128 and 256. At 512, actual prompt token counts 517–519 have 9 token tiles (`ceil(517/64)=9`), yielding efficiency 77.1% for Q/O/D and 51.4% for K/V, so stream-K is active for those GEMMs; gate/up remain tiled and dominate, explaining the smaller +5% gain. At 1024–8192, stream-K is inactive (efficiency ≥ 90% for 1024/1025 token shapes; calls=507), so differences are measurement noise and no long-prefill improvement is claimed. Baseline and final target token counts match per pair (`125–128`, `517/519`, `1024–1026`, `2035–2037`, `4058–4062`, `8153–8157`).

### 13.4 Controlled kernel/profile evidence

- `raw/tune_no-sk.json` vs `raw/tune_occ140.json` vs `raw/tune_nsm70.json`: 128-kernel 17.81 → 13.49 ms (-24.3%), wall 20.26 → 16.63 ms (-17.9%); 256-kernel 24.00 → 21.13 ms (-12.0%), wall 26.63 → 23.86 ms (-10.4%); 70-block grid worse at 128/256 (14.68/24.89 ms kernel); 512 exact shape keeps tiled path (calls 507).
- `raw/prefill_final_profile.json`: 128 steady wall 16.093 ms / kernel 13.415 ms / host 4.077 ms / calls 647; 517 wall 47.016 / kernel 41.476 / host 2.511 / calls 647; 1025 wall 79.600 / kernel 74.077 / host 1.893 / calls 507.
- `raw/baseline_prefill_profile.json` and `raw/baseline_decode_profile.json`: preserved baseline kernels for before/after comparison. `raw/dec_final_profile.json` confirms decode per-call kernel timings unchanged.

### 13.5 Benchmark validity checks

- Run 1: 118 raw records, all HTTP 200, 0 errors; Run 2: 118 raw records, all HTTP 200, 0 errors; both raw JSONs include lifecycle checks, model equivalence (`exact_same_artifact_bytes=true`), prompt metadata, and adapter probe. GPU memory when both models loaded: ~10,648 MiB (as baseline); post-unload/release values recorded in JSON; existing services on 28780/11434 remained running after cleanup.

---

## 14. Remaining Bottlenecks

1. **Short-prefill MMQ kernel time is still the majority** (128-token final kernel 13.41 ms: tiled gate/up 3.94 ms + SK add/plain/fixup 2.23+1.71+1.59+0.33+1.30 ≈11.1 ms GEMM-related). J=128 token tiles were tested and rejected on this ENR kernel because register pressure (255 regs, local spills 72 B Q4/24 B Q6) and occupancy-1 loss exceed the weight-reuse gain; a future J=128 port would require upstream-equivalent register/instruction scheduling and likely occupancy-1 config, which was not proven here.
2. **Fixup kernel + launch overhead:** 140 extra fixup launches per short prefill; fixup kernel 1.30 ms at 128 and 1.06 ms at 517; host launch ~4.1 ms at 128 (25% of profiled wall). The fixup grid uses upstream layout (`blocks × I/warp_size` = `140 × 4` blocks), which is a measurable remaining cost; a CUDA graph or fused/compacted fixup launch could remove much of the host/launch cost (upstream uses graphs).
3. **CUDA graphs not implemented:** llama.cpp/Ollama decode/prefill benefit from captured graph reuse (`USE_GRAPHS=1`, `graphs reused=9716`, `graph reallocs=0`); ENR still launches 507/647 prefill kernels and ~200+ decode kernels/token individually from Java/FFM on the default stream. Implementing capture/replay safely requires stable graph buffers and per-token/per-request parameter update (token id, position, KV length, dynamic prefill pointers); this was not undertaken in this task and remains the largest host-side optimization opportunity for both short prefill and decode. It was also explicitly deferred by the prior adapter audit for capture/update complexity.
4. **Decode remains weight-streaming/latency bound:** ~80% of decode kernel time is Q4/Q6 GEMV (`gate_up_silu_q4_k` ~45.2 µs/call, `gemv_q4_k_add` ~18.4 µs, `qkv_rope_fused` ~20–22 µs, `gemv_q6_k_add` ~29.6 µs, logits GEMV ~383 µs/token), plus 57 rmsnorm launches/token and attention at long KV (~0.51 ms/token at 1024). Existing DP4A opt-in and paired-row gate/up reuse were measured slower and reverted; a true MMVQ-style quantized-activation kernel without extra per-op launch overhead (or fused into prior kernels/graph) remains future work.
5. **Long-prefill gap vs Ollama:** at 1024–8192 ENR remains 0.87–0.92× Ollama prefill (e.g., 8192 11,086 vs 12,613 tok/s), where stream-K is inactive by the upstream efficiency rule and attention reaches 183 ms (25.8% of baseline kernel); attention kernel work (FA equivalence, KV staging) and GEMM J/occupancy scheduling remain. At 4096/8192, MMQ GEMM and attention both contribute; no speculative change was made without a measured win.
6. **Measurement limitations:** `nsys`/`ncu` unavailable; no hardware DRAM/occupancy/register counters (NOT VERIFIED); CUDA-event profiling adds per-launch event overhead and run-to-run variance is visible in both ENR and Ollama medians (notably Ollama 128 decode/prefill outliers); benchmark correctness/performance claims are limited to the tested single-request Llama 3.2 3B Q4_K_M workload. Multi-session concurrency was not improved (existing `gpuLock`/single stream serialization unchanged), and Qwen2/Qwen3 future standard-adapter reuse was not real-model tested (code-level shared contract only).

---

## 15. Files Changed and Evidence Index

**Source/config/test files changed in this task:**
- `enr-compute-cuda/src/main/cuda/prefill_kernels.cu`
- `enr-compute-cuda/src/main/resources/ai/enr/compute/cuda/enr_prefill_kernels.ptx`
- `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java`
- `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaDriver.java`
- `enr-runtime/src/main/java/ai/enr/runtime/GpuTransformer.java`
- `enr-tests/src/test/java/ai/enr/tests/MmqMmaNumericalTest.java`

**New report files:**
- `ENR_LLAMA3_REFERENCE_BASED_OPTIMIZATION_REPORT.md` (this file)
- `ENR_LLAMA3_REFERENCE_BASED_OPTIMIZATION_REPORT.json`

**New preserved evidence directory:** `ENR_LLAMA3_REFERENCE_OPTIMIZATION_EVIDENCE_2026-12-19/`
- `raw/`: `baseline_prefill_profile.json`, `baseline_decode_profile.json`, `baseline_benchmark_raw.json`, `step1_prefill_profile.json`, `step1_j128_trial.patch`, `step2_sk_prefill_profile.json`, `tune_no-sk.json`, `tune_no-sk2.json`, `tune_occ140.json`, `tune_nsm70.json`, `prefill_final_profile.json`, `dec_final_profile.json`, `dec_gatepair_profile.json`, `benchmark_raw_run1.json`, `benchmark_raw.json`, `decode_raw_records.json`, `decode_raw_records_run1.json`, `prefill_raw_records.json`, `prefill_raw_records_run1.json`, `adapter_probe.txt`, `report_metrics.json`, `source_provenance_refs.txt`, `optimization_implementation.patch`, `final_source_sha256.txt`.
- `logs/`: `baseline_prefill_profile.log`, `baseline_decode_profile.log`, `step1_prefill_profile.log`, `step1_tests.log`, `step2_sk_prefill_profile.log`, `step2_streamk_tests.log`, `step2b_mmq_test.log`, `tune_no-sk.log`, `tune_no-sk2.log`, `tune_occ140.log`, `tune_nsm70.log`, `quick_default.log`, `quick_dp4a.log`, `quick_gatepair_1.log`, `quick_gatepair_2.log`, `dec_gatepair_profile.log`, `prefill_final_profile.log`, `dec_final_profile.log`, `mvn_final.log`, `gated_final.log`, `benchmark_final_run1.log`, `benchmark_final.log`, `enr_benchmark_server.log`, `ollama_runner_evidence.log`, `ollama_libggml_cuda_symbols.txt`.
- `scripts/`: `baseline_run_bench.py`, `run_bench_final.py`, `QuickBench.java`, `EnrProfilePrefill.java`, `EnrProfileDecode.java`.
- `manifest_sha256.txt`: SHA-256 manifest of all evidence files (54 entries before reports; reports are outside evidence dir). Original raw working copies remain in `/tmp/opencode/enr_ref_opt_2026-12-19/`.

No files in `llama.cpp`, Ollama installation/model store, or unrelated ENR reports were modified. Pre-existing dirty/untracked repository files from earlier tasks were left untouched.

---

## 16. Build and Tests

**Build/PTX:**
- `python3 scripts/compile_prefill_ptx.py` after final source restore: wrote `enr_prefill_kernels.ptx` (**2,865,095 bytes**, arch `sm_120`).
- `mvn -q -pl enr-compute-cuda,enr-runtime -am -DskipTests package` succeeded.
- Full Maven reactor (`mvn test` with `JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64`, `JAVA_HOME/bin` first in PATH): **BUILD SUCCESS**, **522 tests run, 0 failures, 0 errors, 65 skipped**, total 1:03 min (`logs/mvn_final.log`; module summaries: 40, 16, 19, 22, 49 (8 skipped), 15, 361 (57 skipped) across modules/classes).

**Gated real-model CUDA suite** (`mvn -q -pl enr-tests -am -Dtest=... -Dsurefire.failIfNoSpecifiedTests=false -Denr.model.path="$MODEL" test`): **BUILD/RUN SUCCESS — 25 test cases, 0 failures, 0 errors, 0 skipped** (`logs/gated_final.log` and surefire reports):
- `CriticalRemediationRealGpuTest` 5/5; `GpuConcurrentTest` 1/1; `GpuAcceptanceTest` 1/1; `MultiWarpAttentionTest` 3/3; `RealQuantizedCudaTest` 1/1; `PrefillKernelsTest` 6/6; `MmqMmaNumericalTest` 1/1 (now includes stream-K vs tiled/determinism); `GpuUnloadDuringInferenceTest` 1/1; `LlamaQualityRegressionTest` 2/2 (`quality regression answer: COBALT-2749`); `GpuPrefillAndLifecycleTest` 1/1 (`prefill tokens=300 maxDiff=0.2446678876876831 argmax 39935 vs 39935 vram_after_warm=2011772928 vram_after_release=2011772928 vram_after_8_sessions=2011772928`); `GqaDecodeSplitAttentionTest` 1/1 (`split decode parity: tokens=100 maxAbsLogitDiff=5.68389892578125E-4`); `CudaContextLifecycleTest` 2/2.
- Key kernel test output: `tensor-core prefill q4_k maxDiff=4.4167041778564453E-4 rel=2.0479230577895698E-4`; `attention prefill maxDiff=2.9802322387695312E-8`; split parity/quality outputs above.

**Final benchmark validation:** `python3 /tmp/opencode/enr_ref_opt_2026-12-19/scripts/run_bench_final.py` completed twice (run 1 16:48:47–16:50:59; run 2 16:51:24–16:53:34); each produced 118 raw records with all HTTP 200 and zero errors; raw JSONs show identical model hash, token counts, adapter probe, and lifecycle cleanup; production ENR 28780 and Ollama 11434 status recorded after cleanup.

**Verification classification by item:**
- **VERIFIED:** PTX compilation, Maven reactor, gated real-model tests, stream-K direct numerical/determinism checks, lifecycle VRAM equality, final benchmark runs (all 200/no errors), API prefill 128/512 improvements, controlled kernel/wall A/B at 128/256, no decode kernel regression in profile.
- **PARTIALLY VERIFIED:** numerical agreement is tolerance-bounded (stream-K vs tiled relRMS ≤1e-5 in direct test; 300-token maxDiff 0.2447 vs sequential path; not bitwise identical due summation order); real-model reuse is verified for Llama3Adapter only (Qwen2/Qwen3 standard-adapter reuse remains code/contract-level, not real-model tested); long-prompt unchanged results are single-run/5-rep API evidence with environment noise; concurrency unchanged and only existing test-level verification.
- **NOT VERIFIED:** hardware occupancy/DRAM counters, `nsys`/`ncu` traces (tools unavailable), CUDA graph behavior (not implemented), multi-request concurrency improvements (not implemented), and full parity vs Ollama on long context/decode (remains below 1.0× on several targets).

---

## 17. Raw Profiling, JSON, Logs and Traces Index

- **Baseline:** `/tmp/opencode/enr_simple_bench_2026-12-19/raw/benchmark_raw.json`, `.md`/`.json` preserved report; copied baseline in evidence `raw/baseline_benchmark_raw.json`; `raw/baseline_prefill_profile.json`, `raw/baseline_decode_profile.json`.
- **Stream-K implementation / ablation evidence:** `raw/tune_no-sk.json` (controlled SK-disabled baseline), `raw/tune_no-sk2.json` (repeat), `raw/tune_occ140.json` (140-block SK), `raw/tune_nsm70.json` (70-block SK), `raw/prefill_final_profile.json`, `raw/step2_sk_prefill_profile.json`, `raw/step1_prefill_profile.json` and `raw/step1_j128_trial.patch` (rejected J=128).
- **Decode trials:** `raw/dec_gatepair_profile.json`, `logs/quick_default.log`, `logs/quick_dp4a.log`, `logs/quick_gatepair_1.log`, `logs/quick_gatepair_2.log`, `raw/dec_final_profile.json`, `raw/baseline_decode_profile.json`.
- **Final benchmark:** `raw/benchmark_raw_run1.json`, `raw/benchmark_raw.json`, `raw/decode_raw_records_run1.json`, `raw/decode_raw_records.json`, `raw/prefill_raw_records_run1.json`, `raw/prefill_raw_records.json`, `logs/benchmark_final_run1.log`, `logs/benchmark_final.log`, `logs/enr_benchmark_server.log`.
- **Reference/service evidence:** `raw/source_provenance_refs.txt`, `logs/ollama_runner_evidence.log`, `logs/ollama_libggml_cuda_symbols.txt`; llama.cpp source inspected at commit `eb25b7263e1604b4382295563f5a924002d6f87c`; Ollama runner `0.9.0-dev build 1 commit 6c01da627`, service 0.40.16.
- **Build/test evidence:** `logs/mvn_final.log`, `logs/gated_final.log`, `logs/step1_tests.log`, `logs/step2_streamk_tests.log`, `logs/step2b_mmq_test.log`.
- **Hashes/manifest:** `raw/final_source_sha256.txt`, `raw/optimization_implementation.patch`, `manifest_sha256.txt`; `raw/report_metrics.json` contains the generated before/after/profile summary tables used in this report.

---

## 18. PASS / FAIL / CONDITIONAL

### PASS (implemented and verified)
- Shared reusable stream-K MMQ prefill implementation with upstream llama.cpp provenance (`mmq.cuh` stream-K/fixup/efficiency), old tiled kernels and test-facing signatures preserved, no duplicate manager/runtime/engine/context, no Llama-specific engine added.
- Numerical/direct kernel verification for Q4_K/Q6_K stream-K vs tiled/determinism and existing llama.cpp-MMQ/FP16/DP4A checks passed (`MmqMmaNumericalTest` 1/1).
- Real-model correctness/quality/parity checks passed: 300-token prefill argmax identical, quality regression answer `COBALT-2749`, split-decode parity unchanged `5.68389892578125E-4`, gated suite 25/0/0, full Maven reactor 522/0/0/65 skipped.
- Lifecycle/memory checks passed exactly (`vram_after_warm == vram_after_release == vram_after_8_sessions`), unload/reload/concurrent tests passed, no production service changes.
- Final benchmark methodology preserved and executed twice: all HTTP 200, 0 errors, identical prompts/token counts/model bytes; prefill 128 **+28.53%/+32.81%**, prefill 512-prompt (517–519 tokens) **+5.50%/+5.08%**, controlled kernel 128 **-24.3%**, 256 **-12.0%**, long prefill unchanged within ±1%.
- Rejected trials documented and reverted cleanly without destructive Git (J=128; gate/up pair; DP4A enable); final source contains only verified stream-K changes.

### CONDITIONAL / PARTIALLY VERIFIED
- **Performance improvement is conditionally shape-dependent:** stream-K activates only for `seq >= 64` and tile-wave efficiency `< 90%`; at 1024–8192 (and exact 512/1024 multiples with ≥90% efficiency) the tiled path is unchanged. The API 512 target activates stream-K because generated prompts are 517–519 tokens (9 token tiles), while exact-512 kernel profiling shows no SK; report distinguishes these.
- **Numerical agreement is tolerance-bounded:** stream-K changes FP32 K-block accumulation order; direct test relRMS ≤1e-5 vs tiled, 300-token sequential diff 0.2447 within test tolerance, argmax/quality unchanged; not bitwise identical.
- **Run-to-run variance:** Ollama/ENR medians vary between runs (e.g., Ollama prefill-128 run 2 outlier 3,985 tok/s in one rep, run 1 decode-128 236.71 vs baseline 268.37; ENR decode 512 -3.36% run 2 within stdev/no decode source change); long-prompt deltas ≤1% are noise. Primary short-prefill claim is supported by both API runs and controlled same-binary A/B.
- **Reuse for future standard adapters** is architectural/code-gated (`supportsMmqMma`, generic layout/shape) and not real-model tested on Qwen2/Qwen3 in this task.
- **Concurrency** remains serialized under existing `gpuLock`/single stream; no concurrency change was made or claimed beyond existing tests.

### FAIL / NOT ACHIEVED / NOT VERIFIED
- **Decode target `ENR/Ollama > 1.0` and decode optimization:** not achieved/attempted in production; decode code path unchanged, run 2 ratios 0.936–0.985× Ollama, and existing DP4A/paired gate-up trials were slower. Remaining decode bottleneck is weight-streaming GEMV plus launch/graph overhead.
- **Long-context prefill parity vs Ollama:** not achieved at 1024–8192 (run 2 ENR/Ollama 0.8747–0.9204); attention at 8192 (~183 ms baseline kernel) and MMQ memory/occupancy remain.
- **CUDA graphs:** not implemented; verified as upstream/Ollama technique but requires dynamic graph-buffer/parameter handling beyond this task's isolated optimization scope.
- **Hardware-counter proof:** `nsys`/`ncu`/occupancy/DRAM counters unavailable; occupancy/register/spill evidence is from `cuFuncGetAttribute`/profiles, not hardware counters (NOT VERIFIED).
- **No claim of completion of unverified components:** Qwen2/Qwen3/Qwen4/MiMo/DeepSeek adapters were not modified or real-model tested for the new path.
