# ENR CUDA Final Stabilization Report

**Date:** 2026-12-20  
**Repository:** `/home/petr/git/enr-221126`  
**Version:** ENR 2.6.12-SNAPSHOT, Java 25  
**Head:** `00eb1fd543c882a1e4ba65e28c24098b73df2b95` (uncommitted working tree; no Git mutations)  
**Companion JSON:** `ENR_CUDA_STABILIZATION_REPORT.json`  
**Evidence directory:** `ENR_STABILIZATION_EVIDENCE_2026-12-20/logs/`  
**Previous wave reference:** `ENR_CUDA_ARCHITECTURE_EXECUTION_REPORT.md`

---

## 1. Executive Summary and Verdicts

This stabilization wave did not restart the architecture implementation or add another inference engine/CUDA backend. It investigated the reported numerical inconsistencies, host-orchestration/lifecycle weaknesses, and remaining CUDA overheads across the 13 previous real-model CUDA-verified families, then implemented only targeted fixes using existing shared runtime primitives and existing kernels.

### 1.1 Implemented Fixes

1. **Numerical consistency — output projection:** Extended dense decode used exact quantized GEMV for all layer projections but used Q8_1-activation MMVQ only at the final vocab projection, while batched prefill used exact final logit GEMV. This produced the reported ~1e-2 final-logit difference for Gemma2/Nemotron/Qwen3-8B even though residual-stream layer differences were only ~1e-4. Extended decode now uses exact quantized GEMV for the output projection as well (existing `gemv_q4_k_warp`/`gemv_q6_k_warp`/other existing kernels). Legacy A/B property `-Denr.extended.output.mmvq=true` retained.
2. **Numerical consistency + short-prompt performance — extended prefill:** For Q4_K/Q6_K extended prefill with `seq <= 16`, the runtime now reuses existing exact FP32 batch kernels `gemv_q4_k_batch`/`gemv_q6_k_batch` instead of dequantizing each matrix to FP16 and staging FP16 activations for FP16-MMA. This reduces short-prompt batch-vs-seq relRms from ~1e-4–1e-3 to ~1e-7–3e-5 and improves short-prompt prefill speed. Longer prompts retain FP16-MMA for throughput (`-Denr.prefill.extended.exact.maxseq` configurable, default 16).
3. **Qwen4 lifecycle/stale-state fix:** `Qwen4Transformer` session reset/release now drops device-resident recurrent/conv buffers before zeroing host state and releases them on `releaseSession`/`releaseAllSessions`, under `executionLock`. Previously a cleared/reused KV session could resume from stale GPU recurrent state and session release deferred VRAM reclamation until weak-map GC/sweep.
4. **Active-unload race fix:** `ModelInstance` now serializes generation leases against forced unload with `lifecycleLock`. A request that already owns a generation lease can safely construct its engine while unload is deferred (forced unload cancels/drains it); new leases are rejected once close is requested. Previously forced unload during tokenization/engine creation could fail an active request with `Model is closing or unloaded`.
5. **Diagnostic/verification infrastructure:** Added gated `NumericalConsistencyDiagnosticsTest`, `CudaConcurrencyLifecycleStressTest` and `CudaStabilizationBenchmarkTest`, plus a generic diagnostic layer-snapshot API in `GpuTransformer`.

### 1.2 Acceptance Verdicts

| Criterion | Verdict | Evidence |
|---|---|---|
| Numerical consistency: Gemma2/Nemotron/Qwen3-8B corrections | **PASS** | Short batch-vs-seq relRms improved `8.22e-3 -> 1.92e-7` (Gemma2), `9.40e-3 -> 6.90e-7` (Nemotron), `1.04e-2 -> 3.55e-6` (Qwen3-8B); top-1/top-5/greedy preserved |
| First-divergence analysis | **PASS** | Per-layer diagnostic snapshots + CPU/CUDA comparisons; root cause isolated to output MMVQ and FP16-MMA prefill rounding |
| Concurrency/lifecycle across STANDARD/HYBRID/DEEPSEEK/NEMOTRON_H/QWEN4 | **PASS** | Stress logs all five executor kinds; 0 failures; VRAM delta 0 after session release; cancellation/reset/reload/active-unload PASS |
| Performance optimization before/after | **PASS** | Gemma2 6-token prefill median `31.118 -> 20.678 ms` (`-33.5%` latency, `+50.5%` tok/s); 16-token `36.162 -> 23.173 ms`; long-prompt regression avoided by threshold |
| 13-family controlled benchmark | **PASS** | All 13 accepted benchmark runs started/ended with `>=15.3 GiB` free VRAM; all fallback maps `{}`; VRAM reclaimed |
| Full Maven reactor | **PASS** | **608 tests, 0 failures, 0 errors, 107 skipped** (`mvn -q clean test`) |
| Architecture preservation | **PASS** | No duplicate engine/backend/session/KV manager; no new CUDA kernels in this wave; existing tolerances unchanged; architecture differences remain in adapters/specs |
| Blocked/unsupported architectures explicitly documented | **PASS** | Section 10 |

---

## 2. Repository, Environment and Evidence

- Repository: `/home/petr/git/enr-221126`, HEAD `00eb1fd543c882a1e4ba65e28c24098b73df2b95`.
- Java: OpenJDK `25.0.5.1` (`JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64`).
- GPU: NVIDIA GeForce RTX 5070 Ti, 16303 MiB, driver `595.112.07`.
- Independent `llama.cpp` oracle/provenance commit: `eb25b7263e1604b4382295563f5a924002d6f87c` (`2026-08-25T09:05:24+03:00`), inspected read-only; no `llama.cpp` or Ollama modification.
- External benchmark contention: `/tmp/evo-llm-benchmark/phase2/run_test.py` and Ollama `llama-server` intermittently occupied GPU throughout the session. No external process was terminated. Contended benchmark/test attempts were rejected or retried; accepted benchmark runs had `>=15.3 GiB` free VRAM at both start and end (Section 5).
- All evidence logs: `ENR_STABILIZATION_EVIDENCE_2026-12-20/logs/`.

---

## 3. Numerical Consistency Investigation

### 3.1 Method

- Added `GpuTransformer.forwardLayerSnapshots(ids, kv, batched)` (diagnostic only) capturing the residual stream after embedding and every decoder layer for both batched prefill and token-by-token decode schedules.
- Compared:
  - batched prefill vs token-by-token CUDA decode (`forwardSequential`),
  - both against CPU `Transformer` reference logits on the same prompt,
  - per-layer residual relRms/maxAbsDiff and token-0 residual relRms,
  - full logits relRms/maxAbsDiff, top-1, top-5 overlap and 8-step greedy token sequences,
  - short prompts (5–6 tokens) and long prompts (96 tokens).
- Tested deliberately without changing existing tolerances.

### 3.2 Root Cause Isolation

For all three highlighted architectures, per-layer residual streams diverged only at ~1e-4 or less before the final fix, while final logits diverged at ~1e-2 and sequential-vs-CPU logits were ~1e-2 even though batched-vs-CPU logits were ~1e-4:

| Architecture | Original max residual layer relRms | Original batched-vs-CPU logits | Original seq-vs-CPU logits | Original batched-vs-seq logits |
|---|---:|---:|---:|---:|
| Gemma2 | `1.37e-4` (layer 26) | `1.85e-4` | `8.23e-3` | `8.22e-3` |
| Nemotron | `4.98e-3` (layer 1), steady ~`2.1e-4` | `9.74e-4` | `9.43e-3` | `9.40e-3` |
| Qwen3-8B | `1.02e-4` (layer 35) | `4.82e-4` | `1.04e-2` | `1.04e-2` |

**Operation 1 — final output projection precision mismatch:** `decodeOneExtended` used `quantize_q8_1_decode` + `mmvq_q4_k`/`mmvq_q6_k` for the output weight when `mmvqSupported(outputType, dModel)` was true, whereas batched prefill computed final logits with exact quantized GEMV. For Q6_K output weights this introduced the dominant ~1e-2 relRms logit divergence. **Fix:** extended decode uses exact `gemvWarpAny` for output (existing `gemv_q4_k_warp`/`gemv_q6_k_warp` or other existing quantized GEMV kernels). After only this fix, short relRms dropped to Gemma2 `1.85e-4`, Nemotron `9.74e-4`, Qwen3-8B `4.84e-4`, and seq-vs-CPU dropped to `6.0e-7`, `1.49e-6`, `9.68e-6` respectively.

**Operation 2 — FP16-MMA prefill residual rounding:** after output exactness, residual differences remained because Q4_K/Q6_K batched prefill dequantizes each weight matrix to FP16 and stages FP16 activations into the FP16 MMA kernel, while token-by-token decode reads GGML blocks directly with FP32 accumulation. This is expected floating-point variation of the throughput-oriented MMA kernel (not a layout/mask/norm defect); it was confirmed by per-layer snapshots starting at layer 1 and remaining ~1e-4–5e-3. For short prompts (`seq <= 16`), the runtime now reuses existing exact FP32 batch kernels `gemv_q4_k_batch`/`gemv_q6_k_batch`; residual and logit differences drop to ~1e-7–3e-5. For longer prompts the FP16-MMA path remains for throughput; long-context batch-vs-seq differences stay `~1.3e-4–8.4e-4`, with all top-1/top-5/greedy outputs matching.

**Standard Llama/Qwen2 classification:** the standard path (unchanged) uses MMQ-MMA INT8-activation prefill and MMVQ Q8_1 decode, producing `2.6–4.2e-2` relRms batch-vs-seq/CPU. This is the expected approximation of those intentionally optimized kernels, not a new defect; top-1, 5/5 top-5 (short) and greedy sequences match. It was not changed to preserve the established Llama3 reference path. Llama long-context top-5 overlap was 4/5 with matching top-1 and greedy sequence.

### 3.3 Before/After Correction Matrix (Highlighted Architectures)

| Architecture | Stage | Short batched-vs-seq relRms | Short vs CPU relRms | Long 96 batched-vs-seq relRms | Top-1 / Top-5 / Greedy |
|---|---|---:|---:|---:|---|
| Gemma2 | Original | `8.219e-3` | `1.853e-4` (batched) / `8.235e-3` (seq) | `4.072e-3` | match / 5/5 / identical |
| Gemma2 | Output exact only | `1.853e-4` | `5.995e-7` (seq) | `2.897e-4` | match / 5/5 / identical |
| Gemma2 | Final (output + exact small batch) | **`1.923e-7`** | `6.078e-7` (batched) / `5.995e-7` (seq) | **`2.897e-4`** | match / 5/5 / identical |
| Nemotron | Original | `9.396e-3` | `9.738e-4` (batched) / `9.428e-3` (seq) | `5.852e-3` | match / 5/5 / identical |
| Nemotron | Output exact only | `9.740e-4` | `1.492e-6` (seq) | `2.261e-4` | match / 5/5 / identical |
| Nemotron | Final (output + exact small batch) | **`6.901e-7`** | `1.419e-6` (batched) / `1.492e-6` (seq) | **`2.261e-4`** | match / 5/5 / identical |
| Qwen3-8B | Original | `1.039e-2` | `4.822e-4` (batched) / `1.038e-2` (seq) | `1.010e-2` | match / 5/5 / identical |
| Qwen3-8B | Output exact only | `4.836e-4` | `9.681e-6` (seq) | `2.324e-4` | match / 5/5 / identical |
| Qwen3-8B | Final (output + exact small batch) | **`3.548e-6`** | `1.205e-5` (batched) / `9.681e-6` (seq) | **`2.324e-4`** | match / 5/5 / identical |

Logs: `diag_gemma2*.log`, `diag_nemotron*.log`, `diag_qwen3_8b*.log`, `diag_final_*.log`.

### 3.4 Full Numerical Consistency Matrix (Final Build)

| Architecture | Artifact | Short batch-vs-seq relRms | Short batch-vs-CPU relRms | Short seq-vs-CPU relRms | Long 96 batch-vs-seq relRms | Top-1/Top-5/Greedy parity | Classification |
|---|---|---:|---:|---:|---:|---|---|
| Llama3 | Llama-3.2-3B Q4_K_M | `3.301e-2` | `2.719e-2` | `1.193e-2` | `3.635e-2` | top1 match; 5/5 short, 4/5 long top5; greedy identical | Expected standard MMQ-MMA vs MMVQ quantization variation |
| Qwen2 | Qwen2.5-1.5B Q4_K_M | `3.400e-2` | `2.612e-2` | `1.933e-2` | `4.191e-2` | match; 5/5; greedy identical | Expected standard quantization variation |
| Qwen3-0.6B | Qwen3-0.6B Q4_K_M | `7.544e-7` | `3.544e-6` | `3.963e-6` | `8.446e-4` | match; 5/5; greedy identical | Exact short path; long FP16-MMA expected variation |
| Qwen3-8B | Qwen3-8B Q2_K | `3.548e-6` | `1.205e-5` | `9.681e-6` | `2.324e-4` | match; 5/5; greedy identical | Exact short path; long FP16-MMA expected variation |
| Gemma | Gemma 2B Q4_K_M | `1.299e-7` | `6.758e-7` | `6.861e-7` | `1.349e-4` | match; 5/5; greedy identical | Exact short path; long expected variation |
| Gemma2 | Gemma2 2B Q4_K_M | `1.923e-7` | `6.078e-7` | `5.995e-7` | `2.897e-4` | match; 5/5; greedy identical | Exact short path; long expected variation |
| Gemma3 | Gemma3 270M Q8_0 | `9.662e-7` | `9.561e-7` | `1.508e-6` | `6.686e-6` | match; 5/5; greedy identical | Exact Q8 path; tiny accumulation ordering |
| Phi2 | Phi2 Q4_K_M | `3.373e-5` | `6.501e-5` | `6.583e-5` | `5.276e-4` | match; 5/5; greedy identical | Exact short path; first >1e-6 at layer 30 |
| Phi3 | Phi3-mini Q4_K_M | `1.216e-6` | `1.360e-5` | `1.459e-5` | `5.293e-4` | match; 5/5; greedy identical | Exact short path; long expected variation |
| Nemotron | Minitron 4B Q4_K_M | `6.901e-7` | `1.419e-6` | `1.492e-6` | `2.261e-4` | match; 5/5; greedy identical | Exact short path; long expected variation |
| DeepSeek V1 | DeepSeek-MoE-16B Q2_K | `maxAbs 2.003e-5` | `relRms 5.373e-7` | n/a (single per-op schedule) | n/a | oracle `8913 -> 11` | Shared per-op CUDA path verified |
| Nemotron-H | Nemotron-H-8B Q2_K | `maxAbs 2.575e-5` | `relRms 1.719e-6` | n/a (single per-op schedule) | n/a | oracle `6993 -> 1046`; reset PASS | Shared per-op CUDA + Mamba2 resident state |
| MiMo / Qwen35 | MiMo-V2.6 Q8_0 | `max logit diff 2.193e-5` | CPU comparison | n/a (per-token hybrid) | n/a | oracle 10/10 exact; fallbacks{} | Hybrid CUDA with existing fused Q8 decode blocks |
| Qwen4 | qwen4.gguf | CUDA tokens match CPU generation | same tokens/text | n/a (per-token executor) | n/a | `[11751,13,561,6511]` `" Paris. The capital"`; fallbacks{} | QWEN4 executor CPU/CUDA equivalence |

All logits finite; no tolerance weakened; greedy sequences (8 steps short, 4 steps long where applicable) identical across batched/sequential paths for all tested dense models.

---

## 4. Concurrency and Lifecycle Verification

### 4.1 Lifecycle Defects Found and Fixed

- **Qwen4 resident-state reuse/reclamation:** `Qwen4Transformer.releaseSession`/`releaseAllSessions` only removed host `State`; `CudaBackend.residentStatePtr` buffers for recurrent/conv arrays stayed resident until weak-map GC/sweep. `State.reset()` on `kv.size()==0` zeroed host arrays without releasing resident GPU buffers, so reused/cleared sessions could run from stale GPU recurrent state. Fixed by releasing resident buffers on reset/release under `executionLock`; verified with `STRESS RESET kind=QWEN4/qwen4exp clearedSessionMatchesBaseline=true`.
- **Model unload vs active request:** `ModelInstance.newGenerationEngine` rejected `UNLOADING` even when the same request already called `beginGeneration`, and `beginGeneration` could race with close. Forced unload during long prompt tokenization could fail with `Model is closing or unloaded` instead of cancelling/draining. Fixed with `lifecycleLock`; verified active forced unload: `reason=CANCELLED generated=0 unloadMs=1828.26 closed=true`, then reload inference works.

### 4.2 Stress Results by Executor Kind

Logs under `ENR_STABILIZATION_EVIDENCE_2026-12-20/logs/stress_*.log`.

| Executor kind / model | Concurrent first init | Sustained requests | Sessions/release VRAM | Cancellation | Reset/reload |
|---|---|---|---|---|---|
| **STANDARD** Gemma3 270M Q8_0 | 4 threads, 4/4 success, max 507.44 ms | 4 threads × 8 = 32, 0 failures, p50 41.03 ms, p95 60.00 ms, max 65.14 ms | steady = end = `301,092,864 B` (delta 0) | decode CANCELLED generated=1; prefill(64) CANCELLED generated=0, 10 ms | reload output `[992,506,1638]`, 1431.05 ms; close VRAM 0 |
| **STANDARD** DeepSeek V1 16B Q2_K | 4 threads, 4/4 success, max 8486.78 ms | 4 threads × 2 = 8, 0 failures, p50 1342.55 ms, p95 1629.17 ms | steady = end = `4,714,905,600 B` (delta 0) | decode CANCELLED 1; prefill(8) CANCELLED 0, 321 ms | reload `[8913,13]`, 14966.67 ms; close VRAM 0 |
| **HYBRID** MiMo Q8_0 | 4 threads, 4/4 success, max 14678.78 ms | 4 threads × 1 = 4, 0 failures, p50 530.66 ms, p95 744.05 ms | steady = end = `8,437,497,856 B` (delta 0) | decode CANCELLED 1; prefill(12) CANCELLED 0, 265 ms | reload `[11751]`, 21516.20 ms; close VRAM 0 |
| **NEMOTRON_H** Nemotron-H 8B Q2_K | 4 threads, 4/4 success, max 6111.57 ms | 4 threads × 2 = 8, 0 failures, p50 1113.87 ms, p95 1195.28 ms | steady = end = `2,968,846,336 B` (delta 0) | decode CANCELLED 1; prefill(16) CANCELLED 0, 428 ms | reload `[6993,1046]`, 11891.72 ms; close VRAM 0 |
| **QWEN4** qwen4.gguf | 4 threads, 4/4 success, max 41686.69 ms | 4 threads × 1 = 4, 0 failures, p50 1495.11 ms, p95 2158.24 ms | steady = end = `7,641,609,216 B` (delta 0) | decode CANCELLED 1; prefill(8) CANCELLED 0, 609 ms | cleared reused KV matches baseline; reload `[11751]`, 52906.25 ms; close VRAM 0 |
| **DEEPSEEK** synthetic DeepSeek2 fixture | 4 threads, 4/4 prefix match | 4 threads × 8 = 32, 0 failures, VRAM `98,304 B` | closed leak 0 | decode CANCELLED; prefill(512 fixture tokens) CANCELLED | fresh backend reload `[3,2,1]`; close VRAM 0 |
| **Runtime switching / active unload** Gemma3 270M ↔ Qwen3-0.6B | n/a | 2 load/infer/unload cycles: A `[992,506]`, B `[12095,13]` | both backends closed and VRAM 0 each cycle | active forced unload: reason CANCELLED, generated 0, unload 1828.26 ms | reload inference `[992,506]`; backend closed VRAM 0 |

No cross-session contamination, stale device pointer, deadlock, session leak or VRAM release failure occurred in accepted runs. Independent KV caches and hybrid recurrent states remained isolated across concurrent threads.

---

## 5. Performance Investigation and Benchmarks

### 5.1 Optimizations Implemented (Before/After)

#### A. Exact batch kernel reuse for short extended prefill (`seq <= 16`)

A/B on Gemma2 2B Q4_K_M under controlled GPU (all runs free VRAM 15.5 GiB except desktop):

| Prompt length | Mode | Prefill median | Prefill tok/s | TTFT | Kernel launches / kernel ms (profile prefill+1 decode) | Accuracy |
|---:|---|---:|---:|---:|---|---|
| 6 tokens | Original (FP16-MMA prefill, MMVQ output) | `31.118 ms` | `192.82` | `31.118 ms` | 1077 launches / 37.245 ms | short batch-vs-seq relRms `8.22e-3` |
| 6 tokens | Output exact only (FP16-MMA prefill) | `30.978 ms` | `193.69` | `30.978 ms` | 1076 / 37.203 ms | relRms `1.85e-4` |
| 6 tokens | **Final (output exact + exact batch)** | **`20.678 ms`** | **`290.17`** | **`20.678 ms`** | **894 / 26.136 ms** | **relRms `1.92e-7`** |
| 16 tokens | FP16-MMA | `36.162 ms` | `442.45` | `36.162 ms` | — | — |
| 16 tokens | **Exact batch** | **`23.173 ms`** | **`690.47`** | **`23.173 ms`** | — | — |
| 96 tokens | FP16-MMA | `39.19 ms` | — | — | — | long relRms `2.90e-4` |
| 96 tokens | Exact batch (if force-enabled) | `99.58 ms` | — | — | — | long relRms `1.80e-7` |

- Short-prompt prefill median improved **33.5%** (`31.118 -> 20.678 ms`, `+50.5% tok/s`) and 16-token improved **35.9%** (`36.162 -> 23.173 ms`).
- Exact-batch short-prompt timing reproduced across diagnostics: exact `21.22–21.27 ms` vs FP16 `31.12–31.60 ms`.
- Long 96-token exact batch was 2.54× slower (`99.58` vs `39.19 ms`), so threshold 16 keeps FP16-MMA for longer prompts and avoids regression.
- Decode median latency changed `4.661 -> 4.207 ms` (14-token? 6-token workload; within run-to-run jitter); no decode regression is claimed beyond the measured A/B. Exact output removes one Q8_1 quantization launch per decode token (1077 -> 1076 profile launches with prefill unchanged).
- Greedy token sequences were identical across original, output-only and final modes.

#### B. Validation of optimization decision

- No new CUDA kernels were added; all changed paths reuse existing kernels.
- Existing numerical tolerances were not changed.

### 5.2 Controlled 13-Family Benchmark

**Conditions:** real GGUF bytes (SHA256 below), Java 25, RTX 5070 Ti; prompt length 32 tokens (Gemma3/Qwen3 etc) except MiMo 12 tokens and Qwen4 8 tokens; decode 8 tokens for dense or 3–4 for heavy; prefill 3 reps (median/p95); decode latency percentiles over decode tokens; concurrent sessions 2–4 with equal prefill+decode workload per session; accepted runs started/ended with `>=15.3 GiB` free VRAM (contended attempts discarded, no external process killed). Overhead profile run disables CUDA graphs to expose per-kernel timing. Single-run measurements remain sensitive to host CPU/OS scheduling; values are not claimed as absolute hardware ceilings.

| Family / label | Model (quant) | SHA256 (prefix/full in JSON) | Warm / steady VRAM | Prefill median (32t / 12t / 8t) | TTFT | Decode mean / median / p95 | Decode tok/s mean | 4-session or 2-session throughput (single task -> concurrent) | Kernel launches / kernel vs non-kernel wall | Peak VRAM | Fallbacks |
|---|---|---|---:|---:|---:|---|---:|---|---:|---:|---|
| llama3 | Llama-3.2-3B Q4_K_M | `dde5aa3f...` | 1918.58 MB / 3119.81 ms warm | 15.873 ms (2015.97 tok/s) | 15.873 ms | 4.312 / 3.480 / 9.614 ms | 231.90 | 145.84 -> 121.19 tok/s (4 sessions) | 791 / 25.214 ms kernel vs 11.458 ms non-kernel (31.2%) | 2045.09 MB | {} |
| qwen2 | Qwen2.5-1.5B Q4_K_M | `6a1a2eb6...` | 1064.55 MB / 2627.57 ms | 11.895 ms (2690.29 tok/s) | 11.895 ms | 2.488 / 2.389 / 2.963 ms | 401.99 | 204.12 -> 173.21 tok/s (4) | 791 / 21.485 vs 15.784 ms (42.4%) | 1105.77 MB | {} |
| qwen3 | Qwen3-8B Q2_K | `a075639b...` | 3124.27 MB / 5855.63 ms | 446.670 ms (71.64 tok/s) | 446.670 ms | 20.759 / 19.805 / 27.407 ms | 48.17 | 7.86 -> 7.79 tok/s (2) | 1194 / 466.724 vs 4.928 ms (1.0%) | 3374.34 MB | {} |
| gemma | Gemma 2B Q4_K_M | `f551e329...` | 1555.70 MB / 2851.36 ms | 33.594 ms (952.56 tok/s) | 33.594 ms | 4.186 / 3.461 / 9.101 ms | 238.87 | 87.88 -> 76.23 tok/s (4) | 674 / 38.075 vs 8.048 ms (17.4%) | 1669.19 MB | {} |
| gemma2 | Gemma2 2B Q4_K_M | `e0aee850...` | 1624.38 MB / 3550.58 ms | 51.781 ms (617.99 tok/s) | 51.781 ms | 5.175 / 4.269 / 11.481 ms | 193.22 | 78.60 -> 62.26 tok/s (4) | 1076 / 42.321 vs 7.452 ms (15.0%) | 1884.28 MB | {} |
| gemma3 | Gemma3 270M Q8_0 | `d156a515...` | 287.14 MB / 960.19 ms | 5.628 ms (5685.77 tok/s) | 5.628 ms | 3.054 / 2.033 / 8.806 ms | 327.41 | 249.61 -> 142.59 tok/s (4) | 656 / 15.385 vs 49.595 ms (76.3%)* | 340.00 MB | {} |
| phi2 | Phi2 Q4_K_M | `32435666...` | 1706.26 MB / 3590.64 ms | 85.661 ms (373.56 tok/s) | 85.661 ms | 6.473 / 5.454 / 13.675 ms | 154.48 | 38.16 -> 36.84 tok/s (4) | 1192 / 92.771 vs 5.123 ms (5.2%) | 1925.57 MB | {} |
| phi3 | Phi3-mini Q4_K_M | `28a89b4d...` | 2281.91 MB / 5532.44 ms | 113.791 ms (281.22 tok/s) | 113.791 ms | 9.278 / 7.397 / 16.026 ms | 107.78 | 28.11 -> 27.83 tok/s (4) | 1094 / 122.632 vs 5.845 ms (4.5%) | 2530.20 MB | {} |
| nemotron | Minitron 4B Q4_K_M | `d9ce6419...` | 2566.89 MB / 6758.61 ms | 43.975 ms (727.69 tok/s) | 43.975 ms | 6.568 / 5.625 / 13.032 ms | 152.25 | 62.86 -> 55.27 tok/s (4) | 1094 / 50.615 vs 7.234 ms (12.5%) | 2889.42 MB | {} |
| nemotron_h | Nemotron-H 8B Q2_K | `dcd51eba...` | 2831.31 MB / 6969.74 ms | 848.355 ms (37.72 tok/s) | 848.355 ms | 40.894 / 39.973 / 42.709 ms | 24.45 | 2.18 -> 2.41 tok/s (2) | 556 / 526.304 vs 222.124 ms (29.7%) | 2946.81 MB | {} |
| deepseek_v1 | DeepSeek-MoE-16B Q2_K | `7137332d...` | 5173.94 MB (steady 5290.98) / 11496.29 ms | 1123.192 ms (28.49 tok/s) | 1123.192 ms | 84.261 / 72.426 / 130.253 ms | 11.87 | 1.90 -> 2.04 tok/s (2) | 16880 / 368.723 vs 849.644 ms (69.7%) | 5303.75 MB | {} |
| mimo | MiMo-V2.6 9B Q8_0 | `c97c89c4...` | 8050.66 MB / 19084.64 ms | 326.911 ms (36.71 tok/s, 12t) | 326.911 ms | 21.935 / 21.376 / 22.697 ms | 45.59 | 11.39 -> 7.22 tok/s (2) | 996 / 71.848 vs 201.300 ms (73.7%) | 9130.27 MB | {} |
| qwen4 | qwen4.gguf mixed | `daea797e...` | 5578.61 MB (steady 6456.61) / 33389.82 ms | 1120.771 ms (7.14 tok/s, 8t) | 1120.771 ms | 225.926 / 280.426 / 319.432 ms | 4.43 | 1.68 -> 2.73 tok/s (2) | 14715 / 194.498 vs 578.478 ms (74.8%) | 6584.11 MB | {} |

`*` Gemma3 is only 270M; tiny absolute work means host/profiling overhead dominates the profile run; absolute latency is low (prefill 5.6 ms). Single-run throughput differences include host scheduling noise; see risks.

### 5.3 Remaining Overhead Investigation

| Executor / path | Exact overhead evidence (profile prefill+1 decode) | Existing ENR reuse already active | Missing fusion / reason not implemented in this wave |
|---|---|---|---|
| DeepSeek V1 (`STANDARD` non-fused) | 16,880 launches; kernel 368.723 ms vs non-kernel 849.644 ms (69.7% wall) | Shared CudaBackend matmulQuantized, rowNorm/activations, attention, quant weight slice cache, pinned model weights | Fused MoE expert kernel / persistent device-resident MoE graph; existing fused `GpuTransformer` rejects MoE by design. Implementing would require new kernels/engine-level fusion, not a safe dispatch change. |
| MiMo/Qwen35 (`HYBRID`) | 996 launches; kernel 71.848 ms vs non-kernel 201.300 ms (73.7%) | Existing `deltaBlockQ8Decode` / `deltaNetQ8Decode` fused Q8 delta decode blocks, `denseMlpQ8` fused decode, resident state cache, HybridKernels (conv/delta/rope/norm/gating) | Batched/prefill fusion of dense MLP and full-attention host orchestration; existing fused Q8 decode blocks already reused at `seq==1`; full device-resident hybrid graph not present. |
| Qwen4 (`QWEN4`) | 14,715 launches; kernel 194.498 ms vs non-kernel 578.478 ms (74.8%) | `HybridKernels` delta-rule/conv1d/gated norm/RoPE/gating/SwiGLU; bounded quantized weight cache; CUDA argmax | Per-token executor with Q4_K/Q6_K dense/expert slices; no existing Q8-only fused block applies to Q4/Q6; Qwen4-specific fused graph would be new functionality. |
| Nemotron-H (`NEMOTRON_H`) | 556 launches; kernel 526.304 ms vs non-kernel 222.124 ms (29.7%) | Mamba2 conv/scan/group-norm CUDA kernels + resident recurrent/conv state; shared Transformer attention/MLP; pinned/scoped allocator | Fuse `ssm_in` matmul + Mamba2 + `ssm_out` and attention/MLP into fewer device-resident launches; `mamba2Forward` still stages projection/weights each call. |
| Extended dense Llama-like families | Short prefill `5–114 ms`; overhead 1–5% for medium models, higher for tiny Gemma3 | Exact small batch reused; exact output GEMV reused; pinned weights; CUDA graphs/dynamic decode; row-norm/activation kernels | Extended attention does not use standard split-KV/multi-warp MMA attention; F16 KV/fused residual-add variants not generalized to arbitrary extended headDim/softcap/SWA. Future work only. |

No additional optimization was implemented where an existing fused kernel was already active or where a safe reuse could not be proven; the two delivered optimizations were measured before/after with the same model bytes.

---

## 6. CUDA Kernel Reuse vs Newly Implemented Functionality

### 6.1 New CUDA Kernels This Wave

**None.** No new PTX kernel or CUDA backend module was added in this stabilization wave.

### 6.2 Reused Existing ENR Primitives

| Existing ENR primitive | Where reused in this wave |
|---|---|
| `gemv_q4_k_batch`, `gemv_q6_k_batch` | Exact short-prompt (`seq<=16`) extended prefill dispatch |
| `gemv_q4_k_warp`, `gemv_q6_k_warp`, `gemv_q5_k_warp`, `gemv_extra_warp`, `gemv_q8_0_split_exact` | Exact extended decode output projection and existing layer projections |
| `quantize_q8_1_decode`, `mmvq_q4_k`, `mmvq_q6_k` | Standard decode path; extended only behind legacy A/B `-Denr.extended.output.mmvq=true` |
| `quantize_x_mmq_q8_1`, `gemm_q4_k_mmq_mma`, `quantize_x_q8_1`, `gemm_q4_k_mmq` | Standard Llama/Qwen2/Qwen3 fused prefill path (unchanged) |
| `argmax_f32` | `GpuTransformer.greedyToken`, standard and extended decode argmax |
| Pinned `pinnedQuantizedWeightDevicePtr`, LRU cache rules | Model-level fused weight lifetime |
| Pinned host staging + per-thread launch scratch | Existing host↔device copies and launches |
| CUDA decode graphs with dynamic params | Extended/standard decode graph capture and replay |
| Standard split-KV/GQA/F16-KV/fused gate-up-add kernels | Standard dense path (not duplicated for extended arbitrary specs) |
| `mamba2_conv_batch`, `mamba2_scan_batch`, `mamba2_group_norm`, `residentStatePtr` / `releaseResidentBuffer` | Nemotron-H hybrid execution and Mamba2 resident state |
| `deltaBlockQ8Decode`, `deltaNetQ8Decode`, `denseMlpQ8` | MiMo/Qwen35 HYBRID seq=1 decode reuse (unchanged) |
| `CudaBackend.attention`, `matmulQuantized`, `rowNorm`, activation overrides | DeepSeek V1, Qwen4, Nemotron-H shared per-op paths |

### 6.3 Upstream Provenance (`llama.cpp` `eb25b7263e1604b4382295563f5a924002d6f87c`)

- `ggml/src/ggml-cuda/mmvq.cu`: `mul_mat_vec_q` (line 546), `ggml_cuda_mul_mat_vec_q` (1249), `ggml_cuda_op_mul_mat_vec_q` (1364) — quantized vector matmul / Q8_1 activation semantics reused by standard MMVQ and previously extended output path.
- `ggml/src/ggml-cuda/mmq.cu`: `ggml_cuda_mul_mat_q` (85), `quantize_mmq_q8_1_cuda` calls (156, 236), `ggml_cuda_mul_mat_q_switch_type` (8); `mmq.cuh`: `launch_mul_mat_q` (1388) — MMQ/INT8 MMA quantized prefill reference.
- `ggml/src/ggml-cuda/norm.cu`: `ggml_cuda_op_rms_norm` (478), fused norm variants (502, 562) — normalization semantics.
- `ggml/src/ggml-cuda/unary.cu`: `ggml_cuda_op_gelu` (173), `ggml_cuda_op_silu` (185) — activation semantics.
- `ggml/src/ggml-cuda/argmax.cu`: `argmax_f32` (8), `ggml_cuda_argmax` (69) — GPU greedy argmax.
- `ggml/src/ggml-cuda/ggml-cuda.cu`: op dispatch / graph fusion paths (2063, 2129, 2244, 3963, 3973, 4005).
- `ggml/src/ggml-cuda/fattn.cu`, `fattn-common.cuh`, `fattn-mma-f16.cuh`: attention/masks/softcap semantics.
- `ggml/src/ggml-cuda/ssm-conv.cu`, `ssm-scan.cu`: Mamba2 conv/selective scan semantics; topology from `src/models/nemotron-h.cpp`.
- `ggml/src/ggml-cuda/convert.cu`: GGML quant block conversion/dequantization.
- `src/llama-graph.cpp`: `build_moe_ffn` (1897/1941) and graph construction reference.
- `src/models/{gemma,gemma2,gemma3,phi2,phi3,phimoe,nemotron,nemotron-h,nemotron-h-moe,deepseek,deepseek2,qwen35,qwen3next,mimo2}.cpp`: architecture behavior/topology provenance.

---

## 7. Files Modified / Added in Stabilization Wave

### Production source

- `enr-runtime/src/main/java/ai/enr/runtime/GpuTransformer.java` — exact output GEMV for extended decode (with A/B property); exact `seq<=16` Q4_K/Q6_K batch reuse; diagnostic layer snapshot API.
- `enr-inference/src/main/java/ai/enr/inference/Qwen4Transformer.java` — resident recurrent/conv buffer reset and release on `releaseSession`/`releaseAllSessions`/cleared KV, under `executionLock`.
- `enr-runtime/src/main/java/ai/enr/runtime/ModelInstance.java` — `lifecycleLock` generation lease vs forced unload; active leased request engine creation allowed while close deferred; new leases rejected after close.

### Tests added

- `enr-tests/src/test/java/ai/enr/tests/NumericalConsistencyDiagnosticsTest.java`
- `enr-tests/src/test/java/ai/enr/tests/CudaConcurrencyLifecycleStressTest.java`
- `enr-tests/src/test/java/ai/enr/tests/CudaStabilizationBenchmarkTest.java`

### Unchanged constraints preserved

- No new inference engine, CUDA backend, model/session manager, KV cache or hybrid-state lifecycle.
- Architecture differences remain in adapters / `DenseTransformerLayout` / `DenseTransformerSpec` / reusable executors.
- Explicit CPU fallback diagnostics preserved; all real CUDA benchmark/stress runs reported `fallbacks={}`.
- Existing numerical tolerances unchanged.
- No Git add/commit/push/reset/checkout/clean/restore; pre-existing changes preserved.

---

## 8. Complete Test Results

| Test / suite | Result |
|---|---|
| Final full Maven reactor (`mvn -q clean test`, Java 25) | **PASS — 608 tests, 0 failures, 0 errors, 107 skipped** (per module: `enr-compute-cpu` 19, `enr-compute-cuda` 22, `enr-inference` 63 [8 skipped], `enr-model-loader` 40, `enr-runtime` 15, `enr-tests` 433 [99 skipped], `enr-tokenizer` 16; log `full_reactor_test.log`) |
| `DenseFamilyCudaTest` (7 cases, all verified extended dense families + Qwen3-0.6B) | **PASS 7/7** (`final_dense_family_cuda.log`); batch-vs-seq relRms `1.3e-7..3.4e-5`; CPU relRms `6.8e-7..6.5e-5`; oracle tokens match |
| `QwenRealModelCudaTest` Qwen2.5-1.5B + Qwen3-8B | **PASS** (`final_qwen_real_cuda.log`); Qwen3-8B prefill relRms `4e-6`, decode `1e-6–2e-6`, kv-growth `5.05e-4`; argmax matches all steps |
| `Qwen4CudaGenerationTest` + `LlamaQualityRegressionTest` | **PASS** (`final_qwen4_llama.log`); Qwen4 tokens `[11751,13,561,6511]`, `fallbacks={}`; Llama answer `COBALT-2749` |
| `NumericalConsistencyDiagnosticsTest` (10 real models, short+long) | **PASS** (`diag_final_*.log`) |
| `CudaConcurrencyLifecycleStressTest` all real + synthetic + runtime | **PASS** (`stress_*.log`) |
| `CudaStabilizationBenchmarkTest` 13 families | **PASS 13/13** (`bench_*.log`), fallback `{}`, VRAM reclaimed |
| Prior-wave kernel tests `DenseExtensionKernelsTest` (6) + `Mamba2CudaTest` (1) | **PASS** (included in full reactor and prior evidence `ENR_CUDA_ARCHITECTURE_EXECUTION_EVIDENCE_2026-12-19/logs/denseExtensionKernels.log`) |
| Prior-wave CUDA module tests `CudaBackendTest` 16 + `CudaContextLifecycleTest` 2 + `CudaHybridKernelTest` 4 | **PASS 22/22** (included in full reactor, `enr-compute-cuda`) |

All tests use Java 25 (`JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64`). Gated tests were run with explicit real GGUF/SHA256 properties listed below; the default full reactor reports gated tests as skipped.

---

## 9. Real-Model Evidence and GGUF SHA-256

| Label | Artifact | Quantization | SHA-256 |
|---|---|---|---|
| llama3 | `Llama-3.2-3B-Instruct-Q4_K_M.gguf` | Q4_K_M | `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff` |
| qwen2 | `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` | Q4_K_M | `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e` |
| qwen3 | `Qwen3-8B.Q2_K.gguf` | Q2_K/Q3_K/Q6_K | `a075639b8c4f04d5d1243d10285001fe932233cf2c06ee23863c3bfb4b5e3a26` |
| gemma | `gemma-2b-it.Q4_K_M.gguf` | Q4_K_M | `f551e32944bb95f79ff69f45271cb4f885b75b4b933dd547c69ba013688133ff` |
| gemma2 | `gemma-2-2b-it-Q4_K_M.gguf` | Q4_K_M | `e0aee85060f168f0f2d8473d7ea41ce2f3230c1bc1374847505ea599288a7787` |
| gemma3 | `gemma-3-270m-it-Q8_0.gguf` | Q8_0 | `d156a5159f2f79c1b1d53c7c1cc20f1ff28ab8d00f17a292620aad13399b9698` |
| phi2 | `phi-2.Q4_K_M.gguf` | Q4_K_M | `324356668fa5ba9f4135de348447bb2bbe2467eaa1b8fcfb53719de62fbd2499` |
| phi3 | `Phi-3-mini-4k-instruct-Q4_K_M.gguf` | Q4_K_M | `28a89b4ddb5766355f24e362ae4078b4c35b9ca9568df5fc9e6d9aeee4dee834` |
| nemotron | `Minitron-4B-Base-Q4_K_M.gguf` | Q4_K_M | `d9ce641918a5d410e2eeaf964c11810b766190d9b520357c47a998151bdad368` |
| nemotron_h | `nvidia_Nemotron-H-8B-Reasoning-128K-Q2_K.gguf` | Q2_K | `dcd51eba859f78de0544405cdf8d2ce67aa8fb106effbfdb829d7888065c6edd` |
| deepseek_v1 | `deepseek-moe-16b-base-q2_k.gguf` | Q2_K/Q3_K/IQ4_NL | `7137332d0c772429e26cddbb54ef0e0c76f98d872472817e98687b567116fa13` |
| mimo | `MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf` | Q8_0 | `c97c89c47c99b41bada8544236693deb8f40e2bc4979daf14a9acd9b153c787b` |
| qwen4 | `qwen4.gguf` | mixed Q4_K/Q6_K/Q5_0/BF16/Q8_0 | `daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5` |

Additional Qwen3-0.6B verification artifact `Qwen3-0.6B-Q4_K_M.gguf` SHA256 `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`; prior Q2_K artifact checksums remain in `ENR_REMAINING_ARCHITECTURES_IMPLEMENTATION_REPORT.md`.

---

## 10. Explicitly Unsupported and Artifact-Blocked Architectures

| Architecture | Status | What was verified |
|---|---|---|
| `mimo2` | **Real-model blocked** | Descriptor/spec/layout/reference and planner PASS; smallest published MiMo-V2-Flash ~77 GB TQ1_0 not available |
| `nemotron_h_moe` | **Real-model blocked** | Reference/planner PASS; Mamba2 CUDA verified via real Nemotron-H; shared MoE CUDA verified via real DeepSeek V1; no small 31B/120B artifact |
| `phimoe` | **Real-model blocked** | Descriptor/planner + shared MoE primitives; no 41B-class artifact |
| `deepseek2` | **Real-model blocked; synthetic CUDA verified** | `DeepSeekCudaMlaTest` synthetic CUDA vs CPU PASS; synthetic concurrency/cancel/reload PASS; no local split-layout real artifact |
| `mistral`, `stablelm`, `yi`, `internlm2` | **Blocked by unavailable model** | Shared `LlamaLayoutAdapter` standard CUDA path preserved and exercised by Llama/Qwen regressions; no local artifacts |
| `EVO/StripedHyena` | **Unsupported / blocked** | No implementation in inspected `llama.cpp` `eb25b726...` or upstream snapshot; no real GGUF artifact |
| `gemma3n`, `gemma4`, `gemma-embedding`, `deepseek2-ocr`, `deepseek32`, `deepseek4`, `deepseek41`, `mistral3` | **Unsupported / not selected** | Explicit loader unsupported/not-selected status; not claimed verified |

These are not counted as fully verified merely because descriptors/adapters exist.

---

## 11. Remaining Production Risks and Limitations

1. **Standard dense approximation:** Llama/Qwen2 standard paths intentionally keep MMQ-MMA INT8 prefill vs MMVQ Q8_1 decode, producing `~2.6–4.2e-2` logit relRms; top-1/greedy stable, Llama long top-5 4/5. Changing this would alter the established optimized path/performance; not changed.
2. **Extended long-context precision:** Prompts >16 tokens use FP16-MMA prefill, giving `~6.7e-6–8.4e-4` long-context batch-vs-seq relRms vs exact FP32 decode/CPU; top-1/top-5/greedy stable. Exact-batch long path is 2.54× slower on Gemma2 96 tokens, so threshold 16 is intentional.
3. **Host-orchestration overhead remains for four non-Llama-dense paths:** DeepSeek V1 (69.7% non-kernel wall, 16,880 launches), MiMo (73.7%, 996 launches), Qwen4 (74.8%, 14,715 launches), Nemotron-H (29.7%, 556 launches) in profile runs. Existing fused kernels are reused where applicable; full device-resident graphs for MoE/Qwen4/MiMo/Nemotron-H were not implemented because they require new architecture-level kernels/graphs beyond safe reuse.
4. **Benchmark variability / single-run measurements:** Accepted runs had >=15.3 GiB free VRAM and full reactor contention-free attempts, but host CPU/scheduling still caused variation (e.g., Qwen4 decode median 153–280 ms across clean runs; some overhead-profile runs include host jitter). Performance comparisons claim only the repeatable explicitly measured prefill A/B; no absolute speedup claim is made against llama.cpp/Ollama.
5. **Bounded quantized weight cache growth:** Qwen4/DeepSeek V1 steady VRAM after first-use cache warmup exceeds immediate post-warm value (Qwen4 5.58 -> 6.46 GB; DeepSeek V1 5.17 -> 5.29 GB). Session/close reclamation is verified exact; caches remain bounded by existing `CudaBackend` budget.
6. **External GPU contention:** External benchmark/Ollama occupied GPU intermittently, causing rejected transient OOM attempts (`cuMemAlloc failed: 2`). No external process was terminated; accepted logs are clean-start/clean-end by VRAM criteria.
7. **Artifact-blocked coverage:** MiMo2, Nemotron-H MoE, PhiMoE, DeepSeek2 real split-layout, Mistral/StableLM/Yi/InternLM2, EVO/StripedHyena and unsupported variants remain unverified on real CUDA models as documented in Section 10.
8. **Qwen4 limitations unchanged:** per-token forward (no batched prefill), QSA indexer top-k >2048 explicit unsupported, MTP not executed, bounded cache eviction possible on long runs.
9. **No llama.cpp/Ollama cross-runtime benchmark was performed in this wave:** benchmarks compare ENR before/after optimizations and across all 13 ENR families using identical GGUF bytes; direct runtime-to-runtime performance claims require a separate controlled comparison with equal settings.

---

## 12. Manual Verification Instructions

```bash
cd /home/petr/git/enr-221126
export JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64

# Full build + reactor
mvn -q clean test

# Numerical diagnostics (repeat per model; property enr.diag.path)
mvn -q -pl enr-tests test -Dtest=NumericalConsistencyDiagnosticsTest \
  -Dsurefire.failIfNoSpecifiedTests=false \
  -Denr.diag.path=/home/petr/.enr/models/verify-arch/gemma-2-2b-it-Q4_K_M.gguf

# Concurrency/lifecycle stress (one model per run; examples)
mvn -q -pl enr-tests test -Dtest='CudaConcurrencyLifecycleStressTest#realModelConcurrencyAndLifecycle' \
  -Dsurefire.failIfNoSpecifiedTests=false \
  -Denr.stress.path=/home/petr/.enr/models/cuda-verify/gemma-3-270m-it-Q8_0.gguf \
  -Denr.stress.threads=4 -Denr.stress.requests=8 -Denr.stress.tokens=3 -Denr.stress.prefilllen=64
# Qwen4 stress:
#   -Denr.stress.path=/home/petr/.enr/models/qwen4/qwen4.gguf
#   -Denr.stress.threads=4 -Denr.stress.requests=1 -Denr.stress.tokens=1 -Denr.stress.prefilllen=8
# Synthetic DEEPSEEK executor kind:
mvn -q -pl enr-tests test -Dtest='CudaConcurrencyLifecycleStressTest#deepseek2SyntheticExecutorConcurrencyAndLifecycle' \
  -Dsurefire.failIfNoSpecifiedTests=false
# Runtime model switching / active unload:
mvn -q -pl enr-tests test -Dtest='CudaConcurrencyLifecycleStressTest#runtimeModelSwitchingAndActiveUnload' \
  -Dsurefire.failIfNoSpecifiedTests=false \
  -Denr.switch.pathA=/home/petr/.enr/models/cuda-verify/gemma-3-270m-it-Q8_0.gguf \
  -Denr.switch.pathB=/home/petr/.enr/models/cuda-verify/Qwen3-0.6B-Q4_K_M.gguf

# Controlled benchmark (example; all 13 artifact paths/hashes in JSON)
mvn -q -pl enr-tests test -Dtest=CudaStabilizationBenchmarkTest \
  -Dsurefire.failIfNoSpecifiedTests=false \
  -Denr.bench.path=/home/petr/.enr/models/verify-arch/gemma-2-2b-it-Q4_K_M.gguf \
  -Denr.bench.label=gemma2 -Denr.bench.promptLen=32 -Denr.bench.decodeTokens=8 \
  -Denr.bench.reps=3 -Denr.bench.concurrent=4 -Denr.bench.concurrentTokens=4

# Final real-model dense/Qwen/Qwen4 checks
mvn -q -pl enr-tests test -Dtest=DenseFamilyCudaTest -Dsurefire.failIfNoSpecifiedTests=false \
  -Denr.gemma.cuda.path=/home/petr/.enr/models/cuda-verify/gemma-2b-it.Q4_K_M.gguf \
  -Denr.gemma2.cuda.path=/home/petr/.enr/models/verify-arch/gemma-2-2b-it-Q4_K_M.gguf \
  -Denr.gemma3.cuda.path=/home/petr/.enr/models/cuda-verify/gemma-3-270m-it-Q8_0.gguf \
  -Denr.phi2.cuda.path=/home/petr/.enr/models/cuda-verify/phi-2.Q4_K_M.gguf \
  -Denr.phi3.cuda.path=/home/petr/.enr/models/cuda-verify/Phi-3-mini-4k-instruct-Q4_K_M.gguf \
  -Denr.nemotron.cuda.path=/home/petr/.enr/models/cuda-verify/Minitron-4B-Base-Q4_K_M.gguf \
  -Denr.qwen3.small.cuda.path=/home/petr/.enr/models/cuda-verify/Qwen3-0.6B-Q4_K_M.gguf
```

**Note:** Do not terminate external benchmark/Ollama processes. Wait for sufficient free VRAM for gated CUDA tests; tests fail explicitly on OOM and never silently fall back to CPU/Ollama.

---

## Final Status

**IMPLEMENTED and VERIFIED stabilization** across the 13 previously real-model CUDA-verified families:

- Numerical inconsistency root causes identified and corrected (`Gemma2 8.22e-3 -> 1.92e-7`, `Nemotron 9.40e-3 -> 6.90e-7`, `Qwen3-8B 1.04e-2 -> 3.55e-6` short batch-vs-seq relRms; top-1/top-5/greedy preserved; tolerances unchanged).
- Qwen4 resident-state reset/release defect fixed and verified; ModelInstance forced-unload active-request lease race fixed and verified.
- Concurrency/lifecycle stress PASS for all five CUDA executor kinds including concurrent initialization, session isolation, cancellation during decode/prefill, reset, close/reload, model switching and active forced unload, with exact VRAM reclamation.
- Short-prompt extended prefill optimization benchmarked before/after (`-33.5%` latency at 6 tokens, `-35.9%` at 16 tokens) with long-prompt threshold protecting performance.
- 13-family controlled benchmark completed with accepted runs at >=15.3 GiB free VRAM, zero fallback counts and exact model SHA256 values.
- **Final clean Maven reactor PASS: 608 tests, 0 failures, 0 errors, 107 skipped** (`mvn -q clean test`; gated tests skipped by default and executed separately with explicit properties).

All changes remain uncommitted in `/home/petr/git/enr-221126`; no Git mutations, commits or pushes were performed.
