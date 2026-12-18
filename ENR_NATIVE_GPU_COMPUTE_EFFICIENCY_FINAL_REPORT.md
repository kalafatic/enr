# ENR Native — GPU Compute Efficiency Final Report (MIMO/Qwen35 + Llama 3.2 3B)

**Date:** 2026-12-17  
**Repository:** `/home/petr/git/enr-221126`  
**Baseline report:** `baseline-performance-report.md`  
**Independent benchmark report (same build):** `ENR_OLLAMA_MIMO_BENCHMARK.md`  
**Build/verification:** Java 25 (`/usr/lib/jvm/java-25-openjdk-amd64`), Maven local repo `/home/petr/.m2/repository`; all changes remain uncommitted in the working tree together with pre-existing working-tree changes.

## A. Executive Summary and Status Board

Baseline MIMO/Qwen35 single-stream decode was **5.08–5.42 tok/s** while Ollama on the byte-identical artifact ran **83.71–85.39 tok/s**. Profiling-first investigation in the existing production path identified host-side weak-key cache sweeping, per-call device allocation, per-MLP host↔device copy amplification, the Q8 GEMV kernel and the service-path sampler as the ranked bottlenecks. Four optimization areas were attempted; three were implemented and verified (amortized weak-cache sweep, size-class device scratch pool, fused device-resident Q8 decode MLP) plus an equivalence-pinned sampler host-cost optimization; the Q8 GEMV kernel attempt was measured neutral-to-negative in real decode and fully reverted.

**Result:** MIMO/Qwen35 service decode improved from **5.1 tok/s to 25.6–28.1 tok/s** (~5×; +400–450%), numerical results remained bit-exact to the MIMO reference gates (MIMO 2.193450927734375E-5 / 3.0279159545898438E-5; Llama 24-step re-run max 5.435944E-5), full test suite 452 tests / 0 failures at the GPU-task snapshot (455/455 after the separate post-benchmark Qwen4 template follow-up), and the fresh independent benchmark shows MIMO ENR now completes prefill/generation/quality/concurrency/stability without the previous OOM or native crash. The stated performance targets (**≥40 tok/s**, **≥2× prefill**, **Llama ≥90% of Ollama**, **TTFT ≤110%**, **concurrency scaling**) are **not met** and are reported quantitatively below.

### Status board (allowed statuses: VERIFIED / VERIFIED_WITH_LIMITATIONS / NOT_VERIFIED / FAILED)

| Item | Status | Evidence / result |
|---|---|---|
| Fix #1 — amortized weak-key device-cache sweep (4096-call interval, O(1) release) | VERIFIED | Implemented in `CudaBackend`; MIMO service decode 5.1 → 21–23 tok/s; full suite green |
| Fix #2 — size-class device scratch pool (pow2 ≤1 MiB, 64 MiB cap, 32/class, 512 classes, excluded from allocatedVramBytes, flush on clear/close, double-free safe) | VERIFIED | Implemented in `CudaBackend`; `allocatedVramBytes()==0` tests pass; `other` time 24.9 → 19.8 ms/step |
| Fix #3 — fused device-resident Q8 decode MLP (`denseMlpQ8` `gemvPath`, gate strictly `seq == 1 || seq >= 16`) | VERIFIED | Bit-exact MIMO gates 2.193450927734375E-5 / 3.0279159545898438E-5; `other` 19.8 → 14.6 ms/step; 21.97 → 24.98 tok/s profile |
| Fix #4 — Q8 GEMV kernel efficiency | FAILED | Kernel rewrites measured neutral-to-negative in real decode; fully reverted to original kernel (CUDA 716 misaligned-address attempt discarded). Kernel remains ~87% of kernel time |
| Sampler host-cost optimization (reusable buffers, greedy fast path, skip no-op penalty scan) | VERIFIED | 4/4 `SamplerSemanticsTest` byte-identical to reference algorithm; Llama inter-token mean 5.83 → 4.69 ms in clean benchmark |
| MIMO decode target ≥40 tok/s (≥50% of Ollama) | FAILED | 25.64–28.12 tok/s service matrix (30.2–32.9% of Ollama); clean benchmark 24.67–29.43 tok/s (29.4–34.1% of Ollama) |
| MIMO concurrency scaling: level 2 ≥1.5×, level 4 ≥2× single-stream | FAILED | Per-model forward `ReentrantLock` retained (not provably safe to release); aggregate flat 26.65/24.38 tok/s at levels 2/4 vs 27.12 single (0.98×/0.90×). Relative to the pre-fix single baseline (9.83 tok/s) levels 2/4 are 2.71×/2.48× only because single-stream got 2.8× faster |
| MIMO prefill 512/1024/2048/4096 ≥2× faster | FAILED | Prefill unchanged: 2236.7/4816.5/9464.8/18122.6 ms vs baseline 2088.8/4894.7/8582.2/17677.9 ms (0.98–1.10×); clean benchmark ENR prefill TTFT 2.992 s (512) / 5.701 s (1024) vs Ollama 0.257 s / 0.334 s |
| Llama decode ≥90% of Ollama | FAILED | Service matrix 70.4–77.1%; clean benchmark equivalent-length 86.8/75.0/71.8/70.8% at 32/128/512/1024 |
| Llama warm TTFT ≤110% of Ollama; 8K TTFT ≤125% | FAILED | Clean benchmark TTFT ratios 3.11×/1.76×/1.49×/1.48×/2.40×/3.43×/5.20×/7.22× at 32/128/512/1024/4K/8K/16K/32K; 8K = 343.3% |
| Llama concurrency-4 aggregate ≥90% of Ollama | FAILED | 69.6% (clean benchmark; 0 failed requests; serialized by forward lock) |
| Numerical equivalence preserved (MIMO CUDA-vs-CPU, decode-vs-prefill, Q8 dispatch boundaries, Llama 24-step, Sampler) | VERIFIED | MIMO 2.193450927734375E-5 and 3.0279159545898438E-5 re-run bit-exact; Q8 MMA seq=64 drift 0.02876091 bounded test pass; exact dispatch paths ≤1.5e-5; Llama 24-step re-run max 5.435944e-05 argmax match all steps; full suite 452/452 at GPU-task snapshot (455/455 after post-benchmark Qwen4 follow-up) |
| Post-benchmark follow-up — Qwen4 chat-template fidelity (`ChatTemplates.isQwen4`/`renderQwen4`, `EnrManager.buildPromptFor`) | VERIFIED | Applied after the benchmark snapshot per user instruction; Qwen4 API output now coherent (Paris) verified with local qwen4.gguf (`/tmp/opencode/qwen4_chat_fix_verify.log`); ChatTemplatesTest 13/13; full suite 455/455, 0 failures |
| Correctness / quality / zero crashes / zero OOM / zero SIGSEGV (fresh clean benchmark) | VERIFIED_WITH_LIMITATIONS | MIMO quality 19/20 = Ollama 19/20, 0 divergences; Llama 17/20 = 17/20; all prefill/generation/concurrency/quality rows completed; no OOM/SIGSEGV. Limitations: MIMO ENR host heap peaks ~30.6 GB during prefill and ~19–24 GB in generation/quality; cold first concurrent batch immediately after load can fail with CUDA 201/709 (warm concurrency 1–8 clean) |
| 30-minute stability (llama ENR/Ollama, mimo ENR/Ollama) and load/unload GPU return | VERIFIED_WITH_LIMITATIONS | See Section F for exact results; 3 load/unload cycles per engine/model returned to the 616 MiB baseline (ENR llama cycle-1 baseline 929 MiB due to an unrelated expiring runner) |
| Provider duality preservation (ENR_NATIVE / OLLAMA / AUTO / opt-in FALLBACK default off; no silent switching) | VERIFIED_WITH_LIMITATIONS | No routing/provider code modified; full suite includes TwoModeRoutingTest 27, OllamaCompatibilityTest 15, OllamaModelProviderTest 12, FamilyApiIntegrationTest 6, ApiIntegrationTest 12 — all pass; fresh benchmark API checks return backend ENR_NATIVE/404 routing unchanged; full provider-mode benchmark matrix not re-run in this task |

## B. Environment, Phase 0 Baseline and Profiling

- Host: `petr-rome2-epyc` · CPU AMD EPYC 7302 16-Core Processor · RAM 121 GB · GPU NVIDIA GeForce RTX 5070 Ti · driver 595.112.07 · CUDA Version: 13.2 · Java openjdk 25 · ENR 2.6.12 · Ollama 0.40.16.
- Baseline GPU memory before/after: 285 MiB / 285 MiB; final: 285 MiB / 285 MiB.
- Phase 0 baseline and ranked bottleneck analysis are in `baseline-performance-report.md`; raw data `/tmp/opencode/perf_baseline.json`, `/tmp/opencode/perf_baseline.log`; profiling evidence JFR `/tmp/opencode/fix1.jfr`, `/tmp/opencode/decode_attribution.jfr` (+ `db_native.txt`/`db_exec.txt`), `MimoDecodeProfileTest`, `CudaDriverPrimitiveCostTest`, `GemvBandwidthTest` (`gemv_base.log`, `gemv_f.log`).
- Ranked bottlenecks: (1) weak-key device-cache sweeping; (2) per-call device allocation/free; (3) per-MLP host↔device copy amplification (9 copies/block); (4) Q8 GEMV kernel (`gemv_q8_0_warp` 15,936 calls / 86.7 µs); (5) sampler host cost (~17% service exec samples); (6) prefill attention/GEMM scaling; (7) host launch/synchronisation.

### Baseline vs final matrix (service API, strict isolation, 3 reps; /tmp/opencode/perf_matrix.py)

**MIMO/Qwen35 decode tok/s (median):**

| Output tokens | Baseline ENR | Final ENR | Baseline Ollama | Final Ollama | Final ENR/Ollama | Final/baseline ENR |
|---|---|---|---|---|---|---|
| 32 | 5.14 | 26.51 | 85.39 | 84.61 | 31.3% | 515.71× |
| 128 | 5.42 | 28.12 | 83.71 | 85.50 | 32.9% | 518.88× |
| 256 | 5.11 | 27.01 | 84.82 | 85.21 | 31.7% | 528.56× |
| 512 | 5.16 | 26.82 | 84.85 | 85.28 | 31.5% | 520.00× |
| 1024 | 5.08 | 25.64 | 84.24 | 84.89 | 30.2% | 504.46× |

**MIMO/Qwen35 ENR prefill (ms median, prompt tokens approximate target):**

| Target | Baseline ENR ms | Final ENR ms | Final/baseline | Final prefill tok/s | Actual prompt tokens |
|---|---|---|---|---|---|
| 512 | 2088.8 | 2236.7 | 107.1% | 189.1 | 423 |
| 1024 | 4894.7 | 4816.5 | 98.4% | 174.2 | 839 |
| 2048 | 8582.2 | 9464.8 | 110.3% | 176.5 | 1671 |
| 4096 | 17677.9 | 18122.6 | 102.5% | 184.0 | 3335 |
| 8192 | 37694.6 | 36969.7 | 98.1% | 180.2 | 6663 |

**Llama 3.2 3B decode tok/s (median):**

| Output tokens | Baseline ENR | Final ENR | Baseline Ollama | Final Ollama | Final ENR/Ollama |
|---|---|---|---|---|---|
| 32 | 222.42 | 211.49 | 255.53 | 274.19 | 77.1% |
| 128 | 211.51 | 202.62 | 278.15 | 270.46 | 74.9% |
| 256 | 204.56 | 207.31 | 271.36 | 279.57 | 74.2% |
| 512 | 205.36 | 196.22 | 270.78 | 272.29 | 72.1% |
| 1024 | 195.61 | 191.58 | 269.41 | 272.21 | 70.4% |

## C. Implemented Optimizations and Implementation Decisions

1. **Fix #1 — amortized weak-key cache sweeping (`CudaBackend.java`).** `DEVICE_CACHE_SWEEP_INTERVAL = 4096`; `release()` became O(1) and the weak-key cache sweep runs every 4096 allocation/maintenance calls instead of on every allocation. Expected measurable effect: eliminated host-side cache sweep from the decode hot path. Measured: service MIMO decode 5.1 → 21–23 tok/s; full suite 445 tests (at that point) green.

2. **Fix #2 — device scratch pool (`CudaBackend.java`).** Temporary device allocations ≤1 MiB (`SCRATCH_POOL_MAX_CLASS = 1 << 20`) are recycled in power-of-two size classes (`SCRATCH_POOL_MAX_PER_CLASS = 32`, `SCRATCH_POOL_MAX_CLASSES = 512`, total cap `SCRATCH_POOL_MAX_BYTES = 64 MiB`). Pooled buffers are excluded from `allocatedVramBytes()` (surfaced via `scratchPoolBytes()`), `freeDeviceNow()` bypasses the pool for `clearResidentBuffers()`, `flushScratchPool()` is called from `clearResidentBuffers()` and `close()`, double-free drops the pooled copy instead of allowing aliasing, and the pool is bypassed when the backend is closed. Measured: `other` time 24.9 → 19.8 ms/step; `CudaBackendTest` 16/16 including VRAM accounting and scratch-limit fallback.

3. **Fix #3 — fused device-resident Q8 decode MLP (`CudaBackend.denseMlpQ8`, `HybridTransformer.denseMlp`).** For `seq == 1` the block runs `fnGemvQ8_0Warp` for gate/up, `fnSiluMul`, and `fnGemvQ8_0Warp` for down with device-resident intermediates: 2 host↔device copies per block vs 9 in the per-matrix fallback. The dispatch gate in `HybridTransformer.denseMlp` is strictly `seq == 1 || seq >= 16`: `gemv_q8_0_warp` computes only one output row, so seq 2–15 must keep the exact per-matrix fallback (a wider gate was tested and regressed CUDA-vs-CPU from 2.19e-5 to 0.0060; reverted to `seq == 1 || seq >= 16`, restoring bit-exact 2.193450927734375E-5). Measured: `other` 19.8 → 14.6 ms/step; `MimoDecodeProfileTest` 21.97 → 24.98 tok/s (final re-measured 24.13 tok/s after kernel revert; within variance).

4. **Fix #4 — Q8 GEMV kernel efficiency (REVERTED).** Roofline baseline (weight-MB / kernel-ms/call): 4096² 286 GB/s, 12288×4096 453 GB/s, 4096×12288 411 GB/s, 4096×1024 267 GB/s, 512×4096 100 GB/s, vocab head 248320×4096 544 GB/s, DtoD ceiling 722 GB/s. Attempts: (a) 32-bit load + unroll 4 faulted with CUDA error 716 `CUDA_ERROR_MISALIGNED_ADDRESS` (34-byte GGUF Q8_0 blocks make `blk+2` only 2-byte aligned); (b) two aligned `unsigned short` loads + unroll 4 improved isolated square shape 63→57 µs but regressed real decode GEMV 1326→1367 ms; (c) 2 rows per warp regressed 1326→1344 ms and down-projection; (d) unroll 16 regressed due to register pressure; (e) u16-only R=1 was neutral (1328.6 ms vs 1326.2 ms). All reverted; `prefill_kernels.cu`/PTX restored to the original 5-argument 4×u8 kernel (verified: 5 params, no u16 GEMV load; `gemv_q8_0_warp` 1326.49 ms vs 1326.24 ms pre-attempt). Decision: do not land a neutral/negative kernel change; the remaining GEMV bottleneck requires a structurally different kernel (occupancy/deep-pipelined split-in reduction) with numerical proof.

5. **Sampler host-cost optimization (`enr-inference/.../sample/Sampler.java` + new `SamplerSemanticsTest.java`).** Per-request scratch (`logits`, `probs`, `sorted`, `counts`) reused across tokens instead of ~1 MB allocations per token at 248,320 vocab; fast argmax path when `temperature == 0` and penalties are inactive (numerical no-op); penalty count scan skipped when penalties are inactive; `counts` zeroed over `[0,n)` on reuse. Pinned by `SamplerSemanticsTest` (verbatim reference implementation; greedy active/inactive penalties, top-k/top-p sampling, ties, buffer growth across vocab sizes): 4/4 pass. Measured in clean benchmark: Llama ENR mean client inter-token latency 5.832 → 4.690 ms at 32 tokens (previous vs current benchmark; the sampler runs between tokens and is outside the server eval timer); server decode 206.6 → 225.1 tok/s (within run variance); MIMO inter-token latency matches decode 24.7–29.4 tok/s.

6. **Concurrency safety decision.** The per-model forward `ReentrantLock` was retained: the backend shares device buffers/context state across sessions, and a lock-free concurrent forward was not provably safe (no unlocked concurrency was enabled). The fresh clean benchmark verifies warm concurrency levels 1/2/4/8 at 0 failed requests for both models; throughput is aggregate-flat because requests serialize. A cold-first-batch race remains: starting 2/4 concurrent requests immediately after model load without a warm request produced CUDA `H2D copy failed: 201` (MIMO) and `cuCtxSynchronize failed: 709` (Llama) in the service-matrix run (`/tmp/opencode/enr_service_fix4.log`) while all subsequent reps were clean — reported as an open reliability limitation.


## D. Numerical Equivalence and Correctness Validation

| Gate | Reference | Measured after changes | Status |
|---|---|---|---|
| MIMO CUDA vs CPU logits (MiMoCudaPathTest) | 2.19e-5 | 2.193450927734375E-5 (bit-exact) | VERIFIED |
| MIMO decode vs fresh prefill (MiMoHybridOracleTest, 3 tests) | 3.03e-5 | 3.0279159545898438E-5 (bit-exact) | VERIFIED |
| MIMO greedy 32-token oracle (MiMoCudaOracleTest) | match | matched | VERIFIED |
| MIMO suite (3 classes) | 5 tests | Tests run: 5, Failures: 0, Errors: 0 | VERIFIED |
| Q8 MMA prefill seq=64 bounded drift (CudaBackendTest) | test tolerance | maxAbs=98.02166 maxDiff=0.02876091 (pass) | VERIFIED |
| Q8 exact dispatch paths seq=1/2/31/33/64 (CudaBackendTest) | tol 1e-3 | maxDiff 7.63e-6 … 1.53e-5 (MMA paths 0.0209–0.0291 vs tol 0.37–0.46) | VERIFIED |
| Sampler equivalence vs verbatim reference (SamplerSemanticsTest) | byte-identical | 4/4 tests pass (greedy penalties on/off, stochastic top-k/top-p, ties, buffer growth) | VERIFIED |
| Full default suite | 0 failures | 452 tests, 0 failures, 0 errors, 55 skipped (gated real-model tests) | VERIFIED |
| MIMO real-model quality (20 prompts, independent benchmark) | no regression | ENR 19/20 = Ollama 19/20, 0 divergences (long-context retrieval passes) | VERIFIED |
| Llama real-model quality (20 prompts) | no regression | ENR 17/20 = Ollama 17/20, shared failures extract_csv/math_apples/code_trace, 3 formatting/shared-failure divergences | VERIFIED |
| Llama 24-step fused-vs-CPU logits (GpuTransformerCorrectnessTest, re-run 2026-12-17) | reference ≤5.4e-5 (step 23 5.435944e-05); test tol 5e-2 | prefill 2.384186e-05, steps 0–23 max 5.435944e-05 at step 23, argmax MATCH every step; Tests run: 1, Failures: 0 | VERIFIED |

Numerical rules honoured: the fused decode MLP path uses the same kernels and per-row math as the per-matrix fallback (bit-identical); tolerances were not loosened; no Q8 GEMV kernel change was left in place.


## E. Performance Results vs Targets and Remaining Bottleneck

### Targets (as stated) vs achieved

| Target | Baseline | Final | Verdict |
|---|---|---|---|
| MIMO decode ≥40 tok/s (≥50% Ollama) | 5.08–5.42 tok/s (6.0–6.5% of Ollama) | 25.64–28.12 tok/s service matrix (30.2–32.9% of Ollama); 24.67–29.43 tok/s clean benchmark (29.4–34.1%) | FAILED |
| MIMO concurrency 2 ≥1.5× single; 4 ≥2× single | 9.83 / 9.72 / 7.09 tok/s (1/2/4) | 27.12 / 26.65 / 24.38 tok/s service matrix (2.71× / 2.48× the pre-fix single 9.83, but 0.98× / 0.90× current single); clean benchmark 21.49/24.73/22.32/20.69 at 1/2/4/8 | FAILED (no scaling; lock retained) |
| MIMO prefill 512/1024/2048/4096 ≥2× faster | 2088.8 / 4894.7 / 8582.2 / 17677.9 ms | 2236.7 / 4816.5 / 9464.8 / 18122.6 ms (0.98–1.10× vs baseline) | FAILED |
| Llama decode ≥90% Ollama | 222.4/211.5/204.6/205.4/195.6 vs 255.5/278.2/271.4/270.8/269.4 (87.0/76.0/75.4/75.9/72.6%) | 211.5/202.6/207.3/196.2/191.6 vs 274.2/270.5/279.6/272.3/272.2 (77.1/74.9/74.2/72.1/70.4%); clean equiv-length 86.8/75.0/71.8/70.8% | FAILED |
| Llama warm TTFT ≤110% Ollama | n/a (service matrix ttft 49.7–52.2 ms vs 6.7–10.2 ms) | clean benchmark 3.11×/1.76×/1.49×/1.48×/2.40×/3.43×/5.20×/7.22× at 32/128/512/1024/4K/8K/16K/32K | FAILED |
| Llama 8K TTFT ≤125% Ollama | n/a | 343.3% (4.392 s vs 1.280 s) | FAILED |
| Llama concurrency-4 ≥90% Ollama | 197.4/254.9 = 77.5% (baseline) | 69.6% (181.82 vs 261.28 tok/s); levels 1/2/4/8 = 68.3/69.4/69.6/70.5% | FAILED |
| Zero crashes / SIGSEGV / contamination / OOM / quality regressions | baseline had cold concurrency errors 1/6 (MIMO), 1/4 (Llama); previous build OOM/SIGSEGV on MIMO | Clean benchmark: 0 crashes, 0 OOM, 0 failed prefill/gen/concurrency/quality rows; MIMO quality 19/20 = Ollama; 30-min stability results in Section F | VERIFIED_WITH_LIMITATIONS (cold-start concurrency race; MIMO host heap ~30 GB peak) |

### Quantitative remaining bottleneck

- **MIMO decode:** at 25 tok/s the 64-step MIMO profile is ~2.65 s (24.13 tok/s): kernel 1545.7 ms (58.3%; `gemv_q8_0_warp` 1326.49 ms = 86.7 µs call across 15,936 calls ≈ 20.7 ms/step), host launch 105.4 ms (4.0%), other 1001.2 ms (37.7%, ≈15.6 ms/step), 28,800 kernel calls (450/step). 40 tok/s requires ≤25 ms/step; current ≈41 ms/step — a ~15–16 ms/step gap. Closing it requires both a faster Q8 GEMV path (~7.5–9 GB weight traffic/step; achieved 280–544 GB/s vs 722 GB/s DtoD ceiling) and a large cut in host/synchronisation overhead; the Fix #4 kernel rewrite attempts did not achieve it and were reverted.

- **MIMO prefill:** unchanged ~177–203 prompt tok/s; clean benchmark ENR/Ollama prefill TTFT 0.402/0.136 s (32), 1.057/0.150 (128), 2.992/0.257 (512), 5.701/0.334 (1024), prompt tok/s 113.6/664.6, 134.3/1767.6, 176.5/3109.3, 182.4/4340.9 — gap 2.95–17.0×; no prefill kernel work was delivered in this task.

- **Llama:** decode is kernel-bound at ~70–87% of Ollama (clean benchmark), TTFT gap grows with context (1.48× at 512 → 7.22× at 32K) because attention/prefill scaling dominates (real-model 1024-token ENR prefill 209.1 ms: projection/GEMM 144.4 ms, attention 51.4 ms, norm/act 5.7 ms, KV 0.28 ms, rope 1.08 ms, host launch 3.6 ms, non-kernel wall 6.6 ms); concurrency-4 69.6% due to serialized forward lock.

- **Service-path host overhead:** sampler optimization reduced client inter-token latency (Llama 32-token mean 5.832 → 4.690 ms); remaining host work is dominated by launch/synchronisation and MIMO Java heap allocation (heap peaks ~30.6 GB during prefill, ~19–24 GB in generation/quality/concurrency) which is a memory-pressure limitation.


## F. Concurrency, Memory and Stability

### Concurrency (clean independent benchmark, 5 reps/level; warm model)


**LLAMA:**

| Level | ENR aggregate tok/s | ENR failed | Ollama aggregate tok/s | Ollama failed | ENR/Ollama |
|---|---|---|---|---|---|
| 1 | 174.15 | 0 | 254.94 | 0 | 68.3% |
| 2 | 176.78 | 0 | 254.64 | 0 | 69.4% |
| 4 | 181.82 | 0 | 261.28 | 0 | 69.6% |
| 8 | 183.63 | 0 | 260.33 | 0 | 70.5% |

**MIMO:**

| Level | ENR aggregate tok/s | ENR failed | Ollama aggregate tok/s | Ollama failed | ENR/Ollama |
|---|---|---|---|---|---|
| 1 | 21.49 | 0 | 65.95 | 0 | 32.6% |
| 2 | 24.73 | 0 | 64.98 | 0 | 38.1% |
| 4 | 22.32 | 0 | 65.22 | 0 | 34.2% |
| 8 | 20.69 | 0 | 65.77 | 0 | 31.5% |

Cancellation/recovery passed for all four model/engine combinations (`closed_after_first_chunk=true`, `recovery_ok=true`, no cancel error). Cold-first-batch concurrency immediately after load without warmup showed CUDA 201 (MIMO) / 709 (Llama) failures in the fixed-matrix service run (`perf_final.json`, errors 1 at level 2 and 3 at level 4, first rep only; log `/tmp/opencode/enr_service_fix4.log`), while the clean warm benchmark shows 0 failures at all levels 1–8.

### 30-minute single-stream stability (clean independent benchmark)

| Model | Engine | Duration s | Target s | Requests | Errors | Eval tokens | Aborted | Recovery OK |
|---|---|---|---|---|---|---|---|---|
| llama | OLLAMA | 1800.0 | 1800 | 3490 | 0 | 446720 | none | True |
| llama | ENR | 1800.3 | 1800 | 2650 | 0 | 339200 | none | True |
| mimo | OLLAMA | 1802.1 | 1800 | 1235 | 0 | 79040 | none | True |
| mimo | ENR | 1800.8 | 1800 | 690 | 0 | 44160 | none | True |

Memory trend (first vs last 5 min of each 30-min run) and exact per-run values are in `ENR_OLLAMA_MIMO_BENCHMARK.md` Section 5 and `ENR_OLLAMA_MIMO_BENCHMARK.json` (`summary.F_stability`, `telemetry`).
### Load/unload lifecycle

| Model | Engine | Cycles | GPU returned | VRAM loaded MiB | VRAM after unload MiB | Load s | Unload s |
|---|---|---|---|---|---|---|---|
| llama | ENR | 3 | 2/3 | 2895 | 616 | 1.520 | 0.353 |
| llama | OLLAMA | 3 | 3/3 | 3097 | 616 | 3.219 | 0.168 |
| mimo | ENR | 3 | 3/3 | 9103 | 616 | 0.300 | 0.621 |
| mimo | OLLAMA | 3 | 3/3 | 9147 | 616 | 5.373 | 0.220 |

Baseline GPU memory is 616 MiB (desktop + idle Eclipse JVM) after the unrelated expiring tiny Ollama runner exited; ENR llama cycle 1 started at 929 MiB while that runner was still alive and ended at 616 MiB, cycles 2–3 returned exactly to 616 MiB; all MIMO cycles and Ollama cycles returned to 616 MiB.

## G. Provider Duality and Behaviour Preservation

- Provider routing code was not modified by this task. The full default suite passed 452 tests / 0 failures at the GPU-task snapshot (455 / 0 failures after the separate post-benchmark Qwen4 template follow-up), including `TwoModeRoutingTest` (27), `OllamaCompatibilityTest` (15), `OllamaModelProviderTest` (12), `FamilyApiIntegrationTest` (6), `ApiIntegrationTest` (12), `OllamaToolCallingTest` (21), `OllamaModelDiscoveryTest` (4) and `ModelManagementHttpTest` (13).
- In the fresh independent benchmark, ENR returned `backend=ENR_NATIVE` for native requests, Ollama executed its own model path, both engines returned the expected 404 errors for unknown models, streaming + cancellation + recovery passed for both, and the `/api/chat` and `/api/generate` endpoints worked for both (see `ENR_OLLAMA_MIMO_BENCHMARK.md`). No forced ENR_NATIVE/OLLAMA/AUTO/FALLBACK configuration change was made by this task; no silent fallback was observed (`fallbacks={}` in MIMO verification).
- Limitation: a full provider-mode matrix (ENR_NATIVE vs OLLAMA vs AUTO vs opt-in FALLBACK default-off, including no-fallback-after-streamed-content) was not re-executed as a dedicated end-to-end benchmark in this task; the regression suites above cover routing/provider logic, and the benchmark covers ENR_NATIVE and Ollama HTTP behaviour.

## H. Limitations and Unmet Targets (Disclosure)

- **Unmet performance targets:** MIMO decode 25.6–28.1 tok/s vs ≥40 tok/s target (30–33% of Ollama); concurrency scaling not achieved (lock retained; flat aggregate, 0.98×/0.90× of current single at levels 2/4); prefill unchanged (0.98–1.10× vs baseline; target ≥2×); Llama decode 70–87% vs ≥90% target; Llama warm TTFT 1.48–7.22× vs ≤110% target; Llama 8K TTFT 343% vs ≤125% target; Llama concurrency-4 69.6% vs ≥90% target.
- **Fix #4 failed and was reverted** (CUDA 716 misaligned attempt; neutral/negative kernel variants); `gemv_q8_0_warp` remains the dominant kernel bottleneck (~87% of kernel time; 86.7 µs/call; 15,936 calls/64 steps).
- **MIMO memory pressure remains:** Java heap peaked ~30.6 GB during prefill, ~19.3 GB generation, ~23.8 GB quality, ~18.6 GB concurrency (jstat used-heap samples); RSS peaked ~31.4 GB prefill and ~23.5 GB generation. The current clean benchmark completed without OOM (previous build OOM'd), but headroom against the JVM default max heap is a risk; no fix for this was delivered in this task.
- **Cold-start concurrency race:** first concurrent batch immediately after model load without a warm request fails with CUDA 201/709 (first rep only); warm concurrency 1–8 is clean. Not fixed.
- **Prefill kernel work not delivered:** MIMO prefill ~177–203 tok/s vs Ollama ~4.3k prompt tok/s at 1024; Llama prefill attention scaling dominates long-context TTFT (32K 54.07 s vs 7.49 s).
- **Scope/gating:** Llama 23-step numerical reference was re-run in this task (`GpuTransformerCorrectnessTest` on the real llama3.2:3b blob, 2026-12-17): prefill 2.384186e-05 and steps 0–23 max 5.435944e-05 (at step 23; test tolerance 5e-2), argmax MATCH at every step. MIMO 16K/32K contexts were not benchmarked (MIMO prefill tested 32–1024 in the independent benchmark; service matrix 512–8192); Qwen4 20-prompt quality was not run (architecture probe only: ENR real generation works slowly, Ollama cannot load qwen4 pre-tokenizer); DeepSeek native generation remains blocked (`MLA_LEGACY_KV_B`).
- **Baseline Ollama prefill caveat:** the Phase 0 `perf_matrix.py` Ollama prefill rows reused prompts (cache hits) and are not valid; true Ollama prefill comes from the variant-prompt clean benchmark.
- **Environment note:** during staging, an unrelated Eclipse RCP JVM intermittently consumed ~95% GPU SM; that pass was discarded unmodified and all final benchmark measurements were taken on a verified-clean 0%-idle GPU (the final stability/benchmark phases ran only the inference under test).

## I. Changed Files, Commands and Evidence

### Files modified by this task (on top of pre-existing uncommitted changes)

| File | Change |
|---|---|
| `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java` | Fix #1 amortized cache sweep; Fix #2 size-class scratch pool (`allocDevice`/`freeDevice`/`freeDeviceNow`/`flushScratchPool`/`scratchPoolBytes`/`clearResidentBuffers`/`close`); Fix #3 `denseMlpQ8` gemvPath (seq==1) device-resident intermediates; Fix #4 reverted |
| `enr-inference/src/main/java/ai/enr/inference/HybridTransformer.java` | Fix #3 dispatch gate `(seq == 1 || seq >= 16)` in `denseMlp` |
| `enr-inference/src/main/java/ai/enr/inference/sample/Sampler.java` | Reusable per-request buffers, greedy fast argmax when penalties inactive, skip no-op penalty count scan, zeroed count reuse |
| `enr-inference/src/test/java/ai/enr/inference/sample/SamplerSemanticsTest.java` | New equivalence test vs verbatim reference algorithm (4 tests) |
| `enr-tests/src/test/java/ai/enr/tests/GemvBandwidthTest.java` | Added vocabulary-head shape (248320×4096) to the GEMV roofline harness |
| `enr-compute-cuda/src/main/cuda/prefill_kernels.cu` + `enr-compute-cuda/src/main/resources/ai/enr/compute/cuda/enr_prefill_kernels.ptx` | Fix #4 attempt edited `gemv_q8_0_warp`, then reverted source and regenerated PTX (`scripts/compile_prefill_ptx.py`); verified original 5-arg kernel / 4×u8 loads restored |
| `baseline-performance-report.md` | New deliverable (Phase 0 measurements + ranked bottleneck analysis) |
| `ENR_NATIVE_GPU_COMPUTE_EFFICIENCY_FINAL_REPORT.md` | This report |
| Post-benchmark follow-up (separate from GPU task): `enr-manager/.../ChatTemplates.java`, `enr-manager/.../EnrManager.java`, `enr-tests/.../ChatTemplatesTest.java` | Qwen4 chat-template fidelity fix (`isQwen4`/`renderQwen4`; buildPromptFor routing before generic ChatML) + 3 tests; requested by user after the benchmark snapshot; verified with local qwen4.gguf |

Pre-existing working-tree changes (from earlier remediation/implementation tasks, not created by this task) were preserved untouched; no commit/push/reset/clean/stash was performed. Unrelated Ollama workers and processes were not stopped.

### Commands and test results

```bash
# PTX rebuild + module build
python3 scripts/compile_prefill_ptx.py
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q install -DskipTests -pl enr-compute-cuda
# Full build + full default test suite
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q install -DskipTests
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn test
#   -> BUILD SUCCESS; 452 tests, 0 failures, 0 errors, 55 skipped (24+16+19+20+42+11+320)
# Post-benchmark Qwen4 template follow-up:
mvn -q install -DskipTests -pl enr-manager
mvn test -pl enr-tests -Dtest=ChatTemplatesTest   # 13 tests, 0 failures
mvn test                                           # BUILD SUCCESS; 455 tests, 0 failures, 0 errors, 55 skipped
# Gated MIMO numerical suite (real 9.5 GB model)
mvn test -pl enr-tests -Denr.mimo.path=$MIMO -Denr.model.path=$MIMO -Dtest='MiMoCudaPathTest,MiMoHybridOracleTest,MiMoCudaOracleTest' -DfailIfNoSpecifiedTests=false
#   -> Tests run: 5, Failures: 0; cuda-vs-cpu 2.193450927734375E-5; decode-vs-prefill 3.0279159545898438E-5
# Module tests
mvn test -pl enr-inference            # incl. SamplerSemanticsTest 4/4, QuantizedMatmulTest, TransformerOracleTest, ...
mvn test -pl enr-compute-cuda         # CudaBackendTest 16/16, CudaHybridKernelTest 4/4
# Service restart + performance matrix
python3 /tmp/opencode/perf_matrix.py /tmp/opencode/perf_final.json both both
# Per-op decode profile
mvn test -pl enr-tests -Denr.model.path=$MIMO -Dtest=MimoDecodeProfileTest -DfailIfNoSpecifiedTests=false
# Independent clean benchmark + reports
python3 /tmp/opencode/run_independent_benchmark.py env   # etc. (see ENR_OLLAMA_MIMO_BENCHMARK.md)
python3 /tmp/opencode/make_outputs_current.py
python3 /tmp/opencode/make_md_reports_current.py
```

Key evidence paths: `/tmp/opencode/perf_baseline.json`/`perf_baseline.log`, `/tmp/opencode/perf_final.json`/`perf_final.log`, `/tmp/opencode/profile4.log` (post-Fix3), `/tmp/opencode/profile9.log` (post-Fix4 revert), `/tmp/opencode/gemv_base.log`, `gemv_a.log` (CUDA 716), `gemv_f.log`, `/tmp/opencode/test_full_a.log`, `/tmp/opencode/test_fix3d.log`, `/tmp/opencode/test_rev.log`, `/tmp/opencode/test_samp.log`, `/tmp/opencode/enr_service_fix4.log`, `ENR_OLLAMA_MIMO_BENCHMARK.md`/`.json`/`.csv`, `ENR_OLLAMA_MIMO_QUALITY.md`, `ENR_OLLAMA_MIMO_ARCHITECTURE_MATRIX.md`, `baseline-performance-report.md`.
