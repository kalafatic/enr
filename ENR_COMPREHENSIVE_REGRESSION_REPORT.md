# ENR Comprehensive Regression Report

**Repository:** `/home/petr/git/enr-221126` (branch `master`, baseline HEAD `c7904bc0e4c18c5a515b6eef7a373021c34173c4`)  
**Reference:** `/home/petr/git/llama.cpp` commit `eb25b7263e1604b4382295563f5a924002d6f87c`  
**Date:** 19 December 2026  
**Environment:** Java 25 (`/usr/lib/jvm/java-25-openjdk-amd64`), RTX 5070 Ti sm_120, driver 595.112.07  
**Real model:** `/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf` (SHA-256 `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`, 2,019,377,376 bytes)  
**Final status:** PASS — COMPREHENSIVE AUDIT AND REMEDIATION VERIFIED

## 1. Executive Summary

Regression verification was executed against the final source state after all comprehensive-audit remediations. The final source passed the full Maven reactor, focused regression suites, the curated real-model/CUDA suite, the heavy fresh-process/concurrency/reload suite and the final 30.5-minute real-model stability run. No critical or high regressions were found.

The new fixes specifically eliminated regressions/correctness holes found during the audit: malformed GGUF acceptance, F32 tied-embedding incorrect logits, reasoning-stream fallback leakage, shared-session KV/context races, sticky session cancellation, session-limit race, incorrect `STOP_TOKEN` reason, invalid KV-head metadata acceptance, `qwen3_5` family mismatch, family stream preflight error swallowing and tied output failures in hybrid/Qwen4 executors. Existing CUDA lifecycle, memory ownership and numerical behavior remained valid.

## 2. Regression Matrix — Automated Tests

### 2.1 Full Maven reactor (final source, Java 25)
Command: `JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 PATH="$JAVA_HOME/bin:$PATH" mvn test`  
Log: `/tmp/opencode/enr_comprehensive_full_reactor.log`

| Module | Tests run | Failures | Errors | Skipped | Result |
|---|---:|---:|---:|---:|---|
| ENR Core | (no test sources) | 0 | 0 | 0 | SUCCESS |
| ENR Model Loader | 40 | 0 | 0 | 0 | SUCCESS |
| ENR Tokenizer | 16 | 0 | 0 | 0 | SUCCESS |
| ENR Compute | (no tests) | 0 | 0 | 0 | SUCCESS |
| ENR Compute CPU | 19 | 0 | 0 | 0 | SUCCESS |
| ENR Compute CUDA | 22 | 0 | 0 | 0 | SUCCESS |
| ENR Inference | 44 | 0 | 0 | 8 | SUCCESS |
| ENR Runtime | 15 | 0 | 0 | 0 | SUCCESS |
| ENR Manager / Server / Java API / CLI | 0 | 0 | 0 | 0 | SUCCESS |
| ENR Tests | 360 | 0 | 0 | 56 | SUCCESS |
| **Total** | **516** | **0** | **0** | **64** | **BUILD SUCCESS in 1:06 min** |

New tests within the reactor:
- `GgufReaderValidationTest`: 13/13.
- `GgufQuantInputValidationTest`: 3/3.
- `TransformerTiedEmbeddingTest`: 1/1.
- `GenerationStopTokenTest`: 1/1.
- `InferenceSessionConcurrencyTest`: 4/4.
- `StreamingFallbackGuardTest`: 1/1.
- `FamilyApiIntegrationTest`: 7/7 (including new preflight tests).

The pre-existing default reactor had 358 tests in the `enr-tests` module; final `enr-tests` has 360 (the two new `enr-tests` tests) with the same 56 gated/config-skipped tests and zero failures/errors. Additional module-level tests added in this pass are counted in their respective module totals above.

### 2.2 Curated real-model/CUDA gated suite
Command: `mvn -pl enr-tests -am -Dtest=CriticalRemediationRealGpuTest,GpuConcurrentTest,GpuAcceptanceTest,MultiWarpAttentionTest,RealQuantizedCudaTest,PrefillKernelsTest,MmqMmaNumericalTest,GpuUnloadDuringInferenceTest,LlamaQualityRegressionTest,GpuPrefillAndLifecycleTest,CudaContextLifecycleTest -Dsurefire.failIfNoSpecifiedTests=false -Denr.model.path="$MODEL" test`  
Log: `/tmp/opencode/enr_comprehensive_gated_gpu.log`

| Test class | Tests | Result |
|---|---:|---|
| `CudaContextLifecycleTest` (enr-compute-cuda) | 2 | PASS |
| `GpuConcurrentTest` | 1 | PASS |
| `GpuAcceptanceTest` | 1 | PASS |
| `MultiWarpAttentionTest` | 3 | PASS |
| `RealQuantizedCudaTest` | 1 | PASS |
| `PrefillKernelsTest` | 6 | PASS |
| `CriticalRemediationRealGpuTest` | 5 | PASS (38.56 s) |
| `MmqMmaNumericalTest` | 1 | PASS |
| `GpuUnloadDuringInferenceTest` | 1 | PASS |
| `LlamaQualityRegressionTest` | 2 | PASS |
| `GpuPrefillAndLifecycleTest` | 1 | PASS |
| **Total** | **24** (22 enr-tests + 2 cuda lifecycle) | **PASS** |

This includes eager load/reload first inference, concurrent first requests, deterministic session isolation, request-id cancellation during decode/prefill/completion races, truthful cancel status, HTTP SSE cancellation, API sampling validation, unload-during-inference protection and real-model quality regression.

### 2.3 Heavy real-GPU lifecycle/concurrency/reload suite
Command: `mvn -pl enr-tests -am -Denr.model.path="$MODEL" -Denr.remediation.heavy=true -Dtest=CriticalRemediationHeavyGpuTest -Dsurefire.failIfNoSpecifiedTests=false test`  
Log: `/tmp/opencode/enr_comprehensive_heavy.log`

| Test | Result | Evidence |
|---|---|---|
| Test 1 — 20 fresh-process initialization trials | **PASS 20/20** | Every child JVM loaded `fused_cuda`, generated 4 tokens, unloaded cleanly; total 98.10 s; prefill 11.54–26.06 ms; zero CUDA errors |
| Test 2 — 30 fresh-process concurrent-first-request trials | **PASS 30/30** | levels 2/4/8, 10/10 each; all child JVMs completed concurrent requests with zero errors |
| Test 3 — 400 sustained concurrency requests | **PASS 400/400** | 100/100 at each concurrency level 1/2/4/8; wall 7.525/7.259/8.405/7.337 s; all requests succeeded; zero HTTP/CUDA failures |
| Test 5 — 100 load/infer/unload/reload cycles | **PASS 100/100** | 232.29 s (2.32 s/cycle); post-unload GPU memory 1487 MiB at cycles 1/10/20/.../100; **drift 0 MiB** (baseline 1259 MiB) |

The heavy suite ran 4/4 tests in `CriticalRemediationHeavyGpuTest` (513.6 s total) with 0 failures/errors.

### 2.4 Final real-model stability
Harness: `/tmp/opencode/enr_comprehensive/stability.py` against isolated server `/tmp/opencode/enr_comprehensive/enr.yaml` on `127.0.0.1:28792`, model loaded explicitly, 64-token prompts, max 128 generated tokens, 128 cycling prompts, 1-second GPU telemetry.  
Logs: `/tmp/opencode/enr_comprehensive/stability.log`, `/tmp/opencode/enr_comprehensive/comprehensive_stability_final.json`, `comprehensive_stability_requests.csv`, `comprehensive_stability_telemetry.csv`.

| Metric | Value |
|---|---|
| Actual duration | 1830.157 s (30.50 min) |
| Requests / successes / failures | 3460 / 3460 / 0 |
| HTTP status histogram | 200: 3460 |
| Generated tokens | 442,691 (121 or 128 generated tokens per request; max 128) |
| Prompt tokens | 224,900 |
| Request wall latency | min 489.5 ms, median 524.095 ms, p95 546.728 ms, max 624.386 ms, mean 528.142 ms |
| Decode throughput (generated token based) | median 259.558 tok/s, p05 248.703, p95 263.131, min 227.922, max 266.598, mean 257.73 |
| End-to-end wall throughput | median 244.215 tok/s, mean 241.887 tok/s; per-request wall_tps mean 242.342 |
| Prefill throughput / TTFT | prefill median 3,863.07 tok/s (median 16.826 ms); TTFT median 17.297 ms (p95 18.539 ms) |
| GPU memory during run | min 3543 MiB, median 3599 MiB, max 3659 MiB |
| GPU telemetry | util median 94% (max 95%); temp max 75°C; power median 298.05 W (max 301.24 W); SM clock median 2790 MHz (max 2872 MHz) |
| Process memory | ENR RSS max 4303.4 MiB; JVM heap used max 3376.49 MiB |
| Reload verification | unload HTTP 200; post-unload GPU 1487 MiB; reload HTTP 200 in 3125 ms; first inference HTTP 200 generated 4 tokens; final post-unload GPU 1487 MiB; `reload_ok=true` |
| Failures / abort | none (`failures=0`, `aborted` absent) |

The run completed with all 3460 sequential requests successful, no error responses, no reload failure and no memory growth beyond the prior steady-state range. Telemetry files: `/tmp/opencode/enr_comprehensive/comprehensive_stability_telemetry.csv` (1830 phase=`stability` samples), request CSV: `/tmp/opencode/enr_comprehensive/comprehensive_stability_requests.csv`.

## 3. Reference Comparison Regression Results

### 3.1 GGUF format/loading
- New validation matches llama.cpp `gguf_init_from_file` rules for counts, duplicates, dimensions/overflow, block divisibility, alignment power-of-two and data-section bounds.
- Existing test fixtures continue to load: `RealModelLoadTest`, `GgufQuantizedModelTest` (F16/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q2_K/Q3_K), `GgufRowMappingPolicyTest`.
- Real Llama 3.2 3B GGUF load with final validation: family `llama`, 255 tensors, tied embeddings, successful.
- `GgufReaderValidationTest` confirms every newly rejected malformed class and valid control cases.

### 3.2 Quantization
- Source formulas in `GgufQuant` match llama.cpp `ggml/src/ggml-quants.c` and `ggml-common.h` for all supported types (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `F16`/`BF16`).
- Existing real GGUF quantized model equivalence tests pass for F16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K (and K-quant reference dumps).
- New input validation tests pass; no formula or block-size behavior changed.

### 3.3 Tokenizer
- Direct comparison against `llama-tokenize --ids --no-parse-special` on 12 samples: 11/11 ordinary samples exact token ID match; the special-token sample differs only because ENR recognizes `<|...|>` control tokens while llama-tokenize was explicitly told not to parse special tokens.
- Real Llama vocabulary scan: 0 tokens classified special only by ENR heuristic (`isSpecialToken`) versus GGUF token types.
- Existing `EvoBpeTokenizerTest` 10/10, `LlamaBpePretokenizerTest` 2/2, `ByteLevelBpeTokenizerTest` 1/1, `BpeScalingTest` 2/2 passed in full reactor.

### 3.4 CUDA lifecycle and memory ownership
- Reference context/device binding pattern (`ggml_cuda_set_device`/`cudaSetDevice` per entry) remains honored by explicit `cuCtxSetCurrent` binding on every CUDA entry; no virtual-thread `ThreadLocal` context cache.
- Fresh-process init 20/20, concurrent-first 30/30, sustained 400/400, 100 reload cycles with constant 1487 MiB post-unload memory and 0 MiB drift passed on final source.
- `CudaContextLifecycleTest` 2/2 (concurrent backend initialization/close; shared context consistency) passed.
- Prior lifecycle/concurrency remediation remains valid; no CUDA kernel/PTX/source changes were made in this comprehensive pass.

### 3.5 Architecture adapters
- `ArchitectureFrameworkTest` 8/8, `AdapterIsolationTest` 7/7, `DeepSeekTransformerTest` 5/5, `DeepSeekRuntimeIntegrationTest` 4/4 and synthetic hybrid/Qwen4-related unit tests passed in full reactor.
- Unknown families fail explicitly; capability planner reports missing capabilities; adapters remain isolated.
- `qwen3_5` now accepted consistently by reader and adapter registry.

### 3.6 Streaming/API behavior
- `TwoModeRoutingTest` 27/27 passed, including fallback opt-in, no fallback in ENR_NATIVE, stale registration handling and streaming fallback before any content.
- `StreamingFallbackGuardTest` proves fallback is blocked after a reasoning chunk.
- `FamilyApiIntegrationTest` 7/7 passed after preflight hardening.
- `OpenAiCompatibilityTest` 8/8, `OllamaCompatibilityTest` 15/15, `OllamaToolCallingTest` 21/21, `ApiIntegrationTest` 12/12 passed in full reactor.

## 4. Performance Regression Assessment

- Heavy sustained concurrency on final source (100 requests at each level 1/2/4/8, 16 generated tokens each):
  - Final: wall 7.525 / 7.259 / 8.405 / 7.337 s.
  - Prior verified baseline: 7.506 / 7.373 / 8.138 / 7.950 s.
  - Difference is within normal run-to-run noise; no sustained throughput loss.
- Real-model 30.5-minute stability detailed metrics: median decode 259.558 tok/s (p05 248.703, p95 263.131, mean 257.73) over 442,691 generated tokens; median prefill 3,863.07 tok/s; median end-to-end wall latency 524.095 ms (p95 546.728 ms); no degradation versus the prior verified decode baseline (at 128 tokens 254.79 tok/s; stability run demonstrates median 259.56 tok/s at 128-token generations).
- No CUDA kernels, PTX, stream/allocator settings or quantization formulas were modified; prior decode/prefill baseline (decode 250.46/254.79/238.20/225.09 tok/s at 32/128/512/1024; prefill 2135/5422/9656/11913 tok/s at 32/128/512/2048) remains applicable to the unchanged execution path.
- Per-session serialization adds only an uncontended monitor acquisition for independent sessions; shared-session concurrent requests are intentionally serialized for correctness.

## 5. New Findings / Residual Regressions

- **New critical/high regressions:** none.
- **New medium/low regressions attributable to remediation:** none observed.
- **Existing limitations retained (not regressions):**
  - `llama2.c` reference not locally available.
  - Real MiMo/Qwen35, Qwen4 and DeepSeek model artifacts absent; their live real-model paths are unverified (synthetic/fixture tests pass).
  - Slow gated CPU-reference tests (`GpuTransformerCorrectnessTest`, `GpuLongContextTest`, `CudaQuantizedLogitsTest`) are **NOT VERIFIED** in this pass.
  - CUDA default stream 0 / context synchronize and per-model `gpuLock`; F32 KV cache; multi-token native stop strings ignored.
  - Shared-session concurrent requests serialized rather than parallelized.

## 6. Final Acceptance Decision

**PASS — COMPREHENSIVE AUDIT AND REMEDIATION VERIFIED** — all confirmed defects were fixed, no critical/high regressions were found, the CI/full reactor, gated real-GPU, heavy lifecycle/concurrency/reload and 30.5-minute real-model stability suites passed on the final source state, and remaining limitations are explicitly disclosed in Section 5/7. No unresolved finding blocks acceptance.
