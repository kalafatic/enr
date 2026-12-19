# ENR — Three-Way Defect Register and Remediation Record

**Date:** 19 December 2026  
**Repository:** `/home/petr/git/enr-221126` (branch `master`, Git HEAD `c7904bc0e4c18c5a515b6eef7a373021c34173c4`)  
**Reference llama.cpp:** `/home/petr/git/llama.cpp` commit `eb25b7263e1604b4382295563f5a924002d6f87c` (unmodified)  
**Reference Ollama:** production service `0.40.16` on port 11434 (unmodified)  
**Model:** `Llama-3.2-3B-Instruct-Q4_K_M.gguf`, SHA-256 `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`  
**Raw evidence:** `/tmp/opencode/threeway_2026-12-19/raw/` and `logs/` (repository copy: `ENR_LLAMA_CPP_OLLAMA_EVIDENCE_2026-12-19/`)

## 1. Defect Summary

| ID | Owner | Severity | Component | Finding | Status |
|---|---|---|---|---|---|
| ENR-3W-001 | ENR | Medium | `enr-inference` `GenerationEngine` | Request stop-token text was emitted before termination; llama.cpp and Ollama suppress the stop string text | **FIXED and VERIFIED** |
| ENR-3W-002 | ENR | Observation / numerical risk | `GgufQuant`, CUDA kernels | Raw logits differ from llama.cpp custom-kernel/CUBLAS/Flash-Attention path; argmax/top-5 match on tested cases but relRMS grows to 18.6% at 2,048 tokens | **OPEN — documented tolerance caution** |
| ENR-3W-003 | ENR | Performance deviation | `GpuTransformer`, `CudaBackend` | Prefill 0.55–0.88× llama.cpp API; decode 11–14% below Ollama at 512–1024 tokens; ~199 kernel launches/token; no CUDA graphs/streams; per-model `gpuLock` makes concurrency flat | **OPEN — root cause measured; architecture redesign not performed** |
| ENR-3W-004 | ENR | Low API parity difference | Raw completion API BOS handling | ENR raw API requires literal `<|begin_of_text|>` prefix; llama-server and Ollama raw APIs add BOS automatically | **OPEN — documented, existing API behavior preserved** |
| ENR-3W-005 | ENR | Feature/API difference | Prompt cache and session HTTP API | No cross-request prompt prefix cache; HTTP API cannot create precreated shared sessions (`session_id` unknown returns 400), while in-process runtime shared session works | **OPEN — documented limitation** |
| ENR-3W-006 | ENR | Verification limitation | Profiling, non-Llama models, stochastic sampling | `nsys`/`ncu` not installed; MiMo/Qwen4 only descriptor/planner verified (no real inference); DeepSeek real model absent; non-greedy sampling parity not tested; Ollama RSS not measured | **NOT VERIFIED / disclosed** |
| REF-3W-001 | llama.cpp server | Observation | HTTP validation | Malformed JSON returns HTTP 500 instead of 400; unknown `model` field is ignored and request executes (HTTP 200) | **Reference behavior documented; not ENR** |
| REF-3W-002 | Ollama | Observation | Prompt cache semantics | `cache_prompt:false` still reused a prompt prefix (`prompt_eval_cached_count=14` observed); prefill benchmark unloaded model between requests | **Reference behavior documented; not ENR** |
| REF-3W-003 | Ollama | Observation | Unload memory timing | 100 unload cycles left checkpoints at 1,259–1,279 MiB (no growth), but immediate post-unload snapshots read up to 1,487 MiB on 55/100 cycles; final memory-phase unload was 1,274 MiB | **Reference behavior documented; not ENR** |

## 2. ENR-3W-001 — Stop-Token Text Leakage (Fixed)

### 2.1 Reproduction (pre-fix)

- Prompt: chat-templated `"What is the capital of France?"`; greedy sampling; request stop string `"Paris"` and control stop string `" Paris"`.
- Pre-fix ENR response: `content:"Paris"`, `finish_reason:"stop"`, `completion_tokens:1`.
- Reference behavior: llama-server and Ollama both returned `content:""`, `finish_reason:"stop"`, `completion_tokens:1`.
- Control behavior: all three engines returned `content:"Paris."`, `completion_tokens:3` for stop string `" Paris"`.
- Pre-fix raw evidence: `raw/api_semantics_prefix_raw.json`; log `logs/api_semantics.log`.

### 2.2 Root cause

In `enr-inference/src/main/java/ai/enr/inference/GenerationEngine.java`, `generateLocked` appended the generated stop token to the session context/history/generated list and then called `incrementalDecoder.accept(nextToken)` and the token listener **before** checking `isStop`. The stop token's decoded text therefore entered the output before `TerminationReason.STOP_TOKEN` ended generation.

### 2.3 Minimal fix

Only two files were introduced/modified by this audit; all pre-existing uncommitted changes were preserved.

- `enr-inference/src/main/java/ai/enr/inference/GenerationEngine.java`
  - Detect `isStop = request.stopTokenIds() != null && request.stopTokenIds().contains(nextToken)` before decoder/listener emission.
  - Continue to append the stop token to `session.contextTokens()`, `history`, and `generated` so accounting and prompt/history semantics remain intact (`generated_tokens` includes the stopped token, matching llama.cpp/Ollama).
  - Skip `incrementalDecoder.accept(nextToken)` and `listener.onToken(...)` when `isStop`, then terminate with `TerminationReason.STOP_TOKEN`.
  - No new runtime, manager, context, engine, API, or configuration property was introduced.
- `enr-inference/src/test/java/ai/enr/inference/GenerationStopTokenTest.java`
  - Assert `TerminationReason.STOP_TOKEN`, exactly one generated token, empty listener emission for the stop token, and no stop-token text in `stopped.text()`.

### 2.4 Verification (post-fix)

| Check | Command / evidence | Result |
|---|---|---|
| Focused regression test | `GenerationStopTokenTest` in full Maven log `logs/mvn_after_stop_fix.log` | **PASS** 1/1 |
| Full Maven reactor | `JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 PATH=/usr/lib/jvm/java-25-openjdk-amd64/bin:$PATH mvn test` → `logs/mvn_after_stop_fix.log` | **PASS** — BUILD SUCCESS, 14/14 modules, 516 tests run, 0 failures, 0 errors, 64 skipped (gated model tests) |
| Gated real-model CUDA suite | `mvn -pl enr-tests -am -Dtest=CriticalRemediationRealGpuTest,GpuConcurrentTest,GpuAcceptanceTest,MultiWarpAttentionTest,RealQuantizedCudaTest,PrefillKernelsTest,MmqMmaNumericalTest,GpuUnloadDuringInferenceTest,LlamaQualityRegressionTest,GpuPrefillAndLifecycleTest,CudaContextLifecycleTest -Dsurefire.failIfNoSpecifiedTests=false -Denr.model.path=/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf test` → `logs/gated_after_stop_fix.log` | **PASS** — 22 tests, 0 failures, 0 errors, 0 skipped |
| Repeated affected benchmark (API stop/stream/cancel/error semantics) | `python3 /tmp/opencode/threeway_2026-12-19/scripts/bench_api_semantics.py` → `raw/api_semantics_raw.json`, `logs/api_semantics_postfix.log` | **PASS** — ENR stop `"Paris"` now returns `content:""`, `finish_reason:"stop"`, `completion_tokens:1`, matching llama.cpp and Ollama; control `" Paris"` returns `"Paris."` on all three |

Post-fix ENR cancellation also verified in the same rerun: request id cancel returned `200 {"cancelled":true}`, `events_after_cancel=0`, terminal `reason:"CANCELLED"`, `generated_tokens=1`, `full_text:" Alabama"`; streaming produced 60 content events with first content at 32.36 ms. Thus the stop fix did not alter cancellation or streaming behavior.

### 2.5 Affected-benchmark repeat scope

The stop fix touches only the request-level `stopTokenIds` branch in `GenerationEngine`. The performance benchmarks (`bench_prefill_decode.py`, `bench_concurrency.py`, `bench_lifecycle_memory.py`, `llama_bench_engine`, `enr_engine_bench`) used raw generation with no stop strings, so their request paths never enter `isStop=true`; the existing pre-fix performance measurements remain valid and were not rerun solely for this stop-path fix. The directly affected API stop/stream/cancel/error benchmark was rerun post-fix, the full Maven reactor was rerun post-fix, and the gated real-model CUDA suite was rerun post-fix.

## 3. ENR-3W-002 — Quantized Kernel Logit Divergence (Observation)

- **Evidence:** `raw/logits_compare.json`, `raw/logits_prefix_curve.json`, `ENR_LLAMA_CPP_OLLAMA_CORRECTNESS_REPORT.md` Section 5.
- **Observation:** Argmax matched 4/4 tested cases and top-5 overlap was 5/5 in the four main cases (4/5–5/5 in the prefix curve), but ENR vs llama.cpp CUDA max abs differences grew from 0.36–0.60 at 15–40 tokens to 1.98 at 2,049 tokens, with relRMS from 3.3% to 18.6%. At 2,048 tokens, ENR vs llama.cpp relRMS (18.6%) is larger than llama.cpp CUDA vs CPU (4.1%) and ENR fused vs sequential (3.1%).
- **Cause:** custom PTX/FFI quantized CUDA kernels and INT8 MMQ prefill vs llama.cpp's different CUDA kernels/cuBLAS/Flash-Attention accumulation order and F32 dynamic KV vs F16 fixed KV. No tokenizer mismatch was found (278/278 exact).
- **Disposition:** Not changed. A kernel rewrite to chase bit-identical logits would be an architectural change outside a minimal remediation and risks performance/regression; documented as a numerical tolerance caution for long-context/tie-heavy greedy decoding. No deterministic first-token or task failure attributable solely to this difference was observed in short/curated prompts; long greedy generations can diverge after the first token as a consequence of near-tie flips.

## 4. ENR-3W-003 — CUDA Performance and Concurrency Serialization (Open Deviation)

- **Evidence:** `ENR_LLAMA_CPP_OLLAMA_PERFORMANCE_REPORT.md` Sections 3–5, 8; raw `prefill_decode_raw.json`, `llama_bench_engine.json`, `enr_engine_bench.json`, `concurrency_raw.json`, `enr_profile.json`.
- **Measured gaps:**
  - API prefill: ENR 0.55× llama.cpp at 32 tokens, 0.69–0.88× at 512–32,768; ENR beats Ollama up to ~4K (1.03–5.44×) but trails Ollama at 8K–32K (0.69–0.85×).
  - API decode: ENR 260.5→227.4 tok/s vs Ollama 261.4→258.9 tok/s (roughly equal at 32 tokens; 11.8% slower relative ratio at 512, 13.9% at 1024 when expressed as Ollama advantage); ENR faster than llama-server API 209–211 tok/s.
  - Concurrency 1→8: ENR aggregate 225.5→218.3 tok/s flat, p95 latency 154→1,241 ms; llama-server scales 188.7→342.4 tok/s.
  - Direct profile: decode 128 tokens generates 26,119 kernel calls (~199/token), 531 ms kernel sum + 94 ms host launch in 637 ms decode wall; prefill dominated by `gemm_q4_k_mmq_mma`/`gemm_q6_k_mmq_mma`; no CUDA graph capture/replay, default stream + sync, per-model `GpuTransformer.gpuLock`.
- **Disposition:** Root cause measured and reported. No redesign performed (no new scheduler/stream/graph engine introduced; rules require no second engine/manager/context). `nsys`/`ncu` hardware counters remain unavailable.

## 5. ENR-3W-004 / ENR-3W-005 — API Compatibility Differences (Documented)

- **Raw BOS requirement:** ENR raw `/api/v1/inference` does not auto-prepend BOS; raw benchmark request prepends `<|begin_of_text|>`. llama-server `/completion` and Ollama `/api/generate` raw=true add BOS implicitly. Evidence: prompt token counts 33 for target 32, 129 for target 128, etc., equal across all three after ENR literal BOS; 278/278 tokenization match with ENR BOS prepended. Not changed to preserve existing public API behavior.
- **Prompt caching:** ENR creates per-request sessions with no cross-request prefix cache; Ollama still reused prompt prefixes even with `cache_prompt:false` (`prompt_eval_cached_count=14` observed). Prefill benchmark isolated this by unloading Ollama before every prefill.
- **HTTP shared sessions:** ENR HTTP API has no session creation endpoint; posting `session_id:"audit-shared-session"` returned `400 INVALID_REQUEST: Session not found`. In-process `EnrRuntime.createSession()` shared-session concurrent inference succeeded (`raw/enr_shared_session.json`) with 2 concurrent requests, 8 generated tokens each, 7 prompt tokens each, context_length 30, live_sessions 1. HTTP shared-session concurrency is therefore **NOT VERIFIED**, not reported as passing.

## 6. ENR-3W-006 — Verification Limitations and Unverified Areas

| Area | Status | Reason / evidence |
|---|---|---|
| Nsight Systems / Nsight Compute hardware counters | **NOT VERIFIED** | `nsys` and `ncu` not installed; timing-based ENR internal CUDA-event profile and external wall/server timings used instead |
| Real MiMo (`qwen35`) inference | **NOT VERIFIED** | Real 8.9 GiB GGUF exists; `ModelIntrospector` verified family `qwen35`, 32 blocks, hybrid (`hasSsm=true`), executable=true, missing=[] in 222 ms (`raw/arch_introspect.json`); real inference not executed in this audit. `MiMoMemoryAndConcurrencyTest` 2 skipped in default reactor |
| Real Qwen4 (`qwen4exp`) inference | **NOT VERIFIED** | Real 34 GiB `qwen4.gguf` exists; `ModelIntrospector` verified family `qwen4exp`, 41 blocks, hybrid, MoE capability `MOE_TOPK`, executable=true, missing=[] in 116 ms; manifest reports 912 tensors / 56.38B params; real inference not executed. `Qwen4CudaGenerationTest` skipped in reactor |
| Real DeepSeek inference | **NOT VERIFIED** | No DeepSeek GGUF artifact found locally; synthetic unit/integration tests pass (`DeepSeekTransformerTest` 5/5, `DeepSeekRuntimeIntegrationTest` 4/4) |
| Non-greedy/stochastic sampling parity | **NOT VERIFIED** | Only greedy temperature=0 tested across engines; sampler/RNG/penalty implementations differ by design |
| Ollama process RSS | **NOT VERIFIED** | Harness `ps` grep pattern did not match the Ollama runner process; GPU memory and HTTP functionality verified |
| Ollama standalone engine-level benchmark | **NOT APPLICABLE / NOT VERIFIED** | Ollama exposes no llama-bench-equivalent; llama.cpp binary used as engine reference; API-level Ollama measured |
| 30-minute sustained stability per engine | **VERIFIED** | Executed 1,800 s per engine sequential with isolation (`2026-12-19T11:27:29+01:00`–`12:58:05+01:00`): ENR 3,409/3,409, llama.cpp 2,816/2,816, Ollama 3,454/3,454 requests; 0 failures; constant GPU memory within each run; reload PASS; evidence `raw/sustained_30min_raw.json`, `raw/sustained_30min_requests.csv`, `telemetry/sustained_30min_telemetry.csv`, `logs/sustained_30min.log`; report Performance Section 7 |
| >32K prompt overflow behavior | **NOT VERIFIED** | 32K prefill succeeded on all three; context-overflow unit/integration test (`FamilyApiIntegrationTest` 7/7) passed on synthetic scenario; >32K service boundary not benchmarked |

## 7. Reference-Engine Observations (Not ENR Defects)

| ID | Engine | Observation | Evidence | Impact |
|---|---|---|---|---|
| REF-3W-001 | llama.cpp server | Malformed JSON returns HTTP 500 with parse error; missing prompt returns 400; unknown `model` field ignored and executed (HTTP 200) | `raw/api_semantics_raw.json` (`engines.llama.error_cases`) | API robustness difference; ENR returns 400 for all three invalid cases |
| REF-3W-002 | Ollama | `cache_prompt:false` still reused prompt prefix (`prompt_eval_cached_count=14` observed on repeated prompt; 3 on decode rows) | prefill/decode raw rows; `bench_prefill_decode.py` behavior | Benchmarks unloaded Ollama before each prefill; reported as cache semantic difference |
| REF-3W-003 | Ollama | Immediate post-unload GPU snapshot 1,487 MiB on 55/100 cycles, 1,259 MiB on 42, 1,289 on 2, 1,275 on 1; checkpoints 1,259–1,279 MiB; final memory-phase unload 1,274 MiB; raw cycle `ok:false` due harness missing `load_status` field, manual validation 100/100 HTTP 200 + ≥1 token + unload 200 | `raw/lifecycle_memory_raw.json`; `logs/lifecycle_memory.log` | No monotonic GPU leak; asynchronous runner teardown observed; harness bug disclosed |

## 8. Remediation Rules Compliance

- **Reproduce defect:** ENR-3W-001 reproduced pre-fix (`raw/api_semantics_prefix_raw.json`) against llama.cpp/Ollama references.
- **Compare reference:** llama.cpp and Ollama both returned empty content for stop `"Paris"` and `"Paris."` for stop `" Paris"`.
- **Minimal fix:** targeted stop-token suppression in `GenerationEngine` only; no new runtime/manager/context/engine; no duplicate architecture.
- **Regression test:** `GenerationStopTokenTest` updated and passed.
- **Focused tests:** `GenerationStopTokenTest` passed.
- **Full Maven reactor:** BUILD SUCCESS; 516 tests, 0 failures, 0 errors, 64 skipped (gated).
- **Real-model CUDA tests:** gated 22-test real-model suite passed after fix with the audited GGUF.
- **Repeat affected benchmark:** stop/stream/cancel/error API semantics rerun post-fix; ENR `"Paris"` stop now matches reference `content:""`.
- **Preserve unrelated work:** no Git mutations (no add/commit/push/reset/checkout/restore/stash); pre-existing modified/untracked files preserved.
- **No second audit database / storage:** no audit persistence integration was added; task evidence stored as report files/raw JSON under `/tmp/opencode/threeway_2026-12-19/` and copied to repository evidence directory.
- **No modifications to llama.cpp or Ollama:** llama.cpp source repo untouched; CUDA build created out-of-source under `/tmp/opencode/llama-cuda-build`; Ollama service/config untouched.

**Defect register status:** 1 ENR defect fixed and verified; 3 ENR open observations/limitations (one numerical tolerance, one performance deviation, API/feature differences); verification gaps and reference-engine observations explicitly disclosed. No unresolved functional correctness defect from this audit is known within tested scope.
