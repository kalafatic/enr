# ENR Final Acceptance Matrix

**Date:** 2026-12-16  
**Final build:** Java 25; `mvn -q install -DskipTests` exit 0; service PID `3901768`, version 2.6.12  
**Evidence roots:** `ENR_FINAL_BENCHMARK.md/.json/.csv`, `ENR_COMPLETE_REMEDIATION_REPORT.md`, `ENR_DUALITY_VERIFICATION.md`, `ENR_CUDA_PERFORMANCE_REPORT.md`, `ENR_MEMORY_AND_CONCURRENCY_REPORT.md`, `ENR_ARCHITECTURE_VERIFICATION.md`, `ENR_FINAL_QUALITY_REPORT.md`.

## 1. Requirement Acceptance

| Requirement | Status | Evidence / notes |
|---|---|---|
| Java 25 mandatory; Maven repo local | VERIFIED | Build/tests/install executed with `/usr/lib/jvm/java-25-openjdk-amd64` and `-Dmaven.repo.local=/home/petr/.m2/repository`; `mvn install` exit 0; full test suite 441 tests 0 failures/0 errors. |
| Preserve dual identity (native + Ollama-compatible provider) on one public API | VERIFIED | One routing/manager/API path with `ENR_NATIVE` and `OLLAMA_PROXY`; no duplicate provider config; `ENR_DUALITY_VERIFICATION.md`. |
| Provider modes `ENR_NATIVE`, `OLLAMA`, `AUTO`, configured safe `FALLBACK`; deterministic observable selection | VERIFIED | Additive `runtime.provider_mode` / `allow_provider_fallback` and request `provider_mode`/`provider`; strict modes, deterministic precedence, response fields; tests + live probes. |
| No blind fallback after partial streaming; no duplicate provider config system | VERIFIED | Streaming fallback only before any content chunk; post-content error propagates; fallback tests pass; config reused existing record/loader. |
| Fix Llama prefill/decode gaps | PARTIALLY VERIFIED | Llama decode ~73–82% Ollama; long-context prefill remains 1.4–7.2× worse TTFT; correct but not parity. |
| Fix Q8 production path | VERIFIED | Tensor-core Q8 MMA path for seq≥32/in%64/scratch-bound; exact small path retained; synthetic/real drift bounded; quantized tests pass. |
| Fix MIMO heap OOM | VERIFIED | 512/1024/2048/4096 live prefill and 8K direct prefill 0 errors; post-GC heap stable ~12–12.5 GB; no CPU fallbacks. |
| Fix MIMO CUDA concurrency SIGSEGV | VERIFIED | Hybrid forward lock; concurrency levels 1/2/4 0 failures; direct 2-thread sessions pass; 30-min stability 0 errors. |
| Hybrid GPU efficiency | PARTIALLY VERIFIED | Pinned staging, compact attention, resident KV/state, fused Q8 MLP reduce overhead; MIMO decode still ~5 tok/s vs Ollama ~85 tok/s. |
| Long-context attention/KV | VERIFIED (correctness/safety); PARTIAL (performance) | MIMO 4K live/8K direct complete; long-context quality exact; performance behind Ollama. |
| Qwen4/DeepSeek real-model verification where artifacts exist | PARTIAL / BLOCKED | Qwen4 ENR real generation verified, Ollama unsupported (tokenizer); DeepSeek legacy ENR explicitly BLOCKED (`MLA_LEGACY_KV_B`), Ollama verified; no compatible split artifact. |
| Automated tests for CUDA, numerical, architecture, native inference, Ollama proxy, routing, fallback, streaming, cancellation, memory, concurrency, real-model | VERIFIED | Full suite 441 tests (53 skipped default) 0 fail/0 err; gated batches: Llama 16 tests, MiMo 7, Qwen4 6, plus real-model harnesses; `TwoModeRoutingTest` 27 tests; all pass. |
| Final benchmark after final build: three-way Llama (`ENR_NATIVE`, `ENR -> Ollama`, direct Ollama) | VERIFIED | All stages completed with 0 failed requests; proxy backend/mode/fallback labels exact; proxy quality equals direct Ollama. |
| MIMO benchmark | VERIFIED | Live API prefill 512–4096, generation 32–512, concurrency 1/2/4, loading 3 cycles, quality 20 prompts, 30-min stability; no OOM/SIGSEGV. |
| Quality ≥20 prompts | VERIFIED | 20 prompts per model/engine; Llama 17/20 all three engines; MIMO 19/20 ENR & Ollama with 0 divergences; Qwen4/DeepSeek feasibility separately reported. |
| 30-min stability per supported engine/model | VERIFIED | llama/ENR, llama/PROXY, llama/OLLAMA, mimo/ENR, mimo/OLLAMA each target 1,800 s; see stability table. |
| ≥3 load/unload cycles | VERIFIED | 3 cycles each for llama ENR/PROXY/OLLAMA and mimo ENR/OLLAMA; GPU returned to 271 MiB baseline every cycle. |
| Ten new deliverables created, previous artifacts preserved | VERIFIED | All required files present; old CUDA report backed up as `ENR_CUDA_PERFORMANCE_REPORT_PREVIOUS_2026-12-16.md`; prior benchmark/report files untouched. |

## 2. Stability Outcomes

| Model | Engine | Actual s | Target s | Requests | Errors | Eval tokens | Aborted | Recovery OK | Backends | Fallback values |
|---|---|---|---|---|---|---|---|---|---|---|
| llama | ENR | 1800.4 | 1800 | 2562 | 0 | 327936 | none | True | ENR_NATIVE | False |
| llama | PROXY | 1800.0 | 1800 | 3428 | 0 | 438784 | none | True | OLLAMA_PROXY | False |
| llama | OLLAMA | 1800.3 | 1800 | 3396 | 0 | 434688 | none | True |  | None |
| mimo | ENR | 1802.1 | 1800 | 144 | 0 | 9216 | none | True | ENR_NATIVE | False |
| mimo | OLLAMA | 1799.4 | 1800 | 1970 | 0 | 126080 | none | True |  | None |

## 3. Separate Readiness Verdicts (Required)

### Native runtime readiness — **PARTIALLY READY (correctness/memory/concurrency ready; performance not ready)**
Llama and MIMO native execution are numerically verified, memory-safe and concurrency-safe on the final build; Qwen4 native inference works; DeepSeek native is blocked by missing split-layout support. Llama decode is ~73–82% of Ollama and MIMO decode ~5–6% of Ollama, with long-context prefill far slower, so ENR native is not a drop-in performance replacement.

### Ollama proxy readiness — **READY / VERIFIED**
Three-way Llama proxy path selected `OLLAMA_PROXY`/`ollama` deterministically, produced quality identical to direct Ollama, passed 3 load/unload cycles, 30-min stability, cancellation/recovery and API compatibility. MIMO explicit proxy probe verified. Default fallback=false and no blind post-content fallback.

### Fallback readiness — **READY (opt-in, bounded, observable)**
Routing-time stale-native fallback and native execution fallback are implemented behind explicit `FALLBACK` or `AUTO` + `allow_provider_fallback=true`; default disabled; original error and fallback reason exposed; streaming fallback blocked after content emission; tests cover both. Fallback policy verified with managed mocks in tests; the live service was not intentionally sabotaged.

### Performance readiness — **NOT READY for parity; PARTIALLY IMPROVED**
Llama server decode ratios (32/128/512/1024): 81.9%, 77.5%, 72.8%, n/a. Llama TTFT ratios 32–32K: 248.8%, 226.7%, 142.2%, 143.4%, 345.8%, 720.9%. MIMO decode/Prefill: see CUDA report; no parity. No fabricated targets or hidden CPU fallback.

### Architecture readiness — **READY for Llama, MIMO/Qwen35 and Qwen4 native; BLOCKED for DeepSeek legacy native**
Real-model GPU verification confirms Llama, MIMO/Qwen35 and Qwen4 native paths; Qwen4 Ollama remains unsupported; DeepSeek legacy explicitly rejected by ENR and supported by Ollama; no artifact substitution. Shared architecture boundaries preserved.

### Stability readiness — **READY (0 errors in all 30-min loops, 3/3 load/unload cycles returned GPU)**
Final stability results: llama/ENR: 2562 requests, 0 errors, 1800.4 s, aborted=None, llama/PROXY: 3428 requests, 0 errors, 1800.0 s, aborted=None, llama/OLLAMA: 3396 requests, 0 errors, 1800.3 s, aborted=None, mimo/ENR: 144 requests, 0 errors, 1802.1 s, aborted=None, mimo/OLLAMA: 1970 requests, 0 errors, 1799.4 s, aborted=None.

## 4. Remaining Defects / Limitations (Disclosed)

- MIMO ENR real decode remains ~5 tok/s vs Ollama ~85 tok/s in final benchmark; long-context speed is improved but still far below Ollama.
- Qwen4 Ollama remains unsupported (HTTP 500 unknown pre-tokenizer type 'qwen4'); ENR real generation works but prefill/first-content ~31 s.
- DeepSeek legacy combined-layout artifact remains explicitly rejected by ENR (missing MLA_LEGACY_KV_B); Ollama serves it. No split-layout DeepSeek artifact exists locally.
- MIMO weights remain residency-limited by QuantStore Java heap (~9.5 GB live), so low -Xmx cannot load the model; heap does not grow across long prefill/concurrency after remediation.
- Strict `ENR_NATIVE` error payload for an Ollama-only unloaded model reports requested `backend=ENR_NATIVE` and generic `enr_registered=true`; no native load/Ollama call happens. Diagnostics nuance only.
- 16K/32K MIMO contexts were not run in final service benchmark; 4K live and 8K direct verified. 16K/32K MIMO remains NOT VERIFIED.
- Qwen4 20-prompt quality benchmark not run (no Ollama support; ENR feasibility only).
- Fallback live-service sabotage test not run; managed-mock tests provide fallback verification.

