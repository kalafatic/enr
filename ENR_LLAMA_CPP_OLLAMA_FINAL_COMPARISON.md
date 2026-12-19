# ENR Native vs llama.cpp vs Ollama — Final Comparison and Decision

**Date:** 19 December 2026  
**Repository:** `/home/petr/git/enr-221126` (branch `master`, Git HEAD `c7904bc0e4c18c5a515b6eef7a373021c34173c4`; pre-existing uncommitted work and reports preserved)  
**Reference llama.cpp:** `/home/petr/git/llama.cpp`, commit `eb25b7263e1604b4382295563f5a924002d6f87c` (unmodified), build 10618 CUDA 13.2 out-of-source at `/tmp/opencode/llama-cuda-build`  
**Reference Ollama:** production service `0.40.16` on port 11434, bundled runner `llama.cpp 0.9.0-dev` commit `6c01da627`  
**Model:** `/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf`, SHA-256 `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`, 2,019,377,376 bytes; Ollama blob byte-identical  
**Platform:** NVIDIA GeForce RTX 5070 Ti (16,303 MiB, driver 595.112.07), 64 logical AMD EPYC 7302 CPUs, 121 GiB RAM, Java 25.0.5.1, CUDA 13.2 local toolkit for llama.cpp build, no `nsys`/`ncu` installed  
**Companion reports (same date):**
- `ENR_LLAMA_CPP_OLLAMA_SOURCE_AUDIT_REPORT.md`
- `ENR_LLAMA_CPP_OLLAMA_CORRECTNESS_REPORT.md`
- `ENR_LLAMA_CPP_OLLAMA_PERFORMANCE_REPORT.md`
- `ENR_LLAMA_CPP_OLLAMA_DEFECT_REGISTER.md`

**Raw evidence:** `/tmp/opencode/threeway_2026-12-19/raw/` and `logs/`; repository copy `ENR_LLAMA_CPP_OLLAMA_EVIDENCE_2026-12-19/`. Prior comprehensive reports (`ENR_COMPREHENSIVE_REFERENCE_AUDIT_REPORT.md`, `ENR_COMPREHENSIVE_REMEDIATION_REPORT.md`, `ENR_COMPREHENSIVE_REGRESSION_REPORT.md`) and all earlier benchmark reports were preserved unchanged.

## 1. Executive Decision

**Final status: CONDITIONAL PASS — ENR Native is functionally correct and production-usable for single-stream Llama 3.2 3B inference on RTX 5070 Ti, with measured performance, numerical-tolerance, and API-semantics caveats; it is not full performance parity with llama.cpp at high concurrency or long-context prefill.**

| Decision dimension | Verdict | Basis |
|---|---|---|
| Functional correctness (Llama 3.2 3B, greedy) | **PASS within tested scope** | Tokenization 278/278 exact; prompt tokens 20/20 equal across all engines; stop-token defect fixed and re-verified; gated 22-test real-model CUDA suite and full 516-test Maven reactor pass |
| Numerical equivalence to llama.cpp | **PARTIAL / tolerance caution** | Argmax 4/4 and top-5 5/5 match; relRMS grows from 3.3–5.8% short context to 18.6% at 2,048 tokens; not bit-identical |
| Single-stream API prefill | **PARTIAL** | 0.55–0.88× llama.cpp; beats Ollama 1.03–5.44× up to 4K, trails Ollama 0.69–0.85× at 8K–32K |
| Single-stream API decode | **PASS / near parity** | 260.5→227.4 tok/s vs Ollama 261.4→258.9 and llama-server 210.4→209.2; ~parity at 32 tokens, 12–14% behind Ollama at 512–1024 |
| Concurrency (1–8) | **PARTIAL** | Zero errors at all levels, but aggregate throughput flat 218–236 tok/s due per-model GPU lock; p95 1,241 ms at 8 vs llama 742 ms / Ollama 1,111 ms |
| Memory and KV | **PASS with trade-off** | Loaded 3,537 MiB vs llama 8,027 / Ollama 8,369; F32 dynamic KV reaches 11,993 MiB at 32K prefill vs ~8,035–8,395 fixed |
| Lifecycle stability | **PASS** | 100/100 cycles all engines; ENR/llama zero GPU drift; reload works; ENR retains ~228 MiB shared context after unload |
| API compatibility | **PASS with documented differences** | Stop/stream/cancel semantics verified; ENR strict validation; raw BOS requirement, no prompt prefix cache, no HTTP session creation |
| Architecture isolation | **PASS within inspected/tested scope** | Unknown families fail explicitly; adapter/executor registry single path; explicit `ENR_NATIVE` never falls back; tests 8/8 + 7/7 + routing 27/27 |
| Production readiness | **CONDITIONAL** | Suitable for low-concurrency single-model service; not recommended for high-concurrency throughput parity without scheduler/CUDA-graph work; long-context numerical sensitivity and F32 KV headroom must be accepted |
| Open blocking ENR defects | **NONE in tested scope** | ENR-3W-001 fixed/verified; remaining entries are documented limitations/verification gaps |

**Decision rationale:** ENR passes every functional and CUDA-lifecycle gate exercised, including the same byte-identical model and tokenizer as Ollama/llama.cpp, the full Maven reactor, 22 real-model CUDA tests, 100 lifecycle cycles, 30-minute sustained runs (Section 6), and corrected stop-string behavior. It delivers comparable or better single-stream decode than llama-server API and near-Ollama decode at short lengths, with significantly lower loaded GPU memory. It does not match llama.cpp prefill throughput (0.55–0.88×), long-context prefill at 32K (0.69×), or 8-way concurrency (llama 342 vs ENR 218 tok/s), and its long-context raw logits diverge more than llama.cpp's own CUDA-vs-CPU baseline. Those are verified performance/accuracy-tolerance limitations rather than hidden correctness failures.

## 2. Three-Way Comparison Matrix

### 2.1 Correctness and semantics

| Test | ENR Native | llama.cpp | Ollama | Raw evidence |
|---|---|---|---|---|
| Model SHA-256 match | `dde5aa3f…f7ccdff` | same file | same blob hash | `model_probe.json`, `environment.json` |
| Tokenizer sequence parity vs llama.cpp | 278/278 exact | reference | API token counts match | `tokenization_compare.json` |
| 20 raw prompt prompt-token counts | 20/20 equal ENR=llama=Ollama | same | same | `correctness_20prompts_raw.json` |
| 20 raw prompt first-token match ENR vs llama | 18/20 equal | — | — | `correctness_20prompts_raw.json` |
| 20 raw prompt exact text ENR vs llama / Ollama | 8/20 vs llama; 4/20 vs Ollama | — | — | `correctness_20prompts_raw.json` |
| Chat 8-category pass | 6/8 | 5/8 | 6/8 | `chat_quality_8categories.json` |
| Chat ENR vs Ollama exact text | 7/8 equal | — | — | `chat_quality_8categories.json` |
| Chat prompt tokens ENR vs Ollama / llama | equal 8/8 vs Ollama; llama +10 due `Today Date` | template injects date | matches ENR | `chat_quality_8categories.json` |
| Logits argmax / top-5 | argmax 4/4 main cases and 6/6 prefix curve; top-5 5/5 main, 4–5/5 prefix | reference | not measured | `logits_compare.json`, `logits_prefix_curve.json` |
| Stop `"Paris"` content | `""` (post-fix; pre-fix leaked `"Paris"`) | `""` | `""` | `api_semantics_raw.json`, `api_semantics_prefix_raw.json` |
| Streaming first content | 32.36 ms | 18.58 ms | 12.61 ms | `api_semantics_raw.json` |
| Explicit cancel | `200 {"cancelled":true}`, 0 post-cancel events, `CANCELLED` | client close; slot idle | client close; model stays loaded | `api_semantics_raw.json` |
| Invalid request handling | malformed/missing/unknown = 400/400/400 | 500/400/**200 unknown model ignored** | 400/404/404 | `api_semantics_raw.json` |

### 2.2 Performance (API-level medians, engine timings)

| Metric | ENR | llama.cpp | Ollama | Best / comparison |
|---|---|---|---|---|
| Prefill 32 tok/s | 2,138.8 | 3,875.5 | 393.1 | llama 1.81× ENR; ENR 5.44× Ollama |
| Prefill 128 tok/s | 5,747.6 | 8,593.1 | 1,396.0 | llama 1.50× ENR; ENR 4.12× Ollama |
| Prefill 512 tok/s | 10,291.1 | 12,878.1 | 4,444.4 | llama 1.25× ENR; ENR 2.32× Ollama |
| Prefill 1024 tok/s | 12,326.3 | 13,968.6 | 6,400.4 | llama 1.13× ENR; ENR 1.93× Ollama |
| Prefill 2048 tok/s | 11,806.0 | 14,367.7 | 8,638.0 | llama 1.22× ENR; ENR 1.37× Ollama |
| Prefill 4096 tok/s | 10,918.6 | 13,727.6 | 10,638.3 | llama 1.26× ENR; ENR 1.03× Ollama |
| Prefill 8192 tok/s | 9,458.8 | 12,453.7 | 11,069.4 | llama 1.32× ENR; Ollama 1.17× ENR |
| Prefill 16384 tok/s | 7,184.0 | 10,019.2 | 9,882.1 | llama 1.39× ENR; Ollama 1.38× ENR |
| Prefill 32768 tok/s | 4,664.5 | 6,778.2 | 6,760.2 | llama 1.45× ENR; Ollama 1.45× ENR |
| Decode 32 tok/s (engine) | 260.5 | 210.4 | 261.4 | ENR ≈ Ollama; ENR 1.24× llama |
| Decode 128 tok/s (engine) | 258.0 | 211.4 | 264.9 | ENR 0.97× Ollama; 1.22× llama |
| Decode 256 tok/s (engine) | 257.3 | 211.1 | 265.1 | ENR 0.97× Ollama; 1.22× llama |
| Decode 512 tok/s (engine) | 235.3 | 210.6 | 263.2 | ENR 0.89× Ollama; 1.12× llama |
| Decode 1024 tok/s (engine) | 227.4 | 209.2 | 258.9 | ENR 0.88× Ollama; 1.09× llama |
| Engine-level prefill (llama-bench vs ENR direct) | 2,139–12,717 | 4,486–14,813 | n/a | ENR 0.48–0.86× llama-bench |
| Engine-level decode (llama-bench vs ENR direct) | 223–251 | 296–303 | n/a | ENR 0.75–0.83× llama-bench (ENR includes argmax; llama-bench random-token no sampler) |
| Concurrency 8 aggregate tok/s | 218.3 | 342.4 | 232.3 | llama 1.57× ENR; Ollama 1.06× ENR |
| Concurrency 8 p95 latency | 1,241.3 ms | 741.6 ms | 1,110.6 ms | llama best |
| 100-cycle load median | 2,875.0 ms | 1,284.2 ms | 3,335.2 ms | llama fastest; ENR fastest strict unload (197.9 ms vs llama 264.2; Ollama 653.3 incl. 400 ms harness wait) |
| 100-cycle unload median | 197.9 ms | 264.2 ms | 653.3 ms (incl. 400 ms wait) | ENR lowest measured |
| Loaded GPU memory | 3,537 MiB | 8,027 MiB | 8,369 MiB | ENR lowest loaded |
| 32K prefill peak GPU memory | 11,993 MiB | 8,035 MiB | 8,395 MiB | ENR highest long-context peak (F32 dynamic KV + activations) |
| 30-minute sustained | 3,409/3,409 ok; 257.9 decode tok/s; GPU flat 3,543 MiB; reload PASS | 2,816/2,816 ok; 212.5 decode tok/s; GPU flat 8,031 MiB; reload PASS | 3,454/3,454 ok; 266.3 decode tok/s; GPU flat 8,373 MiB; reload PASS | **PASS** — 9,679/9,679 requests, 0 errors across 3×30-min isolated runs |

### 2.3 Architecture, CUDA lifecycle and defect status

| Area | Result | Evidence |
|---|---|---|
| CUDA shared context, thread binding, module init, launch error checks | PASS | Source audit Sections 4; lifecycle/memory 100 cycles; gated `CudaContextLifecycleTest` 2/2, `GpuConcurrentTest`, `GpuUnloadDuringInferenceTest`, `GpuPrefillAndLifecycleTest` pass |
| CUDA lifecycle memory stability | PASS | ENR 100/100 cycles, 1,487 MiB constant, 0 drift; llama 100/100, 1,259 MiB, 0 drift; Ollama 100/100, checkpoints 1,259–1,279 MiB (20 MiB spread, transient immediate reading 1,487 MiB) |
| Architecture isolation tests | PASS | `ArchitectureFrameworkTest` 8/8, `AdapterIsolationTest` 7/7, `DeepSeekTransformerTest` 5/5, `DeepSeekRuntimeIntegrationTest` 4/4, `HybridOpsTest` 4/4 |
| Provider routing/no fallback under explicit `ENR_NATIVE` | PASS | `EnrManager.fallbackAllowed` only FALLBACK or AUTO+allow; `TwoModeRoutingTest` 27/27; `StreamingFallbackGuardTest` passed; server config explicit ENR_NATIVE / fallback false |
| Architecture real-model verification | PARTIAL | Llama 3.2 3B real benchmark/correctness PASS; MiMo/Qwen4 only introspector (`executable=true`, missing=[]); DeepSeek no model |
| Open ENR functional defects | 0 known in tested scope | Defect register; ENR-3W-001 fixed |
| ENR full Maven reactor after fix | PASS | 14 modules, 516 tests, 0 failures, 0 errors, 64 skipped, BUILD SUCCESS |
| ENR gated real-model CUDA tests after fix | PASS | 22 tests, 0 failures, 0 errors, 0 skipped |
| ENR focused stop regression | PASS | `GenerationStopTokenTest` 1/1 |

## 3. Verification Status Taxonomy

| Status | Items |
|---|---|
| **IMPLEMENTED** | Stop-token suppression in `GenerationEngine.java`; regression assertions in `GenerationStopTokenTest.java`; five dated reports and raw evidence copy |
| **VERIFIED** | Tokenization 278/278; 20-prompt prompt-token parity; stop post-fix three-way semantics; full Maven reactor; 22 gated real-model CUDA tests; API prefill/decode benchmarks; engine-level llama-bench/ENR direct; concurrency 1/2/4/8; memory/KV; 100 lifecycle cycles each; 30-minute sustained stability each (9,679/9,679 requests, 0 errors, reload PASS); ENR timing-based kernel profile; architecture/routing tests; explicit ENR_NATIVE no fallback |
| **PARTIAL** | Greedy text equivalence after start token (numerical kernel divergence); long-context numerical tolerance; API prefill relative to llama.cpp; concurrency scaling; MiMo/Qwen4 only descriptor/planner (real inference not run) |
| **NOT VERIFIED** | `nsys`/`ncu` hardware counters and occupancy/spill metrics; non-greedy/stochastic sampling parity; HTTP shared-session concurrency; Ollama direct engine-level benchmark; Ollama runner RSS; DeepSeek real-model inference; >32K prompt overflow behavior |

## 4. Files Modified and Added by This Audit

Only two source/test files were changed for remediation; all pre-existing modifications in the working tree were preserved.

| File | Change |
|---|---|
| `enr-inference/src/main/java/ai/enr/inference/GenerationEngine.java` | Skip decoder/listener emission for request stop token while counting it; terminate with `STOP_TOKEN` |
| `enr-inference/src/test/java/ai/enr/inference/GenerationStopTokenTest.java` | Assert stop-token text suppression and listener empty emission |
| `ENR_LLAMA_CPP_OLLAMA_SOURCE_AUDIT_REPORT.md` | New report |
| `ENR_LLAMA_CPP_OLLAMA_CORRECTNESS_REPORT.md` | New report |
| `ENR_LLAMA_CPP_OLLAMA_PERFORMANCE_REPORT.md` | New report |
| `ENR_LLAMA_CPP_OLLAMA_DEFECT_REGISTER.md` | New report |
| `ENR_LLAMA_CPP_OLLAMA_FINAL_COMPARISON.md` | New report (this file) |
| `ENR_LLAMA_CPP_OLLAMA_EVIDENCE_2026-12-19/` | New evidence directory (raw JSON/CSV/logs/scripts copy) |

No database migrations. No Git add/commit/push/reset/checkout/restore/stash. No modifications to `/home/petr/git/llama.cpp`, Ollama configuration/model store, or production Ollama service (pid 6861). Isolated ENR/llama servers were stopped after benchmarks; stale pre-existing ENR service pid 3242766 on port 28780 was not touched.

## 5. Production Recommendation

1. **Use ENR Native for single-stream/local Llama 3.2 3B serving on RTX 5070 Ti** where low loaded GPU memory, strict `ENR_NATIVE` routing, explicit cancellation, strong request validation, and tokenizer/chat parity matter. Decode performance is near Ollama at short outputs and above llama-server API, and lifecycle stability is proven over 100 cycles and sustained run.
2. **Do not claim full llama.cpp parity** for prefill throughput (0.55–0.88×) or multi-request concurrency (flat 218–236 tok/s vs llama-server scaling to 342 tok/s at 8). For high-concurrency serving, use llama.cpp server or add a batched scheduler/CUDA graph work in a separately approved architectural task.
3. **Accept or mitigate two long-context caveats:** ENR's F32 dynamic KV reaches 11,993 MiB GPU peak at 32K prefill (vs ~8.0–8.4 GiB fixed for llama.cpp/Ollama), and raw logits diverge up to 18.6% relRMS from llama.cpp at 2,048 tokens despite matching argmax/top-5 on tested prompts. Validate any long-context sensitive workload before production reliance.
4. **Keep stop-token fix** and retain `GenerationStopTokenTest`; publish raw BOS requirement and no-prefix-cache/no-HTTP-session-creation API differences to consumers.
5. **Do not infer unverified capabilities:** hardware-counter optimization work, non-greedy sampling parity, HTTP shared sessions, and real MiMo/Qwen4/DeepSeek inference remain outside verified scope.

## 6. Sustained Stability and Long-Run Evidence

**30-minute per-engine run:** started `2026-12-19T11:27:29.627+01:00`, finished `2026-12-19T12:58:05.374+01:00`; 1,800 s per engine sequential with GPU isolation; unique `Sustained{idx}:` prompt prefixes; `max_tokens=128`; greedy; full reload check after each engine. Raw: `raw/sustained_30min_raw.json`, `raw/sustained_30min_requests.csv`, `telemetry/sustained_30min_telemetry.csv`, `logs/sustained_30min.log`. Preliminary 5-minute run preserved as `raw/sustained_5min_raw.json`.

| Engine | Duration s | Success/Total | Failures | Median wall ms | p95 wall ms | Median decode tok/s | Median prefill ms | GPU MiB min/max | Reload |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ENR | 1,800.429 | 3,409/3,409 | 0 | 518.8 | 534.9 | 257.9 | 16.96 | 3,543 / 3,543 | PASS (unload 200, load 200, first infer 200; GPU after unload 1,487) |
| llama.cpp | 1,800.415 | 2,816/2,816 | 0 | 628.0 | 643.4 | 212.5 | 10.96 | 8,031 / 8,031 | PASS (restart 1,376 ms, first infer 200; GPU after unload 1,259) |
| Ollama | 1,800.224 | 3,454/3,454 | 0 | 505.6 | 531.4 | 266.3 | 10.08 | 8,373 / 8,373 | PASS (unload → reload first infer 200; GPU after unload 1,259) |

Total across the three 30-minute runs: **9,679/9,679 HTTP-successful non-empty requests, 0 errors**, constant GPU memory within every engine run, and successful unload/reload + inference on all three. The preliminary 5-minute run also completed 100% successful (ENR 568/568, llama 470/470, Ollama 568/568) with reload PASS. Sustained throughput ordering matches the short decode benchmark: Ollama 266.3 > ENR 257.9 > llama-server 212.5 median decode tok/s; ENR p95 client wall latency 534.9 ms vs Ollama 531.4 ms and llama.cpp 643.4 ms.

## 7. Reproducible Evidence Index

| Evidence | Location in `/tmp/opencode/threeway_2026-12-19/` |
|---|---|
| Environment and hardware inventory | `raw/environment.json` |
| GGUF/model probe and Ollama show | `raw/model_probe.json`, `raw/ollama_show_llama32.json` |
| Tokenization parity | `raw/tokenization_compare.json`, `raw/enr_tokenize.jsonl`, `logs/tokenize_compare.log` |
| API prefill/decode | `raw/prefill_decode_raw.json`, `logs/prefill_decode.log` |
| Engine-level llama-bench | `raw/llama_bench_engine.json`, `logs/llama_bench_engine.err` |
| Engine-level ENR direct | `raw/enr_engine_bench.json`, `logs/enr_engine_bench.log` |
| Concurrency 1/2/4/8 | `raw/concurrency_raw.json`, `logs/concurrency.log`, `raw/enr_shared_session.json` |
| Memory/KV + 100 lifecycle cycles | `raw/lifecycle_memory_raw.json`, `logs/lifecycle_memory.log` |
| Correctness 20 raw prompts | `raw/correctness_20prompts_raw.json`, `logs/correctness.log` |
| Chat quality 8 categories | `raw/chat_quality_8categories.json`, `logs/chat_quality.log` |
| Full-model logits + prefix curve | `raw/logits_compare.json`, `raw/logits_prefix_curve.json`, corresponding `.bin` files, `logs/logits_compare.log` |
| API stop/stream/cancel/error semantics (pre/post fix) | `raw/api_semantics_prefix_raw.json`, `raw/api_semantics_raw.json`, `logs/api_semantics.log`, `logs/api_semantics_postfix.log` |
| ENR kernel profile | `raw/enr_profile.json`, `logs/enr_profile.log` |
| Architecture introspection | `raw/arch_introspect.json`, `logs/arch_introspect.log` |
| 30-min/5-min sustained stability | `raw/sustained_30min_raw.json`, `raw/sustained_30min_requests.csv`, `telemetry/sustained_30min_telemetry.csv`, `logs/sustained_30min.log` (plus `*_5min_*` preliminary files) |
| Maven full reactor / gated CUDA | `logs/mvn_after_stop_fix.log`, `logs/gated_after_stop_fix.log` |
| Summary machine-readable rollup | `raw/summary.json`, `logs/summary.txt` |
| Reproducible scripts | `scripts/` (copied to evidence directory) |
| Isolated ENR server config/classpath | `enr/enr.yaml`, `/tmp/opencode/enr_remediation/server_cp.txt`, `EnrBenchServer` class copy `/tmp/opencode/enr_comprehensive` |
| Proposed serving runtime | `/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf` |
| llama.cpp CUDA binary | `/tmp/opencode/llama-cuda-build/bin/llama-bench`, `llama-server`, `llama-tokenize` |

## 8. Remaining Limitations

- Long-context raw logit divergence and F32 KV memory peak are accepted/verified limitations; further improvement requires targeted numerical/kernel work and regression baselines.
- Hardware profiling (`nsys`/`ncu`) unavailable; occupancy/register/bank-conflict diagnostics are NOT VERIFIED.
- Non-Llama real-model inference not executed; architecture isolation is verified by descriptor/planner, adapter tests and existing unit/hybrid/deepseek tests.
- Non-greedy stochastic parity not tested.
- HTTP session-creation API does not exist in this ENR version; shared-session concurrency is in-process only.
- Ollama direct engine-level tooling is absent; llama-bench used as engine reference.
- The 20-prompt raw completion suite lacks chat templating by design; instruction-following failures there are mode artifacts and are separated from chat-template quality results.

**Final decision:** **CONDITIONAL PASS** for ENR Native Llama 3.2 3B on RTX 5070 Ti with the caveats above; **no blocking ENR functional correctness defect remains in verified scope**; **performance and numerical parity with llama.cpp are partial, not complete**. All unverified items are explicitly listed and must not be represented as passing.
