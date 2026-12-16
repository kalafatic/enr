# ENR Performance Validation Report (Remediated Runtime)

**Date:** 2026-12-15  
**Artifact:** `llama3.2:3b`, SHA-256 `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`
(identical shared blob used by ENR native and Ollama; SHA-256 re-verified in the v2 environment snapshot)  
**Baseline:** `ENR_OLLAMA_BENCHMARK_REPORT.md` (pre-remediation v1 measurements)  
**Remediated build:** current working tree, Java 25, Maven multi-module build; ENR native
`ENR_NATIVE` / `fused_cuda`, CUDA confirmed by `final_backend=ENR_NATIVE` on every reported request.  
**Raw data:** `ENR_PERFORMANCE_VALIDATION_RESULTS.json` / `.csv` in the repository
(v2 benchmark, stability, and final-build memory-lifecycle evidence; raw telemetry also at
`/tmp/opencode/bench_results_v2.json` and `/tmp/opencode/stability_v2_telemetry.json`).
**Final-build note:** the v2 benchmark ran on the remediation build; the subsequent
host-cache release/GC cleanup, `ModelManagementService` race fix and unload verification
were applied afterwards and validated by the final full Maven suite, repeated unload/reload
cycles and the gated real-model tests reported below (they do not alter inference math or
kernels).

> Important: the acceptance targets in the original task require ≥90% of Ollama
> generation/prompt throughput and ≤110% TTFT. This remediation fixes the identified
> correctness, memory and lifecycle defects and improves ENR substantially, but the
> measured v2 results below **still do not meet those throughput/TTFT targets** on this
> hardware. They are reported without adjustment; no target is marked PASS unless the
> measured inequality actually holds.

---

## 1. Environment and Method

- **Host:** AMD EPYC 7302 2×16-core (64 threads), 121.5 GiB RAM, NVIDIA RTX 5070 Ti
  16,303 MiB, driver 595.112.07, Ubuntu 24.04.5 LTS, OpenJDK 25.0.5.1, ENR 2.6.12,
  Ollama 0.40.16.
- **Model isolation:** ENR model loaded via `/api/v1/models/start {"id":"llama3.2:3b",
  "backend":"cuda"}`; Ollama stopped before ENR runs and vice versa. Every ENR request
  verified `backend=ENR_NATIVE` and `execution_path=fused_cuda` (no proxy/CPU fallback).
- **Parameters:** identical messages/options: temperature 0, seed 42, top_p 0.9, top_k 40,
  repeat_penalty 1.0, `num_ctx` per test, `num_predict` target, streaming `/api/chat`.
- **Prompt cache control:** TTFT prompt prefixes are changed every repetition; generation
  prompts are varied per repetition. Reverse-order checks (ENR→Ollama) included.
- **Template difference disclosed:** remediation now renders the GGUF-embedded Llama-3
  template including both "Cutting Knowledge Date" and "Today Date". Ollama 0.40.16 uses
  its own built-in Go template with only "Cutting Knowledge Date" (no Today Date, no BOS
  in template, different whitespace). Content tokenization matches (ENR−Ollama prompt
  token difference stays constant as message length grows); the constant template offset
  is now ENR +10 tokens vs Ollama (was ENR −15 before remediation). ENR follows the model
  metadata rather than hardcoding Ollama's template, as required.
- **Measurement:** identical harness as v1 with 1 s `nvidia-smi`/RSS/CPU/`jstat` telemetry.
- **Final verification build:** after the benchmark, `mvn test` (Java 25) passed with
  419 tests run, 372 passed, 47 skipped (gated real-model tests), 0 failures, 0 errors
  across `enr-model-loader`, `enr-tokenizer`, `enr-compute-cpu`, `enr-compute-cuda`,
  `enr-inference`, `enr-runtime` and `enr-tests`. Gated real-model checks re-executed on
  the final build: `PrefillKernelsTest` (5 checks), `GpuTransformerCorrectnessTest`
  (24/24 greedy tokens match, max diff 4.96e-5), `GpuPrefillAndLifecycleTest`
  (300-token diff 9.54e-6, VRAM unchanged after 8 sessions), `GpuUnloadDuringInferenceTest`
  (post-unload CANCELLED, VRAM 12,556→12,556 MiB baseline, reload generated 16 tokens).

---

## 2. Loading / Warm-up / Unload (Test A)

| Metric (median of 3 cold cycles unless noted) | Ollama v2 | ENR v1 (old) | ENR v2 (remediated) |
|---|---|---|---|
| API model load | n/a | 3.179 s | **1.848 s** |
| Cold → first token | 2.620 s | 4.721 s | **2.848 s** |
| First inference after load | (included) | 1.280 s | **1.012 s** |
| Warm second request first token | 0.0175 s | 0.1148 s | **0.0758 s** |
| Unload | 0.160 s | 0.128 s | **0.100 s** |

ENR cold start improved by ~40% and is now close to Ollama's cold load+first-token
(2.85 s vs 2.62 s, 109% of Ollama), though warm first-token latency remains ~4× Ollama
(75.8 ms vs 17.5 ms) because each ENR request still pays FFI/CUDA kernel-launch and
device-synchronization overhead even for a 36-token prompt.

---

## 3. TTFT / Prompt Processing (Test B)

| Prompt target | Ollama prompt tokens | ENR prompt tokens | Ollama TTFT median | ENR TTFT median | ENR/Ollama TTFT | Ollama client prompt tok/s | ENR client prompt tok/s | Ollama server prompt tok/s | ENR server prompt tok/s |
|---|---|---|---|---|---|---|---|---|---|
| 32 | 47 | 57 | 0.0176 s | **0.0995 s** | 5.65× | 2,668 | 576 | 6,993 | 621 |
| 128 | 143 | 153 | 0.0307 s | **0.2329 s** | 7.59× | 4,661 | 657 | 11,852 | 681 |
| 512 | 527 | 537 | 0.0922 s | **0.8186 s** | 8.87× | 5,713 | 656 | 16,709 | 668 |
| 2048 | 2063 | 2073 | 0.3200 s | **3.5649 s** | 11.14× | 6,446 | 582 | 19,200 | 589 |

*(Server-side prompt tok/s is now reported by ENR after remediation; previously n/a.)*

- **Improvement vs v1:** TTFT reduced from 0.297/1.194/5.385/32.793 s to
  0.100/0.233/0.819/3.565 s — **3.0× / 5.1× / 6.6× / 9.2× faster**, respectively.
- **Reverse order** at 128 tokens confirmed: ENR 0.2354 s vs Ollama 0.0303 s.
- **Remaining gap:** ENR prompt processing is ~9–11% of Ollama's server prompt throughput
  at long prompts (589 vs 19,200 tok/s); TTFT is 5.7–11.1× Ollama. The acceptance target
  (`TTFT ≤ 110% of Ollama`, prompt processing `≥ 90%`) is **NOT MET**.
- **Why:** ENR's batched prefill uses FP32 CUDA-core tiled GEMV/GEMM-style kernels. Ollama
  uses llama.cpp's optimized quantized kernels/flash-attention path, which utilize hardware
  tensor/MMA paths. Closing this gap requires tensor-core Q4_K/Q6_K GEMM, larger
  shared-memory/register tiling and a fused/persistent kernel schedule.

---

## 4. Generation (Test C)

| Target tokens | Ollama gen tok/s median | ENR v2 gen tok/s median | ENR % of Ollama | Ollama ITL median | ENR ITL median | Ollama total median | ENR total median |
|---|---|---|---|---|---|---|---|
| 32 | 278.10 | **165.98** | **59.7%** | 3.63 ms | 6.12 ms | 0.138 s | 0.291 s |
| 128 | 276.98 | **166.53** | **60.1%** | 3.56 ms | 5.94 ms | 0.486 s | 0.867 s |
| 512 | 275.08 | **149.84** | **54.5%** | 3.58 ms | 6.49 ms | 1.915 s | 3.517 s |
| 1024 | 271.85 | **136.15** | **50.1%** | 3.61 ms | 7.22 ms | 3.870 s | 5.494 s* |

\* Prompt prefixes in this harness include a per-repetition identifier
(`Benchmark run <size>-<rep>.`), which occasionally causes the model to answer
conversationally and emit EOS. At 1024 tokens, 3 of 5 ENR repetitions stopped at EOS
(finish_reason `stop`; generated counts 203, 734 and 161 tokens) while Ollama generated
1024 in all 5; ENR throughput is computed over actual generated tokens. The same effect
occurred once for Ollama at 512 tokens (rep 3 stopped at 61 tokens) while all 5 ENR 512
runs reached the full 512. Counts at 32 and 128 were exact in both engines. These are
model-stop events, not runtime truncation or crash (all requests finished `done=true` with
no errors).

- **Improvement vs v1:** ENR 32/128/512/1024 median throughput rose from
  103.9/105.1/99.3/90.2 tok/s to 166.0/166.5/149.8/136.2 tok/s (**1.5–1.6×**); ENR/Ollama
  ratio improved from 33–38% to 50–60%.
- Reverse order confirmed: ENR 166.7/168.6 tok/s at 128 and 145.0/147.6 at 512 vs Ollama
  266.4/266.0 and 273.5/276.1 tok/s.
- **Remaining gap:** generation throughput is still 50–60% of Ollama; acceptance target
  `≥ 90%` is **NOT MET**. ITL is ~1.7× Ollama (5.9–7.2 ms vs 3.6 ms) because the decode
  loop still launches ~9 kernels per layer on the default stream and uses FP32 CUDA-core
  GEMV rather than a fused/tensor-core path.

---

## 5. Long Context Prompt Processing (Test D: 1K / 4K / 8K required repeat)

| Target prompt tokens | Ollama prompt tokens | ENR prompt tokens | Ollama TTFT | ENR TTFT | Ratio | ENR prompt tok/s |
|---|---|---|---|---|---|---|
| 1024 | 1054 | 1064 | 0.0907 s | **1.686 s** | 18.6× | 631 |
| 4096 | 4126 | 4136 | 0.3365 s | **8.302 s** | 24.7× | 498 |
| 8192 | 8223 | 8233 | 0.6900 s | **21.273 s** | 30.8× | 387 |

- **Improvement vs v1:** ENR long-context TTFT 12.86/94.52/296.98 s → **1.686/8.302/21.273 s**
  (**7.6× / 11.4× / 14.0× faster**). All three completed cleanly on `ENR_NATIVE`; no
  CUDA OOM or timeout.
- **Remaining gap:** still 19–31× slower than Ollama; prompt throughput 387–631 tok/s vs
  Ollama ~11,600–12,260 tok/s client (13,155–14,576 server). The previous 8K OOM/timeout
  blocker is resolved, but performance targets remain unmet.
- 16K/32K re-measurement was outside the Phase K required repeat scope (1K/4K/8K); the
  tokenizer and batched prefill are no longer quadratic in the old tokenizer path, but
  full 16K/32K validation remains recommended future work.

---

## 6. GPU Telemetry, Memory and Lifecycle (Tests E/F)

1 s telemetry during the v2 benchmark (new fixed build; no model reload between cycles
except explicit load/unload phases):

| Phase | Engine | Samples | GPU util mean / max | VRAM mean / max (MiB) | Power max (W) | Temp max (°C) | ENR RSS max (MB) | Ollama RSS max (MB) |
|---|---|---|---|---|---|---|---|---|
| TTFT | ENR | 25 | 88.4 / 100% | 2753 / **3130** | 299.8 | 68 | 7922.6 | 145.8 |
| TTFT | Ollama | 5 | 15.4 / 56% | 2003 / 3000 | 154.3 | 47 | — | 1656.6 |
| Generation | ENR | 48 | 80.6 / 95% | 2492 / **2842** | 269.5 | 66 | 9344.7 | 45.8 |
| Generation | Ollama | 27 | 85.8 / 89% | 2996 / 2996 | 252.7 | 62 | — | 1786.2 |
| Long context | ENR | 34 | 86.1 / 100% | 3530 / **4408** | 299.1 | 70 | 9347.3 | 195.3 |
| Long context | Ollama | 13 | 7.8 / 99% | 1397 / 3864 | 133.1 | 63 | — | 2357.5 |
| Concurrency | ENR | 16 | 64.8 / 97% | 2380 / **3024** | 284.6 | 70 | 5321.6 | 44.3 |
| Concurrency | Ollama | 9 | 60.4 / 87% | 2489 / 2766 | 239.4 | 60 | — | 1060.1 |
| Loading ENR | ENR | 8 | 13.8 / 91% | 645 / 1686 | 89.8 | 46 | 7674.1 | 41.7 |
| Loading Ollama | Ollama | 8 | 2.0 / 8% | 1259 / 2766 | 90.1 | 38 | — | 2355.0 |

- **GPU execution confirmed:** ENR GPU utilization 88–100% with power up to ~300 W and
  `backend=ENR_NATIVE` on every request.
- **VRAM leak eliminated:** v1 TTFT stage peaked 8349–8967 MiB and stability reached
  15,815 MiB before `cuMemAlloc` OOM. v2 peaks are 3130 MiB (TTFT), 2842 MiB (generation),
  4408 MiB (8K long context), 3024 MiB (concurrency) — bounded by model + active KV/prefill
  buffers, with no monotonic growth. `GpuPrefillAndLifecycleTest` confirmed 8 repeated
  sessions return `allocatedVramBytes()` to the exact warmed baseline and
  `sessionDeviceBytes()==0`.
- **Host/JVM memory and unload reclamation:** during the long v2 benchmark process the
  JVM heap grew because models were reloaded repeatedly (telemetry range 0.63–7.80 GB
  heap, RSS max 9.46 GB) and the v2 build did not yet release host caches on unload.
  The final build adds `ModelWeights.clearCache()`, `LoadedModel.releaseHostCaches()`
  (`TensorStore.releaseCaches()`) and a best-effort GC request in
  `ModelInstance.closeNow`. In a final-build four-cycle load→warm→unload check:
  GPU process allocation was 2,270 MiB (total GPU used 12,556→14,831 MiB) and returned to
  12,556 MiB with no process allocation after every unload; JVM used heap fell from
  2,419–2,497 MB loaded to 409–472 MB after unload (3 s settle); loaded RSS was
  2,861–4,075 MB and unloaded RSS 2,418–3,416 MB because G1 retains committed heap pages
  (`jcmd`: committed 2.85 GB, used 0.51 GB) — retained JVM capacity, not unreachable model
  objects, with no growth trend across cycles. Loading+warmup took 2.5–2.9 s and unload
  0.32–0.36 s, with warm requests `ENR_NATIVE`. Raw:
  `M_memory_lifecycle_final` / `M_memory_lifecycle_extra_cycles`.
- **GPU allocation safety:** allocation failure rollback in `grow()`, explicit free of
  prefill temp buffers in `finally`, deterministic session release, and deferred close on
  active generation all verified by real-model tests.

---

## 7. Concurrency 1 / 2 / 4 / 8 (Test G)

| Level | Engine | Wall median | Aggregate tok/s median | TTFT median | Failed per rep |
|---|---|---|---|---|---|
| 1 | Ollama | 0.252 s | 253.5 | 0.024 s | [0, 0] |
| 1 | ENR | 0.478 s | **134.3** | 0.100 s | [0, 0] |
| 2 | Ollama | 0.508 s | 252.0 | 0.150 s | [0, 0] |
| 2 | ENR | 0.890 s | **143.9** | 0.155 s | [0, 0] |
| 4 | Ollama | 0.993 s | 257.8 | 0.402 s | [0, 0] |
| 4 | ENR | 1.873 s | **137.0** | 0.245 s | [0, 0] |
| 8 | Ollama | 1.915 s | 259.0 | 0.874 s | [0, 0] |
| 8 | ENR | 3.615 s | **137.3** | 0.430 s | [0, 0] |

- Zero protocol failures for both engines at all levels (no uncontrolled failures).
- ENR aggregate throughput improved ~1.8–2.0× vs v1 (69–75 → 134–144 tok/s) and TTFT is
  much lower (e.g., level 8 0.43 s vs 2.35 s), but aggregate throughput is still ~53% of
  Ollama and stops scaling after level ~2 because `gpuLock` serializes device work per
  model. ENR is not claiming true parallel GPU execution.
- ENR level 8 wall time 3.615 s vs Ollama 1.915 s; no memory leak/failure.

---

## 8. Quality (Test I — 8 objective prompts)

| Prompt | Ollama | ENR | Notes |
|---|---|---|---|
| general | PASS | PASS | `Paris` / `Paris` |
| logic | PASS | PASS | `No.` / `No.` |
| math | PASS | PASS | `391` / `391` |
| java | PASS | PASS | compiled with `javac`, no `StringBuilder.reverse()` |
| debug | PASS | PASS | compiled, loop fixed |
| json | PASS | PASS | exact object fields/values |
| longcontext | PASS (`COBALT-2749`) | **FAIL (`COBALT-27`)** | ENR generated 6 tokens, stopped; missing final `49` |
| instruction | PASS | PASS | exact 3-item `- ` list |

Ollama 8/8, ENR 7/8. The long-context extraction prompt remains a quality difference under
the metadata-faithful Llama-3 template (the model's response terminates after `COBALT-27`);
it is not a harness truncation (finish_reason=`stop`, eval_tokens=6). Reproduced
deterministically twice: the five content tokens are `CO`,`B`,`ALT`,`-`,`27` followed by
EOS, while the tokenizer encodes `COBALT-2749` as `[CO,B,ALT,-,27,49]`; the model selected
EOS after `27` under the faithful GGUF prompt template. Other objective prompts matched
Ollama's answers. Quality parity is therefore still **not met** (7/8 vs 8/8).

---

## 9. API / Streaming

| Metric | Ollama | ENR |
|---|---|---|
| `/api/version` median / p95 | 0.357 / 1.152 ms | 0.437 / 1.133 ms |
| Unknown-model status / latency | 404 / 1.8 ms | 404 / 633 ms |
| Non-stream `/api/chat` OK / latency | 200 / 15.8 ms | 200 / 90.8 ms (`backend=ENR_NATIVE`) |
| `/api/generate` OK / latency | 200 / 14.0 ms | 200 / 85.4 ms |
| Cancellation recovery | true (first chunk 11.4 ms) | true (first chunk 96.1 ms) |
| Native timing fields | `prompt_eval_count`, `eval_count`, durations | now also `prompt_eval_duration`, `eval_duration`, `tokenization_duration`, `ttft_duration`, plus manager/API timing breakdown |

Streaming NDJSON, cancellation, error codes and `/api/generate` remain API-compatible;
timing fields are additive.

---

## 10. Stability (Test H)

**PASS — 30-minute continuous run completed with no CUDA OOM and no errors.**

- **Run:** v2 execution build, `llama3.2:3b`, `ENR_NATIVE`/`fused_cuda`,
  `max_tokens=256`, `num_ctx=2048`, continuous streaming `/api/chat` loop until the
  1800 s target.
- **Result:** 1,805.95 s wall, **1,105 requests, 0 errors**, 282,880 generated tokens
  (every request generated 256 tokens), ~156.6 output tok/s including prefill/TTFT.
- **Recovery:** after the run the model was unloaded and reloaded successfully
  (reload 3.362 s; post-reload request generated 4 tokens `OK. Is there`, `done=true`,
  `ENR_NATIVE`, no error).
- **Telemetry:** 1,638 1 s samples. A separate external Ollama `llama-server` worker
  loaded a 12.2 GiB model during the final ~104 s of the run (104 samples; max total GPU
  used 14,943 MiB, external Ollama RSS max 20,371 MB). Those samples are excluded from
  ENR attribution; all 1,105 ENR requests still completed with zero errors.
  Isolated ENR samples (1,534): steady-state VRAM 2,560–2,674 MiB across 1,533 samples
  after startup (mean 2,629.8 MiB; one warm-up sample 2,845 MiB, one startup sample
  5,271 MiB), with no upward trend over 30 minutes; mean GPU utilization 89.9% (max 99%),
  power max 279.3 W, temp max 73 °C; ENR RSS rose 6,954→7,670 MB and plateaued at
  7,669–7,670 MB in the final 5 minutes; JVM heap observed 2,383–5,853 MB.
- **Ollama baseline:** the original 1,800 s run (1,903 requests, 0 errors) in
  `ENR_OLLAMA_BENCHMARK_REPORT.md` is unchanged by this task.
- **Raw evidence:** `ENR_PERFORMANCE_VALIDATION_RESULTS.json` (`H_stability_v2`,
  `H_stability_v2_telemetry`, including `telemetry_summary_isolated` and
  `external_interference`).

---

## 11. Acceptance Matrix

| Criterion | Required | Measured v2 | Verdict |
|---|---|---|---|
| Generation throughput | ≥ 90% of Ollama | 50.1–60.1% of Ollama (32–1024 tokens) | **FAIL** |
| TTFT | ≤ 110% of Ollama | 5.65×–11.14× Ollama (32–2048 tokens) | **FAIL** |
| Prompt processing | ≥ 90% of Ollama | ENR 582–657 client tok/s vs Ollama 2,668–6,446 at 32–2048; long-context 387–631 vs ~11,600–12,260 | **FAIL** |
| No unexplained memory overhead / no known per-request GPU leak | Stable VRAM; deterministic cleanup | VRAM bounded 2.8–4.4 GiB in v2; GPU allocation returns to exact baseline after 8 sessions and after 4 live unload cycles (12,556→14,831→12,556 MiB); final-build heap 2.42–2.50 GB loaded → 0.41–0.47 GB after unload, RSS retains JVM committed heap with no growth trend | **PASS (GPU lifecycle; host JVM retention explained)** |
| Safe cancellation/unloading / no stale CUDA pointers | No corruption; reload works | `GpuUnloadDuringInferenceTest` PASS; closed guard + deferred close | **PASS (tested case)** |
| Correct prefill/decode separation | Batched prefill + decode | Batched prefill kernels verified 2e-8 attention, 9.5e-6 logits; decode vs sequential equivalence | **PASS (correctness/method)** |
| No quadratic tokenizer | Linear/log-linear scaling | Priority-queue BPE; synthetic scaling and real tokenizer timings | **PASS** |
| Stable concurrent operation | No uncontrolled failures | 0 failures 1/2/4/8; throughput limited/serialized | **PARTIAL** |
| Correct architecture adapters / no silent fallback | Adapter-driven; explicit errors | Registry + ExecutorKind; unknown/legacy rejected explicitly; MIMO=qwen35 verified (10/10 oracle); DeepSeek synthetic pass; Qwen4 real load/delta/full-forward PASS (generation not run) | **PARTIAL** |
| Quality equivalent or better | 8/8 equivalent | Ollama 8/8, ENR 7/8 (long-context fail) | **FAIL** |
| 30-minute stability without CUDA OOM | Full 30 min, no OOM | 1,805.95 s, 1,105 requests, 0 errors, 282,880 tokens; recovery reload OK; isolated VRAM steady 2.56–2.67 GiB; no OOM | **PASS** |
| Full Maven test suite | 0 failures/errors | 419 tests run, 372 passed, 47 skipped (gated), 0 failures, 0 errors | **PASS** |

---

## 12. Conclusion

The remediation resolves the global tokenizer, prefill, memory-leak, lifecycle and
observability defects identified in `ENR_OLLAMA_BENCHMARK_REPORT.md`, with measured
improvements of ~3–14× on prompt/TTFT operations, ~1.5–1.6× on decode throughput, bounded
VRAM, zero concurrency failures, and verified architecture adapter correctness for the
tested models. However, measured performance remains below the original 90%/110%
acceptance targets and quality parity remains 7/8; ENR is **not yet a drop-in performance
replacement for Ollama** on RTX 5070 Ti for llama3.2:3b. Architecture compatibility is
broadened and explicitly documented, but MIMO GPU hybrid ops, DeepSeek MLA GPU execution,
Qwen4 end-to-end generation validation and legacy DeepSeek `attn_kv_b` remain open tasks.
