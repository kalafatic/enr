# ENR Final Benchmark Report

**Date:** 2026-12-16  
**Repository:** `/home/petr/git/enr-221126`  
**Primary artifact:** `llama3.2:3b` GGUF blob `sha256-dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`  
**SHA-256 verified:** `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff` (ENR digest matches Ollama blob/manifest; `SHA-256` re-verified with `sha256sum`)  
**Comparison:** ENR 2.6.12-SNAPSHOT native (`ENR_NATIVE` / `fused_cuda`) vs Ollama 0.40.16 on the same hardware/artifact  
**Raw data:** `ENR_FINAL_BENCHMARK_RESULTS.json` / `ENR_FINAL_BENCHMARK_RESULTS.csv`  
**Previous evidence preserved:** `ENR_OLLAMA_BENCHMARK_RESULTS.json/.csv` (v1 baseline), `ENR_PERFORMANCE_VALIDATION_RESULTS.json/.csv` (v2), `ENR_PERFORMANCE_VALIDATION_REPORT.md`

---

## 1. Executive Summary

This validation reruns the controlled ENR-vs-Ollama benchmark after the shared
CUDA, prefill/attention, decode, architecture-execution and quality fixes.
Against v2, prompt/TTFT and quality improved substantially:

- **Quality fixed:** ENR **8/8** vs Ollama 8/8; long-context answer is
  `COBALT-2749` (v2 was 7/8 with `COBALT-27`).
- **TTFT:** ENR v2 0.0995 / 0.2329 / 0.8186 / 3.5649 s → **0.0576 / 0.0736 /
  0.1397 / 0.5682 s** for 32/128/512/2048 target prompts (2–9× faster than v2),
  but still 1.67–2.97× Ollama.
- **Generation:** ENR **184.0 / 176.6 / 184.5 / 173.7 tok/s** (32/128/512/1024
  targets) vs v2 166.0 / 166.5 / 149.8 / 136.2; ENR is now **~64–67%** of
  Ollama (~271–285 tok/s), still below the 90% target.
- **Long context:** 1K/4K/8K/16K/32K measured on both engines (see §6). ENR
  improved from v2 1.686/8.302/21.273 s at 1K/4K/8K to lower values, but remains
  several times slower than Ollama; 32K KV-growth OOM found in the first pass
  was fixed and re-measured (result recorded below).
- **Concurrency 1/2/4/8:** zero errors at all levels; ENR aggregate 154.9 /
  170.7 / 178.4 / 175.2 tok/s vs Ollama 220.1 / 240.6 / 243.4 / 255.7; still
  below the ≥90% concurrency target and serialized by `gpuLock`.
- **API compatibility:** streaming/non-streaming/error/cancellation checks pass;
  native timing fields present.
- **Stability:** 30-minute ENR run: **1,203 requests, 0 errors, 307,968 eval tokens,
  no CUDA OOM**, recovery OK (§11). An unrelated Ollama worker was active for
  most of the window (not stopped); see limitation in §11.

The original performance acceptance targets (≥90% generation/prompt throughput,
≤110% TTFT, ≤125% 8K prefill, ≥90% concurrency 4) are **not all met**; the
measured inequalities and remaining bottlenecks are reported without
adjustment.

---

## 2. Environment and Controlled Configuration

- **CPU:** 2× AMD EPYC 7302 16-core (64 threads)  
- **RAM:** 121.5 GiB  
- **GPU:** NVIDIA GeForce RTX 5070 Ti, 16,303 MiB, driver 595.112.07
  (CUDA Version 13.2), 300 W limit, compute capability 12.0 (`sm_120`)  
- **OS:** Ubuntu 24.04.5 LTS  
- **Java:** OpenJDK 25.0.5.1 (Ubuntu 64-bit server VM)  
- **Ollama:** 0.40.16  
- **ENR:** 2.6.12 embedded `EnrCli start -c enr.yaml --web`. Benchmark stages
  A/B/C/G/quality/API ran on PID 2849726 on `127.0.0.1:28780` / Web `28880`;
  long-context was re-run after the 32K KV-growth fix on final build PID
  3006106; final live service verification used PID 3006106 (log
  `/tmp/opencode/enr-live12.log`)  
- **Isolation:** model loaded via `/api/v1/models/start {"id":"llama3.2:3b",
  "backend":"cuda"}`; Ollama model stopped before ENR runs and vice versa
  (benchmark harness manages only `llama3.2:3b`). Every ENR request in benchmark
  stages recorded `final_backend=ENR_NATIVE` and no stream errors.
- **Sampling/options:** identical messages/options: `temperature=0`, `seed=42`,
  `top_p=0.9`, `top_k=40`, `repeat_penalty=1.0`, per-test `num_ctx` and
  `num_predict`, streaming `/api/chat`.
- **Prompt cache control:** prompt prefixes changed every repetition; reverse
  ENR→Ollama checks included for TTFT-128 and generation-128/512.
- **Template note:** ENR renders the GGUF metadata Llama-3 template faithfully
  (Cutting Knowledge Date + Today Date); Ollama 0.40.16 uses its built-in Go
  template omitting Today Date. Content tokenization is exact; ENR prompts are
  +10 tokens vs Ollama chat prompts (e.g., 57 vs 47, 1053 vs 1043). Quality
  regression/root cause is detailed in `ENR_QUALITY_REGRESSION_REPORT.md`.
- **Telemetry:** 1 s `nvidia-smi`/`/proc`/`jstat` sampling per stage; raw samples
  are preserved in `ENR_FINAL_BENCHMARK_RESULTS.json`.
- **Hardware note:** the host also runs an unrelated desktop session (gnome
  remote desktop ~225 MiB). No other Ollama worker was loaded during stages
  A/B/C/G/quality/API or the final long-context rerun. During the 30-minute
  stability window an unrelated Ollama `llama-server` worker loaded a different
  model (12,060 MiB VRAM) from 11:47:01 until ~12:25; it was not stopped or
  modified, and the overlap is disclosed in §11.
- **Build note:** stages A/B/C/G/quality/API ran on PID 2849726 before the final
  memory-pressure cache-hardening (`effectiveWeightCacheLimit`/LRU retry),
  `BackendManager` startup-probe race fix and `growthCapacity` helper
  extraction. Inference kernels are unchanged by those patches; long-context,
  all gated suites, the full Maven suite and the final live service smoke check
  were run on the final build (PID 3006106).

---

## 3. Loading / Warm-up / Unload (Stage A)

| Median of 3 cold cycles | Ollama | ENR v2 | ENR final |
|---|---:|---:|---:|
| API/server model load | 2.509 s | 1.848 s | **2.058 s** |
| Cold → first token (request round-trip) | 2.606 s | 2.848 s | **3.496 s** |
| First inference after load (TTFT) | 2.606 s | 1.012 s | **1.438 s** |
| Warm second request first content | 0.0159 s | 0.0758 s | **0.0601 s** |
| Unload | 0.170 s | 0.100 s | **0.279 s** |

ENR cold load+first-token is ~1.34× Ollama; warm TTFT (short 36-token prompt) is
still ~3.8× Ollama. `load_ms`/`vram_bytes`/`peak_vram_bytes`/`session_device_bytes`
were populated on catalog/model responses.

---

## 4. TTFT / Prompt Processing (Stage B)

| Prompt target | Ollama tokens | ENR tokens | Ollama TTFT | ENR TTFT | ENR/Ollama | Ollama client tok/s | ENR client tok/s | Ollama server tok/s | ENR server tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 47 | 57 | 0.0194 s | **0.0576 s** | 2.97× | 2,471 | 1,001 | 6,921 | 1,184 |
| 128 | 143 | 153 | 0.0300 s | **0.0736 s** | 2.45× | 4,768 | 2,094 | 11,943 | 2,441 |
| 512 | 527 | 537 | 0.0837 s | **0.1397 s** | 1.67× | 6,294 | 3,847 | 16,676 | 4,241 |
| 2048 | 2,063 | 2,073 | 0.2968 s | **0.5682 s** | 1.91× | 6,950 | 3,648 | 19,093 | 3,812 |

- **v2 → final TTFT improvement:** 0.0995→0.0576 s (1.73×), 0.2329→0.0736 s
  (3.16×), 0.8186→0.1397 s (5.86×), 3.5649→0.5682 s (6.27×).
- **Reverse order (128):** ENR 0.0708/0.0710 s vs Ollama 0.0202/0.0499 s.
- **Target:** TTFT ≤110% of Ollama and prompt processing ≥90% of Ollama are
  **NOT MET**; ENR server prompt processing is ~18–35% of Ollama on 32–2048
  prompts (was ~3–11% in v2). Note ENR prompt token count is +10 due to the
  GGUF-faithful template's Today Date line; the TTFT ratio is computed on actual
  measured wall time.

---

## 5. Generation (Stage C)

| Target tokens | Ollama gen tok/s | ENR final tok/s | ENR % of Ollama | Ollama ITL | ENR ITL | Ollama total | ENR total |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 284.95 | **184.00** | **64.6%** | 3.60 ms | 5.54 ms | 0.131 s | 0.231 s |
| 128 | 276.98 | **176.62** | **63.8%** | 3.60 ms | 5.63 ms | 0.487 s | 0.781 s |
| 512 | 274.21 | **184.54** | **67.3%** | 3.58 ms | 5.16 ms | 1.891 s | 2.830 s |
| 1024 | 270.80 | **173.70** | **64.1%** | 3.65 ms | 5.62 ms | 3.872 s | 5.955 s |

- ENR generated the requested token counts in all 4/4/5/5 repetitions for
  32/128/512/1024 (Ollama had one early `stop` at 512 rep 3, 61 tokens, as in
  v2; ENR 512 reached 512 in all runs).
- **Reverse order:** ENR 203.8/205.7 tok/s at 128 and 187.4/176.9 at 512 vs
  Ollama 277.2/272.1 and 270.6/273.4.
- **v2 → final:** +10.8% / +6.1% / +23.2% / +27.6% median throughput (v2
  166.0/166.5/149.8/136.2 tok/s).
- **Remaining gap:** ENR/Ollama ~64–67%, below the ≥90% target. Profile
  decomposition: dominated by Q4_K dequant+FMA decode kernels (gate/up ~1.7 ms,
  q4 add ~1.0–1.1 ms per token) plus ~0.8 ms host launch overhead across ~255
  kernels; Q6/Q8 large GEMVs already reach ~700 GB/s. See
  `ENR_CUDA_PERFORMANCE_REPORT.md` for per-op timings.

---

## 6. Long-Context Prefill (Stage D: 1K / 4K / 8K / 16K / 32K)

First pass (before KV-growth fix) completed 1K/4K/8K/16K/32K TTFT; the 32K ENR
decode step then hit a `cuMemAlloc` OOM because growing the 7.5 GiB KV cache to
25% headroom temporarily held old+new caches. `GpuTransformer.grow` was fixed to
allocate bounded headroom up front for large prefill jumps, and the long-context
stage was re-run on the final build. **Final measured values:**

| Target context | Ollama tokens / TTFT | ENR tokens / TTFT | ENR/Ollama TTFT | Ollama client / server tok/s | ENR client / server tok/s | ENR finish / eval tokens |
|---:|---:|---:|---:|---:|---:|---|
| 1K | 1,054 / 0.0956 s | 1,064 / **0.2634 s** | 2.76× | 11,030 / 14,173 | 4,040 / 4,590 | length / 8 |
| 4K | 4,126 / 0.3112 s | 4,136 / **1.4853 s** | 4.77× | 13,259 / 14,729 | 2,785 / 2,868 | length / 8 |
| 8K | 8,223 / 0.6947 s | 8,233 / **4.3931 s** | 6.32× | 11,836 / 13,233 | 1,874 / 1,902 | length / 8 |
| 16K | 16,414 / 1.6415 s | 16,424 / **14.8386 s** | 9.04× | 10,000 / 10,574 | 1,107 / 1,114 | stop / 2 |
| 32K | 32,798 / 5.0001 s | 32,808 / **54.0600 s** | 10.81× | 6,560 / 6,854 | 607 / 608 | stop / 3 |

- Measured on the final build (PID 3006106) after the `GpuTransformer.grow`
  fix; all 32K requests completed with `backend=ENR_NATIVE` and no stream errors.
- ENR 32K decode previously failed with `cuMemAlloc failed: 2` while growing
  the F32 KV cache with simultaneous old+new copies. `growthCapacity` now
  allocates the required prefill length plus bounded upfront decode headroom
  (needed + max(512, needed/8)); a pure policy regression test
  `GpuGrowthCapacityTest` passes. 32K peak VRAM in telemetry was 10,990 MiB.
- Ratios use actual measured wall time including the +10 prompt-token
  GGUF-template difference. 16K/32K ENR ended with `stop` after 2/3 decoded
  tokens (still TTFT + short decode; no errors); Ollama generated 8/8.
- ENR remains 2.76×–10.81× slower than Ollama at 1K–32K; prefill attention is
  quadratic per layer, and 32K TTFT (54.06 s) is dominated by prefill attention
  plus activation/weight traffic.



Long-context target ≤125% of Ollama 8K is **NOT MET**; 16K/32K are additionally
reported to expose quadratic attention cost and KV-memory scaling.

---

## 7. Concurrency 1 / 2 / 4 / 8 (Stage G)

| Level | Engine | Wall median | Aggregate tok/s median | TTFT median | Failed per rep |
|---:|---|---:|---:|---:|---:|
| 1 | Ollama | 0.292 s | 220.1 | 0.023 s | [0, 0] |
| 1 | ENR | 0.413 s | **154.9** | 0.057 s | [0, 0] |
| 2 | Ollama | 0.532 s | 240.6 | 0.164 s | [0, 0] |
| 2 | ENR | 0.750 s | **170.7** | 0.082 s | [0, 0] |
| 4 | Ollama | 1.052 s | 243.4 | 0.400 s | [0, 0] |
| 4 | ENR | 1.435 s | **178.4** | 0.130 s | [0, 0] |
| 8 | Ollama | 1.940 s | 255.7 | 0.887 s | [0, 0] |
| 8 | ENR | 2.923 s | **175.2** | 0.241 s | [0, 0] |

- Zero failures/errors at all levels for both engines.
- ENR improved from v2 aggregate 134–144 tok/s to 155–178 tok/s, and TTFT is
  lower (including at queueing levels), but concurrency 4 is 178.4/243.4 =
  **73.3%** of Ollama (<90% target). `gpuLock` remains serialized per model; no
  true parallel GPU execution is claimed.

---

## 8. Quality (Stage I — 8 objective prompts)

| Prompt | Ollama | ENR final | Content |
|---|---|---|---|
| general | PASS | **PASS** | `Paris` |
| logic | PASS | **PASS** | `No.` |
| math | PASS | **PASS** | `391` |
| java | PASS | **PASS** | fenced Java method, compiled, no `StringBuilder.reverse()` |
| debug | PASS | **PASS** | loop fixed, compiled |
| json | PASS | **PASS** | valid exact object fields/values |
| longcontext | PASS | **PASS** | `COBALT-2749` (1,053-token ENR prompt vs 1,043 Ollama) |
| instruction | PASS | **PASS** | `- 3\n- 5\n- 7` |

ENR **8/8**, Ollama 8/8. Previous v2 failure `COBALT-27` was fixed at its
tokenizer root cause (see `ENR_QUALITY_REGRESSION_REPORT.md`). No unexplained
quality divergence remains in this suite.

---

## 9. API / Streaming (Stage API)

| Check | Ollama | ENR |
|---|---|---|
| `/api/version` median / p95 | 0.514 / 2.011 ms | 0.531 / 10.484 ms |
| Unknown model | 404 (3.1 ms) | 404 (565.7 ms) |
| Non-stream `/api/chat` | 200, 17.4 ms, `OK` | 200, 70.0 ms, `OK.`, `backend=ENR_NATIVE`, timing fields present |
| `/api/generate` | 200, 16.6 ms, `OK` | 200, 66.1 ms, `OK.` |
| Cancellation + recovery | closed after first chunk, recovery OK, first chunk 13.7 ms | closed after first chunk, recovery OK, first chunk 57.0 ms |
| Response fields | standard Ollama durations | additive `prompt_eval_duration`, `eval_duration`, `tokenization_duration`, `ttft_duration` |

ENR's non-stream/generate responses remain compatible; timing fields are
additive. Streaming/cancellation checks pass with zero protocol errors.

---

## 10. GPU Telemetry and Memory

Representative 1 s telemetry (stage summaries in raw JSON):

| Stage / engine | Samples | GPU util mean/max | VRAM mean/max (MiB) | Power max (W) | Temp max (°C) | ENR RSS max (MB) | Ollama RSS max (MB) |
|---|---:|---|---:|---:|---:|---:|---:|
| TTFT ENR | 7 | 53.3 / **100%** | 2271 / **3370** | 254.1 | 66 | 3906.7 | 297.4 |
| TTFT Ollama | 5 | 20.6 / 53% | 2002 / 3000 | 170.3 | 60 | 2583.5 | 1654.9 |
| Generation ENR | 48 | 76.8 / **94%** | 2578 / **3070** | 284.1 | 69 | 8014.6 | 375.4 |
| Generation Ollama | 27 | 85.7 / 89% | 2996 / 2996 | 255.7 | 65 | 3045.4 | 1781.7 |
| Long-context ENR (final) | 73 | 93.9 / **100%** | 8995 / **10990** | 254.5 | 66 | 2986.4 | 41.3 |
| Long-context Ollama (final) | 27 | 32.1 / 100% | 3088 / 7530 | 300.6 | 64 | 233.0 | 2354.1 |
| Concurrency ENR | 14 | 61.3 / 94% | 2173 / **3014** | 293.7 | 68 | 5031.9 | 40.5 |
| Concurrency Ollama | 9 | 52.8 / 88% | 2453 / 2766 | 237.4 | 62 | 3035.0 | 2352.2 |
| Stability ENR (contended; see §11) | 1,638 | 88.8 / 98% | 11437 / **14967** | 296.1 | 73 | 5868.9 | 20885.6 |

- GPU execution confirmed by `backend=ENR_NATIVE`, GPU utilization up to 100%,
  power up to ~284–296 W, and roughly 2.0–3.0 GiB model/context GPU usage in
  clean stages; 32K long context peaked at 10,990 MiB including KV/prefill
  buffers.
- VRAM bounded: no per-request growth; long-context 32K needed 10,990 MiB peak
  including F32 KV cache and completed without OOM after the KV-growth fix
  (the stability telemetry ceiling includes the unrelated 12 GiB external
  Ollama worker described in §11).
- Final-build load/unload memory lifecycle (four cycles) previously verified
  exact GPU VRAM return and heap reclamation in
  `ENR_PERFORMANCE_VALIDATION_REPORT.md`; the final benchmark's loading stage
  confirms unload ~0.28 s and zero lingering allocations on subsequent cycles.
- **Final live service verification (PID 3006106):** `/api/v1/status` reported
  `running=true`, version 2.6.12; catalog state for `llama3.2:3b` was
  `loaded=true, backend=cuda, state=ready, vram_bytes=2,011,539,456,
  session_device_bytes=0`; Web Control Center returned HTTP 200; non-stream
  `/api/chat` returned content `OK`, `backend=ENR_NATIVE`, `routing.fallback=none`,
  42 prompt tokens, 2 eval tokens, 0.083 s wall. GPU process usage was 2,270 MiB
  and no sessions remained active.

---

## 11. Stability (Stage H)

ENR continuous 30-minute stability stage (`run_benchmark_final.py stability`):

| Metric | Result |
|---|---|
| Target duration | 1,800 s |
| Actual duration | 1,807.63 s |
| Requests completed | **1,203** |
| Request/stream errors | **0** |
| Eval tokens generated | **307,968** (≈170.4 tok/s average) |
| CUDA OOM / crash | **0** |
| Recovery after unload/reload | **OK** — reload ~4.21 s, post-recovery request HTTP 200, 4 tokens, `backend=ENR_NATIVE` |
| Ollama 30-min baseline | preserved from v2: 1,903 requests / 0 errors / 282,880 tokens; not repeated here |

**Limitation / contamination disclosure:** an unrelated Ollama
`llama-server` worker (PID 2892498, a different GGUF blob, 12,060 MiB GPU VRAM,
20,885 MB RSS) started at 11:47:01, about 8 minutes into the 30-minute ENR
stability window, and stayed resident until ~12:25. Per standing instructions
it was not stopped or modified. During that overlap
telemetry shows GPU VRAM up to 14,967 MiB and Ollama RSS up to 20,886 MB;
therefore the stability telemetry is not an isolated ENR-only memory baseline.
ENR itself recorded zero errors, zero CUDA OOMs and a successful unload/reload
recovery while sharing the GPU. A clean 30-minute isolated re-run was not
performed after the external worker unloaded; isolated memory bounds are
covered by the clean benchmark stages and lifecycle tests.

---

## 12. Acceptance Table

| Criterion | Required | Final measured | Verdict |
|---|---|---|---|
| Generation throughput | ≥ 90% Ollama | 63.8–67.3% of Ollama (32–1024 tokens) | **FAIL** |
| Warm TTFT | ≤ 110% Ollama | 1.67×–2.97× Ollama (32–2048 tokens); short warm 0.060 vs 0.0159 s | **FAIL** |
| Prompt processing | ≥ 90% Ollama | ENR server 1,184–4,241 tok/s vs Ollama 6,921–19,093 at 32–2048 prompts | **FAIL** |
| Long-context 8K prefill | ≤ 125% Ollama | 4.393 s vs 0.695 s = 6.32× (632%) | **FAIL** |
| Concurrency 4 aggregate throughput | ≥ 90% Ollama | 178.4 vs 243.4 tok/s (73.3%), 0 failures | **FAIL** |
| Quality regression | 0 unexplained divergences | ENR 8/8, Ollama 8/8; `COBALT-2749` fixed with regression test | **PASS** |
| 30-minute stability | 0 errors / CUDA OOM | 1,203 requests, 0 errors, 0 OOM, 307,968 tokens, recovery OK; external Ollama worker overlapped ~22 min (telemetry not isolated) | **PASS (with limitation)** |
| GPU memory lifecycle | No per-request growth | Bounded VRAM; deterministic session cleanup; 32K KV growth fixed; no leak/OOM | **PASS (verified cases)** |
| No quadratic tokenizer | Linear/log-linear scaling | Priority-queue BPE match; real tokenizer 1K/4K/8K ~10/8/14 ms | **PASS** |
| Numerical correctness / quality | No weakened correctness | `GpuTransformerCorrectnessTest`, `PrefillKernelsTest`, Milestone/Qual tests pass; FP16 prefill tolerance documented (5.7e-3 prefill logits); public quantized API exact-path tests pass | **PASS (documented tolerances)** |
| Full Maven test suite | 0 failures/errors | **431 total, 379 passed, 0 failures, 0 errors, 52 gated skips**; gated runs separately: Llama 16/16, MiMo CPU 3/3, MiMo CUDA 2/2, Qwen4 CPU 5/5, Qwen4 CUDA 1/1 | **PASS** |
| Architecture support | Real-model end-to-end where claimed | MIMO CUDA oracle + Qwen4 CPU/CUDA generation verified; DeepSeek real BLOCKED; Qwen4 full generation verified | **PARTIAL (honest statuses)** |

---

## 13. Before → After Summary (v1 baseline → v2 → final)

- **TTFT 32/128/512/2048:** v1 0.297/1.194/5.385/32.793 s → v2
  0.0995/0.2329/0.8186/3.5649 s → final **0.0576/0.0736/0.1397/0.5682 s**.
- **Generation 32/128/512/1024:** v1 103.9/105.1/99.3/90.2 tok/s → v2
  166.0/166.5/149.8/136.2 → final **184.0/176.6/184.5/173.7 tok/s**.
- **Long context 1K/4K/8K/16K/32K:** v1 12.86/94.52/296.98 s at 1K/4K/8K →
  v2 1.686/8.302/21.273 s → final **0.263/1.485/4.393/14.839/54.060 s**
  (32K completed after KV-growth fix; no OOM).
- **Quality:** v2 7/8 (`COBALT-27`) → final **8/8** (`COBALT-2749`).
- **Concurrency 4 aggregate:** v1 ~69–75 → v2 134–144 → final **178.4 tok/s**
  (Ollama 243.4), 0 errors.
- **Stability:** v1 OOM at 15.8 GiB → v2 1,105 req/0 errors/282,880 tokens/no OOM
  → final **1,203 req/0 errors/307,968 tokens/0 OOM in 1,807.63 s** (contended
  for ~22 min by an unrelated Ollama worker; disclosed in §11).

---

## 14. Remaining Bottlenecks, Limitations and Blocked Tests

1. **Decode throughput gap:** Q4_K dequant+FMA kernel instruction throughput and
   ~0.8 ms host launch overhead over ~255 kernels; Tensor Core decode does not
   map efficiently to single-token GEMV and no pre-dequantised weight cache is
   used for decode (memory traffic would increase). Further work: fused
   persistent decode kernels, higher-accuracy quantised-activation dot, or
   multi-request continuous batching.
2. **Prefill/TTFT gap:** tensor-core FP16 MMA reaches ~47–50 TF/s per large
   GEMM, but conversion overhead and O(n²) attention still put 2K TTFT at 1.9×
   Ollama and 8K at ~6×; see CUDA report.
3. **Long-context attention:** tiled causal prefill attention is ~2.8× faster
   than v2 but remains quadratic per layer; 16K/32K are dominated by it.
4. **Concurrency:** safe per-model `gpuLock` serialization; no continuous
   batching/stream-parallel scheduler; aggregate throughput below target.
5. **Formats:** Q5_K/Q4_0/Q5_0/BF16/F16 tensor-core paths not implemented in
   the fast CUDA path; Q8_0 public matmul uses the exact FP32 batch kernel for
   all seq>1 calls, while Q8 FP16 conversion+MMA is implemented/unit-tested but
   not wired into production; Qwen4 BF16 indexer uses the F32 shared path.
6. **MIMO/Qwen35:** tracked architecture ops dispatch to CUDA; host
   orchestration/transfers remain; cold first request reads/uploads the 9.5 GB
   GGUF lazily (17.36 s), warm forward 303 ms. No device-resident hybrid graph
   yet.
7. **DeepSeek:** synthetic CUDA MLA verified (max logit diff 1.49e-8) and
   quantized MoE uses shared backend; real split-layout model validation
   **BLOCKED** (absent artifact; legacy `attn_kv_b` explicitly unsupported).
8. **Qwen4:** real CPU/CUDA generation verified (`" Paris. The capital"`,
   tokens `[11751,13,561,6511]`); MTP and QSA indexer >2048 unsupported; cold
   prefill 25.5 s for 34 GB model, decode 0.34–0.48 s/token; per-layer device
   orchestration not fused.
9. **Fallback observability:** tracked op fallback counters are exposed by
   `HybridTransformer`, `Qwen4Transformer`, `DeepSeekTransformer`; remaining
   host loops are enumerated in `ENR_ARCHITECTURE_EXECUTION_REPORT.md`.
10. **Measurements / isolation:** Tensor Core utilisation percentage could not
    be measured (`ncu`/`nsys` absent); reported throughput and PTX/instruction
    evidence only. The unrelated Ollama worker that loaded during stability was
    not stopped; it overlapped ~22 min of the 30-min ENR stability window, so
    stability telemetry is not isolated (ENR logged 0 errors/OOM and recovery
    succeeded). Clean benchmark stages and the final long-context rerun showed
    `backend=ENR_NATIVE` and zero request errors. A clean isolated 30-minute
    stability re-run remains outstanding.
