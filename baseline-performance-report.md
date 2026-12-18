# Baseline Performance Report — ENR Native MIMO/Qwen35 and Llama 3.2 3B (Phase 0)

**Date:** 2026-12-17 (baseline measured 06:43–10:17 UTC before any decode-path fix; service build = working tree at task start)  
**Repository:** `/home/petr/git/enr-221126`  
**Harness:** `/tmp/opencode/perf_matrix.py` (strict isolation: only one model/engine loaded at a time, Ollama unloaded around ENR runs)  
**Raw evidence:** `/tmp/opencode/perf_baseline.json`, `/tmp/opencode/perf_baseline.log`

## 1. Environment

- GPU: NVIDIA GeForce RTX 5070 Ti · driver 595.112.07 · CUDA Version: 13.2
- CPU: AMD EPYC 7302 16-Core Processor · RAM: 121 GB · host petr-rome2-epyc
- ENR version: 2.6.12 · Java: openjdk 25 · Ollama: {"version":"0.40.16"}
- GPU memory before first run: 285 MiB; after all runs: 285 MiB (clean unload both models)

## 2. Method and Statistics

- 3 repetitions per configuration; per-configuration statistics are median / mean / p95 / min / max / population stddev (`n=3`). The clean benchmark matrix later in the task used 5 repetitions for prefill/generation/concurrency; this Phase 0 baseline used 3 for every row.
- Decode throughput excludes prompt processing and is taken from the server-reported `decode_tokens_per_second` (ENR) / `eval_count/eval_duration` (Ollama); TTFT is server-reported prefill+load for Ollama and `ttft_ms` for ENR.
- MIMO (`MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0`, qwen35, Q8_0) and Llama (`llama3.2:3b`, llama, Q4_K_M) use byte-identical artifacts across engines (verified by SHA-256; see the independent benchmark report).
- Ollama prefill numbers in this Phase 0 harness reuse the same prompt across the 3 repetitions of each size, so repetitions 2–3 reuse Ollama's prompt cache; those Ollama prefill numbers are **not** a valid prefill baseline (flagged where shown). ENR has no prompt cache, so ENR prefill numbers are valid and are the primary baseline for the native decode/prefill work. The clean independent benchmark (variant prompts per repetition) later in the task provides true Ollama prefill numbers.

## 3. MIMO/Qwen35 Baseline

### 3.1 Decode tok/s (ENR native vs Ollama, 3 reps)

**ENR native:**

| Target tokens | median | mean | p95 | min | max | std | n |
|---|---|---|---|---|---|---|---|
| 32 | 5.140 | 6.905 | 11.649 | 3.927 | 11.649 | 3.391 | 3 |
| 128 | 5.419 | 5.430 | 5.730 | 5.142 | 5.730 | 0.240 | 3 |
| 256 | 5.110 | 5.007 | 5.174 | 4.737 | 5.174 | 0.193 | 3 |
| 512 | 5.159 | 5.129 | 5.164 | 5.065 | 5.164 | 0.045 | 3 |
| 1024 | 5.084 | 5.095 | 5.132 | 5.068 | 5.132 | 0.028 | 3 |

**Ollama:**

| Target tokens | median | mean | p95 | min | max | std | n |
|---|---|---|---|---|---|---|---|
| 32 | 85.393 | 85.760 | 86.779 | 85.107 | 86.779 | 0.730 | 3 |
| 128 | 83.712 | 84.034 | 84.912 | 83.479 | 84.912 | 0.628 | 3 |
| 256 | 84.819 | 84.780 | 84.876 | 84.645 | 84.876 | 0.098 | 3 |
| 512 | 84.855 | 84.775 | 85.061 | 84.411 | 85.061 | 0.271 | 3 |
| 1024 | 84.243 | 84.204 | 84.395 | 83.973 | 84.395 | 0.174 | 3 |

ENR TTFT ms (median): 32=540.3, 128=287.2, 256=358.7, 512=371.3, 1024=386.2; Ollama TTFT ms (median): 32=61.0, 128=65.0, 256=60.9, 512=58.2, 1024=58.3.

### 3.2 Prefill — ENR native (valid baseline) and Ollama (cache-affected, flagged)

| Target | ENR prefill ms med | ENR p95 ms | ENR prefill tok/s med | ENR prompt tokens (reps) | Ollama prefill ms med |
|---|---|---|---|---|---|
| 512 | 2088.8 | 2582.1 | 202.5 | [423, 423, 423] | 66.6 (cache-affected, not valid) |
| 1024 | 4894.7 | 4992.6 | 171.4 | [839, 839, 839] | 64.6 (cache-affected, not valid) |
| 2048 | 8582.2 | 9865.1 | 194.7 | [1671, 1671, 1671] | 66.7 (cache-affected, not valid) |
| 4096 | 17677.9 | 18644.8 | 188.7 | [3335, 3335, 3335] | 66.0 (cache-affected, not valid) |
| 8192 | 37694.6 | 38823.0 | 176.8 | [6663, 6663, 6663] | 65.8 (cache-affected, not valid) |

### 3.3 Concurrency (3 reps per level, 128 generated tokens per request)

| Level | ENR aggregate tok/s med | ENR errors (3 reps) | Ollama aggregate tok/s med | Ollama errors |
|---|---|---|---|---|
| 1 | 9.83 | 0 | 79.32 | 0 |
| 2 | 9.72 | 1 | 79.46 | 0 |
| 4 | 7.09 | 6 | 79.48 | 0 |

### 3.4 Memory after MIMO matrix

- ENR RSS after MIMO matrix: 33742.1 MB; GPU after ENR loaded: 11222 MiB; after ENR unload: 285 MiB; GPU after Ollama loaded: 8892 MiB; after Ollama unload: 285 MiB.

## 3. Llama 3.2 3B Baseline

### 3.1 Decode tok/s (ENR native vs Ollama, 3 reps)

**ENR native:**

| Target tokens | median | mean | p95 | min | max | std | n |
|---|---|---|---|---|---|---|---|
| 32 | 222.417 | 219.776 | 223.506 | 213.407 | 223.506 | 4.526 | 3 |
| 128 | 211.509 | 211.373 | 213.097 | 209.513 | 213.097 | 1.466 | 3 |
| 256 | 204.561 | 207.447 | 213.559 | 204.222 | 213.559 | 4.324 | 3 |
| 512 | 205.364 | 204.317 | 206.431 | 201.157 | 206.431 | 2.277 | 3 |
| 1024 | 195.613 | 193.849 | 196.123 | 189.810 | 196.123 | 2.863 | 3 |

**Ollama:**

| Target tokens | median | mean | p95 | min | max | std | n |
|---|---|---|---|---|---|---|---|
| 32 | 255.530 | 251.407 | 257.229 | 241.464 | 257.229 | 7.065 | 3 |
| 128 | 278.154 | 273.564 | 278.585 | 263.952 | 278.585 | 6.799 | 3 |
| 256 | 271.360 | 266.586 | 273.230 | 255.169 | 273.230 | 8.109 | 3 |
| 512 | 270.775 | 269.842 | 271.813 | 266.938 | 271.813 | 2.097 | 3 |
| 1024 | 269.413 | 270.039 | 273.219 | 267.484 | 273.219 | 2.383 | 3 |

ENR TTFT ms (median): 32=49.7, 128=49.5, 256=49.3, 512=49.4, 1024=52.2; Ollama TTFT ms (median): 32=10.2, 128=6.7, 256=8.4, 512=7.6, 1024=10.2.

### 3.2 Prefill — ENR native (valid baseline) and Ollama (cache-affected, flagged)

| Target | ENR prefill ms med | ENR p95 ms | ENR prefill tok/s med | ENR prompt tokens (reps) | Ollama prefill ms med |
|---|---|---|---|---|---|
| 512 | 110.7 | 111.3 | 4065.4 | [450, 450, 450] | 13.1 (cache-affected, not valid) |
| 1024 | 180.8 | 182.5 | 4790.0 | [866, 866, 866] | 5.8 (cache-affected, not valid) |
| 2048 | 389.4 | 395.0 | 4360.5 | [1698, 1698, 1698] | 8.2 (cache-affected, not valid) |
| 4096 | 1016.8 | 1030.7 | 3306.6 | [3362, 3362, 3362] | 7.2 (cache-affected, not valid) |
| 8192 | 3053.0 | 3053.6 | 2191.3 | [6690, 6690, 6690] | 6.4 (cache-affected, not valid) |

### 3.3 Concurrency (3 reps per level, 128 generated tokens per request)

| Level | ENR aggregate tok/s med | ENR errors (3 reps) | Ollama aggregate tok/s med | Ollama errors |
|---|---|---|---|---|
| 1 | 177.24 | 0 | 261.96 | 0 |
| 2 | 199.22 | 1 | 261.16 | 0 |
| 4 | 197.41 | 4 | 254.87 | 0 |

### 3.4 Memory after Llama matrix

- ENR RSS after Llama matrix: 8744.7 MB; GPU after ENR loaded: 2674 MiB; after ENR unload: 285 MiB; GPU after Ollama loaded: 3000 MiB; after Ollama unload: 285 MiB.

## 4. Ranked Bottleneck Analysis (profiling evidence)

Phase 0 profiling used JFR (`fix1.jfr`, `decode_attribution.jfr`), the Java `MimoDecodeProfileTest` per-op kernel attribution, `CudaDriverPrimitiveCostTest`, and the `GemvBandwidthTest` roofline harness (`/tmp/opencode/gemv_base.log`). Ranked by measured share of decode step time:

1. **Weak-key device-buffer cache sweeping (dominant baseline bottleneck).** The CUDA backend's weak-key cache was swept linearly on allocation; MIMO decode allocated/freed per op. JFR showed host-side cache management dominating. Fix #1 (amortised sweep every 4096 allocations + O(1) release) moved single-stream service decode from ~5.1 tok/s to 21–23 tok/s — the single largest win.

2. **Per-call device buffer allocation/free in the decode hot path.** After Fix #1, `cuMemAlloc`/`cuMemFree` per op remained a large host cost; Fix #2 (size-class power-of-two scratch pool ≤1 MiB per buffer, 64 MiB total cap, excluded from `allocatedVramBytes`, flushed on unload/close) removed it and cut `other` time from 24.9 to 19.8 ms/step.

3. **Per-MLP host↔device copy amplification (9 copies per block).** Fix #3 (fused Q8 decode MLP using `gemv_q8_0_warp` + `silu_mul` with device-resident intermediates, 2 copies/block; gate kept strictly `seq == 1 || seq >= 16` because the GEMV kernel computes one output row) cut `other` from 19.8 to 14.6 ms/step and moved `MimoDecodeProfileTest` from 21.97 to 24.98 tok/s.

4. **Q8 GEMV kernel efficiency (`gemv_q8_0_warp`).** After fixes 1–3, `gemv_q8_0_warp` dominates: 15,936 calls / 1,326 ms of 1,520 ms total kernel time (87%) in a 64-step profile = 20.7 ms/step, ~86.7 µs/call. Roofline baseline achieved bandwidth (weight MB / kernel ms): 4096² 18 MB / 0.063 ms = 286 GB/s; 12288×4096 53 MB / 0.117 ms = 453 GB/s; 4096×12288 53 MB / 0.129 ms = 411 GB/s; 4096×1024 4 MB / 0.015 ms = 267 GB/s; 512×4096 2 MB / 0.020 ms = 100 GB/s; vocab head 248320×4096 1081 MB / 1.988 ms = 544 GB/s; device-to-device copy ceiling 722 GB/s. Kernel changes attempted (two aligned u16 loads vs four u8 loads, `#pragma unroll 4`, 2-rows-per-warp, deeper unroll) were neutral-to-negative in real decode (u16-only: 1328.6 ms vs 1326.5 ms; R=2: 1367.4 ms; unroll-16: 1367.6 ms; first u32 attempt faulted with CUDA 716 MISALIGNED_ADDRESS because GGUF Q8 blocks are 34 bytes → `blk+2` is only 2-byte aligned). Fix #4 was therefore fully reverted after confirming no decode gain; remaining kernel bottleneck is memory-latency/occupancy-bound Q8 GEMV (~249 such calls/step).

5. **Sampler host cost on the service/API path.** JFR execution samples showed the sampler at ~17% of service exec samples because each token cloned the 248,320-entry logits array and allocated a full-vocab `int[]` counts array even when penalties were inactive (greedy benchmark/quality path). The sampler was optimised with reusable per-request buffers, a fast greedy argmax path when penalties are inactive, and skipping the no-op penalty scan (`Sampler.java`), pinned by `SamplerSemanticsTest` (byte-identical to the reference algorithm).

6. **MIMO prefill remains unchanged and slow.** Baseline ENR MIMO prefill: 512→2088.8 ms, 1024→4894.7 ms, 2048→8582.2 ms, 4096→17677.9 ms, 8192→37694.6 ms (~177–203 prompt tok/s); the clean benchmark shows Ollama ~4.3k prompt tok/s at 1024 (≈18× gap). No prefill kernel work was delivered in this task; the target ≥2× prefill improvement is unmet.

7. **Remaining decode budget and why the 40 tok/s target was missed.** At the end of the task the 64-step MIMO profile is ~2.56 s (25 tok/s): kernel 1.52–1.56 s (gemv 1.33 s), host launch 0.10 s, other ~0.97 s (15.1 ms/step), total ~40 ms/step; 40 tok/s needs ≤25 ms/step, i.e. a further ~14–15 ms/step. Cost model: ~450 kernel launches/step and ~7.5–9 GB Q8 weight traffic/step; the decode kernel runs at 280–540 GB/s achieved vs 722 GB/s DtoD ceiling, and host/launch + synchronisation account for the rest. No safe concurrency scaling was achieved because ENR serialises a model's forward pass under a per-model `ReentrantLock`; releasing it was not provably safe with shared backend state/device buffers (warm concurrency benchmarks show aggregate throughput flat at ~21–25 tok/s for MIMO and ~175–184 tok/s for Llama from level 1→8; cold first-batch concurrency after load also surfaced CUDA context/H2D errors 201/709 in the fixed-matrix run).

8. **Llama 3.2 3B baseline.** ENR decode 222.4/211.5/204.6/205.4/195.6 tok/s vs Ollama 255.5/278.2/271.4/270.8/269.4 at 32/128/256/512/1024 (77–87% in baseline; clean 5-rep benchmark later: 70.8–86.8% equivalent-length), ENR prefill 110.7/180.8/389.4/1016.8/3053.0 ms at 512/1024/2048/4096/8192 (~2191–4790 prompt tok/s), concurrency aggregate 177.2/199.2/197.4 tok/s at 1/2/4. No Llama-specific kernel work was changed; the decode throughput gap vs Ollama and prefill/attention scaling remain.

## 5. Baseline Summary Table

| Metric | Baseline value | Source |
|---|---|---|
| MIMO ENR decode (32–1024 tokens) | 5.14 / 5.42 / 5.11 / 5.16 / 5.08 tok/s median | perf_baseline.json |
| MIMO Ollama decode (32–1024) | 85.39 / 83.71 / 84.82 / 84.85 / 84.24 tok/s median | perf_baseline.json |
| MIMO ENR prefill (512–8192) | 2088.8 / 4894.7 / 8582.2 / 17677.9 / 37694.6 ms median | perf_baseline.json |
| MIMO ENR concurrency (1/2/4) | 9.83 / 9.72 / 7.09 tok/s aggregate; errors 0 / 1 / 6 | perf_baseline.json |
| Llama ENR decode (32–1024) | 222.42 / 211.51 / 204.56 / 205.36 / 195.61 tok/s median | perf_baseline.json |
| Llama Ollama decode (32–1024) | 255.53 / 278.15 / 271.36 / 270.78 / 269.41 tok/s median | perf_baseline.json |
| Llama ENR concurrency (1/2/4) | 177.24 / 199.22 / 197.41 tok/s aggregate; errors 0 / 1 / 4 | perf_baseline.json |

## 6. Status

- **Baseline measurements: VERIFIED** (raw JSON/log preserved; strict isolation used; 3 repetitions per row).
- **Bottleneck ranking: VERIFIED** by JFR + per-op GPU kernel attribution + isolated GEMV roofline measurements where noted; the Ollama prefill cache caveat above is a known limitation of the Phase 0 harness, corrected by the independent benchmark's variant-prompt prefill measurement.