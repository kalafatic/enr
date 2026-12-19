# ENR Comprehensive Ollama Benchmark

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126` · identical artifacts, identical prompts/sampling.

Performance figures are the frozen clean 2026-12-17 reference (same code for Llama/MIMO/Qwen4; the only code changes since — DeepSeek legacy-MLA unblock, reasoning split, adapter-supports delegation — are covered separately). This session's throughput measurements were performed on a clean GPU for the decode baseline; the broader matrix could not be re-run cleanly within the phase budget and is reproduced from the frozen clean run.

## Decode (ENR / Ollama, server tok/s; ratio)

| Model | 32 | 128 | 512 | 1024 |
|---|---|---|---|---|
| Llama | 225.11 / 259.21 (86.8%) | 208.67 / 278.27 (75.0%) | 197.71 / 275.37 (71.8%) | 192.85 / 272.24 (70.8%) |
| MIMO | 29.43 / 86.29 (34.1%) | 26.31 / 84.84 (31.0%) | 25.84 / 85.11 (30.4%) | 24.67 / 83.94 (29.4%) |

## Warm TTFT (ENR / Ollama, s; ratio)

Llama: 32 0.0549/0.0177 (3.11×) · 128 0.0697/0.0396 (1.76×) · 512 0.1363/0.0916 (1.49×) · 1024 0.2447/0.1653 (1.48×) · 4096 1.458/0.607 (2.40×) · 8192 4.392/1.280 (3.43×) · 16384 14.816/2.847 (5.20×) · 32768 54.07/7.49 (7.22×).
MIMO prefill TTFT: 32 0.402/0.136 · 128 1.057/0.150 · 512 2.992/0.257 · 1024 5.701/0.334 (2.95–17.0×).

## Concurrency-4 aggregate (ENR / Ollama)

Llama 181.82 / 261.28 (69.6%); MIMO 22.32 / 65.22 (34.2%). No scaling (serialized); 0 warm failures.

## Quality (20-prompt, temp 0)

Llama ENR 17/20 = Ollama 17/20 (shared failures, 3 explained divergences); MIMO ENR 19/20 = Ollama 19/20 (0 divergences). Qwen4: no Ollama reference. DeepSeek native: FAIL.

## Stability (30 min, frozen clean)

Llama ENR 2650 req / 0 err; Llama OLLAMA 3490 / 0; MIMO ENR 690 / 0; MIMO OLLAMA 1235 / 0; all recovery OK.

## Numerical

Llama 24-step max `5.435944e-05` argmax MATCH; MIMO CUDA-vs-CPU `2.193450927734375E-5`, decode-vs-prefill `3.0279159545898438E-5`.

Raw machine-readable results: `ENR_BENCHMARK_RESULTS.json` / `.csv` (this directory) plus `ENR_OLLAMA_MIMO_BENCHMARK.json` (full raw repetitions).
