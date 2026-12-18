# ENR Performance Benchmark

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126` · **Mode:** verification

## ⚠ Measurement contamination

Throughout this session the GPU was held by an unrelated Eclipse RCP JVM (`1823557`) at **93–97% GPU SM**. Per the benchmark rules, throughput/prefill/decode-latency stages measured under this condition are **CONTAMINATED** and must not be used as performance evidence. No new performance claim is made.

The frozen clean benchmark from **2026-12-17** (same code for Llama/MIMO/Qwen4; see `ENR_OLLAMA_MIMO_BENCHMARK.json` + `.md`) remains the reference:

## Frozen clean reference (2026-12-17, clean GPU)

**Llama 3.2 3B** (5 reps):
- Decode (equivalent-length, server tok/s): 32→225.11 (86.8% of Ollama), 128→208.67 (75.0%), 512→197.71 (71.8%), 1024→192.85 (70.8%).
- Warm TTFT vs Ollama: 32:3.11×, 128:1.76×, 512:1.49×, 1024:1.48×, 4K:2.40×, 8K:3.43×, 16K:5.20×, 32K:7.22×.
- Prompt processing: 20.1% @32 → 8.9% @32K of Ollama.
- 32K TTFT: 54.07 s vs Ollama 7.49 s.

**MIMO/Qwen35** (5 reps):
- Decode tok/s: 32→29.43 (34.1%), 128→26.31 (31.0%), 512→25.84 (30.4%), 1024→24.67 (29.4%) of Ollama.
- Prefill TTFT: 32→0.402 s (295%), 128→1.057 s (704%), 512→2.992 s (1164%), 1024→5.701 s (1705%) of Ollama.

**DeepSeek:** native generation FAIL (see correctness report); Ollama works.

## Today's measurements (contaminated — retained for traceability, NOT used as performance evidence)

- `MimoDecodeProfileTest` under contamination read ~1.4–2.4 tok/s (vs the clean 24.98 tok/s) — purely the foreign GPU load; confirmed by nvidia-smi `pmon` showing the Eclipse process at 93–95% SM during the run.

## Status

- Model lifecycle / prefill / decode / end-to-end: **BLOCKED (contaminated)** this session; frozen clean reference retained.
- Acceptance targets (Llama ≥90% decode, ≤110% TTFT, ≥90% prefill, ≥90% concurrency-4; MIMO ≥50% first milestone): **FAIL / NOT MET** on the frozen clean reference (see `ENR_FINAL_COMPARISON.md`).
