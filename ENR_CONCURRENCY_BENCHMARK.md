# ENR Concurrency and GPU Scheduler Benchmark

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126` · **Mode:** verification

## Frozen clean reference (2026-12-17, warm model, 5 reps/level)

| Model | Level | ENR agg tok/s | ENR failed | Ollama agg tok/s | Ollama failed | ENR/Ollama |
|---|---|---|---|---|---|---|
| Llama | 1 | 174.15 | 0 | 254.94 | 0 | 68.3% |
| Llama | 2 | 176.78 | 0 | 254.64 | 0 | 69.4% |
| Llama | 4 | 181.82 | 0 | 261.28 | 0 | 69.6% |
| Llama | 8 | 183.63 | 0 | 260.33 | 0 | 70.5% |
| MIMO | 1 | 21.49 | 0 | 65.95 | 0 | 32.6% |
| MIMO | 2 | 24.73 | 0 | 64.98 | 0 | 38.1% |
| MIMO | 4 | 22.32 | 0 | 65.22 | 0 | 34.2% |
| MIMO | 8 | 20.69 | 0 | 65.77 | 0 | 31.5% |

- Warm concurrency: **0 failures** at all levels 1–8 for both models; cancellation/recovery OK.
- **No parallel execution:** aggregate throughput stays flat as concurrency grows (per-request throughput falls linearly) because each model's forward is serialized by a per-model `ReentrantLock`. ENR **queues safely**, it does not scale.
- Cold first concurrency (immediately after load, no warmup): earlier service-matrix runs produced CUDA `H2D copy failed: 201` (MIMO) and `cuCtxSynchronize failed: 709` (Llama) on the first batch only — a cold-start context/staging race. Warm runs are clean.

## Scheduler analysis

- There is **no request scheduler**; serialization is the per-model transformer lock (`HybridTransformer`/`GpuTransformer`/`Qwen4Transformer`/`DeepSeekTransformer`). The unsafe shared resources preventing safe parallelism are the single default CUDA stream, the single context, and the shared pinned `stagingLock`.
- Per-session KV cache and recurrent state are keyed by `KVCache` and weakly held; no cross-session corruption was observed in `MiMoMemoryAndConcurrencyTest` / `GpuConcurrentTest` / `GpuUnloadDuringInferenceTest`.

## Status

Concurrency: **PARTIAL** — safe queuing, 0 warm failures, but **no scaling** (serialized); cold-start CUDA `201/709` remains an open limitation. Re-measurement this session: **BLOCKED (contaminated)**.
