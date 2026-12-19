# ENR CUDA Session Scheduler Report

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126`

## Ownership model (inspected)

- Single device + single CUDA context (`CudaBackend.initModule`), ThreadLocal-bound (`bindContext`/`ensureReady`).
- **No explicit CUDA streams** — every kernel runs on the legacy default stream (`cuLaunchKernel` passes NULL stream).
- Shared pinned host staging under `stagingLock`; shared weak-key `deviceCache`; power-of-two scratch pool; device-resident per-session state/KV keyed weakly by host `float[]` identity.
- Forward serialization: per-model `ReentrantLock` in `HybridTransformer`/`GpuTransformer`/`Qwen4Transformer`/`DeepSeekTransformer`. No request scheduler.

## Concurrency behavior (frozen clean reference)

Warm concurrency 1/2/4/8: **0 failures** for both Llama and MIMO, but aggregate throughput is **flat** (per-request throughput falls linearly) — requests are safely queued, not executed in parallel. Cold first concurrent batch (immediately after load) produced CUDA `201/709` on the first rep only in an earlier service-matrix run.

## Why not just remove the lock

The lock protects genuinely shared mutable resources: the single default stream (kernel ordering), the single context, and the shared pinned `stagingLock`. Independent sessions would still serialize on those until they are partitioned (per-session streams + per-stream staging).

## Status

- Session KV/recurrent isolation: **PASS** (no cross-session corruption observed in `MiMoMemoryAndConcurrencyTest`/`GpuConcurrentTest`).
- Parallel execution / scaling: **NOT_IMPLEMENTED** — per-session CUDA streams are the required change (not made this phase).
- Cold-start `201/709`: unresolved.

## Acceptance

Concurrency scales: **FAIL** (flat aggregate). Zero `201/709`: **FAIL** (cold-start). No cross-session corruption: **PASS**.
