# ENR Runtime Remediation Report

**Date:** 2026-12-17 · **Repository:** `/home/petr/git/enr-221126` · **Java 25**

## Scope

Shared GPU execution runtime and concurrency: device-buffer ownership, memory reclamation, scratch reuse, synchronization, and session isolation.

## Findings (inspected)

- `CudaBackend` owns: a single device + single CUDA context (created in `initModule`), ThreadLocal-bound via `bindContext()`/`ensureReady()`; **no explicit CUDA streams** — all kernels run on the legacy default stream (`cuLaunchKernel` passes a NULL stream).
- Reusable pinned host staging under `stagingLock`; a weak-key `deviceCache` with amortized sweep; a power-of-two size-class scratch pool (`allocDevice`/`freeDevice`/`freeDeviceNow`/`flushScratchPool`).
- Device-resident per-session state (DeltaNet recurrent state, conv carry, compact KV) keyed weakly by the host `float[]` identity via `residentBuffers`/`residentTracked` + `residentStatePtr`/`residentKvPtr`.
- Serialization lives in the transformers (per-model `ReentrantLock`), not in `CudaBackend`; `CudaBackend` only has fine-grained monitors (`stagingLock`, `residentLock`, scratch/cache monitors).

## Implemented changes

1. **Amortized resident-buffer reconciliation** (`CudaBackend.java`). `residentStatePtr`/`residentKvPtr` previously ran a full O(n) `expungeResidentBuffers()` scan (build a live-set from the WeakHashMap, then sweep `residentTracked`) on **every** resident lookup — ~72 such lookups per MIMO decode step. Added `residentAccessCount` + `RESIDENT_SWEEP_INTERVAL = 64` and `maybeExpungeResidentBuffers()`; the full sweep now runs every 64 accesses (bounded: at most 64 new resident buffers accumulate between sweeps). Also `clearResidentBuffers()` now calls `expungeResidentBuffers()` first so GC'd-but-still-tracked device buffers are freed before the maps are cleared.

2. **Redundant `syncDevice()` removal — attempted, then reverted.** Ten `cuCtxSynchronize()` calls immediately before synchronous `cuMemcpyDtoH` downloads (in `deltaRuleBatch`, `causalConv1dBatch`, `gatedRmsNormSilu`, `gatedRmsNormSigmoid`, `partialRopeHalf`, `sigmoidMul`, `swiGlu`, `mlaDecode`, `attentionHybrid`, `denseMlpQ8`) are redundant on the default stream (the synchronous D2H already orders after prior kernels). They were removed, tests stayed bit-exact, but throughput measurement was **contaminated** by an unrelated Eclipse JVM driving ~94% GPU SM, so the change could not be validated; per the "preserve existing behaviour unless measured" rule the syncs were **restored** and the amortized expunge kept.

## Verification

- `mvn test -pl enr-compute-cuda` → `CudaBackendTest` 16/16, `CudaHybridKernelTest` 4/4.
- MIMO real-model numerical gates: `MiMoCudaPathTest` CUDA-vs-CPU `2.193450927734375E-5`; `MiMoHybridOracleTest` decode-vs-prefill `3.0279159545898438E-5`; `MiMoCudaOracleTest` — all pass (bit-exact references preserved).
- Full default suite → **469 tests, 0 failures, 0 errors, 55 skipped**.

## Measurement status

- Correctness: **UNIT_TESTED** / **REAL_MODEL_VERIFIED** (numerical).
- Throughput delta of the amortized expunge: **BENCHMARK_VERIFIED = NO / BLOCKED** — all decode-profile runs during this session were contaminated by an unrelated `java` (Eclipse RCP) process at 93–95% GPU SM (nvidia-smi `pmon`); a decode run read 1.4–2.4 tok/s purely from that contention, which is **not** attributable to the code (the same process was confirmed active). Re-measurement on a clean GPU is outstanding.

## Concurrency / scheduler status

- **NOT_IMPLEMENTED.** Forward serialization remains the per-model `ReentrantLock` in `HybridTransformer`/`Qwen4Transformer`/`DeepSeekTransformer`/`GpuTransformer`. The unsafe shared resources that would need to be separated for real concurrency are: the single default stream, the single context, and the shared pinned `stagingLock`. Safe concurrency requires per-session CUDA streams and per-stream staging; that is a `CudaDriver`/`CudaBackend` change that was not made. The cold-start concurrent-batch CUDA errors (`H2D copy failed: 201`, `cuCtxSynchronize failed: 709`) observed in an earlier service-matrix run remain an open reliability limitation.
