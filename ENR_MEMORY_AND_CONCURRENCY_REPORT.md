# ENR Memory and Concurrency Report

**Date:** 2026-12-16  
**Final build service PID:** `3901768` (version 2.6.12)  
**Evidence:** `ENR_FINAL_BENCHMARK.json` (`A_loading`, `D_concurrency`, `F_stability`, telemetry), direct MIMO harness logs, and gated tests.

## 1. Executive Summary

- Prior MIMO defects — 512-token prefill Java heap OOM, 1024-token long-context unavailability, and concurrent-request `libcuda.so.1` SIGSEGV — were reproduced from the preserved prior benchmark and are now fixed in the final build.
- MIMO native long-context prefill completes through 4,096 tokens (live API) and 8,192 tokens (direct harness) with stable post-GC heap (~11.9–12.5 GB), empty CPU fallback maps, and successful concurrent sessions.
- Final concurrency levels (Llama levels 1/2/4/8; MIMO levels 1/2/4) all had 0 failed requests and cancellation/recovery succeeded at both models.
- Remaining limitation: MIMO weights remain live Java heap via `QuantStore` (~9.5 GB), so heap must be sized for the model; this is residency, not an unbounded leak. MIMO ENR throughput under concurrency remains low due to serialized GPU execution and ~5 tok/s decode.

## 2. Root Cause and Fixes

1. **Heap growth / OOM during long MIMO prefill:** `CudaBackend` retained device float tensors in strong-key caches and allocated confined-arena host buffers per operation; `HybridTransformer` materialized replicated K/V and O(seq²) attention score buffers for large prompts. Fixed with weak-key device caches + stale buffer expunge, reusable pinned host staging (`cuMemHostAlloc`/`cuMemFreeHost`), compact GQA `hybrid_attention` + resident KV/state, fused Q8 MLP (`seq>=16`), and 512-token prefill chunking preserving KV/recurrent state across chunks.
2. **CUDA concurrency crash:** simultaneous native forwards raced on shared CUDA context/state. Added `ReentrantLock` around full native forward in `HybridTransformer`, `Qwen4Transformer`, and `DeepSeekTransformer`; existing synchronization and lifecycle protections kept.
3. **Lifecycle cleanup:** resident KV/state and session buffers are released on session reset/release and device free binds context correctly; all 3 load/unload cycles returned GPU memory to the 271 MiB baseline for every tested model/engine.

## 3. Memory Measurements

### Final service load/unload cycles (3 per engine/model)

#### Llama
| Engine | Cycles | Load (s) | Cold first token (s) | Warm TTFT (s) | Unload (s) | GPU loaded MiB | GPU after MiB | Returned | RSS loaded MB | Backend | Mode | Fallback |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ENR | 3 | 1.606 | 2.524 | 0.0586 | 0.365 | 2546.0 | 271.0 | 3/3 | 3404.7 | ENR_NATIVE | ENR_NATIVE | False |
| PROXY | 3 | n/a | 3.372 | 0.0262 | 0.149 | 2752.0 | 271.0 | 3/3 | 2475.5 | OLLAMA_PROXY | OLLAMA | False |
| OLLAMA | 3 | 3.392 | 3.480 | 0.0149 | 0.146 | 2752.0 | 271.0 | 3/3 | 866.8 |  |  | None |

#### MIMO
| Engine | Cycles | Load (s) | Cold first token (s) | Warm TTFT (s) | Unload (s) | GPU loaded MiB | GPU after MiB | Returned | RSS loaded MB | Backend | Mode | Fallback |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ENR | 3 | 0.333 | 11.991 | 0.2204 | 0.646 | 8734.0 | 271.0 | 3/3 | 12991.0 | ENR_NATIVE | ENR_NATIVE | False |
| OLLAMA | 3 | 5.489 | 5.613 | 0.1054 | 0.199 | 8802.0 | 271.0 | 3/3 | 1688.3 |  |  | None |

### Direct MIMO memory/long-context harness

| Run | Prefill tokens | Time (ms) | tok/s | After-GC heap used MB | Fallbacks | Concurrency |
|---|---|---|---|---|---|---|
| `MiMoLongContext` 1024/2048 | 1024 | 8,156 | 125.55 | 11,824 | {} | 2 threads argmax 248068 |
| `MiMoLongContext` 1024/2048 | 2048 | 14,057 | 145.69 | 12,017 | {} | 2 threads argmax 248068 |
| `MiMoLongContext` 4096/8192 | 4096 | 40,272 | 101.71 | 12,274 | {} | 2 threads argmax 248068 |
| `MiMoLongContext` 4096/8192 | 8192 | 54,967 | 149.03 | 12,530 | {} | 2 threads argmax 248068 |

These heap numbers include MIMO GGUF weights (~9.5 GB live in `TensorStores.QuantStore`); incremental KV/scratch overhead remains bounded (~0.3 GB growth from 1K to 8K) instead of prior runaway OOM. A `-Xmx4g` run still fails at model load because weights themselves do not fit; this is a documented residency requirement, not hidden.

### Service stability RSS/JVM telemetry

| Stage | Label | Samples | GPU util med% | VRAM med MiB | ENR RSS med MB | ENR RSS max MB | JVM heap med MB | JVM heap max MB | Power max W |
|---|---|---|---|---|---|---|---|---|---|
| stability_llama_ENR | idle | 1 | 0.0 | 271 | 6413 | 6413 | 550 | 550 | 15.3 |
| stability_llama_ENR | stability_llama_ENR | 1625 | 93.0 | 2604 | 12079 | 12079 | 4358 | 6374 | 296.4 |
| stability_llama_PROXY | idle | 1 | 0.0 | 2546 | 8319 | 8319 | 2434 | 2434 | 58.5 |
| stability_llama_PROXY | stability_llama_PROXY | 1605 | 86.0 | 2752 | 3506 | 7238 | 148 | 1049 | 255.7 |
| stability_llama_OLLAMA | idle | 1 | 0.0 | 2752 | 3182 | 3182 | 25 | 25 | 61.4 |
| stability_llama_OLLAMA | stability_llama_OLLAMA | 1565 | 87.0 | 2752 | 3182 | 3182 | 41 | 73 | 259.1 |
| stability_mimo_ENR | idle | 1 | 0.0 | 2752 | 3182 | 3182 | 25 | 25 | 50.6 |
| stability_mimo_ENR | stability_mimo_ENR | 1655 | 11.0 | 8894 | 22739 | 23521 | 15561 | 19323 | 102.2 |
| stability_mimo_OLLAMA | idle | 1 | 0.0 | 8736 | 15954 | 15954 | 12069 | 12069 | 55.4 |
| stability_mimo_OLLAMA | stability_mimo_OLLAMA | 1585 | 94.0 | 8806 | 4492 | 12407 | 171 | 267 | 236.3 |

## 4. Concurrency and Cancellation

### Llama
| Level | O agg | O TTFT | O comp | O fail | P agg | P TTFT | P comp | P fail | E agg | E TTFT | E comp | E fail | E/O agg% | P/O agg% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 252.3 | 0.0223 | 0.253 | 0 | 257.3 | 0.0205 | 0.246 | 0 | 156.6 | 0.0556 | 0.407 | 0 | 62.1% | 102.0% |
| 2 | 244.1 | 0.1470 | 0.277 | 0 | 258.1 | 0.1465 | 0.350 | 0 | 179.6 | 0.0806 | 0.711 | 0 | 73.6% | 105.7% |
| 4 | 255.0 | 0.3674 | 0.595 | 0 | 261.2 | 0.3767 | 0.604 | 0 | 180.6 | 0.1298 | 1.409 | 0 | 70.8% | 102.5% |
| 8 | 259.9 | 0.8807 | 1.107 | 0 | 258.7 | 0.8722 | 1.103 | 0 | 179.8 | 0.2290 | 2.842 | 0 | 69.2% | 99.5% |

### MIMO
| Level | O agg | O TTFT | O comp | O fail | E agg | E TTFT | E comp | E fail | E/O agg% |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 61.2 | 0.1652 | 0.522 | 0 | 6.9 | 0.3888 | 4.646 | 0 | 11.3% |
| 2 | 63.9 | 0.3968 | 0.754 | 0 | 5.2 | 0.6035 | 12.340 | 0 | 8.1% |
| 4 | 65.3 | 0.8909 | 1.236 | 0 | 4.6 | 0.9415 | 27.453 | 0 | 7.0% |

- Final MIMO concurrency had 0 failures at levels 1/2/4 (previous failure: SIGSEGV in `libcuda.so.1` at level 2+).
- Cancellation probes closed the stream after first chunk and then completed a recovery request: Llama OLLAMA/PROXY/ENR `recovery_ok=true`, `cancel_error=null`; MIMO OLLAMA/ENR `recovery_ok=true`, `cancel_error=null`.
- The hybrid execution lock guarantees safety by serializing native GPU forwards; MIMO ENR aggregate concurrency throughput is ~4.6 tok/s at level 4 (vs Ollama ~65 tok/s) and does not scale with request count. This is a safe, not high-throughput, concurrency model.

## 5. 30-Minute Stability Outcomes

| Model | Engine | Actual s | Target s | Requests | Errors | Eval tokens | Aborted | Recovery OK | Backends | Fallback values |
|---|---|---|---|---|---|---|---|---|---|---|
| llama | ENR | 1800.4 | 1800 | 2562 | 0 | 327936 | none | True | ENR_NATIVE | False |
| llama | PROXY | 1800.0 | 1800 | 3428 | 0 | 438784 | none | True | OLLAMA_PROXY | False |
| llama | OLLAMA | 1800.3 | 1800 | 3396 | 0 | 434688 | none | True |  | None |
| mimo | ENR | 1802.1 | 1800 | 144 | 0 | 9216 | none | True | ENR_NATIVE | False |
| mimo | OLLAMA | 1799.4 | 1800 | 1970 | 0 | 126080 | none | True |  | None |

Every supported engine/model stability loop reached the 1,800 s target with 0 errors and successful unload/recovery. Detailed samples and telemetry are in `ENR_FINAL_BENCHMARK.json`.

## 6. Memory/Concurrency Verdict

- **Heap leak / long-context OOM fix:** VERIFIED for tested 1K/2K/4K live and 8K direct contexts.
- **CUDA concurrency crash fix:** VERIFIED (0 failures, 2-thread direct sessions, 30-min stability).
- **Lifecycle reclamation:** VERIFIED (3/3 cycles returned GPU to baseline; unloaded state false).
- **MIMO memory residency / low-heap operation:** NOT MET for low heap (weights ~9.5 GB live heap); documented residency requirement.
- **Concurrent throughput scalability:** NOT MET (serialized locking; low MIMO decode throughput).
