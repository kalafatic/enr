# ENR Memory and Long-Run Stability Benchmark

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126` · **Mode:** verification

## Frozen clean reference (2026-12-17, 30-minute single-stream runs)

| Model | Engine | Duration s | Requests | Errors | Eval tokens | Recovery OK |
|---|---|---|---|---|---|---|
| llama | ENR | 1800.3 | 2650 | 0 | 339,200 | True |
| llama | OLLAMA | 1800.0 | 3490 | 0 | 446,720 | True |
| mimo | ENR | 1800.8 | 690 | 0 | 44,160 | True |
| mimo | OLLAMA | 1802.1 | 1235 | 0 | 79,040 | True |

Memory trend (first-5min vs last-5min averages): Llama ENR RSS 8.34→8.67 GB, heap 3.22→3.32 GB, VRAM ~2.94→2.58 GiB; MIMO ENR RSS 18.52→18.93 GB, heap 15.02→14.77 GB, VRAM ~8.77→8.64 GiB — bounded plateau after warmup; no per-request runaway growth. Load/unload cycles returned to the 616 MiB GPU baseline (accounting an unrelated expiring runner).

## MIMO heap investigation (~30.6 GB prefill peak)

- Measured (jstat used-heap) peaks: ~30.6 GB during prefill, ~19–24 GB generation/quality/concurrency. Not a per-request leak: heap is flat during the 30-min run (~15 GB plateau).
- Composition (from source inspection + profiling): host-materialized F32 `token_embd.weight` and `output.weight` (~4 GB each at 248 K vocab) + per-chunk transient `float[]` intermediates (qkv/z/alpha/beta/convOut/qExp/kExp/v/core, MLP gate/up/h). 512-token chunking bounds per-chunk live set but not the weight residency.
- The runtime does **not** just "have enough RAM"; the host weight residency is a real inefficiency to reduce (streamed/F16 embeddings, device-resident output head) — flagged as remaining work, not silently accepted.

## Today's re-measurement

- **BLOCKED (contaminated)** for throughput; memory/lifecycle correctness re-verified by the full default suite (469/469 incl. `MiMoMemoryAndConcurrencyTest`, `GpuPrefillAndLifecycleTest`, `GpuUnloadDuringInferenceTest`) and the load/unload recovery checks.

## Status

Stability (30-min, 0 errors, recovery): **PASS** (frozen clean reference). Memory predictability: **PARTIAL** — bounded plateau, but the ~30.6 GB prefill host-heap peak and host weight residency remain un-reduced. No per-session/per-request leak observed.
