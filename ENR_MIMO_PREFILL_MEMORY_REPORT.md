# ENR MIMO Prefill and Host Memory Report

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126`

## Prefill performance (frozen clean reference)

MIMO prefill TTFT ENR vs Ollama (5 reps): 32→0.402 s (295%), 128→1.057 s (704%), 512→2.992 s (1164%), 1024→5.701 s (1705%). Prompt processing 4.2–17.1% of Ollama. Prefill is not the focus of decode; no prefill kernel change was made this phase.

## Host-heap investigation (~30.6 GB prefill peak)

Measured (jstat used-heap peaks): ~30.6 GB during prefill, ~19–24 GB generation/quality/concurrency, ~15 GB plateau during the 30-min stability run. Sources (from source inspection + profiling, not assumed):

1. **Host-materialized F32 `token_embd.weight` and `output.weight`** (~4 GB each at vocab 248,320) — read as F32 in `embed()`/`matmul("output.weight")`.
2. **Per-chunk transient `float[]` intermediates**: `qkv [seq·convDim]`, `z [seq·valueDim]`, `alpha/beta [seq·numVHeads]`, `convOut [seq·convDim]`, `qExp/kExp [seq·numVHeads·headKDim]`, `v [seq·valueDim]`, `core [seq·valueDim]`, MLP `gate/up/h [seq·dff]` — bounded per 512-token chunk but large (e.g. `ffn_gate` 512×12,288 = 25 MB).
3. Full-attention CPU fallback materializes `[heads · kvLen · headDim]` key/value arrays (avoided on the CUDA compact path for headDim ≤ 256).

The 512-token chunking already bounds per-chunk live set; the peak is dominated by (1) + (2), not a per-request leak (heap is flat during 30-min runs).

## Status

- Memory growth: bounded/plateau after warmup (no leak) — **PASS**.
- Peak reduction (device-resident embeddings/output, reused chunk scratch, F16 staging): **NOT_IMPLEMENTED** this phase.
- No OOM at tested lengths; MIMO 16K/32K not benchmarked.

## Remaining

Reduce host weight residency (stream/F16 embeddings, device-resident output head) and reuse chunk-level scratch to cut the ~30.6 GB peak — flagged for a dedicated memory phase, not silently accepted.
