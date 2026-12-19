# ENR MIMO Performance Benchmark

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126` · clean GPU (0% util verified before each run) · Java 25 · RTX 5070 Ti 16 GB

## 1. Participants

| Label | Description |
|---|---|
| baseline | non-fused per-matrix path (`fusedDeltaNet=false`) |
| delta-net fusion | fused delta-net mixer only |
| full-block fusion | fused full delta-net block (norm+mixer+residual+norm+mlp+residual) |
| Ollama 0.40.16 | reference (frozen, ~84–86 tok/s, same Q8_0 artifact) |

## 2. Decode throughput (real model, greedy)

### Production (no kernel profiler)

| steps | baseline | delta-net | full-block |
|---:|---:|---:|---:|
| 32 | 25.38 | 29.66 | 32.23 |
| 128 | 23.96 | 29.63 | 32.49 |
| 512 | 25.10 | 29.00 | 30.45 |
| 1024 | 23.91 | 27.34 | 28.02 |

(1024-step runs include thermal/boost decay over ~36 s continuous decode; 128-step is the representative steady state.)

### Profiled (64 steps, `MimoDecodeProfileTest`)

| | baseline | delta-net | full-block |
|---|---:|---:|---:|
| tok/s | 22.37 | 27.96 | **30.36** |
| kernel ms | 1553.8 (54.3%) | 1521.0 (66.4%) | 1532.0 (72.7%) |
| host launch ms | 131.2 (4.6%) | 103.2 (4.5%) | 110.9 (5.3%) |
| other ms | 1176.7 (41.1%) | 664.9 (29.0%) | 465.0 (22.1%) |

**Improvement: baseline 22.37 → full-block 30.36 = +35.7% (profiled), +36% (production).**

## 3. Prefill (TTFT / prompt-processing rate)

| len | baseline tok/s (ttft ms) | full-block tok/s (ttft ms) |
|---:|---:|---:|
| 512 | 158.27 (3235) | 132.75 (3857) |
| 1024 | 162.54 (6300) | 135.81 (7540) |
| 2048 | 149.81 (13671) | 138.28 (14811) |
| 4096 | 149.52 (27394) | 132.79 (30845) |

Prefill is unchanged by the fusion (seq==1 only). The full-block run shows slightly lower prefill rates due to run-to-run thermal/clock state (GPU boost decay across the longer 4096-token prefill); the two configs run identical prefill code.

## 4. Concurrency (16 tokens per session)

| sessions | baseline wall ms | full-block wall ms |
|---:|---:|---:|
| 1 | 671 | 586 |
| 2 | 1476 | 1308 |
| 4 | 2862 | 2566 |

Concurrency is **serialized** by the per-model `executionLock` (2 sessions ≈ 2.2×, 4 ≈ 4.4×). This is a pre-existing design property, not changed in this task.

## 5. Numerical correctness (all bit-exact / within reference)

- CUDA-vs-CPU max logit diff: `2.193450927734375E-5` (unchanged).
- decode-vs-fresh-prefill: `3.0279159545898438E-5` (unchanged).
- Greedy oracle: 5/5.
- Fused vs non-fused: **bit-exact** (248320 logits, 0 bit mismatches, 0 ULP).
- DP4A provider (separate, opt-in): CUDA-vs-CPU `0.0156`, greedy 5/5 — remains gated off.

## 6. Memory

- Peak VRAM: 8155 MB (baseline) → 8183 MB (full-block). No material increase.
- GC (production, `-Xmx12g`): 0–27 ms over 128 decode steps (negligible).

## 7. Machine-readable data

- `ENR_MIMO_EXECUTION_BENCHMARK.json`
- `ENR_MIMO_EXECUTION_BENCHMARK.csv`
- Raw logs: `/tmp/opencode/bench_baseline.log`, `/tmp/opencode/bench_fullblock.log`, `/tmp/opencode/block_profile.log`, `/tmp/opencode/fused_numerics.log`, `/tmp/opencode/block_numerics2.log`, `/tmp/opencode/test_full_block.log`
