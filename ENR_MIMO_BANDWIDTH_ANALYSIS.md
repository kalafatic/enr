# ENR MIMO Bandwidth Analysis

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126` · RTX 5070 Ti (16 GB GDDR7, 896 GB/s nominal), CUDA 13.2

## 1. Dominant execution cost

64-step decode profile (clean GPU, `MimoDecodeProfileTest`): total 44.7 ms/step = kernel 24.3 ms (54.3%) + host launch 2.05 ms (4.6%) + other 18.4 ms (41.1%). Within kernel time, `gemv_q8_0_warp` is 20.9 ms/step (86%).

Isolated per-tensor GEMV (`Q8GemvBench`, 200 reps, real MiMo weights):

| tensor | in | out | warp ms/call | effective GB/s |
|---|---|---|---|---|
| blk.0.ffn_gate.weight | 4096 | 12288 | 0.18 | ~278 |
| blk.0.ffn_down.weight | 12288 | 4096 | 0.17 | ~297 |
| blk.0.attn_qkv.weight | 4096 | 8192 | 0.06 | ~548 |
| output.weight | 4096 | 248320 | 2.37 | ~430 |

The fused MLP (gate/up/down, 96 GEMV calls/step) is ~0.53 ms/block × 32 = **~17 ms/step ≈ 80% of the GEMV time** — the dominant cost, and it runs at only ~280–300 GB/s.

## 2. Is DRAM bandwidth saturated? NO.

`nvidia-smi dmon -s pumct` during decode: `mem` ≈ **35–37%** (time-averaged), `mclk` at max 13801 MHz. Even accounting for the ~54% kernel duty cycle, the kernel phase uses roughly **≤65%** of DRAM bandwidth. The kernel is **not DRAM-bound**.

## 3. Is L2 limiting? Not primarily.

The weight tensors (48 MB per FFN matrix, 1 GB vocab) vastly exceed L2; the 16 KB activation vector is L2/L1-resident. L2 is not the bottleneck; the issue is DRAM *streaming efficiency* (only ~35–65% utilization) from the memory access pattern.

## 4. Is DP4A beneficial? NO (measured).

`Q8GemvBench` with `-Denr.mimo.dp4a=true` on identical tensors:

| tensor | warp ms | dp4a ms |
|---|---|---|
| ffn_gate | 0.18 | 0.20 (worse) |
| ffn_down | 0.17 | 0.20 (worse) |
| attn_qkv | 0.06 | 0.06 |
| output | 2.37 | 2.38 |

DP4A removes 4× arithmetic but the kernel is memory-access-limited, so it is neutral-to-worse (plus the lossy int8-activation numerics). **The fused-MLP DP4A expansion is therefore not justified** — the earlier +5–7% decode was run-to-run "other" variance, not a kernel gain.

## 5. Activation quantization overhead

`quantize_q8_0` is ~7 µs per call (small), but with 153 calls/step it adds ~1.1 ms/step — and its GEMV consumer gains nothing. Sharing quantization across the MLP's gate/up would only remove redundant quantize calls, not the dominant weight-streaming cost.

## 6. Root cause

The Q8_0 GEMV is limited by **memory-level parallelism / access efficiency of the 34-byte block layout**, not compute and not raw DRAM bandwidth. Evidence: full occupancy (27 registers), DP4A-neutral, and six prior kernel rewrites (u16, u32/misaligned, 2-rows, deep-unroll, 32-lane, DP4A) all neutral-to-worse. The 2-byte-aligned quantized bytes block wide vectorized loads, and the warp-per-row serial accumulator chain limits outstanding requests.

## 7. Remaining strategy (justified by this evidence)

A **repacked, aligned weight representation** (contiguous int8 + separated per-block scales, ~+6% memory) that enables 128-bit vectorized loads *and* a cooperative multi-warp GEMV with shared-memory activation reuse to raise memory-level parallelism — the one materially different approach not yet attempted. This is a larger change (repack-once lifecycle + new kernel + provider) and is the next step, not claimed as done.

## 8. Conclusion

- Fused MLP = ~80% of GEMV time (~17 ms/step) at ~280–300 GB/s.
- DRAM is not saturated (mem ≤65%); the limiter is memory access efficiency/MLP of the Q8_0 layout.
- DP4A does not help (measured neutral-to-worse); the fused-MLP DP4A expansion is not implemented for this reason.
- The exact `Q8_NATIVE` path remains default; `Q8_DP4A` remains gated-off and is documented as non-beneficial.
