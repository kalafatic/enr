# ENR MIMO Decode Optimization Report

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126`

## Objective

Reduce MIMO/Qwen35 Q8_0 decode cost (baseline 22.4 tok/s vs Ollama ~84–86 tok/s) toward the 50% milestone (≥42 tok/s).

## Execution graph per token (inspected, not assumed)

`HybridTransformer.forward(1 token)` → `runLayersLocked` → 32 blocks. Each block: attn_norm RMSNorm → mixer (`deltaNetLayer` for 28 blocks, `fullAttentionLayer` for 8) → post_attention_norm RMSNorm → `denseMlp` (fused `denseMlpQ8` at seq==1). Final `output.weight`.

Per token ≈ 249 quantized GEMVs: 28 delta layers × 5 (`attn_qkv`, `attn_gate`, `ssm_alpha`, `ssm_beta`, `ssm_out`) + 8 attention × 4 (`q`,`k`,`v`,`o`) + 32 MLP × 3 (fused into one `denseMlpQ8`) + 1 output head. ~450 kernel launches/step.

## Implemented attempt (reverted)

**Hypothesis:** most of the 41% "other" host time comes from per-op H2D/D2D round-trips in the delta-net block (the 4 input GEMVs + conv + delta-rule + gated-silu + ssm_out each round-trip through host `float[]`), and fusing them device-resident (like the existing `denseMlpQ8`) would eliminate most of it.

**Change:** added `HybridKernels.deltaNetQ8` + `CudaBackend.deltaNetQ8` (4 GEMVs via `gemv_q8_0_warp`, `conv1d_batch_causal_silu`, `delta_rule_batch`, `rmsnorm_gated_silu`, `ssm_out` GEMV, all device-resident with host-side g/beta activation and conv-output tiled re-layout) and a seq==1 gate in `HybridTransformer.deltaNetLayer`.

**Evidence (kept/revert):** the fused path caused **GPU memory corruption** — the first decode step completed, then a subsequent block's `rmsNorm` `download` failed with `D2H copy failed: 1` (CUDA_ERROR_INVALID_VALUE), reproducibly (2/2). A/B control: with the gate disabled (`-Denr.deltaNetQ8=0`) the same test passed. Root cause of the corruption was not identified within the phase; the change was **reverted** and the clean state restored (MIMO gates 5/5 pass; full suite 469/469). No production code change remains.

## Redirected bottleneck (documented evidence)

The hypothesis was only partially correct. Even with **zero** host overhead the kernel floor is ~24.3 ms/step (`gemv_q8_0_warp` ~20.9 ms/step + other kernels ~3.4 ms/step), which is already above the 23.8 ms/step needed for 42 tok/s. Therefore:

1. **The Q8 GEMV kernel itself is the dominant, hard bottleneck** (86% of kernel time; ~380 GB/s effective vs the 722 GB/s D2D ceiling and Ollama's ≈660 GB/s on the same artifact). The warp-per-row kernel under-utilizes memory bandwidth.
2. Host overhead (18.4 ms/step) is secondary but real; it cannot alone reach the milestone.

Prior sessions already attempted `gemv_q8_0_warp` rewrites (u16 loads, 2-rows-per-warp, deep unroll) and reverted them as neutral/negative. No kernel change is currently in place.

### Additional kernel experiments (this phase, all reverted)

- **Occupancy probe** (`cuFuncGetAttribute`): `gemv_q8_0_warp` uses **27 registers/thread, 0 spill bytes, 0 shared** → already at full occupancy (64 warps/SM on sm_120). Occupancy is not the limiter.
- **32-lane coalesced rewrite** (one warp reads each Q8 block's 32 bytes in a single coalesced transaction, 4 independent accumulator chains): measured **2× slower** on every shape (4096² 0.057→0.083 ms; 12288×4096 0.117→0.203 ms; vocab head 1.99→4.12 ms). **Reverted** (bandwidth restored to baseline).

Conclusion: the warp-per-row 8-lane×4-element layout is well-tuned for this GPU; the Q8_0 34-byte block layout (quantised bytes at a 2-byte-aligned offset) prevents the 4-byte vectorized loads that would raise bandwidth toward the 722 GB/s ceiling. This is a fundamental format constraint, not a simple kernel defect.

## Status

- Fused delta-net device-resident block: **ATTEMPTED / REVERTED** (corruption; documented).
- Kernel-level GEMV bandwidth improvement: **NOT_IMPLEMENTED** (the actual remaining bottleneck).
- Numerical references preserved: **PASS** (2.193450927734375E-5, 3.0279159545898438E-5, greedy oracle; 5/5).
- Milestone 50% decode: **NOT_MET** (22.4 tok/s ≈ 27% of Ollama).

## Remaining work to reach parity

A fundamentally more bandwidth-efficient Q8 GEMV (vectorized multi-row/block-level accumulation to approach the D2D ceiling), plus device-resident delta-net/attention blocks once the corruption is root-caused. Both require kernel work + bit-exact numerical validation against the existing oracles.
