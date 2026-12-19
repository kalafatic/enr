# ENR MIMO Synchronization Analysis

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126`

## 1. `cuCtxSynchronize` call sites (all in `CudaBackend`)

| Method | Purpose | Class | Followed by |
|---|---|---|---|
| `endKernelProfile` | finalize profiling events | instrumentation (5) | `cuEventElapsedTime` queries |
| `denseMlpQ8` | fence before result download | redundant (3) | blocking `cuMemcpyDtoH` |
| `deltaNetQ8Decode` (×2) | fence before alpha/beta and before y download | redundant (3) | blocking `cuMemcpyDtoH` |
| `deltaBlockQ8Decode` (×2) | fence before g/beta and before x_new download | redundant (3) | blocking `cuMemcpyDtoH` |
| `attentionHybrid` | fence before flat download | redundant (3) | blocking `cuMemcpyDtoH` |
| `deltaRuleBatch` | fence before output download | redundant (3) | blocking `cuMemcpyDtoH` |
| `causalConv1dBatch` | fence before output download | redundant (3) | blocking `cuMemcpyDtoH` |
| `gatedRmsNormSilu` | fence before in-place core download | redundant (3) | blocking `cuMemcpyDtoH` |
| `gatedRmsNormSigmoid` | fence before in-place core download | redundant (3) | blocking `cuMemcpyDtoH` |
| `partialRopeHalf` | fence before in-place x download | redundant (3) | blocking `cuMemcpyDtoH` |
| `sigmoidMul` | fence before in-place x download | redundant (3) | blocking `cuMemcpyDtoH` |
| `swiGlu` | fence before output download | redundant (3) | blocking `cuMemcpyDtoH` |
| `mlaDecode` | fence before output download | redundant (3) | blocking `cuMemcpyDtoH` |

## 2. Classification

- **(1) Required for correctness:** none of these — every fence is immediately followed by a *synchronous* `cuMemcpyDtoH` (`download`/`downloadFloats`), which itself blocks until the default-stream work (including the preceding kernel) completes.
- **(3) Required only for CPU consumption of GPU results:** every hybrid-op fence. The `cuMemcpyDtoH` that follows already provides the ordering, so the explicit `cuCtxSynchronize` is redundant.
- **(4) Required because of resource reuse:** none — resident buffers (recurrent state, conv state, KV cache) are mutated by kernels and re-read by later kernels on the *same* default stream, so stream ordering suffices; there is no host read of a resident buffer between launches that would need a fence.
- **(5) Required by instrumentation:** `endKernelProfile` only (and it is off in production).
- **(6/7/8) Unnecessary global / incorrect stream / lifecycle:** none observed. All work is on the single default stream `0L`.

## 3. Wall-clock impact (measured, not assumed)

The fences are **redundant but not free-looking**: profiler native samples attribute ~41–52% of main-thread CPU time to `cuCtxSynchronize`. However, removing a fence does **not** reduce wall-clock by that share, because the following synchronous `cuMemcpyDtoH` then absorbs the same kernel-completion wait. The true host cost is the **synchronous copy latency**, not the fence itself.

The material reduction therefore came from **removing whole round-trips** (fusion), not from deleting fences:

| Configuration | `other_ms` (64 steps) | `other` % |
|---|---|---|
| baseline | 1176.7 | 41.1 |
| delta-net fusion | 664.9 | 29.0 |
| full-block fusion | 465.0 | 22.1 |

## 4. What was deliberately NOT done

- Did not replace `cuCtxSynchronize` with an immediately-waited event on the same CPU thread (that only relocates the wait).
- Did not convert synchronous copies to asynchronous copies, because the receiving host code consumes the result immediately (see §6).
- Did not remove the `endKernelProfile` fence (required for correct event-elapsed-time reads).

## 5. Future elimination (evidence-based, not yet implemented)

The remaining `other` (22.1%) is dominated by the synchronous H2D/D2H of the residual stream (2×16 KB per block), the full-attention layers (~11 round-trips × 8), and the g/beta scalar round-trip (24×/token). Eliminating these requires:

1. A **device-resident residual stream** across the whole forward pass (the residual never needs to be on the host during generation; only the final logits do). This removes ~2×32 round-trips/token.
2. **Full-attention fusion** with a double-precision per-head RMSNorm kernel (to preserve the `HybridOps.rmsNorm` double accumulation bit-for-bit).
3. A **device double softplus/sigmoid** for g/beta (remove the 24×/token scalar round-trip).

Each is bounded by the same correctness discipline applied to the delta-net fusion (bit-exact vs the per-matrix path).
