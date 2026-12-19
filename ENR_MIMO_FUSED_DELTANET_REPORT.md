# ENR MIMO Fused DeltaNet Report

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126`

## 1. What was implemented

Two device-resident fusions for the Gated DeltaNet layers (24 of 32 blocks), both gated by `-Denr.mimo.fusedDeltaNet` (default **true**):

1. **`deltaNetQ8Decode`** — the delta-net *mixer* (4 input projections + causal conv1d + q/k/v gather + delta-rule recurrent update + gated RMSNorm + ssm_out projection) in one device sequence.
2. **`deltaBlockQ8Decode`** — the *whole layer* (attention-norm + mixer + residual add + post-norm + fused SwiGLU MLP + residual add) in one device sequence.

New kernel: `qkv_gather` (pure index remap — broadcasts 16 key heads to 32 value heads, splits q/k/v from the conv output; no arithmetic, so bits are preserved).

## 2. Which launches / transfers / syncs were removed

Per delta-net layer (decode):

| | before (non-fused) | after (full-block) |
|---|---|---|
| host round-trips | 4 (rmsNorm + mixer + rmsNorm + MLP) | 1 (+1 tiny g/beta scalar) |
| explicit `cuCtxSynchronize` | 4 | 2 |
| host intermediate arrays | ~10 (`xn`, `qkv`, `z`, `alpha`, `beta`, `convOut`, `qExp`, `kExp`, `v`, `core`, `xn2`) | 0 (all device-resident) |
| kernel launches | 8 GEMV + 3 hybrid | 8 GEMV + 3 hybrid + 2 rmsnorm + 2 add (same work, different location) |

The *work* is identical — the same kernels, same shapes, same order — only the intermediate residency changed from host to device.

## 3. Correctness (measured, not assumed)

- **Bit-exactness vs the non-fused path:** a dedicated check runs the identical prefill + 64-step greedy decode through `fusedDeltaNet=true` and `false`, then compares all 248320 logits via `Float.floatToIntBits`. Result: **0 bit mismatches, max ULP 0** → `BIT_EXACT`.
- **CUDA-vs-CPU max logit diff:** `2.193450927734375E-5` (unchanged from the reference; the full-block fusion introduces no new arithmetic).
- **decode-vs-fresh-prefill:** `3.0279159545898438E-5` (unchanged).
- **Greedy oracle:** 5/5 reference tokens match.

## 4. State / lifecycle safety

- `qkv_gather` is a read-only remap (no state).
- Recurrent and conv state remain the existing **resident device buffers** (`residentStatePtr`), keyed by the host `state.recurrent[b]` / `state.conv[b]` identity and mutated in place on the default stream — identical to the pre-existing `deltaRuleBatch`/`causalConv1dBatch` behavior.
- Session isolation is unchanged: state arrays are per-`KVCache` in `HybridTransformer.State`; `releaseSession`/`releaseAllSessions` free the resident buffers.
- Multi-token prefill (`seq>1`) and the CPU backend are unaffected — the fused branch is strictly `seq==1 && hybridKernels!=null`.

## 5. Why it helped

The delta-net path is not DRAM-bandwidth-bound (`nvidia-smi dmon` showed `mem` ≈ 35% during decode) and GC is negligible (0–27 ms over 128 steps with `-Xmx12g`). The cost being removed was **host↔device round-trip latency** (synchronous copy + redundant fence per op), which the profiler attributed to `cuCtxSynchronize`/`cuMemcpyDtoH`/`cuMemcpyHtoD`. Keeping intermediates on the device removed ~3 round-trips + ~2 fences per layer.

## 6. Performance

| Configuration | profiled tok/s | `other` % | production tok/s (128-step) |
|---|---|---|---|
| baseline | 22.37 | 41.1 | 23.96 |
| delta-net fusion | 27.96 | 29.0 | 29.63 |
| full-block fusion | 30.36 | 22.1 | 32.49 |

Full-block fusion = **+35.7%** profiled / **+36%** production over baseline.

## 7. Remaining limitations

1. The g/beta activation is still a host scalar round-trip (double softplus/sigmoid); a device double-precision kernel would remove it (24×/token).
2. The residual stream is still host-resident (2×16 KB per layer).
3. Full-attention layers (8) are not fused (see execution graph §4).

## 8. Files modified

- `enr-compute-cuda/src/main/cuda/hybrid_kernels.cu` — added `qkv_gather`.
- `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java` — added `deltaNetQ8Decode`, `deltaBlockQ8Decode`, `fnQkvGather`, `softplus`/`sigmoid`.
- `enr-compute/src/main/java/ai/enr/compute/HybridKernels.java` — added interface methods.
- `enr-inference/src/main/java/ai/enr/inference/HybridTransformer.java` — added `fusedDeltaNet` flag, `deltaBlockDecode`, dispatch.
- `enr-compute-cuda/src/main/resources/ai/enr/compute/cuda/enr_hybrid_kernels.ptx` — regenerated.
