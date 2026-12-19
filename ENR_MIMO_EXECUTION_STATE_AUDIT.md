# ENR MIMO Execution State Audit

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126` (branch `master` @ `c7904bc`, uncommitted working tree)
**Hardware:** RTX 5070 Ti 16 GB GDDR7, sm_120, CUDA 13.2, driver 595.112.07 · **Runtime:** Java 25

## 1. Runtime configuration (verified)

| Item | Value |
|---|---|
| Active model artifact | `MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf` |
| Architecture family | `qwen35` (hybrid / Qwen3-Next style) |
| Executor | `HybridTransformer` (extends `Transformer`) |
| Backend | `CudaBackend` (single shared CUDA backend; one context, default stream `0L`) |
| Quantization | Q8_0 (all projection + MLP + output weights) |
| Model dimensions | 32 blocks, dModel=4096, dff=12288, vocab=248320, heads=16, kvHeads=4, headDim=256 |
| DeltaNet dims | numVHeads=32, numKHeads=16, headKDim=128, headVDim=128, valueDim=4096, convDim=8192, convKernel=4 |
| Full-attention schedule | `(b+1) % 4 == 0` → 8 full-attention layers, 24 delta-net layers |
| Active execution provider | `Q8_NATIVE` (float-exact `gemv_q8_0_warp`) — **default** |
| Selectable provider | `Q8_DP4A` (`-Denr.mimo.dp4a`/`ENR_MIMO_DP4A`, **off**, lossy) |
| Fused delta-net | `-Denr.mimo.fusedDeltaNet` (default **true**): mixer fusion + full-block fusion |
| CUDA streams | single default stream (stream `0L` everywhere); no per-session streams |
| Peak VRAM (Q8 model) | ~8.16 GB of 16 GB |

Verified no Ollama proxy / CPU fallback / alternate provider is involved: the benchmark uses `CudaBackend` directly and the MIMO CPU-fallback counters are empty.

## 2. Execution path summary

- `HybridTransformer.forward` → `runLayersLocked` (holds `executionLock`, a single `ReentrantLock` that serializes all sessions).
- Per layer: attention-norm RMSNorm → mixer (delta-net or full-attention) → residual add → post-attention RMSNorm → dense SwiGLU MLP → residual add.
- Final: output RMSNorm → `matmul("output.weight")` → logits (248320 floats downloaded to host for CPU sampling).

## 3. Implemented optimizations in this working tree

1. **DP4A Q8_0 provider** (`gemv_q8_0_dp4a` kernel + gated dispatch in `CudaBackend.matmulQuantized`). Lossy (CUDA-vs-CPU `0.0156`); measured neutral-to-worse on real tensors (memory-bound GEMV); remains gated off. Files: `prefill_kernels.cu`, `CudaBackend.java`.
2. **Fused delta-net mixer** (`deltaNetQ8Decode`): projections + conv + gather + delta rule + gated norm + output projection in one device-resident sequence. New `qkv_gather` kernel (pure index remap, bit-exact). Files: `hybrid_kernels.cu`, `CudaBackend.java`, `HybridKernels.java`, `HybridTransformer.java`.
3. **Fused full delta-net block** (`deltaBlockQ8Decode`): attention-norm + mixer + residual + post-norm + MLP + residual in one device-resident round trip (this audit's primary addition). Reuses `fnRmsnorm`, `fnAdd`, `fnSiluMul`, `fnGemvQ8_0Warp`, `fnConv1dBatch`, `fnQkvGather`, `fnDeltaRuleBatch`, `fnRmsnormGatedSilu` — all shared with the per-matrix path, hence bit-exact.

## 4. Preserved (not modified)

- `gemv_q8_0_warp` (exact reference kernel) — untouched.
- `denseMlpQ8` (existing fused MLP) — untouched; the full-block fusion calls the same GEMV/silu kernels directly.
- Llama (`GpuTransformer`), Qwen4, DeepSeek execution paths — untouched; shared `CudaBackend` additions are additive (new methods/kernel, no changed dispatch for other archs).
- `matmulQuantized` dispatch for non-MIMO quant types.

## 5. Working-tree modifications (current)

- Modified: `prefill_kernels.cu`, `CudaBackend.java`, `HybridKernels.java`, `HybridTransformer.java`, `hybrid_kernels.cu`, `enr_prefill_kernels.ptx`, `enr_hybrid_kernels.ptx`, plus report markdown.
- Untracked: all `ENR_*.md`/`.json`/`.csv` deliverables.
- No Git mutations performed (no commit/push/reset/clean/checkout/restore/stash).

## 6. Instrumentation

- Kernel profiler (`beginKernelProfile`/`endKernelProfile`) wraps each launch in CUDA events (`cuEventCreate`+`cuEventRecord` ×2 per launch); enabled only by `MimoDecodeProfileTest`. Measured cost ≈ 5–10% of decode in profiled runs (production runs do not enable it).
- JFR (`jdk.ExecutionSample`, `jdk.NativeMethodSample`, `jdk.GCPhaseParallel`) is emitted by `MimoDecodeProfileTest` for host-attribution.
