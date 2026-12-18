# ENR CUDA Performance Report — Remediation Iteration

**Date:** 2026-12-16  
**Repository:** `/home/petr/git/enr-221126`  
**GPU:** NVIDIA GeForce RTX 5070 Ti (16,303 MiB, driver 595.112.07, CUDA 13.2 reported)  
**PTX:** `enr_hybrid_kernels.ptx` regenerated for `sm_120` via `scripts/compile_hybrid_ptx.py`; prefill kernels in `enr_prefill_kernels.ptx`  
**Previous report preserved as:** `ENR_CUDA_PERFORMANCE_REPORT_PREVIOUS_2026-12-16.md`  
**Final benchmark evidence:** `ENR_FINAL_BENCHMARK.md`, `ENR_FINAL_BENCHMARK.json`

## 1. Executive Summary

This iteration targeted the remaining MIMO/Qwen35 memory, concurrency and long-context defects and hybrid execution overhead. The final build fixes the crash/OOM class and materially improves long-prompt execution, while remaining explicit about the performance gap to Ollama:

- MIMO live API prefill TTFT medians: 4.15 s, 6.04 s, 11.77 s, 23.93 s (0 errors).
- MIMO direct 4K/8K prefill completes (40.3 s / 55.0 s) with heap after GC 12.27/12.53 GB and no CPU fallbacks; previous 512-token OOM and 1024-token failure eliminated.
- Concurrent MIMO requests no longer SIGSEGV in `libcuda.so.1`; final concurrency 1/2/4 had 0 failures at both models.
- Llama CUDA path remains numerically equivalent to CPU (23 decode steps max |logit diff| ≤ 5.4e-5, all argmax match); Q8 MMA prefill drift bounded (real MIMO tensor seq=64 maxAbs=15.933, maxDiff=0.003675).
- Performance is not at parity: Llama ENR decode ~73–82% of Ollama server throughput; MIMO ENR decode ~5 tok/s vs ~85 tok/s Ollama; MIMO prefill TTFT ~16–29× slower.

## 2. Implemented CUDA/Runtime Changes

### 2.1 Host/device transfer staging (`CudaDriver`, `CudaBackend`)

- Added `cuMemHostAlloc`/`cuMemFreeHost` bindings and reusable pinned host staging buffer per operation path; removed per-copy confined `Arena` allocations that zero-filled host memory and dominated host-side latency.
- Added per-thread CUDA context binding cache and context binding on device-buffer free to reduce repeated driver overhead.

### 2.2 Q8_0 production prefill path

- `CudaBackend.matmulQuantized` selects tensor-core production path (`dequant_q8_0_to_f16` + `gemm_f16_mma`) when `seqLen >= 32`, `in % 64 == 0`, and scratch ≤512 MiB; smaller/untileable batches keep exact `gemv_q8_0_batch_exact`.
- Numerical evidence: synthetic `CudaBackendTest.quantizedQ8_0MmaPrefillMatchesCpuWithBoundedDrift` (seq=64, in=512, out=256) maxAbs=98.02, maxDiff=0.02876 (≤5e-3 relative bound); real MIMO `blk.0.attn_qkv.weight` Q8_0 (in=4096, out=8192, seq=64) maxAbs=15.933, maxDiff=0.003675. Production 512-token MIMO oracle had fallbacks `{}`.

### 2.3 Compact GQA hybrid attention and resident state/KV

- Added `hybrid_attention` CUDA kernel in `hybrid_kernels.cu` and regenerated `enr_hybrid_kernels.ptx` (sm_120). Reads compact KV instead of replicating K/V per head and avoids O(seq²) score/probability tensors; added resident KV/state device buffers (`residentKvPtr`, `residentStatePtr`) to avoid per-token DeltaNet state transfers.
- `HybridTransformer` invalidates/cleans resident buffers on session reset/release through existing lifecycle paths.

### 2.4 Fused Q8 dense MLP for long prefill

- Added fused `denseMlpQ8` device-resident gate/up/SwiGLU/down path used for `seq >= 16`; small prompts/decode keep original Q8 path.

### 2.5 Memory reclamation and safe concurrency

- `CudaBackend` float caching uses weak keys (`WeakHashMap` for `deviceCache`/`arraySeen`) with tracked cached float tensors/bytes and stale-device-buffer reclamation; avoids retaining per-request tensors and avoids unsafe mid-flight cache clearing.
- `HybridTransformer` serializes full CUDA forward with `ReentrantLock` and chunks large prompts at 512 tokens (`PREFILL_CHUNK_TOKENS`) so scratch stays bounded and GC can reclaim between chunks while KV/state carry across chunks. `Qwen4Transformer` and `DeepSeekTransformer` gained execution locks around native forward.

## 3. Measured CUDA/Numerical Evidence

| Test / harness | Result |
|---|---|
| `CudaBackendTest` (13 tests) | 0 failures; includes Q8 decode, Q8 exact batch, Q8 MMA prefill drift bound |
| `CudaHybridKernelTest` (4 tests in module) | 0 failures |
| `PrefillKernelsTest` (6 tests, real Llama) | tensor-core prefill Q4_K maxDiff=4.4167e-4 rel=2.048e-4; attention prefill maxDiff=2.98e-8 |
| `GpuTransformerCorrectnessTest` (real Llama) | 23 decode steps maxDiff 1.1e-5..5.4e-5, all argmax MATCH |
| `LlamaQualityRegressionTest` | 2 tests, 0 failures |
| `MiMoCudaOracleTest` | CUDA vs CPU prefill max|logit diff| = 2.19345e-5 |
| `MiMoCudaPathTest` | decode vs fresh prefill max|diff| = 3.02792e-5 |
| `MiMoHybridOracleTest` (3 tests) | 0 failures |
| `MiMoMemoryAndConcurrencyTest` (2 tests incl. real Q8 MMA) | 0 failures; 512 prefill 3772 ms; fallbacks={}; concurrent sessions argmax=248068 |
| Direct MIMO long-context (`MiMoLongContext` 4096/8192) | 4096 prefill 40,272 ms; 8192 prefill 54,967 ms; after-GC heap 12,274/12,530 MB; fallbacks={} |

## 4. Final Benchmark Compute/Throughput

### Llama 3.2 3B

| Target | O TTFT s | E TTFT s | E/O TTFT | E prefill ms | E prompt tok/s | O prompt tok/s | E/O prompt% |
|---|---|---|---|---|---|---|---|
| 32 | 0.0233 | 0.0579 | 248.8% | 49.10 | 1466.5 | 8060.3 | 18.2% |
| 128 | 0.0328 | 0.0744 | 226.7% | 63.59 | 2653.4 | 10598.3 | 25.0% |
| 512 | 0.0998 | 0.1419 | 142.2% | 127.60 | 4325.9 | 12190.2 | 35.5% |
| 1024 | 0.1734 | 0.2486 | 143.4% | 232.93 | 4567.9 | 13309.3 | 34.3% |
| 8192 | 1.2729 | 4.4013 | 345.8% | 4339.24 | 1897.2 | 13132.8 | 14.4% |
| 32768 | 7.5031 | 54.0902 | 720.9% | 53940.29 | 608.2 | 6835.3 | 8.9% |

### MIMO / Qwen35

| Target | O TTFT s | E TTFT s | E/O TTFT | E prefill ms | E prompt tok/s | O prompt tok/s | E/O prompt% |
|---|---|---|---|---|---|---|---|
| 512 | 0.2652 | 4.1535 | 1566.3% | 4141.28 | 127.0 | 2965.1 | 4.3% |
| 1024 | 0.3322 | 6.0415 | 1818.5% | 6024.88 | 172.1 | 4351.4 | 4.0% |
| 2048 | 0.4917 | 11.7671 | 2393.4% | 11739.73 | 175.6 | 5570.0 | 3.1% |
| 4096 | 0.8212 | 23.9303 | 2913.9% | 23898.76 | 171.9 | 6395.6 | 2.7% |

### Decode / concurrency summary

- Llama ENR/Ollama server decode ratios (full-length rows): 32: 81.9%, 128: 77.5%, 512: 72.8%, 1024: n/a.
- MIMO ENR/Ollama server decode ratios: 32: 7.1%, 128: 6.8%, 512: 5.8%.
- Concurrency aggregate throughput median (ENR vs Ollama): Llama level 4 = 180.6 vs 255.0 tok/s (70.8%); MIMO level 4 = 4.59 vs 65.26 tok/s.

## 5. Root-cause-to-fix Matrix

| Defect | Root cause | Fix | Evidence |
|---|---|---|---|
| MIMO 512-token prefill OOM / long-context failure | Retained/duplicated host and device tensors plus O(seq²) attention score allocation and per-op confined staging arenas | Weak-key device float cache + stale buffer reclamation; reusable pinned staging; compact `hybrid_attention`; chunked prefill (512); resident KV/state | Live 512/1024/2048/4096 prefill 0 errors; direct 8K completed; heap used stable ~12–12.5 GB after GC |
| MIMO concurrent SIGSEGV in libcuda | Unserialized concurrent native CUDA access from Java threads | `ReentrantLock` around hybrid forward (and Qwen4/DeepSeek forward); existing sync preserved | Final concurrency 1/2/4, 0 failures; direct 2-thread argmax matched |
| Q8 compute dominated warp-kernel latency on long prefill | Q8 matmul used batch GEMV exact path even for long prefill | Tensor-core Q8 MMA path for seq≥32, in%64==0, scratch≤512MiB; exact path retained for small shapes | Q8 MMA drift bounded; 512 prefill 3.77–4.15 s vs previous OOM; all quantized tests pass |
| Host transfer / launch overhead | Per-copy confined arena zero-fill and repeated context binds | Pinned reusable host staging (`cuMemHostAlloc`), per-thread context cache | 512 prefill 3.77 s direct / 4.15 s API; long-context 4K/8K complete |
| Hybrid attention memory traffic | Replicated K/V per query head and per-token state copies | Compact GQA `hybrid_attention` kernel + resident KV/state buffers | CUDA/CPU match 2.19e-5; 4K/8K long-context complete |

## 6. Residual Performance Limitations

- MIMO decode remains ~5 tok/s vs Ollama ~85 tok/s due to per-op driver/transfer overhead and per-token kernel efficiency; real gap, not hidden by fallback.
- Llama long-context prefill still lags Ollama by ~1.42× at 512 tokens and ~7.21× at 32K TTFT; Llama decode ~73–82% of Ollama server throughput.
- MIMO weights remain resident in Java heap via `QuantStore` (~9.5 GB live baseline; total live heap ~12 GB with KV/CUDA structures), so low `-Xmx` cannot load MIMO; heap increase was not used as a leak fix.
- Qwen4 ENR real generation works but first content ~31 s; Ollama cannot load Qwen4.
- DeepSeek legacy layout remains explicitly unsupported by ENR (`MLA_LEGACY_KV_B`); no compatible split-layout artifact locally.

## 7. CUDA Performance Verdict

- **Correctness/numerical:** VERIFIED (bounded drift, CPU/CUDA comparisons, Q8 MMA, hybrid oracle).
- **Memory safety / long-context stability:** VERIFIED up to 8K direct and 4K live API; no OOM, no CPU fallback.
- **Concurrency safety:** VERIFIED (no native crash; serialized GPU execution).
- **Performance parity with Ollama:** NOT VERIFIED / NOT MET; improvements implemented but MIMO decode and long-context prefill remain substantially slower.
