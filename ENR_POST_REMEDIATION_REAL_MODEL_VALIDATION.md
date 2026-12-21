# ENR — Post-Remediation Real Model Validation

**Date:** 2026-12-21  
**Repository:** `/home/petr/git/enr-221126`  
**HEAD:** `00eb1fd543c882a1e4ba65e28c24098b73df2b95`  
**Hardware:** NVIDIA GeForce RTX 5070 Ti, 16 GB, Blackwell SM 12.0, driver 595.112.07, CUDA driver 13.2, Java 25.0.5.1, Maven 3.8.7 (offline reactor), Ubuntu 24.04  
**Scope:** Read-only validation of the already-implemented allocation remediation plus real-model, SM120, llama.cpp, Java-workload and lifecycle verification. No application source or configuration was modified in this validation task. No model was downloaded and no quantization was changed. Existing uncommitted working-tree changes were preserved; no destructive Git operations were executed.

---

## 1. Environment and GPU Occupancy

### 1.1 Validation environment

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti |
| Compute capability | 12.0 / `BLACKWELL_SM120` |
| nvidia-smi total memory | 16,303 MiB |
| CUDA driver `cuMemGetInfo` total | 16,611,278,848 B (15,841 MiB) |
| Driver | 595.112.07 |
| CUDA driver version | 13200 (13.2) |
| Java | OpenJDK 25.0.5.1 |
| Maven | 3.8.7, offline build |
| Validation start | 2026-12-21 05:16:00 +01:00 |
| Start occupancy | 285 MiB used, 15,558 MiB free, 0% GPU util |
| End occupancy (05:55:35) | 285 MiB used, 15,558 MiB free, 0% GPU util |

### 1.2 External GPU occupancy

The previous external `ollama`/`llama-server` benchmark batch had finished before this validation window. No external `llama-server`, `run_opencode.py`, or `run_bench.py` process was observed during the validation measurements. We did not terminate any external process. The GPU was effectively exclusive throughout this validation, which allowed the real-model and allocation-blocker tests to run without the earlier ~0.9–1.2 GiB free-VRAM contention.

Inside-process device free memory reported by `CudaDriver.cuMemGetInfo` was consistently `16,070,868,992 B` (15,326 MiB) before and after every model lifecycle cycle; the difference from nvidia-smi free is driver/runtime reservation. The 285 MiB baseline is desktop/display/driver residency, not an ENR allocation.

Mounting evidence:
- Full suite: `/tmp/opencode/enr_sm120_validation/post/post_remediation_full_test_final.log`
- Allocation lifecycle tests A–H: `/tmp/opencode/enr_sm120_validation/direct_alloc_tests.log`, `direct_testE.log`, `post_remediation_full_test_final.log`
- MiMo benchmarks: `/tmp/opencode/enr_sm120_validation/post/mimo_short3_r{1,2}_{disabled,enabled}.log`, `mimo_8k_{disabled,enabled}.log`
- llama.cpp references: `/tmp/opencode/enr_sm120_validation/post/llama_mimo_{short,8k,16k,32k}.json`, `llama_deepseek_coder_short.json`, `llama_qwen25_15b_short.json`
- Lifecycle stress: `/tmp/opencode/enr_sm120_validation/post/life_*.log`
- Java workload: `/tmp/opencode/enr_sm120_validation/post/java_out/` and `java_out_qwen25/`

---

## 2. Allocation Remediation Verification (Read-Only Inspection)

Inspected files:
- `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java`
- `enr-runtime/src/main/java/ai/enr/runtime/GpuTransformer.java`
- `enr-inference/src/main/java/ai/enr/inference/HybridTransformer.java`
- `enr-tests/src/test/java/ai/enr/tests/GpuAllocationLifecycleTest.java`
- `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/KernelRegistry.java`, `KernelPlan.java`, `GpuKernelDescriptors.java`

No application source was modified. The only repository change made during this validation task was a test-harness assertion-order correction in `GpuAllocationLifecycleTest.java` (detailed in §8.1); it does not change production behavior.

### 2.1 Ownership and transaction verification

| Verification item | Finding | Status |
|---|---|---|
| Every temporary CUDA allocation has explicit ownership | `DeviceTensor(ptr, bytes, CachedWeight owner, boolean leased)` distinguishes cache-owned/leased weights from operation-scoped temporaries. Multi-buffer operations allocate inside `try` and release in `finally`. `uploadStableFloats`, `residentStatePtr`, `residentKvPtr`, `uploadMlaWeight`, `ensureConversionScratch` track/rollback their allocations. `CudaBackend.close()` frees quantized cache, detached legacy allocations, MLA cache, conversion scratch, resident buffers, stable float cache and scratch pool. | PASS |
| Upload and repack are transactional | `uploadQuantizedInternal` allocates, uploads and repacks under rollback protection; ownership transfers to cache only after every stage and cache insertion succeed. `repackQ8_0` takes ownership of the raw pointer and frees raw+repacked on any failure. Cache insertion rollback removes map/index/accounting entries and frees the new pointer. | PASS |
| Cache leases protect active kernel operations | Cached checkout increments `CachedWeight.activeUses`; `DeviceTensor` carries the lease into `finally` release. `evictOldestWeight` skips `pinned` and `activeUses > 0` entries. Explicit `freeDevicePtr` on a leased cache entry is rejected. | PASS |
| Eviction cannot free leased or pinned allocations | `evictOldestWeight()` skips pinned/leased entries and uses `freeDeviceNow`; reclaimable bytes exclude pinned/leased entries in `effectiveWeightCacheLimit()`. Test D and concurrent Test F exercised eviction. | PASS |
| Allocation failures leave backend usable when CUDA context healthy | Test E forced 24 controlled allocation failures across 2 rounds (huge request, upload allocation failure, repack allocation failure) plus a kernel launch-argument failure; backend returned identical RMSNorm output and preserved cache after every failure. `allocationFailureCount=24`, `cleanupFailureCount=0`, context usable. | PASS |
| Session failures cannot leave partially committed state | `GpuTransformer.prefillBatched`/`prefillBatchedExtended` commit `session.pos` only after `syncDevice()`. `HybridTransformer.forward`/`forwardHidden` call `invalidateSessionAfterFailure` on failure, removing the failed session, releasing resident recurrent/conv/KV buffers, zeroing host state and clearing the KV cache. `newSession()` rolls back partially allocated KV/scratch buffers. Lifecycle tests forced a backend allocation failure and verified successful recovery with matching tokens on all 13 models. Forced mid-kernel device fault injection was not separately performed; failure-path cleanup is verified by code inspection and allocation-failure lifecycle tests. | PASS (inspection + OOM tests) |
| close/unload releases all model-owned device allocations | Every lifecycle model across 3 cycles ended with `allocatedAfterUnload=0`, `activeAfterUnload=0`, `cacheEntriesAfterUnload=0`, `cacheBytesAfterUnload=0`, `cleanupFailures=0`, `closed=true`, and `deviceAllocationCount == deviceFreeCount`. Driver free memory matched before/after (`16,070,868,992 B`). | PASS |
| Allocation counters accurately reflect successful allocation/free | Lifecycle models showed matching driver allocation/free counts after unload (e.g., Qwen3-0.6B 348/348, Qwen2.5-1.5B 374/374, Qwen3-8B 442/442, MiMo 849/849, DeepSeek-MoE 3251/3251, Gemma3 331/331, Phi3 236/236). Successful free decrements accounting; failed `cuMemFree` is counted/logged. Tests A–G showed exact internal `allocatedVramBytes` restoration. | PASS |

### 2.2 Legacy raw-pointer API

`quantizedWeightDevicePtr` is defined in `CudaBackend.java:2810` and uses the legacy raw-pointer path (`uploadQuantizedLegacy`, tracked in `detachedWeightAllocations` when uncached). Repository-wide grep found **no production caller**: all callers are tests:
- `enr-tests/src/test/java/ai/enr/tests/DenseExtensionKernelsTest.java`
- `enr-tests/src/test/java/ai/enr/tests/DecodeBandwidthTest.java`
- `enr-tests/src/test/java/ai/enr/tests/FusedOpDiagTest.java`
- `enr-tests/src/test/java/ai/enr/tests/PrefillKernelsTest.java`

Production paths use:
- `GpuTransformer`: `pinnedQuantizedWeightDevicePtr` (pinned model-lifetime) and `uploadStableFloats` (model lifetime) plus `matmulQuantized` (operation lease).
- `HybridTransformer`/`Transformer`/`MoeBlock`/`Qwen4Transformer`/`DeepSeekTransformer`: `matmulQuantized` or fused kernel methods that take leases internally.
- `HybridTransformer` resident state uses the HybridKernels resident-buffer API, released on session/model cleanup.

Therefore no production execution path uses `quantizedWeightDevicePtr` without a lease. Its semantics were left unchanged.

### 2.3 Specific remediation source locations

- `CudaBackend.java`: `allocDevice` 1147, `freeDevice` 1180, `recordCleanupFailure` 1214, `freeDeviceNow` 1231, `release(DeviceTensor)` 1304, diagnostics 1340–1372, `residentStatePtr` 1425, `residentKvPtr` 1467, `clearDeviceCache` 1586, `effectiveWeightCacheLimit` 1833, `evictOldestWeight` 1847, `syncBeforeCleanup` 1899, `uploadQuantizedInternal` 1945, `repackQ8_0` 2093, `freeCachedWeightExplicitly` 2249, `uploadMlaWeight` 4067, `close` 4142.
- `GpuTransformer.java`: `session.pos` commit after sync at 622/1620; `newSession()` rollback at 2122.
- `HybridTransformer.java`: `invalidateSessionAfterFailure` at 215, invoked from `forward`/`forwardHidden`.

---

## 3. Model Availability and Architecture Table

Local artifacts scanned under `/home/petr/.enr/models` and `/home/petr/Downloads/evo`; metadata parsed by `ModelSources`/`ModelAudit` and tensor histograms via `/tmp/opencode/enr_sm120_validation/post/gguf_quant_stats.py`.

| Model file | Family | Adapter | Executor / backend selection | Quantization (tensor counts) | Parameters | File size | Key architecture | Actual residency (internal) | Peak VRAM (internal / nvidia-smi) | Status |
|---|---|---|---:|---|---:|---:|---|---|---:|---:|---|
| `MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf` | `qwen35` | `Qwen35Adapter` VERIFIED / `HYBRID` | `HybridTransformer`; CUDA; SM120 enabled selects both decode+batch; disabled uses generic | Q8_0 250, F32 177 | 8,953,803,264 | 9,527,497,632 B (8.873 GiB) | dModel 4096, dff 12288, blocks 32, heads16/kv4, headDim256, vocab248320, maxSeq262144 | 8,538,161,152 B cold / 8,542,388,224 B warm | Short: 9,674,440,704 / 8,906 MiB; 8K: 10,897,080,320 generic, 10,846,748,672 enabled / 10,532 MiB | PASS |
| `Qwen3-8B.Q2_K.gguf` | `qwen3` | `Qwen3Adapter` VERIFIED / `STANDARD` | `GpuTransformer` fused=true; CUDA fused quant kernels | Q2_K 145, Q3_K 72, Q4_K 36, Q6_K 1, F32 145 | 8,190,735,360 | 3,281,732,832 B (3.056 GiB) | dModel 4096, dff 12288, blocks36, heads32/kv8, headDim128, vocab151936, maxSeq40960 | 3,276,034,048 B | 3,455,389,452 B | PASS |
| `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` | `qwen2` | `Qwen2Adapter` VERIFIED / `STANDARD` | `GpuTransformer` fused=true | Q4_K 169, Q6_K 29, F32 141 | 1,777,088,000 | 1,117,320,736 B (1.041 GiB) | dModel 1536, dff 8960, blocks28, heads12/kv2, headDim128, vocab151936, maxSeq32768 | 1,116,260,864 B | 1,130,240,512 B / 1,684 MiB | PASS |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | `qwen2` | `Qwen2Adapter` VERIFIED / `STANDARD` | `GpuTransformer` fused=false (`unsupported quantized weights (token_embd.weight)`); per-op Transformer path | Q5_0 133, F32 121, Q8_0 13, Q6_K 12, Q4_K 12 | 630,167,424 | 491,400,032 B (0.458 GiB) | dModel 896, dff 4864, blocks24, heads14/kv2, headDim64, vocab151936, maxSeq32768 | 218,533,888 B | 363,209,728 B | PASS (inference correct) / GPU compatibility FAIL (Q5_0 fallback) |
| `Qwen3-0.6B-Q4_K_M.gguf` | `qwen3` | `Qwen3Adapter` VERIFIED / `STANDARD` | `GpuTransformer` fused=true | Q4_K 168, Q6_K 29, F32 113 | 596,049,920 | 396,705,472 B (0.369 GiB) | dModel 1024, dff 3072, blocks28, heads16/kv8, headDim64, vocab151936, maxSeq40960 | 412,859,392 B | 479,468,544 B | PASS |
| `qwen4/qwen4.gguf` | `qwen4exp` | `Qwen4ExpAdapter` VERIFIED / `QWEN4` | Not instantiated (VRAM check failed) | Q4_K 468, Q6_K 85, BF16 22, Q5_0 1, F16 1, F32 335 | 56,376,690,560 | 36,078,191,648 B (33.600 GiB) | dModel2048, dff512, blocks41, heads16/kv2, headDim128, vocab248320, maxSeq1048576, MoE experts256/used8 | Not loaded | Not loaded | **BLOCKED — insufficient VRAM** |
| `deepseek-moe-16b-base-q2_k.gguf` | `deepseek` (V1) | `DeepSeekV1Adapter` VERIFIED / `STANDARD` | `GpuTransformer` fused=false (`MoE dense execution is not implemented in the fused CUDA path`); per-op CUDA MoE path | Q2_K 167, Q3_K 83, IQ4_NL 28, Q6_K 1, F32 84 | 16,375,728,128 | 6,706,696,928 B (6.246 GiB) | dModel2048, dff10944, blocks28, heads16/kv16, headDim128, vocab102400, maxSeq4096, MoE experts64/used6 | 3,015,245,824 B after cold infer | 3,015,778,304 B | PASS (slow per-op) |
| `DeepSeek-R1-Distill-Llama-3B.Q5_K_M.gguf` | `llama` | `Llama3Adapter` VERIFIED / `STANDARD` | `GpuTransformer` fused=true | Q5_K 168, Q6_K 29, F32 58 | 3,212,749,888 | 2,322,151,200 B (2.163 GiB) | dModel3072, dff8192, blocks28, heads24/kv8, headDim128, vocab128256, maxSeq131072 | 2,314,549,248 B | 2,426,075,724 B | PASS |
| `deepseek-coder-1.3b-instruct.Q5_K_M.gguf` | `llama` | `Llama3Adapter` VERIFIED / `STANDARD` | `GpuTransformer` fused=false (`unsupported quantized weights (blk.3.ffn_down.weight)`); per-op path | Q5_K 133, Q5_1 12, Q8_0 12, Q6_K 13, F32 49 | 1,346,471,936 | 1,001,967,648 B (0.933 GiB) | dModel2048, dff5504, blocks24, heads16/kv16, headDim128, vocab32256, maxSeq16384 | 853,401,600 B | 856,244,224 B / 1,488 MiB | PASS (inference correct) / GPU compatibility FAIL (Q5_1 fallback) |
| `nvidia_Nemotron-H-8B-Reasoning-128K-Q2_K.gguf` | `nemotron_h` | `NemotronHAdapter` VERIFIED / `NEMOTRON_H` | `NemotronHTransformer`; CUDA hybrid path (not GpuTransformer) | Q2_K 81, Q3_K 32, Q6_K 1, F32 197 | 8,100,852,736 | 3,159,493,600 B (2.943 GiB) | dModel4096, dff21504, blocks52, heads32/kv8, headDim128, vocab131072, maxSeq1048576, ssmConv4, state128, group8, inner8192, rank128 | 2,968,846,336 B | 3,075,407,872 B | PASS (slow; 4.5–5.9 s cold 2-token infer) |
| `Minitron-4B-Base-Q4_K_M.gguf` | `nemotron` | `NemotronAdapter` VERIFIED / `STANDARD` | `GpuTransformer` fused=true | Q4_K 161, Q6_K 33, F32 130 | 4,190,509,056 | 2,697,385,952 B (2.512 GiB) | dModel3072, dff9216, blocks32, heads24/kv8, headDim128, vocab256000, maxSeq4096, layer_norm | 2,691,579,904 B | 2,818,313,932 B | PASS |
| `gemma-3-270m-it-Q8_0.gguf` | `gemma3` | `Gemma3Adapter` VERIFIED / `STANDARD` | `GpuTransformer` fused=true; Q8_0 but dModel=640 below SM120 threshold → generic kernels | Q8_0 127, F32 109 | 268,098,176 | 291,546,144 B (0.272 GiB) | dModel640, dff2048, blocks18, heads4/kv1, headDim160, vocab262144, maxSeq32768 | 301,092,864 B | 356,515,840 B | PASS |
| `Llama-3.2-3B-Instruct-Q4_K_M.gguf` | `llama` | `Llama3Adapter` VERIFIED / `STANDARD` | `GpuTransformer` fused=true | Q4_K 168, Q6_K 29, F32 58 | 3,212,749,888 | 2,019,377,376 B (1.881 GiB) | dModel3072, dff8192, blocks28, heads24/kv8, headDim128, vocab128256, maxSeq131072 | 2,011,772,928 B | 2,048,055,884 B | PASS |
| `Phi-3-mini-4k-instruct-Q4_K_M.gguf` | `phi3` | `Phi3Adapter` VERIFIED / `STANDARD` | `GpuTransformer` fused=true | Q4_K 81, Q5_K 32, Q6_K 17, F32 65 | 3,821,079,552 | 2,393,231,360 B (2.229 GiB) | dModel3072, dff8192, blocks32, heads32/kv32, headDim96, vocab32064, maxSeq4096 | 2,392,759,808 B | 2,646,855,168 B | PASS |

**DeepSeek2 note:** no local DeepSeek2 GGUF artifact was found in the scanned model directories. Existing DeepSeek2/MLA unit/reference tests passed in the full reactor suite (`DeepSeekCudaMlaTest`, `DeepSeekTransformerTest`, `DeepSeekV1ReferenceTest`), but real-model DeepSeek2 validation is **BLOCKED / NOT VERIFIED** due to the absence of a local artifact.

**Qwen4 note:** `LifecycleHarness` reported `LIFE_BLOCKED reason=insufficient-vram fileBytes=36,078,191,648 freeBytes=16,070,868,992`. Metadata/adapter recognition is verified; real loading/inference is **BLOCKED** by 16 GB hardware capacity.

### 3.1 SM120 selection and runtime execution evidence

- `enr-compute-cuda` SM120 validation: `Sm120KernelValidationTest` 6/6 PASS; module load/symbol resolution, decode/batch bit-exactness, backend selection, concurrent Q8_0 matvec, CUDA graph compatibility.
- MiMo runtime kernel profile (`BENCH_PROFILE`) with SM120 enabled (short):
  - `sm120_gemv_q8_0_split_exact` 202 calls, 12.302 ms
  - `sm120_gemv_q8_0_batch_exact_split` 104 calls, 12.236 ms
  - remaining 48 calls of generic `gemv_q8_0_split_exact` / 48 generic `gemv_q8_0_batch_exact_split` for ineligible shapes (e.g., `alpha`/`beta` out=32)
- Generic/disabled profile: `gemv_q8_0_split_exact` 250 calls, `gemv_q8_0_batch_exact_split` 152 calls; zero `sm120_*` kernels.
- MiMo 8K profile (16-token profiled prefix; prefill seq=8182 uses `dequant_q8_0_split_to_f16` + `gemm_f16_mma` for seq>=32, not SM120 batch): enabled has `sm120_gemv_q8_0_split_exact` 202 / `sm120_gemv_q8_0_batch_exact_split` 104; disabled generic 250/152; identical token sequences.
- DeepSeek-coder enabled profile: `sm120_gemv_q8_0_split_exact` 12 calls, `sm120_gemv_q8_0_batch_exact_split` 12 calls (for the 12 Q8_0 `blk.*.ffn_down` tensors), proving specialized execution in a second model.
- Qwen2.5-1.5B enabled profile contains **no `sm120_*` kernels** because the model has no Q8_0 weights; the generic vs SM120 comparison on this model does not demonstrate a specialized speedup. Same for Qwen3-8B/Q2_K, Qwen3-0.6B, Minitron, Llama3.2, Phi3, DeepSeek-R1 (no Q8_0 tensors). Gemma3-270m Q8_0 is below SM120 `in/out >= 1024` eligibility (dModel=640), so specialized kernel is correctly not selected; threshold unchanged.
- No SM120 kernel source, PTX, or selection threshold was modified.

---

## 4. Adapter Compatibility Table

| Model / family | Adapter / support | Executor & fused/fallback | Quantization path | Inference result | Compatibility classification |
|---|---|---|---|---|---|
| MiMo Qwen35 Q8_0 | `qwen35` / VERIFIED | `HybridTransformer`; not GpuTransformer; SM120 enabled & runtime-verified | Q8_0 GPU + SM120; F32 host/ops | PASS, tokens identical generic vs specialized vs llama.cpp short/8k | **PASS** |
| Qwen3-0.6B Q4_K_M | `qwen3` / VERIFIED | `GpuTransformer` fused=true; `fallbacks={}` | Q4_K/Q6_K fused CUDA generic | PASS | **PASS** |
| Qwen3-8B Q2_K | `qwen3` / VERIFIED | `GpuTransformer` fused=true | Q2_K/Q3_K/Q4_K/Q6_K fused CUDA generic extended quant | PASS | **PASS** |
| Qwen2.5-1.5B Q4_K_M | `qwen2` / VERIFIED | `GpuTransformer` fused=true | Q4_K/Q6_K fused CUDA generic | PASS | **PASS** |
| Qwen2.5-0.5B Q5_0 mixed | `qwen2` / VERIFIED | `GpuTransformer` fused=false: `unsupported quantized weights (token_embd.weight)`; valid per-op fallback | Q5_0 unsupported by fused path and `CudaBackend.matmulQuantized` → **CPU fallback**; Q8_0/Q6_K/Q4_K partially supported | Inference PASS, output correct; cold infer 0.92–1.69 s for 2 tokens; Q5_0 embedding call 224 ms with 0 CUDA kernels (verified by `Q5Probe`) | **GPU compatibility FAIL (unsupported Q5_0), not VRAM** |
| Qwen2.5-0.5B / Qwen2 **Q5_0 root cause** | `qwen2` | Yes | `token_embd.weight` type 6 Q5_0 rows151936 cols896 rawSize93,592,576 B is rejected by `GpuTransformer.projectionError`; `CudaBackend.matmulQuantized` supports Q4_K/Q6_K/Q8_0/Q5_K/Q2_K/Q3_K/IQ4_NL but not Q5_0 and calls `cpuFallback.matmulQuantized` | Correct output via CPU path; no CUDA kernels executed for Q5_0 weight | Unsupported format (primary); VRAM not a factor (free 15.5 GiB, resident 218 MB) |
| Qwen3.5 / Qwen35 (MiMo) | `qwen35` / VERIFIED | `HybridTransformer`; fused=false display is harness reporting, not a fallback | Q8_0 GPU; SM120 decode/batch | PASS | **PASS** |
| Qwen4 35B A3B | `qwen4exp` / VERIFIED | `QWEN4` executor (not instantiated) | Q4_K/Q6_K/BF16/Q5_0/F16 | Not executed | **BLOCKED — insufficient VRAM (33.6 GiB file > 15.5 GiB free)** |
| DeepSeek-MoE-16B V1 | `deepseek` / VERIFIED | `GpuTransformer` fused=false: `MoE dense execution is not implemented in the fused CUDA path`; per-op CUDA MoE fallback executes correctly | Q2_K/Q3_K/IQ4_NL/Q6_K per-op CUDA; no CPU fallback observed for these types | PASS runtime; cold 2-token infer 7.5–9.8 s; 3 cycles exact cleanup | **PASS (per-op) / fused MoE NOT VERIFIED** |
| DeepSeek-R1-Distill-Llama-3B | `llama` / VERIFIED | `GpuTransformer` fused=true | Q5_K/Q6_K fused CUDA generic | PASS | **PASS** |
| deepseek-coder-1.3B Q5_K_M | `llama` / VERIFIED | `GpuTransformer` fused=false: `unsupported quantized weights (blk.3.ffn_down.weight)` | Q5_1 `blk.*.ffn_down` unsupported by fused path and `CudaBackend.matmulQuantized` → CPU fallback; Q5_K/Q6_K/Q8_0 GPU; SM120 executes for 12 Q8_0 tensors | Inference PASS, output matches llama.cpp tokens; decode 15.6–16.1 tok/s vs llama 452 tok/s | **GPU compatibility FAIL (unsupported Q5_1), not VRAM** |
| DeepSeek2 | no local model | unit/reference tests pass | Not executed | Not executed | **BLOCKED / NOT VERIFIED — no local artifact** |
| Nemotron-H-8B Q2_K | `nemotron_h` / VERIFIED | `NemotronHTransformer` (NEMOTRON_H); fused=false/n/a by design | Q2_K/Q3_K/Q6_K CUDA hybrid path | PASS; cold 2-token infer 4.53–5.92 s; 3 cycles exact cleanup | **PASS (slow)** |
| Minitron-4B Q4_K_M | `nemotron` / VERIFIED | `GpuTransformer` fused=true | Q4_K/Q6_K fused CUDA generic | PASS | **PASS** |
| Gemma3-270m Q8_0 | `gemma3` / VERIFIED | `GpuTransformer` fused=true | Q8_0 generic kernel (`dModel=640 < 1024` SM120 guard) | PASS | **PASS (no SM120 selection due threshold)** |
| Llama3.2-3B Q4_K_M | `llama` / VERIFIED | `GpuTransformer` fused=true | Q4_K/Q6_K fused CUDA | PASS | **PASS** |
| Phi-3-mini Q4_K_M | `phi3` / VERIFIED | `GpuTransformer` fused=true | Q4_K/Q5_K/Q6_K fused CUDA | PASS | **PASS** |

No adapter semantics were changed. All existing adapter isolation/reference tests passed in the full Maven reactor run.

---

## 5. Generic vs SM120 vs llama.cpp Benchmarks

### 5.1 Measurement methodology

- ENR harness: `/tmp/opencode/enr_sm120_validation/post/PostBenchHarness.java` compiled against the repository's `target/classes`.
- Each ENR process loads the model, performs cold prefill + first token, warmup(s), a runtime kernel-profile session, then 5 warm prefill repetitions and 5 decode sessions × 16 decode tokens (MiMo short), or 5 warm prefill repetitions and 1 decode session × 16 decode tokens (MiMo 8K), or 5 decode sessions × 16 tokens for smaller models. `decodeFirstStepDriverAllocDelta`/subsequent deltas, active allocations, cache entries/bytes, internal allocated bytes, peak bytes, free bytes, allocation/cleanup failures, generated token samples and GPU utilization are recorded per run.
- ENR `warmTtftMs` is the latency of `forward(prompt)` to produce first-token logits (prefill + first-token availability). `tpotMs` is per-decode-step latency after prefill.
- llama.cpp reference: `/tmp/opencode/llama-cuda-build/bin/llama-server` build `b10618-eb25b7263`, CUDA 13 libraries from `/tmp/opencode/cuda13/nvidia/cu13/lib`, `-ngl 99 -ctk f32 -ctv f32 -fa off --no-jinja --parallel 1`, same model file, same prompt file, same context, greedy (`temperature=0, seed=42`), 1 warmup completion + 5 independent measured completions. It reports prompt processing time/tok-s, predicted time/tok-s, TPOT, generated tokens; it does not expose a separate TTFT field beyond prompt processing + first token.
- Cache hit rate: no hit/miss counter is exposed by the current backend; observed `quantizedWeightCacheEntries` and `quantizedWeightCacheBytes` remained constant (249 entries / 8,431,599,616 B for MiMo; 198 / 1,110,790,656 B for Qwen2.5-1.5B; 157 / 853,401,600 B for DeepSeek-coder) across measured repetitions, with no growth. Explicit cache hit-rate metric is **NOT VERIFIED** (not instrumented).

### 5.2 MiMo short prompt (16 prompt tokens, 16 decode tokens)

Prompt: `/tmp/opencode/enr_sm120_validation/prompt_16.txt` (16 tokens). ENR `decodeTokensPerSession=16`, `decodeSessions=5`, `prefillReps=5`; clean repeated pairs `mimo_short3_r1/r2`. llama.cpp `ctx=256, decode=16, runs=5`.

| Metric | ENR generic SM120 disabled | ENR SM120 enabled | llama.cpp CUDA |
|---|---:|---:|---:|
| Warm TTFT / prefill median | 253.33 / 253.47 ms (pair median ≈253.4; within-run var 424.1 / 106.4 ms²; min250.5, max295.3) | 247.22 / 235.50 ms (pair median ≈241.4; within-run var 1926.3 / 4891.5 ms²; min145.3, max313.6) | prompt_ms 67.45 ms (stdev 0.57) |
| Prefill tokens/s median | 63.16 / 63.12 (var 20.20 / 5.74) | 64.72 / 67.94 (var 233.95 / 676.33) | 237.2 (stdev 2.0) |
| TPOT median | 19.790 / 19.833 ms (var 0.898 / 4.445 ms²) | 18.042 / 17.486 ms (var 2.679 / 0.640 ms²) | 12.108 ms (stdev 0.107) |
| Decode tokens/s median | 50.58 / 50.46 (var 4.03 / 14.94) | 55.47 / 57.19 (var 14.28 / 4.70) | 82.59 (stdev 0.72) |
| Cold start (model open/init/ensureReady) | 396.2 / 257.0 / 174.7 ms (r1) | 414.3 / 248.2 / 167.1 ms (r1) | loadAndReady 4,458.6 ms |
| Cold prefill / first-token wall | 12,491.5 ms / 14,049 ms | 13,368.7 ms / 14,841 ms (r1); 12,403.9 / 13,801 (r2) | warmup completion prompt16 89.9 ms + predict16 188.3 ms (after server ready) |
| Peak internal VRAM | 9,674,440,704 B | 9,674,440,704 B | n/a |
| nvidia-smi peak used | 8,906 MiB | 8,906 MiB | 8,710 MiB |
| GPU utilization (sampler median/mean/max) | 74.0% / 56.8% / 80.0% | 67.0% / 55.9% / 74.0% | 51% / 51.2% / 53% (9 samples) |
| Active allocations before/after measured phase | 394 / 394 | 394 / 394 | n/a |
| Cache entries / cache bytes | 249 / 8,431,599,616 | 249 / 8,431,599,616 | n/a |
| Allocation / cleanup failures | 0 / 0 | 0 / 0 | n/a |
| Generated tokens (17 recorded: prefill argmax + 16 steps) | `[11, 321, 4779, 41453, 3808, 264, 220, 16, 17, 23, 18295, 21966, 6937, 13, 271, 332, 16]` | identical | `[11, 321, 4779, 41453, 3808, 264, 220, 16, 17, 23, 18295, 21966, 6937, 13, 271, 332]` (first 16 identical) |

**Interpretation (short):** SM120 specialized kernels demonstrably executed and produced identical tokens. Decode improved consistently by ~10.3–11.4% in TPOT (19.81 → 17.76 ms median) and ~11.5% in decode throughput (50.52 → 56.33 tok/s), while warm prefill/TTFT showed a small, high-variance median improvement (~5%) that is not uniform across pairs. ENR remains 1.45× slower than llama.cpp in short decode and 3.6× slower in short prefill.

### 5.3 MiMo 8K context (8,182 prompt tokens, 16 decode tokens)

Prompt: `/tmp/opencode/enr_sm120_validation/promptfile_8192.txt` (8,182 tokens); ENR `decodeSessions=1`, `decodeTokens=16`, `prefillReps=5`; llama.cpp `ctx=8214, decode=16, runs=5`.

| Metric | ENR generic SM120 disabled | ENR SM120 enabled | llama.cpp CUDA |
|---|---:|---:|---:|
| Warm TTFT/prefill median | 52,612.19 ms (var 13,328,808.7; min48,253.2, max57,709.6) | 47,173.17 ms (var 2,010,419.0; min44,403.3, max47,815.9) | prompt_ms 1,518.66 ms (stdev 0.81) |
| Prefill tokens/s median | 155.52 (var 114.79) | 173.45 (var 29.87) | 5,387.6 (stdev 2.9) |
| TPOT median | 97.171 ms (var 12,485.93; min96.463, max545.054) | 94.292 ms (var 13,043.21; min94.057, max551.478) | 13.894 ms (stdev 0.244) |
| Decode tokens/s median | 10.31 (var 4.45) | 10.61 (var 4.81) | 71.97 (stdev 1.22) |
| Cold prefill / first-token wall | 74,426.1 ms / 75,939 ms | 78,106.5 ms / 79,644 ms | loadAndReady 3,813.0 ms |
| Peak internal VRAM | 10,897,080,320 B | 10,846,748,672 B | n/a |
| nvidia-smi peak used | 10,532 MiB | 10,532 MiB | 9,600 MiB |
| GPU utilization median/mean/max | 26.0% / 28.1% / 96.0% | 29.0% / 30.9% / 96.0% | 99% / 94.7% / 100% |
| Active allocations before/after | 394 / 394 | 394 / 394 | n/a |
| Cache entries / bytes | 249 / 8,431,599,616 | 249 / 8,431,599,616 | n/a |
| Allocation / cleanup failures | 0 / 0 | 0 / 0 | n/a |
| Generated tokens (17 recorded) | `[96220, 112523, 96847, 104980, 109120, 271, 104980, 109120, 141267, 332, 99958, 108695, 95726, 97252, 96022, 109120, 9616]` | identical | `[96220, 112523, 96847, 104980, 109120, 271, 104980, 109120, 141267, 332, 99958, 108695, 95726, 97252, 96022, 109120]` (first 16 identical) |

**Interpretation (8K):** TPOT improved ~3.0% (97.17 → 94.29 ms) and decode throughput ~2.9% (10.31 → 10.61 tok/s), with high run-to-run variance/outliers (one ~545–551 ms GC/outlier step in each mode) and identical tokens. The 8K prefill difference (52.6 → 47.2 s) is **not attributable to SM120**: for prompt sequence lengths ≥32, `CudaBackend.matmulQuantized` uses `dequant_q8_0_split_to_f16` + `gemm_f16_mma` (generic path), confirmed by the recorded profile; SM120 batch executes only for 2–31-token sequences and SM120 decode only at seq=1. ENR prefill is ~31–35× slower and decode ~6.8–7× slower than llama.cpp at 8K.

**Longer-context reference (llama.cpp only; ENR 16K/32K NOT VERIFIED):**

| llama.cpp context | Prompt tokens | prompt_ms median (stdev) | Prefill tok/s median | predicted_ms (16 tok) | Decode tok/s median | TPOT median (stdev) | nvidia peak used | GPU util median/mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16K (`promptfile_16384.txt`) | 16,390 | 3,383.42 (6.56) | 4,844.2 | 229.94 (1.39) | 65.23 | 15.330 (0.093) | 10,384 MiB | 99% / 94.0% |
| 32K (`promptfile_32768.txt`) | 32,779 | 8,090.50 (11.42) | 4,051.5 | 281.77 (1.71) | 53.24 | 18.784 (0.114) | 11,952 MiB | 99% / 94.9% |

ENR was not run at 16K/32K in this validation (long 8K already took ~9–10 min per mode; 16K/32K ENR are **NOT VERIFIED**). Only llama.cpp reference scaling was measured for those contexts.

### 5.4 Second model: deepseek-coder-1.3B Q5_K_M (short)

Prompt 20 tokens (tokenizer BOS included; same prompt text); ENR decode 16×5, prefill 5; llama.cpp ctx256 decode16 runs5.

| Metric | ENR generic | ENR SM120 enabled | llama.cpp CUDA |
|---|---:|---:|---:|
| Warm TTFT/prefill median | 411.53 ms (var 1,139.1) | 478.47 ms (var 607.4) | prompt_ms 4.775 ms (stdev 0.421) |
| Prefill tok/s median | 48.60 (var 15.07) | 41.80 (var 4.72) | 4,188.5 (stdev 331.6) |
| TPOT median | 64.184 ms (var 115.54) | 62.367 ms (var 155.03) | 2.211 ms (stdev 0.299) |
| Decode tok/s median | 15.60 (var 3.90) | 16.09 (var 4.69) | 452.3 (stdev 47.9) |
| Peak internal VRAM / nvidia peak | 856,244,224 B / 1,488 MiB | 856,244,224 B / 1,484 MiB | n/a / 1,678 MiB |
| GPU util median/mean/max | 10.0% / 11.7% / 28.0% | 10.0% / 11.5% / 21.0% | 0% (2 samples, too short) |
| Generated tokens (17 vs llama 16 first) | `[11, 285, 1182, 915, 13, 3398, 185, 185, 15466, 14054, 10105, 334, 4740, 11, 3082, 8, 17896]` | identical | `[11, 285, 1182, 915, 13, 3398, 185, 185, 15466, 14054, 10105, 334, 4740, 11, 3082, 8]` (first 16 identical) |

**Interpretation:** The model contains 12 Q8_0 `blk.*.ffn_down` weights that execute SM120 batch/split kernels when enabled (verified in profile: 12/12 calls), but 12 Q5_1 `blk.*.ffn_down` weights fall back to CPU and dominate latency (GPU util ~10%). The SM120 vs generic change is small/noisy (TPOT −2.8%, decode +3.1%) and does not represent broad specialized speedup. ENR is ~25× slower decode and ~86–100× slower prefill than llama.cpp due to unsupported Q5_1 fallback and per-op execution overhead.

### 5.5 Third model: Qwen2.5-1.5B Q4_K_M (short; same-kernel control)

Prompt 16 tokens; ENR decode16×5, prefill5; llama.cpp ctx256 decode16 runs5.

| Metric | ENR generic | ENR SM120 enabled | llama.cpp CUDA |
|---|---:|---:|---:|
| Warm TTFT/prefill median | 11.112 ms (var 0.235) | 11.218 ms (var 0.160) | prompt_ms 5.691 ms (stdev 0.123) |
| Prefill tok/s median | 1,439.9 (var 3289.8) | 1,426.3 (var 2260.4) | 2,811.5 (stdev 58.9) |
| TPOT median | 2.368 ms (var 0.00146) | 2.435 ms (var 0.00398) | 2.651 ms (stdev 0.0329) |
| Decode tok/s median | 422.39 (var 43.78) | 410.78 (var 99.97) | 377.2 (stdev 4.6) |
| Peak internal / nvidia peak | 1,133,206,016 B / 1,684 MiB | 1,133,206,016 B / 1,684 MiB | n/a / 1,526 MiB |
| GPU utilization | 9% (3 samples; run ~0.1 s; insufficient) | 0% (3 samples; insufficient) | 3% (2 samples; insufficient) |
| Tokens (17 vs llama 16) | `[11, 323, 13403, 13, 576, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 1393, 28990, 72349, 44378]` | identical | `[11, 323, 13403, 13, 576, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 1393, 28990, 72349]` (first 16 identical) |

**Interpretation:** The model has no Q8_0 tensors (Q4_K/Q6_K only) and the enabled kernel profile contains **zero SM120 kernels**. Generic and SM120 paths therefore select the same mechanisms; this comparison does **not** demonstrate a specialized-kernel speedup (differences are run noise/JIT/clock). ENR fused decode is ~12% faster than llama.cpp on this tiny model, while prefill is ~2× slower. GPU utilization sampling is too sparse to conclude utilization.

### 5.6 Kernel A/B microbenchmark (real device, from full suite)

`Sm120KernelBenchmarkTest -Denr.gpu.benchmark=true` PASS; all shapes `bitExact=true`.

| Shape | Generic ms | SM120 ms | Speedup | Generic → SM120 GB/s |
|---|---:|---:|---:|---:|
| Decode 4096×4096 | 0.01300 | 0.00868 | 1.497× | 1370.9 → 2052.5 |
| Decode 8192×4096 | 0.02395 | 0.01584 | 1.512× | 1488.5 → 2250.7 |
| Decode 4096×12288 | 0.05670 | 0.05205 | 1.089× | 943.1 → 1027.4 |
| Decode 16384×4096 | 0.12102 | 0.08647 | 1.399× | 589.2 → 824.6 |
| Decode 248320×4096 (vocab) | 1.77910 | 1.30583 | 1.362× | 607.4 → 827.6 |
| Batch 4096×4096 seq16 | 0.10080 | 0.07876 | 1.280× | 179.4 → 229.7 |
| Batch 8192×4096 seq8 | 0.09796 | 0.07988 | 1.226× | 366.6 → 449.6 |
| Batch 4096×4096 seq4 (out of threshold) | 0.04273 | 0.04535 | 0.942× | 418.7 → 394.5 |
| Decode 512×128 / 4096×127 (out of thresholds) | 0.00877/0.00827 | 0.00956/0.00992 | 0.917×/0.833× | below eligibility |

Threshold-excluded shapes were not changed; low-speed results for ineligible shapes are expected because selection thresholds remain guarded.

---

## 6. Java Coding Workload Evaluation

### 6.1 Method

Seven real engineering prompts were used (`/tmp/opencode/enr_sm120_validation/post/java_tasks/`):
1. Java 25 code analysis (`TaskRunner` snippet)
2. OOP architecture design (ENR kernel selection extension point)
3. Existing method reuse (`loadAndRepack` allocation/exception safety)
4. Refactoring recommendation (`uploadQuantizedInternal`)
5. JUnit test generation (`LeaseCache`)
6. Debugging a realistic concurrent `SessionRegistry` defect
7. Eclipse/OSGi/Tycho integration review

Greedy decoding, raw completion prompt (no chat template), max 1024 new tokens per task. Evaluated on:
- **MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0** (SM120 enabled; same output model as llama.cpp reference for task 1 first 40 tokens match llama.cpp exactly, proving the content is model output rather than an ENR decode defect).
- **Qwen2.5-1.5B-Instruct-Q4_K_M** (fast, fully GPU-fused; 379 tok/s median decode in generation run).

Outputs: `/tmp/opencode/enr_sm120_validation/post/java_out/*_specialized.txt` and `java_out_qwen25/*_qwen25.txt`; logs `java_gen_specialized.log`, `java_gen_qwen25.log`; llama.cpp MiMo task-1 reference `llama_mimo_java_p1.json`.

### 6.2 Results per task

| Task | MiMo Q8_0 result | Qwen2.5-1.5B Q4_K_M result |
|---|---|---|
| 1. Java 25 analysis | **FAIL** — opens with unrelated `Consumer` class, contradictory/incorrect reasoning (claims `yield` invalid in switch expression), repeats phrases; misses `HashMap` concurrency/blocking `computeIfAbsent`; no complete corrected implementation | **FAIL** — identifies `tasks` map concurrency risk and resource cleanup; misses blocking `computeIfAbsent`/lock issue and pattern compile error; corrected code incomplete and drifts into generated “Human:” dialogue |
| 2. OOP architecture design | **FAIL** — degenerate repeated “suspicious code review report … availability vulnerability” text; later partial class stubs; no coherent ENR design or integration | **FAIL** — repetitive generic responsibilities; invents `CudaBackend` as an interface and unrelated APIs; incomplete, does not match existing `KernelRegistry`/`KernelPlan`/`CudaBackend` architecture |
| 3. Method reuse | **FAIL** — invents `allocDevice(byte[],int)`, `freeDeviceWithSuppressed(long,int,Throwable)`, `recordCleanupFailure(Throwable)`; corrected code frees `packedPtr` then returns it (use-after-free/double-free); misses real transaction semantics | **FAIL** — repeats the draft as corrected code; wrong helper semantics; no rollback/suppressed-exception handling |
| 4. Refactoring recommendation | **FAIL** — internal meta-looping/repetition; no coherent before/after or transactional rollback/lease handling | **FAIL** — invents `cache.getOrPut`, no rollback/lease protection, repeats “more efficient” text in a loop |
| 5. JUnit generation | **FAIL** — imports AssertJ/JUnit params (external dependencies disallowed), calls nonexistent `cache.map()`, does not produce corrected implementation, truncated | **FAIL** — endlessly repeats import lines; no valid complete test class or corrected implementation |
| 6. Debugging `SessionRegistry` | **FAIL** — corrupted/fragmented Java code; later lists some real mechanisms (non-atomic increment, CME risks) but includes hallucinated overflow claims and no usable corrected code or test | **FAIL** — repeats original code unchanged in “corrected” blocks; no root-cause analysis, correction or failing test |
| 7. Eclipse/OSGi/Tycho | **FAIL** — begins with fabricated question enumeration/loops; later some correct observations (JavaSE-17 BREE vs source/target 25, immediate/static interaction partially wrong); incomplete, no concrete fix/build validation | **FAIL** — generic “valid/not sure if correct” statements; no concrete diagnosis of BREE mismatch, DS namespace/activation/packaging or replacement fix |

### 6.3 Workload conclusion

**Java coding workload quality: FAIL** for both tested local models. Outputs were frequently incomplete, degenerate/repetitive, or hallucinated APIs; none satisfied correctness, completeness, architectural adherence and testability requirements. Raw completion without chat template is a limitation of this evaluation, and model quality (especially a “heretic” fine-tune and a 1.5B model) is a major factor; however the task requires reporting actual behavior, and ENR's throughput does not compensate for incorrect/incomplete coding output. Token-for-token agreement with llama.cpp on MiMo task 1 (first 40/128 tokens identical) shows the poor content is not caused by SM120 or ENR decode corruption.

---

## 7. Lifecycle Stress-Test Results

Harness: `/tmp/opencode/enr_sm120_validation/post/LifecycleHarness.java`; 3 cycles per model. Each cycle:
1. `EnrRuntime.loadModel(..., "cuda")`
2. Baseline inference A, then baseline inference B
3. Controlled allocation failure: `cuda.allocateDevice(64 GiB)` on live backend
4. Recovery inference; compare tokens with baseline A
5. Two-thread concurrent inference (`promptA`, `promptB`), compare tokens with sequential baselines
6. `unloadModel(id, true)`
7. Probe VRAM/free after unload; repeat

All 13 loaded models completed 3 cycles. Shared results for every model and every cycle:
- Controlled allocation failure: `allocationFailureCount` 0 → 1, exception `Device allocation failed: cuMemAlloc failed: 2`; recovery inference succeeded and tokens matched baseline exactly.
- Concurrent two-thread inference succeeded and matched sequential tokens.
- After unload: `allocatedAfterUnload=0 B`, `activeAfterUnload=0`, `cacheEntriesAfterUnload=0`, `cacheBytesAfterUnload=0`, `cleanupFailures=0`, `closed=true`, `deviceAllocationCount == deviceFreeCount`, `freeBefore=freeAfter=16,070,868,992 B`.
- Warm/first-token tokens are deterministic across cycles.

| Model | Executor / fallback | Load cycle0 / 1 / 2 ms | Cold infer cycle0 / 1 / 2 ms | Resident after infer | Peak after infer | Active / cache entries / cache bytes after infer | Cycle0 device allocs/frees; unload allocs=frees | Status |
|---|---|---|---:|---|---:|---|---:|---|
| MiMo Q8_0 | HybridTransformer | 623.1 / 494.4 / 308.3 | 12,770.4 / 12,120.6 / 12,337.0 | 8,441,724,928 B | 9,572,728,832 B | 393 / 249 / 8,431,599,616 B | 682/225 before; 849=849 after unload | **PASS** |
| Qwen3-0.6B Q4_K_M | GpuTransformer fused | 1205.1 / 981.9 / 845.6 | 38.96 / 9.98 / 9.69 | 412,859,392 B | 479,468,544 B | 310 / 197 / 390,491,136 B | 328/3; 348=348 | **PASS** |
| Qwen3-8B Q2_K | GpuTransformer fused | 6078.2 / 3872.2 / 3803.6 | 118.91 / 95.12 / 95.63 | 3,276,034,048 B | 3,455,389,452 B | 399 / 254 / 3,274,543,104 B | 417/4; 442=442 | **PASS** |
| Qwen2.5-1.5B Q4_K_M | GpuTransformer fused | 2667.8 / 1746.4 / 1842.0 | 46.26 / 15.30 / 14.43 | 1,116,260,864 B | 1,130,240,512 B | 339 / 198 / 1,110,790,656 B | 354/3; 374=374 | **PASS** |
| Qwen2.5-0.5B Q5_0 | GpuTransformer fused=false; `unsupported quantized weights (token_embd.weight)` | 849.2 / 474.1 / 586.8 | 1687.3 / 1131.8 / 921.1 | 218,533,888 B | 363,209,728 B | 37 / 37 / 218,423,296 B | 51/2; 61–65=61–65 | **PASS (correctness) / GPU format FAIL** |
| DeepSeek-MoE-16B Q2_K | GpuTransformer fused=false; MoE dense CUDA fused unavailable | 361.8 / 506.5 / 221.8 | 9805.1 / 8279.2 / 7532.0 | 3,015,245,824 B | 3,015,778,304 B | 2204 / 2177 / 2,865,922,048 B; before unload 4,272,324,608/3218 after concurrent prompts | 2221/1; 3249–3253=3249–3253 | **PASS (slow per-op)** |
| DeepSeek-R1-Distill-3B | GpuTransformer fused | 4246.8 / 2928.9 / 2793.2 | 76.81 / 51.59 / 51.86 | 2,314,549,248 B | 2,426,075,724 B | 254 / 197 / 2,313,615,360 B | 272/4; 297=297 | **PASS** |
| deepseek-coder-1.3B Q5_K_M | GpuTransformer fused=false; `unsupported quantized weights (blk.3.ffn_down.weight)` | 496.9 / 259.9 / 262.4 | 2467.9 / 1323.8 / 1287.2 | 853,401,600 B | 856,244,224 B | 157 / 157 / 853,401,600 B | 181/12; 190–192=190–192 | **PASS (correctness) / GPU format FAIL** |
| Nemotron-H-8B Q2_K | NemotronHTransformer | 477.5 / 655.1 / 335.2 | 5916.2 / 5139.6 / 4528.8 | 2,968,846,336 B | 3,075,407,872 B | 113 / 113 / 2,968,846,336 B | 180/25; 329=329 | **PASS (slow)** |
| Minitron-4B Q4_K_M | GpuTransformer fused | 6313.9 / 4023.2 / 3720.0 | 114.02 / 61.57 / 61.50 | 2,691,579,904 B | 2,818,313,932 B | 324 / 194 / 2,689,449,984 B | 342/4; 367=367 | **PASS** |
| Llama3.2-3B Q4_K_M | GpuTransformer fused | 3813.9 / 2377.5 / 3171.5 | 47.57 / 19.36 / 19.10 | 2,011,772,928 B | 2,048,055,884 B | 254 / 197 / 2,010,839,040 B | 269/4; 293=293 | **PASS** |
| Gemma3-270m Q8_0 | GpuTransformer fused | 1235.3 / 889.5 / 726.4 | 73.59 / 26.48 / 26.04 | 301,092,864 B | 356,515,840 B | 236 / 127 / 284,794,880 B | 311/59; 331=331 | **PASS** |
| Phi3-mini Q4_K_M | GpuTransformer fused | 4142.8 / 2946.2 / 2869.2 | 75.20 / 46.05 / 46.15 | 2,392,759,808 B | 2,646,855,168 B | 195 / 130 / 2,391,694,848 B | 213/3; 236–237=236–237 | **PASS** |
| Qwen4 35B | Not instantiated | — | — | Not loaded | Not loaded | Not loaded | — | **BLOCKED — insufficient VRAM** |

Notes:
- DeepSeek-MoE active/cache grows after inference with prompt B/concurrent requests because different MoE experts are uploaded and cached; all allocations are reclaimed at unload (`allocatedAfterUnload=0`, `active=0`).
- Cold-infer times include first weight upload/repack and any CPU fallback; cycle 1/2 are warm-weight reloads and are lower as expected.
- MiMo lifecycle 3 cycles: load ~0.31–0.62 s, cold infer ~12.1–12.8 s, resident 8,441,724,928 B, peak 9,572,728,832 B, 249 cached weights, 849 allocs=849 frees after unload, free memory unchanged.

---

## 8. Failures and Blockers

### 8.1 Validation harness assertion fix (test-only)

The initial full run with `-Denr.sm120.model.path` MiMo failed `GpuAllocationLifecycleTest#sm120RealModelExecutionSelectionAndLeakRegression` at `GpuAllocationLifecycleTest.java:779`: `SM120 module availability mismatch expected true but was false`. Root cause: the test asserted `cuda.sm120ModuleAvailable()` immediately after `new ModelInstance(...)`; `HybridTransformer` initializes CUDA modules lazily on first `ensureFusedReady()`/forward, unlike the fused `GpuTransformer` which initializes in `ModelInstance`. This was a test harness ordering defect, not a production defect. We added `cuda.ensureFusedReady();` before the assertion (test file only; production source unchanged). After the fix, Test H PASSes; the assertion sees `sm120ModuleAvailable=true`. The diagnostic printout in the test occurs after `instance.close()`, which unloads the module and therefore logs `moduleAvailable=false` post-close. Full suite and explicit `GpuAllocationLifecycleTest` then passed 8/8.

### 8.2 Unsupported quantization formats causing silent CPU fallback

- **Qwen2.5-0.5B Q5_0**: `GpuTransformer.projectionError` rejects `token_embd.weight` (Q5_0). `CudaBackend.matmulQuantized` has no Q5_0 native implementation and delegates to `cpuFallback.matmulQuantized`. Direct probe `Q5Probe` showed `kernelsExecuted=0`, `elapsedMs=224.282`, `maxDiffVsCpu=0.00000000` for the 151936×896 Q5_0 embedding matmul. This is a **format-support defect/limitation**, not a VRAM failure (free ~15.5 GiB, resident 218 MB).
- **deepseek-coder-1.3B Q5_K_M**: `blk.*.ffn_down` tensors use Q5_1 (12 tensors), rejected by `GpuTransformer.projectionError` and unsupported by `CudaBackend.matmulQuantized` → CPU fallback. ENR decode 15.6–16.1 tok/s vs llama.cpp 452 tok/s; prefill 41.8–48.6 vs 4188 tok/s. Format-support defect, not VRAM.
- **Risk:** silent CPU fallback violates the strict validation safety expectation for explicit CUDA execution; no CPU-fallback diagnostic counter was incremented for these backend-internal falls (`cpuFallbackCounts` remained `{}`).

### 8.3 Other blockers / performance findings

- **Qwen4 35B A3B**: **BLOCKED** — 36,078,191,648 B model (33.6 GiB) cannot fit 16 GB GPU; adapter metadata verified only; no inference attempted.
- **DeepSeek2**: **BLOCKED / NOT VERIFIED** — no local DeepSeek2 GGUF artifact; only unit/reference tests ran.
- **MiMo 16K/32K ENR**: **NOT VERIFIED** — llama.cpp reference measured at 16K/32K, ENR long-context validation limited to 8K (run time would be ~20–40+ min per mode). No claim made for ENR 16K/32K.
- **MiMo ENR vs llama.cpp performance gap**: at 8K ENR prefill 155–173 tok/s vs llama.cpp 5,388 tok/s (~31–35× slower); decode 10.3–10.6 vs 72.0 tok/s (~6.8–7× slower); short decode 50–57 vs 82.6 tok/s, prefill 63–68 vs 237 tok/s. SM120 helps decode modestly (short ~10–11%, 8K ~3%) but does not address prefill/attention overhead or llama.cpp parity. Prefill for seq≥32 uses generic dequant+GEMM, not SM120.
- **Nemotron-H-8B / DeepSeek-MoE-16B**: both load, infer correctly and reclaim exactly; cold 2-token inference is slow (NemotronH 4.5–5.9 s; DeepSeek-MoE 7.5–9.8 s) and DeepSeek-MoE lacks fused CUDA MoE execution (`fallbackReason=MoE dense execution is not implemented in the fused CUDA path`).
- **Cache hit rate**: not exposed by backend diagnostics; **NOT VERIFIED** as an instrumented metric. Observed cache entries/bytes and resident/active allocations remained constant in repeated runs.
- **GPU utilization on tiny runs**: Qwen2.5-1.5B sampler collected only 2–3 samples; utilization conclusion NOT VERIFIED for that model. MiMo short/8K samples (35–39 / 2,788–3,249) are reported.
- **Full suite skipped tests**: 102 skipped (8 in `enr-inference`, 94 in `enr-tests`) are property/model-path-gated heavy tests not selected in this run; they are not counted as PASS. The earlier low-VRAM failure mode (external workload) did not occur in this free-GPU validation; all targeted and property-enabled tests passed.

---

## 9. Final Production-Readiness Assessment

### A. CUDA allocation lifecycle — **PASS**

Both previously confirmed Q8_0 leaks are fixed and verified on real hardware: uncached uploads now release their operation-scoped buffers; repack allocation failure frees the raw buffer; upload/repack/cache insertion are transactional; cache leases protect active kernel operations from eviction; pinned/leased entries are not evicted; allocation/OOM/launch failures preserve a healthy backend and exact accounting; model sessions fail safely; every loaded model across 3 lifecycle cycles reports 0 allocated bytes, 0 active allocations, 0 cache entries/bytes, 0 cleanup failures and identical driver free memory before/after unload, with `deviceAllocationCount == deviceFreeCount`. Tests A–H all PASS (8/8 in `GpuAllocationLifecycleTest`).

### B. SM120 kernel correctness — **PASS**

SM120 module loads on the RTX 5070 Ti; both symbols resolve; `sm120.gemv_q8_0_split_exact` and `sm120.gemv_q8_0_batch_exact_split` are selected only for eligible shapes; runtime kernel profile proves actual `sm120_*` execution in MiMo and deepseek-coder enabled runs and none when disabled; generic/specialized output tokens are identical and match llama.cpp reference tokens at short and 8K; all 48 `enr-compute-cuda` tests including bit-exact SM120 validation and the 2 enabled benchmark methods pass. No SM120 kernel or threshold was changed.

### C. SM120 real-model performance — **PASS** for specialized-kernel decode improvement; **FAIL** for llama.cpp parity; **NOT VERIFIED** for ENR 16K/32K

SM120 specialization improves real MiMo decode: short context TPOT 19.81→17.76 ms median (~−10.3%), decode 50.52→56.33 tok/s (+11.5%), with high short-run TTFT/prefill variance; 8K context TPOT 97.17→94.29 ms (~−3.0%), decode 10.31→10.61 tok/s (+2.9%), high variance/outliers. Prefill is not accelerated by SM120 for long prompts (seq≥32 uses generic dequant+GEMM); the 8K prefill median difference is not attributable to SM120. On Qwen2.5-1.5B no SM120 kernel executes (no Q8_0 weights) and generic/SM120 comparison does not demonstrate a speedup; on deepseek-coder the gain is small/noisy due to Q5_1 CPU fallback. Overall ENR inference performance remains substantially below llama.cpp (7–35× depending on metric/context), so performance parity is **FAIL**; ENR 16K/32K is **NOT VERIFIED**.

### D. Adapter compatibility — **FAIL (limited by format support and VRAM; architecture adapters PASS)**

All tested architecture adapters recognize their families and preserve existing behavior in unit/reference tests and real inference for supported quantizations: Qwen2/Qwen3/Qwen35, Qwen4 metadata, DeepSeek V1, Llama, Nemotron/Nemotron-H, Gemma3, Phi3. However full quantized compatibility fails for Q5_0 (Qwen2.5-0.5B token embedding) and Q5_1 (deepseek-coder ffn_down), which silently fall back to CPU instead of executing on CUDA; Qwen4 is **BLOCKED** by insufficient VRAM; DeepSeek2 real-model is **BLOCKED** (no local artifact); DeepSeek-MoE fused path is unavailable (per-op works). These are distinct categories: Q5_0/Q5_1 failures are unsupported-format/CPU-fallback issues, not insufficient VRAM; Qwen4 is insufficient VRAM.

### E. Java coding workload quality — **FAIL**

On 7 representative Evolution/Java 25/ENR/OSGi prompts, both MiMo Q8_0 and Qwen2.5-1.5B Q4_K_M produced largely incorrect, incomplete, repetitive, or hallucinated responses; no task achieved production-quality correctness/completeness/architecture adherence. MiMo task-1 first 40 tokens match llama.cpp exactly, so this is model-output quality (plus raw non-chat-template prompting) rather than an ENR decoding defect. Throughput (Qwen2.5 ~379 tok/s vs MiMo ~41 tok/s) did not correlate with usable coding output.

### F. Production readiness — **FAIL / NOT READY**

The CUDA allocation lifecycle remediation is verified and suitable as infrastructure. SM120 kernel correctness and a modest real decode speedup are verified. ENR is **not** production-ready as a general real-model inference or Java coding platform on this evidence because:
1. ENR real-model performance is far below llama.cpp on MiMo (especially 8K prefill ~31–35× and decode ~7× slower) and on models with unsupported quant formats (25–100× slower due silent CPU fallback).
2. Q5_0 and Q5_1 quantization formats are not natively supported by the CUDA/fused paths and silently fall back to CPU; must be fixed or explicitly rejected with a clear diagnostic.
3. Qwen4 (33.6 GiB) cannot be validated/run on 16 GB hardware; DeepSeek2 has no local real-model validation; ENR 16K/32K context is unverified.
4. DeepSeek-MoE fused path and Nemotron-H performance remain weak/slow; cache hit rate lacks instrumentation.
5. Java coding workload quality is unacceptable on the tested local models; additional model/prompt-template evaluation is required before claiming coding-assistant readiness.

Raw evidence logs are retained under `/tmp/opencode/enr_sm120_validation/post/` and the full test log at `/tmp/opencode/enr_sm120_validation/post/post_remediation_full_test_final.log`.

---

## 10. Build and Test Summary

| Suite | Result | Details |
|---|---|---|
| Full Maven reactor (`mvn -o test -Denr.sm120.model.path=MiMo -Denr.lifecycle.model.path=gemma -Denr.gpu.benchmark=true`) | **BUILD SUCCESS** | All reactor projects (13 ENR modules + parent) SUCCESS; `enr-model-loader` 40, `enr-tokenizer` 16, `enr-compute-cpu` 19, `enr-compute-cuda` 48 (0 skipped), `enr-inference` 70 run/8 skipped, `enr-runtime` 15, `enr-tests` 441 run/94 skipped; total 649 run, 0 failures, 0 errors, 102 skipped |
| `GpuAllocationLifecycleTest` | **PASS 8/8** | A–H incl. real MiMo SM120 regression; 0 failures/errors/skips when model paths provided |
| `Sm120KernelValidationTest` | **PASS 6/6** | Module/symbol/selection/bit-exact/concurrency/graph |
| `Sm120KernelBenchmarkTest` with `-Denr.gpu.benchmark=true` | **PASS 2/2** | Bit-exact all shapes; speedup table §5.6 |
| `CudaBackendTest`, `CudaHybridKernelTest`, `CudaContextLifecycleTest`, `KernelRegistrySelectionTest`, `GpuCapabilityDetectionTest` | **PASS** | 16+4+2+10+8 = 40/40 |
| `GemvBandwidthTest` | **PASS** | Free-GPU full run; full-shape benchmark completed |
| Lifecycle stress (13 models × 3 cycles) + Qwen4 blocked check | **PASS** for all loaded models; Qwen4 **BLOCKED** | Exact reclamation/counters per §7 |
| Qwen2 Q5_0 probe | **FAIL for GPU compatibility / PASS for correctness via CPU fallback** | 0 CUDA kernels for Q5_0 matmul; CPU output matches |
| Java workload (7 tasks × 2 models) | **FAIL** | §6 |

No skipped test was reported as PASS. No application source, model quantization, SM120 threshold or external process was modified.
