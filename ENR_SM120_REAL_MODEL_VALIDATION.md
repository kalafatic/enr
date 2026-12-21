# ENR SM120 Real-Model Validation

**Date:** 2026-12-20  
**Repository:** `/home/petr/git/enr-221126`  
**HEAD:** `00eb1fd543c882a1e4ba65e28c24098b73df2b95`  
**Java:** OpenJDK 25.0.5.1 (`/usr/lib/jvm/java-25-openjdk-amd64`)  
**GPU:** NVIDIA GeForce RTX 5070 Ti, compute capability 12.0 (`BLACKWELL_SM120`), driver 595.112.07, CUDA driver 13.2  
**Mode:** Non-destructive validation. **No application source, configuration, model, quantization or service state was modified.** This report file is the only repository write. All validation harnesses, prompts, logs and temporary evaluation files are under `/tmp/opencode/enr_sm120_validation/`.

---

## Overall Status Summary

| Required Area | Status | Evidence / Reason |
|---|---|---|
| Environment inspection | **PASS** | RTX 5070 Ti SM120, CUDA/NVRTC, Java 25, existing external GPU consumers identified; see §1 |
| Prior `GemvBandwidthTest` / `MmqMmaNumericalTest` failures resolved | **PASS (clean rerun)** | A/B/C/D clean runs all PASS with ~6.7 GiB free VRAM; prior failures are VRAM-contention interactions, not kernel correctness; see §2 |
| SM120 kernel / selection audit | **PASS (audit)** | Scope is isolated Q8_0 split-layout decode and batch kernels; selection requires exact SM120, module load and shape/type/alignment eligibility; see §3 |
| Model selection | **PASS** | `MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf` selected as strongest locally available SM120-compatible Q8 model (9.53 GB, dModel 4096); see §4 |
| Specialized kernel runtime execution on real model | **PASS** | MiMo short-prompt profile contains `sm120_gemv_q8_0_split_exact` (202 calls) and `sm120_gemv_q8_0_batch_exact_split` (104 calls) in enabled mode; generic mode profile contains no SM120 kernel; see §5.2 |
| Generic ENR vs specialized ENR, short prompt | **PASS (observed improvement, single process-pair)** | Medians improved: TTFT 242.307→206.799 ms (−14.65%), prefill 66.03→77.37 tok/s (+17.17%), TPOT 19.180→17.462 ms (−8.96%), decode 52.15→57.27 tok/s (+9.82%); token sequences identical; see §5.3 |
| Generic ENR vs specialized ENR, 8K/16K/32K contexts | **BLOCKED** | External GPU workloads left ~0.7–6.7 GiB free; MiMo requires ~9.53 GB weights plus KV/scratch (~13.7 GB at 32K). No stable window long enough to execute; see §6 |
| llama.cpp GPU reference comparison on MiMo | **BLOCKED** | CUDA llama.cpp binary exists and recognizes RTX 5070 Ti, but MiMo GPU reference cannot run while external workloads occupy VRAM; no direct benchmark measurements obtained; see §5.4 |
| Java coding validation (MiMo generic vs specialized) | **BLOCKED** | Java task prompts/tests/evaluator prepared and evaluator self-checked, but MiMo could not run generation; supplementary DeepSeek attempt was aborted under external contention; see §7 |
| Qwen2 Q5_0 / VRAM issue | **PASS (root cause identified)** | Two distinct causes confirmed: Q5_0 `token_embd.weight` unsupported by fused path / native CUDA Q5_0 matmul; and low-VRAM uncached Q8 path leaks allocations and collapses cache limit; CPU Q5_0 fallback passes; see §8 |

**Bottom line:** The existing SM120 implementation **demonstrably executes on the real 9B MiMo Q8_0 model** for eligible decode and batch shapes and produces output identical to the generic configuration, with faster short-prompt decode/prefill medians in the measured window. The implementation is **verified for short-prompt MiMo execution**, **not verified** for 8K/16K/32K, llama.cpp head-to-head, or Java coding generation because external VRAM occupancy made those runs infeasible without terminating unrelated services (explicitly prohibited).

---

## 1. Environment Inspection — PASS

### 1.1 Host, GPU and Runtime

| Item | Observed |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti, compute capability 12.0, profile `BLACKWELL_SM120` |
| GPU VRAM reported by driver | 15,841.8 MiB total (nvidia-smi total ~16,303 MiB) |
| NVIDIA driver | 595.112.07 |
| CUDA driver API | 13.2 |
| NVRTC | 12.9 (PTX module loading works) |
| Java | OpenJDK 25.0.5.1 |
| Maven | 3.8.7 (offline build/test works) |
| Host RAM | 121 GiB total; ~92 GiB available during inspection |

### 1.2 External GPU Consumers (Not Modified or Terminated)

- `/usr/local/lib/ollama/llama-server` processes owned by an unrelated benchmark batch repeatedly occupied ~8.8–15.1 GiB VRAM.
- Observed free VRAM during validation:
  - ~0.7–0.9 GiB during most of the previous batch (`qwen3.8-32k` / `qwen3.8-64k`).
  - A brief ~15.56 GiB free window at `20:13:22–20:13:52` when the previous external batch ended; the MiMo short-prompt validation ran in this window.
  - A new external batch started at `20:13:52`; by `20:14:23` free VRAM was ~6.7 GiB (later ~1.4–2.2 GiB during `qwen3-coder-30b-96k`).
- `gnome-remote-desktop-daemon` consumed ~225 MiB.
- Existing ENR service PID `3242766` (`EnrCli start -c enr.yaml --web`, ports 28780/28880) was observed and left untouched.

**PASS:** environment identified; no external process was terminated or restarted; external contention documented as the controlling constraint.

---

## 2. Prior `GemvBandwidthTest` / `MmqMmaNumericalTest` Failure Resolution — PASS (clean rerun)

Prior `ENR_GPU_REGRESSION_RESULTS.md` reported:
1. `GemvBandwidthTest.measureQ8GemmBandwidth` — `cuMemAlloc failed: 2` under low free VRAM.
2. `MmqMmaNumericalTest.q4KAndQ6KMmqMmaMatchLlamaCppMathAndExactReference` — `Q4_K in=768 out=192 seq=100 DP4A-MMQ vs llama.cpp MMQ non-finite at 302`, only when run in the same JVM after `GemvBandwidthTest` OOM.

### 2.1 Clean Reruns (A/B/C/D)

Run at `2026-12-20T20:14:28` with **6,697 MiB free VRAM** (`nvidia-smi`), while an external llama-server held 9,146 MiB. Script: `/tmp/opencode/enr_sm120_validation/run_task2_clean.sh`.

| Case | Command scope | Result |
|---|---|---|
| A | `GemvBandwidthTest` alone (`mvn -o -pl enr-tests -am -Dtest=GemvBandwidthTest ... test`) | **PASS** — 1 test, 0 failures/errors, 11.34 s; BUILD SUCCESS |
| B | `MmqMmaNumericalTest` alone | **PASS** — 1 test, 0 failures/errors, 0.703 s; BUILD SUCCESS |
| C | Both tests in one JVM (`-Dtest=GemvBandwidthTest,MmqMmaNumericalTest`) | **PASS** — 2 tests, 0 failures/errors; `Gemv` 12.46 s, `Mmq` 0.417 s; BUILD SUCCESS |
| D1 | `GemvBandwidthTest` alone, separate JVM | **PASS** — 1 test, 0 failures/errors, 11.26 s; BUILD SUCCESS |
| D2 | `MmqMmaNumericalTest` alone, separate JVM | **PASS** — 1 test, 0 failures/errors, 0.847 s; BUILD SUCCESS |

Logs: `/tmp/opencode/enr_sm120_validation/A_clean.log`, `B_clean.log`, `C_clean.log`, `D_A_clean.log`, `D_B_clean.log`.

**Conclusion:** The prior pair failure is reproducibly tied to VRAM exhaustion caused by preceding allocations under external GPU contention. When sufficient free VRAM exists (~6.7 GiB was enough), `GemvBandwidthTest` passes and the subsequent `MmqMmaNumericalTest` passes in the same JVM. No kernel numerical defect was found in this clean rerun.

### 2.2 Diagnostic Evidence for the Failure Mechanics

Temporary harness: `/tmp/opencode/enr_sm120_validation/AllocRecoveryHarness.java` (log `alloc_recovery.log`, `alloc_recovery2.log`).

Observed behavior at ~555–582 MB free VRAM:

1. **Clean allocation failure recovery (PASS):**
   - `allocateDevice(64 GiB)` throws `IllegalStateException: Device allocation failed: cuMemAlloc failed: 2`.
   - After failure: `allocated=0`, `peak=0`, free unchanged; subsequent `rmsNorm` matches CPU with max diff `1.19e-7`. CUDA context remains usable after failed `cuMemAlloc`.
2. **Cache limit collapse to zero:**
   - `effectiveWeightCacheLimit()` computes `min(total*3/4, 12 GiB)` capped by `free + cacheBytes − reserve`, with reserve `max(512 MiB, min(2 GiB, total/16))` (~1.04 GiB for a ~16 GiB GPU). When free VRAM is below the reserve, the cache budget becomes 0; every quantized weight upload takes the non-cacheable path.
3. **Non-cacheable Q8_0 upload leak (pre-existing defect):**
   - With ~24 MiB free, a 6.5 MB Q8_0 weight upload succeeded through the uncached path and returned a non-cacheable tensor; `allocatedVramBytes` remained increased by 6,528,000 B after `matmulQuantized` returned. The uncached buffer is never released by `matmulQuantized` (its `finally` deliberately keeps `dw` resident as cache-owned, but the uncached path is not cached).
   - With ~32 MiB free and a 27.2 MB Q8_0 weight (`rawSize=27,200,000`), raw upload succeeded, then `repackQ8_0` failed to allocate the same-size repacked buffer with `cuMemAlloc failed: 2`. Because the `allocDevice` failure occurs before repack's own try/finally, the raw buffer is leaked: after failure `allocatedVramBytes` increased by 27,204,096 B and free VRAM remained lower by ~27 MiB even after the blocker was freed.
   - `effectiveWeightCacheLimit` collapse explains why the band-width test's large Q8 shape (`248320×4096` or similar) and subsequent weights enter the uncached path under low free VRAM.
4. **DP4A/MMQ failure in near-exhausted VRAM (pre-existing interaction):**
   - Reproduced pair diagnostic (`pair_diag.log`): after `GemvBandwidthTest` OOM left ~13.7 MB free, `MmqMmaNumericalTest` Q4_K DP4A-MMQ produced all-non-finite output at sample 302.
   - Isolated low-memory harness (`LowMemDp4a`, `LowMemNewBackend`, `LowMemSecond2`, `TwoBackends`): when the DP4A kernel runs with ~16 MiB free before/without allocating additional scratch, it can produce the unchanged sentinel output (`got0=12345.0`, `unchangedSentinel=19200`); after freeing the blocker or using a fresh backend with sufficient free memory, it returns finite correct values (`got0=134.5077`, non-finite 0). A fresh backend's tiny allocation succeeds when ~13–18 MB free; the failure mode is VRAM starvation during internal allocations/launch state, not a deterministic arithmetic error in the kernel.
5. **No source fix was implemented** because this validation task forbids source changes. The allocator leak and low-VRAM behavior remain documented defects/risks (see §9).

---

## 3. SM120 Kernel and Selection Audit — PASS (audit)

### 3.1 Isolated SM120 Module

Source inspected:
- `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java`
- `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/GpuKernelDescriptors.java`
- `enr-compute-cuda/src/main/cuda/sm120_kernels.cu`
- `enr-compute-cuda/src/main/resources/ai/enr/compute/cuda/enr_sm120_kernels.ptx`

The SM120 module loads only when all of the following hold:
1. Device capabilities profile is exactly `BLACKWELL_SM120` (compute capability 12.0).
2. `KernelRegistry.sm120DefaultEnabled()` is true (`-Denr.gpu.sm120.enabled` / `ENR_GPU_SM120` enablement).
3. The isolated PTX resource `/ai/enr/compute/cuda/enr_sm120_kernels.ptx` is present and loads.
4. Both required symbols resolve: `sm120_gemv_q8_0_split_exact` and `sm120_gemv_q8_0_batch_exact_split`.

If any condition fails, `sm120ModuleAvailable=false` and dispatch falls back to generic CUDA kernels.

### 3.2 Eligibility Constraints (as implemented)

| Kernel | Operation / mode | Quant | Dimensions | Alignment | Sequence | Priority |
|---|---|---|---|---|---|---:|
| `sm120.gemv_q8_0_split_exact` | `QUANT_MATVEC`, `DECODE` | `Q8_0` | `inDim >= 1024`, `outDim >= 1024` | `in % 32 == 0` | `seq == 1` | 100 |
| `sm120.gemv_q8_0_batch_exact_split` | `QUANT_MATMUL`, `PREFILL` | `Q8_0` | `inDim >= 1024`, `outDim >= 1024` | `in % 32 == 0` | `seq >= 8` | 100 |

These thresholds are the existing performance guards; they were **not** lowered during this validation.

Selection is deterministic through `KernelPlan` / `planQuantMatvec` / `planQuantMatmul`; dispatcher helpers `q8_0DecodeFunction(in,out)` and `q8_0BatchFunction(in,out,seqLen)` check the selected kernel id and the resolved SM120 function handle before launching it; otherwise they use the generic split-layout kernels (`fnGemvQ8_0SplitExact`, `fnGemvQ8_0BatchExactSplit`).

### 3.3 Execution-Path Constraints Discovered

1. **`CudaBackend.matmulQuantized` Q8_0 batch dispatch:**
   - `seqLen == 1`: calls `gemvQ8_0Split`, which selects SM120 decode kernel when eligible.
   - `seqLen > 1 && in % 32 == 0`:
     - If `seqLen >= 32 && in % 64 == 0 && out*in*2 <= 512 MiB`: converts the whole Q8 weight to reusable FP16 scratch via `dequant_q8_0_split_to_f16` and runs `gemm_f16_mma`. This path does **not** call the SM120 batch kernel.
     - Otherwise (including `seqLen` 2..31 and large untileable matrices): calls `q8_0BatchFunction`, where SM120 batch kernel is selected when dimensions/alignment satisfy descriptors and `seqLen >= 8`.
2. **`HybridTransformer` (MiMo qwen35) prefill path:**
   - `HybridTransformer` chunks prompts above `PREFILL_CHUNK_TOKENS = 512` into 512-token chunks.
   - For `seq >= 16`, `HybridTransformer.denseMlp` calls `CudaBackend.denseMlpQ8`; `denseMlpQ8` uses the fused GEMV path only for `seq == 1`, and for `seq >= 16` uses dequant-to-FP16 + `gemm_f16_mma` (or returns null if matrix FP16 scratch > 512 MiB).
   - Attention/delta projections with `seq=512` therefore also enter the `seqLen >= 32` dequant+MMA branch in `matmulQuantized`.
   - Consequence: for MiMo with prompts >= 32 tokens, the **prefill** path intentionally does not execute the SM120 batch kernel, while decode (`seq=1`) does execute SM120 split GEMV for all eligible large projections. The SM120 batch kernel executes for **short prompts in the 8..31 token range** (e.g., 16-token prompt) via projection matmuls.
3. **Small-shape exclusions:** In MiMo delta-net layers, `alpha`/`beta` projections have `out = numVHeads = 32 < 1024`, so they correctly remain on generic kernels even when SM120 is enabled. This was visible in runtime profiles (`generic` calls remain only for those small shapes).

---

## 4. Model Selection and Compatibility — PASS

Local model scan (`CompatProbe` / `ArchProbe` output) for available Qwen/MiMo/DeepSeek/Nemotron and other local GGUF artifacts:

| Model | Family | dModel | dff | vocab | Quant types present | Q8_0 eligible tensors (`in/out >= 1024`, `in%32==0`) | SM120 compatibility |
|---|---|---:|---:|---:|---|---:|---|
| **MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0** | `qwen35` | 4096 | 12288 | 248320 | Q8_0 | all major projection tensors | **SELECTED**; strongest local Q8 model with eligible shapes |
| gemma-3-270m-it-Q8_0 | `gemma3` | 640 | 2048 | 262144 | Q8_0 | 0 | Not eligible (`dModel=640 < 1024`); generic kernels selected, threshold not lowered |
| Qwen3-0.6B-Q4_K_M | `qwen3` | 1024 | 3072 | 151936 | Q4_K, Q6_K | 0 | No Q8_0 tensors; not SM120 Q8 |
| Qwen2.5-1.5B-Instruct-Q4_K_M | `qwen2` | 1536 | 8960 | 151936 | Q4_K, Q6_K | 0 | No Q8_0 tensors; not SM120 Q8 |
| Qwen3-8B.Q2_K | `qwen3` | 4096 | 12288 | 151936 | Q2_K, Q3_K, Q4_K, Q6_K | 0 | No Q8_0 tensors |
| qwen2.5-0.5b-instruct-q4_k_m | `qwen2` | 896 | 4864 | 151936 | Q5_0, Q8_0, Q4_K, Q6_K | 0 | Q5_0 embedding issue; `dModel=896 < 1024`; see §8 |
| deepseek-coder-1.3b-instruct.Q5_K_M | `llama` | 2048 | 5504 | 32256 | Q5_0/5_1, Q8_0, Q5_K, Q6_K | 12 (`ffn_down` on subset of blocks, 137.1 MiB) | Used only as supplementary small-model check; not selected model |
| nvidia_Nemotron-H-8B-Reasoning-128K-Q2_K | `nemotron_h` | 4096 | 21504 | 131072 | Q2_K, Q3_K, Q6_K | 0 | No Q8_0 tensors |
| deepseek-moe-16b-base-q2_k | `deepseek` | 2048 | 10944 | 102400 | Q2_K, Q3_K, Q6_K, IQ4_NL | 0 | No Q8_0 tensors |

### 4.1 Selected Model Details

File: `/home/petr/.enr/models/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf`  
Size: 9,527,497,632 bytes (~9.53 GB / 8.87 GiB)  
Architecture (`ArchProbe`): family `qwen35`, `dModel=4096`, `heads=16`, `kvHeads=4`, `blocks=32`, `dff=12288`, `vocab=248320`, `maxSeq=262144`, `fullAttentionInterval=4` (8 full-attention layers, 24 recurrent/GatedDeltaNet layers), `headDim=256`, `ropeDim=64`, `normEps=1e-6`, `embeddingTied=false`.

Execution: `HybridTransformer` (`executor=HybridTransformer`). The harness `fused=false` display for MiMo is only because the harness prints `GpuTransformer.fused()` for `GpuTransformer` instances; MiMo uses `HybridTransformer`, not `GpuTransformer`, and reported `fallback=n/a`.

KV/memory estimate: full-attention KV per token in FP32 = `4 kvHeads × 256 headDim × 2 (K,V) × 4 B × 8 layers = 65,536 B/token` → ~512 MiB at 8K, ~1 GiB at 16K, ~2 GiB at 32K host storage; GPU resident KV buffers use `residentKvPtr` allocation up to ~2× prefix requirement, so up to ~4 GiB GPU KV at 32K. Total GPU footprint at 32K is roughly 9.0–9.7 GB weights/allocator plus 4 GiB KV plus FP16 conversion scratch (~0.1–0.2 GiB), i.e. **~13.5–14 GiB**, leaving insufficient headroom under the later external workload without a stable free window.

### 4.2 llama.cpp Reference Binary Availability

- `/tmp/opencode/llama-cuda-build/bin/llama-cli` and `llama-bench` / `llama-server` exist: build `b10618-eb25b7263`.
- Verified CUDA device recognition: `ggml_cuda_init: found 1 CUDA devices (Total VRAM: 15841 MiB); Device 0: NVIDIA GeForce RTX 5070 Ti, compute capability 12.0`.
- Running requires:
  ```bash
  LD_LIBRARY_PATH=/tmp/opencode/cuda13/nvidia/cu13/lib:/usr/local/lib/ollama/cuda_v13:/tmp/opencode/llama-cuda-build/bin
  ```
- Small CPU-only metadata test on Qwen3-0.6B worked. GPU MiMo reference benchmark could not be run because MiMo requires ~9.5–14 GiB VRAM and external workloads held 9–15 GiB; see §5.4 and §6.

---

## 5. Real-Model Validation: Generic ENR vs Specialized ENR vs llama.cpp

### 5.1 Method and Harness

Temporary harness (not repository source): `/tmp/opencode/enr_sm120_validation/Sm120RealValidation.java`  
Compiled against existing `target/classes`; no project source compiled/modified by this harness (only temporary class in `/tmp/opencode`).

Modes:
- `bench`: identical model/weights/quant/prompt/context/decode settings, warmup prefill + 2 decode, then short kernel profile session, second warmup, `prefillReps` prefill measurements and `decodeSessions × decodeTokens` decode step measurements; reports medians/means/variance/min/max/p95 for TTFT/prefill/decode/TPOT, internal VRAM, GPU utilization sampled with `nvidia-smi -lms 200`, and token-sequence identity.
- `generate`: same model/prompt/max tokens generation with optional output file.

Comparison pair:
```bash
# Generic configuration
java --enable-native-access=ALL-UNNAMED -Denr.gpu.sm120.enabled=false \
  -cp "<project target/classes>:/tmp/opencode/enr_sm120_validation" \
  Sm120RealValidation <model.gguf> bench 16 16 5 5 0 0 0 /tmp/opencode/enr_sm120_validation/prompt_16.txt

# Specialized configuration
java --enable-native-access=ALL-UNNAMED -Denr.gpu.sm120.enabled=true \
  -cp "<project target/classes>:/tmp/opencode/enr_sm120_validation" \
  Sm120RealValidation <model.gguf> bench 16 16 5 5 0 0 0 /tmp/opencode/enr_sm120_validation/prompt_16.txt
```

Prompt file: `/tmp/opencode/enr_sm120_validation/prompt_16.txt` (103 chars, 16 tokens under MiMo tokenizer).  
Model: MiMo-V2.6 Q8_0.  
Run window: both configurations started with 15,558 MiB free VRAM at `20:13:28`/`20:13:49`; the second configuration completed as the next external batch was starting (noted as a small contention caveat).

### 5.2 Runtime Kernel Evidence (MiMo, Short Prompt)

**Generic configuration (`-Denr.gpu.sm120.enabled=false`):**
- `VALIDATION_INIT`: `sm120Prop=false sm120Module=false`; `selectedDecode=generic.gemv_q8_0_split_exact`, `selectedFF=generic.gemv_q8_0_split_exact`, `selectedDown=generic.gemv_q8_0_split_exact`, `selectedOut=generic.gemv_q8_0_split_exact`, `selectedBatchSeq16=generic.gemv_q8_0_batch_exact_split`.
- `PROFILE_KERNELS` included:
  - `gemv_q8_0_batch_exact_split(calls=152, ms=18.804)`
  - `gemv_q8_0_split_exact(calls=250, ms=15.467)`
  - No `sm120_*` kernel entries.
- `VALIDATION_CLOSE vram=0 closed=true`.

**Specialized configuration (`-Denr.gpu.sm120.enabled=true`):**
- `VALIDATION_INIT`: `sm120Prop=true sm120Module=true`; `selectedDecode=sm120.gemv_q8_0_split_exact`, `selectedFF=sm120.gemv_q8_0_split_exact`, `selectedDown=sm120.gemv_q8_0_split_exact`, `selectedOut=sm120.gemv_q8_0_split_exact`, `selectedBatchSeq16=sm120.gemv_q8_0_batch_exact_split`.
- `PROFILE_KERNELS` included:
  - `sm120_gemv_q8_0_batch_exact_split(calls=104, ms=12.107)`
  - `sm120_gemv_q8_0_split_exact(calls=202, ms=12.361)`
  - Remaining generic calls: `gemv_q8_0_batch_exact_split(calls=48, ms=2.316)` and `gemv_q8_0_split_exact(calls=48, ms=0.638)` — these correspond to the small `alpha`/`beta` projections (`out=numVHeads=32 < 1024`), which are correctly ineligible for SM120; also `dequant_q8_0_split_to_f16` (96 calls) and `gemm_f16_mma` (96 calls) correspond to the existing prefill FP16-MMA path for `denseMlpQ8` at `seq=16`, independent of the SM120 kernel.
  - Other kernels present in both modes and unchanged: `delta_rule_batch`, `conv1d_batch_causal_silu`, `hybrid_attention`, `rmsnorm`, `rmsnorm_gated_silu`, `rope_half_batch`, `sigmoid_mul`, `silu_mul`, `ssm_gate_activation`, `qkv_gather`, `add`.
- `VALIDATION_CLOSE vram=0 closed=true`.

**Confirmation:** Specialized execution is proven by actual profiled kernel names and call counts, not by property/name alone; generic mode has the corresponding generic kernels and no SM120 kernel calls.

### 5.3 Short-Prompt Performance Results (MiMo, 16 tokens; 5 prefill reps; 5 decode sessions × 16 tokens)

| Metric | Generic ENR (`sm120=false`) | Specialized ENR (`sm120=true`) | Difference |
|---|---:|---:|---:|
| Executor | `HybridTransformer` | `HybridTransformer` | same |
| Prompt tokens | 16 | 16 | same |
| Prefill reps | 5 | 5 | same |
| Decode sessions / tokens per session | 5 / 16 | 5 / 16 | same |
| TTFT / prefill median (ms) | 242.307 | 206.799 | **−14.65%** |
| TTFT min / max (ms) | 240.598 / 257.775 | 148.825 / 248.372 | enabled has one faster outlier; median used |
| TTFT variance (ms²) | 69.5068 (σ≈8.3 ms) | 1672.1218 (σ≈40.9 ms) | high variance in enabled run |
| Prefill throughput median (tok/s) | 66.03 | 77.37 | **+17.17%** |
| Prefill throughput variance | 4.65 | 309.58 | high variance in enabled run |
| Decode TPOT median (ms/token) | 19.180 | 17.462 | **−8.96%** |
| Decode TPOT mean / min / max (ms) | 19.595 / 18.769 / 25.267 | 17.950 / 16.467 / 33.044 | — |
| Decode TPOT variance (ms²) | 0.99876 | 4.06465 | — |
| Decode throughput median (tok/s) | 52.15 | 57.27 | **+9.82%** |
| Internal steady VRAM (bytes) | 8,542,388,224 | 8,542,388,224 | identical |
| Internal peak VRAM (bytes) | 9,674,440,704 | 9,674,440,704 | identical |
| Internal VRAM after release | 0 (`closed=true`) | 0 (`closed=true`) | identical |
| GPU utilization (`nvidia-smi` samples) | median 73%, mean 58.2%, max 80% (19 samples) | median 70%, mean 63.1%, max 88% (18 samples) | sampler coverage short; both runs in shared-window context |
| `tokensIdenticalAcrossSessions` | `true` | `true` | identical across sessions |
| Sampled token sequence | `[11, 321, 4779, 41453, 3808, 264, 220, 16, 17, 23, 18295, 21966, 6937, 13, 271, 332, 16]` | same | **output tokens identical between configurations** |
| Hybrid CPU fallbacks | `{}` | `{}` | none |

**Interpretation:**
- Specialized kernel execution is confirmed and accompanied by a median improvement in both short-prompt prefill/TTFT and decode TPOT in this measurement pair.
- Because only one process pair was executed and the enabled run had high TTFT variance (`min 148.825` vs `max 248.372` ms) plus possible overlap with the start of the next external batch (free VRAM at end reported lower, 6.1 GB vs 7.3 GB), this should be treated as **observed short-prompt acceleration with a statistical caveat**, not a high-confidence multi-process median. It is still sufficient to establish that the SM120 implementation works on the real MiMo model and accelerates the measured short-prompt workload in this window.
- Output tokens are identical across generic/specialized sessions, consistent with the bit-exact SM120 kernel validation in `ENR_GPU_REGRESSION_RESULTS.md`.

Logs: `/tmp/opencode/enr_sm120_validation/mimo_short_disabled.log`, `mimo_short_enabled.log`, `short_run.out`.

### 5.4 llama.cpp Reference Comparison — BLOCKED

- CUDA llama.cpp `llama-server`/`llama-bench` reference harness was prepared (`/tmp/opencode/enr_sm120_validation/llama_server_ref.py`, `run_llama_server.sh`, prompt files matching ~8K/16K/32K token sizes).
- The CUDA binary recognizes the RTX 5070 Ti and supports the model/tokenizer format.
- **Not run on MiMo**: MiMo requires ~9.5 GB weights + KV/scratch; external workloads held 8.8–15.1 GiB VRAM during all stable periods, leaving 0.7–6.7 GiB free. No direct generic-ENR vs specialized-ENR vs llama.cpp MiMo comparison measurements were obtained. Status: **BLOCKED / NOT VERIFIED**.

### 5.5 Supplementary Small-Model Evidence (DeepSeek-coder-1.3B Q5_K_M, not selected model)

Run during external contention with 6,697 MiB free VRAM. Model fits in ~0.85 GB internal VRAM; family `llama`, `GpuTransformer` fused=false due `unsupported quantized weights (blk.3.ffn_down.weight)`; only 12 `ffn_down` Q8_0 matrices are SM120-eligible.

| Metric (short, 20 tokens, 5 prefill reps, 5 sessions × 16 decode tokens) | Generic (`sm120=false`) | Specialized (`sm120=true`) | Difference |
|---|---:|---:|---:|
| Profile Q8 kernels | `gemv_q8_0_batch_exact_split(12)` / `gemv_q8_0_split_exact(12)` | `sm120_gemv_q8_0_batch_exact_split(12)` / `sm120_gemv_q8_0_split_exact(12)` | SM120 executed |
| TTFT median (ms) | 529.798 | 557.628 | +5.25% (slower; high variance) |
| Decode TPOT median (ms) | 80.263 | 69.039 | −13.99% |
| Decode throughput median (tok/s) | 12.50 | 14.52 | +16.16% |
| Tokens identical | `[11, 285, 1182, 915, 13, 3398, 185, 185, 15466, 14054, 10105, 334, 4740, 11, 3082, 8, 17896]` | same | identical |
| Internal peak/steady VRAM | 856,244,224 / 853,401,600 B | same | identical; release 0 |

This is supplementary only: measurements occurred while an external qwen3-coder model occupied ~9.1 GiB and shared the GPU; TTFT was slightly worse while decode improved; it does not replace the required MiMo/llama.cpp comparison. Logs: `deepseek_short_disabled.log`, `deepseek_short_enabled.log`.

---

## 6. Context Scaling 8K / 16K / 32K — BLOCKED

Prompt files and benchmark commands were prepared:
- `/tmp/opencode/enr_sm120_validation/promptfile_8192.txt` (8,182 tokens under MiMo tokenizer)
- `/tmp/opencode/enr_sm120_validation/promptfile_16384.txt` (16,390 tokens)
- `/tmp/opencode/enr_sm120_validation/promptfile_32768.txt` (32,779 tokens)
- `run_mimo_bench.sh` configured for 5 prefill reps, 32 decode tokens/session, per-context enabled/disabled comparison.

**No 8K/16K/32K performance measurements were executed.** Reason:
- MiMo weights alone are ~9.53 GB on disk; internal allocator peak during short run was 9,674,440,704 B (~9.0 GiB).
- Full-attention KV adds ~0.5 GiB / ~1 GiB / ~2 GiB host storage (up to ~1 / ~2 / ~4 GiB GPU resident buffers depending on `residentKvPtr` growth), plus FP16 conversion scratch; estimated total ~11.5–14 GiB at 8K–32K.
- After the previous external batch ended at `20:13:22`, a new external batch started at `20:13:52` and by `20:14:23` reduced free VRAM to ~6.7 GiB; subsequent model swap to `qwen3-coder-30b-96k` reduced free to ~1.4–2.2 GiB. The only free windows were ~5–30 seconds at batch/model boundaries, insufficient for loading MiMo and running warmups + five prefill measurements + decode sessions.
- Per task constraints, external services were not terminated or paused, and we did not lower SM120 selection thresholds or reduce model/context to fit artificially.

Status: **8K — BLOCKED; 16K — BLOCKED; 32K — BLOCKED; NOT VERIFIED.**

---

## 7. Java Coding Validation — BLOCKED

### 7.1 Prepared Tasks and Evaluation

Prepared under `/tmp/opencode/enr_sm120_validation/java_tasks/`:
- `prompt_lru.txt` — LruCache defect: `put()` mutates `LinkedHashMap` while iterating `keySet()` (ConcurrentModificationException) and is unsynchronized while other methods synchronize.
- `LruCacheTest.java` — eviction order, duplicate put, capacity, concurrent 8-thread stress test.
- `prompt_metrics.txt` — MetricsRegistry defect: unsynchronized `HashMap` access / `computeIfAbsent` under concurrency and snapshot iteration while mutating; non-atomic `long[]` increments.
- `MetricsRegistryTest.java` — 8-thread 40,000 increment lost-update check, add/reset/value checks, concurrent snapshot-vs-mutation check.

Evaluator: `/tmp/opencode/enr_sm120_validation/eval_java_tasks.py` (extracts fenced Java class, compiles with `javac --release 25`, runs JUnit-free standalone tests; checks analysis keywords separately).

### 7.2 Evaluator Self-Check (PASS)

- Original flawed `LruCache.java` + `LruCacheTest.java`: compile PASS, run **FAIL** (`ConcurrentModificationException` in `put`).
- Original flawed `MetricsRegistry.java` + `MetricsRegistryTest.java`: compile PASS, run **FAIL** (`AssertionError: lost updates: 21213` expected 40000).
- Synthetic corrected `sample_lru_output.txt`: evaluator extracted code, compile **PASS**, test **PASS** (`LRU_TEST_PASS size=64`), analysis keyword checks true.

This confirms the evaluation harness distinguishes defective from corrected implementations and compiles/tests generated code. However, these are synthetic/evaluator self-check results, **not model-generated coding responses**.

### 7.3 MiMo Generation — BLOCKED

- `run_java_tasks.sh` first check at `20:14:19` aborted because free VRAM had dropped to 6,707 MiB (`INSUFFICIENT_FREE_VRAM_ABORT`). MiMo needs ~9.0+ GiB for weights alone; generation cannot run.
- A supplementary attempt with smaller `deepseek-coder-1.3b-instruct.Q5_K_M` fitted in 6.7 GiB and started at `20:17:14`, but its first `prompt_lru` generation had not completed after ~4 minutes (logs show prefill/profile completed and generation was running under concurrent external GPU load; CPU time 12:28, GPU shared with external server). It was terminated by us (`DS_JAVA_START ... Terminated`) to avoid further interfering with the external workload; no model-generated Java output was produced.
- No MiMo generic vs specialized Java coding comparison exists. Do not infer quality from token throughput.

Status: **BLOCKED / NOT VERIFIED.**

---

## 8. Qwen2 Q5_0 / VRAM Issue — PASS (root cause identified)

Model: `/home/petr/.enr/models/verify-arch/qwen2.5-0.5b-instruct-q4_k_m.gguf`, family `qwen2`, `dModel=896`, `dff=4864`, `vocab=151936`; quant types present `[Q5_0, Q8_0, Q4_K, Q6_K]`; `token_embd.weight` is **Q5_0** (GGML type 6), shape `151936×896`, `93,592,576 B`.

### 8.1 Format Incompatibility (Primary Fused-Path Limitation)

- `GpuTransformer.projectionError` only accepts Q4_K, Q6_K, Q8_0, Q5_K, Q2_K, Q3_K; Q5_0 is rejected with:
  `unsupported quantized weights (token_embd.weight)`.
- Fused CUDA path is therefore disabled (`fused=false`); execution falls back to per-op CUDA/CPU dispatch.
- `CudaBackend.matmulQuantized` supports Q4_K, Q6_K, Q8_0, Q5_K, Q2_K, Q3_K, IQ4_NL natively; Q5_0 is not in that list and falls through to `cpuFallback.matmulQuantized(x, w)` (CPU Q5_0 block dequant/GEMV). CPU backend worked: `adapter_qwen2_cpu.log` shows prefill 1595.85 ms, decode 489.633 ms/token, repeat match/logit diff 0, status PASS.
- Native GPU support for Q5_0 would require implementation of a Q5_0 quantized matmul kernel and fused-path allowance; **not implemented** here (out of validation scope).

### 8.2 GPU OOM Under External VRAM Contention

Attempting GPU execution even with per-op fallback failed during prefill with exact stack (`adapter_qwen2_gpu.log`):
```
java.lang.IllegalStateException: Device allocation failed: cuMemAlloc failed: 2
  at ai.enr.compute.cuda.CudaBackend.allocDevice(CudaBackend.java:1154)
  at ai.enr.compute.cuda.CudaBackend.uploadQuantized(CudaBackend.java:1723)
  at ai.enr.compute.cuda.CudaBackend.uploadQuantized(CudaBackend.java:1699)
  at ai.enr.compute.cuda.CudaBackend.matmulQuantized(CudaBackend.java:1577)
  at ai.enr.inference.Transformer.matmulWeight(Transformer.java:736)
```
Model result line: `family=qwen2 backend=cuda executor=GpuTransformer fused=false fallback=unsupported quantized weights (token_embd.weight) initMs=883.25 prefillTokens=2 prefillMs=1243.97 ... status=FAIL error=...cuMemAlloc failed: 2`.

Root-cause interaction:
1. Q5_0 `token_embd.weight` prevents fused path and forces per-op path.
2. Under external VRAM exhaustion (~0.7–0.9 GiB free), `effectiveWeightCacheLimit()` collapses to 0 because free VRAM is below the ~1.04 GiB reserve; quantized weights enter the non-cacheable upload path.
3. The non-cacheable path leaks allocations on success (uncached buffer returned and never freed) and leaks the raw buffer when repack allocation fails (`repackQ8_0` catches nothing around its `allocDevice`; see §2.2 `AllocRecoveryHarness` evidence). This rapidly consumes the remaining small free VRAM and causes OOM in a later `uploadQuantized` allocation.
4. With sufficient VRAM and/or CPU Q5_0 fallback, model inference works; the GPU issue is a combination of missing Q5_0 GPU support and pre-existing low-VRAM allocation handling, not a Qwen2-only numerical failure.

No workaround or source fix was applied (validation-only task).

---

## 9. Remaining Issues, Risks and Known Limitations

1. **Pre-existing non-cacheable quantized weight leak** (`CudaBackend.uploadQuantized` uncached Q8 path): successful uncached uploads remain allocated until context close; failed `repackQ8_0` allocation leaks the raw device buffer. **Not fixed** (no source modifications in this task). This contributes directly to low-VRAM OOM behavior (`GemvBandwidthTest` under exhaustion, Qwen2 GPU).
2. **DP4A/MMQ near-exhausted VRAM behavior:** reproduces non-finite/sentinel output only when VRAM allocation leaves ~11–16 MB free and internal allocations fail/stay uninitialized; passes cleanly with sufficient free VRAM (`A/B/C/D` clean tests). Exact defensive handling would require source changes; not implemented here.
3. **SM120 batch scalar coverage limitation on long prefill:** `HybridTransformer` chunking + `matmulQuantized` `seq >= 32` FP16 conversion+MMA means SM120 batch kernel is exercised only for 8..31-token sequences; long-prompt (8K/16K/32K) prefill performance is expected to be dominated by the shared dequant+MMA path. This was **not measured** because of VRAM blocking, but was established by source audit.
4. **Statistical confidence for short-prompt speedup:** one process pair, 5 prefill reps and 80 decode tokens; enabled configuration had one fast prefill outlier and higher variance; run overlapped the beginning of an external batch at the tail. Multi-process repeated runs and 8K/16K/32K remain NOT VERIFIED.
5. **llama.cpp head-to-head:** binary and prompt harness ready but no MiMo GPU reference or outputs obtained; status BLOCKED.
6. **Java coding tasks:** evaluator verified with synthetic data; MiMo generic vs specialized generation not obtained due VRAM; DeepSeek supplementary generation attempt aborted. Status BLOCKED.
7. **No repository source or configuration changes** were made. Git working tree remains as found (pre-existing uncommitted changes preserved); only this new report file was added.

---

## 10. Exact Evidence and Reproduction Commands

Evidence directory: `/tmp/opencode/enr_sm120_validation/`

- Test 2 clean A/B/C/D:
  - `/tmp/opencode/enr_sm120_validation/run_task2_clean.sh`
  - `A_clean.log`, `B_clean.log`, `C_clean.log`, `D_A_clean.log`, `D_B_clean.log`, `task2_clean_run.out`
- Prior failure diagnostics:
  - `AllocRecoveryHarness.java`, `alloc_recovery.log`, `alloc_recovery2.log`
  - `LowMemDp4a.java`, `lowmem_dp4a.log`, `LowMemNewBackend.java`, `lowmem_newbackend.log`, `LowMemSecond2.java`, `lowmem_second2.log`, `TwoBackends.java`, `two_backends.log`, `PairDiagnostic.java`, `pair_diag*.log`
- SM120 real-model validation:
  - `Sm120RealValidation.java`, `PromptPrep.java`, `GenPromptFiles.java`, `CompatProbe.java`, `ArchProbe.java`
  - `mimo_short_disabled.log`, `mimo_short_enabled.log`, `short_run.out`
  - `deepseek_short_disabled.log`, `deepseek_short_enabled.log`
  - `prompt_16.txt`, `promptfile_8192.txt`, `promptfile_16384.txt`, `promptfile_32768.txt`
- llama.cpp reference setup (not run on MiMo):
  - `llama_server_ref.py`, `run_llama_server.sh`
  - binary `/tmp/opencode/llama-cuda-build/bin/llama-cli` (build `b10618-eb25b7263`)
- Java tasks:
  - `java_tasks/prompt_lru.txt`, `prompt_metrics.txt`, `LruCacheTest.java`, `MetricsRegistryTest.java`
  - `eval_java_tasks.py`, `sample_lru_output.txt`, `run_java_tasks.sh`, `run_deepseek_java.sh`
  - `java_ds_gen_lru_disabled.log` (partial prefill/profile before termination)
- Qwen2 evidence:
  - `/tmp/opencode/enr_gpu_regression/adapter_qwen2_gpu.log`
  - `/tmp/opencode/enr_gpu_regression/adapter_qwen2_cpu.log`

To rerun MiMo short comparison when free VRAM >= 13 GiB:
```bash
/tmp/opencode/enr_sm120_validation/run_mimo_bench.sh short
```
To rerun 8K/16K/32K when free VRAM >= 15 GiB for the full context duration (each script checks free VRAM and fails fast otherwise):
```bash
/tmp/opencode/enr_sm120_validation/run_mimo_bench.sh 8k
/tmp/opencode/enr_sm120_validation/run_mimo_bench.sh 16k
/tmp/opencode/enr_sm120_validation/run_mimo_bench.sh 32k
```
To rerun Java tasks on MiMo when MiMo can fit:
```bash
/tmp/opencode/enr_sm120_validation/run_java_tasks.sh
```
To rerun clean prior test pair:
```bash
/tmp/opencode/enr_sm120_validation/run_task2_clean.sh
```

---

## Final Status Statement

- **IMPLEMENTED / VERIFIED:** Environment inspection; clean resolution of prior `GemvBandwidthTest` / `MmqMmaNumericalTest` failures; SM120 kernel and selection audit; MiMo model selection and real-model SM120 kernel execution proof; short-prompt MiMo generic-vs-specialized benchmark with identical output; Qwen2 Q5_0/VRAM root-cause identification; evaluation harness self-check.
- **PARTIALLY VERIFIED:** Short-prompt SM120 speedup (observed medians −14.65% TTFT / +17.17% prefill / −8.96% TPOT / +9.82% decode in one process pair; single pair and high enabled TTFT variance; output identical). No claim is made for long-context or multi-process stability.
- **BLOCKED / NOT VERIFIED:** 8K/16K/32K performance; llama.cpp GPU reference comparison on MiMo; MiMo Java coding generation and generic-vs-specialized quality comparison; any long-context specialized prefill kernel behavior beyond source audit.
- **NOT FIXED (out of scope):** low-VRAM uncached weight leak; DP4A near-exhausted VRAM handling; Q5_0 GPU support.
