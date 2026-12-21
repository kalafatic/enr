# ENR GPU Regression Test Results

**Date:** 2026-12-20  
**Repository:** `/home/petr/git/enr-221126`  
**HEAD:** `00eb1fd543c882a1e4ba65e28c24098b73df2b95`  
**Java:** OpenJDK 25.0.5.1 (`JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64`)  
**GPU:** NVIDIA GeForce RTX 5070 Ti, SM 12.0, driver 595.112.07 / CUDA driver 13.2  
**Mode:** Non-destructive regression testing. **No source code was modified during testing.** New report file only.

## Regression Summary Table

| Test | Baseline | New backend | Result |
|---|---|---|---|
| Build | All 13 modules compile/package | All 13 modules compile/package | **PASS (build)** |
| Existing unit test suite | Prior clean-VRAM baseline reports 608 PASS (historical) | 641 tests run: 1 failure, 1 error, 104 skipped; all modules except `enr-tests` PASS | **FAIL (2 pre-existing/VRAM-blocked failures; see §Test 1)** |
| Existing adapters | CPU real-model/synthetic behavior verified | 17/17 adapters exercised (13 real artifacts + 4 synthetic); GPU pass for gemma3/qwen3 + synthetic CUDA; qwen2 GPU OOM blocked | **PASS (adapter behavior; GPU subset limited by external VRAM)** |
| GPU detection | Name/VRAM/SM only; no capability model | NVIDIA RTX 5070 Ti detected, CC 12.0, 15,841 MiB total, cuInit/context/module init OK, no large allocations | **PASS** |
| Backend selection | Dispatch hard-coded per shape/type | SM120 selected for eligible Q8_0; generic available; unsupported shapes/arch/toolkit rejected; deterministic | **PASS** |
| Numerical correctness | Generic CUDA vs CPU reference | Generic vs SM120 bit-exact; RMSNorm/RoPE/Attention/KV vs independent references within tolerances | **PASS** |
| Memory lifecycle | Existing session/context tests pass | Session release → live sessions 0, device bytes 0, VRAM steady; close → VRAM 0 | **PASS** |
| Concurrency | Existing concurrency tests pass | 4 concurrent sessions × 3 rounds, output/KV isolated, no CUDA errors, VRAM delta 0, close VRAM 0 | **PASS** |
| Performance | Generic CUDA configuration medians measured | Specialized-property configuration medians measured; both selected generic kernel for available model due dimension threshold; isolated SM120 kernel microbenchmark shows 1.14–1.51x on qualifying large shapes | **PARTIAL (parity measured; model-level specialization not exercised; full-vocab shape blocked)** |

**External constraint:** An unrelated `/usr/local/lib/ollama/llama-server` held 14,376–14,652 MiB VRAM throughout (leaving ~0.70–1.18 GiB free; dropping to ~699 MiB during parts of the run). No external process was terminated. This directly caused the `GemvBandwidthTest` OOM and blocked large-model GPU tests and the full-vocab kernel shape.

---

## Test 1 – Existing Functionality

### 1.1 Build — **PASS**

Command:
```bash
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -o -DskipTests package
```

Result: **BUILD SUCCESS** — all 13 modules:
`enr-core`, `enr-model-loader`, `enr-tokenizer`, `enr-compute`, `enr-compute-cpu`, `enr-compute-cuda`, `enr-inference`, `enr-runtime`, `enr-manager`, `enr-server`, `enr-java-api`, `enr-cli`, `enr-tests`.

Log: `/tmp/opencode/enr_gpu_regression/build.log`

### 1.2 All Existing Unit Tests — **FAIL (2 failures, both in `enr-tests`)**

Command:
```bash
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -o test
```

Result: **BUILD FAILURE** at `enr-tests`. All 12 other modules reported `SUCCESS`.
Aggregated from 163 test classes in the full run log: **641 tests, 1 failure, 1 error, 104 skipped** (`enr-tests`: 433 tests, 1 failure, 1 error, 94 skipped).

Failures (exact details in §Failed Tests):
1. `GemvBandwidthTest.measureQ8GemmBandwidth` — `Device allocation failed: cuMemAlloc failed: 2` (OOM under external VRAM contention).
2. `MmqMmaNumericalTest.q4KAndQ6KMmqMmaMatchLlamaCppMathAndExactReference` — `Q4_K in=768 out=192 seq=100 DP4A-MMQ vs llama.cpp MMQ non-finite at 302`; **passes when run alone**; reproducible only when run in the same JVM after `GemvBandwidthTest` fails; same pair failure reproduced using the pre-existing installed `~/.m2` baseline jars (06:12 build), so pre-existing suite/OOM interaction, not introduced by the new GPU changes.

Logs: `/tmp/opencode/enr_gpu_regression/full_tests.log`, `pair_gemv_mmq.log`, `pair_oldm2.log`, `mmq_alone.log`

### 1.3 Existing Adapter Tests — **PASS**

Command:
```bash
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -o -pl enr-tests -am \
  -Dtest=AdapterReuseTest,DenseTransformerLayoutTest,RemainingArchitectureSupportTest,Mimo2ReferenceTest,ArchitectureFrameworkTest,AdapterIsolationTest,DeepSeekRuntimeIntegrationTest \
  -Dsurefire.failIfNoSpecifiedTests=false test
```

Result: **BUILD SUCCESS** — 40 tests, 0 failures, 0 errors, 0 skipped:
- `DenseTransformerLayoutTest` 7
- `AdapterReuseTest` 7
- `AdapterIsolationTest` 8
- `Mimo2ReferenceTest` 2
- `RemainingArchitectureSupportTest` 4
- `ArchitectureFrameworkTest` 8
- `DeepSeekRuntimeIntegrationTest` 4

Log: `/tmp/opencode/enr_gpu_regression/adapter_unit_tests.log`

### 1.4 Model Loading — **PASS**

Verified by loading all 13 available real GGUF model artifacts via `ModelSources.open` and instantiating `ModelInstance`, and loading synthetic fixtures for the 4 adapters without a local matching GGUF:
- Real artifacts loaded and adapter-resolved: llama, qwen2, qwen3, gemma, gemma2, gemma3, phi2, phi3, nemotron, deepseek (V1), nemotron_h, qwen35 (MiMo), qwen4exp.
- Synthetic loaded models through the same `ModelInstance` path: `mistral` (llama-layout adapter), `phimoe`, `mimo2`, `deepseek2` (DeepSeek2 synthetic GGUF from existing `DeepSeekFixtures`).

No model loading failure occurred. See §Test 5 for per-adapter details.

### 1.5 Inference Initialization — **PASS**

- GPU fused initialization verified on current build: `gemma-3-270m-it-Q8_0.gguf` `GpuTransformer` `fused=true`, `fallback=null`, initialization 1277.46 ms (separate `DenseFamilyCudaTest#gemma3Cuda` current-build run: load 587.7 ms, VRAM 287.1 MB, prefill 11.3 ms, decode 4.7 ms, CPU parity relRms 9.56e-7); `Qwen3-0.6B-Q4_K_M.gguf` `GpuTransformer` `fused=true`, initialization 1411.39 ms, prefill 20.35 ms, decode 7.89 ms/token.
- CPU/shared executor initialization and generation verified across all model artifacts in Test 5 (including qwen4exp, nemotron_h, qwen35/MiMo, deepseek V1 and synthetic deepseek2). Existing `enr-inference`/`enr-runtime` unit tests pass in the full run.
- GPU initialization for qwen2 was attempted and is **BLOCKED** by external VRAM OOM with an explicit fallback reason (`unsupported quantized weights (token_embd.weight)` for Q5_0 token embedding); CPU initialization/inference for qwen2 passed.

---

## Test 2 – GPU Detection — **PASS**

Command (no large buffers; detection uses driver attribute queries only):
```bash
java --enable-native-access=ALL-UNNAMED -cp ... RegressionOps detect
```

Evidence:
```
DETECT available=true name=NVIDIA GeForce RTX 5070 Ti cc=12.0 totalBytes=16611278848 totalMiB=15841.8 driver=13.2 toolkit=true sm=70 profile=BLACKWELL_SM120
PASS nvidia_gpu_detected
PASS compute_capability_12_0
PASS vram_approx_16gb :: totalMiB=15841
SUPPORT GpuSupportStatus[hardwareSupported=true, toolkitSupported=true, kernelSupported=true, runtimeReady=true, ...]
PASS cuda_device_init :: ready=true bound=true
CUDA_MEM freeBytes=990969856 totalBytes=16611278848 smallAllocTest=noLargeBuffers
```

Checks:
- NVIDIA GPU detected: **PASS** (`NVIDIA GeForce RTX 5070 Ti`).
- Compute capability 12.0: **PASS**.
- VRAM approximately 16 GB: **PASS** (15,841.8 MiB via `cuDeviceTotalMem_v2`; `nvidia-smi` reports 16,303 MiB total).
- CUDA device initialization successful: **PASS** (`cuInit`, shared context, PTX module loading, context binding; `hardware/toolkit/kernel/runtime` all true).
- No large test buffers allocated; detection itself does not create a context or call `cuMemAlloc`.

Log: `/tmp/opencode/enr_gpu_regression/test2.log`

---

## Test 3 – Backend Selection — **PASS**

Command:
```bash
java --enable-native-access=ALL-UNNAMED -cp ... RegressionOps selection
```

Evidence:
```
PASS sm120_selected_on_rtx5070ti :: profile=BLACKWELL_SM120 selected=sm120.gemv_q8_0_split_exact tier=EXACT_ARCH
PASS generic_available_when_specialized_disabled :: selected=generic.gemv_q8_0_split_exact tier=GENERIC_CUDA
PASS runtime_unavailable_sm120_falls_back_generic :: selected=generic.gemv_q8_0_split_exact
PASS unsupported_specialized_shapes_rejected :: smallIn=generic.gemv_q8_0_split_exact smallOut=generic.gemv_q8_0_split_exact smallBatch=generic.gemv_q8_0_batch_exact_split
PASS rejection_reasons_reported :: ... sm120.gemv_q8_0_split_exact: inDim 512 outside 1024..inf
PASS unsupported_arch_specialization_rejected :: sm90_q8=null/EXISTING_FALLBACK sm90_matmul=generic.matmul_f32
PASS unsupported_toolkit_rejected :: selected=null reason=CUDA driver/toolkit unsupported: old driver
PASS selection_deterministic :: seqSame=true concurrentSame=true cachedSame=true id=sm120.gemv_q8_0_split_exact
PASS backend_runtime_selection :: plan=sm120.gemv_q8_0_split_exact sm120Module=true
```

Verified:
- RTX 5070 Ti selects SM120-compatible implementation (`EXACT_ARCH`, `sm120.gemv_q8_0_split_exact` for eligible Q8_0 `(in=4096, out=4096, seq=1)`).
- Generic implementation remains available and selected when `-Denr.gpu.sm120.enabled=false`, on runtime module unavailability, and for shapes outside measured-safe thresholds (`inDim/outDim < 1024`, batch `seq < 8`).
- Unsupported specializations rejected with diagnostic reasons: non-SM120 mock capabilities (SM90), incompatible toolkit driver (CUDA 12.8 vs PTX 8.8 requirement), small dimensions, and simulated runtime function unavailability.
- Deterministic across 200 sequential + 32 concurrent selections and `KernelPlan` cache; same kernel id every time.

Log: `/tmp/opencode/enr_gpu_regression/test3.log`

---

## Test 4 – Numerical Correctness — **PASS**

Command:
```bash
java --enable-native-access=ALL-UNNAMED -cp ... RegressionOps numerical
```

Identical inputs were run through the CUDA implementation(s) and independent CPU/Java references (generic CUDA = existing kernels; specialized = isolated SM120 Q8_0 kernel where applicable):

| Operation | Inputs / method | Measured difference | Tolerance | Result |
|---|---|---|---:|---|
| RMSNorm | shapes `1×64`, `8×256`, `4×1024`; `CudaBackend.rmsNorm` vs `CpuBackend.rmsNorm` | maxAbsDiff `1.907e-6` | 1e-4 | **PASS** |
| RoPE | `heads=4, headDim=128, ropeDim=64, seq=3, pos0=5`, interleaved + NEOX; `fnRopeLlamaBatch` vs Java reference | maxAbsDiff `3.576e-7` | 1e-4 | **PASS** |
| Quantized MatVec | Q8_0 split, shapes `4096×4096` and `1120×63` (non-multiple-of-4 blocks); generic `gemv_q8_0_split_exact` vs SM120 `sm120_gemv_q8_0_split_exact` and CPU double reference | bit-exact (`maxDiff=0.0`); CPU reference maxAbsDiff `4.75e-6` | bit-exact generic-vs-specialized; 1e-3 CPU | **PASS** |
| Attention | heads/seq/kvLen/headDim `2/2/3/4`, `4/1/5/8`, `8/4/12/64`, `24/1/8/128`; `CudaBackend.attention` vs `CpuBackend.attention` | maxAbsDiff `4.768e-7` | 1e-3 × magnitude | **PASS** |
| KV cache append | `kv_append_batch` FP32 (`kvDim=256, headDim=64, cap=16, pos0=5, seq=3`, second append pos0=9) and `kv_append_batch_f16` (`kvDim=128, cap=8, pos0=2, seq=2`) vs Java reference with zero-initialized caches | FP32 maxDiff `0.0`; FP16 maxDiff `0.0` | FP32 1e-6; FP16 1e-3 | **PASS** |

Log: `/tmp/opencode/enr_gpu_regression/test4.log`

---

## Test 5 – Adapter Regression — **PASS (adapter behavior; GPU subset limited)**

All **17** built-in adapters enumerated from `ArchitectureRegistry.withBuiltins()` were exercised (none silently excluded). Real model artifacts were used where present; adapters without local matching GGUF artifacts were tested with in-memory/GGUF synthetic fixtures and existing adapter contract/reference tests.

| # | Adapter id | Families | Backend / artifact | Initialization | Prefill | Decode | Repeated requests | Resource release | Result |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `llama3` | llama | CPU `/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf` | 233.67 ms | 4683.85 ms (2 tok) | 906.77 ms/tok | exact match | sessions/backend released | **PASS (CPU)**; GPU blocked (2 GB model > free VRAM) |
| 2 | `qwen2` | qwen2 | CPU `qwen2.5-0.5b-instruct-q4_k_m.gguf` | 289.25 ms | 1595.85 ms | 489.63 ms/tok | exact match | released | **PASS (CPU)** |
| 2b | `qwen2` | qwen2 | CUDA same artifact | OOM during prefill | — | — | — | close VRAM 0 after partial init | **BLOCKED (OOM)** §Failed Tests #3 |
| 3 | `qwen3` | qwen3 | CUDA `Qwen3-0.6B-Q4_K_M.gguf` | 1411.39 ms | 20.35 ms | 7.893 ms/tok | exact match (diff 0) | live sessions 0, VRAM released, close 0 | **PASS (GPU fused)** |
| 4 | `llama-layout` | mistral, stablelm, yi, internlm2 | Synthetic `mistral` CPU & CUDA | 37.14 / 57.42 ms | 26.12 / 308.64 ms | 0.305 / 3.432 ms/tok | exact match | CUDA close 0 | **PASS (CPU+CUDA synthetic)**; no real artifacts |
| 5 | `gemma` | gemma | CPU `gemma-2b-it.Q2_K.gguf` | 306.08 ms | 3585.89 ms | 797.05 ms/tok | exact match | released | **PASS (CPU)**; GPU blocked (1.16 GB > free) |
| 6 | `gemma2` | gemma2 | CPU `gemma-2-2b-it-Q4_K_M.gguf` | 293.47 ms | 4203.57 ms | 486.16 ms/tok | exact match | released | **PASS (CPU)**; GPU blocked (1.71 GB > free) |
| 7 | `gemma3` | gemma3 | CUDA `gemma-3-270m-it-Q8_0.gguf` | 1277.46 ms | 13.12 ms | 8.148 ms/tok | exact match | VRAM steady 301,092,864 B, close 0 | **PASS (GPU fused)**; current `DenseFamilyCudaTest#gemma3Cuda` also PASS |
| 8 | `phi2` | phi2 | CPU `phi-2.Q2_K.gguf` | 126.21 ms | 3998.14 ms | 863.71 ms/tok | exact match | released | **PASS (CPU)**; GPU blocked (1.17 GB > free) |
| 9 | `phi3` | phi3 | CPU `Phi-3-mini-4k-instruct-Q4_K_M.gguf` | 88.32 ms | 5571.12 ms | 896.91 ms/tok | exact match | released | **PASS (CPU)**; GPU blocked (2.39 GB > free) |
| 10 | `phimoe` | phimoe | Synthetic CPU & CUDA | 58.24 / 28.41 ms | 32.87 / 391.34 ms | 0.292 / 5.249 ms/tok | exact match | close 0 | **PASS (CPU+CUDA synthetic)**; no real artifact |
| 11 | `nemotron` | nemotron | CPU `Minitron-4B-Base-Q2_K.gguf` | 278.57 ms | 5044.00 ms | 817.26 ms/tok | exact match | released | **PASS (CPU)**; GPU blocked (1.90 GB > free) |
| 12 | `mimo2` | mimo2 | Synthetic CPU & CUDA | 62.28 / 45.35 ms | 56.19 / 322.13 ms | 1.938 / 3.337 ms/tok | exact match | close 0 | **PASS (CPU+CUDA synthetic)**; `Mimo2ReferenceTest` PASS; no real artifact |
| 13 | `deepseek` (V1) | deepseek | CPU `deepseek-moe-16b-base-q2_k.gguf` | 194.55 ms | 13571.52 ms | 1416.82 ms/tok | exact match | released | **PASS (CPU)**; GPU blocked (6.7 GB > free) |
| 14 | `nemotron_h` | nemotron_h | CPU `nvidia_Nemotron-H-8B-Reasoning-128K-Q2_K.gguf` | 259.88 ms | 8861.53 ms | 1768.68 ms/tok | exact match | released | **PASS (CPU)**; GPU blocked (3.16 GB > free) |
| 15 | `qwen35` | qwen35, qwen3next, qwen3_5 | CPU `MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf` | 294.68 ms | 19359.43 ms | 1349.28 ms/tok | exact match | released | **PASS (CPU)**; GPU blocked (9.53 GB > free) |
| 16 | `qwen4exp` | qwen4exp | CPU `qwen4.gguf` | 348.02 ms | 32931.43 ms | 2202.43 ms/tok | exact match | released | **PASS (CPU)**; GPU blocked (36 GB > free) |
| 17 | `deepseek2` | deepseek2 | Synthetic GGUF (`DeepSeekFixtures`) CPU & CUDA | 35.15 / 72.37 ms | 18.36 / 380.14 ms | 0.519 / 2.943 ms/tok | exact match | CUDA close 0 (after 98,304 B steady cache) | **PASS (CPU+CUDA synthetic)**; no real artifact |

Checks per adapter: model initialization completed, prefill (2 tokens) produced finite logits, decode produced finite logits, repeated fresh-session request matched tokens and logits exactly (`repeatDiff=0.000e+00`), and sessions were released (`GpuTransformer` live sessions 0 and `sessionDeviceBytes=0`; CUDA backend close `allocatedVramBytes=0`). No adapter was silently excluded. Model artifacts absent for llama-layout/phimoe/mimo2/deepseek2 are explicitly documented; synthetic fixtures cover their executor initialization/determinism, while real-model GPU validation for these families and large models remains blocked by unavailable free VRAM/missing artifacts.

Logs: `/tmp/opencode/enr_gpu_regression/adapter_*_cpu.log`, `adapter_*_gpu.log`, `adapter_*_cuda.log`, `adapter_unit_tests.log`

---

## Test 6 – Concurrency — **PASS**

Command:
```bash
java --enable-native-access=ALL-UNNAMED -cp ... ConcurrencyHarness \
  /home/petr/.enr/models/cuda-verify/gemma-3-270m-it-Q8_0.gguf 4 3
```

Configuration: one shared model/backend, 4 concurrent sessions with distinct prompts (5–10 tokens), each prefill + 2 decode steps, 3 rounds.

Evidence:
```
CONCURRENCY_WARM executor=GpuTransformer fused=true fallback=null steadyVram=301092864 promptTokens=5 warmTokens=[992, 506]
CONCURRENCY_BASELINE tokens=[[992, 506, 1638], [38167, 236761, 107], [236761, 107, 106], [3493, 3962, 6819]]
CONCURRENCY_ROUND 0 threads=4 elapsedMs=163.53 vram=301092864 deltaFromSteady=0 liveSessions=0 sessionDeviceBytes=0 tokens=[[992, 506, 1638], [38167, 236761, 107], [236761, 107, 106], [3493, 3962, 6819]] allMatch=true
CONCURRENCY_ROUND 1 ... allMatch=true
CONCURRENCY_ROUND 2 ... allMatch=true
CONCURRENCY_RESULT PASS allMatch=true vramStable=301092864
CONCURRENCY_CLOSE vram=0 closed=true
```

Verified:
- Correct output isolation: every concurrent session matched its sequential baseline exactly on first logits (`logitDiff ≤ 1e-6`, actually 0.0) and all tokens.
- KV cache isolation: distinct prompts and independent `KVCache` instances; different prompt token sequences produced distinct baseline outputs; no cross-session contamination.
- No CUDA errors/exceptions across all rounds.
- No memory leaks: `deltaFromSteady=0`, `steadyVram=endVram=301,092,864 B`, `liveSessions=0`, `sessionDeviceBytes=0`.
- Resource cleanup: after model/backend close, `allocatedVramBytes=0`, `closed=true`.

Log: `/tmp/opencode/enr_gpu_regression/test6_concurrency.log`

---

## Test 7 – Performance — **PARTIAL**

Model: `gemma-3-270m-it-Q8_0.gguf` (fits free VRAM; fused `GpuTransformer`). Prompt 32 tokens, 8 decode tokens/session × 3 sessions = 24 decode tokens, 5 prefill repeats, 3 independent process runs per configuration (6 runs total). All 6 runs produced identical token sequence `[64745, 236761, 236743, 107, 236743, 107, 236743, 107, 236743]`.

Commands (repeated 3 times per mode):
```bash
# Generic ENR configuration
java --enable-native-access=ALL-UNNAMED -Denr.gpu.sm120.enabled=false \
  -cp ... PerfHarness /home/petr/.enr/models/cuda-verify/gemma-3-270m-it-Q8_0.gguf 32 8 5 3

# Specialized-property configuration (default)
java --enable-native-access=ALL-UNNAMED -Denr.gpu.sm120.enabled=true \
  -cp ... PerfHarness /home/petr/.enr/models/cuda-verify/gemma-3-270m-it-Q8_0.gguf 32 8 5 3
```

Median across the 3 process runs:

| Metric | Generic ENR (SM120 disabled) | Specialized ENR (SM120 enabled) |
|---|---:|---:|
| TTFT / prefill median (ms) | 6.628 | 8.008 |
| Prefill p95 (ms) | 9.891 | 13.157 |
| Prefill throughput (tok/s) | 4827.9 | 3995.9 |
| Decode TPOT median (ms/token) | 3.204 | 2.549 |
| Decode throughput (tok/s) | 312.2 | 392.3 |
| Steady VRAM (bytes) | 301,092,864 | 301,092,864 |
| Peak VRAM (bytes) | 356,515,840 | 356,515,840 |
| End VRAM after session release (bytes) | 301,092,864 | 301,092,864 |
| Selected decode kernel | `generic.gemv_q8_0_split_exact` | `generic.gemv_q8_0_split_exact` |
| Selected batch kernel | `generic.gemv_q8_0_batch_exact_split` | `generic.gemv_q8_0_batch_exact_split` |

**Important finding / limitation:** Both configurations selected the **generic** Q8_0 kernels for this model because `gemma-3-270m` has `dModel = 640`, below the measured-safe SM120 specialization thresholds (`inDim >= 1024` and `outDim >= 1024`). Therefore the table above measures run-to-run parity/no-regression under external GPU contention (both paths executed the same kernels); it does **not** demonstrate a model-level SM120 speedup. Timings vary significantly due external GPU load; TTFT/decode differences are noise, not a claimed backend improvement.

Isolated SM120 kernel A/B microbenchmark on the current build (fresh run, bit-exact assertion per shape):

| Kernel | Shape | Generic ms | SM120 ms | Speedup |
|---|---|---:|---:|---:|
| Decode | 4096×4096 | 0.01328 | 0.00916 | 1.45x |
| Decode | 8192×4096 | 0.02381 | 0.01573 | 1.51x |
| Decode | 4096×12288 | 0.05942 | 0.05236 | 1.14x |
| Decode | 16384×4096 | 0.12269 | 0.08813 | 1.39x |
| Decode | 4096×127 | 0.02417 | 0.03045 | 0.79x (excluded by threshold) |
| Batch | 4096×4096 seq 16 | 0.10925 | 0.08060 | 1.36x |
| Batch | 8192×4096 seq 8 | 0.09804 | 0.08191 | 1.20x |
| Batch | 4096×4096 seq 4 | 0.05890 | 0.07692 | 0.77x (excluded by threshold) |
| Decode | 248320×4096 | — | — | **SKIPPED_VRAM** (required 1,080,688,640 B; free 699,465,728 B) |

**Test 7 verdict: PARTIAL** — model-level generic-vs-specialized performance parity measured with medians and exact memory accounting (no regression, identical tokens, identical peak VRAM); model-level SM120 speedup is **NOT VERIFIED** because the only available fitting Q8_0 model is below the specialization dimension threshold, the larger Q8_0 MiMo model (9.5 GB) cannot fit under external VRAM contention, and the full-vocabulary head shape is blocked by free VRAM.

Logs: `/tmp/opencode/enr_gpu_regression/test7_perf.log`, `test7_sm120_microbench.log`

---

## Failed Tests / Blockers — Exact Errors and Reproduction

### Failure 1 — `GemvBandwidthTest.measureQ8GemmBandwidth` (pre-existing test; VRAM/OOM)

- **Status:** Error (test failure) in full run and pair run; **not** an implementation functional failure; caused by external GPU process leaving insufficient free VRAM.
- **Exact error:**
  ```
  java.lang.IllegalStateException: Device allocation failed: cuMemAlloc failed: 2
      at ai.enr.compute.cuda.CudaBackend.allocDevice(CudaBackend.java:1154)
      at ai.enr.compute.cuda.CudaBackend.repackQ8_0(CudaBackend.java:1793)
      at ai.enr.compute.cuda.CudaBackend.uploadQuantized(CudaBackend.java:1744)
      at ai.enr.compute.cuda.CudaBackend.uploadQuantized(CudaBackend.java:1699)
      at ai.enr.compute.cuda.CudaBackend.matmulQuantized(CudaBackend.java:1577)
      at ai.enr.tests.GemvBandwidthTest.measureQ8GemmBandwidth(GemvBandwidthTest.java:49)
    Caused by: java.lang.IllegalStateException: cuMemAlloc failed: 2
      at ai.enr.compute.cuda.CudaDriver.cuMemAlloc(CudaDriver.java:311)
  ```
- **Source location:** `enr-tests/src/test/java/ai/enr/tests/GemvBandwidthTest.java:49` (loops 200 reps for Q8 shapes including `{248320, 4096}`, requiring ~1.08 GB raw + ~1.08 GB repack transient, > external-contention free VRAM).
- **Reproduce:**
  ```bash
  cd /home/petr/git/enr-221126
  JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -o -pl enr-tests -am \
    -Dtest=GemvBandwidthTest -Dsurefire.failIfNoSpecifiedTests=false test
  ```
  Requires sufficient free VRAM (observed free ~0.70–1.18 GiB due external `llama-server` using ~14.4–14.6 GiB; test needs >2.2 GiB transient for the vocabulary shape). No source change was made to the test.

### Failure 2 — `MmqMmaNumericalTest` (pre-existing JVM/suite interaction after Failure 1)

- **Status:** Failure in full run and pair run; **PASS when run alone**; reproduced with the pre-existing installed baseline jars as well (not introduced by new backend).
- **Exact error:**
  ```
  org.opentest4j.AssertionFailedError: Q4_K in=768 out=192 seq=100 DP4A-MMQ vs llama.cpp MMQ non-finite at 302 ==> expected: <true> but was: <false>
      at ai.enr.tests.MmqMmaNumericalTest.assertErrors(MmqMmaNumericalTest.java:96)
      at ai.enr.tests.MmqMmaNumericalTest.q4KAndQ6KMmqMmaMatchLlamaCppMathAndExactReference(MmqMmaNumericalTest.java:78)
  ```
- **Source location:** `enr-tests/src/test/java/ai/enr/tests/MmqMmaNumericalTest.java:78` / `:96`; DP4A-MMQ path inside the same test at line 78 and `runDp4a` at lines 353–377.
- **Reproduce (deterministic pair):**
  ```bash
  JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -o -pl enr-tests -am \
    -Dtest=GemvBandwidthTest,MmqMmaNumericalTest -Dsurefire.failIfNoSpecifiedTests=false test
  ```
  Reproduces with current reactor classes **and** with pre-existing `~/.m2` baseline jars (`-pl enr-tests` without `-am`, logs `pair_oldm2.log`). Running `MmqMmaNumericalTest` alone passes (`Tests run: 1, Failures: 0, Errors: 0`, log `mmq_alone.log`). This failure appears triggered by the preceding `GemvBandwidthTest` OOM/context state in the same surefire JVM; root cause is pre-existing test isolation under OOM and was not modified during regression testing.

### Blocker 3 — Qwen2 GPU adapter run (Test 5) OOM

- **Status:** **BLOCKED** on CUDA; CPU run **PASS**.
- **Exact error:**
  ```
  java.lang.IllegalStateException: Device allocation failed: cuMemAlloc failed: 2
    at ai.enr.compute.cuda.CudaBackend.allocDevice(CudaBackend.java:1154)
    at ai.enr.compute.cuda.CudaBackend.uploadQuantized(CudaBackend.java:1723)
    at ai.enr.compute.cuda.CudaBackend.uploadQuantized(CudaBackend.java:1699)
    at ai.enr.compute.cuda.CudaBackend.matmulQuantized(CudaBackend.java:1577)
    at ai.enr.inference.Transformer.matmulWeight(Transformer.java:736)
  ```
  `ModelInstance` reported `executor=GpuTransformer fused=false fallback=unsupported quantized weights (token_embd.weight)` (model's `token_embd.weight` is GGML type 6 = `Q5_0`, 151936×896, 93,592,576 B) before the shared per-op path allocated additional KV/projection weights and exhausted the remaining free VRAM.
- **Source locations:** `CudaBackend.java:1154` / `:1723` / `:1699` / `:1577`, `Transformer.java:736`.
- **Reproduce:**
  ```bash
  CP=$(find /home/petr/git/enr-221126 -maxdepth 3 -path '*/target/classes' -type d | paste -sd:)
  java --enable-native-access=ALL-UNNAMED -cp "$CP:/tmp/opencode/enr_gpu_regression" \
    AdapterRegression run /home/petr/.enr/models/verify-arch/qwen2.5-0.5b-instruct-q4_k_m.gguf cuda 2 2 2
  ```
  CPU equivalent passes (`... backend cpu`). Blocked by external VRAM contention; partially supported quant (`Q5_0` token embedding forces explicit non-fused fallback reason) is pre-existing behavior.

### Other explicitly documented limitations

- No local real model artifacts exist for `llama-layout` (mistral/stablelm/yi/internlm2), `phimoe`, `mimo2`, or `deepseek2`; these four adapters were explicitly covered with synthetic fixtures/unit tests rather than omitted.
- GPU execution for models larger than the ~1 GiB free VRAM (llama3, gemma, gemma2, phi2, phi3, nemotron, deepseek V1, nemotron_h, qwen35/MiMo, qwen4exp) is **BLOCKED** by external contention; their adapter initialization/prefill/decode/repeat/resource-release paths were verified on CPU.
- Full-vocabulary Q8_0 benchmark shape `248320×4096` is **BLOCKED (SKIPPED_VRAM)** (requires 1,080,688,640 B; free 699,465,728 B at final microbenchmark).
- Full Maven reactor test success is **NOT CLAIMED**: all existing unit tests were executed and two `enr-tests` failures are reported above; build, module tests other than those two, adapter tests, numerical, memory, GPU detection, selection, and concurrency passed as evidenced.

---

## Final Verdict

- **PASS:** Build; GPU detection; backend selection; numerical correctness (RMSNorm, RoPE, Quantized MatVec, Attention, KV cache); memory lifecycle; concurrency; all 17 adapter behaviors tested on CPU/synthetic/CUDA subset; existing adapter unit tests.
- **FAIL:** Full existing unit test suite under current external VRAM contention — two pre-existing/VRAM-related failures in `enr-tests` (`GemvBandwidthTest` OOM; cascading `MmqMmaNumericalTest` non-finite in same JVM), with exact errors, source locations and reproducible commands documented above. Neither failure was observed in isolation for `MmqMmaNumericalTest`; both were reproduced against pre-existing baseline artifacts where applicable.
- **PARTIAL:** Performance — model-level generic vs specialized-property medians measured with identical tokens/VRAM and no regression, but model-level SM120 specialization was not selected on the only fitting available Q8_0 model due its 640-dim hidden size; isolated SM120 kernel benchmark shows 1.14–1.51x speedups on qualifying shapes; full-vocab shape blocked by VRAM.
- **BLOCKED:** Large-model GPU adapter runs, qwen2 GPU due OOM, and full-vocabulary benchmark due external `llama-server` VRAM occupancy (~14.4–14.6 GiB). No implementation source code was modified during this test.
