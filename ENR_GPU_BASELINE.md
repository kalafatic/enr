# ENR GPU Baseline

**Date:** 2026-12-20  
**Repository:** `/home/petr/git/enr-221126`  
**HEAD:** `00eb1fd543c882a1e4ba65e28c24098b73df2b95` (uncommitted working tree preserved; no Git mutations)  
**Companion JSON:** `ENR_GPU_BASELINE.json`

---

## 1. Executive Summary

This baseline records the existing ENR GPU/CUDA implementation before the modular GPU architecture work: the runtime already has a single CUDA backend (`CudaBackend`) with 143 registered kernel function handles across five embedded PTX resources, a shared FFM CUDA driver binding (`CudaDriver`), a fused dense transformer executor (`GpuTransformer`), optional hybrid/MLA kernel extension interfaces, CUDA graph capture/replay, quantization-block-aware kernels (`Q4_K`, `Q6_K`, `Q8_0`, `Q5_K`, `Q2_K`, `Q3_K`) and an existing adapter hierarchy.

What was **missing** at baseline:

- No verified GPU capability model distinguishing hardware, toolkit/driver PTX compatibility, kernel eligibility and runtime readiness.
- No declarative kernel registry or architecture-aware selection/fallback plan. Dispatch decisions were scattered hard-coded branches and system properties.
- No isolated Blackwell SM120 kernel module; all existing SM120-targeted kernels were compiled directly into the generic prefill/hybrid/quant/fused PTX resources.
- No explicit selection outcome that rejects silent CPU substitution.
- A pre-existing Q8_0 correctness defect on the uncached weight path under low free VRAM: an unpinned Q8_0 weight whose raw size exceeded the reduced cache budget was uploaded without the aligned split repack, while Q8_0 consumers expected the repacked layout. This was exposed while adding low-VRAM tests and fixed during implementation.

## 2. Environment and Verified Hardware

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti |
| Driver | 595.112.07 |
| CUDA driver API version | 13.2 (`cuDriverGetVersion` = 13020) |
| Compute capability | 12.0 (`sm_120`, Blackwell) |
| Verified VRAM (`cuDeviceTotalMem_v2`) | 16,611,278,848 B (15,841 MiB) |
| SM count | 70 |
| Warp size | 32 |
| Max threads/block | 1024 |
| Max threads/SM | 1536 |
| Max blocks/SM | 24 |
| Shared memory/block | 49,152 B |
| Shared memory/block opt-in | 101,376 B |
| Shared memory/SM | 102,400 B |
| Registers/block | 65,536 |
| Registers/SM | 65,536 |
| L2 cache | 50,331,648 B (48 MiB) |
| Async engines | 2 |
| Java | OpenJDK 25.0.5.1 (`JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64`) |
| Maven | 3.8.7 |
| Bundled PTX ISA | 8.8 (requires driver CUDA >= 12.9; detected driver 13.2 satisfies) |
| NVRTC tooling | `~/.local/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib` (used by build scripts; not a runtime dependency) |

**External contention:** an unrelated `/usr/local/lib/ollama/llama-server` (PID from external benchmark job) held ~14.5 GiB VRAM for most of this session, leaving ~0.86–1.03 GiB free. No external process was terminated. Small kernel tests and microbenchmarks fit in remaining VRAM; real-model end-to-end CUDA tests and the full-vocabulary `248320 x 4096` Q8_0 benchmark shape did not.

## 3. Existing CUDA Architecture at Baseline

### 3.1 Backend and Driver

- `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java` — single `ComputeBackend`, `HybridKernels`, `MlaKernels` implementation. Owns:
  - shared process-wide CUDA context (`acquireSharedContext`) and per-backend PTX modules;
  - weight/device-tensor caches, scratch pool, resident hybrid state/KV buffers;
  - quantized-weight cache and Q8_0 split-layout repack;
  - 143 registered kernel function handles (`kernelNames.put` count);
  - optional CUDA graph capture/replay with dedicated stream and ring-buffered async parameters;
  - optional per-kernel event profiler.
- `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaDriver.java` — FFM bindings to `libcuda.so.1`: init, driver/device queries, context, memory, module/function, launch, streams, graphs, events, function attributes. Baseline supported SM count and total memory; compute capability, warp size, shared-memory limits and toolkit compatibility were not queried.
- `enr-compute/src/main/java/ai/enr/compute/{ComputeBackend,HybridKernels,MlaKernels,DeviceInfo,Backends,DeviceType}.java` — backend contract and ServiceLoader discovery.
- `enr-compute-cuda/src/main/resources/META-INF/services/ai.enr.compute.ComputeBackend` registers `ai.enr.compute.cuda.CudaBackend`.

### 3.2 PTX Modules and Targets

| Resource | PTX target | Role |
|---|---|---|
| `enr_kernels.ptx` | `sm_90` | base `matmul`, `matmulT`, `rmsnorm`, `silu_mul`, elementwise/softmax |
| `enr_quant_kernels.ptx` | `sm_120` | basic `gemv_q4_k`, `gemv_q6_k` |
| `fused_kernels.ptx` | `sm_120` | fused rope/KV append/decode attention/embedding/dequant block |
| `enr_hybrid_kernels.ptx` | `sm_120` | hybrid/Qwen35/MiMo Q8_0, delta rule, conv1d, gated RMSNorm, hybrid attention, Mamba-2 |
| `enr_prefill_kernels.ptx` | `sm_120` | warp/batch Q4_K/Q6_K, Q5_K/Q2_K/Q3_K/IQ4_NL, Q8_0 split repack/GEMV/batch, MMQ/MMA, attention prefill/decode, row norm, embeddings, RoPE/KV batch, MLA decode |

All resources declare `.version 8.8`. `enr_kernels.ptx` targets `sm_90` while the other four target `sm_120`; this was documented as a compatibility risk before adding capability-tiered registration.

### 3.3 Execution Paths and Existing Fallbacks

- `ArchitectureExecutors.create(...)` chooses executors from the registered adapter's `ExecutorKind`:
  - `STANDARD` + `CudaBackend` → `GpuTransformer`; CPU backend → `Transformer`.
  - `HYBRID` → `HybridTransformer` (uses `HybridKernels` when CUDA is active).
  - `DEEPSEEK` → `DeepSeekTransformer` (uses `MlaKernels`).
  - `NEMOTRON_H` → `NemotronHTransformer`.
  - `QWEN4` → `Qwen4Transformer`.
- `GpuTransformer extends Transformer` executes the complete fused dense forward on device (standard and spec-extended dense paths), with explicit `fallbackReason` when incompatible (e.g. non-RoPE, unsupported head geometry, MoE, attention sinks/value scaling, per-layer KV schedule, missing tensors, unsupported quant/alignment). When not fused, inherited per-op `Transformer` execution is used and reported.
- `GpuTransformer` supported quantized projection formats: `Q4_K`, `Q6_K`, `Q8_0`, `Q5_K`, `Q2_K`, `Q3_K` (`projectionError`). Standard fused path requires `dModel/dff/kvDim % 256 == 0`; extended path handles other aligned sizes with `Q4_K`/`Q6_K`/`Q8_0`/`Q5_K`/`Q2_K`/`Q3_K`.
- `CudaBackend.matmulQuantized` has existing CPU fallback (`CpuBackend.matmulQuantized`) for unsupported/unavailable cases and for quant types not covered by native kernels. `ModelManager.selectBackend` falls back to CPU when `"cuda"` is requested and `allowCudaFallback` is true; otherwise it throws.
- `GpuTransformer` has many A/B properties (`enr.decode.mmvq`, `enr.prefill.mmq.mma`, `enr.prefill.attention.mma/warps/ktile`, `enr.kv.precision`, `enr.decode.split.*`, `enr.cuda.graphs`, etc.) that encode existing dispatch choices.

### 3.4 Adapter Inventory (preserved)

Registered/inherited architecture adapters in `enr-inference/src/main/java/ai/enr/inference/arch/`:
`AbstractDenseTransformerAdapter`, `AbstractStandardTransformerAdapter`, `ArchitectureAdapter`, `ArchitectureDescriptor`, `ArchitectureRegistry`, `DeepSeekAdapter`, `DeepSeekV1Adapter`, `DenseMoeSpec`, `DenseTransformerLayout`, `DenseTransformerSpec`, `ExecutionPlan`, `ExecutionPlanner`, `Gemma2Adapter`, `Gemma3Adapter`, `GemmaAdapter`, `GgufModelView`, `Llama3Adapter`, `LlamaLayoutAdapter`, `Mimo2Adapter`, `ModelIntrospector`, `NemotronAdapter`, `NemotronHAdapter`, `Phi2Adapter`, `Phi3Adapter`, `PhiMoeAdapter`, `Qwen2Adapter`, `Qwen35Adapter`, `Qwen3Adapter`, `Qwen4ExpAdapter`, `QwenHybrid`, `RuntimeCapabilities`.

No adapter, inference engine, KV cache, session manager or memory manager was replaced or duplicated.

## 4. Baseline Test Inventory and Prior Evidence

Existing CUDA-focused test classes include:

- `enr-compute-cuda`: `CudaBackendTest` (16), `CudaHybridKernelTest` (4), `CudaContextLifecycleTest` (2).
- `enr-tests`: `CudaOpsCorrectnessTest`, `QuantizedCudaKernelTest`, `MmqMmaNumericalTest`, `MultiWarpAttentionTest`, `PrefillKernelsTest`, `GpuTransformerCorrectnessTest`, `GpuConcurrentTest`, `GpuLongContextTest`, `GpuPrefillAndLifecycleTest`, `CudaStabilizationBenchmarkTest`, `CudaConcurrencyLifecycleStressTest`, `CudaMutableUploadTest`, `NumericalConsistencyDiagnosticsTest`, `DenseExtensionKernelsTest`, `Mamba2CudaTest`, `RealQuantizedCudaTest`, `DecodeGraphMmvqTest`, `QuantizedCudaLogitsTest`, etc. (many model/path gated).

Prior reports already in the repository and preserved:

- `ENR_CUDA_STABILIZATION_REPORT.md/.json` — 13 real-model families CPU/CUDA verified; 608 tests/0 failures/107 skipped at that time; numerical consistency fixes.
- `ENR_CUDA_ARCHITECTURE_EXECUTION_REPORT.md/.json`
- `ENR_CUDA_PERFORMANCE_REPORT.md`
- `ENR_DECODE_CUDA_GRAPHS_MMVQ_OPTIMIZATION_REPORT.md/.json`
- `ENR_BLACKWELL_INT8_MMQ_PORTING_REPORT.md`
- `ENR_BLACKWELL_MULTI_WARP_FLASH_ATTENTION_REPORT.md`
- `ENR_GPU_PROFILE.md`
- `ENR_OOP_CONSOLIDATION_REPORT.md/.json`

Prior external universal benchmark harness/results remain under `/tmp/enr-universal-benchmark/` and were not overwritten.

## 5. Baseline Verification Performed in This Wave

All commands used `JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64`:

| Check | Result | Notes |
|---|---|---|
| `mvn -q -o -DskipTests compile` | **PASS** | Full reactor compile, Java 25 |
| `mvn -q -o -pl enr-compute-cuda test` (final, after changes) | **PASS** | 48 tests, 0 failures, 0 errors, 2 skipped (gated benchmark) |
| `mvn -q -o -pl enr-inference,enr-runtime -am test` | **PASS** | `enr-inference` 70 tests/8 skipped; `enr-runtime` 15 tests; upstream modules 0 failures |
| Targeted adapter/CUDA regression suites in `enr-tests` (8 suites) | **PASS** | 44 tests, 0 failures, 0 errors, 13 skipped |
| Real-model fused CUDA tests | **BLOCKED** | External `llama-server` occupies ~14.5 GiB; no free-VRAM window for model-size allocations |
| Full reactor tests | **NOT VERIFIED in this wave** | Earlier stabilization baseline: 608 tests PASS; do not claim current full reactor PASS under contention |
| SM120 kernel A/B microbenchmark | **PASS (small shapes)** | See `ENR_GPU_BENCHMARK.md`; full-vocab shape skipped for VRAM |

## 6. Baseline Limitations / Risks

1. **No generic cross-architecture PTX:** four core PTX resources target `sm_120`; only the base module targets `sm_90`. Running prefill/quant/hybrid kernels on pre-SM120 hardware cannot work without separate generic PTX resources. Capability detection/registry now makes this explicit rather than silently assuming support.
2. **Scattered dispatch logic:** hard-coded `GpuTransformer` shape/quant branches and system properties made triage and extension error-prone.
3. **Low-VRAM correctness defect:** uncached Q8_0 upload skipped split repack when the cache budget collapsed to 0; fixed in implementation (see `ENR_GPU_IMPLEMENTATION_REPORT.md`).
4. **CPU fallback visibility:** existing `CudaBackend.matmulQuantized` CPU fallback for unsupported quant types remains explicit legacy behavior, not a kernel-registry selection. New selection code never selects a CPU kernel; fallback outcomes are explicit.
5. **Contention:** external GPU process prevents real-model end-to-end and full-vocabulary benchmarks in this wave; reported measurements are isolated kernel microbenchmarks with contention caveats.
