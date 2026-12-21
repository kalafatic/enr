# ENR GPU Implementation Report

**Date:** 2026-12-20  
**Repository:** `/home/petr/git/enr-221126`  
**HEAD:** `00eb1fd543c882a1e4ba65e28c24098b73df2b95` (uncommitted working tree preserved)  
**Companion reports:** `ENR_GPU_BASELINE.md/.json`, `ENR_GPU_ARCHITECTURE_AUDIT.md`, `ENR_GPU_TEST_REPORT.md`, `ENR_GPU_BENCHMARK.md/.json`

---

## 1. Executive Summary

Implemented a modular, capability-driven GPU architecture on top of the existing ENR CUDA backend without replacing the inference engine, adapters, KV cache, session manager or memory management:

1. **Verified GPU capability detection** (`GpuProfile`, `GpuCapabilities`, `GpuDetector`, `GpuSupportStatus`) using driver attribute queries only (no CUDA context creation, no device allocations), separating hardware, toolkit/PTX compatibility, kernel eligibility and runtime readiness.
2. **Declarative kernel registry and selection** (`KernelTier`, `KernelOp`, `ExecutionMode`, `KernelQuery`, `KernelDescriptor`, `KernelSelection`, `KernelRegistry`, `KernelPlan`, `GpuKernelDescriptors`) with 104 built-in descriptors (102 generic existing CUDA kernels + 2 isolated SM120 exact-architecture descriptors), deterministic fallback hierarchy `EXACT_ARCH → COMPATIBLE_FAMILY → GENERIC_CUDA → EXISTING_FALLBACK`, explicit fallback diagnostics, no silent CPU kernel selection, and planning-time selection/caching.
3. **Isolated Blackwell SM120 specialization** (`sm120_kernels.cu` → `enr_sm120_kernels.ptx`, loaded only on exact SM120) for the first priority optimization: Q8_0 aligned split-layout quantized MatVec/MatMul. Generic CUDA kernels remain the reference/fallback. Thresholds restrict the specialized kernel to measured-faster shapes (`inDim >= 1024`, `outDim >= 1024`, batch `seq >= 8`).
4. **Production wiring** to planning-time selection in `CudaBackend` (`matmulQuantized`, Q8_0 decode/batch helpers) and `GpuTransformer` (`gemvWarpAny`, `gemvBatchExtended`, `prepare()` model planning).
5. **Correctness fix** for a pre-existing low-VRAM defect: uncached Q8_0 weight uploads skipped split-layout repack when the LRU cache budget collapsed to 0 under low free VRAM.

**Status labels**

| Area | Status |
|---|---|
| GPU capability detection | **IMPLEMENTED / TESTED** |
| Kernel registry + fallback hierarchy | **IMPLEMENTED / TESTED** (mocked capabilities) |
| Planning-time selection/cache | **IMPLEMENTED / TESTED** |
| SM120 isolated Q8_0 decode/batch kernels | **IMPLEMENTED / TESTED (numerical bit-exact, graph-compatible) / BENCHMARKED (isolated microbenchmark)** |
| Q8_0 uncached repack fix | **IMPLEMENTED / TESTED** |
| Adapter / executor preservation | **IMPLEMENTED / REGRESSION TESTED** (targeted suites) |
| Full-model fused CUDA end-to-end | **BLOCKED** by external VRAM contention (not run) |
| Full reactor test suite | **NOT VERIFIED** in this wave under contention |
| Further SM120 kernels (Q4_K/Q6_K, dequant, RMSNorm+projection, RoPE/KV, attention, graph specialization, coding ops) | **NOT IMPLEMENTED** (registry/extension points ready) |

## 2. Root Cause / Rationale

The baseline GPU implementation was monolithic in dispatch logic: shape/quant decisions were embedded in `GpuTransformer` branches and system properties, device capabilities were limited to name/total memory/SM count, and all SM120-targeted PTX was compiled into the generic resources. That made it impossible to:

- distinguish unsupported hardware/driver/toolkit from unsupported kernel shapes;
- select an isolated architecture specialization without risking generic paths;
- reason about fallback order or reject silent CPU substitution;
- plan kernel choices once per model rather than per launch branch.

The implementation therefore extends `CudaDriver`/`CudaBackend`/`GpuTransformer` with pure data-driven capability/registry/plan objects and one separately compiled PTX module. Existing kernels, tolerances, adapters, optional extension interfaces, memory/KV/session ownership and public APIs are preserved.

## 3. Files and Components Modified / Created

### 3.1 Modified (by this wave)

| File | Changes |
|---|---|
| `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaDriver.java` | Added CUDA device attribute constants (max threads/block, max shared memory/block/opt-in/SM, warp size, registers, L2, async engines, compute capability major/minor, max blocks/SM); `cuDriverGetVersion` now returns 0 on non-success. Existing bindings preserved. |
| `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java` | Constructor now uses `GpuDetector.detect()` while preserving existing fields/behavior; added `capabilities()`, `kernelRegistry()`, `kernelPlan()`, `selectKernel`, `planQuantMatvec`, `planQuantMatmul`, `supportStatus`, `sm120ModuleAvailable`, SM120 handle getters and Q8_0 function selection helpers; loads isolated SM120 module with non-fatal fallback; `supportsMmqMma`/`supportsMultiWarpAttention` now also require verified INT8/FP16 tensor-core capability; `gemvQ8_0Split` and batch path use planned selection; cleanup/close unloads SM120 module and invalidates plan; fixed uncached Q8_0 upload to repack split layout. |
| `enr-runtime/src/main/java/ai/enr/runtime/GpuTransformer.java` | Q8_0 decode/batch dispatch uses `cuda.q8_0DecodeFunction` / `cuda.q8_0BatchFunction`; added `planModelKernels` called from `prepare()` for model-level planning; added `plannedKernels()` diagnostic snapshot; imports for registry types. Existing fused/fallback semantics and tolerances unchanged. |

### 3.2 Created

| File | Purpose |
|---|---|
| `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/GpuProfile.java` | Architecture profiles/families, exact and compatible-family predicates |
| `.../GpuCapabilities.java` | Immutable verified capability snapshot + builder + feature predicates |
| `.../GpuDetector.java` | Driver-query-only detection, PTX header/toolkit compatibility check, injectable probe for tests |
| `.../GpuSupportStatus.java` | Hardware/toolkit/kernel/runtime four-level status |
| `.../KernelTier.java` | Fallback hierarchy ranks |
| `.../KernelOp.java` | Extensible operation kinds |
| `.../ExecutionMode.java` | Decode/prefill/generic mode |
| `.../KernelQuery.java` | Complete selection query with builder |
| `.../KernelDescriptor.java` | Declarative kernel constraints + builder |
| `.../KernelSelection.java` | Immutable selection result + diagnostics |
| `.../KernelRegistry.java` | Deterministic capability/constraint selection, explicit fallback, `selectRequired` |
| `.../KernelPlan.java` | Thread-safe planning-time selection cache with runtime predicate |
| `.../GpuKernelDescriptors.java` | 102 generic CUDA descriptors + 2 SM120 exact-architecture descriptors |
| `enr-compute-cuda/src/main/cuda/sm120_kernels.cu` | Isolated SM120 Q8_0 decode/batch kernel source |
| `enr-compute-cuda/src/main/resources/ai/enr/compute/cuda/enr_sm120_kernels.ptx` | Compiled PTX resource (`.version 8.8`, `.target sm_120`) |
| `scripts/compile_sm120_ptx.py` | NVRTC build script (mirrors existing prefill/hybrid scripts) |
| `enr-compute-cuda/src/test/java/ai/enr/compute/cuda/GpuCapabilityDetectionTest.java` | Fake-probe + real detection tests |
| `.../KernelRegistrySelectionTest.java` | Mocked capability registry/fallback/constraint/plan tests |
| `.../Sm120KernelValidationTest.java` | Parity, determinism, CPU reference, concurrency, lifecycle, selection, CUDA graph tests |
| `.../Sm120KernelBenchmarkTest.java` | Gated A/B microbenchmark (`-Denr.gpu.benchmark=true`) |
| `ENR_GPU_BASELINE.md/.json` | Baseline hardware/architecture/test inventory |
| `ENR_GPU_ARCHITECTURE_AUDIT.md` | Architecture inventory, flows, risks, extension points |
| `ENR_GPU_BENCHMARK.md/.json` | Isolated kernel benchmark evidence and limitations |
| `ENR_GPU_IMPLEMENTATION_REPORT.md` | This report |
| `ENR_GPU_TEST_REPORT.md` | Test verification report |

No database migrations were introduced. No model files, downloaded models, existing benchmark results or prior reports were modified.

### 3.3 Deliberately not changed

- No adapter files or `ArchitectureExecutors` logic changed.
- No new inference engine, backend, memory manager, KV cache, session manager or duplicate CUDA driver/runtime.
- Existing `ComputeBackend`, `HybridKernels`, `MlaKernels` public APIs unchanged.
- Existing generic CUDA PTX resources and kernel behavior preserved; no tolerance weakened, no test disabled.

## 4. Key Implementation Decisions

1. **Detection is allocation-free:** `GpuDetector` uses only `cuInit`, `cuDriverGetVersion`, `cuDeviceGetCount/Get`, `cuDeviceGetName`, `cuDeviceTotalMem_v2`, `cuDeviceGetAttribute`. It does not create a context or allocate VRAM. Toolkit compatibility compares driver CUDA version against conservative minimum versions for bundled PTX ISA (8.8 → CUDA 12.9).
2. **Registry descriptors reflect reality:** Existing modules' PTX targets determine minimum compute capability (`enr_kernels.ptx` sm_90 → min CC 9.0; others sm_120 → min CC 12.0). Generic descriptors are tier `GENERIC_CUDA`; SM120 module descriptors are `EXACT_ARCH` with `targetProfile = BLACKWELL_SM120`.
3. **Explicit fallback, no silent CPU:** `KernelRegistry` never selects a CPU kernel. When no CUDA kernel is eligible it returns `KernelTier.EXISTING_FALLBACK` with reason containing "no silent CPU fallback"; `selectRequired` throws `KernelUnavailableException`. Existing legacy CPU fallback in `CudaBackend.matmulQuantized` for unsupported quant types remains untouched and documented.
4. **Runtime support layer:** Optional SM120 module load happens in `CudaBackend.initModule()`; failure is non-fatal (unload partial module, log warning, set runtime unavailable), and the plan predicate rejects SM120 descriptors so generic kernels remain active.
5. **Planning-time selection:** `KernelPlan` caches selection per unique query; `GpuTransformer.prepare()` pre-plans projection/attention/norm/RoPE/KV selections; dispatch helpers resolve selected Q8_0 handles from the cache.
6. **Evidence-based enablement:** SM120 decode/batch specialization enabled by default only for shapes where measured bit-exact and not slower; `-Denr.gpu.sm120.enabled=false` / `ENR_GPU_SM120=false` forces generic. Batch specialization restricted to `seq >= 8` after `seq=4` measured inconsistent/slower; small grids excluded.

## 5. Build Results

| Command | Result |
|---|---|
| `JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q -o -DskipTests compile` | **PASS** (exit 0) |
| `JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q -o -pl enr-compute-cuda test` | **PASS** — 48 tests, 0 failures, 0 errors, 2 skipped (gated benchmark) |
| `JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q -o -pl enr-inference,enr-runtime -am test` | **PASS** — inference 70 (8 skipped), runtime 15, upstream 0 failures |
| Targeted adapter/CUDA suites in `enr-tests` (`-Dtest=...`) | **PASS** — 8 suites, 44 tests, 0 failures/errors, 13 skipped |
| `mvn -q -o -pl enr-compute-cuda -Dtest=Sm120KernelBenchmarkTest -Denr.gpu.benchmark=true test` | **PASS** — 2 benchmark tests, all measured shapes bit-exact; full-vocab shape skipped for VRAM |

## 6. Remaining Issues and Limitations

1. **Full-model end-to-end verification and benchmark:** **BLOCKED** by unrelated `llama-server` holding ~14.5 GiB VRAM (≈0.86 GiB free). Real-model fused path, prefill/decode throughput vs pre-change, and `llama.cpp` comparison were not run and are not claimed.
2. **Full-vocabulary (`248320 x 4096`) Q8_0 benchmark shape:** **BLOCKED** (requires ~1.08 GB, free ~0.907 GB).
3. **Full Maven reactor:** **NOT VERIFIED** in this wave under contention; prior approved baseline reports remain the reference (608 tests PASS in stabilization wave).
4. **Pre-SM120 quant/prefill/hybrid CUDA:** four bundled PTX modules target `sm_120`; capability/registry now correctly reject them on lower hardware rather than assume support. Generic cross-architecture PTX compilation was not implemented.
5. **Other priority optimizations not implemented:** Q4_K/Q6_K SM120 specialization, dequantization, RMSNorm+projection fusion, RoPE/KV cache, attention specialization, CUDA graph specialization, coding-workload optimizations (prefix cache/prompt lookup/structured output/coding context). Registry ops/tiers are extensible for these.
6. **Contention variance:** benchmark timings varied across runs; selection thresholds are conservative and the benchmark report documents both runs honestly.
