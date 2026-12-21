# ENR GPU Test Report

**Date:** 2026-12-20  
**Repository:** `/home/petr/git/enr-221126`  
**Java:** OpenJDK 25.0.5.1 (`JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64`)  
**GPU:** NVIDIA GeForce RTX 5070 Ti, SM 12.0, driver CUDA 13.2  
**External state:** unrelated `llama-server` held ~14.5 GiB VRAM during runs (~0.86 GiB free)

---

## 1. Executive Summary

| Verification area | Status | Evidence |
|---|---|---|
| Reactor compile | **PASS** | `mvn -q -o -DskipTests compile` exit 0 |
| `enr-compute-cuda` test module | **PASS** | 48 tests, 0 failures, 0 errors, 2 skipped (gated benchmark) |
| `enr-inference` + `enr-runtime` (+ upstream `-am`) | **PASS** | inference 70 tests / 8 skipped; runtime 15 / 0 skipped; upstream modules 0 failures |
| Targeted adapter + CUDA regression suites (`enr-tests`) | **PASS** | 8 suites, 44 tests, 0 failures/errors, 13 skipped |
| SM120 isolated kernel benchmark (`-Denr.gpu.benchmark=true`) | **PASS** | 2 tests; bit-exact on all measured shapes; full-vocab shape skipped for VRAM |
| Real-model fused CUDA tests | **BLOCKED** | External VRAM contention; not executed |
| Full Maven reactor | **NOT VERIFIED** | Blocked by same contention; prior stabilization baseline 608 tests PASS |
| Real no-GPU hardware environment | **NOT TESTED** | No-GPU behavior simulated with fake driver probe + unavailable capability snapshots |

## 2. New Test Suites and Coverage Mapping

### 2.1 `GpuCapabilityDetectionTest` (8 tests, PASS)

Pure fake-probe tests plus real driver detection:

- missing driver → unavailable with reason and unknown profile;
- `cuInit` failure, zero devices, out-of-range ordinal → explicit unavailability;
- SM120 attributes read exactly (CC 12.0, 70 SMs, warp 32, limits, 48 MiB L2, driver 13.2, toolkit true, feature flags true);
- toolkit support is independent of hardware: driver CUDA 12.8 with bundled PTX 8.8 → hardware available, toolkit unsupported with reason;
- profile family compatibility for SM120 family vs SM121 (family fallback allowed, exact match not);
- feature thresholds for CC 5.2 and 7.5;
- real detection returns verified properties or a non-empty unavailability reason.

This verifies detection does not create a context/allocation (the probe interface exposes only query methods; `GpuDetector` only calls them) and distinguishes hardware/toolkit/kernel/runtime layers.

### 2.2 `KernelRegistrySelectionTest` (10 tests, PASS)

Pure mocked capability snapshots:

- exact SM120 kernel selected on Blackwell when validated/enabled and runtime available;
- disabled SM120 config falls back to generic `generic.gemv_q8_0_split_exact`;
- dimension guards: small `inDim` or `outDim` rejects SM120 and selects generic with explanatory `considered` entry;
- runtime-unavailable SM120 descriptor rejected via predicate → generic fallback;
- synthetic fallback hierarchy exact → compatible family → generic → explicit fallback (tested CC 12.0 / 12.1 / 9.0 / 8.6 / 7.5);
- no eligible CUDA kernel returns explicit `EXISTING_FALLBACK` with reason mentioning no silent CPU fallback; `selectRequired` throws `KernelUnavailableException` with diagnostics;
- unavailable hardware and unsupported toolkit reported before descriptor selection;
- constraints verified for quantization type, alignment, mode/sequence, batch size, attention geometry, context length, VRAM available/total demand, feature flags (INT8 tensor cores etc.);
- built-in selections: Q4_K warp, Q4_K/Q6_K MMQ-MMA, Q8_0 small/large decode/batch, attention prefill multi-warp vs ext, attention decode context;
- `KernelPlan` cache identity, thread-safe concurrent selection (8 threads), invalidation.

### 2.3 `Sm120KernelValidationTest` (6 tests, PASS on real SM120)

- selection/module state reflects profile, property and runtime module availability; `GpuSupportStatus` hardware/toolkit/kernel/runtime all true after `ensureFusedReady`;
- SM120 decode kernel bit-exact vs generic and within 1e-3 vs independent CPU reference for `(1280,97)`, `(1120,63)`, `(512,128)`, `(4096,127)`, `(2048,64)`; repeated execution deterministic;
- SM120 batch kernel bit-exact vs generic for `(1280,63,seq9)`, `(2048,97,seq17)`, `(512,128,seq3)`; all outputs finite;
- `CudaBackend.matmulQuantized` Q8_0 matches CPU within 1e-3, uses SM120 selection for eligible `(2048,1024)` shape; fresh backend float matmul releases VRAM to 0;
- concurrent Q8_0 matvec across 4 threads (eligible `(2048,1024)` shape) matches CPU within 1e-3; close releases allocations to 0;
- selected kernel captured/replayed through CUDA graph matches direct launch bit-exactly; graph count returns to 0.

### 2.4 `Sm120KernelBenchmarkTest` (2 tests; skipped by default, PASS with `-Denr.gpu.benchmark=true`)

- 5 interleaved A/B rounds, CUDA event timing, bit-exact assertion per shape;
- measured shapes and results recorded in `ENR_GPU_BENCHMARK.md/.json`;
- full-vocabulary shape explicitly reports `SKIPPED_VRAM` with required/free bytes instead of failing/OOM.

## 3. Existing Regression Verification

### 3.1 `enr-compute-cuda` module (final run)

Command: `mvn -q -o -pl enr-compute-cuda test`

| Suite | Tests | Failures | Errors | Skipped |
|---|---:|---:|---:|---:|
| `CudaBackendTest` | 16 | 0 | 0 | 0 |
| `CudaHybridKernelTest` | 4 | 0 | 0 | 0 |
| `CudaContextLifecycleTest` | 2 | 0 | 0 | 0 |
| `GpuCapabilityDetectionTest` | 8 | 0 | 0 | 0 |
| `KernelRegistrySelectionTest` | 10 | 0 | 0 | 0 |
| `Sm120KernelValidationTest` | 6 | 0 | 0 | 0 |
| `Sm120KernelBenchmarkTest` | 2 | 0 | 0 | 2 |
| **Total** | **48** | **0** | **0** | **2** |

Notable existing outputs confirming preservation:

- Existing Q8_0 dispatch boundaries (seq 1/2/31/32/33/64/129, odd dims, unaligned in) still match CPU within original tolerances (exact paths ≤1e-5, MMA bounded drift).
- Scratch-limit fallback test (`out=65537`, `in=4096`) passes (exact batch path).
- `CudaBackendTest` includes `quantizedQ8_0DecodeMatchesCpu`, deterministic repeated execution, VRAM accounting, profiler, graph/lifecycle tests.
- `CudaContextLifecycleTest` verifies shared context binding across platform/virtual threads and concurrent backend init/unload.

### 3.2 `enr-inference` + `enr-runtime` (+ upstream `-am`)

Command: `mvn -q -o -pl enr-inference,enr-runtime -am test`

- `enr-inference`: 70 tests, 0 failures, 0 errors, 8 skipped (gated model tests).
- `enr-runtime`: 15 tests, 0 failures, 0 errors, 0 skipped.
- Included upstream `enr-core`, `enr-model-loader`, `enr-tokenizer`, `enr-compute`, `enr-compute-cpu`, `enr-compute-cuda` all 0 failures.

### 3.3 Adapter / CUDA regression suites in `enr-tests`

Command: `mvn -q -o -pl enr-tests -am -Dsurefire.failIfNoSpecifiedTests=false -Dtest=AdapterIsolationTest,AdapterReuseTest,ArchitectureFrameworkTest,DenseTransformerLayoutTest,DenseFamilyRealModelTest,NewArchitectureRuntimeTest,DualBackendTest,CudaOpsCorrectnessTest,QuantizedCudaKernelTest,MmqMmaNumericalTest test`

Result: **PASS** — 8 freshly executed suites in `enr-tests`, 44 tests, 0 failures, 0 errors, 13 skipped (property-gated model cases); zero regressions observed.

## 4. Tests Required by Task vs Coverage

| Required test area | Coverage | Status |
|---|---|---|
| GPU detection | `GpuCapabilityDetectionTest` (fake probe + real) | **TESTED** |
| Backend/kernel selection with mocked capabilities | `KernelRegistrySelectionTest` | **TESTED** |
| Generic vs specialized compatibility | `Sm120KernelValidationTest` bit-exact parity + CPU ref | **TESTED** |
| Adapter regression | `enr-inference` full module + targeted adapter/runtime suites | **TESTED (targeted)** |
| Memory lifecycle | `Sm120KernelValidationTest` VRAM accounting/close; existing `CudaBackendTest`, `CudaContextLifecycleTest` | **TESTED** |
| Concurrent execution | `Sm120KernelValidationTest.concurrentQ8_0MatvecExecution...`; existing `CudaContextLifecycleTest` | **TESTED** |
| CUDA graph compatibility | `Sm120KernelValidationTest.selectedKernelIsCudaGraphCompatible` | **TESTED** |
| No-GPU environment | Fake probe missing driver/zero devices + unavailable capability selection + toolkit unsupported | **TESTED (simulated)**; real no-GPU host **NOT TESTED** |
| Real-model end-to-end fused CUDA | Existing property-gated tests not runnable under current VRAM contention | **BLOCKED** |

## 5. Limitations

- External GPU process prevented real-model and full-reactor test execution; no tests were disabled or tolerances weakened to work around this.
- The gated benchmark test is skipped in normal test runs (as designed) and was executed separately with `-Denr.gpu.benchmark=true`.
- A real no-GPU host was not available; behavior was verified via the injectable probe and unavailable capability snapshots.
- `enr-tests` was verified via targeted suites rather than the full module.
