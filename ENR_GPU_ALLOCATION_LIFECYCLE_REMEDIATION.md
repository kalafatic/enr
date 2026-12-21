# ENR — GPU Allocation Lifecycle and OOM Recovery Remediation

**Date:** 2026-12-20  
**Repository:** `/home/petr/git/enr-221126`  
**HEAD:** `00eb1fd543c882a1e4ba65e28c24098b73df2b95`  
**Hardware:** NVIDIA GeForce RTX 5070 Ti, SM 12.0 (`BLACKWELL_SM120`), 15,841 MiB reported, driver 595.112.07, CUDA driver 13.2  
**Runtime:** OpenJDK 25.0.5.1, Maven 3.8.7 (offline reactor build)  
**Scope:** Targeted remediation inside the existing shared `CudaBackend` allocation/lifecycle infrastructure. No new allocator, memory manager, execution engine, or runtime was introduced. SM120 kernels and selection thresholds were not modified. No Git mutations or destructive operations were performed.

---

## 1. Original Defects and Reproduction Evidence

The prior real-model validation documented these confirmed allocation/lifecycle defects:

1. **Uncached Q8_0 upload leak (6,528,000 B observed):**
   - `/tmp/opencode/enr_sm120_validation/alloc_recovery.log`:
     - `AFTER_BLOCKER allocated=554,762,240`
     - 6.5 MB Q8_0 upload via `matmulQuantized` succeeded through the non-cacheable path; after return `allocated=561,290,240` (increase `6,528,000 B`) and the allocation stayed resident after the caller finished.
   - Root cause: `CudaBackend.matmulQuantized` kept `dw` under the comment "dw stays resident in the quantized weight cache" and did not release it; when `uploadQuantized` took the non-cacheable path, the returned buffer was **not** in the cache and was never owned/released by any caller. The same pattern existed in `denseMlpQ8`, `deltaNetQ8Decode` and `deltaBlockQ8Decode` which called `uploadQuantized(w).ptr` without tracking the returned allocation.
2. **Q8_0 repack allocation failure leak (27,204,096 B observed):**
   - `/tmp/opencode/enr_sm120_validation/alloc_recovery2.log`:
     - `BLOCKER allocated req=546,373,632`
     - `MATMUL_UPLOAD_FAILED expected: ... cuMemAlloc failed: 2`
     - `AFTER_FAILED_MATMUL allocated=573,577,728 peak=573,577,768 free=5,308,416`
     - `FAILED_MATMUL_MEMORY_DROP bytes=27,262,976 rawSize=27,200,000`
     - After freeing the blocker, `AFTER_UNBLOCK allocated=27,204,096` remained leaked.
   - Root cause: `repackQ8_0` allocated the repacked buffer before any exception handler; if `allocDevice(rawSize)` failed, the original raw GPU buffer was not released. `uploadQuantized` also did not wrap the repack call in rollback logic.
3. **Low-VRAM cache interaction:**
   - `effectiveWeightCacheLimit()` used `free + quantWeightCacheBytes - reserve`; when free VRAM fell below the reserve (~`max(512 MiB, min(2 GiB, total/16))` ≈ 990 MiB on this GPU), the budget became 0 and every quantized upload entered the uncached path described above. The reserve behavior itself is a deliberate guard and was **not** increased; the leak and missing ownership were the defects.
4. **Partial-allocation / exception-safety gaps:**
   - Several multi-allocation operations acquired buffers before their `try/finally` (`matmul`, `matmulStableWeight`, `matmulQuantized`, `rmsNorm`, `softmaxRows`, `silu`, `siluMul`, `add`, `mul`, `matmulT`, `maskedSoftmax`, `rowNorm`, `gatedActivation`, `inplaceActivation`).
   - `GpuTransformer.newSession()` allocated KV/scratch sequentially without rollback if a later allocation failed.
   - `residentStatePtr` / `residentKvPtr` allocated a new buffer and uploaded before registering it; upload failure leaked the new allocation.
   - `uploadStableFloats` budget rejection returned an untracked pointer; close did not free it, and repeated calls for the same model array (e.g., hybrid per-layer stable norms) could create accumulating copies.
   - `uploadMlaWeight` released its lock between lookup and insertion, allowing duplicate concurrent uploads to overwrite/leak.
   - Cache eviction had no "in-use" protection: a cached weight returned to an active operation could be evicted/freed by another thread's upload while kernels still referenced it.
5. **Cleanup diagnostics were silent:**
   - `freeDeviceNow` ignored `cuMemFree` errors; `close()` reset `allocatedBytes` to 0 unconditionally, masking leaks/cleanup failures. `close()` could not distinguish reclaim success from failed frees.
6. **Prior low-VRAM failure context:**
   - `GemvBandwidthTest` failed with `cuMemAlloc failed: 2` under external VRAM exhaustion; the subsequent `MmqMmaNumericalTest` pair failure was reproduced in the same JVM after that OOM. Clean reruns with sufficient VRAM passed. Diagnostic harnesses (`LowMemDp4a`, `AllocRecoveryHarness`, `PairDiagnostic`) showed DP4A returning unchanged/non-finite data only at ~11–16 MB free while a healthy context recovered after blocker release.

---

## 2. Exact Root Causes (Source References)

All paths below refer to the current modified source with pre-existing uncommitted changes preserved.

| Defect | Source location | Root cause |
|---|---|---|
| Uncached Q8 weight leak | `CudaBackend.matmulQuantized` (finally released only `dx`, `dy`; comment "dw stays resident in cache") | `uploadQuantizedInternal` non-cacheable branch returned a non-cache-owned pointer; no caller released it. Same in `denseMlpQ8`, `deltaNetQ8Decode`, `deltaBlockQ8Decode` using `uploadQuantized(...).ptr`. |
| Repack rollback leak | `CudaBackend.repackQ8_0`, previously `long repacked = allocDevice(rawSize)` outside try | Allocation failure escaped before any cleanup; raw buffer had no rollback owner. |
| Uncached uploads with low cache limit | `CudaBackend.effectiveWeightCacheLimit` + `uploadQuantizedInternal` | Cache budget intentionally becomes 0 below reserve; combined with missing release of non-cacheable buffers this caused repeated leaks. |
| Cache use-after-free under concurrent eviction | `CudaBackend.CachedWeight` / `evictOldestWeight` | Cached entries had only `pinned` flag; an entry checked out for an active operation had no lease/refcount and could be evicted and freed by another upload thread. |
| Partial allocation leaks | Allocations before `try/finally` in the multi-buffer ops listed in §1; `GpuTransformer.newSession`; `residentStatePtr`/`residentKvPtr`; `uploadStableFloats`; `uploadMlaWeight` | No transactional ownership/rollback on failure paths. |
| Session state corruption on failed forward (hybrid) | `HybridTransformer.forward` / `forwardHidden` | Failed layer update could leave recurrent/conv state and partial KV entries advanced. Added session invalidation on failure. |
| Silent cleanup failure | `CudaBackend.freeDeviceNow`, `close()` | `cuMemFree` result ignored; close forced `allocatedBytes=0`. |
| Missing transaction diagnostics | `CudaBackend` | No allocation/failure/cleanup counters or public diagnostic getters for verification. |

---

## 3. Existing Ownership Mechanisms Reused

No second allocator or GPU memory manager was introduced. The remediation extends the existing mechanisms inside `CudaBackend`:

- `allocDevice` / `freeDevice` / `freeDeviceNow` and existing power-of-two scratch pool + `scratchPoolPtrs` double-free guard (`SCRATCH_POOL_MAX_BYTES`, `SCRATCH_POOL_MAX_CLASSES`).
- `quantWeightCache` LRU map + existing `CachedWeight` + `pinned` semantics + existing `effectiveWeightCacheLimit` reserve/cap policy.
- Existing pointer index pattern `cachedFloatTensors` (now mirrored by `cachedWeightByPtr` for quantized entries, and `detachedWeightAllocations` for the legacy raw-pointer hook).
- Existing `deviceCache` (`WeakHashMap<float[], DeviceTensor>`) for stable model arrays.
- Existing `residentBuffers` / `residentTracked` weak-key session-state maps and `residentLock`.
- Existing shared CUDA context (`SHARED_CONTEXT_LOCK`, `sharedContext`), `bindContext`, `syncDevice`, `stagingLock`/`staging` pinned host staging.
- Existing session cleanup: `GpuTransformer.FusedSession` / `freeSession` / `grow` rollback, `HybridTransformer.releaseSession` / `releaseAllSessions` / `clearResidentBuffers`, `ModelInstance` deferred close while generations are active.
- Existing `KVCache` lazy growth and layer layout.

Additions are limited to ownership metadata and diagnostics on these existing objects: `CachedWeight.key`, `activeUses`, `quantWeightCacheReclaimableBytes`, `cachedWeightByPtr`, `detachedWeightAllocations`, atomic counters (`activeAllocationCount`, `deviceAllocationCount`, `deviceFreeCount`, `allocationFailureCount`, `cleanupFailureCount`), and `DeviceTensor.owner/leased` flags.

---

## 4. Changes Made and Rationale

### 4.1 `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java`

1. **Ownership-aware `DeviceTensor` and lease tracking**
   - `DeviceTensor` now carries `(ptr, bytes, CachedWeight owner, boolean leased)`.
   - `uploadQuantized(w)` checks out cached weights with an operation lease (`activeUses++`); `release(DeviceTensor)` decrements the lease and does not free cache-owned memory.
   - Non-cacheable uploads return an unleased, caller-owned temporary; `release` frees them through `freeDevice`.
   - `CachedWeight` records its `QuantKey`, `activeUses`; `cachedWeightByPtr` enables O(1) explicit ownership checks; `evictOldestWeight` skips `pinned` or `activeUses > 0` entries.
   - `freeCachedWeightExplicitly` rejects freeing a leased entry, frees once via `freeDeviceNow`, and removes cache/index/counters atomically.
2. **Transactional upload/repack**
   - `uploadQuantizedInternal` allocates/uploads/repacks inside rollback protection; successful ownership transfers to the cache (or returned temporary) only after every stage succeeds.
   - On upload or cache-insertion failure, the new pointer is freed; cache map/counters/index are rolled back; original exception is preserved and cleanup failure is attached as a suppressed exception where applicable.
   - `repackQ8_0` now owns `rawPtr` on entry: on allocation failure it frees raw with suppressed cleanup failures; on launch/sync failure it frees both repacked and raw buffers; on success it frees raw and returns repacked.
   - `allocateWeightBuffer` uses the existing cache-eviction recovery loop (`evictOldestWeight`) before retrying an allocation.
   - Cache hit with `pin=true` promotes the entry to pinned and removes it from reclaimable accounting; `activeUses` cannot be evicted.
3. **Cache budget correctness**
   - `effectiveWeightCacheLimit` now uses `quantWeightCacheReclaimableBytes` (unpinned entries with `activeUses == 0`) instead of total cache bytes; pinned/active entries are not treated as reclaimable.
   - Eviction/removal updates `quantWeightCacheBytes`, `quantWeightCacheReclaimableBytes`, `cachedWeightByPtr`, `activeAllocationCount`, `allocatedBytes` consistently.
   - Cache insertion failure releases newly allocated device memory and leaves existing entries untouched.
4. **Stable float / model cache**
   - `uploadStableFloats` caches every stable model array by identity (WeakHashMap `deviceCache` plus pointer index `cachedFloatTensors`), eliminating budget-rejection loose pointers and repeated per-call copies. `clearDeviceCache` frees each tracked pointer exactly once via `freeDeviceNow` and clears counters.
   - `uploadStableFloats`/`uploadQuantized` cache-insertion exceptions rollback the new buffer.
   - `uploadMlaWeight` performs lookup/allocation/insertion under the existing `mlaWeightCache` lock (no duplicate concurrent upload/leak) with insertion rollback.
5. **Exception-safe multi-buffer operations**
   - Allocations moved inside `try/finally` in `matmul`, `matmulStableWeight`, `matmulQuantized`, `rmsNorm`, `softmaxRows`, `silu`, `siluMul`, `add`, `mul`, `matmulT`, `maskedSoftmax`, `rowNorm`, `gatedActivation`, `inplaceActivation`, `scaleInPlace`, `denseMlpQ8`, `deltaNetQ8Decode`, `deltaBlockQ8Decode`.
   - Quantized weight leases are released in `finally` for `matmulQuantized`, `denseMlpQ8`, `deltaNetQ8Decode`, `deltaBlockQ8Decode`.
   - Added `syncBeforeCleanup(Throwable primary)` and failure-path catch blocks around multi-kernel operations (`matmul`, `matmulStableWeight`, `matmulQuantized`, `denseMlpQ8`, `deltaNetQ8Decode`, `deltaBlockQ8Decode`, `mamba2Forward`, `mlaDecode`) so queued default-stream work drains before temporary buffers are released; drain failures are attached as suppressed exceptions and counted.
   - `residentStatePtr` / `residentKvPtr` clean up newly allocated buffers on upload/map-insertion failure; resizing frees old buffer via `freeDeviceNow` only on success and keeps old state on free failure.
   - `ensureConversionScratch` releases old scratch via `freeDeviceNow` with rollback on failure.
   - Keep existing SM120 selection and kernel launch paths unchanged.
6. **OOM/cleanup diagnostics and truthful close**
   - `allocDevice` counts failed allocations; `freeDeviceNow` checks `cuMemFree` return code, logs and increments `cleanupFailureCount` on failure, and only decrements accounting/active count on successful free.
   - Scratch-pool duplicate free is reported via `recordCleanupFailure` instead of silent ignore.
   - `flushScratchPool` checks `cuMemFree` result and updates driver-free/cleanup counters.
   - `close()` frees quantized cache (including pinned), detached raw allocations, MLA cache, conversion scratch, resident buffers (including stale tracked entries), device float cache and scratch pool; it warns with remaining bytes if cleanup did not complete instead of masking leaks by forcing `allocatedBytes=0`; peak reset preserved.
   - Added public diagnostics: `activeAllocationCount()`, `deviceAllocationCount()`, `deviceFreeCount()`, `allocationFailureCount()`, `cleanupFailureCount()`, `quantizedWeightCacheBytes()`, `quantizedWeightCacheEntries()`.
   - `quantizedWeightDevicePtr` legacy hook uses `uploadQuantizedLegacy`: cached pointer remains cache-owned; uncached pointer is tracked in `detachedWeightAllocations` and freed by explicit `freeDevicePtr` or `close`. `freeDevicePtr` resolves cache/detached ownership before raw `freeDevice` to avoid double frees of cached pointers used by existing tests.

### 4.2 `enr-runtime/src/main/java/ai/enr/runtime/GpuTransformer.java`

- **`newSession()`** now rolls back partially allocated `kvK`, `kvV`, `scratch` in reverse order on any allocation failure, resets fields, preserves original exception (`RuntimeException`/`Error`) or wraps non-runtime failures.
- **Prefill position commit order** in `prefillBatched` and `prefillBatchedExtended`: `cuda.syncDevice()` now executes before `session.pos = pos0 + ids.length`, so a failed/synchronization-failed prefill does not advance session position (temporary buffers are freed by existing finally blocks).
- Existing `grow()` rollback and session release paths preserved.

### 4.3 `enr-inference/src/main/java/ai/enr/inference/HybridTransformer.java`

- Added failure invalidation in `forward` and `forwardHidden`: on runtime/error failure, `invalidateSessionAfterFailure(kvCache)` removes that session state, releases resident recurrent/conv buffers, zeroes host state arrays, releases resident KV buffers for that `KVCache`, and clears the KV cache. This prevents continuing from partially advanced GPU recurrent/conv state or partially written KV entries after an OOM/kernel failure; other sessions remain untouched. All normal execution paths/semantics unchanged.

### 4.4 `enr-tests/src/test/java/ai/enr/tests/GpuAllocationLifecycleTest.java` (new)

Added real-CUDA JUnit 5 regression tests A–H (details/status in §7–§12). Uses only public `CudaBackend`/runtime APIs; no production test hooks were added. Cache threshold assumptions use the real `cuMemGetInfo` and the backend's existing reserve formula, so tests clearly skip (JUnit `TestAbortedException`) instead of falsely failing when external VRAM is below the cache reserve.

---

## 5. Allocation Lifecycle Before vs After

| Allocation class | Owner / lifetime before | Owner / lifetime after | Release / rollback after |
|---|---|---|---|
| Persistent model quantized weights | `quantWeightCache` entry with `pinned=true`; freed only at close; could be double-freed if caller also used public `freeDevicePtr` | Same cache entry, `pinned`; indexed by `cachedWeightByPtr`; explicit free allowed once if not leased, refuses if active | `freeDeviceNow` on eviction/close/explicit free; `freeCachedWeightExplicitly` guards active leases; close frees exactly once |
| Cached slice quantized weights | LRU entry in `quantWeightCache`; no checkout protection; uncached path leaked/retained forever | LRU entry with `activeUses` lease; `reclaimable` excludes pinned/leased entries | `release(DeviceTensor)` decrements lease; eviction skips leased/pinned; loss/release counts updated atomically |
| Uncached Q8_0 upload | Returned raw/repacked pointer had no owner; leaked on success (`6,528,000 B`) and on repack failure (`27,204,096 B`) | Operation-scoped `DeviceTensor` owned by caller; `matmulQuantized`/fused kernels release in `finally` | `freeDeviceWithSuppressed` / `freeDeviceNow`; repack owns raw on entry and frees raw+repacked on any failure |
| Operation-scoped temporaries (`matmul*`, norms, activations, fused MLP/delta) | Allocated before try in several methods; allocation failure could leak earlier buffers | Declared nullable and allocated inside `try`; released in `finally`; failure-path stream drain before free | Every allocated pointer freed once; cleanup failures suppressed/logged |
| Resident session state (Hybrid delta/conv/KV) | Allocated then uploaded before map insertion; upload failure leaked new pointer; close missed stale tracked entries | Allocated/uploaded/map-inserted transactionally; close frees union of weak map and tracked index once | Upload/map failure frees new buffer; explicit resize frees old only after success; failure invalidates hybrid session state |
| Stable model float arrays (norms/biases) | Cached by WeakHashMap only while under 1 GiB/1024 budget; over budget leaked untracked and repeated calls accumulated; close did not free untracked | Cached by identity and indexed in `cachedFloatTensors`; model lifetime | `clearDeviceCache` frees each pointer once on close; insertion failure frees new pointer |
| MLA weight cache | Lookup/unlock -> upload -> insert race dropped duplicate uploads; insertion failure leaked | Upload/insert under existing lock with rollback | `freeDeviceNow` on close; insertion failure frees new buffer |
| Scratch pool (existing) | Pooled <=1 MiB buffers excluded from allocated bytes; duplicate free silently ignored | Same reuse policy; duplicate free and driver free failures counted/logged | `flushScratchPool` checks return codes; frees on close/resident clear |
| GPU session buffers (`GpuTransformer`) | `newSession` partial allocation leak on OOM | Sequential allocation with reverse rollback | Existing `freeSession`/`releaseSession`/`releaseAllSessions`; position committed after sync |

---

## 6. OOM Recovery Behavior

- **Allocation failure before kernel launch:** `allocDevice` throws `IllegalStateException("Device allocation failed: cuMemAlloc failed: <rc>", cause)`; failure counter incremented; context remains usable; no accounting changes. Verified by Test E huge-allocation failure followed by RMSNorm match.
- **Failure during multi-buffer preparation:** allocations are inside `try/finally`; previously acquired buffers are released; `syncBeforeCleanup` drains queued work before releasing on failure; original exception preserved.
- **Failure during quantized upload:** raw allocation/upload failure rolls back any allocated raw pointer; existing cache entries are untouched. Test E forces raw allocation failure while cache is under pressure; cache eviction is an allowed recovery attempt and accounting stays consistent.
- **Failure during repacking:** `repackQ8_0` frees raw buffer on allocation failure (and both buffers on launch/sync failure); allocation failure counter increments; raw weight pointer is not leaked. Test B/E PASS.
- **Cache insertion failure:** map/index/counters rolled back and newly allocated buffer released; existing entries remain valid. Test C uses a throwing map injection and verifies identical baseline/output and no leak.
- **Kernel launch failure:** `launchRaw` preserves driver error; operation failure path drains and cleans temporary buffers; context remains usable. Test E triggers a launch-argument failure and re-runs RMSNorm successfully.
- **Execution failure detected during synchronization:** `syncDevice` throws; failure-path cleanup attempts drain/suppressed error recording, frees temporaries, and rethrows the original error. No context reset/destroy is used as an OOM workaround.
- **Failure during cleanup:** `cuMemFree`/scratch free failures are counted (`cleanupFailureCount`), logged, and not silently decremented; `close()` logs remaining tracked bytes if cleanup is incomplete. No context reset is attempted.
- **Fatal vs recoverable:** memory exhaustion (`cuMemAlloc` errors) is handled by rollback/accounting and leaves a healthy context usable; fatal CUDA errors are propagated and never swallowed or hidden by resetting counters/context. Persistent device/context failure is not falsely reported as recovered.

---

## 7. Cache Correctness and Eviction Results

Direct free-window run log: `/tmp/opencode/enr_sm120_validation/direct_alloc_tests.log` and `/tmp/opencode/enr_sm120_validation/direct_testE.log`.

| Test | Result | Evidence |
|---|---|---|
| **A — Successful uncached Q8_0 upload** | **PASS** | `ALLOC_TEST A blocker=15800336384 baseAllocated=15800336384 baseActive=30 ... endAllocated=15800336384 endActive=30 cacheEntries=0 cacheBytes=0 allocFailures=0 cleanupFailures=0` across 8 repeated uncached operations. Allocation bytes and active count returned to baseline; cache remained empty. |
| **B — Failed Q8_0 repack** | **PASS** | `ALLOC_TEST B blocker=16051522765 baseAllocated=16052636877 endAllocated=16052636877 baseActive=31 endActive=31 cacheEntries=1 cacheBytes=1114112 allocFailures=1 cleanupFailures=0`; raw buffer released, existing cache entry still computed identical output. |
| **C — Cache insertion failure** | **PASS** | Throwing `quantWeightCache.put` injection: `ALLOC_TEST C baseAllocated=1114112 endAllocated=1114112 baseActive=1 endActive=1 cacheEntries=1 cacheBytes=1114112 allocFailures=0 cleanupFailures=0`; original failure message preserved; existing entry output identical. |
| **D — Cache eviction** | **PASS** | `ALLOC_TEST D blocker=15015755776 rawWeightBytes=4456448 entriesAfterW3=2 entriesAfterW1=2 allocated=15024668672 cacheBytes=8912896 cleanupFailures=0 freeBytes=1038483456`; eviction released the LRU allocation, cache accounting matched entries×rawSize, re-upload computed unchanged output. |
| **E — Repeated OOM recovery** | **PASS** | `ALLOC_TEST E rounds=2 baseAllocated=1114112 endAllocated=1114112 baseActive=1 endActive=1 cacheEntries=1 cacheBytes=1114112 allocFailures=24 cleanupFailures=0 freeBytes=16066674688`; 24 controlled allocation failures across 2 rounds (huge request, upload OOM, repack OOM) + launch failure; cached weight preserved, RMSNorm/context healthy after each failure. |
| **F — Concurrent allocation/release** | **PASS** | `ALLOC_TEST F blocker=15026372608 requests=120 failures=0 allocated=15028600832 active=29 cacheEntries=1 cacheBytes=2228224 cleanupFailures=0 freeBytes=1036386304`; 3 concurrent threads × 40 iterations with cache budget shrunk to ~4 MiB, constant eviction churn and temp alloc/free; all outputs matched CPU reference within 1e-3, no double-free/use-after-free/cleanup failures. |

During earlier test attempts at externally contended moments, tests correctly reported allocation failure/assumption skips instead of false PASS; final pass results above were obtained in free-VRAM windows (or stable 14B window for E) on the real RTX 5070 Ti.

---

## 8. Concurrency and Lifecycle Test Results

- **Concurrent allocation/eviction:** Test F **PASS** as above; result also verifies cache lease prevents eviction of an actively used weight (no corrupted/NaN results).
- **Model lifecycle (Test G):** **PASS** with `-Denr.lifecycle.model.path=/home/petr/.enr/models/cuda-verify/gemma-3-270m-it-Q8_0.gguf`:
  - `ALLOC_TEST G cycle=0/1/2 modelBytes=291546144 allocated=0 active=0 cleanupFailures=0 closed=true`
  - 3 load → inference → unload cycles; exact VRAM/active allocation reclamation and 0 cleanup failures every cycle.
- **Existing synthetic DeepSeek2 concurrency/lifecycle stress:** **PASS** (`CudaConcurrencyLifecycleStressTest#deepseek2SyntheticExecutorConcurrencyAndLifecycle`): 32 concurrent requests, 0 failures, decode/prefill cancellation and reload deterministic, close VRAM 0.
- **Existing CUDA concurrency/context tests:** `CudaContextLifecycleTest` (2/2), `CudaBackendTest` (16/16), `CudaHybridKernelTest` (4/4), `Sm120KernelValidationTest` (6/6 including `concurrentQ8_0MatvecExecutionIsCorrectAndDoesNotLeak`) PASS.
- **External workload context:** throughout testing, unrelated `ollama`/`llama-server` processes occupied ~9–15 GiB VRAM; only very short (~5–20 s) free gaps allowed dedicated allocation-blocker tests. No external process was terminated or modified. The direct test runner was triggered by a VRAM watcher in those gaps; final pass runs all occurred while GPU allocations were real and freed by our code.

---

## 9. Real RTX 5070 Ti CUDA Evidence

- Device: `NVIDIA GeForce RTX 5070 Ti`, CC 12.0, `BLACKWELL_SM120`, CUDA driver 13.2, Java 25, Maven offline build.
- Direct test evidence includes real `cuMemGetInfo` free bytes and ENR internal counters per scenario in §7/§8.
- Free device bytes captured by tests: A `266,731,520 B` after blocker; B `15,073,280 B`; C `16,066,674,688 B`; D `1,038,483,456 B`; E `16,066,674,688 B`; F `1,036,386,304 B`. Blockers were allocated/freed through existing `CudaBackend` allocation hooks, not mocks.
- NVML/`nvidia-smi` external occupancy observed: e.g., external `llama-server` 14,654–14,874 MiB used with 969–1,189 MiB free during batch D/E; gap windows showed 15,558 MiB free.
- Internal allocation counters and cache/cleanup counters are exposed through new diagnostics and asserted in tests; cleanup failure count remained 0 in every passing scenario and every close.
- All GPU tests were run against actual compiled `target/classes`/`target/test-classes` (classpath verified from Surefire report); CPU simulation was used only to compute reference outputs for concurrency comparisons, not as proof of reclamation.

---

## 10. SM120 Regression Results

- **Existing SM120 unit/selection validation:** `Sm120KernelValidationTest` **6/6 PASS**, including:
  - module state/symbol selection,
  - decode kernel bit-exactness across shapes,
  - batch kernel bit-exactness,
  - backend `matmulQuantized` kernel selection and CPU match,
  - concurrent Q8_0 matvec correctness/no leak,
  - CUDA graph compatibility.
- `enr-compute-cuda` test suite: **48 tests run, 0 failures, 0 errors, 2 skipped** (the 2 skipped are `Sm120KernelBenchmarkTest` benchmark methods disabled by default property). When enabled with `-Denr.gpu.benchmark=true`, all `Sm120KernelBenchmarkTest` methods **PASS**; see §12.
- No SM120 kernel source, selection threshold, or specialization enablement was changed.
- **Test H — real MiMo `MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf` post-remediation execution:** **BLOCKED** in this environment because MiMo requires ~11.5+ GiB VRAM and remaining stable free VRAM stayed ~0.9–1.2 GiB under the active external batch; only very short gaps had enough free VRAM and were consumed by the required allocation tests. The MiMo test is implemented in `GpuAllocationLifecycleTest#sm120RealModelExecutionSelectionAndLeakRegression` (gated by `-Denr.sm120.model.path`) and skips cleanly when VRAM is insufficient; it verifies module load, symbols, both selected kernel ids, eligibility threshold unchanged, generic vs specialized token identity, and per-request/close allocation reclamation. The prior real-model validation (`ENR_SM120_REAL_MODEL_VALIDATION.md`) remains the model-level evidence for pre-remediation kernel selection/execution; the kernel/unit regression above verifies bit-exact behavior after remediation. Post-remediation real MiMo execution is **NOT VERIFIED** due external VRAM only.

---

## 11. Full Maven/Tycho Build and Test Results

### 11.1 Clean build

Command: `JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -o clean package -DskipTests`  
Result: **BUILD SUCCESS**, all 14 modules (`enr-core`, `enr-model-loader`, `enr-tokenizer`, `enr-compute`, `enr-compute-cpu`, `enr-compute-cuda`, `enr-inference`, `enr-runtime`, `enr-manager`, `enr-server`, `enr-java-api`, `enr-cli`, `enr-tests` + aggregator). Logs: `/tmp/opencode/enr_sm120_validation/clean_build.log`, final post-edit clean build `/tmp/opencode/enr_sm120_validation/clean_build_final.log`.

### 11.2 Full reactor test suite

Command: `JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -o test -Denr.lifecycle.model.path=.../gemma-3-270m-it-Q8_0.gguf`  
Result: **BUILD FAILURE at `enr-tests` with 1 environmental error; all other 12 modules SUCCESS**:
- Module results: `enr-core`, `enr-model-loader` (40), `enr-tokenizer` (16), `enr-compute`, `enr-compute-cpu` (19), `enr-compute-cuda` (48 run, 2 skipped), `enr-inference` (70 run, 8 skipped), `enr-runtime` (15) — all PASS.
- `enr-tests`: **441 tests, 0 failures, 1 error, 100 skipped**.
- Error: `GemvBandwidthTest.measureQ8GemmBandwidth:44 — IllegalStateException: Device allocation failed: cuMemAlloc failed: 2` — external VRAM occupancy left ~0.97–1.19 GiB free, while the test's full-vocab Q8 shape (~1.08 GB weight + repack) requires >2.2 GiB. This test **PASSED** in the earlier clean 6.7 GiB window and in a direct free-window execution at `21:31:33–21:31:45` (`freeMiB=15331` at gap start; log `/tmp/opencode/enr_sm120_validation/direct_gemv.log`: all six shapes completed, `out=248320 in=4096 ... raw{kernelMs=255.4 hostMs=1.7 calls=200 wallMs=310}`, `DIRECT_RESULT GemvBandwidthTest PASS`). The full-suite error is therefore environmental external-VRAM blocking, not a failure of the changed allocation paths.
- 100 skipped are property-gated real-model/heavy tests and cache-threshold assumptions under low free VRAM; no skipped test was converted to PASS.
- `GpuAllocationLifecycleTest` under low VRAM: Test A PASS, Test G PASS; B–F skipped by the documented cache-reserve assumption; their final PASS evidence is the direct free-window run in §7. Test H skipped by missing `enr.sm120.model.path`/insufficient VRAM.
- Logs: `/tmp/opencode/enr_sm120_validation/full_test_final_lowvram.log`, `full_test_run1.log`.

### 11.3 Targeted CUDA test suites

- `mvn -o -pl enr-compute-cuda test`: **48 run, 0 failures, 0 errors, 2 skipped** (benchmark methods disabled by default).
- `mvn -o -pl enr-tests -am -Dtest=DenseExtensionKernelsTest,QwenKernelNumericalTest,MmqMmaNumericalTest ...`: **9/9 PASS**.
- `mvn -o -pl enr-tests -am -Dtest=CudaConcurrencyLifecycleStressTest#deepseek2SyntheticExecutorConcurrencyAndLifecycle`: **PASS**.
- `Sm120KernelBenchmarkTest -Denr.gpu.benchmark=true`: **PASS**, all shapes bit-exact.

Test status summary for required tests:

| Required test | Status | Summary |
|---|---|---|
| A — Successful uncached Q8_0 upload | **PASS** | Repeated uncached uploads return allocated/active counts to baseline; no cache retention |
| B — Failed Q8_0 repack | **PASS** | Raw buffer rolled back; existing cache entry valid; context healthy |
| C — Cache insertion failure | **PASS** | Injected map failure rolls back new buffer/counters; existing entry valid |
| D — Cache eviction | **PASS** | LRU eviction frees device allocation; outputs correct |
| E — Repeated OOM recovery | **PASS** | 24 controlled allocation failures + launch failure; counters/cache/context healthy |
| F — Concurrent allocation/release | **PASS** | 120 requests with eviction churn, 0 failures/corruption |
| G — Model lifecycle | **PASS** | Gemma3 3× load/infer/unload/reload; allocated=active=0 each cycle |
| H — SM120 real MiMo regression | **BLOCKED** | Real MiMo execution/evidence blocked by external VRAM; SM120 unit/bit-exact/selection tests PASS |
| GemvBandwidthTest (existing) | **PASS** in direct free window; **BLOCKED/ENV** inside full-suite low-VRAM run | OOM at line44 under ~1 GiB free during full reactor run; direct run at `freeMiB=15331` passed all 6 shapes + DtoD copy (`direct_gemv.log`) |

---

## 12. Performance Comparison

### 12.1 SM120 kernel A/B microbenchmark (RTX 5070 Ti, clean gap window)

Command: `mvn -o -pl enr-compute-cuda -Dtest=Sm120KernelBenchmarkTest -Denr.gpu.benchmark=true test`  
Result: **PASS**, log `/tmp/opencode/enr_sm120_validation/sm120_benchmark_test.log`. All shapes `bitExact=true`; medians over 5 rounds.

| Kernel / shape (in × out, seq) | Generic median (ms) | SM120 median (ms) | Speedup | Bandwidth generic → SM120 (GB/s) |
|---|---:|---:|---:|---:|
| Decode 512 × 128 | 0.00866 | 0.00769 | 1.126× | 8.0 → 9.1 |
| Decode 4096 × 127 | 0.00719 | 0.00842 | 0.853× (outDim < threshold) | 76.9 → 65.6 |
| Decode 4096 × 4096 | 0.01319 | 0.00884 | 1.492× | 1351.4 → 2015.8 |
| Decode 8192 × 4096 | 0.02400 | 0.01574 | 1.525× | 1485.5 → 2265.6 |
| Decode 4096 × 12288 | 0.05641 | 0.05232 | 1.078× | 947.9 → 1022.2 |
| Decode 16384 × 4096 | 0.12183 | 0.08682 | 1.403× | 585.3 → 821.3 |
| Decode 248320 × 4096 (vocab) | 1.77644 | 1.30422 | 1.362× | 608.3 → 828.6 |
| Batch 4096 × 4096 seq 4 | 0.04082 | 0.04459 | 0.916× (seq < threshold 8) | 438.3 → 401.3 |
| Batch 4096 × 4096 seq 16 | 0.10126 | 0.07916 | 1.279× | 178.6 → 228.5 |
| Batch 8192 × 4096 seq 8 | 0.09772 | 0.08019 | 1.219× | 367.5 → 447.8 |

Out-of-range shapes (`outDim=127`, `seq=4`) are intentionally excluded from SM120 selection; thresholds were not changed. Remediation changes are in Java allocation/cache/lifecycle paths only; kernel timings remain consistent with prior band-width analysis.

### 12.2 Short MiMo real-model benchmark

**BLOCKED / NOT REPEATED post-remediation.** MiMo Q8_0 requires ~9.53 GB weights plus KV/scratch (~11.5–14 GiB total); external GPU workloads held ~9–15 GiB throughout and never left a stable window long enough for a five-measurement model benchmark. The pre-remediation short-prompt measurement (`ENR_SM120_REAL_MODEL_VALIDATION.md`: generic vs specialized MiMo tokens identical; TTFT 242.3→206.8 ms, prefill 66.03→77.37 tok/s, TPOT 19.18→17.46 ms, decode 52.15→57.27 tok/s) is preserved as historical baseline; it was not claimed as re-verified after this change. No kernel thresholds were altered and kernel bit-exactness/speedup is re-verified by §12.1.

---

## 13. Remaining Limitations and Risks

1. **Real MiMo SM120 test H is blocked by external VRAM:** implemented and gated; requires a stable free-VRAM window (>~13.5 GiB after model + runtime margin). It was not executed post-remediation because external `llama-server` workloads continuously occupied ~14–15 GiB. It must be rerun when the GPU is free before claiming model-level post-remediation MiMo performance/identity.
2. **`GemvBandwidthTest` environmental OOM:** in the full-suite run under external contention it still hits `cuMemAlloc failed: 2` at line 44 due insufficient free VRAM. It passed in the earlier clean 6.7 GiB window and in the direct free-window run; it should be considered BLOCKED under external occupancy rather than a regression.
3. **Thread-safety of the legacy raw-pointer hook `quantizedWeightDevicePtr`:** cached entries returned by this low-level hook do not carry an operation lease (the API returns a raw `long` with manual free semantics); high-level operations (`matmulQuantized`, fused hybrid kernels, model weights) are lease-protected. Callers requiring concurrent eviction safety should use lease-managed operations or free explicitly. Documented here as a remaining API limitation, not changed to avoid breaking existing callers/tests.
4. **Session invalidation semantics on hybrid failure:** a failed `HybridTransformer.forward` now clears that session's KV/state rather than preserving a partially mutated sequence; callers must re-prefill after an error. This is deliberate to prevent corrupted state; no silent continuation.
5. **Scratch pool retention:** small (≤1 MiB) temporary buffers remain pooled up to the existing 64 MiB cap until close/resident clear; this is intentional existing behavior, excluded from `allocatedVramBytes`, tracked by `scratchPoolBytes()`. Cleanup failures are now counted/logged.
6. **Fatal CUDA context/device errors:** cleanup attempts still log/count failures and preserve original exceptions; a genuinely lost context is not recoverable by this remediation and will surface as errors rather than being hidden. No context reset/destruction is performed as an OOM workaround.
7. **Pre-existing uncommitted changes preserved:** no Git mutations were performed; the report and new test file are additional changes on top of the existing working tree.

---

## Final Status Summary

- **IMPLEMENTED & VERIFIED:** both confirmed Q8_0 leaks fixed; transactional upload/repack rollback; cache lease/eviction ownership; stable-float/MLA/resident allocation cleanup; exception-safe multi-buffer operations; truthful cleanup/failure accounting; OOM/launch-failure recovery preserving healthy context; session rollback for hybrid failure; tests A, B, C, D, E, F, G; SM120 kernel/selection unit validation and bit-exact A/B microbenchmark.
- **PARTIALLY VERIFIED / ENVIRONMENTAL:** full reactor suite passes all modules/tests except `GemvBandwidthTest` OOM under ~1 GiB free external VRAM (test passes cleanly when VRAM is available in direct gap run); 100 skipped tests are property/gated or VRAM-threshold assumptions, not converted to PASS.
- **BLOCKED / NOT VERIFIED post-remediation:** Test H real MiMo model execution/token identity/leak measurement and post-remediation short MiMo benchmark, due external GPU VRAM occupancy; existing SM120 kernel and selection tests pass unchanged.
- **NOT FIXED (out of scope/unchanged):** SM120 kernels/thresholds intentionally untouched; no new allocator/manager introduced; legacy raw-pointer hook lifetime semantics documented as limitation.
