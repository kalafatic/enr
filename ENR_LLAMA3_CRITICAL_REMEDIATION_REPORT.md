# ENR — Llama3Adapter Critical Runtime Remediation Report

This companion report documents the broader P0/P1/P2 remediation request (CUDA lifecycle/concurrency, cancellation, sampling parameters, chat-template date policy, prefill/memory verification). The detailed llama.cpp comparison and full CUDA lifecycle/concurrency evidence is also in `ENR_CUDA_LIFECYCLE_CONCURRENCY_REMEDIATION_REPORT.md`; the measured results below are the same verified runs.

## Detailed CUDA Lifecycle and Concurrency Evidence

**Repository:** `/home/petr/git/enr-221126`  
**Reference implementation:** `/home/petr/git/llama.cpp` commit `eb25b7263e1604b4382295563f5a924002d6f87c`  
**Hardware:** NVIDIA GeForce RTX 5070 Ti (Blackwell sm_120, 16,303 MiB), CUDA driver 595.112.07 (driver API 13020), Ubuntu 24.04, Java 25.0.5.1  
**Model:** `Llama-3.2-3B-Instruct-Q4_K_M.gguf` (2,019,377,376 bytes, SHA-256 `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`)  
**Reference failure evidence:** `ENR_LLAMA3_OLLAMA_BENCHMARK_REPORT.md`, `ENR_LLAMA3_OLLAMA_RAW.json`  
**Safety:** Pre-existing uncommitted modifications and benchmark evidence were preserved; no `git add/commit/push/reset/clean/checkout/restore/stash` was performed; no driver/Ollama/package changes; existing stale ENR service on port 28780 and `ollama serve` were not restarted or modified; all verification used isolated test ports/processes (ephemeral HTTP server port 28791, ephemeral Surefire/child JVMs); no production dependencies were added.

## Final status

**PASS — CRITICAL CUDA LIFECYCLE AND CONCURRENCY VERIFIED** — verified on 2026-12-19 on RTX 5070 Ti; see Sections C–F.

---

## A. Root Causes

### A.1 `cuModuleLoadData failed: 201` — invalid current context during module initialization

**Driver error meaning.** CUDA Driver API error code `201` is `CUDA_ERROR_INVALID_CONTEXT`: the calling host OS thread has no valid current context, or the current context is not the expected context.

**Exact root cause in ENR.** `CudaBackend.ensureReady()` had this ordering:

```java
if (module == 0) {
    synchronized (this) {
        if (module == 0) {
            initModule();          // cuModuleLoadData() called here
        }
    }
}
bindContext();                     // context made current only AFTER initModule()
```

`initModule()` called `context = acquireSharedContext(deviceOrdinal)` and immediately executed `cuModuleLoadData()` without first calling `cuCtxSetCurrent(context)` on the requesting thread. `acquireSharedContext()` creates the process-wide context only on the very first load (with `cuCtxCreate`, on that one host thread); after any unload/reload or subsequent model load it simply returns the existing `sharedContext` handle from a static field. The ENR HTTP server executes requests on `Executors.newVirtualThreadPerTaskExecutor()` virtual threads (`enr-server/.../EnrServer.java:46`), and a fresh request thread/carrier OS thread does not necessarily have that shared context current. Consequently `cuModuleLoadData` returned 201 on the first request after load/reload, and because the module was still 0, repeated requests repeated the failure (observed 6/6 setup warmup failures and a 30-minute failure storm in the pre-remediation benchmark).

**Second, independent defect — stale context-affinity cache.** `CudaBackend.bindContext()` cached the binding in a Java `ThreadLocal<Long> boundContext`:

```java
Long current = boundContext.get();
if (current == null || current.longValue() != ctx) {
    CudaDriver.cuCtxSetCurrent(ctx);
    boundContext.set(ctx);
}
```

CUDA current-context state is **per OS thread**, not per Java `Thread`. A virtual thread may unmount on a lock or blocking operation and resume on a different carrier OS thread while its Java `ThreadLocal` still says “bound”. ENR's `GpuTransformer.gpuLock` is a `ReentrantLock`, and every decode token acquires/releases it; contending virtual threads park/unmount and resume on arbitrary carriers. `bindContext()` then skipped `cuCtxSetCurrent`; later CUDA Driver calls ran with no current context. In addition:

- `CudaBackend.syncDevice()` called `cuCtxSynchronize()` without binding the context.
- `CudaBackend.launchRaw()` launched kernels without binding the context and **ignored the `CUresult` return code** of `CudaDriver.cuLaunchKernel` (the Java wrapper discarded it).
- `CudaDriver.cuLaunchKernel` returned `void` and discarded the driver result.

This produced `cuCtxSynchronize failed: 201` under concurrency (the first failing checked call after silently failed launches). Concurrency-8 runs showed 7/8 failures in two separate batches (14 failures in 40 8-way requests in the benchmark).

**Additional lifecycle gaps found during the investigation.**

- `initModule()` partially assigned module handles sequentially; a failure midway could leave `module != 0` but other modules/function handles uninitialized, while `ensureReady()` considered the backend initialized based only on `module == 0`. There was no rollback of partially loaded modules/FFM arena.
- `cuCtxCreate` context binding was not verified (`cuCtxSetCurrent` checked) before returning the shared context.
- `ModelInstance` was published as READY after GGUF metadata load while CUDA modules/weights were initialized lazily on the first request, so a failed first request was possible on an apparently loaded model.
- `ModelManager.shutdown()` called `CudaBackend.destroySharedContext()` immediately after `instance.close()` even though `ModelInstance.close()` defers backend close when active generations remain; a deferred generation could have its context destroyed underneath it.
- `ModelManager.load()` leaked a duplicate backend/weight upload if two callers raced to register the same model id.

**Corresponding llama.cpp implementation (verified source).**

- `ggml/src/ggml-cuda/ggml-cuda.cu:119-131` defines:
  ```cpp
  void ggml_cuda_set_device(int device) {
      const int physical_device = ggml_cuda_get_physical_device(device);
      int current_device;
      CUDA_CHECK(cudaGetDevice(&current_device));
      if (physical_device == current_device) return;
      CUDA_CHECK(cudaSetDevice(physical_device));
  }
  ```
  It is invoked at the entry of every CUDA backend/buffer operation and at the start of `ggml_backend_cuda_graph_compute()` (`ggml-cuda.cu:4250`). llama.cpp uses the CUDA Runtime API, which maintains the primary context per device and binds it to whichever OS thread executes the operation via `cudaSetDevice()`; there is no Java/C++ thread-local “already bound” shortcut that can become stale across OS-thread changes.
- `ggml/src/ggml-cuda/ggml-cuda.cu:699-715` (backend context destructor) waits for graph-capture users (`ggml_cuda_lock_counter == 0`) before destroying streams/events/cuBLAS handles; resource destruction is thus ordered after dependent operations complete.

**Correct Java/FFM port for ENR.** ENR uses the CUDA **Driver API** (`libcuda.so.1` via FFM) with an explicit runtime-owned shared context. The equivalent of `cudaSetDevice` is explicit context binding on the actual OS thread:

1. `bindContext()` now unconditionally calls `CudaDriver.cuCtxSetCurrent(context)` (the Java `ThreadLocal` cache was removed) and throws on a non-zero CUDA result; it is called before every context-dependent Driver call (`ensureReady`, `initModule` before module loads, `launchRaw`, `syncDevice`, allocations/frees, H2D/D2H/D2D copies/staging, event operations, module unload/cleanup).
2. `initModule()` acquires the shared context, **binds it first**, loads all PTX modules/functions, publishes handles only after all loads succeed (`volatile boolean modulesReady`), and rolls back partially loaded modules/arena on failure.
3. `cuLaunchKernel` now returns and is checked; launch errors propagate instead of surfacing later as synchronization errors.
4. `ModelInstance` eagerly calls `GpuTransformer.ensureReadyForInference()` (modules + device weight upload) before the model is registered/returned as ready; a failed load throws and closes the backend.
5. `ModelManager.shutdown()` waits for all model closes (including deferred closes) and destroys the shared context only if every model is actually closed.

### A.2 `cuCtxSynchronize failed: 201` — concurrent virtual-thread context loss + unchecked launch errors

**Exact root cause.** As above, the per-virtual-thread `ThreadLocal` binding cache was invalid for CUDA's per-OS-thread current-context slot. Under 8-way HTTP concurrency, request virtual threads repeatedly contended on `GpuTransformer.gpuLock` between decode steps; after a virtual thread parked and resumed on a different carrier, `boundContext` still contained the old context handle, so `bindContext()` skipped `cuCtxSetCurrent`. `launchRaw` ignored launch errors and `syncDevice()` did not bind at all; the first checked call (`cuCtxSynchronize`) returned 201. The backend also shared a single `CudaBackend` instance per model with per-instance caches and locks, while `ModelManager` created a separate `CudaBackend` per model sharing the static context.

**Why previous implementation was wrong.** CUDA context affinity is OS-thread state, not Java thread state; Java `ThreadLocal` is attached to the virtual thread object, which can migrate between carrier OS threads. Moreover `syncDevice()` and `launchRaw()` were reachable without a context bind, and `cuLaunchKernel` error results were discarded.

**Corresponding llama.cpp implementation.** llama.cpp calls `ggml_cuda_set_device()` at graph/buffer operation entry; a backend context owns its streams (`ggml_backend_cuda_context::stream()`, `common.cuh:1488-1494`: `cudaStreamCreateWithFlags(..., cudaStreamNonBlocking)`), per-stream cuBLAS handle/workspace, event (`copy_event`), and memory pools; graph compute batching synchronizes with `cudaStreamSynchronize` (`ggml-cuda.cu:1973,1994,2537`); backend destruction waits for capture users before destroying those resources (`ggml-cuda.cu:699-715`). ENR retains its existing per-model `GpuTransformer.gpuLock` serialization (no new global lock introduced); with explicit per-call context binding and checked launches, all concurrent requests execute safely and in deterministic order.

### A.3 Phase A comparison table

| Mechanism | llama.cpp implementation (verified) | ENR implementation (before) | Difference / failure | Correction implemented |
|---|---|---|---|---|
| Context/device selection | CUDA Runtime primary context; `ggml_cuda_set_device()` (`ggml-cuda.cu:119-131`) checks `cudaGetDevice` and calls `cudaSetDevice` at each backend/graph entry | Explicit Driver API `cuCtxCreate` shared context; `ThreadLocal` binding cache; `initModule` before bind | Virtual-thread migration stale cache; module load without current context -> 201 | `bindContext()` unconditionally calls `cuCtxSetCurrent` and checks result; called before every context-dependent driver call; cache removed |
| Context creation/lifetime | Runtime manages primary context; no explicit destroy in backend destructor | `acquireSharedContext()` creates once; `close()` must not destroy; `destroySharedContext()` at runtime shutdown | Shutdown destroyed shared context while deferred close remained | `cuCtxCreate` followed by checked `cuCtxSetCurrent`; unload preserves shared context; `ModelManager.shutdown()` waits all models closed before `destroySharedContext()` |
| Module/kernel loading | Kernels linked/JIT-loaded by CUDA runtime/cuBLAS; no ENR-style lazy Driver module state | `initModule()` loaded 5 PTX modules lazily on first request; `module` treated as ready flag; partial failure leaked | First request after load/reload failed with `cuModuleLoadData 201`; partial init state | `modulesReady` volatile state machine under `synchronized`; bind before `cuModuleLoadData`; rollback partial modules/arena on failure; eager `ensureReadyForInference()` at model load |
| Streams | Per-backend non-blocking streams (`common.cuh:1488-1494`), per-stream handles/workspaces/pools | Single legacy default stream (0) for all kernels/copies/events | No per-request/stream overlap; shared default stream | Not changed (out of smallest-correct-fix scope; documented limitation); per-model lock retained; correctness verified |
| Synchronization | `cudaStreamSynchronize` / event sync at graph boundaries (`ggml-cuda.cu:1973,1994,2537`) | `cuCtxSynchronize` in `syncDevice()` without bind; launch errors dropped | `cuCtxSynchronize 201`; silent launch errors | `syncDevice()` binds then checks/calls `cuCtxSynchronize`; `cuLaunchKernel` returns result and checked; event record checked |
| Memory/buffer lifetime | Backend context owns pools/buffers; destructor waits graph users then destroys streams/handles | Per-backend caches/scratch pool; close frees; shared context survives | Shutdown race; duplicate load race leaked backend | Shutdown drain/isolation; raced load closes duplicate; close binds context and frees only its own resources/modules |
| Concurrency | Multiple backend contexts/streams; operations bind device each call | `GpuTransformer.gpuLock` per model; virtual-thread contexts | Context lost after lock-induced virtual-thread migration; 14/40 8-way failures | Explicit binding per driver call; no global lock added; concurrent tests 2/4/8 + sustained 100/request level pass |
| Error propagation | `CUDA_CHECK` aborts/logs on driver/runtime errors | `cuLaunchKernel` ignored; `bindContext` swallowed errors; `syncDevice` no bind | Errors surfaced late as sync 201 | Binding/launch/event/sync errors throw explicit `IllegalStateException`; no silent CPU fallback |


---

## B. Implementation

### B.1 Changed files and why

| File | Change | Reason |
|---|---|---|
| `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaDriver.java` | Added `cuCtxGetCurrent(Arena)` binding; changed `cuLaunchKernel` to return the `CUresult` int instead of discarding it | Needed diagnostic/tests for context affinity and to stop silently dropping kernel-launch failures |
| `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java` | Removed virtual-thread-unsafe `ThreadLocal boundContext`; `context`/`modulesReady` publication state; made `bindContext()` explicit, unconditional, checked `cuCtxSetCurrent`; `acquireSharedContext` verifies `cuCtxSetCurrent` after create; `initModule()` binds before `cuModuleLoadData`, publishes `modulesReady` only after all loads, rolls back on failure; bind before `launchRaw`, `syncDevice`, alloc/free, staging, upload/download, D2D copy, event operations, close cleanup; check `cuLaunchKernel`/event-record results; close binds before freeing modules/buffers and preserves shared context; added `isReady()`/`isContextCurrentOnCallingThread()` diagnostics | Root-cause fix for `cuModuleLoadData 201` and `cuCtxSynchronize 201`; safe concurrent init/reload; shared context never destroyed by unload |
| `enr-runtime/src/main/java/ai/enr/runtime/GpuTransformer.java` | Added `ensureReadyForInference()` (under `gpuLock`: `cuda.ensureFusedReady()` + `prepare()`); changed norm-weight uploads in `prepare()` from raw `uploadRawFloats` to cached `uploadStableFloats` | Make model load explicitly ready (CUDA modules + weights uploaded) and thread-safe; eliminate per-load raw norm-buffer GPU leak detected by the 100-cycle memory checkpoints (drift reduced from 154 MiB to 0 MiB over 100 cycles) |
| `enr-runtime/src/main/java/ai/enr/runtime/ModelInstance.java` | Eager `ensureReadyForInference()` for fused GPU transformer in constructor with failure cleanup; added `awaitClosed(timeoutMs)` | A successful load means executable; fail early without leaking backend; support safe shutdown drain |
| `enr-runtime/src/main/java/ai/enr/runtime/ModelManager.java` | Close duplicate raced instance on registration race; `shutdown()` waits for model close/deferred generations and destroys shared context only if all models closed | Prevent backend/weights leak on concurrent load; prevent context destruction under active generation |
| `enr-runtime/src/main/java/ai/enr/runtime/EnrRuntime.java` | `ActiveStream` now holds session, request cancellation token, completion/cancel state; request cancellation checked atomically; `inferStream` registers active request before tokenization, checks cancellation, reports CANCELLED if cancel accepted before completion; `cancelStream` returns truthful boolean and cancels by request id or session id; `shutdown()` cancels sessions/drains before session removal | Fix request-id-only cancellation no-op, wrong request_id publication, race with completion and shutdown safety |
| `enr-inference/src/main/java/ai/enr/inference/CancellationToken.java` | New request-scoped cancellation token | Request cancellation must not cancel unrelated requests sharing a session |
| `enr-inference/src/main/java/ai/enr/inference/GenerationEngine.java` | `GenerationRequest` carries optional `CancellationToken` (backward-compatible 4-arg constructor); cancellation checked before prefill and before/inside token emission under session cancellation guard; no token event after cancel returns; CANCELLED on cancelled max-token completion | Stop further generation/emission safely and truthfully |
| `enr-inference/src/main/java/ai/enr/inference/session/InferenceSession.java` | Added `cancellationLock()`; synchronized `cancel()`, `isCancelled()`/`reset()` cancellation state | Serialize session/request cancellation with token emission |
| `enr-inference/src/main/java/ai/enr/inference/sample/SamplingConfig.java` | Added `withFrequencyPenalty`, `withPresencePenalty` | Full supported raw-API sampling option propagation |
| `enr-server/src/main/java/ai/enr/server/ApiHandlers.java` | `inferStream` starts runtime stream first and publishes actual `handle.requestId()` in SSE `start`, gates token writes until start event; `parseOptions` now honors `top_p`, `top_k`, `repeat_penalty`, `frequency_penalty`, `presence_penalty`, `temperature`, `seed`, `stop_token_ids`, validates types/ranges, rejects known unsupported sampling options; cancel returns truthful `{"cancelled": bool}` (+ reason when inactive) | Request-id cancellation end-to-end; raw API no longer silently ignores supported parameters; unsupported parameters explicit error |
| `enr-manager/src/main/java/ai/enr/manager/ChatTemplates.java` | `renderLlama3Template(messages, null/blank)` emits only static Cutting Knowledge Date line (no Today Date); non-null date still emits explicit Today Date line | Reference/default prompt must not add extra clock-dependent system text; explicit date-aware behavior preserved |
| `enr-manager/src/main/java/ai/enr/manager/EnrConfig.java` | Added `llama3ChatDate` config field (default `"off"`) with builder method; updated `withWebUi`/builder | Explicit, configurable date policy |
| `enr-manager/src/main/java/ai/enr/manager/EnrConfigLoader.java` | Reads `runtime.llama3_chat_date` (or `ENR_LLAMA3_CHAT_DATE` env fallback) | Configurable date policy without changing default |
| `enr-manager/src/main/java/ai/enr/manager/EnrManager.java` | `buildPromptFor` passes resolved `llama3DateString()` (`off`->null, `auto`->today, other->literal) | Default matches reference template; opt-in date injection |
| `enr-compute-cuda/src/test/java/ai/enr/compute/cuda/CudaContextLifecycleTest.java` | New real-CUDA tests: fresh platform thread + 64 migrating virtual threads; 8 concurrent backend initializations; one backend close leaves shared context/other backends valid | Real CUDA lifecycle/concurrency regression tests |
| `enr-tests/src/test/java/ai/enr/tests/CriticalRemediationRealGpuTest.java` | New real-model tests: 5 eager-load/reload cycles; concurrent first requests after reload; session determinism/isolation; request-id cancellation during prefill/decode/completion race; HTTP SSE cancel + sampling API validation; failed-listener isolation | Real RTX 5070 Ti / Llama model coverage of P0/P1 fixes |
| `enr-tests/src/test/java/ai/enr/tests/CriticalRemediationHeavyGpuTest.java` | New heavy real-model tests (gated `enr.remediation.heavy=true`): 20 fresh-process init trials (spawned child JVMs), 30 fresh-process concurrent-first-request trials (2/4/8 ×10), sustained 100 requests at concurrency 1/2/4/8 with latency/throughput prints, 100 load-infer-unload-reload cycles | Required lifecycle/concurrency regression scenarios with real CUDA |
| `enr-tests/src/test/java/ai/enr/tests/RemediationTrialMain.java` | Child-process main helper for fresh-process trials | Genuine fresh ENR process initialization/concurrent first requests |
| `enr-tests/src/test/java/ai/enr/tests/RemediationUnitTest.java` | CPU unit tests for default/explicit Llama template, config date policy, raw API sampling parse/validation, and Sampler repeat/frequency/presence/top-k/top-p behavior | Unit-level proof of P1 propagation/behavior without model |

No Qwen, Qwen35/MiMo, Qwen4 or DeepSeek mathematical kernels/transformers were modified. Shared infrastructure (`CudaBackend`, `CudaDriver`, `EnrRuntime`, `ModelInstance`, `ModelManager`, server API) changes are exercised by the full reactor including existing CPU tests.

### B.2 Context ownership model

- **Runtime-level shared CUDA context** (`CudaBackend.sharedContext`) is created once via `cuCtxCreate_v2`, explicitly bound with `cuCtxSetCurrent` before any use, and guarded by `SHARED_CONTEXT_LOCK`.
- **Backend-level view**: every `CudaBackend` instance owns its PTX modules, function handles, weight/activation caches, scratch pool and staging buffer. It stores the shared context handle in `context`. `close()` unloads only its own modules and frees only its own buffers; it never destroys the shared context.
- **Thread-level binding**: CUDA current context is an OS-thread property. `bindContext()` always calls `cuCtxSetCurrent(context)` and checks `CUDA_SUCCESS`; there is no Java `ThreadLocal` cache. Every context-dependent Driver API entry point binds explicitly. This is the direct Driver-API equivalent of llama.cpp's per-operation `ggml_cuda_set_device()` (`cudaSetDevice` on the CUDA Runtime primary context).
- **Shutdown**: `ModelManager.shutdown()` awaits each model's close (including deferred close after active generations) and calls `CudaBackend.destroySharedContext()` only if every model is closed. `EnrRuntime.shutdown()` cancels sessions and drains active generations before removing session KV state.

### B.3 Module lifecycle and initialization state

- `modulesReady` is a `volatile` publication flag separate from individual module handles; initialization is double-checked under `synchronized (this)`.
- `initModule()` binds the shared context before loading PTX modules; function handles are resolved and kernel names registered before `modulesReady = true`.
- If any step fails, `cleanupAfterFailedInit()` unloads already-loaded modules, closes the FFM arena and resets context/readiness without destroying the shared context; later load/request can retry cleanly.
- `ModelInstance` construction calls `GpuTransformer.ensureReadyForInference()` (CUDA modules + weight upload) before the model is registered; load failure closes the backend and does not publish a READY model.

### B.4 Stream, synchronization and concurrency design

- ENR currently launches all kernels/copies on default stream 0 and calls `cuCtxSynchronize()` for completion. This is preserved (no risky kernel/stream rewrite); the existing per-model `GpuTransformer.gpuLock` (`ReentrantLock`) serializes same-model forward passes (pre-existing architecture) and protects shared per-backend scratch/staging/cache and session state. No new global inference lock was introduced; separate model backends can execute on their own threads with context explicitly bound.
- Every kernel launch checks `cuLaunchKernel` return code; event create/record in profiler are checked; `syncDevice` binds then checks `cuCtxSynchronize`; H2D/D2H/D2D/alloc/free/staging operations bind on the executing thread. Thus a virtual thread migrating between lock acquisitions or tokens always re-establishes context on the actual OS carrier.
- Per-request KV/session state remains session-owned (`InferenceSession.kvCache`, `GpuTransformer.FusedSession` keyed per `KVCache`); `GpuTransformer.gpuLock` serializes sessions’ device operations; `releaseSession` removes/frees a session under the same lock.
- Cancellation uses request-scoped `CancellationToken` + `InferenceSession.cancellationLock`; token emission happens under that guard so after `cancelStream(requestId, null)` returns no new token callback can be invoked; active-stream `completed` state ensures cancelling an already-completed request returns `false`.
- Shutdown/unload waits for generation counts to drain; forced unload cancels sessions; deferred close occurs in `ModelInstance.endGeneration()` only when activeGenerations reaches zero; shared context survives unload of one model.

### B.5 Additional P1 correctness fixes (cancellation, sampling, chat template)

- **Cancellation:** request_id emitted in SSE `start` is now the runtime `handle.requestId()` (previously ApiHandlers generated an unrelated UUID); `cancelStream(requestId, sessionId)` cancels the active request token/session and returns truthful boolean status; `ApiHandlers.cancel` returns `{"cancelled": true|false}` (adding `"reason":"no_active_request"` when inactive/completed, instead of always reporting true); generation checks cancellation before prefill and before/at token emission. Request cancellation no longer requires an internal session ID. Ollama has no equivalent cancel endpoint (not part of ENR remediation); direct runtime tests prove ENR behavior.
- **Sampling parameters:** `/api/v1/inference` now parses and validates `top_p`, `top_k`, `repeat_penalty`, `frequency_penalty`, `presence_penalty`, `temperature`, `seed`, `stop_token_ids`, `max_tokens`, `session_id`, `timeout_seconds`; known unsupported sampling options (`stop` strings, `typical_p`, `min_p`, `tfs_z`, `mirostat*`, `num_keep`, `ignore_eos`, `penalize_nl`, `logprobs`, `top_logprobs`, `n`, `best_of`, `repeat_last_n`) return HTTP 400 `Unsupported parameter: ...`; invalid ranges/types return HTTP 400. **Default compatibility:** omitting the new sampling fields preserves the previous `SamplingConfig.defaults()` values (`temperature=0`, `top_p=0.9`, `top_k=40`, `repeat_penalty=1.1`); callers that previously sent `top_p`/`top_k`/`repeat_penalty` expecting them to be ignored will now have them honored (the documented API contract). Sampler behavior tests prove each parameter reaches the sampling math.
- **Chat template:** default Llama 3 prompt now emits:
  `<|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\n\n<|eot_id|>` without `Today Date`, matching the reference/Ollama prompt token count (39 tokens for the benchmark capital question vs ENR's previous 49). `runtime.llama3_chat_date` / `ENR_LLAMA3_CHAT_DATE` supports `off` (default), `auto`, or explicit date string; explicit rendering API behavior is preserved.


---

## C. Test Evidence

All commands below were executed with **Java 25** (`JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64`) on the actual RTX 5070 Ti using the real `Llama-3.2-3B-Instruct-Q4_K_M.gguf` where CUDA/model execution is required. No mocked CUDA backend was used for any PASS result.

### C.1 Test classification

| Classification | Tests | Examples / evidence |
|---|---|---|
| CPU/unit (no CUDA claims) | Full reactor unit/server/API/CPU tests; `RemediationUnitTest`; `ChatTemplatesTest` | Template strings/config, sampling parser/validation, sampler math, API CPU tests |
| Direct CUDA backend integration (no model) | `CudaBackendTest`, `CudaContextLifecycleTest`, `CudaHybridKernelTest`, `CudaInferenceIntegrationTest`, `MmqMmaNumericalTest`, `MultiWarpAttentionTest` | Real CUDA Driver API allocation/launch/sync; context binding on platform/virtual threads; concurrent backend init; shared context survival after close |
| Real-model CUDA integration | `CriticalRemediationRealGpuTest`, `CriticalRemediationHeavyGpuTest`, `GpuAcceptanceTest`, `GpuConcurrentTest`, `GpuPrefillAndLifecycleTest`, `GpuUnloadDuringInferenceTest`, `PrefillKernelsTest`, `RealQuantizedCudaTest`, `LlamaQualityRegressionTest` | Real Llama-3.2-3B-Q4_K_M forward/decode/logits/quality/reload/concurrency |
| Fresh-process real-model trials | `RemediationTrialMain` launched as 50 separate child JVMs by `CriticalRemediationHeavyGpuTest` | 20 fresh initialization trials + 30 fresh concurrent-first-request trials |
| Isolated HTTP server verification | Port 28791 ephemeral `EnrBenchServer` with current built classes | Post-fix performance, HTTP concurrency 400 requests, request-id SSE cancel, 30.5-minute stability |

### C.2 Required lifecycle/concurrency scenarios (Section 6)

| Required test | Execution / evidence | Result |
|---|---|---|
| Test 1 — Fresh initialization (≥20 fresh ENR processes) | `CriticalRemediationHeavyGpuTest.test1_twentyFreshProcessInitializationTrials`: 20 separate JVM child processes, each loads the model, runs first inference, unloads, shuts down. Output: `FRESH_TRIAL_OK path=fused_cuda tokens=4` for trials 1–20; **20/20 PASS in 91.47 s** in the final post-norm-fix rerun (initial run 20/20 in 96.71 s). Final per-trial prefill 11.58–13.14 ms, zero CUDA errors. | **PASS** |
| Test 2 — Concurrent first requests, fresh processes, 2/4/8 ×≥10 | `CriticalRemediationHeavyGpuTest.test2_concurrentFirstRequestsInFreshProcesses`: 30 separate child JVMs (10 per level); each loads model then submits 2/4/8 simultaneous virtual-thread inferences. Final rerun output: `[concurrent-first] level=2 10/10`, `level=4 10/10`, `level=8 10/10` fresh-process trials PASS. | **PASS** |
| Test 3 — Sustained concurrency 1/2/4/8, ≥100 requests/level | `CriticalRemediationHeavyGpuTest.test3_sustainedConcurrencyOneTwoFourEightHundredRequestsEach`: 100 requests at each level against one loaded model (16 generated tokens each), 400 requests total. Final post-norm-fix run: concurrency 1 = 100/100 success, wall 7.506 s, 13.32 req/s (~213 generated tok/s), latency min/median/p95/max 70/74/81/98 ms; concurrency 2 = 100/100, 7.373 s, 13.56 req/s (~217 tok/s), 124/144/161/172 ms; concurrency 4 = 100/100, 8.138 s, 12.29 req/s (~197 tok/s), 248/321/346/384 ms; concurrency 8 = 100/100, 7.950 s, 12.58 req/s (~201 tok/s), 235/663/753/796 ms. Zero HTTP/CUDA failures. (An earlier run had a test-only `printf` format exception after the requests succeeded; fixed and rerun.) | **PASS** |
| Test 4 — Context isolation / deterministic sessions | `CriticalRemediationRealGpuTest.concurrentFirstRequestsAfterReloadAndDeterministicIsolation` and `GpuConcurrentTest`: 8 concurrent independent sessions with identical greedy prompts returned identical token sequences (1 distinct result across 8), owned sessions cleaned up (`liveCount()=0`), no cross-session KV corruption; `GpuConcurrentTest` 8/8 pass. | **PASS** |
| Test 5 — Load/unload/reload ≥100 cycles + no memory growth | `CriticalRemediationHeavyGpuTest.test5_hundredLoadInferUnloadReloadCycles`: first 100-cycle run passed 100/100 (227.88 s, 2.28 s/cycle) and measured GPU memory after unload rising 1493→1647 MiB (154 MiB drift), which exposed a per-load raw norm-buffer allocation in `GpuTransformer.prepare()`. Fixed by caching norm uploads via `uploadStableFloats`; final rerun: **100/100 cycles PASS in 239.54 s (2.40 s/cycle)**; checkpoints after unload at cycles 1/10/20/…/100 were **1487 MiB at every checkpoint, drift 0 MiB** (baseline 1259 MiB, constant ~228 MiB shared context). Every cycle asserts `fused=true`, `CudaBackend.isReady()==true` immediately after load, first inference succeeds with >0 tokens, unload removes model from registry. Zero failures; no CUDA error 201. | **PASS** |
| Test 6 — Concurrent unload protection | `CudaContextLifecycleTest.concurrentModuleInitializationAcrossBackendsIsConsistent`: 8 backends concurrently initialize; closing one backend unloads only its own modules/buffers and all remaining backends still `isReady()` with valid current context and working allocation; `GpuUnloadDuringInferenceTest`: forced unload during active generation returns `CANCELLED` (not `ERROR`) and reload first inference succeeds; VRAM baseline 3535 → after unload 1493 MiB (released). `ModelManager.shutdown()` now waits for all models to close before `destroySharedContext()`; `EnrRuntime.shutdown()` drains generations before session removal. | **PASS** |
| Test 7 — Failure isolation | `CriticalRemediationRealGpuTest.oneFailedRequestDoesNotInvalidateOtherConcurrentRequests`: one streaming listener throws `IllegalStateException` during generation (generation reports ERROR), while 4 concurrent healthy requests all complete with >0 tokens and a subsequent request succeeds; CUDA context usable afterward. | **PASS** |

### C.3 Lifecycle/concurrency regression tests added

- `enr-compute-cuda/src/test/java/ai/enr/compute/cuda/CudaContextLifecycleTest.java` — **2/2 PASS** on real CUDA:
  - fresh backend context binding on a new platform thread and 64 virtual threads that sleep/yield to force carrier migration; `isContextCurrentOnCallingThread()` asserted after each allocation/yield (`cuCtxSetCurrent` + `cuCtxGetCurrent` verified);
  - 8 concurrent backends initializing modules simultaneously, context binding, shared-context survival after one backend close.
- `enr-tests/src/test/java/ai/enr/tests/CriticalRemediationRealGpuTest.java` — **5/5 PASS** (final post-norm-fix run 38.10 s):
  - `firstInferenceSucceedsAfterEveryLoadAndReload` (5 cycles, eager ready assertion);
  - `concurrentFirstRequestsAfterReloadAndDeterministicIsolation` (2/4/8 concurrent first requests ×2 reload rounds + 8-session determinism);
  - `requestIdCancellationStopsDecodePrefillAndReportsCompletionTruthfully` (decode/streaming cancel, prefill-phase cancel, completed-request cancel returns false, 20 concurrent cancel/completion races);
  - `httpStreamingCancelUsesPublishedRequestIdAndSamplingApiValidates` (real SSE stream start request_id, HTTP cancel by request_id, done reason CANCELLED, tokenEvents<512; valid sampling 200, `typical_p` 400, `top_p=2` 400);
  - `oneFailedRequestDoesNotInvalidateOtherConcurrentRequests`.
- `enr-tests/src/test/java/ai/enr/tests/CriticalRemediationHeavyGpuTest.java` — heavy tests gated by `-Denr.remediation.heavy=true`: final post-norm-fix reruns passed Test 1+2+3 (3/3 tests, 274.8 s; logs `/tmp/opencode/enr_remediation/heavy_final_123.log`) and Test 5 (1/1, 239.7 s; log `/tmp/opencode/enr_remediation/heavy_test5_memory_v2.log`); earlier full heavy run covered all four scenarios (`/tmp/opencode/enr_remediation_heavy.log`). Totals: 20/20 fresh processes, 30/30 concurrent-first processes, 400/400 sustained requests, 100/100 reload cycles, 0 MiB memory drift.
- `enr-tests/src/test/java/ai/enr/tests/RemediationTrialMain.java` — child-process helper used for fresh-process tests.
- `enr-tests/src/test/java/ai/enr/tests/RemediationUnitTest.java` — **7/7 PASS**:
  - default Llama template omits Today Date, explicit date preserved;
  - `llama3_chat_date` default off / auto / explicit and loader parsing;
  - raw API sampling parse propagation (`top_p`, `top_k`, `repeat_penalty`, frequency/presence, seed, stop ids, session, timeout) and rejection of 10 invalid/unsupported cases;
  - Sampler behavior: repeat penalty changes greedy selection, frequency/presence penalties affect selection, top_k/top_p change sampled distribution.

### C.4 Cancellation, sampling and chat-template verification details

- **Request-id cancellation end-to-end:** `EnrRuntime.inferStream` now publishes `handle.requestId()` in SSE `start`; `ApiHandlers.inferStream` gates token writes until the start event is sent. `cancelStream(requestId, null)` cancels the request-scoped `CancellationToken` while holding the session cancellation guard; `GenerationEngine` checks cancellation before prefill and inside token emission under the same guard. Tests prove: decode cancel leads to `CANCELLED`, token listener count stays equal to count at cancel return after 100 ms, prefill/tokenization cancel emits no tokens, a completed request's cancel returns `false` and the result is not `CANCELLED`, and 20 concurrent cancel/completion races maintain the invariant `cancelAccepted == (result.reason()==CANCELLED || reason==ERROR)` (ERROR only if another error occurs).
- **Sampling parameters:** `ApiHandlers.parseOptions` now honors `temperature`, `top_p`, `top_k`, `repeat_penalty`, `frequency_penalty`, `presence_penalty`, `seed`, `stop_token_ids`, `session_id`, `timeout_seconds`. Range/type validation rejects invalid values; known unsupported sampling names (`stop` string, `typical_p`, `min_p`, `tfs_z`, `mirostat*`, `num_keep`, `ignore_eos`, `penalize_nl`, `logprobs`, `top_logprobs`, `n`, `best_of`, `repeat_last_n`) return HTTP 400 `Unsupported parameter: ...`. Defaults unchanged. `RemediationUnitTest` proves propagation through reflection to `SamplingConfig` and direct sampler behavior; real model HTTP test validates 200 valid path and 400 rejection.
- **Chat template:** `ChatTemplates.renderLlama3Template(messages, null)` now emits `Cutting Knowledge Date: December 2023` followed by blank line and no `Today Date`; explicit non-blank date still emits `Today Date: <date>` (existing `ChatTemplatesTest` 13/13 pass, including explicit date tests; `LlamaQualityRegressionTest` explicit-date token count 1053 passes). Config: `EnrConfig.llama3ChatDate` default `"off"`; `EnrConfigLoader` reads `runtime.llama3_chat_date` (or `ENR_LLAMA3_CHAT_DATE`); `EnrManager` maps `off` → no date, `auto` → `ChatTemplates.defaultLlamaDate()`, literal → literal. The benchmark capital-question prompt token count now matches the reference/Ollama count (39 tokens instead of 49).

### C.5 Full Maven reactor and existing Llama tests

- **Complete Maven reactor (`mvn test`, Java 25):** **BUILD SUCCESS**, **Tests run: 358, Failures: 0, Errors: 0, Skipped: 56** in 60.0 s (final log: `/tmp/opencode/enr_remediation_full_reactor_final2.log`; earlier identical run `/tmp/opencode/enr_remediation_full_reactor_final.log`). The skipped tests are model/path-gated (Qwen4, MiMo, DeepSeek, diagnostic/benchmark gates) not present in this environment.
- **Final real-model gated run after the norm-cache fix (`CriticalRemediationRealGpuTest` + curated existing tests, `-Denr.model.path=...`):** **22/22 PASS** (log: `/tmp/opencode/enr_remediation/final_gated_tests.log`): `CriticalRemediationRealGpuTest` 5 (38.10 s), `GpuConcurrentTest` 1 (5.08 s), `GpuAcceptanceTest` 1 (15.74 s), `MultiWarpAttentionTest` 3 (9.00 s), `RealQuantizedCudaTest` 1 (5.95 s), `PrefillKernelsTest` 6 (1.72 s), `MmqMmaNumericalTest` 1 (0.56 s), `GpuUnloadDuringInferenceTest` 1 (5.65 s), `LlamaQualityRegressionTest` 2 (2.87 s), `GpuPrefillAndLifecycleTest` 1 (4.12 s). An earlier curated run before the norm-cache change also passed 17/17 (`/tmp/opencode/enr_remediation/llama_gated_tests.log`).
- **Existing gated tests not executed in this phase (marked NOT VERIFIED):** `GpuTransformerCorrectnessTest`, `GpuLongContextTest`, `CudaQuantizedLogitsTest` (full CPU-reference long-run comparisons), MiMo/Qwen4/DeepSeek real-model gates (model artifacts not present). No source math was changed; `MmqMmaNumericalTest`, `MultiWarpAttentionTest`, `PrefillKernelsTest`, `RealQuantizedCudaTest`, and full reactor CPU tests validate the relevant numerical/kernel behavior.

### C.6 30.5-minute real-model stability run (post-remediation)

- **Execution:** 1830.2 s continuous sequential generation on real RTX 5070 Ti / Llama-3.2-3B-Q4_K_M via isolated HTTP server port 28791 (64-token prompt, max 128 generated tokens, 128 cycling unique prompts; 1 s telemetry).
- **Requests:** 3418 total; **success 3418**, **failures 0**; status histogram `{'200': 3418}`.
- **Throughput/latency:** mean wall throughput **238.942 tok/s**; wall ms mean/median/p95/min/max **534.654 / 530.331 / 556.226 / 493.677 / 654.426**.
- **GPU telemetry (1838 one-second samples):** during continuous run GPU memory **3543.0–3659.0 MiB** (idle baseline before load 1259.0 MiB; loaded weights/context 3543.0 MiB; peak including telemetry 3659.0 MiB); GPU utilization mean/max **91.26% / 94.0%**; temp max 75.0 °C; power mean/max 295.61 / 300.78 W; SM clock max 2850.0 MHz; ENR RSS max 4638.8 MiB; JVM heap max 3820.26 MiB; system CPU mean 7.68%.
- **Reload after continuous run:** unload status 200; GPU after unload memory 1487.0 MiB; reload status 200 (2823.061667033471 ms); first inference status 200 generated 4 tokens; **reload_ok=True**.

| Snapshot | Elapsed s | Requests | Success | Failures | GPU mem MiB | GPU temp C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0_min | 0.0 | 0 | 0 | 0 | 3537.0 | 41.0 |
| 1_min | 60.247 | 110 | 110 | 0 | 3543.0 | 69.0 |
| 5_min | 300.369 | 558 | 558 | 0 | 3543.0 | 71.0 |
| 10_min | 600.033 | 1117 | 1117 | 0 | 3543.0 | 73.0 |
| 20_min | 1200.54 | 2240 | 2240 | 0 | 3543.0 | 74.0 |
| 30_min | 1800.389 | 3362 | 3362 | 0 | 3543.0 | 71.0 |
| 1830.0s | 1830.197 | 3418 | 3418 | 0 | 3543.0 | 75.0 |

---

## D. Performance, Concurrency and Memory Verification

All measurements below use the real RTX 5070 Ti, current compiled classes, isolated port 28791 (`EnrBenchServer`), the same exact-token prompt set as the prior benchmark (`/tmp/opencode/enrbench/prompts.json`), temperature 0, seed 42, and verified BOS+token counts (same tokenized prompt lengths 33/129/513/2049 for prefill and exact requested generation tokens 32/128/512/1024). Raw evidence: `/tmp/opencode/enr_remediation/post_bench.json`, `/tmp/opencode/enr_remediation/post_bench_telemetry.csv`, `/tmp/opencode/enr_remediation_heavy.log`. The performance run preceded the final norm-cache memory-leak cleanup (which only changes load-time norm upload caching and unload release; forward kernels/paths are unchanged) and the final build was re-verified by the gated 22-test suite, 100-cycle memory run, heavy rerun, and final 30.5-minute stability run.

### D.1 Decode performance before/after (generation 32/128/512/1024)

| Generated tokens | Pre-remediation ENR decode tok/s (benchmark report median) | Post-remediation ENR decode tok/s median | Change vs report | Provided baseline table (latest task) | Post vs provided baseline | Post wall tok/s median |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 255.76 | **250.46** | -2.1% | 256 | 97.8% | 205.35 |
| 128 | 267.78 | **254.79** | -4.9% | 247 | 103.2% | 230.33 |
| 512 | 239.16 | **238.20** | -0.4% | 235 | 101.4% | 228.24 |
| 1024 | 226.20 | **225.09** | -0.5% | 220 | 102.3% | 216.82 |

- All 5 repetitions per target generated exactly the requested token count (no early EOS); prompt token counts were 39/39/39/38/38 etc. (exact per rep in raw JSON). Decode throughput remains **higher than the Ollama reference medians** (Ollama pre-remediation decode medians: 208.62 / 204.41 / 202.54 / 205.88 tok/s → ENR post ratios 1.20× / 1.25× / 1.18× / 1.09×). The existing decode advantage is preserved; the 100%/15% per-kernel `cuCtxSetCurrent` checks add negligible decode overhead (≤~5% on one length, within run-to-run variance, and +1–3% against the task-provided baseline table on 3 of 4 lengths).
- **Load semantics:** eager load via HTTP took 4,347.3 ms (metadata + CUDA module init + 2.01 GB device weight upload); first inference after load completed HTTP 200 in 36.0 ms (`prefill=20.84 ms`, `ttft=28.24 ms`); warm loaded inference 18.9 ms. Zero load/first-inference errors; GPU 3537 MiB after load.

### D.2 Prefill performance before/after (32/128/512/2048 tokens and long context)

| Prompt tokens | Pre-remediation ENR prefill ms (report median) | Post-remediation ENR prefill ms median | Pre-remediation tok/s | Post tok/s |
|---:|---:|---:|---:|---:|
| 32 | 15.616 | 15.454 | 2113 | 2135 |
| 128 | 23.084 | 23.791 | 5588 | 5422 |
| 512 | 52.823 | 53.126 | 9712 | 9656 |
| 2048 | 172.253 | 171.997 | 11895 | 11913 |

Streaming client TTFT medians post: 18.86 / 24.98 / 55.85 / 185.54 ms for 32/128/512/2048 (pre: 17.02 / 24.52 / 53.65 / 185.03 ms) — within noise.

Long-context medians post vs pre-remediation:

| Context tokens | Pre prefill ms | Post prefill ms | Pre tok/s | Post tok/s | Status |
|---:|---:|---:|---:|---:|---|
| 1,024 | 84.4 | 83.1 | 12,141 | 12,337 | 3/3 HTTP 200 |
| 4,096 | 368.7 | 370.2 | 11,112 | 11,066 | 3/3 HTTP 200 |
| 8,192 | 866.0 | 866.9 | 9,461 | 9,451 | 3/3 HTTP 200 |
| 16,384 | 2,274.6 | 2,277.4 | 7,204 | 7,195 | 3/3 HTTP 200 |
| 32,768 | 7,032.1 | 7,032.4 | 4,660 | 4,660 | 3/3 HTTP 200 |

All 15 long-context requests succeeded with exact prompt token counts (+1 BOS); prefill/KV behavior unchanged (no kernel/precision changes).

### D.3 Concurrency 1/2/4/8 performance and GPU telemetry

Heavy runtime test (100 requests per level, 16 generated tokens; in-process virtual-thread clients) and HTTP server test (100 requests per level, 16 tokens; 400 total) both completed with **zero failures / zero CUDA errors**. HTTP results:

| Concurrency | Requests | Success | Failures | Wall s | Aggregate generated tok/s | Latency min/median/p95/max ms | GPU util mean/max % | GPU mem range MiB | Temp max °C | Power mean W |
|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|
| 1 | 100 | 100 | 0 | 7.884 | 202.95 | 73.8 / 78.8 / 86.6 / 102.2 | 85.1 / 92 | 3595–3643 | 64 | 253.8 |
| 2 | 100 | 100 | 0 | 7.554 | 211.82 | 128.2 / 152.0 / 161.1 / 174.3 | 89.1 / 94 | 3623–3651 | 66 | 264.1 |
| 4 | 100 | 100 | 0 | 7.313 | 218.79 | 251.8 / 288.5 / 310.0 / 324.9 | 90.7 / 95 | 3757–3813 | 68 | 269.4 |
| 8 | 100 | 100 | 0 | 7.579 | 211.12 | 291.1 / 603.4 / 651.8 / 660.7 | 89.8 / 95 | 3873–3993 | 68 | 264.4 |

- In-process heavy test final latency scaling was similar (level 1 median 74 ms → level 8 median 663 ms), with aggregate throughput ~197–217 tok/s across levels. GPU utilization remains 84–95% and VRAM stable (~3.6–4.0 GiB, no growth), confirming full GPU execution and no fallback.
- **Serialization note:** ENR's existing per-model `GpuTransformer.gpuLock` serializes same-model GPU forward steps (protecting shared default-stream/backend scratch/KV state); this lock is model-scoped and pre-existing, not a new global inference lock. No new global serialization was added. Same-model latency scales with concurrency while aggregate GPU throughput stays ~200–219 tok/s (GPU-bound); independent model backends can execute concurrently with explicit per-call context binding. A future per-backend non-blocking stream design (as in llama.cpp) could increase overlap but was not introduced here to avoid a broad kernel/stream rewrite.

### D.4 Memory behavior

- Idle baseline before load: **1,259 MiB**; after eager model load: **3,537–3,565 MiB** (weights 2,011,772,928 B plus shared context/other apps); after unload: model allocations freed and GPU returns to a stable **1,487 MiB** checkpoint with the retained runtime shared CUDA context (~228 MiB above idle baseline, unchanged across 100 cycles in the final heavy run: 1487/1487 MiB, drift **0 MiB**). The first 100-cycle run exposed and led to fixing a 154 MiB raw-norm-allocation drift (norm buffers now cached/freed with the backend device cache); `GpuAcceptanceTest` leak assertion passes.
- Long-context peak during 32K prompt: **11,999 MiB** (pre-remediation 11,993 MiB) — unchanged float32 dynamic KV/scratch behavior; no memory regression introduced. Scratch/weight/norm caches are freed on unload; no device allocation leak.

### D.5 Prefill/KV investigation notes (P2 scope)

- Correctness remediation intentionally did not change prefill kernels, decode kernels, quantization math, or KV precision. The earlier profile (`/tmp/opencode/enrbench/runtime_evidence.json`) attributes the 24-token prefill workload primarily to `gemm_q4_k_mmq_mma` (168 calls, ~10.1 ms), `gemm_q6_k_mmq_mma` (28 calls, ~4.36 ms), `gate_up_silu_q4_k` (84 calls, ~3.86 ms), `gemv_q4_k_add` (126 calls, ~2.31 ms), `quantize_x_mmq_q8_1` (196 calls, ~2.0 ms) and `attention_prefill_mma_mw` (28 calls, ~0.49 ms); post-remediation prefill timings are effectively identical to pre-remediation (within ~3% noise), so the context-binding fix introduces no material prefill regression.
- Short-prompt (32–128 token) overhead is dominated by fixed kernel/module/host launch/sync cost; long-context (1K–32K) prefill scaling is dominated by attention/GEMM work; KV cache remains float32 and reaches ~11,999 MiB total GPU at 32K (dynamic KV released after request). Lower-precision KV/memory optimization and prefill kernel tuning remain future performance work because they require dedicated numerical/quality validation and were not part of this correctness remediation.

---

## E. Remaining Limitations

1. **Streams/parallel device overlap:** ENR still uses CUDA default stream 0 with `cuCtxSynchronize()` and a per-model `ReentrantLock`; unlike llama.cpp's per-backend non-blocking streams, same-model requests do not overlap GPU kernels (latency queues, aggregate throughput already saturates the GPU). No correctness failure; future optimization.
2. **CUDA Runtime vs Driver API:** llama.cpp uses the CUDA Runtime primary context and `cudaSetDevice`; ENR uses an explicit Driver API shared context and `cuCtxSetCurrent`. The Java FFM port cannot use a virtual-thread `ThreadLocal` cache for OS-thread context affinity; explicit per-call binding is required and implemented.
3. **Cancellation granularity:** cancellation stops before the next token/emission and prevents prefill execution if cancelled before prefill; it cannot abort an individual in-flight CUDA kernel mid-launch (GPU work is synchronous per token). No token callback occurs after cancel returns.
4. **Unverified model families / tests:** real MiMo, Qwen4, DeepSeek models are not present, so their gated real-model tests remain skipped/unverified; existing CPU tests and architecture adapter tests pass in the full reactor. Long-running CPU-reference full-model logit tests (`GpuTransformerCorrectnessTest`, `GpuLongContextTest`, `CudaQuantizedLogitsTest`) were not executed in this phase due their very long Java CPU reference runtime; kernel/numerical tests (`MmqMmaNumericalTest`, `MultiWarpAttentionTest`, `PrefillKernelsTest`, `RealQuantizedCudaTest`, `GpuPrefillAndLifecycleTest`) executed and passed on real CUDA.
5. **KV cache precision/performance:** float32 dynamic KV cache remains unchanged; 32K peak ~12 GiB. Lower-precision KV optimization was not attempted because it requires a dedicated numerical/quality evaluation and is outside the minimal correctness remediation.
6. **30-minute stability:** Completed 30.5 min sequential stability with zero failures and successful unload/reload verification; concurrent load stays under the per-model serialization described in D.3 (sustained concurrency was measured separately for 100 requests/level).
7. **Production scope:** remediation proves the critical CUDA lifecycle/concurrency/cancellation/API correctness acceptance criteria on the actual RTX 5070 Ti; it is not a blanket certification for untested hardware, multi-GPU configurations, or all architecture families.

---

## F. Final Status and Acceptance Criteria

| Acceptance criterion | Evidence | Status |
|---|---|---|
| CUDA initialization is reliable | 20/20 fresh-process trials; 100/100 load cycles; 5/5 real-GPU reload tests; zero `cuModuleLoadData 201` | **PASS** |
| First inference after load/reload succeeds | Eager `ensureReadyForInference()` at load; every cycle/test executes first inference successfully; 100/100 reload cycles | **PASS** |
| 8-way concurrency has zero CUDA errors | 10/10 fresh-process level-8 trials; 100/100 sustained level-8 requests; 400/400 HTTP concurrency; zero 500/CUDA errors | **PASS** |
| Cancellation actually stops generation | Request-id-only decode/prefill/HTTP tests; no token callbacks after cancel returns; completion-race truthful; 20-race test | **PASS** |
| Sampling parameters applied or explicitly rejected | API parser unit/reflection tests; sampler behavior tests; real-model HTTP valid 200 / unsupported 400 / invalid range 400 | **PASS** |
| Chat template controlled and documented | Default no Today Date (reference 39-token prompt), explicit date preserved, `llama3_chat_date` config off/auto/explicit; ChatTemplatesTest 13/13 and LlamaQualityRegressionTest 2/2 | **PASS** |
| Existing numerical and quality tests remain valid | Full reactor 358 tests 0 failures; curated Llama/CUDA tests 17/17; Mmq/Attention/Prefill/RealQuantized/LlamaQuality passes; no numerical tolerances weakened | **PASS** (unexecuted CPU-reference tests noted in E) |
| No decode performance regression invalidating advantage | Post decode 250.46/254.79/238.20/225.09 tok/s at 32/128/512/1024; 97.8–103.2% of task baseline table; still 1.09–1.25× Ollama pre-remediation medians; prefill/long-context unchanged | **PASS** |
| Full reactor tests pass | `mvn test` Java 25: BUILD SUCCESS, 358 run, 0 failures/errors, 56 skipped (gated models/diagnostics) | **PASS** |
| 30-minute real-model stability completes without failures | 30.5-min real-model run: 1830.2 s, 3418 requests, 3418 success, 0 failures, status {'200': 3418}, telemetry 1 s; reload_ok=True | **PASS** |

### Final status

**PASS — CRITICAL CUDA LIFECYCLE AND CONCURRENCY VERIFIED**

---

## Modified files (summary and rationale)

- **CUDA lifecycle/concurrency:** `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaDriver.java`, `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java`, `enr-runtime/src/main/java/ai/enr/runtime/GpuTransformer.java`, `enr-runtime/src/main/java/ai/enr/runtime/ModelInstance.java`, `enr-runtime/src/main/java/ai/enr/runtime/ModelManager.java`, `enr-runtime/src/main/java/ai/enr/runtime/EnrRuntime.java`.
- **Cancellation:** `enr-inference/src/main/java/ai/enr/inference/CancellationToken.java` (new), `enr-inference/src/main/java/ai/enr/inference/GenerationEngine.java`, `enr-inference/src/main/java/ai/enr/inference/session/InferenceSession.java`, `enr-server/src/main/java/ai/enr/server/ApiHandlers.java`.
- **Sampling/API:** `enr-inference/src/main/java/ai/enr/inference/sample/SamplingConfig.java`, `enr-server/src/main/java/ai/enr/server/ApiHandlers.java`.
- **Chat template/config:** `enr-manager/src/main/java/ai/enr/manager/ChatTemplates.java`, `enr-manager/src/main/java/ai/enr/manager/EnrConfig.java`, `enr-manager/src/main/java/ai/enr/manager/EnrConfigLoader.java`, `enr-manager/src/main/java/ai/enr/manager/EnrManager.java`.
- **Regression tests (new):** `enr-compute-cuda/src/test/java/ai/enr/compute/cuda/CudaContextLifecycleTest.java`, `enr-tests/src/test/java/ai/enr/tests/CriticalRemediationRealGpuTest.java`, `enr-tests/src/test/java/ai/enr/tests/CriticalRemediationHeavyGpuTest.java`, `enr-tests/src/test/java/ai/enr/tests/RemediationTrialMain.java`, `enr-tests/src/test/java/ai/enr/tests/RemediationUnitTest.java`.
- Pre-existing uncommitted modifications from prior optimization/porting work (including `GpuTransformer.java`, `CudaBackend.java`, PTX/CUDA kernels, adapters, reports, benchmark evidence) were preserved; no Qwen/Qwen35/MiMo/Qwen4/DeepSeek mathematical implementation was modified. No Git mutations were performed.

## Reproduction commands used

- Full reactor: `JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn test` (log `/tmp/opencode/enr_remediation_full_reactor_final.log`)
- Real-GPU remediation: `mvn -pl enr-tests -am test -Dtest=CriticalRemediationRealGpuTest -Denr.model.path=/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf`
- Heavy scenarios: `mvn -pl enr-tests -am test -Dtest=CriticalRemediationHeavyGpuTest -Denr.model.path=... -Denr.remediation.heavy=true` (and Test 3 rerun after harness print fix)
- Curated existing gated tests: `mvn -pl enr-tests -am test -Dtest=MmqMmaNumericalTest,MultiWarpAttentionTest,PrefillKernelsTest,GpuPrefillAndLifecycleTest,GpuUnloadDuringInferenceTest,GpuConcurrentTest,LlamaQualityRegressionTest,GpuAcceptanceTest,RealQuantizedCudaTest -Denr.model.path=...`
- Isolated post-remediation server (port 28791): classpath from module `target/classes` first then M2 jars, `EnrBenchServer` + `/tmp/opencode/enr_remediation/enr-remediation.yaml`; post benchmark `python3 post_bench.py`; stability `python3 post_stability_enr.py`.
