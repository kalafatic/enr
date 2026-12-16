# ENR Runtime Remediation Report

**Date:** 2026-12-15  
**Repository:** `/home/petr/git/enr-221126`  
**Build:** Java 25, Maven multi-module (`enr-core`, `enr-model-loader`, `enr-tokenizer`,
`enr-compute*`, `enr-inference`, `enr-runtime`, `enr-manager`, `enr-server`,
`enr-java-api`, `enr-cli`, `enr-tests`)  
**Scope:** implementation remediation following `ENR_OLLAMA_BENCHMARK_REPORT.md`, with
reference audit in `ENR_ARCHITECTURE_AUDIT.md`. No commit/push/reset/clean performed;
pre-existing unrelated working-tree changes preserved.

---

## 1. Executive Summary

Implemented a cross-cutting remediation of the shared inference runtime while preserving
the existing module boundaries and public API compatibility:

1. **Tokenizer** — replaced the O(n²) BPE merge scan with an O(n log n) linked-list +
   priority-queue merge implementation preserving exact merge semantics, and removed the
   per-character special-token full-list probe and full-prompt substring copies.
2. **Fused CUDA prefill** — added token-tiled batched Q4_K/Q6_K GEMV kernels, batch
   embedding, batch RoPE, batched KV append and tiled causal online-softmax attention
   prefill, compiled from checked-in CUDA C to PTX via NVRTC tooling; `GpuTransformer`
   now separates prefill from decode and executes prompt chunks without per-token device
   synchronization. Explicit fallback remains for unsupported shapes.
3. **Decode kernels** — added vectorised warp-per-row Q4_K/Q6_K GEMV kernels (32-bit
   weight loads, `float4`/`float2` x loads), fused QKV (same-quant), fused gate+up+SiLU,
   residual-accumulating GEMV, dual q/k RoPE, and reusable per-thread FFM launch storage.
4. **GPU memory lifecycle** — removed the permanent session retention: `Transformer`
   now exposes `releaseSession`/`releaseAllSessions`; `GpuTransformer` frees KV K/V and
   scratch deterministically; session maps use weak keys as a safety net; `SessionManager`
   releases executor session state; `GpuTransformer.grow` uses modest headroom and cleans
   up partial allocations on failure. Hybrid/Qwen4/DeepSeek session maps were also made
   weak/released.
5. **CUDA safety / unload / cancellation** — tokenization is now inside the active
   generation scope; `ModelInstance` supports deferred backend close when a forced unload
   races an active generation; `CudaBackend` is guarded by a closed flag (no stale
   re-initialisation), closes synchronised, destroys the context, and clears the current
   thread context. Per-model device operations are protected by `gpuLock` (safe
   serialization; no false parallel-GPU claim).
6. **Architecture adapter framework** — adapters now declare `ExecutorKind`; a new
   `ArchitectureExecutors` selector chooses the shared executor from the registered
   adapter instead of family `if/else` chains in `ModelInstance`; unknown families fail
   explicitly. No silent cross-architecture fallback was introduced.
7. **Architecture-specific improvements** — Qwen4 expert `gemvRows` now dispatches to the
   shared compute backend; DeepSeek routed MoE experts use the backend and MLA per-layer
   head projections are cached once per model; Qwen35/MIMO and Qwen4/DeepSeek session
   ownership is now deterministic.
8. **Prompt template** — added `ChatTemplates.renderLlama3Template` matching the GGUF
   Llama-3 template date/system prelude and system-message hoisting; ENR/manager uses it.
   Content tokenization matches Ollama; the residual +10 prompt-token difference vs
   Ollama 0.40.16 is due to Ollama's built-in template omitting the "Today Date" line,
   not a tokenizer defect.
9. **Observability** — added tokenization, prefill, decode, TTFT, per-phase throughput,
   model load time, current/peak VRAM and session-device-bytes to `GenerationResult`,
   `TextResult`, `Metrics`, manager responses, REST/OpenAI/Ollama endpoints (additive
   fields; existing clients keep working).
10. **Tests** — added tokenizer correctness/scaling tests, direct batched kernel
    numerical tests, multi-chunk prefill/lifecycle tests, decode bandwidth diagnostic,
    real-model prefill/tokenizer timing test, template tests and runtime observability
    test. Full non-gated Maven suite passes; gated real-model tests were run explicitly
    with local artifacts.

Performance validation is reported separately in
`ENR_PERFORMANCE_VALIDATION_REPORT.md` and must be read together with this report: the
remediation fixes the identified defects and improves measured performance substantially,
but does not yet satisfy every original 90%/110% Ollama target on the primary Llama 3.2
3B benchmark (details and exact numbers are in that report).

---

## 2. Files Changed

### Production source / resources

| File | Change |
|---|---|
| `enr-tokenizer/src/main/java/ai/enr/tokenizer/EvoBpeTokenizer.java` | Priority-queue linked-list BPE encode; first-char special-token dispatch; no full-prompt substring copy; pre-resolved byte fallback IDs |
| `enr-compute-cuda/src/main/cuda/prefill_kernels.cu` | New CUDA C source: vectorised decode GEMV/fused ops, token-tiled prefill GEMV, batch embedding/RoPE/KV append, tiled causal prefill attention |
| `enr-compute-cuda/src/main/resources/ai/enr/compute/cuda/enr_prefill_kernels.ptx` | Generated PTX artifact for the new kernels (NVRTC, sm_120) |
| `scripts/compile_prefill_ptx.py` | Offline build-time NVRTC compiler for `prefill_kernels.cu` (no Python production runtime) |
| `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java` | Loads new PTX module/functions; closed guard; synchronized idempotent close with context-clear; peak VRAM tracking; safe free accounting; per-thread reusable FFM launch storage (`LaunchScratch`) |
| `enr-inference/src/main/java/ai/enr/inference/Transformer.java` | Added `releaseSession`, `releaseAllSessions`, `sessionDeviceBytes` lifecycle hooks |
| `enr-inference/src/main/java/ai/enr/inference/GenerationEngine.java` | Prefill/decode timing; TTFT measurement; emit sampled token before next decode step (reduces TTFT and skips unnecessary final forward); additive result fields |
| `enr-inference/src/main/java/ai/enr/inference/HybridTransformer.java` | Weak session map + synchronized access + release hooks (MIMO/qwen35) |
| `enr-inference/src/main/java/ai/enr/inference/Qwen4Transformer.java` | Weak/releasable sessions; expert `gemvRows` routed through shared compute backend |
| `enr-inference/src/main/java/ai/enr/inference/DeepSeekTransformer.java` | Release hooks; backend-based routed MoE; MLA head projection caching |
| `enr-inference/src/main/java/ai/enr/inference/MoeBlock.java` | Added backend-executing `routedExpertsQuantized(ComputeBackend, ...)` overload |
| `enr-inference/src/main/java/ai/enr/inference/arch/ArchitectureAdapter.java` | Added `ExecutorKind` + default `executorKind()` |
| `enr-inference/src/main/java/ai/enr/inference/arch/Qwen35Adapter.java` | Declares `HYBRID` |
| `enr-inference/src/main/java/ai/enr/inference/arch/Qwen4ExpAdapter.java` | Declares `QWEN4` |
| `enr-inference/src/main/java/ai/enr/inference/arch/DeepSeekAdapter.java` | Declares `DEEPSEEK` |
| `enr-runtime/src/main/java/ai/enr/runtime/ArchitectureExecutors.java` | New adapter-driven executor selector (no family if/else chain; explicit unknown-family error) |
| `enr-runtime/src/main/java/ai/enr/runtime/GpuTransformer.java` | Batched chunked prefill + tiled attention path; vectorised/fused decode calls; deterministic session release/clear; gpuLock; headroom KV growth + rollback; `sessionDeviceBytes`/live session diagnostics; output tied logits via warp GEMV |
| `enr-runtime/src/main/java/ai/enr/runtime/ModelInstance.java` | Deferred safe close (`closeRequested`/`closeIfIdle`), closed guard for new engines, load duration, peak VRAM accessors, adapter-driven executor creation |
| `enr-runtime/src/main/java/ai/enr/runtime/ModelManager.java` | Load duration measurement; deferred-close-aware unload; shutdown closes instances |
| `enr-runtime/src/main/java/ai/enr/runtime/SessionManager.java` | Releases transformer session state on session removal |
| `enr-runtime/src/main/java/ai/enr/runtime/EnrRuntime.java` | Tokenization inside active-generation scope; timing measurement and `TextResult` breakdown; streaming tokenization guarded cleanup |
| `enr-runtime/src/main/java/ai/enr/runtime/Metrics.java` | Tokenization/prefill/decode/TTFT cumulative counters + throughputs |
| `enr-model-loader/src/main/java/ai/enr/loader/api/TensorStore.java`, `TensorStores.java`, `TensorEntry.java`, `LoadedModel.java` | `releaseCaches()` hooks + `LoadedModel.releaseHostCaches()` to drop materialized host tensor caches on unload |
| `enr-inference/src/main/java/ai/enr/inference/ModelWeights.java` | `clearCache()` called on unload |
| `enr-manager/src/main/java/ai/enr/manager/models/ModelManagementService.java` | Synchronized status publish/read + terminal listener ordering; progress and cancel revalidate state under the same lock; cancellation predicate treats closed/terminal jobs as stopped (fixes races exposed by the full-suite run) |
| `enr-manager/src/main/java/ai/enr/manager/ChatTemplates.java` | Faithful Llama-3 template with date/system preamble + `renderLlama3Template`; existing API kept |
| `enr-manager/src/main/java/ai/enr/manager/EnrManager.java` | Uses faithful template; adds native timing fields to local chat/stream responses and model load/VRAM/session fields |
| `enr-server/src/main/java/ai/enr/server/ApiHandlers.java` | Adds timing breakdown fields to non-stream and streaming inference responses |
| `enr-server/src/main/java/ai/enr/server/OllamaApiHandlers.java` | Copies native prefill/decode/tokenization/TTFT durations into Ollama-compatible fields `prompt_eval_duration`, `eval_duration`, `tokenization_duration`, `ttft_duration` (additive) |

### Tests added / updated

- `enr-tokenizer/src/test/java/ai/enr/tokenizer/BpeScalingTest.java` — reference-equivalence
  tests and non-quadratic scaling test.
- `enr-tests/src/test/java/ai/enr/tests/PrefillKernelsTest.java` — direct numerical checks
  of batch GEMV, embedding, RoPE, KV append and causal attention prefill vs CPU references.
- `enr-tests/src/test/java/ai/enr/tests/GpuPrefillAndLifecycleTest.java` — 300-token
  multi-chunk batched-vs-sequential equivalence and repeated-session VRAM lifecycle.
- `enr-tests/src/test/java/ai/enr/tests/PrefillPerformanceTest.java` — real tokenizer and
  warm prefill timings.
- `enr-tests/src/test/java/ai/enr/tests/DecodeBandwidthTest.java` — per-kernel decode
  bandwidth diagnostics.
- `enr-runtime/src/test/java/ai/enr/runtime/RuntimeObservabilityTest.java` — timing
  breakdown + metrics contract.
- `enr-tests/src/test/java/ai/enr/tests/ChatTemplatesTest.java` — template preamble tests.
- `enr-tests/src/test/java/ai/enr/tests/ArchitectureFrameworkTest.java` — updated for
  `deepseek2` recognition, Qwen4 executable plan, legacy combined KV-B explicit gap,
  unimplemented-capability diagnostics and real MiMo/Qwen4 descriptors.

### Deliverables added

- `ENR_ARCHITECTURE_AUDIT.md`
- `ENR_RUNTIME_REMEDIATION_REPORT.md` (this file)
- `ENR_ARCHITECTURE_COMPATIBILITY_MATRIX.md`
- `ENR_PERFORMANCE_VALIDATION_REPORT.md`
- `ENR_PERFORMANCE_VALIDATION_RESULTS.json` / `.csv` (raw v2 benchmark data)

---

## 3. Architectural Changes

### 3.1 Shared execution infrastructure (unchanged ownership boundaries)

- **One generation/session/streaming/API stack** remains: `EnrRuntime` → `ModelInstance`
  → `Transformer`/executor → `ComputeBackend` → `GenerationEngine` → HTTP adapters.
- The remediation did **not** add a second engine, scheduler, cache manager or tokenizer.
- `ArchitectureAdapter` still only describes requirements; `ExecutionPlanner` /
  `NativeReadiness` still separate recognition from executability.
- Executor selection is now capability-adapter driven (`ExecutorKind`) rather than
  family string branching in `ModelInstance`.

### 3.2 Tokenizer

`EvoBpeTokenizer.bpeEncode` formerly scanned the whole symbol list for the lowest merge
rank on every merge (O(n²)) and allocated concatenated strings per candidate. It now
builds an indexed doubly-linked list of symbols and a `PriorityQueue<MergeCandidate>` keyed
by `(rank, leftIndex)`, validating stale candidates lazily. Only the two pairs adjacent to
a merge are offered, preserving deterministic lowest-rank/leftmost semantics. The
special-token scan is indexed by first character and avoids substring copies when no
special token is present. `greedyEncode` uses pre-resolved byte-token IDs. The existing
`vocab`, `decode`, `IncrementalDecoder` and constructor APIs are unchanged.

### 3.3 Prefill/decode separation and CUDA kernels

- `GpuTransformer.forward` continues to handle explicit token-by-token decode for
  `ids.length == 1`, but multi-token prompt input now enters `prefillBatched`:
  - prompt is processed in 256-token chunks using token-tiled (`TOK_TILE=16`) Q4_K/Q6_K
    batch GEMV kernels with shared x tile per block;
  - embedding, RoPE, KV append and causal attention prefill are device-resident;
  - output norm and tied logits are computed on the last token at the end;
  - temporary device buffers are allocated per prefill call and freed in `finally`.
- A tiled online-softmax attention prefill kernel stages K/V tiles in shared memory for a
  block of 16 query tokens across 8 warps; causal mask uses absolute position.
- New vectorised decode kernels reduce x load instructions (Q4_K: one `float4` pair + one
  `uint32` weight load per superblock/lane; Q6_K: `float2` x loads + packed 16-bit
  weight/scale loads). QKV fusion is used when q/k/v share a quant type; residual GEMV
  accumulation and gate/up/SiLU fusion reduce launches.
- `CudaBackend` loads the new PTX module alongside existing modules; unsupported shapes
  continue to fall back explicitly to per-token decode (`supportsBatchedPrefill()` only
  enables shapes with `headDim <= 128`, multiples of 32/256).
- PTX is generated offline by `scripts/compile_prefill_ptx.py` using the existing
  NVRTC-based tooling approach; production runtime has no Python/Node dependency.

### 3.4 GPU memory ownership and lifecycle

- Every `FusedSession` owns exactly its two device KV buffers and its scratch buffer.
- `Transformer.releaseSession(KVCache)` / `releaseAllSessions()` are invoked by
  `SessionManager.remove` and `ModelInstance.close`; `GpuTransformer` removes the entry
  under `gpuLock` and frees all three pointers exactly once.
- Session maps are weak-keyed as an additional safety net; the explicit release is the
  normal deterministic path.
- `grow()` allocates both new buffers inside try/catch, frees allocated candidates on
  partial failure, then frees old buffers; growth is 25% headroom (or exact large-prompt
  requirement) rather than unconditional doubling.
- `HybridTransformer`, `Qwen4Transformer` and `DeepSeekTransformer` session maps are
  weak/releasable (`Map` state still keyed by `KVCache` identity).
- `CudaBackend` tracks current and peak allocated VRAM; accounting decrements safely and is
  reset on context close.
- `ModelInstance.closeNow` additionally clears `ModelWeights` F32 cache and calls
  `LoadedModel.releaseHostCaches()` (new `TensorStore.releaseCaches()` clears materialized
  `QuantizedWeight`/`byte[]`/`float[]` caches) and requests a best-effort JVM GC. Final-build
  cycles reduce JVM used heap from ~2.4–2.5 GB loaded to 0.41–0.47 GB after unload while GPU
  VRAM returns exactly to baseline.

### 3.5 Cancellation, unload and CUDA context safety

- `EnrRuntime.infer`/`inferStream` now acquire `model.beginGeneration()` **before**
  tokenization and keep it until result completion; errors during tokenization release
  the generation/session in cleanup.
- `ModelManager.unload` still cancels sessions and drains active generations for up to
  30 s; `ModelInstance.close()` defers actual backend destruction until the last active
  generation completes if draining did not finish, preventing use-after-free of native
  pointers.
- `CudaBackend.close()` is synchronized/idempotent, sets `closed` so a stale backend can
  never lazily re-create a context, destroys the context, and clears the thread's current
  context. `CudaBackend.ensureReady` throws an explicit "CUDA backend is closed" error.
- `GpuTransformer` serializes all device work on the model with `ReentrantLock gpuLock`
  (safety first; true parallel multi-stream GPU execution is not claimed).
- Generation cancellation is checked between decode steps and before sampling; forced
  unload while streaming now finishes with `CANCELLED` and reload works without process
  restart (`GpuUnloadDuringInferenceTest` PASS).
- During final full-suite verification, a pre-existing `ModelManagementService` race was
  discovered: a terminal `DownloadStatus` could be published before its terminal listener
  fired, and a stale progress snapshot could overwrite a concurrent cancel request; a
  failed teardown could then leave a scripted provider loop running because shutdown marked
  the job `FAILED` while cancellation checked only `CANCEL_REQUESTED`/`CANCELLED`. Status
  publication/notification and progress/cancel transitions are now synchronized under one
  monitor and stopped/closed/terminal jobs are treated as cancelled for worker loops;
  `ModelManagementServiceTest` passed 3 consecutive repeats and the full reactor.

### 3.6 Architecture adapter system and per-architecture work

- `ArchitectureAdapter.ExecutorKind`:
  - `STANDARD`: LlamaLayoutAdapter (llama/mistral/stablelm/qwen2/qwen3/yi/internlm2)
  - `HYBRID`: Qwen35Adapter (qwen35/qwen3next/MIMO)
  - `QWEN4`: Qwen4ExpAdapter (qwen4exp)
  - `DEEPSEEK`: DeepSeekAdapter (deepseek2 split MLA/MoE)
- `ArchitectureExecutors.create` resolves the adapter and constructs the corresponding
  shared executor, throwing for unknown families. It never silently re-routes a model
  through another architecture.
- Qwen4 MoE expert row loops (`gemvRows`) now use `ComputeBackend.matmulQuantized` so CPU
  and CUDA backends share the same quantized matvec infrastructure.
- DeepSeek MoE routed experts use a backend overload; `layerHeads` caches materialized
  per-head MLA projections across calls instead of re-dequantizing each token.
- MIMO/qwen35 remains executed by `HybridTransformer`; correctness is preserved and its
  session lifecycle is fixed, but GPU acceleration of the hybrid linear-attention/conv/
  RoPE/gating ops remains a documented architecture-specific gap.

### 3.7 Prompt templates

`ChatTemplates.renderLlama3Template(messages, dateString)` mirrors the actual Llama-3 GGUF
template: BOS, mandatory system header with "Cutting Knowledge Date: December 2023" and
"Today Date: dd MMM yyyy", first system message hoisted into the system header, trimmed
role contents and `<|eot_id|>` markers, final assistant header. Existing
`renderLlama3(messages)` remains for backwards compatibility/tests. `EnrManager` uses the
faithful template when the GGUF metadata template is Llama-3; ChatML and plain fallbacks
unchanged.

### 3.8 Observability

New additive fields (existing fields unchanged):

- `GenerationResult`: `prefillMs`, `decodeMs`, `firstTokenMs`.
- `EnrRuntime.TextResult`: `tokenizationMs`, `prefillMs`, `decodeMs`, `ttftMs`.
- Manager/API response (non-stream and streaming final chunk): `tokenization_ms`,
  `prefill_ms`, `decode_ms`, `ttft_ms`, `prefill_tokens_per_second`,
  `decode_tokens_per_second`, `tokenization_tokens_per_second`.
- Ollama API final responses (additive, nanosecond units matching Ollama convention):
  `prompt_eval_duration`, `eval_duration`, `tokenization_duration`, `ttft_duration`.
- `Metrics` JSON: cumulative tokenization/prefill/decode/TTFT and throughputs.
- Model details: `load_ms`, `vram_bytes`, `peak_vram_bytes`, `session_device_bytes`.
- `GenerationEngine` emits a sampled token immediately after prefill before running the
  next decode step, reducing TTFT by one decode step and avoiding a wasted forward pass on
  the final/EOS token.

---

## 4. Shared Runtime vs Adapter Responsibilities

| Responsibility | Shared runtime | Adapter / executor-specific |
|---|---|---|
| Model detection / capabilities | `ArchitectureRegistry` + `ExecutionPlanner` + `RuntimeCapabilities` | `ArchitectureAdapter.describe` + `ExecutorKind` |
| Tensor loading / quantization | `GgufReader`, `TensorStores`, `QuantizedWeight`, `ModelWeights` | tensor slice/name handling in executors (`expertQuantized`, `layerHeads`) |
| Tokenization | `EvoBpeTokenizer` (shared algorithm, model vocab/merges) | model-specific vocab/merges/special tokens from GGUF metadata |
| Prompt formatting | `ChatTemplates` + manager selection from metadata template | template family rendering (Llama-3/ChatML/plain) |
| Scheduling / session / cancellation / streaming | `EnrRuntime`, `SessionManager`, `ModelInstance`, `GenerationEngine` | none (all executors use shared lifecycle) |
| KV cache ownership | `KVCache` identity, session removal, backend close | layout inside `GpuTransformer`/`DeepSeekTransformer.State`/hybrid `State` |
| Backend execution | `ComputeBackend` CPU/CUDA, `CudaBackend`, shared quantized matvec/attention | fused CUDA path for standard layout; hybrid/Qwen4/DeepSeek executors |
| Metrics | `Metrics`, `TextResult`, API adapters | architecture-specific counters not required |

---

## 5. Tests Executed (actual results)

All commands executed with Java 25
(`JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64`). Exact final Maven test counts are in
`ENR_PERFORMANCE_VALIDATION_REPORT.md` (captured from the final run).

- **Tokenizer tests**: `mvn -pl enr-tokenizer -am test` — PASS (existing + new
  `BpeScalingTest`: reference-equivalence on 40 deterministic random strings, synthetic
  scaling test 4k/8k/32k bytes).
- **Direct prefill kernel numerical tests**: `PrefillKernelsTest` with the real
  `llama3.2:3b` GGUF — PASS:
  - batch Q4_K/Q6_K GEMV vs CPU quantized matmul max diff ≤ 5.4e-7,
  - embedding batch row exact (0.0 diff),
  - RoPE batch vs Java reference 7.5e-9,
  - KV append layout exact,
  - causal attention prefill vs CPU max diff 2.24e-8.
- **Batched prefill/lifecycle**: `GpuPrefillAndLifecycleTest` with real llama model — PASS:
  300-token (2 chunks) batched vs sequential max logit diff 9.5e-6, argmax match;
  `liveSessionCount()==0`, `sessionDeviceBytes()==0`, `allocatedVramBytes()` unchanged
  after warm/release and after 8 further sessions.
- **Fused correctness**: `GpuTransformerCorrectnessTest` with real llama model — PASS:
  prefill + 24 decode tokens argmax match, max logit diff ≤ 5.9e-5.
- **Unload/cancellation safety**: `GpuUnloadDuringInferenceTest` — PASS: post-unload
  generation `CANCELLED`, no error, reload inference generated tokens.
- **MiMo real model oracle**: `MiMoHybridOracleTest` (`-Denr.mimo.path=...`) — PASS:
  10/10 greedy tokens exact, runtime response `<think></think>Paris. 🇫🇷` exact, decode vs
  fresh-prefill max diff 3.0e-5. Real CPU prefill of 12 tokens was ~15.1 s (documents the
  remaining hybrid CPU bottleneck).
- **Architecture framework / DeepSeek synthetic**: `ArchitectureFrameworkTest`,
  `DeepSeekTransformerTest`, `DeepSeekRuntimeIntegrationTest`, MoE/MLA/GQA/DeltaNet tests —
  PASS in full suite.
- **Qwen4 real GGUF**: `Qwen4LoadTest` PASS (912 tensors, packed expert slices, 327 ms
  load+parse); `Qwen4DeltaLayerTest` PASS (real delta layer 0 with hyper-connections,
  Gated DeltaNet, quantized 256-expert top-8 MoE + shared expert: 781 ms, finite 8192
  output); `Qwen4ForwardTest` PASS (full real 40-layer trunk forward, 2 tokens: 29,726 ms
  CPU, finite logits vocab 248320). Real generation/runtime gated tests remained
  NOT_TESTED.
- **Template tests**: `ChatTemplatesTest` — PASS including new faithful Llama-3 preamble
  and system-hoist cases.
- **Observability**: `RuntimeObservabilityTest` (non-gated) — executed and PASS: streaming
  tokenization/prefill/decode/TTFT breakdown, metrics JSON keys and load duration verified
  on `tiny-evo` CPU runtime.
- **Final-build unload/reload memory lifecycle**: four load→warm→unload cycles on the
  rebuilt live server (PID 1234132): load 2.5–2.9 s, warm request `ENR_NATIVE` (4 tokens),
  unload 0.32–0.36 s; GPU process allocation 2,270 MiB returned exactly to the 12,556 MiB
  external baseline every cycle; JVM used heap 2,419–2,497 MB loaded → 409–472 MB after
  unload; post-unload RSS 2,418–3,416 MB reflects retained G1 committed heap, with no
  growth trend. Raw: `M_memory_lifecycle_final` / `M_memory_lifecycle_extra_cycles`.
- **Final-build gated real-model re-run** (`-Denr.model.path=...sha256-dde...`):
  `PrefillKernelsTest`, `GpuTransformerCorrectnessTest`, `GpuPrefillAndLifecycleTest`,
  `GpuUnloadDuringInferenceTest` — all PASS (kernel checks; 24/24 greedy tokens max diff
  4.96e-5; 300-token diff 9.54e-6; unload VRAM 12,556→12,556 MiB, reload 16 tokens).
- **Live API smoke on rebuilt server**: ENR health healthy, native load `fused_cuda`,
  streaming/non-streaming chat response contained new timing fields
  (`prompt_eval_duration`/`eval_duration`/`tokenization_duration`/`ttft_duration`);
  content tokenization matched Ollama (ENR/Ollama prompt token difference constant across
  message lengths); ENR uses the metadata GGUF template (+10 prompt tokens vs Ollama's
  built-in template due to Today Date line). The final server was rebuilt/restarted
  (PID 1234132); four native load/warm/unload cycles succeeded; service left healthy with
  the primary model unloaded.
- **Full Maven reactor**: `JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn test
  -Dmaven.repo.local=/home/petr/.m2/repository` — **BUILD SUCCESS** (Java 25): 419 tests
  run, 372 passed, 47 skipped (gated real-model tests), 0 failures, 0 errors across
  `enr-model-loader` (24), `enr-tokenizer` (14), `enr-compute-cpu` (18),
  `enr-compute-cuda` (15), `enr-inference` (38, 8 skipped), `enr-runtime` (9), and
  `enr-tests` (301, 39 skipped). An earlier run exposed the `ModelManagementService`
  race described above; after the fix `ModelManagementServiceTest` passed 3 consecutive
  repeats and the full reactor passed.

### Tests not run / blocked

- `Qwen4GenerationTest` / `Qwen4RuntimeTest` real-file gated tests — **NOT_TESTED** in
  this task (loading, one real delta layer and full 40-layer forward were verified above;
  end-to-end generation was not executed).
- Real DeepSeek split MLA/MoE model — **BLOCKED** (no split-layout local GGUF; legacy
  `attn_kv_b` artifact explicitly rejected).
- `MiMoCudaPathTest` — **NOT_TESTED** in this run (gated CUDA-vs-CPU logits check; GPU
  memory was occupied by an unrelated external Ollama worker during final verification);
  the CPU oracle test above passed.
- `MiMoMultiPromptOracleTest` requires `-Denr.mimo.cases` fixture; not executed.

---

## 6. Actual Performance Validation

See `ENR_PERFORMANCE_VALIDATION_REPORT.md` for the complete v2 benchmark comparison
(Ollama vs remediated ENR on the identical `llama3.2:3b` SHA-256 artifact), including
loading, TTFT, 1K/4K/8K prompt processing, 32/128/512/1024 generation, GPU telemetry,
memory lifecycle, concurrency 1/2/4/8, quality and stability. This report deliberately
does not duplicate or alter those raw measurements.

---

## 7. Remaining Limitations and Risks

1. **Prefill throughput vs Ollama** — batch prefill is dramatically improved from the
   original token-by-token path but uses FP32 CUDA-core dot-product tiling, not tensor-core
   quantized MMA; it remains below Ollama's flash-attention/llama.cpp prompt throughput on
   this hardware. Do not claim the ≥90% prompt-processing target is met.
2. **Decode throughput vs Ollama** — vectorised warp GEMV/fusion substantially improves
   decode but remains below the 90% target (see validation report). Further gains require
   kernel fusion/persistence or tensor-core/optimised MMA kernels and reduced launch
   overhead.
3. **Concurrency** — `gpuLock` makes concurrent requests safe but serializes GPU work per
   model; no true parallel GPU execution claim. Concurrency scaling remains limited.
4. **MIMO/qwen35 GPU path** — Gated DeltaNet/conv/RoPE/gating remain CPU Java; existing
   hybrid CUDA kernels are not wired into `HybridTransformer`. Correctness is preserved
   (oracle-verified), but MIMO CUDA performance is not yet competitive.
5. **DeepSeek** — MLA absorption remains CPU (dense/shared projections and routed MoE use
   backend); legacy combined `attn_kv_b` remains explicitly unsupported; real split-layout
   model validation is blocked by local artifact availability.
6. **Qwen4** — real load, one delta layer and full 40-layer forward were verified on the
   real GGUF; end-to-end generation/runtime gated tests were NOT_TESTED. QSA indexer beyond
   top-k 2048 remains explicit unsupported; MTP optional head not executed; HC/PLE/DeltaNet
   loops are still portable Java; host/device transfer overhead remains for per-token small
   ops.
7. **Llama 3.1 8B optional model** — untied embeddings keep it on the per-op CUDA path,
   which is far slower than fused execution; not remediated in this task.
8. **CUDA context poisoning from arbitrary graph/OOM** — lifecycle guard prevents the known
   stale-pointer/use-after-close case, but CUDA illegal-address state is inherently sticky;
   future work should classify CUDA error codes and provide per-model context recovery
   without whole-process restart.
9. **Stability and benchmark scope** — the 30-minute stability run completed: 1,805.95 s,
   1,105 requests, 0 errors, 282,880 tokens, no CUDA OOM, unload/reload recovery OK; 104
   telemetry samples were affected by an unrelated external Ollama worker and are separated
   in raw evidence (`ENR_PERFORMANCE_VALIDATION_REPORT.md`). 16K/32K prompt re-measurement
   was not in the Phase K required repeat list (1K/4K/8K) and remains outside this run.
10. **No Git mutations** were performed; all changes remain in the working tree alongside
    pre-existing uncommitted user modifications.
