# ENR Comprehensive Reference Audit Report

**Repository:** `/home/petr/git/enr-221126` (branch `master`, baseline HEAD `c7904bc0e4c18c5a515b6eef7a373021c34173c4`)  
**Reference implementation:** `/home/petr/git/llama.cpp`, commit `eb25b7263e1604b4382295563f5a924002d6f87c`  
**Audit date:** 19 December 2026  
**Runtime under test:** Java 25 (`/usr/lib/jvm/java-25-openjdk-amd64`), RTX 5070 Ti (sm_120), driver 595.112.07  
**Primary real model:** `/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf` (SHA-256 `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`)  
**Final status:** PASS — COMPREHENSIVE AUDIT AND REMEDIATION VERIFIED

## 1. Executive Summary

A reference-based audit of ENR was performed across GGUF/model loading, quantization/dequantization, CUDA execution/lifecycle, attention/transformers, session scheduling/concurrency, HTTP/API error handling and the architecture-adapter framework. The audit compared the actual implementation with the pinned llama.cpp reference source and verified behavior with unit, integration, real-CUDA and real-model tests.

The audit confirmed **11 actionable defects** (4 high severity, 6 medium severity, 1 low severity) and fixed all of them in the existing architecture and components without introducing a second engine, runtime, manager or configuration system. The confirmed defects were:

1. **High** — `GgufReader` accepted malformed GGUF files whose tensor payloads exceeded the file, whose dimensions were non-positive or overflowed, whose quantized rows violated block-size divisibility, whose alignment was invalid, or whose metadata/tensor names were duplicated. `GgufInspector` had similar header-validation gaps.
2. **High** — F32 tied-embedding output projection in `Transformer` treated the canonical `[vocab][dModel]` `token_embd` matrix as `[dModel][vocab]` without transposing it, producing incorrect logits for tied F32 models.
3. **High** — Native streaming fallback in `EnrManager.chatStream` only tracked non-empty `content` chunks. A `reasoning_content`/`thinking` chunk could be streamed and a subsequent failure could still switch the same request to Ollama, violating the no-fallback-after-streaming invariant.
4. **High** — Concurrent requests sharing one `InferenceSession` could execute generation simultaneously against the same mutable KV cache and `contextTokens` list. Shared-session generation is now serialized per session.
5. **Medium** — Session cancellation was sticky, request timeout cancelled the whole session instead of the request, and `cancelStream(sessionId)` could poison subsequent session requests. Timeouts are now request-scoped and session cancellation applies only to active requests.
6. **Medium** — `SessionManager.create` used a non-atomic check-then-increment limit check, allowing concurrent session creation to exceed `maxConcurrentSessions`. Enforcement is now atomic.
7. **Medium** — `GenerationEngine` returned `EOS_REACHED` for an explicit `stop_token_ids` match instead of the defined `STOP_TOKEN` reason.
8. **Medium** — `Architecture.validate` did not reject negative/indivisible `num_kv_heads`, `GgufReader` read core architecture integers with silent narrowing casts, and the `qwen3_5` family was recognized by the adapter registry but rejected by the GGUF family prefix table.
9. **Medium** — `/enr/v1/chat/stream` opened a 200 SSE response before validating request JSON/model availability and swallowed pre-stream errors; `/enr/v1/chat` also returned 400 rather than 404 for an unloaded model.
10. **Medium** — `HybridTransformer` and `Qwen4Transformer` did not honor tied embeddings (`output.weight` absent / `embedding_tied=true`) even though `GgufReader` marks such models tied; both now project through transposed `token_embd`.
11. **Low** — Public `GgufQuant.dequantize` entry points did not validate negative/non-block-multiple element counts or truncated raw payloads.

The quantization math was verified against the reference `ggml-quants.c` formulas (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`) and found faithful. The tokenizer produced token-for-token identical output to `llama-tokenize` on all tested normal text samples. The previously remediated CUDA context-binding/lifecycle behavior remains valid and passed fresh-process, concurrency, load/unload and real-GPU tests.

## 2. Scope, Method and Provenance

### 2.1 Reference provenance
- `/home/petr/git/llama.cpp` verified at commit `eb25b7263e1604b4382295563f5a924002d6f87c` (`grammar : parse \- in char classes as literal hyphen (#27591)`).
- Primary reference files inspected:
  - `ggml/src/gguf.cpp` — GGUF header/count validation, duplicate key/tensor checks, dimension/overflow validation, block-size divisibility, alignment power-of-two validation, tensor offset/data-size rules.
  - `ggml/src/ggml-common.h` — block struct sizes and layouts (`block_q4_0`, `block_q4_1`, `block_q5_0`, `block_q5_1`, `block_q8_0`, `block_q2_K`, `block_q3_K`, `block_q4_K`, `block_q5_K`, `block_q6_K`).
  - `ggml/src/ggml-quants.c` — `dequantize_row_q4_0`, `_q4_1`, `_q5_0`, `_q5_1`, `_q8_0`, `_q2_K`, `_q3_K`, `_q4_K`, `_q5_K`, `_q6_K`, `get_scale_min_k4`.
  - `ggml/src/ggml-cuda/ggml-cuda.cu` and `ggml/src/ggml-cuda/common.cuh` — per-entry device/context binding (`ggml_cuda_set_device`/`cudaSetDevice`), graph compute/synchronization and stream/allocator ownership patterns.
  - `build/bin/llama-tokenize` — tokenizer comparison tool on the real Llama 3.2 GGUF.
- **llama2.c:** not present under `/home/petr/git` or elsewhere under `/home/petr` in available locations (`/home/petr/git` contains only `llama.cpp` among matching checkouts). Therefore no direct llama2.c comparison was performed; this is disclosed as an audit limitation.

### 2.2 ENR components inspected
- Loader/format: `enr-model-loader/.../GgufReader.java`, `GgufInspector.java`, `Architecture.java`, `TensorStores.java`, `TensorEntry.java`, `EvoModelReader.java`, `ModelSources.java`.
- Core/quantization: `GgufQuant.java`, `QuantizedWeight.java`, `FloatTensor.java`, `TensorMath.java`.
- Inference: `Transformer.java`, `HybridTransformer.java`, `Qwen4Transformer.java`, `DeepSeekTransformer.java`, `GpuTransformer.java`, `GenerationEngine.java`, `Sampler.java`, `InferenceSession.java`, `KVCache.java`, architecture adapters/descriptor/planner/registry.
- Runtime/manager: `EnrRuntime.java`, `ModelManager.java`, `ModelInstance.java`, `SessionManager.java`, `EnrManager.java`, `ChatTemplates.java`, `NativeReadiness.java`, `ReasoningContent.java`.
- Compute/CUDA: `CudaBackend.java`, `CudaDriver.java`, `CpuBackend.java`, kernel wrapper interfaces.
- Tokenizer/server/API: `EvoBpeTokenizer.java`, `ApiHandlers.java`, `FamilyApiHandlers.java`, `OllamaApiHandlers.java`, `OpenAiApiHandlers.java`, `EnrServer.java`, `HttpSupport.java`.
- Tests and fixtures: full Maven reactor, new regression tests, gated real-model/CUDA tests, heavy lifecycle/concurrency tests and a 30.5-minute real-model stability run.

### 2.3 Engineering audit record
This is a source/reference engineering audit with execution evidence recorded in `/tmp/opencode/enr_comprehensive_*`. No separate `evo-audit` CLI run or `/home/petr/.evo/audit/` persistence record was created during this pass; no audit baseline was modified or promoted.

## 3. Confirmed Findings and Remediation Status

| ID | Severity | Area | Finding | Status | Proof |
|---|---|---|---|---|---|
| F1 | High | GGUF loading | Missing validation of payload bounds, dimensions/overflow, quantized row divisibility, alignment and duplicate keys/tensor names | Fixed | `GgufReaderValidationTest` 13/13; real Llama load |
| F2 | High | Transformer | F32 tied-embedding output used wrong layout (`[dModel][vocab]` without transpose) | Fixed | `TransformerTiedEmbeddingTest` 1/1 |
| F3 | High | Manager streaming | Fallback could start after reasoning/thinking chunk because only non-empty content was tracked | Fixed | `StreamingFallbackGuardTest` 1/1 |
| F4 | High | Session concurrency | Concurrent generations sharing a session raced mutable KV cache/context tokens | Fixed | `InferenceSessionConcurrencyTest` 4/4 |
| F5 | Medium | Cancellation | Sticky session cancellation; timeout cancelled entire session; session cancel poisoned later requests | Fixed | `InferenceSessionConcurrencyTest` 4/4; `CriticalRemediationRealGpuTest` 5/5 |
| F6 | Medium | Scheduling | Non-atomic max-concurrent-session check could exceed limit under race | Fixed | `InferenceSessionConcurrencyTest` 4/4 |
| F7 | Medium | Generation | Explicit `stop_token_ids` reported `EOS_REACHED` instead of `STOP_TOKEN` | Fixed | `GenerationStopTokenTest` 1/1 |
| F8 | Medium | Metadata/adapters | Invalid/indivisible KV head counts accepted; core int metadata narrowing; `qwen3_5` prefix mismatch | Fixed | `GgufReaderValidationTest` 13/13; adapter tests |
| F9 | Medium | Family API | Streaming preflight errors opened 200 SSE and were swallowed; blocking missing model returned 400 | Fixed | `FamilyApiIntegrationTest` 7/7 |
| F10 | Medium | Architecture executors | Hybrid/Qwen4 executors ignored tied embeddings | Fixed | Source review; full reactor |
| F11 | Low | Quantization API | Public dequantize accepted truncated/non-block-multiple input | Fixed | `GgufQuantInputValidationTest` 3/3 |

### F1 — GGUF structural validation gaps (High, fixed)
- **Reference behavior:** `ggml/src/gguf.cpp` rejects empty/duplicate metadata keys and tensor names, validates `n_dims`, non-negative/representable tensor dimensions and element-product overflow, validates every tensor type's block-size divisibility (`ne[0] % blck_size`), validates `general.alignment` is a non-zero power of two, and checks the data section size/offsets against the file.
- **ENR behavior before fix:** `GgufReader.read` only checked magic/version and a coarse offset check (`dataOffset < fileSize`); it did not reject non-positive dims, element-product overflow, quantized rows not divisible by block size, invalid alignment, duplicate names/keys, unaligned offsets, or payloads extending past EOF. `GgufInspector` similarly accepted invalid dims/overflow/duplicates.
- **Impact:** crafted or corrupt GGUF files could pass import/read and later cause integer wraparound, out-of-bounds reads, mis-sized buffer allocation or ambiguous tensor selection.
- **Fix:** `enr-model-loader/src/main/java/ai/enr/loader/gguf/GgufReader.java` now validates header count ranges, empty/duplicate metadata keys, empty/duplicate tensor names, `nDims` range, positive dimensions, checked element-product overflow, element-count byte-size overflow, supported GGML types, quantized row block divisibility (`dims[0] % blockSize == 0`, excluding F16/BF16), alignment power-of-two, aligned tensor offsets, checked offset addition, and payload `dataOffset + compressedSize <= fileSize`; `inspect()` performs the same structural metadata/name/dimension checks. `Architecture` metadata integers use a range-checked `kvInt` for core fields. `GgufInspector` was hardened consistently for import-time validation.
- **Evidence:** `enr-model-loader/src/test/java/ai/enr/loader/gguf/GgufReaderValidationTest.java` covers 13 cases (valid load, `qwen3_5`, truncated payload, non-positive dimension, overflow product, quantized row divisibility, invalid/zero alignment, unaligned offset, duplicate tensor, duplicate metadata key, invalid kv heads, direct architecture validation). Existing `RealModelLoadTest`, `GgufQuantizedModelTest`, `GgufRowMappingPolicyTest` passed; real Llama model load with new checks succeeded (255 tensors, tied=true).

### F2 — F32 tied-embedding output projection layout (High, fixed)
- **Reference/layout evidence:** ENR canonical `token_embd.weight` is flat row-major `[vocab][dModel]` (see `GgufReader` layout conventions and embedding lookup `id * dModel`). The output projection computes `x @ W` where `W` must be `[dModel][vocab]`. Interpreting the same flat array as `[dModel][vocab]` without transposing computes `sum_j x[j] * emb[(j * vocab) + v]` instead of `sum_j x[j] * emb[v * dModel + j]`.
- **ENR behavior before fix:** `Transformer.run` constructed `FloatTensor.of(emb.data(), dModel, vocabSize)` for the F32 tied path.
- **Impact:** any F32 tied-embedding model produced wrong output logits; quantized tied Llama path used `matmulQuantized` and was unaffected, which is why existing Llama fixtures did not expose it.
- **Fix:** `Transformer.run` reshapes `token_embd` as `[vocabSize][dModel]` and applies `TensorMath.transpose` to obtain `[dModel][vocab]` before `backend.matmul`. `HybridTransformer.outputLogits` and `Qwen4Transformer.outputHead` were likewise updated to honor `embeddingTied`/missing `output.weight` (quantized or F32).
- **Evidence:** `TransformerTiedEmbeddingTest` loads the real F32 `tiny-evo.gguf` fixture with `output.weight` removed and compares tied logits against an explicit hidden-state × transposed-embedding computation; passes within `1e-5f`.

### F3 — Streaming fallback after reasoning output (High, fixed)
- **ENR behavior before fix:** `EnrManager.chatStream` used `emittedContent` set only when `chunk.getString("content","")` was non-empty. A reasoning chunk (`reasoning_content`/`thinking`, `content=""`) did not set the guard, so a failure after that chunk could enter `streamProvider(...)` and append Ollama output to an already-started native stream.
- **Impact:** violated the explicit requirement that provider fallback must never occur after streaming begins and could duplicate/mix backends in one response.
- **Fix:** the guard is now `emittedOutput`, marked before the first chunk is passed to `onChunk` regardless of payload shape; any emitted chunk blocks fallback for both exception and failed-result paths.
- **Evidence:** `StreamingFallbackGuardTest` constructs a deterministic tiny EVO model that emits `<think>a</think>`, aborts the consumer on the reasoning chunk, and asserts the configured mock Ollama server receives zero chat calls while the final stream chunk reports the native error. Passed.

### F4 — Shared-session concurrent generation (High, fixed)
- **ENR behavior before fix:** `EnrRuntime.infer`/`inferStream` accept an explicit `sessionId`; two requests using the same session could execute `GenerationEngine.generate` concurrently against the same `KVCache` and mutable `ArrayList<Integer> contextTokens`, causing KV/context corruption or list races.
- **Fix:** `InferenceSession` now provides a dedicated `generationLock()` and generation counter; `GenerationEngine.generate` serializes the whole stateful generation (including callbacks) per session via `synchronized (session.generationLock())`. Independent sessions remain fully concurrent, so multi-session throughput is unchanged.
- **Evidence:** `InferenceSessionConcurrencyTest.concurrentRequestsSharingSessionAreSerialized` runs two virtual-thread requests with the same session and sleeping listeners; max concurrent token callbacks is exactly 1, both requests succeed, no errors/cancellation, session count remains 1. Full reactor and real-GPU concurrency suites also passed.

### F5 — Cancellation/timeout semantics (Medium, fixed)
- **ENR behavior before fix:** `armTimeout` called `session.cancel()`, making `cancelled` sticky; a timeout or session cancel left the session permanently cancelled for later requests. A timeout on one shared-session request could cancel unrelated requests using that session. `cancelStream(sessionId)` also returned true for an idle existing session and set its sticky flag.
- **Fix:** `EnrRuntime.infer` now creates a request-scoped `CancellationToken`; `armTimeout` cancels only that token for both blocking and streaming requests. `GenerationEngine` wraps generation with `InferenceSession.beginGeneration()/endGeneration()`, clearing session-level cancellation when the generation ends. `cancelStream(sessionId)` cancels active request tokens matching the session and only calls `session.cancel()` when a generation is active (`isGenerating()`), avoiding poisoning idle sessions. Request-id cancellation remains request-scoped. `GenerationEngine` also checks cancellation before prefill, before token emission, and after the final token.
- **Evidence:** `InferenceSessionConcurrencyTest` proves a 1-second timeout returns `CANCELLED` and the next request on the same session succeeds; cancel-by-session aborts the active request and the next request succeeds; `CriticalRemediationRealGpuTest` 5/5 still passes request-id cancellation, prefill cancellation, truthful completion, 20-race cancel/completion and real GPU reload tests.

### F6 — Session-limit race (Medium, fixed)
- **ENR behavior before fix:** `SessionManager.create` checked `liveSessions.get() >= max` and incremented separately, so parallel creates could all observe a free slot.
- **Fix:** reservation uses an `AtomicInteger` compare-and-set loop; creation failure releases the reservation. `remove` remains the matching release path.
- **Evidence:** `InferenceSessionConcurrencyTest.sessionLimitIsEnforcedUnderConcurrentCreation` submits 16 concurrent create attempts with `maxConcurrentSessions=2`; exactly 2 succeed and `liveCount()==2`.

### F7 — Explicit stop-token termination reason (Medium, fixed)
- **ENR behavior before fix:** `GenerationEngine` returned `TerminationReason.EOS_REACHED` when either EOS or a request `stopTokenIds` match occurred; `STOP_TOKEN` was never returned.
- **Fix:** EOS and request stop-token matches now return their distinct reasons (`EOS_REACHED`, `STOP_TOKEN`); wire `finish_reason` remains `stop` for both, preserving public API behavior.
- **Evidence:** `GenerationStopTokenTest` (1/1) samples the fixture's deterministic first token, then stops on it and asserts `STOP_TOKEN` with one generated token.

### F8 — Metadata/head-count and `qwen3_5` consistency (Medium, fixed)
- **ENR behavior before fix:** `Architecture.validate` checked `d_model % num_heads` but not KV-head validity; `GgufReader.parseArchitecture` narrowed long metadata via `(int)` casts; `metadataPrefix` accepted `qwen35`/`qwen3next` but not `qwen3_5`, although `Qwen35Adapter` recognizes `qwen3_5` and `AdapterIsolationTest` already required that recognition.
- **Fix:** `Architecture.validate` rejects negative KV heads and KV heads that are non-positive, greater than `num_heads`, or not divisors of `num_heads`; `GgufReader` uses a range-checked `kvInt` for core architecture fields and adds `qwen3_5` to the metadata prefix/supported-family tables.
- **Evidence:** `GgufReaderValidationTest` covers indivisible/negative KV heads and `qwen3_5` metadata loading; `ArchitectureFrameworkTest`/`AdapterIsolationTest` passed.

### F9 — Family API preflight error handling (Medium, fixed)
- **ENR behavior before fix:** `FamilyApiHandlers.familyChatStream` sent HTTP 200 SSE headers before calling `runtime.inferStream`; missing model/unloaded session errors were swallowed by the client-disconnect catch. `familyChat` returned `VALIDATION_FAILED` 400 for an unloaded model.
- **Fix:** stream handler parses JSON and validates model availability before sending headers, returning TEIP 400 `VALIDATION_FAILED` for malformed JSON and 404 `NOT_FOUND` for an unloaded/missing model; blocking family chat now also returns 404 `NOT_FOUND` for an unloaded model.
- **Evidence:** `FamilyApiIntegrationTest` (7/7) includes streaming missing-model 404, malformed JSON 400, and blocking missing-model 404 assertions; existing family success/stream/context tests pass.

### F10 — Tied embeddings in hybrid/Qwen4 executors (Medium, fixed)
- **ENR behavior before fix:** `GgufReader` marks models without `output.weight` as `embeddingTied(true)`. `Transformer` and `DeepSeekTransformer` handled tied output; `HybridTransformer` and `Qwen4Transformer` always requested `output.weight` and failed on tied models.
- **Fix:** both executors now check `config().embeddingTied()` or `!hasTensor("output.weight")` and compute logits through `token_embd` (quantized `matmulQuantized` path or F32 transposed/row-dot path).
- **Verification status:** code audited and compiled; no real tied hybrid/Qwen4 model artifact is present for end-to-end validation. Standard tied F32 path is covered by `TransformerTiedEmbeddingTest`; synthetic/full reactor tests cover executor wiring without tied weights.

### F11 — Quantization input validation (Low, fixed)
- **ENR behavior before fix:** `GgufQuant.dequantize` validated only `elementCount > Integer.MAX_VALUE - 8`; negative counts or counts not divisible by the block size could silently truncate or index out of bounds, and truncated raw arrays produced raw AIOOBE.
- **Fix:** `GgufQuant.dequantize` now rejects negative counts, unsupported types, non-block-multiple counts for block formats, and raw arrays shorter than `rowSizeBytes` (`elementCount=0` returns empty). Formulas themselves were unchanged.
- **Evidence:** `GgufQuantInputValidationTest` 3/3 and existing `GgufQuantTest`, `GgufQuantizedModelTest` pass.

## 4. Reference-Conforming Areas Verified (No Defect Confirmed)

| Area | Evidence | Result |
|---|---|---|
| Quantization/dequantization formulas | Compared all supported row decoders and K-quant scale/min packing with `llama.cpp/ggml/src/ggml-quants.c` (`get_scale_min_k4` at line 880; `dequantize_row_q2_K` 961, `_q3_K` 1305, `_q4_K` 1529, `_q5_K` 1731, `_q6_K` 1939, simple quants 459–566) and `ggml-common.h` block layouts | **PASS** — formulas faithful; block sizes match; tests `GgufQuantTest`, `GgufQuantizedModelTest`, `GgufQuantInputValidationTest` pass |
| Byte-level BPE/tokenizer | Compared `EvoBpeTokenizer` IDs against `llama-tokenize --ids --no-parse-special` on 12 samples (ASCII, contractions, Unicode, whitespace, newlines, digits, punctuation, token-like text) | **PASS** — 11/11 normal samples token-for-token identical; special-token sample differs only because ENR intentionally recognizes control tokens and `--no-parse-special` disables that in llama-tokenize. Scan of real Llama vocab found 0 heuristic-only special tokens |
| CUDA context/device lifecycle | Compared per-entry device binding with `ggml_cuda_set_device`/`cudaSetDevice` in reference `ggml-cuda.cu:119-140`; prior remediation uses explicit `cuCtxSetCurrent` per call, no virtual-thread ThreadLocal cache, eager model readiness, checked launches/sync, shared-context-preserving close | **PASS** — `CudaContextLifecycleTest` 2/2; `CriticalRemediationRealGpuTest` 5/5; `CriticalRemediationHeavyGpuTest` 4/4 (20/20 fresh, 30/30 concurrent-first, 400/400 sustained, 100/100 load cycles, 0 MiB drift); final 30.5-min stability 3460/3460 requests, 0 failures, reload OK |
| Architecture adapter isolation/capabilities | `ArchitectureFrameworkTest`, `AdapterIsolationTest`, `DeepSeekTransformerTest`, synthetic DeepSeek runtime tests | **PASS** — unknown families fail explicitly; adapters isolated; capability diagnostics tested; no silent cross-architecture fallback |
| Sampling semantics | `SamplerSemanticsTest` (4/4) pins optimized sampler to reference algorithm; `RemediationUnitTest` (7/7) verifies raw API parsing/validation and sampler parameters | **PASS** — no change in this pass |
| Native/API independence | `NativeIndependenceAcceptanceTest`, `TwoModeRoutingTest` (27/27), `StreamingFallbackGuardTest` | **PASS** — explicit ENR_NATIVE never calls Ollama; fallback opt-in only; no fallback after stream start |
| KV cache/attention CPU reference | `TransformerOracleTest` (5/5), `GqaTest` (2/2), `KVCacheTest` (8/8), `QuantizedInferenceTest` (8/8), `GpuConcurrentTest`, real GPU acceptance | **PASS** for tested paths |

## 5. Residual Risks and Unverified Items

- **llama2.c reference unavailable** — direct comparison against llama2.c was not possible; all reference validation used pinned llama.cpp source and tools.
- **Model artifacts unavailable:** real MiMo/Qwen35, Qwen4 and DeepSeek GGUFs are not present in the environment. Their adapters/synthetic tests pass, but real-model inference, performance and tied-embedding real-model paths are not verified here.
- **Slow CPU-reference full-model tests** (`GpuTransformerCorrectnessTest`, `GpuLongContextTest`, `CudaQuantizedLogitsTest`) are gated and were not part of the default reactor or curated real-GPU command; they remain explicitly **NOT VERIFIED** in this pass (separate CPU/CUDA kernel, numerical and oracle tests passed).
- **CUDA stream architecture:** ENR still launches on the default stream and uses `cuCtxSynchronize` for completion, with a per-model `GpuTransformer.gpuLock`. This was intentionally preserved rather than rewritten because the existing lifecycle/concurrency baseline passed stress/reload/stability; it remains a performance/concurrency design limitation relative to llama.cpp's per-backend streams/events.
- **KV cache precision:** KV cache remains F32 in this pass; quantized KV cache is not implemented (documented baseline behavior).
- **Multi-token stop strings:** native chat still honors only single-token stop strings converted to stop token IDs; multi-token strings are ignored as documented in `ENR-API-COMPATIBILITY.md` / prior reports.
- **Shared-session scheduling:** requests sharing an explicit session are serialized for correctness; queued blocking requests during a session-level cancel may observe cancellation on the active generation only (request-scoped cancellation tokens remain independent).
- **Persistence/audit store:** no `evo-audit` persistence record was written for this engineering audit; evidence is in the repository reports and `/tmp/opencode/enr_comprehensive*` logs.
