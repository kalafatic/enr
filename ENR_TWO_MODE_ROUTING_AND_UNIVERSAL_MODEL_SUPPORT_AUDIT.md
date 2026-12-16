# ENR — Two Operating Modes, Model Routing and Universal Model Support Audit

**Date:** 2026-12-15 · **Repository:** `/home/petr/git/enr-221126` · **Java 25** · **Host:** 121 GiB RAM, RTX 5070 Ti 16 GB, local Ollama 0.40.x at `127.0.0.1:11434` (34 models)

This audit covers ENR's two operating modes — **Ollama interoperability** and **ENR native inference** — together with deterministic model identity, routing observability, production runtime integration, deployment verification and the architecture coverage matrix. Statuses use PASS / PARTIAL / FAIL / BLOCKED / NOT TESTED / NOT APPLICABLE and distinguish implemented, compiled, unit-tested, integrated, live-verified and reference-validated evidence.

---

## Implementation summary

### Routing policy implemented

Authoritative resolution order in `EnrManager.computeRoute` (`resolveRouting` / `previewRouting`):

1. **Explicit provider prefix** (`provider:model` or `provider/model`, including `ollama:`): honored as an explicit selection. Disabled provider or missing model name → explicit 4xx error.
2. **Priority 1a — explicitly loaded in the ENR native runtime**: `runtime.models().get(name)` → `ENR_NATIVE` ("model is loaded in the ENR native runtime"). This preserves explicit native `startModel` use (e.g. Ollama-discovered artifacts the user deliberately loaded into ENR) and keeps `ModelIdentityTest` semantics.
3. **Priority 1b — exact ENR native registration**: a `ModelStore` entry whose source is not `ollama*` and whose artifact is present → inspect architecture + `ExecutionPlanner` readiness (`NativeReadiness`). Executable → `ENR_NATIVE`; not executable → explicit `ModelRouteException` status **422** with `backend=ENR_NATIVE`, `missing_capabilities` and `NATIVE_CAPABILITY_ERROR`, **never** an Ollama fallback.
4. **Digest alias resolution**: if the requested name matches an Ollama registration whose artifact digest equals an ENR native registration's artifact digest (same artifact under another alias), the ENR native registration is canonical and selected (`ENR_NATIVE`). Names are never alone used to declare two models identical.
5. **Priority 2 — Ollama registration**: matched against the implicit Ollama endpoint catalog (`/api/tags` + Ollama-discovered store entries) and any explicitly configured `ollama`-type providers. Matching rank: exact name (0), request without tag vs Ollama `name:latest` (1), request `name:latest` vs Ollama bare name (2). Multiple distinct providers tied → explicit ambiguity error. Selected → `OLLAMA_PROXY`; the request is forwarded to Ollama's native `/api/chat` with generation parameters preserved.
6. Stale ENR registration (native manifest present, artifact missing): if Ollama also owns the name → explicit `OLLAMA_PROXY` with `enr_registered=true`, `enr_artifact_present=false`, reason stating the missing ENR artifact and `fallback=stale-enr-artifact-forwarded-to-ollama` (not silent); if no Ollama registration → explicit 404 `UNAVAILABLE` error.
7. **Priority 3 — other configured providers**: exactly one enabled non-Ollama provider exposing the name → `OTHER_PROVIDER`; several → explicit ambiguity error (`AMBIGUOUS_MODEL`, 409); none → Priority 4.
8. **Priority 4 — unavailable**: `UNAVAILABLE` 404 with explicit message and diagnostic decision.

Runtime failure handling: `chatLocal` catches native load/inference exceptions and returns an explicit error object with `backend=ENR_NATIVE`, `error_status` (422 for `NativeCapabilityException`/`ModelRouteException`, 500 otherwise) and the routing decision. No catch path ever re-routes a native failure to Ollama.

### Structured routing observability

`RoutingDecision` (new `ai.enr.manager.router` record) records: requested model, canonical model, backend (`ENR_NATIVE|OLLAMA_PROXY|OTHER_PROVIDER|UNAVAILABLE`), reason, ENR registration/id/source/artifact-present, Ollama registration/model, provider, architecture, native executable flag, missing capabilities, error and fallback decision. It is:

- attached to every `/api/v1/chat` response (top-level `backend`, `requested_model`, `canonical_model`, `routing_reason`, `enr_registered`, `ollama_registered`, and full `routing` object);
- included in streaming chunks (intermediate chunks carry `backend`/`canonical_model`/`routing_reason`; terminal chunk carries the full routing object);
- copied by the Ollama-compatible surfaces (`/api/chat`, `/api/generate` add top-level `backend`/`routing_reason`/`routing`; streaming NDJSON lines carry `backend`, `routing_reason`, `error`);
- copied by the OpenAI-compatible surfaces (`/v1/chat/completions`, `/v1/completions` add `backend` body field and `X-ENR-Backend` header; streaming chunks include `backend`/`error`);
- logged under logger `routing` (`requested=… canonical=… backend=… reason=… provider=… architecture=… native_executable=…`);
- retained in a bounded history (200) exposed by `GET /api/v1/diagnostics` (`routing`, `routing_counts`) and `GET /api/v1/routing`.

### Model identity, listing and UI

- Registration source classification: ENR native = manifest source not starting with `ollama` (`import`, `catalog:*` download, `local-scan`); Ollama = `ollama-registry`, `ollama-local`, or live Ollama catalog entry. Artifact presence checked separately.
- `listModels()` entries now add `registration` (`both`/`enr-native`/`ollama`), `enr_registered`, `enr_id`, `ollama_registered`, `ollama_model`, `duplicate_in_ollama`, `native_priority`, `native_ready`, `native_capable`, `native_executable`, `native_missing`, `native_readiness_reason`, `architecture`, `quantization`, `local_available`, `ollama_available`, `selected_backend`, `routing_reason`, `routing_error`, `canonical_model`, while keeping all existing fields.
- Live Ollama-only catalog entries (endpoint-explicitly-configured case) are synthesized into `/api/v1/catalog/models`, `/api/tags`, and `/v1/models`. Locally discovered Ollama artifacts are already in the shared store. `/v1/models` uses `EnrManager.routableModelNames()` (ENR native + Ollama names + provider-prefixed models, sorted/deduplicated). `/api/tags` stays isolated to the store when the Ollama endpoint is not explicitly configured (preserves the existing pull-isolation test while keeping explicit-endpoint discovery).
- `modelDetails(id)` resolves Ollama-only models (details + `/api/show` proxied to Ollama).
- Web UI `app.js`: models table now has columns Name, Status, Registration (with "both — ENR native priority"), Source, Arch/Quant, Routing (selected backend + reason tooltip), Native ready (reason tooltip), Size, Verified, Actions. For Ollama-only models Start is replaced by "via Ollama"; "To Ollama" is shown only for ENR-native models. The Test model dialog displays the actual `backend` and `routing_reason` returned by the request, falling back to the catalog `selected_backend`. The dialog uses the same `POST /api/v1/chat` path as normal chat (streaming via `API_BASE`).

### Shared architecture/capability corrections and live regression found & fixed

- `RuntimeCapabilities.current()` now truthfully declares `HYPER_CONNECTION`, `PER_LAYER_EMBEDDINGS`, `ATTENTION_INDEXER` executable (Qwen4 primary executor is wired); `MTP` is no longer a hard requirement in `Qwen4ExpAdapter` (optional head).
- `Qwen4Transformer` now enforces the dense-fallback domain: sequences longer than `indexer_top_k` (2048) throw an explicit `UnsupportedOperationException` instead of silently computing dense attention beyond the exact QSA range.
- DeepSeek V2 legacy combined `attn_kv_b` layout: `DeepSeekAdapter` reads `attention.key_length`/`attention.value_length` fallbacks and detects legacy `blk.0.attn_kv_b.weight` (without `attn_k_b`); a new `MLA_LEGACY_KV_B` capability is required and **not** implemented by the split-MLA executor, so the planner honestly reports the real local `deepseek-coder-v2:16b-lite` GGUF as non-executable natively (see §C).
- **Live-deployment regression found and fixed:** the Qwen4-era row-mapping heuristic in `GgufReader` (`elementCount > 1e9`) also captured MiMo's 1,017,118,720-element Q8_0 embedding/output weights (`output.weight`/`token_embd.weight`, ~1.08 GB packed), switching them to `RowMappedStore`, whose `quantizedWeight()` throws. Live native MiMo failed with `Tensor of 1017118720 elements is too large to materialize; use getRow`. Fixed by row-mapping only when the packed GGUF payload cannot fit a Java `byte[]` (`GgufQuant.rowSizeBytes > Integer.MAX_VALUE - 8`); MiMo's 1.08 GB weights remain on the packed quantized path while the ~14 GB Qwen4 PLE table stays lazy row-mapped. Guarded by `GgufRowMappingPolicyTest`.

---

## A. Routing matrix — four ENR/Ollama registration combinations

Evidence: `enr-tests/src/test/java/ai/enr/tests/TwoModeRoutingTest.java` (19/19 PASS), mock Ollama server (`MockServers.OllamaMock`) with `/api/chat` request recording and counter `chatCalls`; native runtime presence checked via `manager.runtime().models().get(...)`.

| ENR native | Ollama | Expected | Result | Evidence |
|---|---|---|---|---|
| Absent | Absent | Not found / other provider | **PASS** | `TwoModeRoutingTest.neitherRegisteredFailsExplicitlyWithoutProviderInvocation` — `ModelRouteException` status 404, backend `UNAVAILABLE`, `ollama.chatCalls == 0`; HTTP `POST /api/v1/chat` returns 404 with `"backend":"UNAVAILABLE"`; no provider invoked. `ambiguousOtherProvidersFailExplicitly` covers ambiguity (409). |
| Present | Absent | ENR native | **PASS** | `TwoModeRoutingTest.nativeOnlyRoutesToEnrNativeAndNeverCallsOllama` — `backend=ENR_NATIVE`, `local=true`, Ollama `chatCalls == 0`, model loaded in ENR runtime. Native streaming/non-streaming over `/api/v1/chat`, `/api/chat`, `/v1/chat/completions` verified in `httpSurfacesExposeBackendForNativeAndProxyModes`. |
| Absent | Present | Ollama proxy | **PASS** | `TwoModeRoutingTest.ollamaOnlyRoutesToOllamaProxyWithoutNativeLoad` — `backend=OLLAMA_PROXY`, `local=false`, content from mock Ollama, `chatCalls == 1`, `runtime.models().get(...) == null` (native not loaded), not imported into store. `storeDiscoveredOllamaModelWithoutNativeRegistrationIsProxied` covers an Ollama-discovered blob with source `ollama-registry`: proxied, never natively loaded. `defaultOllamaTagIsResolvedDeterministically` resolves `llama3` → `llama3:latest`. |
| Present | Present | ENR native | **PASS** | `TwoModeRoutingTest.bothRegisteredRoutesToEnrNativeAndOllamaIsNotCalled` — native `ENR_NATIVE`, `local=true`, `chatCalls == 0`; listing `registration="both"`, `native_priority=true`, `duplicate_in_ollama=true`, `selected_backend=ENR_NATIVE`. |

Duplicate / identity scenarios:

| Scenario | Result | Evidence |
|---|---|---|
| Alias same artifact digest (Ollama name vs ENR native alias) | **PASS** | `digestAliasResolvesToEnrNativeRegistration` — canonical `enr-tiny`, reason mentions digest, `ENR_NATIVE`, Ollama 0 calls. |
| Same name, different quantization/artifact | **PASS** | `sameNameDifferentQuantizationResolvesByExactIdentity` — `quant-model:latest` (different bytes) → `OLLAMA_PROXY`; `quant-model` (native) → `ENR_NATIVE`; resolved deterministically. |
| Stale ENR registration (artifact missing), no Ollama | **PASS** | `staleEnrRegistrationIsExplicit` — explicit `UNAVAILABLE`, `enr_registered=true`, `enr_artifact_present=false`, message mentions missing artifact. |
| Stale ENR registration + Ollama registration | **PASS** | `staleEnrRegistrationWithOllamaRegistrationRoutesExplicitlyToProxy` — `OLLAMA_PROXY`, reason mentions missing ENR artifact, `enr_registered=true`, no native load. |
| Native registered but not executable / corrupt artifact + Ollama present | **PASS** | `nativeCapabilityFailureNeverFallsBackToOllama` — `ModelRouteException` 422, backend `ENR_NATIVE`, `chatCalls == 0`; HTTP `/api/v1/chat` returns 422 with `NATIVE_CAPABILITY_ERROR` and never routes to Ollama. |
| Explicitly loaded native instance (including Ollama-discovered artifact loaded by user) | **PASS** | `ModelIdentityTest` 2/2 (`loadsAndRunsOllamaDiscoveredModelByCatalogId`, `aliasesSharingBlobDoNotDuplicateRegistration`) — catalog-id-native routing and alias behavior preserved. |
| Ollama precedes other configured providers; explicit prefix still selects provider | **PASS** | `ollamaPrecedesOtherConfiguredProvidersAndExplicitPrefixStillWorks` — unprefixed shared name → `OLLAMA_PROXY`; `mock:shared-model` → `OTHER_PROVIDER` with openai mock response and Ollama unchanged. |

---

## B. Provider behaviour

### B1. ENR native mode does not call Ollama
- `nativeOnlyRoutesToEnrNativeAndNeverCallsOllama`, `bothRegisteredRoutesToEnrNativeAndOllamaIsNotCalled`, `httpSurfacesExposeBackendForNativeAndProxyModes` (native streaming path) assert mock Ollama `chatCalls` unchanged (0). Native path: `resolveRouting` → `ENR_NATIVE` → `ensureLoaded` (readiness via `NativeReadiness`/`ExecutionPlanner`, then `EnrRuntime.loadModel`) → `EnrRuntime.infer`/`inferStream`. No provider code is invoked.

### B2. Ollama proxy forwards without native load
- `ollamaOnlyRoutesToOllamaProxyWithoutNativeLoad`, `storeDiscoveredOllamaModelWithoutNativeRegistrationIsProxied`, `ollamaProxyStreamsViaChatStream`: native runtime map has no entry and store was not modified; mock Ollama received each request (`chatRequests` recorded).
- New `ProviderClient` Ollama-native transport (`POST {endpoint}/api/chat`) is used for ordinary chat (no tools), preserving Ollama-specific options that the OpenAI-compatible surface drops.
- `ollamaProxyPreservesGenerationParametersAndHistory`: verified forwarded body — `model`, 4-message history order/roles, `stream=false`, `options.num_predict=11`, `temperature=0.35`, `top_p=0.8`, `top_k=17`, `repeat_penalty=1.2`, `seed=123`, `num_ctx=4096`, `stop=["STOP1","STOP2"]`.
- `ollamaProxyStreamsViaChatStream`: NDJSON stream assembled to `"streamed-ollama"`; terminal chunk `backend=OLLAMA_PROXY`, `finish_reason=stop`, `prompt_tokens=9`, `completion_tokens=3`, `chatCalls=1`, request body `stream=true`.
- HTTP surfaces (`httpSurfacesExposeBackendForNativeAndProxyModes`): `/api/v1/chat` non-stream + stream, `/api/chat` non-stream + stream (with `options.num_ctx/top_k/temperature`), `/api/generate` non-stream, `/v1/chat/completions` non-stream (+ `X-ENR-Backend`) + stream (`[DONE]`, `OLLAMA_PROXY`), native `/api/v1/chat` stream (`ENR_NATIVE`, Ollama calls unchanged).
- Errors/timeouts: `ollamaErrorsAndTimeoutsArePropagatedWithProxyBackend` (503→503, 404→404, Ollama unavailable → explicit error, native not loaded); `ollamaProxyTimeoutReturnsGatewayTimeout` (`requestTimeoutSeconds=1`, delayed mock → `error_status=504`, message "timed out", backend `OLLAMA_PROXY`). Streaming tool-call path retains the existing OpenAI-compatible translation path when tools are present; native local tool requests still rejected explicitly (`OllamaToolCallingTest` 21/21).
- Tool-model validation: `validateTools` uses the same authoritative routing (preview) before response headers; unknown models return 404 with plain Ollama error string (+ routing fields).

### B3. Test model dialog parity
- `openTestDialog` → `runModelTest` posts to `API_BASE + "/api/v1/chat"` — the same endpoint/routing as ordinary chat; verified by `WebControlCenterCorsTest.uiRoutesStreamingChatThroughApiBase` (8/8 class tests pass) and served bundle inspection (`API_BASE + "/api/v1/chat"` appears 3 times; model table includes Registration column; served `app.js` SHA-256 matches the installed jar resource `d3490ec24390d618`).
- Test dialog meta displays the actual response `backend`/`routing_reason`, falling back to catalog `selected_backend`.

---

## C. Architecture coverage matrix

Loader-supported GGUF families (`GgufReader.metadataPrefix`) are all registered in `ArchitectureRegistry.withBuiltins()` and have descriptors. "Executable" below means the planner reports executable and the shared runtime has a wired executor.

| Family / architecture | Adapter | GGUF load | Recognition/planner | CPU forward | CPU generation | Runtime integration | Reference validation | CUDA | Final |
|---|---|---|---|---|---|---|---|---|---|
| `llama`, `mistral`, `stablelm`, `qwen2`, `qwen3`, `yi`, `internlm2` | `LlamaLayoutAdapter` | PASS | PASS (`ATTENTION_GQA`, `DENSE_SWIGLU`, `PARTIAL_ROPE`) | PASS (`Transformer`/`GpuTransformer`) | PASS | PASS | PASS (existing suite + live native `evo`/`tiny-evo`) | PASS (existing fused Q4_K/Q6_K path) | **PASS** (preserved) |
| `qwen35`, `qwen3next` (MiMo / Qwen3.5 hybrid) | `Qwen35Adapter` | PASS | PASS (`GATED_ATTENTION`, `DELTANET`, `CONV1D`, `DENSE_SWIGLU`, `MROPE`) | PASS (`HybridTransformer`) | PASS (real MiMo 368/370 Ollama oracle; live native 1 token 17.5 s, `ENR_NATIVE`) | PASS | PASS (Ollama, prior phase) | **PARTIAL** (5 verified kernels + Q8_0 GEMV; no device-resident transformer) | **PARTIAL** (CPU PASS; CUDA partial) |
| `qwen4exp` (Qwen4) | `Qwen4ExpAdapter` | PASS (34 GB, quantized-preserving, row-mapped PLE) | PASS (planner executable after capability declaration fix; `MTP` optional) | PASS (40-layer trunk, PLE, HC, DeltaNet, MoE, dense gated attention) | PASS (real 34 GB generation "Paris. The Eiff"; live native 1 token 51.6 s, `ENR_NATIVE`) | PASS | **NOT VERIFIED** (Ollama oracle pre-tokenizer `qwen4` unsupported) | **FAIL** (not implemented) | **PARTIAL** (CPU PASS; QSA indexer dense exact ≤ top_k=2048 only, explicit error beyond; MTP not executed; CUDA missing) |
| `deepseek2` — split MLA layout (`attn_k_b`/`attn_v_b`) | `DeepSeekAdapter` + `DeepSeekTransformer` | PASS (synthetic fixture; real split-layout GGUF not installed) | PASS (`MLA`, `PARTIAL_ROPE`, `DENSE_SWIGLU`, `MOE_TOPK`) | PASS (synthetic) | PASS (synthetic; prefill ≡ decode ≤1e-5) | PASS (synthetic `EnrRuntime`) | **BLOCKED** (no split-layout real GGUF locally) | **FAIL** (not implemented) | **PARTIAL** (synthetic only) |
| `deepseek2` — legacy combined `attn_kv_b` (real local `deepseek-coder-v2:16b-lite-instruct-q4_K_M`, `/usr/share/ollama/.ollama/models`, 10.36 GB, Q4_K, 27 layers, 64 experts top-6, shared=2) | `DeepSeekAdapter` (reads `attention.key_length`/`value_length`, detects legacy tensor) | metadata+tensors mapped; recognized as `deepseek2` | **BLOCKED** — planner missing `MLA_LEGACY_KV_B` (split `attn_k_b`/`attn_v_b` executor does not implement combined `attn_kv_b`) | **FAIL** (not implemented for legacy layout) | **FAIL** natively; **PASS** via Mode 1 `OLLAMA_PROXY` (live listing shows `selected_backend=OLLAMA_PROXY`, `native_capable=false`, `native_missing=["MLA_LEGACY_KV_B: not implemented…"]`) | Native registration would fail explicitly (422); current local model is Ollama-registered → proxy | **NOT TESTED** (native legacy unavailable; no heavy live generation performed) | **FAIL** | **PARTIAL** (recognition + honest planner + Mode 1 proxy; native legacy layout missing) |
| Distilled "DeepSeek" models that are Llama/Qwen (`DeepSeek-R1:70b`, `DeepSeek-R1:32b`, `deepseek-r1:7b`, `deepseek-coder:6.7b/33b` in local Ollama storage) | `LlamaLayoutAdapter` (arch `llama`/`qwen2`) | PASS | PASS | PASS (when ENR-native; currently Ollama-registered → proxy) | PASS via Mode 1 proxy (live `tryst`/`smollm` proxy path) | PASS (routing) | existing llama/qwen reference path | PASS (existing fused path) | **PASS** (existing path; architecture is not native DeepSeek) |
| `deepseek` (V1), `deepseek2-ocr`, `deepseek32`, `deepseek4`, `deepseek41` | none | explicit rejection with family hint | FAIL | FAIL | FAIL | N/A | N/A | FAIL | **NOT IMPLEMENTED** |
| `nemotronh`, `mamba`, `mamba2`, other non-registered GGUF families | none | explicit rejection with hint | FAIL | FAIL | FAIL | N/A | N/A | FAIL | **NOT IMPLEMENTED** (not mapped to Llama; no silent fallback) |
| Multimodal/vision towers, MTP execution, sliding-window attention | no capability | N/A | N/A | NOT IMPLEMENTED | NOT IMPLEMENTED | N/A | N/A | NOT IMPLEMENTED | **NOT IMPLEMENTED** |
| Extensibility | `ArchitectureAdapter` + `ArchitectureRegistry` + descriptor + planner + shared primitives | — | `ArchitectureFrameworkTest.newAdapterRegistersWithoutTouchingOthers` PASS; `plannerReportsUnimplementedCapability` PASS (MTP missing diagnostic); `legacyDeepSeekCombinedKvBIsRecognizedButNotExecutable` PASS | — | — | — | — | — | **PASS** (framework extensible; adding an architecture needs an adapter + shared operations, not a new engine) |

Shared capability/planner evidence: `ArchitectureFrameworkTest` **8/8 PASS** (built-in families incl. `deepseek2`/`qwen3next`; classic llama executable; real MiMo descriptor/plan executable; real Qwen4 descriptor/plan now executable; legacy DeepSeek non-executable with `MLA_LEGACY_KV_B`; MTP-only synthetic adapter non-executable with missing `MTP`; `newAdapterRegistersWithoutTouchingOthers`).

Real-model local inventory used for the audit:
- ENR native store: `qwen4` (`qwen4exp`, 36.1 GB Q4_K), `MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0` (`qwen35`, 9.5 GB Q8_0), 10 local-scan tiny fixtures (`llama`, F32/F16/quant variants).
- Ollama store/endpoint: 34 models, 89 ENR catalog entries classified `ollama`/`OLLAMA_PROXY`; DeepSeek-named local models are distilled `llama`/`qwen2`, except `deepseek-coder-v2:16b-lite-instruct-q4_K_M` which is real `deepseek2` legacy layout.

---

## D. Duplicate handling — exact canonical identity rules

1. **Registration classifier** (`EnrManager.isOllamaSource`): source prefix `ollama` (`ollama-registry`, `ollama-local`) = Ollama registration; all other sources (`import`, `catalog:*`, `local-scan`, empty/unknown) = ENR native registration. Artifact presence (`Files.isRegularFile(modelFile)`) is tracked separately. A model loaded in the runtime is always a usable native instance.
2. **Exact native beats everything** (after explicit provider prefix): the ENR native registration with the exact requested id and present artifact is canonical.
3. **Alias identity by artifact digest** (lower-cased, `sha256:` prefix normalized): if requested matches an Ollama registration by name/tag (rank 0/1/2) and that registration's digest equals a present ENR native registration's digest, the ENR native registration id is canonical (`ENR_NATIVE`). Store.list order (sorted by id) makes selection deterministic; no name-only identity assumption.
4. **Default Ollama tag normalization**: `name` matches `name:latest`; `name:latest` matches bare `name`; exact name wins over normalized matches.
5. **Ollama candidates** are deduplicated by name across the implicit endpoint catalog (`/api/tags`), Ollama-discovered store entries, and configured Ollama-type providers. Candidate sort: rank, providerId, name. Multiple distinct providers tied at the best rank → explicit ambiguity error (409).
6. **Stale/missing ENR artifact**: not usable native; if Ollama owns the name → explicit proxy decision with `enr_registered=true`, artifact flag false, reason and `fallback=stale-enr-artifact-forwarded-to-ollama`; else explicit 404.
7. **Native capability failure** (unsupported/corrupt architecture, missing capability, runtime load/inference error): explicit error carrying `backend=ENR_NATIVE` and missing capabilities; **never** an Ollama fallback.
8. **Other providers**: explicit prefix selects; unprefixed matches only when exactly one non-Ollama provider exposes the name; multiple → ambiguity error; none → `UNAVAILABLE` 404.
9. **Live/deployment resolution** is recomputed per request from the current store/runtime (no sticky cache), with architecture readiness cached only by `(absolute path, size, mtime)` so registration/removal while another session runs is observed.

---

## E. Deployment verification

Commands / artifacts:
- Source build & install: `JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q -o -pl enr-cli -am install -DskipTests` → exit 0; jars installed at `~/.m2/repository/ai/enr/*/2.6.12-SNAPSHOT/` at **2026-12-15T11:09:18–20** (model-loader, inference, manager, server, runtime, core, tokenizer, cpu, cuda, java-api, cli).
- Installed jar contents: `enr-manager.jar` contains `RoutingDecision.class`, `ModelRouteException.class`, `NativeCapabilityException.class`, `NativeReadiness.class`; `enr-server.jar` contains updated `web/app.js` (Registration column present, `fetch(API_BASE + "/api/v1/chat")` ×3) and `ManagerApiHandlers`/routing classes.
- Live process: `ai.enr.cli.EnrCli start -c enr.yaml --web`, PID **66517**, cwd `/home/petr/git/enr-221126`, classpath `enr-cli/target/classes` + installed module jars; listeners `127.0.0.1:28780` (API) and `127.0.0.1:28880` (Web Control Center) verified.
- Served resource integrity: `GET http://127.0.0.1:28880/app.js` SHA-256 prefix `d3490ec24390d618` equals the jar resource (`match True`); `/api/wcc/info` returns `api_base_url=http://127.0.0.1:28780`.
- Runtime backends: `GET /api/v1/backends` → `state=ollama_active`, `ollama_available=true`, `ollama_endpoint=http://localhost:11434`, `ollama_models=34`.

Live requests against the running ENR server (all with `temperature=0`):

| Check | Result |
|---|---|
| `GET /api/v1/catalog/models` | 101 entries: registration `{ollama: 89, enr-native: 12}`; selected `{OLLAMA_PROXY: 89, ENR_NATIVE: 12}`; no `both` duplicates currently registered. `qwen4`/`MiMo…`/`evo`/`tiny-evo`: `registration=enr-native`, `selected_backend=ENR_NATIVE`, `native_ready=true`; `deepseek-coder-v2:16b-lite-instruct-q4_K_M`: `registration=ollama`, `selected_backend=OLLAMA_PROXY`, `architecture=deepseek2`, `quantization=Q4_K`, `native_capable=false`, `native_missing=["MLA_LEGACY_KV_B: not implemented in the shared execution engine"]`; `llama3.2:3b`: `OLLAMA_PROXY`, `native_capable=true`, `native_ready=false` (not ENR registered). |
| Native `POST /api/v1/chat {"model":"tiny-evo"}` after `POST /api/v1/models/stop {"id":"tiny-evo"}` | `backend=ENR_NATIVE`, `canonical_model=tiny-evo`, `routing_reason="registered locally in ENR native store (source=local-scan)"`, `local=true`, no error; re-loaded automatically; `/api/ps` contains `tiny-evo` after. Unload/reload verified. |
| Native `POST /api/v1/chat {"model":"MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0","max_tokens":1}` | `backend=ENR_NATIVE`, `canonical_model=MiMo…`, `routing_reason="registered locally in ENR native store (source=catalog:saidutta69/…)"`, `local=true`, `finish_reason=length`, `prompt_tokens=9`, `completion_tokens=1`, content `<think>`, no error, 17.5 s. (Initially failed with `Tensor of 1017118720 elements is too large to materialize` — row-mapping bug fixed and redeployed; see implementation summary.) |
| Native `POST /api/v1/chat {"model":"qwen4","max_tokens":1}` | `backend=ENR_NATIVE`, `canonical_model=qwen4`, `routing_reason="registered locally in ENR native store (source=catalog:qwen4)"`, `local=true`, `finish_reason=length`, `prompt_tokens=9`, `completion_tokens=1`, no error, ~51 s (after unloading MiMo; see limitation on concurrent large-model residency). |
| Ollama proxy `POST /api/v1/chat {"model":"tryst:latest","max_tokens":2}` | `backend=OLLAMA_PROXY`, `canonical_model=tryst:latest`, `routing_reason="registered in Ollama ('tryst:latest'); not registered as a usable local native ENR model"`, `local=false`, `provider=ollama`, `prompt_tokens=10`, `completion_tokens=2`, content `" N"`, no error. |
| Ollama streaming `POST /api/v1/chat` `stream:true` `tryst:latest` | SSE terminal frame contains `backend=OLLAMA_PROXY`, `requested_model`, `canonical_model`, `routing_reason`, `ollama_registered=true`, `routing{... "fallback":"none"}`, `done=true`, `completion_tokens=2`. |
| Ollama-compatible `POST /api/chat` `smollm:135m` with `options.num_ctx/top_k/temperature` | `message.content="Hello!"`, `backend=OLLAMA_PROXY`, `done_reason=length`, `prompt_eval_count=10`, `eval_count=2`, no error. |
| `GET /api/v1/routing` | `routing_counts={ENR_NATIVE:2, OLLAMA_PROXY:1, OTHER_PROVIDER:0, UNAVAILABLE:0}` at snapshot; decisions show `MiMo… -> ENR_NATIVE`, `tryst:latest -> OLLAMA_PROXY`, `qwen4 -> ENR_NATIVE`; logs source `routing` present. |
| `GET /api/v1/diagnostics` | includes `routing` history and `routing_counts`; no decision ever recorded Ollama-only models as `ENR_NATIVE` or native models as `OLLAMA_PROXY`. |

Observed environment note: `evo_model:latest` (a 6 KB Ollama model) fails inside Ollama itself with `HTTP 500 {"error":"unordered_map::at"}`; ENR correctly routed it `OLLAMA_PROXY` and returned the upstream error. Live proxy success was verified with working Ollama models (`tryst:latest`, `smollm:135m`).

---

## F. Regression

Command:
```bash
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q -o clean test
```
Result: **exit 0 — 403 tests, 0 failures, 0 errors, 0 skipped.**

Focused evidence (all PASS):

| Test class | Count | Notes |
|---|---|---|
| `TwoModeRoutingTest` (new) | 19/19 | routing matrix, duplicates, params, streaming, HTTP surfaces, errors/timeouts, listing/diagnostics |
| `ArchitectureFrameworkTest` | 8/8 | adapters, MiMo/Qwen4 plans, DeepSeek split executable, legacy DeepSeek missing `MLA_LEGACY_KV_B`, MTP missing diagnostic, extension |
| `GgufRowMappingPolicyTest` (new) | 3/3 | MiMo 1.08 GB Q8_0 not row-mapped; Qwen4 14 GB PLE row-mapped; byte[] boundary |
| `ModelIdentityTest` | 2/2 | catalog-id canonical, alias non-duplication |
| `DualBackendTest` | 8/8 | dual backend scenarios, native embeddings/sampling |
| `ManagerTest` | 14/14 | router local/provider preference, provider CRUD, ambiguity |
| `OllamaCompatibilityTest` | 15/15 | Ollama API surface, pull/delete/copy/show/export |
| `OllamaToolCallingTest` | 21/21 | tool pass-through/rejection, 404 plain errors |
| `ProviderErrorPropagationTest` | 6/6 | 429/408/401/503/timeout status mapping |
| `OllamaModelDiscoveryTest` | 4/4 | Ollama storage discovery |
| `WebControlCenterCorsTest` | 8/8 | WCC/API separation, CORS, API_BASE regression guard, deep-link redirect |
| `DeepSeekTransformerTest` / `DeepSeekRuntimeIntegrationTest` / `MlaAttentionTest` / `RopeFrequenciesTest` / `MoeBlockQuantizedTest` | 5/2/1/5/2 | DeepSeek synthetic CPU path preserved |

Real-model gated tests requiring system properties (`MiMoHybridOracleTest`, `MiMoMultiPromptOracleTest`, `Qwen4*` tests, `NativeIndependenceAcceptanceTest`) are conditionally enabled by properties and were not part of the default 403-test run; this round's live deployment verified native MiMo, native Qwen4, native llama-class fixtures and Ollama proxying against the running server. No tests were deleted, weakened, skipped or mocked in production code.

---

## G. Remaining limitations (explicit classification)

**Implemented / verified**
- Two operating modes with deterministic priority and no hidden fallback (native failure → explicit 422 `NATIVE_CAPABILITY_ERROR`).
- Identity by registration source + artifact presence + content digest; default Ollama tag normalization; deterministic alias resolution.
- Ollama-native proxy transport preserving temperature, top_p, top_k, repeat_penalty, seed, num_predict, num_ctx, stop, messages/history, streaming; error status propagation; timeout mapping (504); 404 model-not-found preserved for Ollama.
- Routing observability in responses (all surfaces), SSE/NDJSON stream frames, `routing` logs, `/api/v1/diagnostics` and `/api/v1/routing`.
- Model listing/details for both modes, duplicate priority flag, architecture/quantization/readiness, Ollama-only details + `/api/show` proxy; Web UI table + Test dialog backend display; served bundle verified against jar.
- Native routing through `ExecutionPlanner` (`NativeReadiness`); legacy DeepSeek combined `attn_kv_b` honestly reported as missing `MLA_LEGACY_KV_B`; Qwen4 dense-fallback indexer bound enforced; MiMo large-embedding row-mapping regression fixed.

**Partially verified**
- Qwen4 CPU: real 34 GB native generation verified live (1 token) and earlier 4-token generation; QSA indexer remains dense fallback exact only for sequences ≤ `indexer_top_k` (2048) and rejects larger sequences explicitly; MTP not executed; reference oracle unavailable.
- MiMo/Qwen3.5 CUDA: kernels and Q8_0 dispatch verified; no device-resident full transformer; all new routing paths keep CUDA backend selection unchanged.
- DeepSeek split-MLA CPU: synthetic tests only; real split-layout GGUF not present locally.
- `num_ctx` is forwarded to Ollama native proxy; native ENR context length remains bounded by model architecture metadata (no per-request `num_ctx` override in `EnrRuntime`).
- Embeddings: native `/v1/embeddings`/`/api/embed` follow two-mode routing for ENR native vs other providers; Ollama embeddings remain explicitly unsupported (501), as before.

**Blocked**
- DeepSeek split-MLA real-model validation: no split-layout GGUF locally; native legacy combined `attn_kv_b` layout is not implemented (`MLA_LEGACY_KV_B` missing). The real local `deepseek-coder-v2:16b-lite` is Ollama-registered and correctly proxied under Mode 1.
- Qwen4 reference numerical validation: Ollama's bundled llama.cpp rejects pre-tokenizer `qwen4`.

**Not implemented / known limitations**
- Memory admission for multiple simultaneously resident large native models: live verification revealed that keeping MiMo (~1.08 GB raw Q8 embedding/output + packed tensors in heap) loaded while loading the 34 GB Qwen4 model in the same JVM exceeded the default JVM heap and produced an `OutOfMemoryError` (server stayed healthy, unload released resources and a subsequent Qwen4 request succeeded). Concurrent large-model residency should be bounded by explicit memory admission or require unloading; this is not implemented this round.
- `mla` legacy layout executor, MTP/NextN execution, sliding-window attention, multimodal/vision towers, and architectures outside the loader's supported families (`deepseek` V1, OCR, deepseek32/4/41, nemotronh/mamba) are not implemented. Adding an architecture requires a new `ArchitectureAdapter` + shared operation primitives; unsupported families are rejected explicitly and never mapped to Llama.
- `/enr/v1/chat` family surface remains the native-only family API (uses `EnrRuntime` directly, engine `enr-native`); two-mode routing is implemented on the Ollama-compatible (`/api/*`), OpenAI-compatible (`/v1/*`) and management (`/api/v1/chat`) surfaces.

---

## Change control

No commits, pushes, resets, destructive checkouts or cleanup were performed. Pre-existing working-tree modifications (including force-remove support in `EnrManager`, `ModelStore`, `ManagerApiHandlers`, `app.js`, `WebUiHandler` and their tests) were preserved. No models were downloaded. The running ENR server was rebuilt/reinstalled and restarted for deployment verification; unrelated processes (Ollama at `127.0.0.1:11434`, other services) were not stopped.
