# ENR Duality Verification — Native Runtime + Ollama-Compatible Provider

**Date:** 2026-12-16  
**Final build:** service PID `3901768`, version 2.6.12  
**Evidence:** automated tests, final benchmark `G_api`/`H_duality_probe`, loading/prefill/generation/quality backend fields, 3-way Llama benchmark.

## 1. Architecture and Configuration

ENR preserves one public API surface with two execution identities:  
- **ENR native runtime** (`backend=ENR_NATIVE`, `selected_provider=enr-native`): local GGUF execution on the shared CUDA/CPU compute backend, hybrid transformer and model-specific adapters.
- **Ollama-compatible provider/proxy** (`backend=OLLAMA_PROXY`, `provider/selected_provider=ollama`): forwards models owned by an Ollama endpoint through the same `/api/chat`, `/api/generate`, OpenAI-compatible and management APIs.

No second provider configuration system was introduced. Existing `EnrConfig`/`EnrConfigLoader` gained two additive runtime keys:

```yaml
runtime:
  provider_mode: AUTO             # AUTO | ENR_NATIVE | OLLAMA | FALLBACK (default AUTO)
  allow_provider_fallback: false  # safe default: stale/native failure never silently falls back
```

Per-request overrides are accepted as additive fields `provider_mode` or `provider` at request root or nested `options` in Ollama/OpenAI chat/generate handlers; they populate `EnrManager.ChatOptions.providerMode` (existing record, backwards-compatible constructors).

## 2. Deterministic Selection Rules

1. **`ENR_NATIVE`** — strict native mode. Requires an ENR-native registered/loaded model; never calls Ollama. Missing/non-executable native model fails explicitly (404/422) and is never converted into a proxy call.
2. **`OLLAMA`** — strict proxy mode. Resolves only configured/Ollama models, sets `backend=OLLAMA_PROXY`, `provider=ollama`; never loads the native runtime.
3. **`AUTO`** — existing deterministic priority: explicitly loaded ENR native model → ENR native local registration/digest alias → Ollama registration/provider → other configured provider → explicit `UNAVAILABLE`. With default `allow_provider_fallback=false`, a stale native registration with Ollama availability fails explicitly rather than silently substituting Ollama.
4. **`FALLBACK`** (or `AUTO` with `allow_provider_fallback=true`) — enables bounded fallback: routing-time stale/missing native may route to Ollama with `fallback=true`, `fallback_reason`, `original_error`; execution-time native error may fall back only **before any content was emitted**. After content emission no blind fallback occurs.

Every successful response carries observable routing metadata: `backend`, `routing_reason`, `canonical_model`, `provider`/`selected_provider`, `requested_provider_mode`, `fallback`, and on fallback `fallback_reason`/`original_error`; `provider_latency_ms` records proxy provider call latency. Streaming final chunks copy the same routing fields.

## 3. Automated Verification (Final Build)

- Full default Maven suite: **441 tests, 0 failures, 0 errors, 53 skipped** (Java 25).
- `TwoModeRoutingTest`: **27 tests, 0 failures**, including:
  - `nativeOnlyRoutesToEnrNativeAndNeverCallsOllama`
  - `bothRegisteredRoutesToEnrNativeAndOllamaIsNotCalled`
  - `ollamaOnlyRoutesToOllamaProxyWithoutNativeLoad`
  - `explicitProviderModeOllamaForcesProxyWithoutLoadingNative`
  - `explicitProviderModeNativeRejectsUnknownNativeWithoutOllamaCall`
  - `staleEnrRegistrationWithOllamaRegistrationRequiresExplicitFallbackPolicy`
  - `staleEnrRegistrationFallsBackWhenConfiguredAndRecordsDiagnostics`
  - `autoModeFallbackEnabledFallsBackOnNativeCapabilityFailure`
  - `streamingFallbackBeforeAnyContentUsesOllamaWithoutDuplicateOutput`
  - `nativeCapabilityFailureNeverFallsBackToOllama`
  - `httpProviderModeSelectsOllamaAndNeverLoadsNative`
  - `httpProviderModeNativeRejectsProxyOnlyModelWithoutOllamaCall`
  - `httpFallbackModeExposesFallbackTraceAndProviderIdentity`
  - `ollamaProxyStreamsViaChatStream / generation-parameter preservation / cancellation recovery`
- `DualBackendTest`, `OllamaCompatibilityTest`, `OpenAiCompatibilityTest`, `ApiIntegrationTest` passed in the full suite.

## 4. Live Final-Service Verification

### Llama routing probes (ENR port 28780)

| Probe | Observed backend / mode / fallback / selected provider |
|---|---|
| ENR_NATIVE (loaded native) | ["ENR_NATIVE", "ENR_NATIVE", false, "enr-native"] |
| OLLAMA (force proxy while native loaded) | ["OLLAMA_PROXY", "OLLAMA", false, "ollama"] |
| AUTO (native unloaded, Ollama-owned model) | {"backend": "OLLAMA_PROXY", "fallback": false, "ok": true, "provider": "ollama", "routing_reason": "registered in Ollama ('llama3.2:3b'); not registered as a usable local native ENR model", "selected_provider": "ollama", "status": 200} |

### MIMO / strict-mode probes

- **Strict ENR_NATIVE on Ollama-only unloaded Llama:** HTTP `404`, Ollama `/api/ps` after = `[]`, ENR loaded = `False` — explicit rejection with zero Ollama invocation.
- **MIMO explicit OLLAMA proxy:** backend `OLLAMA_PROXY`, selected `ollama`, mode `OLLAMA`, fallback `False`, total `5.144 s` (model `mimo-oracle:latest` served by Ollama).
- **MIMO explicit ENR_NATIVE:** backend `ENR_NATIVE`, selected `enr-native`, mode `ENR_NATIVE`, fallback `False`, first content `11.91 s`.
- **MIMO AUTO when loaded native:** backend `ENR_NATIVE`, selected `enr-native`, mode `AUTO`, fallback `False`, routing reason `model is loaded in the ENR native runtime`.

### Three-way Llama observability across benchmark stages

- Loading: 3/3 ENR cycles `ENR_NATIVE`/mode `ENR_NATIVE`/fallback false; 3/3 PROXY cycles `OLLAMA_PROXY`/mode `OLLAMA`/fallback false; 3/3 direct Ollama had no ENR routing fields.
- Prefill: ENR rows all `ENR_NATIVE`; proxy rows all `OLLAMA_PROXY` with `requested_provider_mode=OLLAMA` and `fallback=false` (0 errors across 32–32768).
- Generation: same strict backend/mode labels and fallback=false for all rows (32–1024 tokens, 3 engines).
- Quality: backend/mode sets `ENR -> {('ENR_NATIVE','ENR_NATIVE',False)}`, `PROXY -> {('OLLAMA_PROXY','OLLAMA',False)}`; Llama pass counts {'OLLAMA': '17/20', 'PROXY': '17/20', 'ENR': '17/20'}; proxy answers matched direct Ollama exactly in normalized text and objective checks.

## 5. Fallback Safety Summary

- Default `allow_provider_fallback=false`, so stale native registration with Ollama fallback fails explicitly; this changes previous implicit behavior and is covered by updated `TwoModeRoutingTest` expectations.
- Explicit `FALLBACK` mode or `AUTO` + `allow_provider_fallback=true` returns `provider=ollama`, `backend=OLLAMA_PROXY`, `fallback=true`, `fallback_reason`, `original_error`, and supports non-stream and pre-content streaming fallback.
- Native capability failure never silently falls back when fallback is disabled; `nativeCapabilityFailureNeverFallsBackToOllama` passes.
- Cancellation: after closing a stream after the first chunk, all three Llama paths and both MIMO paths recovered successfully with 0 cancel errors.

## 6. Known Limitations / Observations

- In a strict `ENR_NATIVE` rejection for an Ollama-only unloaded model, the error response reports requested `backend=ENR_NATIVE` (and generic `RoutingDecision.of` marks `enr_registered=true`); no native load and no Ollama call occur. This is a diagnostics nuance, not fallback or execution.
- `ENR→Ollama` proxy performance equals direct Ollama within ~1–3% for Llama prefill/quality and matches direct Ollama quality exactly; provider latency includes ENR HTTP hop.
- Fallback was exercised through automated managed-mock tests rather than forcibly breaking the live service; live strict/proxy/AUTO paths were verified without needing a broken artifact.

## 7. Duality Verdict

- **Native runtime identity:** VERIFIED — ENR_NATIVE selection, GPU execution, observability fields, strict isolation.
- **Ollama-compatible proxy/provider identity:** VERIFIED — explicit OLLAMA mode, three-way Llama benchmark, 30-minute proxy stability, quality parity; proxy TTFT is within ~1% of direct Ollama at >=512 tokens (+~7 ms at 32 tokens).
- **Fallback policy:** IMPLEMENTED + VERIFIED (managed tests) — opt-in only, observable, no blind post-content fallback; default disabled.
- **Configuration duplication:** NONE — additive fields on existing `EnrConfig`/`ChatOptions`/routing path.
