# ENR ↔ EVO-Code Runtime Capability Negotiation Report

**Date:** 2026-12-21  
**Repositories:** `/home/petr/git/enr-221126`, `/home/petr/git/evo-code-221126`  
**Status:** IMPLEMENTED and VERIFIED over real HTTP with isolated ENR and EVO-Code servers; token-level model inference NOT VERIFIED for the reasons in Limitations.

---

## 1. Executive Summary

ENR and EVO-Code have separate configuration ownership and a single explicit runtime negotiation contract:

```text
POST <ENR-endpoint>/api/v1/config/negotiate
Content-Type: application/json

{
  "model": "<ENR model profile alias, model id, or loaded model identifier>",
  "requiredContext": <tokens>,
  "reservedOutput": <tokens>,
  "requiredCapabilities": ["chat", "streaming", "tool_calling", "reasoning"]
}
```

ENR owns inference allocation and returns the authoritative `requestedContext`, `effectiveContext`, `availableInputContext`, `outputReservation`, `maxContext`, `runtimeMaxContext`, `memoryBoundContext`, capabilities, per-model reasoning and tool-calling configuration, GPU allocation and `status`. EVO-Code owns the engineering harness and validates whether the ENR answer satisfies its `requiredContext`, capabilities, agents, tools and orchestration. EVO-Code never reads ENR configuration files; ENR never reads EVO-Code configuration files.

The MiMo 4096-vs-32768 mismatch is resolved by this contract:

- Requested context is separate from output reservation and from available input context.
- For MiMo with requested context 32768 and reserved output 4096, ENR reports `READY`, `effectiveContext=32768`, `outputReservation=4096`, `availableInputContext=28672`.
- Requests above ENR limits (for example 200000) return `CONFLICT` with `effectiveContext=65536`, an ENR-owned conflict entry and the exact correction required (raise ENR context/profile configuration or lower the request).
- If ENR reduces context below the EVO-Code `requiredContext`, EVO-Code returns `CONFLICT` rather than pretending the harness requirement is met.

---

## 2. Ownership Model

| Decision | Owner | API / file |
|---|---|---|
| Inference-runtime settings (GPU/CPU policy, context bounds, output reservation, generation defaults, reasoning defaults, tool protocol, security, model profiles, providers, permissions, profiles) | ENR | `<dataDir>/config/enr-config.json`; `/api/v1/config*` |
| Engineering harness settings (provider selection/endpoint references, model aliases/routes, agents, harness context budgets, tool definitions/loop detection, orchestration/delegation/retries, permissions, profiles) | EVO-Code | `<dataDir>/evo-code/config/evo-code-config.json`; `/api/v1/config*` |
| Effective context allocation and runtime capability availability | ENR | `POST /api/v1/config/negotiate` |
| Harness suitability and conflict adjudication | EVO-Code | `POST /api/v1/config/negotiate` (calls ENR, wraps answer) |
| Configuration revision conflict | Owning system | HTTP 409 `CONFLICT` from ENR and EVO-Code save/reset/import/rollback |

Cross-system rules:

- No shared configuration file, repository, database or configuration service.
- ENR `negotiate` uses ENR's model profiles/loaded models, current effective profile context/reasoning/tool settings, GPU/device visibility and memory-bound calculation.
- EVO-Code `negotiate` sends the harness requirement to ENR, records the complete ENR response under `enr`, aggregates conflicts, and computes `harnessEffectiveInputContext = min(harness inputBudgetTokens, ENR availableInputContext)` only when the answer is ready.
- EVO-Code provider endpoint resolution prefers `-Ddcode.enr.endpoint` when set, then the EVO-Code runtime registry, then `providers.enr.endpoint`, then the ENR default endpoint.
- ENR validation server and EVO-Code validation server ran on isolated ports (`29781/29782` and `29790`) while production ENR on `28780` (PID `3242766`) was left untouched.

---

## 3. Contract Details

### 3.1 ENR response fields

| Field | Meaning |
|---|---|
| `owner` | Always `ENR` |
| `requestedModel` | Model alias/id supplied by requester |
| `model` | Resolved loaded model id or requested model name |
| `requestedContext` | Requested context tokens (or profile/default fallback) |
| `outputReservation` | Output tokens reserved from the context |
| `effectiveContext` | Context actually allocatable by ENR: `min(requested, modelMax, runtimeMax, memoryBound)` |
| `availableInputContext` | `max(0, effectiveContext - outputReservation)` |
| `maxContext` | Model/profile or loaded-model architecture maximum |
| `runtimeMaxContext` | ENR `context.runtimeMaxContextTokens` effective value |
| `memoryBoundContext` | Context bound derived from available device memory and model KV profile |
| `safetyMarginTokens` | ENR safety margin |
| `capabilities` | Available subset of `chat`, `streaming`, `tool_calling`, `reasoning` |
| `reasoning` | Effective per-model reasoning: `enabled`, `defaultLevel`, `tokenBudget` |
| `toolCalling` | `supported`, `nativeStructured`, `protocol`, `continueAfterToolResult` |
| `gpuAllocation` | Loaded backend/device or available accelerator string |
| `loaded` | Whether the requested model is loaded in this ENR runtime |
| `status` | `READY`, `CONFLICT` or `UNKNOWN_MODEL` |
| `conflicts` | Array of conflicts, each with `field`, `owner`, `requested`, `effective`, `message` |
| `reason` | Human-readable reason |

ENR evaluates context conflicts when `effectiveContext < requestedContext` and capability conflicts when a requested capability is unavailable. An unknown model returns `UNKNOWN_MODEL` with a `model` conflict owned by ENR. Model profile reasoning is overlaid on global reasoning: for example, Nemotron profile reports `defaultLevel=high`, `tokenBudget=3072`, while MiMo reports `defaultLevel=medium`, `tokenBudget=2048`.

### 3.2 EVO-Code response fields

EVO-Code returns:

- `owner=EVO-CODE`
- `requestedAlias`, `requestedEnrModel`, `provider`, `enrEndpoint`
- `requiredContext`, `reservedOutput`
- `enr` — full ENR response
- `requestedContext`, `effectiveContext`, `availableInputContext`, `capabilities`
- `conflicts` — ENR conflicts plus any EVO-Code-adjudicated harness conflict
- `status` (`READY`, `CONFLICT`, `UNREACHABLE`) and `reason`
- `harnessEffectiveInputContext` when ready

The EVO-Code negotiation response is also stored as the service's `lastNegotiation` and exposed in diagnostics (shown in the Overview tab of Web and RCP).

### 3.3 Conflict correction semantics

- ENR conflict: `owner=ENR`, message explains context/capability/model bound; correction belongs to ENR configuration or lowering the request.
- EVO-Code unreachable conflict: `owner=EVO-CODE`, field `enr.endpoint`; correction is checking the ENR provider endpoint in EVO-Code Providers configuration.
- EVO-Code adjudicated context conflict: if ENR is not ready or effective context is below EVO-Code `requiredContext`, EVO-Code adds an ENR-owned conflict stating that ENR could not allocate the requested harness context and that the ENR context/profile configuration must change or EVO-Code `requiredContext` must be reduced. Neither system silently overrides the other.

---

## 4. Live Validation Matrix

Environment:

- ENR validation server: `http://127.0.0.1:29781` (API), `http://127.0.0.1:29782` (Web), data `/tmp/opencode/enr_config_validation`; preferred backend override CPU in validation harness.
- EVO-Code headless validation server: `http://127.0.0.1:29790`, data `/tmp/opencode/evocode_config_validation`, `-Ddcode.enr.endpoint=http://127.0.0.1:29781`.
- Production ENR `127.0.0.1:28780` (PID `3242766`) was not restarted, stopped or modified.
- Evidence: `/home/petr/git/enr-221126/config-validation-evidence/evidence/negotiation_matrix.json`, `config_matrix_final.log`, `installed_models_evidence.json`.

### 4.1 ENR direct negotiation

| # | Model / request | Status | Effective | Available input | Max context | Runtime max | Capabilities / config | Conflicts |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | MiMo `mimo-oracle`, 32768, reserve 4096, chat+streaming+tool_calling+reasoning | READY | 32768 | 28672 | 262144 | 65536 | reasoning medium/2048; `openai_tools`, native, continue after tool result | none |
| 2 | MiMo 200000, reserve 4096 | CONFLICT | 65536 | 61440 | 262144 | 65536 | tools + reasoning available | `context` owned by ENR |
| 3 | Nemotron `nemotron`, 32768, reserve 4096, all caps | READY | 32768 | 28672 | 1048576 | 65536 | reasoning **high/3072**; `openai_tools`, native, continue after tool result | none |
| 4 | Qwen3-Coder `qwen3-coder`, 32768, reserve 4096, all caps | READY | 32768 | 28672 | 131072 | 65536 | reasoning medium/2048; `openai_tools`, native | none |
| 5 | Qwen3-Coder 131072 default | CONFLICT | 65536 | 61440 | 131072 | 65536 | tools + reasoning available | `context` owned by ENR |
| 6 | Llama `llama` (architecture family `llama3`), 32768 | READY | 32768 | 28672 | 131072 | 65536 | reasoning medium/1024; `openai_tools` | none |
| 7 | Gemma `gemma`, 8192, requires reasoning + tool_calling | CONFLICT | 8192 | 6144 | 32768 | 65536 | reasoning disabled; tool_calling available | `capabilities.reasoning` owned by ENR |
| 8 | Unknown `no-such-model`, 8192 | UNKNOWN_MODEL | 8192 | 6144 | 32768 | 65536 | profile fallback `prompt_json` | `model` owned by ENR |

### 4.2 Qwen3-Coder 32K/128K ownership test

1. Default ENR configuration (`context.runtimeMaxContextTokens=65536`): Qwen3-Coder 32768 → `READY`; Qwen3-Coder 131072 → `CONFLICT`, effective 65536.
2. ENR configuration was saved with `context.runtimeMaxContextTokens=131072` through `PUT /api/v1/config` with `expectedRevision`:

   - Response: HTTP 200, `saved=true`, `revision` increment, lifecycle:
     ```json
     {
       "appliesImmediately": false,
       "requiresModelReload": true,
       "requiresServiceRestart": false,
       "requiresApplicationRestart": false,
       "owner": "ENR",
       "message": "Reload loaded models to apply context/cache/model policy changes"
     }
     ```
   - Persisted file verified to contain `context.runtimeMaxContextTokens=131072`.
3. Re-negotiation: Qwen3-Coder 131072 → `READY`, `effectiveContext=131072`, `availableInputContext=126976`, `runtimeMaxContext=131072`, `maxContext=131072`. EVO-Code negotiation also returned `READY` and `harnessEffectiveInputContext=24576`.
4. Rollback via ENR `/api/v1/config/rollback` restored backup taken before save; restored `runtimeMaxContextTokens=65536`. Re-negotiation of Qwen3-Coder 131072 returned `CONFLICT` with effective 65536 again.

This confirms ENR ownership of allocation and that EVO-Code honors the ENR answer.

### 4.3 EVO-Code negotiation results against live ENR

| # | EVO-Code request | EVO status | ENR status | Effective | Available input | Harness effective input | Notes |
|---:|---|---|---|---:|---:|---:|---|
| 1 | `mimo-oracle`, 32768, reserve 4096, all capabilities | READY | READY | 32768 | 28672 | 24576 | `harnessEffectiveInputContext = min(24576, 28672)` |
| 2 | `mimo-oracle`, 200000 | CONFLICT | CONFLICT | 65536 | 61440 | — | ENR conflict propagated |
| 3 | `nemotron`, 32768 | READY | READY | 32768 | 28672 | 24576 | reasoning high/3072; tool calling native; EVO-Code REVIEWER uses nemotron |
| 4 | `qwen3-coder`, 32768 | READY | READY | 32768 | 28672 | 24576 | max context 131072 |
| 5 | `qwen3-coder`, 131072 default | CONFLICT | CONFLICT | 65536 | 61440 | — | ENR runtime max conflict |
| 6 | `qwen3-coder`, 131072 after ENR runtime max 131072 | READY | READY | 131072 | 126976 | 24576 | Harness budget still caps input at 24576 |
| 7 | `llama`, 32768 | READY | READY | 32768 | 28672 | 24576 | Other architecture family |

When ENR is unreachable, EVO-Code returns `UNREACHABLE` and adds an EVO-Code-owned `enr.endpoint` conflict; this path is covered by the service's error handling and diagnostics.

### 4.4 Nemotron reasoning/tool configuration and multi-step harness configuration

ENR effective negotiation for Nemotron reports:

```json
{
  "status": "READY",
  "effectiveContext": 32768,
  "availableInputContext": 28672,
  "capabilities": ["chat", "streaming", "tool_calling", "reasoning"],
  "reasoning": {"enabled": true, "defaultLevel": "high", "tokenBudget": 3072},
  "toolCalling": {
    "supported": true,
    "nativeStructured": true,
    "protocol": "openai_tools",
    "continueAfterToolResult": true
  }
}
```

EVO-Code effective configuration (from `/api/v1/config/effective`) contains the harness multi-step policy:

- `tools.parseMode=native_then_json`
- `tools.continuationEnabled=true` (continue after tool results)
- `tools.errorRecovery=retry_once_then_report`
- `tools.timeoutSeconds=120`
- `tools.loopDetection={enabled=true, maxRepeats=3, windowSize=8}`
- `orchestration.delegationEnabled=true`
- `orchestration.maxDelegationDepth=2`
- `orchestration.childAgentTimeoutSeconds=600`
- `orchestration.parentChildCommunication=structured_result`
- `orchestration.failurePropagation=fail_parent_on_required_child`
- `orchestration.resultAggregation=merge_with_conflicts`
- `orchestration.independentVerification=true`
- `orchestration.cancellation=propagate`
- `orchestration.retries={maxAttempts=2, backoffMs=500}`
- Agent `REVIEWER` uses model `nemotron`, context 32768, output 4096, read-only permissions, OS isolation required, reasoning high.

The EVO-Code `LONG_RUNNING_AGENT` profile further raises `childAgentTimeoutSeconds` to 1800, `maxDelegationDepth` to 3 and tool timeout to 600 seconds; `PROGRAMMING` raises retry attempts to 3. These were verified as built-in profile definitions and through save/rollback tests.

### 4.5 Installed models used

Evidence comes from read-only production ENR `/api/v1/models` and Ollama `/api/show` (no model was loaded or unloaded by this validation):

| Source | Model | Family | Params / quant | Context length | Capabilities |
|---|---|---|---|---:|---|
| ENR production loaded | `MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0` | `qwen35` | 9.0B Q8_0 (ENR reports `state=ready`, `architecture=qwen35`, `max_seq_len=262144`, CPU backend) | 262144 | tools/thinking per Ollama (`mimo-oracle`) |
| Ollama inventory | `qwen3-coder-30b-32k:latest`, `qwen3-coder-30b-128k:latest` | `qwen3moe` | 30.5B Q4_K_M | 262144 | completion, tools |
| Ollama inventory | `nemotron-3.5-lightning:latest` | `nemotron_h_moe` | 32.9B Q4_K_M | 1048576 | completion, tools, thinking |
| Ollama inventory | `mimo-oracle:latest` | `qwen35` | 9.0B Q8_0 | 262144 | tools, thinking, completion |

Local GGUF inventory also contains the MiMo GGUF under `~/.enr/models/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0/` and Nemotron GGUF under `~/.enr/models/verify-arch/nvidia_Nemotron-H-8B-Reasoning-128K-Q2_K.gguf`. Qwen3-Coder exists only in the Ollama inventory, not as a local GGUF under ENR model directories.

---

## 5. Cross-System Persistence and Conflict Evidence

| System | Save result | File/API/RCP view | Stale revision result | Rollback result |
|---|---|---|---|---|
| ENR | `HIGH_CONTEXT`, HTTP 200, revision 3→4 | Persisted file revision 4 `HIGH_CONTEXT`; RCP `EnrConfigClient` probe reported `owner=ENR revision=4 activeProfile=HIGH_CONTEXT` with the same config path | HTTP 409 `CONFLICT`; revision and profile unchanged | HTTP 200, revision 5, `DEFAULT` restored |
| EVO-Code | `ARCHITECTURE`, HTTP 200, revision 1→2 | Persisted file revision 2 `ARCHITECTURE`; GET API and shared-client probe consistent after second save (`PROGRAMMING`, revision 4) | HTTP 409 `CONFLICT`; revision and profile unchanged | HTTP 200, revision 3 `DEFAULT` restored (and after second save, revision 5 `DEFAULT`) |

Evidence: `/home/petr/git/enr-221126/config-validation-evidence/evidence/cross_surface_persistence.json`.

---

## 6. Automated Tests Covering Negotiation and Config APIs

| Test | Repository | Coverage |
|---|---|---|
| `EnrConfigurationServiceTest` (5 tests) | ENR | Defaults/ownership/validation, persistence/backup/rollback/reset, profile overlays, export/import, MiMo/Nemotron/Qwen3-Coder/Llama/Gemma/unknown negotiation incl. reasoning high/3072 and tool config |
| `ConfigApiIntegrationTest` (1 test) | ENR | Real `EnrManager`/`EnrServer`/`EnrWebServer` over HTTP: config API, MiMo negotiation READY/effective/available input, Qwen3-Coder 128K CONFLICT → raise ENR runtime max → READY, stale revision 409, Web UI delivery |
| `EvoCodeConfigurationServiceTest` (6 tests) | EVO-Code | Defaults/ownership/validation, persistence/backup/rollback/reset/import/export/profiles, invalid config rejection, ENR HTTP negotiation contract (READY + CONFLICT ownership), real EVO-Code `DCodeApi`/`DCodeHttpServer`/`DCodeApiClient` lifecycle incl. PUT transport and 409 conflict, Web assets and required tabs |

Full results:

- ENR: `EnrConfigurationServiceTest` 5/5 pass; `ConfigApiIntegrationTest` pass. Full ENR reactor test run: 441 tests, 1 failure + 1 error in two GPU-only tests under external GPU memory pressure (`GemvBandwidthTest` `cuMemAlloc failed: 2`, `GpuAllocationLifecycleTest` low-VRAM allocation assertion); all configuration tests and non-`enr-tests` modules pass.
- EVO-Code: full `./mvnw -o verify` **BUILD SUCCESS**, 401 tests run, 0 failures, 0 errors, 4 skipped (live tests not enabled by default).

---

## 7. Runtime Verification and Limitations

1. **Negotiation itself was verified live over HTTP between the real ENR validation server and the real EVO-Code headless server**, including the full request/response contract, revision persistence, backup/rollback, conflict ownership and cross-system behavior. This is not a mocked test.
2. **Token-level inference generation was not run for MiMo/Nemotron/Qwen3-Coder.** Production ENR (`127.0.0.1:28780`, PID `3242766`) was intentionally not disturbed; it currently reports MiMo loaded ready on CPU. The GPU was concurrently occupied by an external Ollama runner (~14 GiB of 16 GiB VRAM), so loading additional large models into an isolated ENR runtime to execute tool-calling generations was avoided to prevent interfering with production/shared GPU state.
3. **Qwen3-Coder** has no local GGUF under ENR model directories; the installed model is in Ollama inventory. ENR negotiation therefore verified the Qwen3-Coder model profile/context math (32768 and 131072 with runtime max change) and installed-model metadata (`context_length=262144`, capabilities `completion, tools`) rather than loading it into the native ENR runtime.
4. **ENR full test suite** has two GPU-only failures caused by external GPU memory pressure; they are outside configuration ownership and were not "fixed" by hiding failures. All configuration tests passed.
5. **Screenshots** for all four UI surfaces are provided under `/home/petr/git/enr-221126/config-validation-evidence/screenshots/`:
   - ENR Web: `enr_web/` (overview + context)
   - ENR RCP: `enr_rcp/` (9 tabs)
   - EVO-Code Web: `evocode_web/` (overview + context)
   - EVO-Code RCP: `evocode_rcp/` (10 tabs)
6. **No destructive Git operations** were performed; working-tree changes in both repositories were preserved.

---

## 8. Manual Reproduction Steps

1. Start isolated ENR validation server (do not use production `28780`):
   ```bash
   bash /tmp/opencode/run_enr_config_server.sh
   # API http://127.0.0.1:29781, Web http://127.0.0.1:29782
   ```
2. Start isolated EVO-Code headless server:
   ```bash
   bash /tmp/opencode/run_evocode_server.sh
   # http://127.0.0.1:29790, dcode.enr.endpoint=http://127.0.0.1:29781
   ```
3. Run the negotiation matrix and cross-surface verification:
   ```bash
   python3 /tmp/opencode/validate_config_matrix.py
   python3 /tmp/opencode/cross_surface_verify.py
   ```
   (These scripts write JSON/log evidence under `/tmp/opencode/config_validation_evidence/`; copies are in `/home/petr/git/enr-221126/config-validation-evidence/evidence/`.)
4. Query directly:
   ```bash
   curl -s -X POST http://127.0.0.1:29781/api/v1/config/negotiate \
     -H 'Content-Type: application/json' \
     -d '{"model":"mimo-oracle","requiredContext":32768,"reservedOutput":4096,"requiredCapabilities":["chat","streaming","tool_calling","reasoning"]}'
   curl -s -X POST http://127.0.0.1:29790/api/v1/config/negotiate \
     -H 'Content-Type: application/json' \
     -d '{"model":"mimo-oracle","requiredContext":32768,"reservedOutput":4096,"requiredCapabilities":["chat","streaming","tool_calling","reasoning"]}'
   ```
5. Verify conflict behavior with stale revisions on both `/api/v1/config/save` endpoints; expect HTTP 409 `CONFLICT` and no overwrite.
6. Open the UI surfaces:
   - ENR Web: `http://127.0.0.1:29782/config.html`
   - ENR RCP: `ai.enr.rcp.EnrConfigurationApp --api http://127.0.0.1:29781`
   - EVO-Code Web: `http://127.0.0.1:29790/config.html`
   - EVO-Code RCP: Eclipse view `EVO-Code Configuration` in the DCode perspective or standalone `eu.kalafatic.dcode.ui.views.EvoCodeConfigurationPanel http://127.0.0.1:29790 <output-dir>`.

---

## 9. Classification

- **IMPLEMENTED:** ENR-owned negotiation endpoint and allocation logic; EVO-Code negotiation client/adjudication; independent persistence/configuration for both systems; 409 revision conflict handling; UI negotiation preview and diagnostics in Web/RCP.
- **VERIFIED:** Live HTTP negotiation matrix for MiMo, Nemotron, Qwen3-Coder 32K/128K, Llama, Gemma and unknown model; ENR runtime-max save/rollback ownership test; cross-surface persistence/refresh; installed-model metadata; build and configuration tests.
- **PARTIALLY VERIFIED:** Full ENR reactor test run has two unrelated GPU-only failures under external VRAM pressure; ENR configuration tests and all non-GPU modules pass.
- **NOT VERIFIED:** Token-level generation/tool invocation against MiMo/Nemotron/Qwen3-Coder; Qwen3-Coder native ENR load (no local GGUF; installed in Ollama inventory only).
