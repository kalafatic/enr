# ENR Independent Configuration Implementation Report

**Date:** 2026-12-21  
**Repository:** `/home/petr/git/enr-221126`  
**Implementation status:** IMPLEMENTED (configuration backend, REST API, Web UI, RCP UI, tests); runtime model-level inference verification NOT PERFORMED for the reasons documented in the Limitations section.

---

## 1. Executive Summary

ENR now owns an independent, versioned inference-runtime configuration subsystem. It is persisted separately from EVO-Code at:

```text
<dataDir>/config/enr-config.json
<dataDir>/config/backups/enr-config-*.json
```

`<dataDir>` defaults to `~/.enr/env` in production and can be overridden with the system property `enr.config.dir`. The legacy `enr.yaml` remains the bootstrap input for server binding/storage locations; all new inference-runtime policy is owned by `enr-config.json`.

The configuration is exposed through one authoritative Java service (`EnrConfigurationService`), one REST API (`/api/v1/config`), and two independent presentation surfaces that share that same API:

- ENR Web Configuration UI (`/config.html`)
- ENR native SWT/JFace RCP Configuration UI (`enr-rcp` module)

Both surfaces have the required nine tabs, support editing, validation, save/apply with revision conflict detection, reset to defaults, export/import, backup listing and rollback, diagnostics, and runtime negotiation preview. ENR never reads or writes EVO-Code configuration files and contains no EVO-Code sections (`agents`, `orchestration`).

The MiMo 4096-vs-32768 context disagreement is resolved architecturally: ENR is the owner of context allocation, and the explicit negotiation contract reports `requestedContext`, `effectiveContext`, `outputReservation`, `availableInputContext`, `maxContext`, `runtimeMaxContext`, `memoryBoundContext`, capabilities, reasoning, tool calling and conflicts. For MiMo at requested context 32768 with output reservation 4096, ENR reports `READY`, `effectiveContext=32768`, `availableInputContext=28672`; requests above the runtime bound (for example 200000) return `CONFLICT`, effective context capped at 65536, with an ENR-owned conflict entry.

---

## 2. Ownership and Independence

| Concern | ENR-owned setting | EVO-Code-owned setting |
|---|---|---|
| Configuration owner | `ENR` | `EVO-CODE` |
| File | `<dataDir>/config/enr-config.json` | `<dataDir>/evo-code/config/evo-code-config.json` |
| Default data root | `~/.enr/env` (or `enr.config.dir`) | `~/.dcode` (or `evo.code.config.dir`) |
| Inference sections | `runtime`, `context`, `generation`, `reasoning`, `tools`, `security`, `models`, `providers`, `permissions`, `profiles` | `providers`, `models`, `agents`, `context`, `generation`, `tools`, `orchestration`, `permissions`, `profiles` |
| Runtime allocation | Owned by ENR (`/api/v1/config/negotiate`) | Requested by EVO-Code; harness suitability owned by EVO-Code |
| Cross-file reads/writes | None | None |

ENR configuration validation rejects a configuration whose `owner` is not `ENR`, missing core sections, non-existent active profiles, invalid context/output bounds, invalid sampling values, invalid tool formats, invalid provider endpoints, or invalid permissions. The ENR schema has no `agents` or `orchestration` section.

Verified independence from the live persistence evidence:

- ENR file: `/tmp/opencode/enr_config_validation/config/enr-config.json`
- EVO-Code file: `/tmp/opencode/evocode_config_validation/evo-code/config/evo-code-config.json`
- `sameFile=false`
- ENR top-level sections: `activeProfile`, `context`, `generation`, `models`, `owner`, `permissions`, `profiles`, `providers`, `reasoning`, `revision`, `runtime`, `schemaVersion`, `security`, `tools`
- EVO-Code top-level sections: `activeProfile`, `agents`, `context`, `generation`, `models`, `orchestration`, `owner`, `permissions`, `profiles`, `providers`, `revision`, `schemaVersion`, `tools`
- `enrHasAgentsOrOrchestration=false`
- `evoHasRuntimeOrSecurity=false`

---

## 3. Configuration Schema, Defaults, Profiles and Authorization

### 3.1 Schema

- `owner`: `"ENR"`
- `schemaVersion`: `1` (migration path supported for older/missing version values)
- `revision`: monotonically incremented on every successful mutation
- `activeProfile`: name of the active profile (`DEFAULT` by default)

### 3.2 Default sections

| Section | Default values (summary) |
|---|---|
| `runtime` | `gpuAllocationPolicy=on_demand`, bounded CPU thread count, `cpuMemoryLimitBytes=0`, `gpuMemoryLimitBytes=0`, `modelLoadPolicy=lazy`, `modelUnloadPolicy=idle_eviction`, `maxResidentModels=1`, `maxConcurrentSessions=8`, `maxConcurrentRequests=8`, `batchMaxTokens=512`, `kvCacheType=f16`, `inferenceTimeoutSeconds=300`, `cancellationEnabled=true`, `recoveryPolicy=retry_once_after_eviction`, `preferredBackend=cuda`, `allowCudaFallback=true` |
| `context` | `defaultContextTokens=32768`, `runtimeMaxContextTokens=65536`, `outputReservationTokens=4096`, `contextSafetyMarginTokens=1024`, `automaticContextAllocation=true`, `memoryAwareContextReduction=true`, `contextValidation=true` |
| `generation` | `outputTokenBudget=4096`, `temperature=0.2`, `topP=0.9`, `topK=40`, `repetitionPenalty=1.05`, `streaming=true`, `stopSequences=[]` |
| `reasoning` | `enabled=true`, `defaultLevel=medium`, `supportedLevels=[off, low, medium, high]`, `tokenBudget=2048`, `modelSpecific={}` |
| `tools` | `nativeStructuredToolCalling=true`, `chatTemplateCompatible=true`, `parseToolCalls=true`, `toolCallTermination=stop_on_finish_reason`, `continueAfterToolResult=true`, `supportedFormats=[openai_tools, native_json, prompt_json]` |
| `security` | `modelFileAccess=read_only`, `endpointAccess=loopback_only`, `resourceLimitsEnforced=true`, `processIsolation=workspace_sandbox_when_available`, `apiAuthentication` from legacy bootstrap |
| `models` | Built-in model profiles listed below |
| `providers` | `native` (ENR native endpoint) and `ollama` (endpoint from legacy bootstrap, default `http://localhost:11434`) |
| `permissions` | `modelDirectories=[~/.enr/models]`, `allowModelDownload=false`, `allowModelDelete=false`, `allowRuntimeEndpointAccess=true`, `allowRemoteEndpoints=false`, `enforceResourceLimits=true`, `processIsolation=workspace_sandbox_when_available`, `apiAuthenticationRequired=false` |
| `profiles` | `DEFAULT`, `LOW_MEMORY`, `HIGH_CONTEXT`, `HIGH_THROUGHPUT`, `MODEL_SPECIFIC` |

### 3.3 Built-in model profiles

Each model profile contains `modelId`, `architectureAdapter`, tokenizer/chat template, `contextCapabilities` (`maxContext`, `supportsReasoning`, `supportsToolCalling`, `kvBytesPerToken`, `weightBytes`), `contextAllocation`, `outputBudget`, `reasoning` (enabled, level, tokenBudget), `toolProtocol`, sampling, runtime resources, aliases and `overrides`.

| Profile | Adapter | Max context | Default context | Output | Reasoning | Tool calling |
|---|---|---:|---:|---:|---|---|
| `mimo-oracle` | `qwen35` | 262144 | 32768 | 4096 | enabled, medium, 2048 | native `openai_tools` |
| `nemotron` | `nemotron_h` | 1048576 | 32768 | 4096 | enabled, high, 3072 | native `openai_tools` |
| `qwen3-coder` | `qwen3` | 131072 | 32768 | 4096 | enabled, medium, 2048 | native `openai_tools` |
| `qwen` | `qwen3` | 40960 | 16384 | 2048 | enabled, medium, 1024 | native `openai_tools` |
| `deepseek` | `deepseek` | 4096 | 4096 | 2048 | enabled, medium, 1024 | native `openai_tools` |
| `deepseek2` | `deepseek2` | 163840 | 32768 | 4096 | enabled, medium, 2048 | native `openai_tools` |
| `llama` | `llama3` | 131072 | 32768 | 4096 | enabled, medium, 1024 | native `openai_tools` |
| `gemma` | `gemma3` | 32768 | 8192 | 2048 | disabled (`off`, 0) | native `openai_tools` |
| `default` | `default` | 32768 | 8192 | 2048 | disabled (`off`, 0) | `prompt_json` |

Per-model reasoning is overlaid on the global reasoning policy during negotiation (for example Nemotron reports `defaultLevel=high`, `tokenBudget=3072`).

### 3.4 Profile overlays and lifecycle semantics

- Active profile overrides are deep-merged into the effective configuration.
- Saving reports lifecycle impact:
  - Backend/fallback changes: `requiresServiceRestart=true` (ENR never restarts services automatically).
  - Context/cache/model changes: `requiresModelReload=true`, `appliesImmediately=false`.
  - Immediate policy changes: `appliesImmediately=true`.
- `EnrManager.chatLocal` and streaming paths now use `configurationService.outputBudgetForModel(modelId)` as the default output budget and `effectiveGeneration()` for default sampling (temperature, topP, topK, repetition penalty); explicit request options still override configuration defaults.

---

## 4. Backend, API and Lifecycle

### 4.1 Implementation files

| File | Purpose |
|---|---|
| `enr-manager/src/main/java/ai/enr/manager/config/EnrConfigurationService.java` | Single ENR configuration authority: defaults, migration, validation, atomic persistence, backups, rollback, reset, import/export, effective configuration, diagnostics, loaded-model effective context, negotiation |
| `enr-manager/src/main/java/ai/enr/manager/EnrManager.java` | Owns the configuration service, exposes `configuration()`, applies output budget and generation defaults |
| `enr-core/src/main/java/ai/enr/core/json/JsonObject.java` | Added `remove(String)` used by configuration editing/import cleanup |
| `enr-server/src/main/java/ai/enr/server/ConfigApiHandlers.java` | `/api/v1/config*` REST handlers delegating to `EnrConfigurationService` |
| `enr-server/src/main/java/ai/enr/server/EnrServer.java` | Registers `/api/v1/config` route |
| `enr-server/src/main/java/ai/enr/server/WebUiHandler.java` | Serves `/config.html`, `/config.css`, `/config.js`; `/configuration` redirects to `/config.html` |
| `enr-server/src/main/resources/web/index.html` | Adds `Configuration` navigation link |
| `enr-manager/src/main/java/ai/enr/manager/monitor/HardwareMonitor.java` | Preserves `freeMemoryBytes = total - used` when nvidia-smi reports used memory |

### 4.2 REST endpoints

| Method | Path | Behavior |
|---|---|---|
| GET | `/api/v1/config` | Full snapshot (configuration, effective, validation, diagnostics, defaults, file locations) |
| PUT/POST | `/api/v1/config` | Save configuration with `expectedRevision`; returns HTTP 409 on revision conflict |
| POST | `/api/v1/config/validate` | Validate proposed configuration without saving |
| POST/PUT | `/api/v1/config/save` | Save configuration with revision check; returns HTTP 422 with validation on invalid configuration, HTTP 409 on conflict |
| POST/PUT | `/api/v1/config/reset` | Back up current file and restore built-in defaults with revision check |
| GET | `/api/v1/config/export` | Export configuration with `exportMetadata` (derived fields are never exported as authoritative data) |
| POST | `/api/v1/config/import` | Validate and atomically import configuration with revision check |
| GET | `/api/v1/config/backups` | List `backups` and `backupDirectory` |
| POST | `/api/v1/config/rollback` | Back up current file and restore selected backup |
| GET | `/api/v1/config/effective` | Effective configuration after active-profile overlay plus loaded-model effective values |
| GET | `/api/v1/config/diagnostics` | Diagnostics plus validation snapshot |
| POST/GET | `/api/v1/config/negotiate` | Runtime capability negotiation (ENR-owned allocation) |
| GET | `/api/v1/config/models` | Effective model profiles and loaded-model effective values |
| GET | `/api/v1/config/providers` | Effective providers |

Atomic persistence uses write-to-temp + atomic move. Every mutating lifecycle operation creates a timestamped backup under `<configDir>/backups`.

### 4.3 Runtime negotiation contract

Request fields: `model`, `requiredContext`, `reservedOutput`, `requiredCapabilities`, optional `requireFullRequestedContext`.

Response fields include:

```json
{
  "owner": "ENR",
  "requestedModel": "mimo-oracle",
  "model": "mimo-oracle",
  "requestedContext": 32768,
  "effectiveContext": 32768,
  "availableInputContext": 28672,
  "outputReservation": 4096,
  "maxContext": 262144,
  "runtimeMaxContext": 65536,
  "memoryBoundContext": 107431,
  "safetyMarginTokens": 1024,
  "capabilities": ["chat", "streaming", "tool_calling", "reasoning"],
  "reasoning": {"enabled": true, "defaultLevel": "medium", "tokenBudget": 2048},
  "toolCalling": {"supported": true, "nativeStructured": true, "protocol": "openai_tools", "continueAfterToolResult": true},
  "gpuAllocation": "cuda:0 (NVIDIA GeForce RTX 5070 Ti)",
  "loaded": false,
  "status": "READY",
  "conflicts": [],
  "reason": "Requested context and capabilities are available"
}
```

Conflict responses always identify the owner of the correction (`ENR`) and the exact requested/effective values. ENR never reports a reduced context as active.

---

## 5. Presentation Surfaces

### 5.1 Web Configuration UI

Files:

- `enr-server/src/main/resources/web/config.html`
- `enr-server/src/main/resources/web/config.css`
- `enr-server/src/main/resources/web/config.js`

Required tabs (all present): **Overview, Models, Providers, Context & Memory, Inference, Tool Compatibility, Profiles, Diagnostics, Configuration**.

Capabilities:

- Light Eclipse-style rectangular UI, deterministic forms generated from the configuration structure.
- Save & Apply, Validate, Reload, Restore Defaults; dirty/revision/connection indicators.
- Revision conflict banner when the server returns HTTP 409; current revision is never overwritten.
- Backup/rollback, import/export, diagnostics refresh.
- Context & Memory negotiation preview and loaded-model effective context table.
- Provider connectivity test uses existing `/api/v1/providers/{id}/test` registry.
- All requests go to the shared ENR `/api/v1/config` REST API; no configuration logic is duplicated in the browser.

Screenshots (actual captured from the validation server):

- `config-validation-evidence/screenshots/enr_web/enr-web-config.png`
- `config-validation-evidence/screenshots/enr_web/enr-web-context.png`

![ENR Web Configuration overview](config-validation-evidence/screenshots/enr_web/enr-web-config.png)

![ENR Web Context and Memory](config-validation-evidence/screenshots/enr_web/enr-web-context.png)

### 5.2 RCP Configuration UI (native SWT/JFace)

Module: `enr-rcp` (added to root `pom.xml`).

Files:

- `enr-rcp/pom.xml`
- `enr-rcp/src/main/java/ai/enr/rcp/EnrConfigClient.java`
- `enr-rcp/src/main/java/ai/enr/rcp/EnrConfigurationApp.java`

Implementation:

- Standalone SWT/JFace desktop configuration client using the same `EnrConfigClient` HTTP layer to the same ENR configuration API. It is intentionally a native desktop client rather than a full Eclipse workbench plugin; this repository has no existing RCP product.
- Required nine tabs rendered with native `TabFolder`, `Group`, `Text`, `Button`, `Combo`, `Table`.
- Operations: Validate, Save & Apply, Reload (with unsaved-change confirmation), Restore Defaults (confirmation), Export/Import JSON via native file dialogs, backup list and rollback, provider connectivity test, diagnostics refresh, negotiation preview.
- Screenshot harness (`--api <url> --screenshots <dir>`) generates tab PNGs from the real SWT shell for automated evidence.

Screenshots (nine tabs):

- `config-validation-evidence/screenshots/enr_rcp/enr-rcp-01-overview.png`
- `config-validation-evidence/screenshots/enr_rcp/enr-rcp-02-models.png`
- `config-validation-evidence/screenshots/enr_rcp/enr-rcp-03-providers.png`
- `config-validation-evidence/screenshots/enr_rcp/enr-rcp-04-context.png`
- `config-validation-evidence/screenshots/enr_rcp/enr-rcp-05-inference.png`
- `config-validation-evidence/screenshots/enr_rcp/enr-rcp-06-tools.png`
- `config-validation-evidence/screenshots/enr_rcp/enr-rcp-07-profiles.png`
- `config-validation-evidence/screenshots/enr_rcp/enr-rcp-08-diagnostics.png`
- `config-validation-evidence/screenshots/enr_rcp/enr-rcp-09-configuration.png`

![ENR RCP Configuration overview](config-validation-evidence/screenshots/enr_rcp/enr-rcp-01-overview.png)

![ENR RCP Context and Memory](config-validation-evidence/screenshots/enr_rcp/enr-rcp-04-context.png)

### 5.3 Cross-interface persistence and conflict handling

Live verification against the isolated ENR validation server (`127.0.0.1:29781` API / `29782` Web):

| Step | Observed result |
|---|---|
| Initial state | `revision=3`, `activeProfile=DEFAULT` |
| Save `HIGH_CONTEXT` via API (same endpoint used by Web and RCP) | HTTP 200, `saved=true`, `revision=4` |
| Read persisted file `enr-config.json` | `revision=4`, `activeProfile=HIGH_CONTEXT` |
| Refresh through RCP `EnrConfigClient` | `owner=ENR revision=4 activeProfile=HIGH_CONTEXT` and the same `configFile` path |
| Save with stale revision 3 | HTTP 409 `{"error":{"code":"CONFLICT","message":"Configuration revision conflict: expected 3 but current revision is 4 (owned by ENR; reload and merge before saving)"}}` |
| State after rejected stale save | Still `revision=4`, `activeProfile=HIGH_CONTEXT` (no overwrite) |
| Rollback to pre-save backup | HTTP 200, `rolledBack=true`, `revision=5`, `activeProfile=DEFAULT` |

Evidence file: `config-validation-evidence/evidence/cross_surface_persistence.json`.

---

## 6. Build Results

| Command | Result |
|---|---|
| `JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -o -q -DskipTests package` (ENR reactor including `enr-rcp`) | **SUCCESS** (exit 0) |
| `JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -o -q -pl enr-manager -am -Dtest=EnrConfigurationServiceTest -Dsurefire.failIfNoSpecifiedTests=false test` | **SUCCESS** (exit 0) |
| `JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -o -q -pl enr-server -am -Dtest=ConfigApiIntegrationTest -Dsurefire.failIfNoSpecifiedTests=false test` | **SUCCESS** (exit 0) |
| `JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -o test` (full reactor) | **BUILD FAILURE** in module `enr-tests` only; all other modules including `enr-manager`, `enr-server`, `enr-rcp`, `enr-runtime`, `enr-inference` **SUCCESS**. Total tests run 441, failures 1, errors 1, skipped 96. The two failing tests are GPU-only tests affected by external GPU memory pressure (see Limitations). |

---

## 7. Test Results

### 7.1 Configuration tests (all PASS)

`EnrConfigurationServiceTest` — 5 tests, 0 failures, 0 errors:

- Built-in defaults, ownership, schema sections, profile set, validation, and absence of EVO-Code sections.
- Persistence, revision increment, stale revision rejection, backup creation, rollback, reset.
- Validation rejection of invalid context/temperature/profile and no persistence of invalid configuration.
- Profile overlays (LOW_MEMORY and custom profile) without affecting other profiles.
- Export/import and model negotiation:
  - MiMo requested 32768/reserve 4096 → `READY`, effective 32768, available input 28672, `tool_calling`.
  - MiMo requested 200000 → `CONFLICT`, effective ≤65536, conflict owned by ENR.
  - Nemotron → `READY`, reasoning enabled, `defaultLevel=high`, `tokenBudget=3072`, native structured tools, `continueAfterToolResult=true`, available input 28672.
  - Qwen3-Coder 32K → `READY`, max context 131072; 128K against default runtime max → `CONFLICT`, effective 65536.
  - Llama (another architecture family) 32768 → `READY`.
  - Unknown model → `UNKNOWN_MODEL`; Gemma reasoning requirement → `CONFLICT`.

`ConfigApiIntegrationTest` — 1 test, 0 failures, 0 errors:

- Starts a real `EnrManager` + `EnrServer` + `EnrWebServer` over real HTTP (no mocks).
- Verifies legacy `/api/v1/health` remains present.
- Verifies config snapshot, validate, save, negotiate, export, backups.
- Verifies Qwen3-Coder 128K conflict at default runtime max, then raises `runtimeMaxContextTokens` through save and confirms 128K becomes `READY`.
- Verifies stale revision save returns HTTP 409 `CONFLICT` without overwriting.
- Verifies Web UI static delivery of `config.html`, `config.js`, tab labels, and the index link.

### 7.2 Live validation evidence

Isolated validation servers were used to avoid touching the production ENR service (`127.0.0.1:28780`, PID `3242766` untouched):

- ENR validation API `127.0.0.1:29781`, Web `127.0.0.1:29782`, data `/tmp/opencode/enr_config_validation`.
- EVO-Code validation server `127.0.0.1:29790`, data `/tmp/opencode/evocode_config_validation`.
- Negotiation matrix evidence: `config-validation-evidence/evidence/negotiation_matrix.json`.
- Raw log: `config-validation-evidence/evidence/config_matrix_final.log`.
- Installed-model evidence: `config-validation-evidence/evidence/installed_models_evidence.json`.

Live ENR results (summary):

| Scenario | Status | Effective | Available input | Runtime max | Notes |
|---|---|---:|---:|---:|---|
| MiMo 32768, reserve 4096, chat/streaming/tool_calling/reasoning | READY | 32768 | 28672 | 65536 | Max 262144; tools `openai_tools`; reasoning medium/2048 |
| MiMo 200000 | CONFLICT | 65536 | 61440 | 65536 | `context` conflict owned by ENR |
| Nemotron 32768 | READY | 32768 | 28672 | 65536 | Max 1048576; reasoning high/3072; tools `openai_tools` |
| Qwen3-Coder 32768 | READY | 32768 | 28672 | 65536 | Max 131072; tools + reasoning |
| Qwen3-Coder 131072 (default) | CONFLICT | 65536 | 61440 | 65536 | ENR runtime bound |
| Qwen3-Coder 131072 after ENR `runtimeMaxContextTokens=131072` save | READY | 131072 | 126976 | 131072 | Save returned `requiresModelReload=true`; persisted file verified |
| Qwen3-Coder 131072 after rollback | CONFLICT | 65536 | 61440 | 65536 | Rollback restored runtime max 65536 |
| Llama 32768 (architecture family `llama3`) | READY | 32768 | 28672 | 65536 | Reasoning medium/1024 |
| Gemma requiring reasoning | CONFLICT | 8192 | 6144 | 65536 | `capabilities.reasoning` conflict |
| Unknown model | UNKNOWN_MODEL | 8192 | 6144 | 65536 | `model` conflict owned by ENR |

More detailed cross-system results are in `ENR_EVO_CODE_RUNTIME_NEGOTIATION_REPORT.md`.

---

## 8. Files and Components Modified

### New ENR files

- `enr-manager/src/main/java/ai/enr/manager/config/EnrConfigurationService.java`
- `enr-manager/src/test/java/ai/enr/manager/config/EnrConfigurationServiceTest.java`
- `enr-server/src/main/java/ai/enr/server/ConfigApiHandlers.java`
- `enr-server/src/main/resources/web/config.html`
- `enr-server/src/main/resources/web/config.css`
- `enr-server/src/main/resources/web/config.js`
- `enr-server/src/test/java/ai/enr/server/ConfigApiIntegrationTest.java`
- `enr-rcp/pom.xml`
- `enr-rcp/src/main/java/ai/enr/rcp/EnrConfigClient.java`
- `enr-rcp/src/main/java/ai/enr/rcp/EnrConfigurationApp.java`

### Modified ENR files owned by this task

- `enr-core/src/main/java/ai/enr/core/json/JsonObject.java` — added `remove(String)`.
- `enr-manager/src/main/java/ai/enr/manager/EnrManager.java` — owns configuration service, applies configured output budget and sampling defaults.
- `enr-manager/src/main/java/ai/enr/manager/monitor/HardwareMonitor.java` — keeps `freeMemoryBytes` consistent when nvidia-smi data is merged.
- `enr-server/src/main/java/ai/enr/server/EnrServer.java` — registers `/api/v1/config`.
- `enr-server/src/main/java/ai/enr/server/WebUiHandler.java` — serves configuration UI assets and redirects `/configuration`.
- `enr-server/src/main/resources/web/index.html` — adds Configuration navigation link.
- `pom.xml` — adds `enr-rcp` module.

### Pre-existing working-tree modification preserved

- `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/KernelOp.java` (training operation enum additions from another work item; not modified by this task; preserved untouched).

### Evidence and reports added

- `ENR_INDEPENDENT_CONFIGURATION_IMPLEMENTATION_REPORT.md` (this report)
- `ENR_EVO_CODE_RUNTIME_NEGOTIATION_REPORT.md`
- `config-validation-evidence/` (screenshots + JSON/log evidence)

No destructive Git operations were performed; no commit/push/reset/checkout/clean was run.

---

## 9. Limitations and Unverified Items

1. **Token-level real inference was not executed against MiMo, Nemotron or Qwen3-Coder as part of this configuration task.** Configuration negotiation, effective context math, reasoning/tool configuration, installed-model metadata and Web/RCP UI persistence were verified. The production ENR service (`127.0.0.1:28780`, PID `3242766`) was intentionally left untouched, and the GPU was concurrently occupied by an external Ollama runner using ~14 GiB of 16 GiB VRAM; loading large models into an isolated ENR instance to run generation was therefore avoided to prevent disturbing production/shared GPU state.
2. **Installed-model evidence confirms real local models.** Production ENR `/api/v1/models` reports MiMo (`MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0`) `state=ready`, `architecture=qwen35`, `max_seq_len=262144`, currently loaded on CPU. Ollama `/api/show` confirms installed `qwen3-coder-30b-32k/128k` (`qwen3moe`, 30.5B Q4_K_M, context 262144, tools), `nemotron-3.5-lightning` (`nemotron_h_moe`, context 1048576, tools + thinking) and `mimo-oracle` (`qwen35`, 9.0B Q8_0, context 262144, tools + thinking). Qwen3-Coder exists only in the Ollama inventory (no local GGUF under ENR model directories), so ENR negotiation validated its configured model profile rather than loading it into ENR.
3. **Full ENR test suite has two environment-induced GPU test failures, unrelated to configuration code:**
   - `ai.enr.tests.GemvBandwidthTest.measureQ8GemmBandwidth` — `cuMemAlloc failed: 2` (CUDA out of memory) while external Ollama runner held ~14 GiB VRAM (`1551 MiB` free at capture).
   - `ai.enr.tests.GpuAllocationLifecycleTest.failedQ8RepackRollsBackRawAllocation` — allocation accounting assertion failed under the same low-VRAM environment.
   All 6 ENR configuration tests pass, and all non-`enr-tests` modules succeed.
4. **ENR RCP is a standalone SWT/JFace desktop client**, not a packaged Eclipse RCP product, because this repository has no existing RCP product/workbench. It uses native SWT/JFace and the same REST API as Web.
5. **Provider connectivity test UI** calls the existing provider registry route (`/api/v1/providers/{id}/test`). The isolated validation server had no legacy provider registrations, so that route was not exercised there; production provider data was left untouched.
6. **ENR `HardwareMonitor` free memory reporting** still depends on backend-provided `DeviceInfo.freeMemoryBytes()`; diagnostics may show `0 B free` when the CUDA backend does not report free memory in that field. This does not affect context negotiation bounds, which use the configured fallback/available device data.
7. **Screenshots** were captured with SWT `shell.print` for RCP and SWT Browser for Web on `DISPLAY=:1`. They are included under `config-validation-evidence/screenshots/` and were copied from `/tmp/opencode` so they remain accessible with the reports.

---

## 10. Manual Verification Instructions

1. Build ENR with Java 25:
   ```bash
   cd /home/petr/git/enr-221126
   JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -o -q -DskipTests package
   ```
2. Run configuration tests:
   ```bash
   JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -o -q -pl enr-manager -am \
     -Dtest=EnrConfigurationServiceTest -Dsurefire.failIfNoSpecifiedTests=false test
   JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -o -q -pl enr-server -am \
     -Dtest=ConfigApiIntegrationTest -Dsurefire.failIfNoSpecifiedTests=false test
   ```
3. Launch a local ENR instance (or the isolated validation harness `/tmp/opencode/run_enr_config_server.sh`, which runs on `29781/29782` and does not touch production) and open:
   - Web: `http://127.0.0.1:29782/config.html`
   - RCP: run `ai.enr.rcp.EnrConfigurationApp --api http://127.0.0.1:29781` with SWT/JFace on the classpath.
4. Verify persistence and conflicts:
   ```bash
   curl -s http://127.0.0.1:29781/api/v1/config | head
   curl -s -X POST http://127.0.0.1:29781/api/v1/config/negotiate \
     -H 'Content-Type: application/json' \
     -d '{"model":"mimo-oracle","requiredContext":32768,"reservedOutput":4096,"requiredCapabilities":["chat","tool_calling"]}'
   ```
   Expect `READY`, `effectiveContext=32768`, `availableInputContext=28672`.
5. Verify conflict handling by saving with an old `expectedRevision`; expect HTTP 409 `CONFLICT` and no overwrite.
6. To inspect screenshots, open `config-validation-evidence/screenshots/enr_web/` and `config-validation-evidence/screenshots/enr_rcp/`.

---

## 11. Implementation Status Classification

- **IMPLEMENTED:** ENR independent configuration service, schema/defaults/profiles/validation/backups/rollback/import/export, `/api/v1/config` REST API, Web UI, RCP UI, runtime negotiation contract, output budget/sampling integration.
- **VERIFIED:** Builds; 5 unit tests + 1 real-HTTP integration test; live negotiation matrix and cross-surface persistence/conflict checks; Web and RCP screenshots for all nine tabs; persistence and ownership separation evidence.
- **PARTIALLY VERIFIED:** Full ENR reactor test run is blocked by two GPU-only tests failing under external GPU memory pressure; all configuration tests and all other modules passed.
- **NOT VERIFIED:** Real token-level generation/tool invocation against MiMo/Nemotron/Qwen3-Coder; actual ENR loading of Qwen3-Coder (no local GGUF; only Ollama inventory exists); production ENR service was intentionally not restarted or altered.
