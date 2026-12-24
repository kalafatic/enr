# ENR — Ollama Model Adoption and Migration Report

**Date:** 2026-12-22  
**Repository:** `/home/petr/git/enr-221126`  
**Implementation status:** IMPLEMENTED and VERIFIED with deterministic mocked-Ollama tests, real HTTP API/Web tests, and a real isolated Ollama process integration test. A real isolated `MOVE_AFTER_VERIFICATION` migration completed successfully end-to-end (see §9). Production Ollama and production ENR were not modified.

---

## 1. Executive Summary

ENR now provides a native, transactional workflow for adopting already-downloaded Ollama models without downloading them again:

```text
Discover → Unload Ollama → Import into ENR → Register → Validate → Delete from Ollama (MOVE) / Retain Ollama (COPY_ONLY)
```

The feature is implemented as a reusable backend subsystem under `ai.enr.manager.migration` and exposed through:

- ENR REST API: `/api/v1/models/ollama*`
- ENR Web UI: **Import from Ollama…** in the Models page
- ENR RCP UI: **Import from Ollama…** dialog in the Models tab, plus migration report display and recovery action

The operation is controlled by an explicit persistent state machine with all required states and failure states. Every transition is atomically written to a migration journal under `<dataDir>/model-migrations/<migration-id>.json`. The original Ollama model is deleted through Ollama's exact-tag `DELETE /api/delete` API only after ENR has imported, hash-verified, registered, compatibility-validated, loaded, run deterministic native inference, unloaded cleanly with VRAM release verification, and verified registration/accessibility. Any failure before validation preserves the original Ollama model and rolls back only artifacts created by the failed migration. Ollama deletion failure preserves the successfully imported ENR model and reports `FAILED_OLLAMA_DELETE`.

---

## 2. Architecture and Design Decisions

### 2.1 Reuse of existing ENR architecture

| Existing component | Reused for |
|---|---|
| `ModelStore` | ENR-owned model storage and manifest registration; extended with `managedModels()`, `findManaged()`, `findManagedByDigest()` and safe `registerImportedArtifact(...)` |
| `EnrManager` | Single facade; owns and exposes `migrations()` coordinator; closes it with manager shutdown |
| `GgufInspector` | Existing GGUF validation/metadata parsing; extended with `tensor_types`, `matrix_weight_types` and `unsupported_tensor_types` |
| `ModelIntrospector` / `ArchitectureRegistry` / `ArchitectureAdapter` / `ExecutionPlanner` | Architecture recognition, adapter resolution, required capability and execution-plan validation |
| `EnrRuntime` / `ModelManager` / `ModelInstance` | Explicit native load, deterministic inference, unload, closed state and VRAM accounting |
| `EnrConfig` | Existing `modelsDir`, `dataDir`, `preferredBackend`, `allowCudaFallback` and `modelProviders[ollama.endpoint]` settings |
| Existing Web SPA and RCP client | Web UI uses `/api/v1/models/ollama*`; RCP uses shared `EnrConfigClient` HTTP methods |

No parallel model registry, storage manager, inference engine or configuration system was introduced.

### 2.2 Import strategy decision

The safe strategy selected is **copy into ENR-owned storage**:

- Ollama's blobs are content-addressed and shared between tags; Ollama owns manifest/blob lifecycle and garbage collection.
- Zero-copy adoption or symlinks would couple ENR model deletion/lifecycle to Ollama's internal storage semantics and can break when shared blobs or tags change.
- Therefore ENR copies the GGUF blob into `<modelsDir>/<enr-model-id>/<enr-model-id>.gguf`, verifies source and destination SHA-256, and registers through the existing `ModelStore` manifest mechanism.
- No symlink is created.
- The original Ollama blob is never modified or directly deleted by ENR. Ollama itself manages shared blob references when `DELETE /api/delete` is called for the exact selected tag.

### 2.3 Dedicated Ollama integration

A dedicated `OllamaApiClient` handles only Ollama's supported local HTTP API and never stops the Ollama daemon. Artifact discovery is a separate read-only `OllamaArtifactResolver` that parses Ollama manifests and resolves blobs without assuming that the model name maps to a GGUF filename.

---

## 3. Added and Modified Files

### New production files

| File | Responsibility |
|---|---|
| `enr-manager/src/main/java/ai/enr/manager/migration/MigrationState.java` | Complete explicit state enum (12 workflow states + 8 failure states) |
| `enr-manager/src/main/java/ai/enr/manager/migration/ModelMigrationJournalEntry.java` | Durable journal record with required identity, hashes, paths, mode, state, errors, timestamps, history, compatibility, runtime validation, report and rollback details |
| `enr-manager/src/main/java/ai/enr/manager/migration/ModelMigrationJournal.java` | Atomic per-migration journal persistence under `<dataDir>/model-migrations/`, reload on restart, completed/active lookups |
| `enr-manager/src/main/java/ai/enr/manager/migration/OllamaApiClient.java` | Ollama HTTP integration: `/api/tags`, `/api/show`, `/api/ps`, unload via `/api/generate` with `keep_alive: 0`, exact tag `/api/delete`, deletion verification |
| `enr-manager/src/main/java/ai/enr/manager/migration/OllamaArtifactResolver.java` | Manifest path resolution, manifest/layer inspection, blob resolution, GGUF metadata, layout support classification |
| `enr-manager/src/main/java/ai/enr/manager/migration/ModelCompatibilityValidator.java` | GGUF metadata validation, ArchitectureRegistry/adapter/ExecutionPlan validation, tensor type and CUDA quantization compatibility, FULL_GPU/PARTIAL_GPU/CPU_FALLBACK classification |
| `enr-manager/src/main/java/ai/enr/manager/migration/OllamaModelDiscoveryService.java` | Discovery view for UI: installed models, size, architecture, parameters, quantization, context, running state, ENR registration state, compatibility and migratability |
| `enr-manager/src/main/java/ai/enr/manager/migration/ModelMigrationCoordinator.java` | Transactional state machine, copy/hash/register/validate/delete/rollback/recovery, deterministic inference validation, post-delete checks |
| `enr-server/src/main/java/ai/enr/server/ModelMigrationApiHandlers.java` | REST endpoints under `/api/v1/models/ollama` |
| `enr-tests/src/test/java/ai/enr/tests/migration/FakeOllamaServer.java` | Deterministic fake Ollama HTTP API + real temporary manifest/blob filesystem layout |
| `enr-tests/src/test/java/ai/enr/tests/migration/OllamaMigrationTest.java` | 18 deterministic migration state/failure/recovery tests |
| `enr-tests/src/test/java/ai/enr/tests/migration/OllamaMigrationApiAndWebTest.java` | Real ENR HTTP server/Web static API + discovery/import/progress/recovery test |
| `enr-tests/src/test/java/ai/enr/tests/migration/OllamaIsolatedIntegrationTest.java` | Optional real isolated Ollama process integration test (separate port/models dir, GPU disabled) |

### Modified files

| File | Change |
|---|---|
| `enr-manager/src/main/java/ai/enr/manager/EnrManager.java` | Creates, exposes and closes `ModelMigrationCoordinator` |
| `enr-manager/src/main/java/ai/enr/manager/store/GgufInspector.java` | Adds complete tensor type summary, matrix-weight type summary and unsupported type detection; IQ4_NL/BF16 labels |
| `enr-manager/src/main/java/ai/enr/manager/store/ModelStore.java` | Adds managed-model queries and safe no-overwrite `registerImportedArtifact(...)` with digest/size verification, GGUF inspection and cleanup of only created artifacts |
| `enr-server/src/main/java/ai/enr/server/EnrServer.java` | Registers `/api/v1/models/ollama` migration API route |
| `enr-server/src/main/resources/web/app.js` | Web Models UI: **Import from Ollama…** action, discovery table, mode selection, confirmation, progress/stage journal, final report, migration history/recovery |
| `enr-server/src/main/resources/web/style.css` | Rectangular migration table/dialog/progress styling consistent with existing ENR UI |
| `enr-rcp/src/main/java/ai/enr/rcp/EnrConfigClient.java` | Discovery/import/poll/list/recover client methods |
| `enr-rcp/src/main/java/ai/enr/rcp/EnrConfigurationApp.java` | RCP Models tab **Import from Ollama…** action and modal SWT/JFace dialog with discovery table, policies, confirmation, stage progress, final report, recovery and screenshot support |

### Evidence and report files

- `ENR_OLLAMA_MODEL_ADOPTION_REPORT.md` (this report)
- `enr-ollama-adoption-evidence/screenshots/web/`
- `enr-ollama-adoption-evidence/screenshots/rcp/`
- `enr-ollama-adoption-evidence/evidence/` (live journals, migration API state, isolated Ollama state)

No destructive Git operations were performed; no add/commit/push/reset/clean was run.

---

## 4. Ollama API Operations

All operations use the configured local Ollama endpoint (`modelProviders["ollama.endpoint"]`, default `http://localhost:11434`).

| Operation | HTTP API | Implementation |
|---|---|---|
| List installed models | `GET /api/tags` | `OllamaApiClient.listInstalled()` parses name/tag, size, digest, modified_at, details (family, parameter size, quantization, context length) and capabilities |
| Inspect model metadata | `POST /api/show` | `OllamaApiClient.show()` returns template, parameters, system, modelfile, details and model_info; exercised by test |
| List running models | `GET /api/ps` | `OllamaApiClient.listRunning()` and `isRunning()` |
| Unload selected model | `POST /api/generate` with `{"model": tag, "keep_alive": 0, "stream": false}` | `OllamaApiClient.unload()` sends the supported unload request only for the selected model, then polls `/api/ps` and fails if still listed; no-op if already not running |
| Delete exact model tag | `DELETE /api/delete` with `{"model": exactSelectedTag}` | `OllamaApiClient.delete()` sends the exact selected tag, then `verifyDeleted()` confirms it is absent from `/api/tags` |
| Verify deletion / reachability | `GET /api/tags`, `GET /api/version` | `verifyDeleted()`, `ping()`; other models' names/digests are compared before/after deletion |
| Service lifecycle | — | Ollama daemon is never stopped or restarted |
| Filesystem mutation | — | Production code never writes manifests or deletes blobs; only read-only manifest/blob resolution |

---

## 5. Artifact Discovery Implementation

`OllamaArtifactResolver` implements read-only manifest and blob discovery:

### 5.1 Manifest path resolution

Ollama references are mapped to manifests without assuming a GGUF filename:

```text
model[:tag]                    -> registry.ollama.ai/library/model/tag
namespace/model[:tag]          -> registry.ollama.ai/namespace/model/tag
host[:port]/namespace/model[:tag] -> host[:port]/namespace/model/tag
```

Missing tags resolve to `latest`. Candidate roots are the configured `ollamaModelsDir` and, when the configured path is the default user location, the standard system location `/usr/share/ollama/.ollama/models` and `OLLAMA_MODELS` if set. The resolver checks all candidates and parses the first existing manifest.

### 5.2 Manifest layer analysis

The manifest `layers` array is parsed and every layer is categorized:

- `MODEL` — `application/vnd.ollama.image.model` weight layer
- `ADAPTER` — adapter layers
- `PROJECTOR` — projector layers
- `TEMPLATE`, `PARAMETERS`, `SYSTEM`, `LICENSE` — model metadata components
- `METADATA` — container image config / manifest list / distribution manifest metadata layers
- `OTHER` — any unrecognized layer type

The resolved artifact JSON records each layer's media type, digest, size, `from` field, category, blob path and presence. Components are grouped under `components`.

A model is considered a **standalone GGUF** only when:

- exactly one `MODEL` layer exists
- no `ADAPTER` layer exists
- no `PROJECTOR` layer exists
- no `OTHER` unrecognized layer exists

Otherwise the status is `UNSUPPORTED_MODEL_LAYOUT` with a precise reason listing the offending components (for example `1 projector layer(s)` or `2 model weight layers (multi-part GGUF is not supported)`). Adapters, projectors and additional model weight components are never silently discarded.

The single model layer blob is resolved as `<root>/blobs/sha256-<digest>`, verified to exist, size-checked against the manifest layer size, and inspected with the existing `GgufInspector` (architecture, parameter count, quantization/file type, context length and extended tensor type maps). For unsupported multi-component layouts, metadata is still extracted for display where possible, while the layout remains rejected.

---

## 6. Migration State Machine and Journal

### 6.1 States

Workflow states:

```text
DISCOVERING → DISCOVERED → UNLOADING_OLLAMA → OLLAMA_UNLOADED →
IMPORTING → IMPORTED → REGISTERING → REGISTERED →
VALIDATING → VALIDATED → DELETING_OLLAMA → COMPLETED
```

Failure states:

```text
FAILED_DISCOVERY
FAILED_UNLOAD
FAILED_IMPORT
FAILED_INTEGRITY
FAILED_REGISTRATION
FAILED_VALIDATION
FAILED_OLLAMA_DELETE
ROLLBACK_REQUIRED
```

`COPY_ONLY` follows the same states through `VALIDATED`, then completes without `DELETING_OLLAMA` and with `ollama_deleted=false`.

### 6.2 Journal contents

One JSON file per migration is persisted under `<dataDir>/model-migrations/<id>.json` using temporary-file write plus atomic move. Every transition is persisted before the next step executes. Journal fields include:

- `id` / `migration_id`
- `ollama_model` (authoritative installed tag)
- `mode` (`MOVE_AFTER_VERIFICATION` default or `COPY_ONLY`)
- `state`, `detail`, `error`, `progress`
- `source_artifact` (manifest path, manifest SHA-256, blob path, layer/component breakdown, GGUF metadata, Ollama tag digest, original size/modified/family/quantization, running state and other running models)
- `source_sha256`, `source_size_bytes`
- `enr_model_id`, `enr_target_path`, `staged_path`
- `destination_sha256`, `destination_size_bytes`
- `compatibility`, `runtime_validation`, `report`, `rollback`
- `created_enr_registration`, `ollama_unloaded`, `ollama_deleted`
- `created_at`, `updated_at`, full `history` array of `{state, timestamp, detail}`

### 6.3 Recovery after ENR restart

On construction, `ModelMigrationJournal` loads all journal files from disk. `recoverPending()`, `recoverPendingSync()` and `recover(id)` resume resumable states idempotently:

- `IMPORTED` → verifies staged file size/SHA; if valid continues to registration; if missing/mismatched and the original Ollama blob is still available, rebuilds staging from source (never guesses/overwrites).
- `REGISTERING` → adopts an existing ENR registration only when its manifest source is `import:ollama:<tag>` and digest matches this migration; otherwise refuses to overwrite.
- `REGISTERED`/`VALIDATING` → re-runs validation safely (unloads any same-path prior instance first).
- `VALIDATED`/`DELETING_OLLAMA` → re-verifies ENR registration/hash/runtime validation and Ollama identity; if deletion already happened, verifies absence and completes post-delete checks.
- Completed migration retries return the same completed journal (idempotent).
- `ROLLBACK_REQUIRED` retries cleanup of only migration-created artifacts; never removes an existing ENR model.

### 6.4 Rollback rules implemented

| Failure | Behavior |
|---|---|
| Discovery failure / unsupported layout / artifact missing | `FAILED_DISCOVERY`; Ollama untouched; no ENR artifacts |
| Unload failure | `FAILED_UNLOAD`; Ollama model preserved; no ENR artifacts |
| Copy failure | `FAILED_IMPORT`; removes only incomplete staging file (`<modelsDir>/.imports/<id>.gguf`); Ollama preserved |
| Hash/size mismatch | `FAILED_INTEGRITY`; removes staging; Ollama preserved |
| Registration failure | `FAILED_REGISTRATION`; cleans only staged/unregistered artifacts; existing target/ENR models untouched; Ollama preserved |
| Compatibility/runtime/inference/unload failure | `FAILED_VALIDATION`; unloads/removes only the migration-created ENR model and staging artifacts; Ollama preserved; if cleanup fails `ROLLBACK_REQUIRED` |
| Ollama identity changed during migration | `FAILED_INTEGRITY`; ENR model preserved, Ollama model not deleted |
| Ollama deletion failure | `FAILED_OLLAMA_DELETE`; successfully validated ENR model is preserved and reported; Ollama not manually modified |
| Other Ollama models missing/changed after deletion | `FAILED_OLLAMA_DELETE`; ENR model preserved; report includes details |

---

## 7. Compatibility Matrix and Runtime Validation

### 7.1 Static compatibility validation

`ModelCompatibilityValidator` performs:

1. Existing GGUF header validation via `GgufInspector.inspect` (bad magic/version/truncation rejected as `INVALID_GGUF`).
2. Context/model configuration check (`context_length > 0`).
3. Existing `ModelIntrospector` / `ArchitectureRegistry` / `ArchitectureAdapter` / `ExecutionPlanner` resolution. Unknown/unregistered architectures and non-executable missing-capability plans are rejected (`UNSUPPORTED_ARCHITECTURE` / `UNSUPPORTED_EXECUTION_CAPABILITY`).
4. Supported tensor type verification using `GgufQuant.isSupported`; unsupported tensor types are rejected (`UNSUPPORTED_TENSOR_TYPE`) and reported by type name.
5. CUDA matrix quantization compatibility:
   - fused/extended CUDA transformer matrix quant types: `Q4_K`, `Q6_K`, `Q8_0`, `Q5_K`, `Q2_K`, `Q3_K`
   - per-operation CUDA backend additionally supports `IQ4_NL`
   - Other matrix types (e.g. `Q4_0`, `F16`, `F32`, `BF16`) are reported in `cuda_unsupported_matrix_types`.
6. Execution classification:

| Condition | Status | Execution class |
|---|---|---|
| Preferred backend `cpu` | `SUPPORTED` | `CPU_FALLBACK` (explicit reason "Preferred backend is cpu; explicit CPU execution") |
| Preferred `cuda`, CUDA device unavailable | `SUPPORTED` | `CPU_FALLBACK` (explicit reason includes CUDA unavailable and `allow_cuda_fallback`) |
| Preferred `cuda`, CUDA available, unsupported matrix quantization | `UNSUPPORTED_CUDA_QUANTIZATION` (rejected, no silent CPU fallback) | `UNSUPPORTED` |
| Preferred `cuda`, CUDA available, standard dense adapter + fused-capable types/features | `SUPPORTED` (planned) | `FULL_GPU` |
| Preferred `cuda`, CUDA available, supported quantization but extended/non-standard execution path | `SUPPORTED` (planned) | `PARTIAL_GPU` |

The validator never classifies a model as `FULL_GPU` merely because it can be loaded. During runtime validation the actual loaded backend and execution path are checked and recorded; a planned `FULL_GPU` that does not achieve `fused_cuda` is downgraded to `PARTIAL_GPU` with `classification_adjusted=true` and reason, while a planned GPU class that silently lands on CPU is rejected.

### 7.2 Runtime validation before deletion

Before entering `VALIDATED` and before any Ollama deletion:

1. Explicit backend selection based on classification (`cuda` for FULL/PARTIAL GPU, `cpu` for explicit CPU_FALLBACK).
2. Load via existing `EnrRuntime.loadModel(path, id, backend)`; verify `READY` state.
3. Verify CUDA backend/device availability when GPU execution is required; reject silent CPU fallback.
4. Verify loaded architecture/context/vocabulary/head configuration is valid and tokenizer is present.
5. Run deterministic greedy native inference (`temperature=0`, `topP=1`, `topK=1`, fixed prompt `token_4 token_5 token_6`, 8 token budget) via `EnrRuntime.infer`; require non-failed result, `generated_tokens > 0`, non-empty output text.
6. Unload via existing runtime API; verify removed from runtime model registry, `ModelInstance.awaitClosed` succeeded, and `vramBytes()==0` after close (VRAM reclamation), recording before/after VRAM bytes.
7. Verify ENR registration still exists, artifact present, digest matches, and `modelDetails` is accessible.
8. After Ollama deletion (MOVE), perform post-delete verification: exact tag absent from `/api/tags`, selected model not in `/api/ps`, other previously installed models still present with unchanged digests, ENR model still registered/digest-matching, and ENR model still loads and unloads cleanly with VRAM reclamation.

---

## 8. Presentation Surfaces

### 8.1 Web UI

- Models page toolbar action: **Import from Ollama…**
- Modal lists installed Ollama models with model/tag, size, architecture, parameters, quantization, context length, Ollama running/stopped state, ENR registration state and compatibility status.
- Policy selection: `MOVE_AFTER_VERIFICATION` (default) or `COPY_ONLY`.
- Explicit confirmation text plus browser confirmation before starting.
- Progress display with all stages, percentage, detail, stage journal history and final migration report (source/destination hashes, ENR target, compatibility/execution class, backend/inference tokens/output, VRAM reclamation, Ollama deletion/retention, post-delete ENR load check, rollback status).
- Migration history and recovery section with per-migration View/Recover actions.
- Same REST API as RCP; no configuration/migration logic duplicated in browser.

### 8.2 RCP UI

- Models tab includes **Ollama model adoption** section and **Import from Ollama…** button.
- Native SWT/JFace modal dialog shows the same discovery table, deletion policy radios, confirmation text, progress/final report text area, **Start migration**, **Recover interrupted**, and **Close** controls.
- Uses shared `EnrConfigClient` against the same backend API.
- Screenshot harness captures the dialog and migration report in addition to the configuration tabs.

### 8.3 Screenshots

Web:

![ENR Web Import from Ollama](enr-ollama-adoption-evidence/screenshots/web/enr-web-ollama-import.png)

![ENR Web migration progress](enr-ollama-adoption-evidence/screenshots/web/enr-web-ollama-migration-report.png)

![ENR Web migration final report details](enr-ollama-adoption-evidence/screenshots/web/enr-web-ollama-migration-report-details.png)

RCP:

![ENR RCP Models tab adoption action](enr-ollama-adoption-evidence/screenshots/rcp/enr-rcp-02-models.png)

![ENR RCP Import from Ollama dialog](enr-ollama-adoption-evidence/screenshots/rcp/enr-rcp-02b-ollama-import.png)

![ENR RCP migration report](enr-ollama-adoption-evidence/screenshots/rcp/enr-rcp-02c-ollama-migration-report.png)

All screenshot paths:

- `enr-ollama-adoption-evidence/screenshots/web/enr-web-ollama-import.png`
- `enr-ollama-adoption-evidence/screenshots/web/enr-web-ollama-migration-report.png`
- `enr-ollama-adoption-evidence/screenshots/web/enr-web-ollama-migration-report-details.png`
- `enr-ollama-adoption-evidence/screenshots/rcp/enr-rcp-02-models.png`
- `enr-ollama-adoption-evidence/screenshots/rcp/enr-rcp-02b-ollama-import.png`
- `enr-ollama-adoption-evidence/screenshots/rcp/enr-rcp-02c-ollama-migration-report.png`

---

## 9. Exact Evidence for Successful Migration

### 9.1 Environment / isolation

- Real isolated Ollama process on `127.0.0.1:39735` with isolated `OLLAMA_MODELS=/tmp/opencode/isolated_ollama_ui/models`, `CUDA_VISIBLE_DEVICES=` and `GGML_VK_VISIBLE_DEVICES=`; production Ollama on `11434` (PID `6861`) was not touched.
- Isolated ENR validation server on `127.0.0.1:29781` (API) / `29782` (Web), data `/tmp/opencode/enr_migration_validation`; production ENR on `28780/28880` was not touched.
- **MOVE_AFTER_VERIFICATION** migration of `adopt-demo:latest` (real GGUF tiny fixture in isolated Ollama store; shared blob with `projector-demo:latest` and `copy-demo:latest`):
  - Migration ID: `4e38413e-77d4-4012-a86b-e5bd629ec564`
  - Final state: `COMPLETED`
  - Source SHA-256 = destination SHA-256 = `a0c92222f324bd2f022dea1ce76a9c3b9834e27c21f56bdd20b0db1835451266`
  - Source/destination size: `5728` bytes
  - ENR model id: `adopt-demo:latest`
  - ENR target: `/tmp/opencode/enr_migration_validation/models/adopt-demo:latest/adopt-demo:latest.gguf` (regular file, not a symlink; ENR-owned storage)
  - Registration source: `import:ollama:adopt-demo:latest`; `ModelStore.findManaged(...)` present, `ModelStore.verify(...)` true
  - Compatibility: `SUPPORTED`, architecture `llama`, adapter `llama3` (`VERIFIED`), quantization `F32`, context 32, parameters 920, execution class `CPU_FALLBACK` (explicit because validation server preferred backend is `cpu`; CUDA device detected available but CPU preference is explicit, not silent)
  - Deterministic inference: passed, 5 generated tokens, output `token_9token_9token_9`, backend `cpu`, execution path `cpu`
  - Unload: `unloaded=true`, `closed=true`, `vram_before_bytes=0`, `vram_after_bytes=0`, `vram_reclaimed=true`
  - ENR registration/accessibility during validation: `enr_registered=true`, `enr_accessible=true`
  - Ollama unload verified via `/api/ps`; deletion called exact `adopt-demo:latest` only after `VALIDATED`; stage order in journal contains `VALIDATED` before `DELETING_OLLAMA` then `COMPLETED`
  - Ollama tags before: `projector-demo:latest`, `other-demo:latest`, `adopt-demo:latest`
  - Ollama tags after: `projector-demo:latest`, `other-demo:latest` (other tags intact; shared blobs remain for remaining tags)
  - Post-delete ENR load check: passed (`backend=cpu`, unloaded/closed, VRAM after 0)
  - Full journal: `enr-ollama-adoption-evidence/evidence/live_migration.json` and `enr-ollama-adoption-evidence/evidence/4e38413e-77d4-4012-a86b-e5bd629ec564.json`

- **COPY_ONLY** migration of `copy2-demo:latest` (ID `8b6c1ec1-7a58-4d0c-94ba-c5d849e1d863`): `COMPLETED`, `ollama_deleted=false`, report `COPY_ONLY: original Ollama model retained`, ENR model registered and Ollama tag still present. Evidence: `evidence/live_migration_copy_only.json`.

- **Unsupported layout** `projector-demo:latest` (ID `faae0e94-e68c-4e21-9a12-3980ed0f207c`): `FAILED_DISCOVERY`, `UNSUPPORTED_MODEL_LAYOUT — 1 projector layer(s)`, Ollama model retained, no ENR registration. Evidence: `evidence/faae0e94-e68c-4e21-9a12-3980ed0f207c.json`.

- **Validation failure rollback** `other-demo:latest` COPY_ONLY (ID `f0337cc2-7532-4faf-8865-07337259ebb0`): `FAILED_VALIDATION` because deterministic inference produced no tokens on the synthetic `evo-Q8_0` fixture; ENR registration was rolled back, staging removed, Ollama tag retained, no delete call. Evidence: `evidence/f0337cc2-7532-4faf-8865-07337259ebb0.json`.

- **Duplicate digest protection** `copy-demo:latest` (ID `224b149b-4fbf-4a48-98dc-a81e5143a96b`): `FAILED_REGISTRATION` because the same SHA-256 is already registered under `adopt-demo:latest`; existing ENR model and Ollama tag preserved. Evidence: `evidence/224b149b-4fbf-4a48-98dc-a81e5143a96b.json`.

- **Restart persistence:** validation ENR server was restarted while journals and ENR storage existed; `/api/v1/models/ollama/migrations` still returned all five migrations and the ENR catalog still showed the imported model. Evidence: `evidence/validation_server_state.json`.

- `enr-ollama-adoption-evidence/evidence/live_migration_copy_and_unsupported.json` captures the COPY_ONLY/unsupported-layout API run and isolated Ollama tag state.

---

## 10. Test Results

### 10.1 Added tests

| Test class | Count | Result |
|---|---:|---|
| `ai.enr.tests.migration.OllamaMigrationTest` | 18 | **PASS** (0 failures/errors) |
| `ai.enr.tests.migration.OllamaMigrationApiAndWebTest` | 1 | **PASS** (real ENR HTTP API + Web assets + discovery/import/poll/recover) |
| `ai.enr.tests.migration.OllamaIsolatedIntegrationTest` | 1 | **PASS** (real isolated Ollama process; preloaded selected model, real unload via `/api/ps`, exact tag delete, other tag/shared blob preserved) |
| `ai.enr.tests.migration.FakeOllamaServer` | helper | Deterministic in-process Ollama API + real temporary manifest/blob files |

Required coverage mapping:

| Requirement | Test(s) |
|---|---|
| A Discover installed Ollama models | `discoverInstalledAndRunningModels` |
| B Detect running models | `discoverInstalledAndRunningModels` |
| C Unload only selected model | `unloadOnlySelectedModel` + isolated integration test |
| D Resolve correct GGUF blob from manifest | `resolveCorrectGgufBlobFromOllamaManifest` |
| E Detect unsupported multi-component layouts | `detectUnsupportedMultiComponentLayouts` |
| F Import valid GGUF | `successfulMoveImportRegistersValidatesAndDeletesOnlyAfterValidation` |
| G Verify SHA-256 integrity | `successfulMove...`, `rollbackAfterHashMismatchPreservesOllamaModel` |
| H Register using existing ENR logic | `successfulMove...` (`ModelStore.findManaged`/`verify`) |
| I Reject unsupported architectures | `rejectUnsupportedArchitectureAndRetainOllamaModel` |
| J Reject unsupported CUDA quantization without silent fallback | `rejectUnsupportedCudaQuantizationWithoutSilentCpuFallback` |
| K Verify successful ENR inference before Ollama deletion | `successfulMove...` runtime validation and stage ordering |
| L Ollama deletion only after successful validation | `successfulMove...` (`VALIDATED` before `DELETING_OLLAMA`), delete failure test |
| M Exact model-tag deletion | `exactTagDeletionPreservesSharedBlobAndOtherTags` |
| N Preserve shared blobs and other tags | `exactTagDeletionPreservesSharedBlobAndOtherTags`, isolated integration test |
| O Rollback after copy failure | `rollbackAfterCopyFailureCleansIncompleteTempAndPreservesOllama` |
| P Rollback after hash mismatch | `rollbackAfterHashMismatchPreservesOllamaModel` |
| Q Rollback after registration failure | `rollbackAfterRegistrationFailureCleansStagedArtifactAndPreservesExistingTarget` |
| R Rollback after inference failure | `rollbackAfterInferenceFailurePreservesOllamaModel` |
| S Recover interrupted migration after restart | `recoverInterruptedMigrationAfterRestart` |
| T COPY_ONLY never deletes Ollama model | `copyOnlyNeverDeletesOllamaModel` |
| U Idempotent retries | `idempotentRetriesReturnCompletedMigrationWithoutDuplicates` |
| V Existing ENR model never overwritten | `existingEnrModelIsNeverOverwritten` |

Additional tests added for failure states and acceptance:
- `unloadFailureStopsMigrationAndPreservesOllama`
- `ollamaDeleteFailureKeepsValidatedEnrModelAndReportsFailedDelete`
- `OllamaMigrationApiAndWebTest.discoveryImportProgressRecoveryAndWebUiOverRealHttp`
- `OllamaIsolatedIntegrationTest.migrateFromIsolatedOllamaProcess`

### 10.2 Build and full suite results

| Command | Result |
|---|---|
| `JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -o -q -DskipTests package` | **SUCCESS** (exit 0) |
| Final targeted test run: `OllamaMigrationTest`, `OllamaMigrationApiAndWebTest`, `OllamaIsolatedIntegrationTest`, `EnrConfigurationServiceTest`, `ConfigApiIntegrationTest`, `ModelStoreForceRemoveTest`, `OllamaModelDiscoveryTest` | **SUCCESS** (all pass) |
| Full reactor `mvn -o test` | **461 tests run, 2 failures, 0 errors, 96 skipped** — both failures are pre-existing GPU allocation-accounting tests in `GpuAllocationLifecycleTest` (`failedQ8RepackRollsBackRawAllocation` and `repeatedOomRecoveryKeepsBackendUsable`: ~1.1 MB tracking difference) unrelated to migration code; all configuration, migration, isolated-Ollama, API, Web, storage and other tests passed. |

---

## 11. Known Limitations

1. **Real-model live evidence used a small synthetic GGUF fixture in an isolated Ollama process** (`tiny-evo`/`evo-Q8_0`), not a production multi-gigabyte Ollama model. This avoided unloading/deleting production Ollama models and avoided heavy GPU occupation during validation. The same code path handles real installed models through the same manifest/blob and ENR runtime APIs; discovery was also exercised against real Ollama manifests on disk, including metadata layers, adapter/projector detection and real `/api/tags`, `/api/show`, `/api/ps`, `/api/generate` unload and `/api/delete` behavior.
2. **CUDA vs CPU classification coverage:** the live successful migration ran explicit `CPU_FALLBACK` because the validation ENR config preferred CPU. `FULL_GPU`, `PARTIAL_GPU`, CUDA-fused verification and `UNSUPPORTED_CUDA_QUANTIZATION` rejection are implemented and tested via `ModelCompatibilityValidator` with deterministic CUDA-availability injection and fixture quantizations, but no live GPU-heavy model was migrated in this run. This avoids disturbing the shared GPU/production Ollama state.
3. **Zero-copy adoption is not used.** ENR always copies into ENR-owned storage to preserve independent ownership, deletion semantics and shared-blob safety; symlinks/hardlinks to Ollama storage are never created.
4. **Manifest metadata layers:** template/parameters/system/license/manifest-list metadata layers are identified and recorded in artifact components, but ENR does not import template overrides into its own per-model configuration; it imports the standalone GGUF and uses GGUF-embedded metadata through existing ENR architecture/tokenizer handling. Models requiring adapter/projector/extra model components are rejected as `UNSUPPORTED_MODEL_LAYOUT` rather than partially imported.
5. **RCP is the existing standalone SWT/JFace ENR desktop configuration client**, not a packaged full Eclipse product; the adoption dialog is native SWT/JFace and calls the same backend REST API as Web.
6. **Pre-existing GPU test failures** remain in the full reactor run (`GpuAllocationLifecycleTest` tracking assertion) and are not related to this feature; they were not masked or modified.
7. **Screenshot GUI overlay:** GNOME “Connection failed” system notifications were dismissed before final captures; final screenshots in `enr-ollama-adoption-evidence/screenshots/` are clean.

---

## 12. Manual Verification Instructions

1. Build ENR with Java 25:
   ```bash
   cd /home/petr/git/enr-221126
   JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -o -q -DskipTests package
   ```
2. Run deterministic and isolated migration tests:
   ```bash
   JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -o -q -pl enr-tests -am \
     -Dtest='OllamaMigrationTest,OllamaMigrationApiAndWebTest,OllamaIsolatedIntegrationTest' \
     -Dsurefire.failIfNoSpecifiedTests=false test
   ```
3. For a safe manual check, start an isolated Ollama instance (never production `11434`):
   ```bash
   mkdir -p /tmp/ollama-adopt-test/models/blobs \
            /tmp/ollama-adopt-test/models/manifests/registry.ollama.ai/library/demo
   # place a valid GGUF blob + Ollama manifest referencing it in that isolated tree
   OLLAMA_HOST=127.0.0.1:39735 OLLAMA_MODELS=/tmp/ollama-adopt-test/models \
     CUDA_VISIBLE_DEVICES= ollama serve
   ```
   Start ENR with `model_providers["ollama.endpoint"] = http://127.0.0.1:39735` and an isolated `data_dir`/`models_dir`.
4. Query discovery:
   ```bash
   curl -s http://127.0.0.1:29781/api/v1/models/ollama | jq .
   ```
5. Start a migration:
   ```bash
   curl -s -X POST http://127.0.0.1:29781/api/v1/models/ollama/import \
     -H 'Content-Type: application/json' \
     -d '{"model":"demo:latest","mode":"MOVE_AFTER_VERIFICATION"}'
   curl -s http://127.0.0.1:29781/api/v1/models/ollama/migrations/<id> | jq .
   ```
6. Open Web UI at `http://127.0.0.1:29782/#models` → **Import from Ollama…**, or RCP `ai.enr.rcp.EnrConfigurationApp --api http://127.0.0.1:29781` → Models tab → **Import from Ollama…**.
7. Verify recovery by interrupting a migration (close ENR after journaling), restarting over the same data directory, and using the UI **Recover interrupted** action or:
   ```bash
   curl -s http://127.0.0.1:29781/api/v1/models/ollama/migrations
   curl -s -X POST http://127.0.0.1:29781/api/v1/models/ollama/migrations/<id>/recover
   ```
8. Evidence and screenshots are under `enr-ollama-adoption-evidence/`.

---

## 13. Implementation Status Classification

- **IMPLEMENTED:** Dedicated Ollama HTTP integration; manifest/blob artifact resolution with multi-component layout detection; safe ENR copy import and registration with SHA-256 integrity and no-overwrite protection; complete journaled state machine and failure states; recovery after restart; exact-tag deletion with shared-blob/other-model preservation; compatibility classification (FULL_GPU/PARTIAL_GPU/CPU_FALLBACK/unsupported CUDA quantization/architecture/tensor type); deterministic native inference and unload/VRAM verification; post-delete checks; REST API; Web UI; RCP UI; migration history/recovery UI; report and evidence.
- **VERIFIED:** Build; 18 deterministic migration tests covering A–V plus failure pathways; real HTTP API/Web test; real isolated Ollama process integration test including real unload/delete; live `MOVE_AFTER_VERIFICATION`, `COPY_ONLY`, unsupported-layout rejection, validation rollback, duplicate-digest rejection and restart persistence; clean Web and RCP screenshots; all migration/config tests pass in full reactor run (full run has two pre-existing unrelated GPU accounting failures).
- **PARTIALLY VERIFIED:** Real GPU/CUDA model migration path (classification, unsupported CUDA quantization rejection and post-load execution-path verification are implemented and deterministically tested with injected device availability; no live multi-GB GPU model was migrated to avoid disturbing production Ollama/GPU state).
- **NOT VERIFIED:** Direct migration of production Ollama models or production ENR runtime; production services were intentionally untouched.
