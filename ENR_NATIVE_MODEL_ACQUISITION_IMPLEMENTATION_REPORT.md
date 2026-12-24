# ENR Native Model Acquisition and Provider-Aware Model Manager — Implementation Report

## 1. Existing Architecture and Reused Components

The implementation extends the existing ENR architecture rather than introducing parallel infrastructure:

- `Catalogs` — Hugging Face tree/revision discovery, shard grouping/validation and download URL construction.
- `DownloadManager` — shared HTTP streaming/retry/range resume/cancellation engine, extended with configurable concurrency.
- `ShardedModelDownloader` — single acquisition orchestrator for complete artifact manifests.
- `ModelStore` — single native model registry under the configured workspace models directory.
- `GgufReader` / `GgufSplit` — split-aware GGUF validation and tensor-to-shard reading.
- `ArchitectureRegistry` / `ArchitectureAdapter` / `NativeReadiness` — adapter compatibility and inference-readiness authority.
- `ModelProvider` SPI, `ModelProviderFactory`, `ModelProviderContext`, `ModelManagementService` — provider registry, job state, persistence, cancellation and progress.
- `EnrManager` — single manager façade and source/target routing validation.
- Existing `/api/v1/models/*`, `/api/v1/catalog/*`, `/api/v1/hf/*` routes and Web Control Center `app.js`.
- Existing `OllamaModelProvider` for Ollama `/api/pull` and `/api/tags`; no Ollama dependency was added to ENR native acquisition.

No second download manager, model store, provider router, model registry or lifecycle framework was created.

## 2. Implemented Acquisition Abstraction

### Request

`ModelAcquisitionRequest` now supports the abstract logical request fields and aliases:

- `sourceType` / `source` (`auto`, `huggingface`, `direct`, `local`, `ollama`)
- `sourceUri` / `uri` / `model` / `repository`
- `modelName` / `name`
- `requestedFormat` / `format`
- `requestedQuantization` / `requestedVariant` / `quantization`
- `requestedSize` / `preferredSize` / `preferredSizeBytes`
- `maxSize` / `maxSizeBytes`
- `revision`
- `targetProvider` (`enr` or `ollama`)
- `targetDirectory` (`models/<name>` or `<name>`)
- `targetWorkspace` (validated against the configured ENR workspace)
- `overwritePolicy` (`fail` default, `replace` = safe replacement on success)
- `resumePolicy` (`resume` default, `restart` = discard staging and download fresh)
- `architecture` constraint and `confirmed`

Legacy 12-argument constructor calls remain source-compatible.

### Artifact set and lifecycle

`ArtifactManifest` describes the complete resolved artifact set: model ID, source, source ID, revision, architecture, format, quantization, total bytes, ordered files with shard index/count, sizes, digests, URLs/local paths, expected adapter, warnings and metadata.

Acquisition lifecycle states are exposed in job details as `lifecycle_status`: `DISCOVERED`, `DOWNLOAD_PENDING`, `DOWNLOADING`, `INSTALLING`, `INSTALLED`, `INCOMPLETE`, `FAILED`, `CANCELLED`. Only a fully verified and imported model is registered in `ModelStore` and offered as loadable; staging/search/failed artifacts never appear as installed models. Registration and loading remain separate operations.

## 3. Provider Isolation Architecture

- **ENR Native (`enr`)**: resolves and downloads exclusively through ENR's resolver, `DownloadManager`, `ShardedModelDownloader` and `ModelStore`, into the configured `<ENR_WORKSPACE>/models/<model-name>/` root. It never calls Ollama `/api/pull`, `/api/create`, `/api/copy`, `/api/delete`, never writes Ollama storage and never registers in Ollama.
- **Ollama (`ollama`)**: retains `OllamaModelProvider` `/api/pull` behavior and Ollama-managed storage; Ollama operations do not enter the ENR model store.
- **Hugging Face**: a source, not a runtime provider. `source=huggingface` with `targetProvider=ollama` is rejected; Ollama provider pull rejects Hugging Face-style repository identifiers before contacting Ollama.
- **Cross-provider routing validation** is enforced in `EnrManager.validateAcquisitionRouting(...)`, and API handlers map invalid routing to HTTP 400.
- Provider inventories are separate endpoints (`/api/v1/models/providers/enr/installed` and `/ollama/installed`) and are rendered as separate sections in the UI.

## 4. Artifact Discovery and Sharded GGUF Support

- Hugging Face recursive tree discovery at an explicit revision, including nested quantization directories.
- Shard discovery for `-NNNNN-of-MMMMM.gguf` naming with validation of missing shards, out-of-range indices, duplicate paths/numbers, conflicting shard totals and unsafe paths.
- Complete artifact size summed from all shard sizes; LFS SHA-256 digests captured per shard and preserved in manifests.
- Quantization/variant selection with exact-tag preference, `repo:quant` URI support, preferred/max size selection, explicit ambiguity errors with variant lists, and HTTP 409 `SELECTION_REQUIRED` payloads.
- Single-file GGUF, multi-shard GGUF, direct URL, local file/directory and EVO single-file support; Safetensors and other formats fail explicitly.
- Shards are preserved individually (never concatenated), retain original filenames and ordering, and are validated by the split-aware `GgufReader`/`GgufSplit` path.
- GGUF repositories are self-contained: tokenizer/configuration metadata used by the ENR GGUF loader is embedded in GGUF metadata. The resolver does not download unrelated README/LICENSE/config repository files indiscriminately.
- Download staging lives under `<modelsDir>/.acquisitions/<key>` (the parent of each target model directory), keeping staged/temporary files on the same filesystem for atomic moves and preventing partial files from appearing in `ModelStore`.
- Overwrite replacement moves the existing managed model directory to a temporary `.replace-backups` backup only after the new artifact has downloaded and passed GGUF validation; on import failure the previous installation is restored and preserved.
- `resumePolicy=restart` clears staging before download; default `resume` preserves verified shards and `.part` files for Range resume/restart recovery.
- Delivery: `DownloadManager` uses bounded retries, Range resume, streaming, cancellation and configurable concurrency (`EnrConfig.downloadConcurrency`, default 4, YAML `catalogs.download_concurrency`).
- Disk-space check uses complete artifact size plus temporary overhead margin before starting.

## 5. Native ENR Storage Structure

Existing `ModelStore` conventions are retained:

```text
<ENR_WORKSPACE>/
  models/
    <model-id>/
      <original-file-name(s)>       # e.g. model-00001-of-00002.gguf, model-00002-of-00002.gguf
      manifest.json                 # ModelManifest with artifact metadata
```

Metadata persisted in `manifest.json` includes `id`, `file_name`, `format`, `digest`, `size_bytes`, `source`, `verified`, and `metadata.acquisition` containing source/revision/quantization/file descriptors/digests, architecture and verification timestamps. `ModelStore.verify()` validates every recorded shard digest/size. The illustrative `config.json`/`tokenizer.json`/`model-metadata.json` names were not duplicated because the current GGUF loader consumes embedded GGUF metadata and the existing `ModelManifest` is the authoritative model metadata record.

## 6. API and UI Modifications

### API

Reused/extended existing routes (no duplicate `/acquisitions` API surface was added):

- `POST /api/v1/models/discover` — source discovery/preview before download; returns complete size, file count, files, destination directory, workspace roots, variant selection or error.
- `POST /api/v1/models/download` — start one logical acquisition; enforces source/target compatibility.
- `GET /api/v1/models/downloads` — history across providers, oldest/newest as existing.
- `GET /api/v1/models/downloads/{id}` — rich status/details.
- `POST /api/v1/models/downloads/{id}/cancel` and `DELETE /api/v1/models/downloads/{id}` — cancel active job.
- `POST /api/v1/models/downloads/{id}/retry` — retry terminal failed/cancelled job from persisted request; HTTP 409 for active/completed.
- `POST /api/v1/models/downloads/{id}/remove` (and `DELETE .../remove`) — remove terminal job record and discard incomplete staged files through the owning provider.
- `POST /api/v1/models/providers/enr/pull` / `.../ollama/pull`, provider installed/available endpoints — existing provider contracts preserved.
- Existing `/api/v1/catalog/*`, `/api/v1/hf/*`, `/api/v1/models/bulk`, `/api/v1/models/ollama` and removal routes remain compatible.

### UI (`enr-server/src/main/resources/web/app.js`)

- Target provider selector includes **ENR Native (enr)** and **Ollama**; fallback options are shown even if provider discovery fails.
- ENR form clearly separates **Source type** (Hugging Face, Direct URL, Local path) from **Target provider**, and exposes URI/repository, model name, quantization/variant, format, preferred/max size, revision, overwrite policy and resume policy.
- Discovery preview shows source, target provider, workspace, destination directory, architecture expected adapter, file count, complete size and per-file details; ambiguity opens variant selection.
- Download button auto-discovers an unambiguous request and proceeds directly; ambiguous requests render selections instead of guessing.
- Ollama form preserves existing pull behavior with an explicit source/target note and separate `/providers/ollama/pull` path.
- Download history shows provider ownership, source, target, quantization, lifecycle/state, progress, bytes, speed, ETA, error, destination/provider storage, files/layers and actions: Cancel, Retry, Inspect, Remove incomplete, Open installed model.
- Installed Models are displayed in two distinct sections: **Installed Models — ENR Native** (with actual storage location) and **Installed Models — Ollama**, each with its own provider removal action.

## 7. Actual Source Files Changed

Created:

- `enr-manager/src/main/java/ai/enr/manager/download/ArtifactManifest.java`
- `enr-manager/src/main/java/ai/enr/manager/download/ModelAcquisitionRequest.java`
- `enr-manager/src/main/java/ai/enr/manager/download/ModelArtifactResolver.java`
- `enr-manager/src/main/java/ai/enr/manager/download/ShardedModelDownloader.java`
- `enr-manager/src/main/java/ai/enr/manager/models/ModelProviderContext.java`
- `enr-manager/src/main/java/ai/enr/manager/models/enr/EnrModelProvider.java`
- `enr-manager/src/main/java/ai/enr/manager/models/enr/EnrModelProviderFactory.java`
- `enr-manager/src/test/java/ai/enr/manager/download/TestGgufFixtures.java`
- `enr-manager/src/test/java/ai/enr/manager/download/ModelArtifactResolverTest.java`
- `enr-manager/src/test/java/ai/enr/manager/download/ModelAcquisitionDownloaderTest.java`
- `enr-tests/src/test/java/ai/enr/tests/TestGgufFactory.java`
- `enr-tests/src/test/java/ai/enr/tests/UnifiedModelDownloadIntegrationTest.java`
- `enr-tests/src/test/java/ai/enr/tests/ModelDownloadActionsHttpTest.java`
- `enr-tests/src/test/java/ai/enr/tests/RealQwen4ModelDownloadIntegrationTest.java`
- `enr-tests/src/test/java/ai/enr/tests/migration/ModelRemovalOllamaTest.java`
- `ENR_MODEL_DOWNLOAD_ARCHITECTURE_DISCOVERY.md`
- `ENR_MODEL_DOWNLOAD_IMPLEMENTATION_PLAN.md`
- `ENR_MODEL_DOWNLOAD_IMPLEMENTATION_REPORT.md`
- `ENR_NATIVE_MODEL_ACQUISITION_IMPLEMENTATION_REPORT.md` (this report)

Modified:

- `enr-manager/src/main/java/ai/enr/manager/EnrConfig.java` — `downloadConcurrency` configuration.
- `enr-manager/src/main/java/ai/enr/manager/EnrConfigLoader.java` — `catalogs.download_concurrency`.
- `enr-manager/src/main/java/ai/enr/manager/EnrManager.java` — provider context wiring, source/target acquisition APIs, destination/workspace preview, removal/unload fixes, shutdown lifecycle.
- `enr-manager/src/main/java/ai/enr/manager/catalog/Catalogs.java` — revision-aware recursive shard discovery/validation, digests and download URLs.
- `enr-manager/src/main/java/ai/enr/manager/download/DownloadManager.java` — bounded retry, Range resume, configurable concurrency pool.
- `enr-manager/src/main/java/ai/enr/manager/store/ModelStore.java` — sharded move import/rollback, acquisition metadata, full shard verification, metadata overload for EVO registration.
- `enr-manager/src/main/java/ai/enr/manager/models/ModelManagementService.java` — request persistence in job details, retry/remove-incomplete operations, context-aware providers, default ENR provider, duplicate signatures.
- `enr-manager/src/main/java/ai/enr/manager/models/ModelProvider.java` — request-aware pull and incomplete-discard SPI defaults.
- `enr-manager/src/main/java/ai/enr/manager/models/ModelProviderFactory.java` — context-aware factory support.
- `enr-manager/src/main/java/ai/enr/manager/models/DownloadLayer.java`, `DownloadProgress.java`, `DownloadStatus.java` — per-file names/details persistence.
- `enr-manager/src/main/resources/META-INF/services/ai.enr.manager.models.ModelProviderFactory` — ENR + Ollama factories.
- `enr-server/src/main/java/ai/enr/server/ManagerApiHandlers.java` — discover/download/provider/cancel/retry/remove routes; cross-provider rejection.
- `enr-server/src/main/java/ai/enr/server/EnrServer.java` — model acquisition route registration.
- `enr-server/src/main/resources/web/app.js` — provider-aware Model Manager UI (forms, preview, history actions, separated inventories).
- `enr-tests/src/test/java/ai/enr/tests/MockServers.java` — Ollama request counter for isolation tests.
- `enr-tests/src/test/java/ai/enr/tests/BulkModelsHttpTest.java` — bulk removal coverage including Ollama-discovered/loaded models.

## 8. Tests Executed and Numerical Results

Commands:

```bash
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q test
ENR_LIVE_HF=1 JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q -pl enr-tests -am test \
  -Dtest=RealQwen4ModelDownloadIntegrationTest -Dsurefire.failIfNoSpecifiedTests=false
node --check enr-server/src/main/resources/web/app.js
```

Results:

| Suite / check | Result |
| --- | --- |
| Full reactor `mvn test` | **791 run, 0 failures, 0 errors, 107 skipped** |
| `ModelArtifactResolverTest` | 16 run, 0 failures |
| `ModelAcquisitionDownloaderTest` | 19 run, 0 failures |
| `ShardedModelDownloaderTest` | 1 run, 0 failures |
| `UnifiedModelDownloadIntegrationTest` | 4 run, 0 failures |
| `ModelDownloadActionsHttpTest` | 2 run, 0 failures |
| `RealQwen4ModelDownloadIntegrationTest` (`ENR_LIVE_HF=1`) | 2 run, 0 failures |
| `ModelManagementHttpTest` | 13 run, 0 failures |
| `ModelManagementServiceTest` | 14 run, 0 failures |
| `HuggingFaceCatalogTest` | 17 run, 0 failures |
| `HuggingFacePullApiTest` | 5 run, 0 failures |
| `BulkModelsHttpTest` | 6 run, 0 failures |
| `ModelRemovalOllamaTest` | 2 run, 0 failures |
| `node --check app.js` | Passed |

Coverage includes single/sharded discovery, exact/ambiguous variant selection, revision, all invalid shard cases, direct/local/EVO, complete multi-shard download/import/registration, checksum mismatch, corrupt GGUF, missing adapter retains artifact, bounded retry, Range resume, cancellation, partial shard reuse, restart recovery, duplicate active/installed refusal, disk-space shortage, overwrite replace success/failure preservation, resume restart policy, discard incomplete staging, retry/remove HTTP actions, provider isolation, cross-provider rejection, provider ownership after restart, separated inventories, served UI contract and inherited regression suites.

## 9. Real Qwen4 Acquisition/Install Evidence

Live Hugging Face discovery (`unsloth/Qwen4-35B-A3B-GGUF`, revision `main`, `UD-Q4_K_M`) was executed and verified:

- 2 shards:
  - `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` — 23,664,328,800 B, SHA-256 `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433`
  - `Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` — 11,520,258,240 B, SHA-256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`
- Complete size: **35,184,587,040 bytes**
- Both resolved Hugging Face URLs were probed with HTTP Range (`bytes=0-3`) and returned GGUF magic.
- Existing real workspace artifact `~/.enr/models/qwen4/qwen4.gguf` (untouched) was discovered through `ModelStore.findManaged("qwen4")`; `GgufReader` reported `qwen4exp`, adapter `qwen4exp` registered, and `NativeReadiness.executable=true`.

**Not executed:** the complete 35.18 GB `UD-Q4_K_M` live download and installation into `<workspace>/models/qwen4-35b-a3b/`, and subsequent native inference. The full multi-shard download/verification/atomic-install/readiness path was verified with local HTTP split-GGUF fixtures; no partial multi-gigabyte target artifact was written to the real workspace. Inference was not claimed.

## 10. Evidence Ollama Was Not Modified by ENR Downloads

`UnifiedModelDownloadIntegrationTest` and provider-removal tests verify:

- ENR discovery/download makes zero additions to the Ollama mock request counter during acquisition.
- `ollama.pulledRequests == 0`; `ollama.createBodies().isEmpty()`; no ENR download invokes `/api/pull` or `/api/create`.
- Ollama model storage directory remains free of files after ENR acquisition.
- ENR model files exist under the configured `modelsDir/<model>/`; ENR inventory contains the model while Ollama inventory remains unchanged (`llama3:8b` only).
- ENR model ownership persists across a new `EnrManager` instance (restart), while Ollama inventory still does not contain the ENR model and remains separate.
- Ollama pull continues to use `/api/pull` and does not register in ENR `ModelStore`.

## 11. Known Limitations

- Full 35.18 GB live Qwen4 `UD-Q4_K_M` download/install and inference were not executed; live discovery, complete shard/size/digest discovery, ranged artifact reachability and existing real local `qwen4` model-store/adapter readiness were verified.
- The real target workspace directory `<workspace>/models/qwen4-35b-a3b/` was not populated with a fresh copy of the 35 GB variant; existing `~/.enr/models/qwen4/qwen4.gguf` is a different single-file variant and was not modified.
- UI verification is based on served `app.js` asset assertions, API integration tests and JS syntax checking; no headless browser click-through automation was added.
- GGUF tokenizer/configuration are embedded in GGUF metadata for the ENR loader; sidecar `config.json`/`tokenizer.json` files are not downloaded because they are not required by the current GGUF loader. Non-GGUF formats other than single-file EVO are rejected explicitly.
- Ollama pull route rejects slash-scoped identifiers except `library/` to prevent accidental Hugging Face routing to Ollama; namespaced Ollama-only identifiers must use a supported form.
- Pre-existing backend monitor performs a background Ollama availability probe at startup independent of acquisition; isolation tests baseline after that probe and assert zero acquisition-time Ollama traffic.
- A restarted `ModelManagementService` records an interrupted old job as failed while `ShardedModelDownloader` independently recovers/resumes its staged download; full file resume/install recovery is verified, but the old job-history record is not re-linked to the resumed sharded job.

## 12. Acceptance Matrix

| ID | Criterion | Status | Evidence |
| --- | --- | --- | --- |
| ACQ-01 | Request by repository URI/name without file list | PASS | Resolver/request tests, UI form, HTTP tests |
| ACQ-02 | Automatic discovery of all required artifacts | PASS | Resolver shard discovery + live Qwen4 discovery |
| ACQ-03 | Multi-shard GGUF downloads | PASS | Multi-shard fixture downloader/HTTP tests |
| ACQ-04 | All required shards and metadata verified | PASS | Digest/size/GGUF validation tests; live digests |
| ACQ-05 | Interrupted downloads can resume | PASS | Range resume/restart recovery tests |
| ENR-01 | Native ENR downloads use ENR acquisition implementation | PASS | `EnrModelProvider` + resolver/downloader/store tests |
| ENR-02 | Native ENR storage under `<workspace>/models/<name>/` | PASS | Downloader/integration destination assertions |
| ENR-03 | ENR downloads never invoke Ollama | PASS | Ollama mock zero-request/pull/create assertions |
| ENR-04 | ENR downloads never register in Ollama | PASS | Ollama storage/inventory assertions |
| ENR-05 | ENR inventory independent of Ollama | PASS | Separate provider endpoints, UI sections, restart test |
| OLL-01 | Existing Ollama pull continues to work | PASS | Existing + integration Ollama pull tests |
| UI-01 | Provider dropdown includes ENR and Ollama | PASS | providers API + served app.js assertions |
| UI-02 | Source and target provider clearly distinguished | PASS | Labeled target provider/source UI assets + API rejection tests |
| UI-03 | Progress and history identify provider ownership | PASS | Download history UI + details API tests |
| UI-04 | Installed ENR and Ollama models displayed separately | PASS | Two provider sections + separate inventory endpoints |
| API-01 | Provider-specific APIs enforce routing | PASS | Cross-provider rejection + provider route tests |
| LIFE-01 | Incomplete models cannot be loaded as installed | PASS | Staging outside ModelStore; failed/incomplete tests |
| LIFE-02 | Existing models survive unsuccessful replacement | PASS | Failed replacement preservation test |
| TEST-01 | Provider isolation tests pass | PASS | Unified isolation + restart + removal tests |
| TEST-02 | Sharded artifact discovery/download tests pass | PASS | Resolver 16 + downloader 19 tests |
| TEST-03 | Real ENR model-store integration verified | PARTIAL | Real local Qwen4 ModelStore/GgufReader/adapter readiness verified; full real 35 GB target download/install not executed |
| TEST-04 | Existing ENR regression suites pass | PASS | Full reactor 791/0/0/107 |

## 13. Final Status

**COMPLETED_WITH_LIMITATIONS**

The unified ENR acquisition pipeline, provider isolation, storage, API, UI, policies, tests and real discovery/local-model verification are implemented and pass the full regression suite. The remaining limitations are explicitly disclosed above, principally the unexecuted full 35.18 GB live Qwen4 `UD-Q4_K_M` download/install and native inference, and absence of automated browser click-through testing. No Git add/commit/push/reset/clean/stash operations were performed; all existing uncommitted work and user model artifacts were preserved.
