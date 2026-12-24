# ENR Unified Model Acquisition and Download — Implementation Report

## 1. Executive Summary

Implemented a unified, architecture-independent ENR native model acquisition workflow that:

- resolves one logical request (Hugging Face repository, direct URL or local path, with optional quantization, format, preferred/max size, revision, architecture and destination name) into a complete artifact manifest;
- validates shard numbering and calculates complete multi-file sizes before download;
- previews the resolved files, destination, target provider and verification requirements without downloading;
- downloads all files/shards of one logical model in a single operation through the existing `DownloadManager` and generalized `ShardedModelDownloader`;
- verifies SHA-256 and GGUF validity, resumes/retries/cancels, preserves partial state for recovery, and imports verified files atomically into `<ENR_WORKSPACE>/models/<model-name>/`;
- registers the model in `ModelStore`, resolves its architecture adapter and reports native inference readiness without auto-loading it;
- keeps ENR Native (`enr`) and Ollama (`ollama`) inventories and download paths strictly separate;
- exposes REST discovery/download/provider routes and a provider-aware Model Manager UI.

Verified by 32 new automated tests and the full reactor test suite. Real `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_M` discovery and ranged artifact reachability were verified live; the full 35.18 GB download and inference load were **not executed** (see §8).

## 2. Root Cause and Technical Rationale

Before this change:

- `ModelManagementService.configsFromJson()` registered only the Ollama provider through `ServiceLoader`.
- The Model Manager UI always called `/api/v1/models/providers/{provider}/pull`, which reached Ollama `/api/pull`.
- The existing Hugging Face sharded downloader (`Catalogs`, `ShardedModelDownloader`, `/api/v1/hf/*`, `/api/v1/catalog/pull`) was disconnected from the provider form and did not expose a unified logical discovery/download workflow.
- There was no shared destination/adapter/readiness contract for ENR-native acquisition.

The fix adds a source-independent resolution layer (`ModelArtifactResolver`) and an ENR provider (`EnrModelProvider`) that orchestrate existing ENR components (`Catalogs`, `DownloadManager`, `ShardedModelDownloader`, `ModelStore`, `GgufReader`, `ArchitectureRegistry`, `NativeReadiness`). No second downloader, store, registry, event bus or provider engine was introduced.

## 3. Implemented Architecture

### Resolution and request model

- `ModelAcquisitionRequest` parses camel/snake-case JSON fields for source, URI/model, name, format, quantization, preferred/max size (byte strings such as `35GB` or numbers), revision, target provider, target directory and architecture.
- Destination IDs are sanitized single relative names under the configured `config.modelsDir()`; absolute paths, `..`, nested paths and traversal attempts are rejected.
- `ModelArtifactResolver` handles Hugging Face, direct URL and local path sources:
  - Hugging Face recursive tree discovery with requested revision;
  - shard grouping and validation (missing, out-of-range, conflicting totals, duplicates);
  - quantization selection, including exact-tag preference and `repo:quant` URI syntax;
  - preferred/max size selection and explicit selection errors with available variants;
  - single-file and sharded GGUF support plus single-file EVO support;
  - explicit rejection of unsupported formats (for example Safetensors);
  - preview JSON with complete `total_bytes`, `file_count`, files, digests, destination and expected adapter.

### Download, verification and import

- `DownloadManager` now performs bounded retries (default 3 attempts), retries transient 5xx/429/408 and I/O failures, does not retry ordinary 4xx errors, and preserves `.part` files on cancellation for HTTP Range resume.
- `ShardedModelDownloader` is generalized around `ArtifactManifest`:
  - one job for all files/shards;
  - verified-existing-file reuse, local-source copying, HTTP transfer through `DownloadManager`;
  - partial-failure preservation of verified shards and `.part` files;
  - duplicate active-key protection, disk-space check and refusal to overwrite an installed/non-empty model;
  - restart recovery from persisted jobs;
  - full split-aware `GgufReader` validation before import;
  - atomic move import into `ModelStore`; EVO single-file import uses `ModelStore.registerImportedArtifact`;
  - adapter lookup via `ArchitectureRegistry` and readiness via `NativeReadiness`, keeping artifacts even when no adapter is registered and reporting `native_ready=false`;
  - rich progress and snapshot JSON (current file, speed, ETA, per-file status, verification, registration, warnings).

### Provider separation

- `ModelProviderContext` supplies ENR store/catalogs/downloads/acquisition/resolver/config and an unload callback.
- `EnrModelProvider` (`id=enr`, `displayName="ENR Native"`, capabilities including `MODEL_PULL`, `MODEL_DISCOVERY`, `MODEL_LIST`, `MODEL_REMOVE`, `DOWNLOAD_PROGRESS`, `MODEL_METADATA`) is registered through `META-INF/services/ai.enr.manager.models.ModelProviderFactory` and enabled by default unless `enr.enabled=false`.
- ENR acquisition never invokes Ollama `/api/pull`, `/api/create` or `/api/copy`, never writes Ollama storage and never registers in Ollama.
- Ollama requests remain on `OllamaModelProvider` using Ollama `/api/pull` and `/api/tags`; Hugging Face/direct/local artifacts cannot be routed to `targetProvider=ollama`, and `source=ollama` is rejected by ENR acquisition.
- Model Manager UI renders separate ENR Native/Ollama provider forms and provider-specific installed inventories.

### REST API

New routes:

- `POST /api/v1/models/discover` — discovery/preview without download;
- `POST /api/v1/models/download` — validate and start one logical acquisition;
- `POST /api/v1/models/downloads/{id}/cancel` — cancel alias, preserving existing `DELETE /api/v1/models/downloads/{id}`.

Extended existing routes:

- `POST /api/v1/models/providers/enr/pull` accepts the full acquisition request; Ollama `{model}` behavior is preserved and HF-style repositories are rejected before reaching Ollama;
- `GET /api/v1/models/downloads` and `GET /api/v1/models/downloads/{id}` expose rich progress/details;
- `GET /api/v1/models/providers/enr/installed` and `/ollama/installed` enumerate their own inventories.

Selection conflicts return HTTP 409 `SELECTION_REQUIRED` with variants; invalid requests/format/traversal return 400; discovery failures return 422; existing registered models are never silently replaced (409 `MODEL_EXISTS`).

## 4. Files Created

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
- `enr-tests/src/test/java/ai/enr/tests/RealQwen4ModelDownloadIntegrationTest.java`
- `ENR_MODEL_DOWNLOAD_ARCHITECTURE_DISCOVERY.md`
- `ENR_MODEL_DOWNLOAD_IMPLEMENTATION_PLAN.md`
- `ENR_MODEL_DOWNLOAD_IMPLEMENTATION_REPORT.md` (this report)

## 5. Files Modified

- `enr-manager/src/main/java/ai/enr/manager/catalog/Catalogs.java` — revision-aware shard discovery/resolution, digest-bearing variants, shard validation, download URL construction.
- `enr-manager/src/main/java/ai/enr/manager/download/DownloadManager.java` — bounded retry policy, Range resume, `.part` preservation on cancel.
- `enr-manager/src/main/java/ai/enr/manager/store/ModelStore.java` — sharded move import with rollback/restoration, acquisition metadata, full-shard digest verification, acquisition metadata overload for `registerImportedArtifact`.
- `enr-manager/src/main/java/ai/enr/manager/EnrManager.java` — resolver/context wiring, acquisition APIs (`discoverAcquisition`, `resolveAcquisition`, `startAcquisition`, `nativeReadiness`), provider lifecycle shutdown.
- `enr-manager/src/main/java/ai/enr/manager/models/ModelManagementService.java` — context-aware factories, default `enr` registration, full-request pull with signature duplicate protection, merge/preserve progress details.
- `enr-manager/src/main/java/ai/enr/manager/models/ModelProvider.java`, `ModelProviderFactory.java` — request-aware pull and context-aware factory defaults.
- `enr-manager/src/main/java/ai/enr/manager/models/DownloadLayer.java`, `DownloadProgress.java`, `DownloadStatus.java` — per-file name/details persistence and JSON.
- `enr-manager/src/main/resources/META-INF/services/ai.enr.manager.models.ModelProviderFactory` — registers `OllamaModelProviderFactory` and `EnrModelProviderFactory`.
- `enr-server/src/main/java/ai/enr/server/EnrServer.java` — new model discover/download/cancel routes.
- `enr-server/src/main/java/ai/enr/server/ManagerApiHandlers.java` — handlers, selection errors, ENR provider pull routing, cancel alias, HF-to-Ollama rejection.
- `enr-server/src/main/resources/web/app.js` — Model Manager provider/source forms, discovery preview/variant selection, rich progress, separate provider inventories, preserved Ollama pull flow.
- `enr-tests/src/test/java/ai/enr/tests/MockServers.java` — Ollama mock total request counter for isolation assertions.

## 6. Build and Test Results

### Commands

```bash
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q test
ENR_LIVE_HF=1 JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q -pl enr-tests -am test \
  -Dtest=RealQwen4ModelDownloadIntegrationTest -Dsurefire.failIfNoSpecifiedTests=false
node --check enr-server/src/main/resources/web/app.js
```

### Results

| Suite | Result |
| --- | --- |
| Full reactor `mvn test` | **776 run, 0 failures, 0 errors, 107 skipped** (previous reactor baseline 744 run; +32 new tests) |
| `ModelArtifactResolverTest` (new) | 13 run, 0 failures, 0 errors, 0 skipped |
| `ModelAcquisitionDownloaderTest` (new) | 14 run, 0 failures, 0 errors, 0 skipped |
| `UnifiedModelDownloadIntegrationTest` (new) | 3 run, 0 failures, 0 errors, 0 skipped |
| `RealQwen4ModelDownloadIntegrationTest` (new, live env enabled) | 2 run, 0 failures, 0 errors, 0 skipped |
| `ShardedModelDownloaderTest` (existing, preserved) | 1 run, 0 failures, 0 errors, 0 skipped |
| `ModelManagementHttpTest` | 13 run, 0 failures |
| `ModelManagementServiceTest` | 14 run, 0 failures |
| `HuggingFaceCatalogTest` | 17 run, 0 failures |
| `HuggingFacePullApiTest` | 5 run, 0 failures |

Coverage includes: single/sharded resolution, quant/size/revision selection, URI-embedded quant, ambiguity, shard validation, unsupported format rejection, destination traversal, direct URL, local source, EVO single-file import, full multi-shard download/import/registration, SHA-256 mismatch, corrupt GGUF validation, missing adapter retaining artifact, bounded retry, Range resume after truncated transfer, cancellation preserving partial data, partial-failure shard reuse, restart recovery, duplicate active job protection, duplicate installed model refusal, insufficient disk space, HTTP Range, provider isolation (zero Ollama API traffic/pull/create during ENR acquisition, no Ollama storage writes), Ollama pull preservation without ENR registration, API discovery/download/selection/error routes, and served UI asset contracts.

## 7. Live Hugging Face and Qwen4 Verification

Request: `unsloth/Qwen4-35B-A3B-GGUF`, revision `main`, quantization `UD-Q4_K_M`, format `gguf`, target `enr`.

Executed live discovery result:

- destination: `Qwen4-35B-A3B-UD-Q4_K_M` under the configured ENR workspace models root;
- files: 2 shards, `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` (23,664,328,800 bytes, SHA-256 `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433`) and `Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` (11,520,258,240 bytes, SHA-256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`);
- complete total size: **35,184,587,040 bytes**;
- both resolved URLs were probed with HTTP `Range: bytes=0-3` and returned GGUF magic.

Executed local Qwen4 metadata/adapter check (existing `~/.enr/models/qwen4/qwen4.gguf`, untouched):

- `GgufReader` architecture: `qwen4exp`;
- adapter: `qwen4exp`;
- `NativeReadiness`: `executable=true`, reason `architecture 'qwen4exp' is executable by the ENR native engine`.

### Not Executed / Explicitly Unverified Live Steps

- The complete 35.18 GB `UD-Q4_K_M` live download was **NOT EXECUTED**. A local probe measured roughly 8 MB/s (~1.3 seconds for 10 MB), implying over an hour for both shards; no partial 35 GB artifact was written into the workspace. The complete multi-shard download/import/verification/readiness path was verified with a local HTTP fixture serving split GGUF shards.
- Loading/inference of the downloaded Qwen4 artifact during acquisition was **NOT EXECUTED**; registration explicitly does not load the model, and the integration test verifies the runtime has no loaded model after completion.

## 8. Acceptance Matrix

| ID | Requirement | Status | Evidence |
| --- | --- | --- | --- |
| DL-01 | One logical request resolves Hugging Face/direct/local sources | VERIFIED | `ModelArtifactResolverTest`, live HF discovery |
| DL-02 | Discover all files/shards, validate numbering, compute complete size | VERIFIED | resolver shard/validation tests; live 2-shard 35,184,587,040 B result |
| DL-03 | Select variant by quantization/size/revision, report alternatives | VERIFIED | resolver selection/size/quant/ambiguity tests; HTTP 409 selection test |
| DL-04 | Preview before download with complete size/file count/target/destination | VERIFIED (API); served UI preview code verified, browser E2E not automated | `/models/discover` integration test, `app.js` |
| DL-05 | Download all shards as one operation | VERIFIED | `completeShardedAcquisition...`, HTTP download integration |
| DL-06 | Verify, resume, retry, cancel, preserve partial failure/restart | VERIFIED | downloader tests for checksum, retry, Range resume, cancel, partial reuse, restart recovery |
| DL-07 | Atomic import without unnecessary duplication; refuse replacement | VERIFIED | move-import tests, duplicate active/installed tests, EVO/local import tests |
| ENR-01 | Use configured ENR workspace models root; reject traversal/escape | VERIFIED | request containment tests, HTTP traversal rejection, destination assertions |
| ENR-02 | Register under `models/<name>/` in `ModelStore` with metadata | VERIFIED | downloader/integration assertions on files, manifest, acquisition metadata |
| ENR-03 | Validate through `GgufReader`; reject corrupt artifacts | VERIFIED | corrupt GGUF test, full sharded validation test |
| ENR-04 | Resolve adapter/readiness; missing adapter keeps artifact and reports not ready | VERIFIED | adapter/readiness assertions; explicit missing-adapter registry test |
| ENR-05 | Registration does not load model | VERIFIED | integration test asserts runtime model map is empty after completion |
| ENR-06 | Destination cannot escape workspace / accept arbitrary absolute path | VERIFIED | resolver and HTTP tests |
| ENR-07 | Never silently replace registered/non-empty models | VERIFIED | `existingModelIsNeverSilentlyReplaced`, duplicate protection |
| OLLAMA-01 | ENR acquisition never touches Ollama APIs/storage or routes HF to Ollama | VERIFIED | Ollama mock request/pull/create counters and storage checks; HF-to-Ollama rejections |
| OLLAMA-02 | Ollama pull still uses Ollama API and does not register in ENR store | VERIFIED | `UnifiedModelDownloadIntegrationTest` Ollama pull section |
| UI-01 | Provider selector offers Ollama and ENR Native | VERIFIED at API/served-asset level; browser click-through NOT automated | providers API test and served `app.js` assertions |
| UI-02 | Source distinct from destination provider; HF never sent to Ollama pull | VERIFIED at API/served-asset level | UI asset fields and HTTP rejection test |
| UI-03 | Discovery preview shows complete artifact size/file count | VERIFIED at API/served-asset level | discovery API + `renderDiscoveryPreview` asset check |
| UI-04 | Progress/failure/current file/verification/registration displayed | VERIFIED at API/served-asset level | download details API and `renderModelDownloads` asset check |
| UI-05 | ENR and Ollama inventories separate | VERIFIED | provider-specific installed endpoints and integration assertions |
| API-01 | Discovery endpoint | VERIFIED | `POST /api/v1/models/discover` integration tests |
| API-02 | Download endpoint and error mapping | VERIFIED | `POST /api/v1/models/download`, 202/400/409 integration tests |
| API-03 | Provider pull/inventory/cancel compatibility | VERIFIED | provider route tests, cancel alias test, existing suites |
| TEST-01 | Resolver automated tests | PASS | 13 tests |
| TEST-02 | Downloader automated tests | PASS | 14 tests |
| TEST-03 | Provider isolation, HTTP and UI asset tests | PASS | 3 tests |
| TEST-04 | Real Qwen4 integration | **PARTIAL** | Live discovery + ranged reachability + local real metadata/adapter readiness PASS; full 35 GB live download NOT EXECUTED |

## 9. Manual Verification Instructions

1. Build and run all tests:
   ```bash
   JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn test
   ```
2. Run live Qwen4 discovery and local readiness evidence:
   ```bash
   ENR_LIVE_HF=1 JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q -pl enr-tests -am test \
     -Dtest=RealQwen4ModelDownloadIntegrationTest -Dsurefire.failIfNoSpecifiedTests=false
   ```
3. Start ENR server and open the Control Center Model Manager. Select **ENR Native (enr)**, choose **Hugging Face**, enter `unsloth/Qwen4-35B-A3B-GGUF`, quantization `UD-Q4_K_M`, click **Discover**, confirm two files and total size `35,184,587,040` bytes, then **Download** to exercise the full live acquisition. Alternatively verify API flow:
   ```bash
   curl -s -X POST http://127.0.0.1:<port>/api/v1/models/discover \
     -H 'Content-Type: application/json' \
     -d '{"source":"huggingface","uri":"unsloth/Qwen4-35B-A3B-GGUF","quantization":"UD-Q4_K_M","format":"gguf","revision":"main","targetProvider":"enr"}'
   curl -s -X POST http://127.0.0.1:<port>/api/v1/models/download \
     -H 'Content-Type: application/json' \
     -d '{"source":"huggingface","uri":"unsloth/Qwen4-35B-A3B-GGUF","quantization":"UD-Q4_K_M","format":"gguf","revision":"main","targetProvider":"enr"}'
   ```
4. Confirm files appear under `<ENR_WORKSPACE>/models/Qwen4-35B-A3B-UD-Q4_K_M/` with `manifest.json`, and that the Ollama inventory is unchanged.

## 10. Remaining Issues and Known Limitations

- Full 35.18 GB live Qwen4 download and subsequent inference load were not executed; see §7.
- UI interaction was verified through served assets/API contracts and syntax checking, not a headless browser automation run.
- Format support is intentionally limited to GGUF (single/sharded) and EVO (single file). Safetensors and other formats fail explicitly as unsupported.
- Ollama provider pull rejects slash-scoped identifiers except `library/` to prevent accidental Hugging Face repository routing to Ollama; namespaced Ollama-only identifiers containing a slash must use an appropriate allowed form or be handled via the explicit Ollama flow.
- The pre-existing `BackendManager` background Ollama availability probe remains active at ENR startup; it is independent of acquisition, and isolation tests wait for that startup probe to settle before asserting zero acquisition-time Ollama traffic.
- Existing uncommitted prior work and local model artifacts under `~/.enr/models` were preserved; no Git add/commit/push/reset/clean/stash operations were performed.

## 11. Implementation Status

**IMPLEMENTED and VERIFIED** for the unified ENR Native acquisition workflow, provider isolation, REST API, served UI contract and automated tests.

**PARTIALLY VERIFIED** for real Qwen4 integration: live repository discovery, complete-size/file selection, ranged artifact reachability and local real artifact adapter/readiness were verified; the full 35 GB live download and inference load remain explicitly unexecuted.

**NOT VERIFIED**: browser-driven UI click-through and full live 35 GB Qwen4 download/runtime inference after download.
