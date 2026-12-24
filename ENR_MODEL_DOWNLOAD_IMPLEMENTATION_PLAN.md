# ENR Model Download Architecture — Implementation Plan

## 1. Component mapping (reuse existing implementation)

| New/updated component | Existing implementation consumed |
|---|---|
| `ModelAcquisitionRequest` (logical request) | new typed DTO/JSON adapter |
| `ArtifactManifest` + `ArtifactFile` | new resolution output; persisted in `ModelManifest.metadata` |
| `ModelArtifactResolver` | `Catalogs` HF discovery/resolution; `GgufSplit` naming convention; `ModelStore.sanitizeId`; `ArchitectureRegistry` for expected adapter |
| `Catalogs` updates | existing HF tree/download URL builder; extended with revision, recursive discovery, duplicate/missing/total shard validation, digest on `GgufVariant` |
| `ShardedModelDownloader` generalization | existing orchestration/persistence/download listener code extended to `ArtifactManifest`; still transfers every file through `DownloadManager` and imports through `ModelStore.importGgufShards` |
| `DownloadManager` reliability | existing Range resume/SHA verify/cancel loop; add bounded retry and retain `.part` for resume |
| `ModelStore.importGgufShards` | existing sharded import + manifest writer; add move-on-success (avoid duplication) and acquisition metadata; full-shard `verify` |
| `EnrModelProvider` / `EnrModelProviderFactory` | existing `ModelProvider` SPI + service loader; constructed with `ModelProviderContext` (store/catalogs/downloads/acquisition/log/config/unloader) |
| `ModelProviderContext` + factory overload | existing `ModelProviderFactory` extended with default context-aware `create` (Ollama unchanged) |
| `ModelManagementService` | existing provider job owner/persistence/duplicate prevention; add request-based pull, details propagation, ENR provider registration |
| `EnrManager` | existing store/catalogs/downloads/shards/modelManagement wiring; add resolver + discovery/download facade + readiness on acquisition jobs |
| REST handlers | existing `/api/v1/models/providers*`, `/api/v1/models/downloads*`, `/api/v1/hf/*`; add `POST /api/v1/models/discover` and `POST /api/v1/models/download`; adapt pull body and cancel route; no duplicate provider/download infrastructure |
| Control Center `app.js` | existing Model Manager downloads/installed rendering; add provider-aware ENR form, source selection, discovery preview, rich progress and provider-specific inventory |

## 2. Logical acquisition request

JSON fields (accept camelCase and snake_case):
`source` (`huggingface|direct|local|ollama|auto`), `uri`, `name` / `modelName`,
`format` (default `gguf`), `quantization`, `preferredSize` / `maxSize` (string or bytes),
`preferredSizeBytes`, `maxSizeBytes`, `revision`, `targetProvider` (default derived: `enr` for
HF/direct/local, `ollama` for ollama), `targetDirectory` (logical `models/<name>` only),
`architecture` (optional family constraint), `confirmed`.

Routing rules:
- `targetProvider=ollama` only for `source=ollama`; HF/direct/local to Ollama is explicitly rejected
  (never a fake sharded GGUF pull).
- `targetProvider=enr` only for `source=huggingface|direct|local|auto`; `source=ollama` requires
  the separate Ollama migration/import flow.
- ENR destination root is always `config.modelsDir()` (the existing ENR workspace models root);
  `targetDirectory` can only name a single directory under it; absolute paths, `..`, separators and
  escape attempts are rejected.

## 3. Resolution and variant selection

- HF: recursive tree listing at requested revision (default `main`); group shards by prefix with
  strict checks: duplicate shard index/path, conflicting `of-NNNNN`, gap/missing index, out-of-range.
- Format: `gguf` implemented (single + sharded). `evo` single file supported for direct/local.
  `safetensors` and unknown formats are rejected explicitly as unsupported (no false claim).
- Quantization: explicit request/URI suffix (`OWNER/REPO:QUANT`, `hf:...`) matched via
  `Catalogs.matchesQuant`; ambiguity/missing lists available variants with total sizes.
- Size: discovery reports complete artifact size (sum of all shards), never one shard. With
  `preferredSize`, choose the valid variant with minimum absolute difference; with `maxSizeBytes`,
  exclude larger variants and choose closest/largest-within-budget; explicit quantization must also
  satisfy max size or fail with alternatives. No silent incompatible selection.
- Direct URL: http/https only; safe leaf filename; size/digest discovered from HTTP when possible;
  verification requirement recorded.
- Local: regular file or directory of GGUF(s); shards grouped/validated like HF; copied into ENR
  staging/imported into workspace (no outside writes).
- Manifest includes logical id, source, source identity (repo/url/local path), revision, format,
  quantization, architecture if known/requested, ordered files (name/path/url/size/digest/index),
  total expected size, destination id/directory, verification requirements, dependencies and
  warnings.

## 4. Download, verify, register

- `ShardedModelDownloader` generalized to manifest jobs with stable staging keyed by destination +
  source identity so retries reuse verified shards and `.part` resumes via Range.
- `DownloadManager` bounded retries for transient HTTP/5xx/429/IO failures; 4xx non-retryable;
  cancellation supported; `.part` preserved for resume. Verified shards are never deleted on a
  different shard failure.
- All files verified (SHA-256 when source digest present), ordered shard set validated, then full
  logical model validated via `GgufReader` (split-aware, no concatenation) in staging.
- Architecture constraint checked; `ModelStore.importGgufShards(..., move=true, acquisitionMeta)`
  moves files into `<modelsDir>/<id>/` (preserving original shard names, no duplication) and writes
  enriched `manifest.json`; failure rolls back target dir; staging cleaned only on success.
- After registration: resolve adapter via `ArchitectureRegistry` and evaluate `NativeReadiness`.
  Artifact is kept even when adapter/readiness is unavailable; job reports `registered_id`,
  architecture, adapter, `native_ready=false` + reason; download does not auto-load the model.
- Disk-space check before start; duplicate active job protection; refusal to overwrite existing
  registered model; path containment checks.

## 5. Provider isolation and registration

- New `EnrModelProvider` (`id=enr`, `displayName="ENR Native"`) registered in
  `META-INF/services` and enabled by default in `configsFromJson` unless `enr.enabled=false`.
- Capabilities: `MODEL_PULL`, `MODEL_LIST`, `MODEL_REMOVE`, `DOWNLOAD_PROGRESS`, `MODEL_METADATA`,
  `MODEL_DISCOVERY`.
- ENR pull uses `ModelArtifactResolver` + `ShardedModelDownloader` + `ModelStore`; never references
  `OllamaModelProvider`, Ollama endpoints, Ollama storage or `/api/*` Ollama calls.
- ENR inventory = `ModelStore.managedModels()` only; Ollama inventory = Ollama `/api/tags` only.
- ENR removal unloads if loaded, then removes managed workspace directory only.
- Ollama provider remains unchanged; pull path remains Ollama API.

## 6. API contracts

- `POST /api/v1/models/discover` — validate logical request, resolve preview (resolved manifest,
  variants/alternatives, file count, total bytes, destination, expected adapter, warnings); no
  download.
- `POST /api/v1/models/download` — validate + resolve/confirm, route `targetProvider` (`enr` ->
  `ModelManagementService.pullModel("enr", request)`; `ollama` -> existing Ollama provider pull),
  return job handle and resolved preview.
- `POST /api/v1/models/providers/{provider}/pull` — preserves Ollama (`{model}`); for `enr` accepts
  either `{model}` logical URI or full acquisition request body and delegates to native provider.
- `GET /api/v1/models/downloads`, `GET /api/v1/models/downloads/{id}` — provider jobs including ENR
  rich status/details (`registered_id`, `architecture`, `adapter_id`, `native_ready`, files/layers,
  current file, speed, ETA, verification/registration state).
- `DELETE|POST /api/v1/models/downloads/{id}[/cancel]` — cancel active job.
- `GET /api/v1/models/providers/enr/installed`, `GET /api/v1/models/providers/ollama/installed` —
  separate inventories; `DELETE /api/v1/models/providers/{provider}/{id}` provider-specific removal.
- Existing `/api/v1/hf/*`, `/api/v1/catalog/pull` preserved and backed by the same resolver/download
  implementation where applicable.

## 7. UI behavior

- Provider selector from `/api/v1/models/providers` now shows `ENR Native (enr)` and
  `Ollama (ollama)`.
- ENR form: source (Hugging Face / Direct URL / Local path), URI/repository, optional name,
  quantization, format, preferred size/max size, revision; Discover button; preview card showing
  resolved model/source/architecture/format/quant/file count/complete size/target provider/
  destination/expected adapter/warnings and variant chooser when required; Download button after
  preview; one operation starts all shards.
- Ollama form remains model identifier + Pull Model calling Ollama provider pull only.
- Downloads card shows provider/model, overall progress, current file, completed/total files,
  bytes, speed/ETA, verification/registration status, failures, cancel; sharded artifacts are one
  logical operation.
- Installed Models section retitled per provider display name, sourced from that provider's actual
  registry, with provider-specific removal.

## 8. Verification plan

- Unit resolver tests: single file, sharded GGUF, missing shard, invalid/duplicate numbering,
  conflicting totals, quant selection, preferred/min/max size selection, revision URLs, unsupported
  format, destination escape rejection.
- Download tests: multi-file complete, checksum mismatch/verify, Range resume, cancellation, retry,
  partial failure preserving verified shards, restart recovery, atomic import/move, duplicate job
  protection, disk-space refusal.
- Provider isolation: ENR provider acquisition against local HF mock while Ollama mock counts
  requests (must remain 0); files under configured modelsDir; only ENR store changed; Ollama storage
  untouched; Ollama pull still hits Ollama API and does not register in ENR store.
- HTTP/UI tests: `discover`, `download`, downloads status/cancel, provider inventories, app.js
  controls/provider routing.
- Live integration: discover/resolve `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_M` against real HF API;
  validate two shards and total 35,184,587,040 B; perform full download/registration where network
  throughput permits without duplicating existing local artifacts; otherwise document exact
  unexecuted live download step and verify full pipeline against local multi-shard HTTP fixture +
  real Qwen4 metadata adapter detection.
