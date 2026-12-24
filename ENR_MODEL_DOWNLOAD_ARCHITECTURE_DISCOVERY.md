# ENR Model Download Architecture — Source-Grounded Discovery

## 1. Exact cause of the current Model Manager routing failure

The Model Manager UI (`enr-server/src/main/resources/web/app.js`, `renderModelManager`) loads
providers from `GET /api/v1/models/providers` (implemented by
`ModelManagementService.providersToJson()` in `enr-manager/.../models/ModelManagementService.java`)
and renders one `<option>` per provider with `MODEL_PULL`.

`ModelManagementService.configsFromJson()` registers:

- `ollama` by default (`OllamaModelProviderFactory`, the only entry in
  `enr-manager/src/main/resources/META-INF/services/ai.enr.manager.models.ModelProviderFactory`);
- any other provider id present in `enr.yaml` `model_providers` that has a `ModelProviderFactory`.

No ENR-native `ModelProviderFactory` or `ModelProvider` exists. Consequently the provider selector
only contains `Ollama (ollama)`.

The UI Pull Model handler always executes:

```js
POST /api/v1/models/providers/{provider}/pull  { model: <input> }
```

With `provider=ollama`, that reaches `ModelManagementService.pullModel("ollama", model)` and
`OllamaModelProvider.pull()`, which sends `POST {ollamaEndpoint}/api/pull` with the entered value.
Therefore a Hugging Face repository such as `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` is sent to
Ollama's `/api/pull` endpoint, producing the observed Ollama registry errors (`manifest: file does
not exist`, sharded GGUF unsupported, Qwen4 pre-tokenizer unsupported by Ollama 0.40.16).

A generalized Hugging Face sharded downloader already exists, but is disconnected from this path:

- `Catalogs.discoverHuggingFaceShards()` / `resolveHuggingFaceSharded()`
- `ShardedModelDownloader` + `DownloadManager`
- `ModelStore.importGgufShards()` + `GgufReader`/`GgufSplit`
- `/api/v1/hf/discover|download|downloads` and `/api/v1/catalog/pull` (not used by the Model
  Manager provider form).

## 2. Existing implementation to reuse

| Capability | Existing component | Gap found |
|---|---|---|
| HF repository tree discovery | `Catalogs` (`discoverHuggingFaceShards`, `resolveHuggingFaceSharded`, `fetchTreeEntries`) | `tree/main` and `resolve/main` hardcoded; root-only fallback; no duplicate shard-number/total consistency checks; no revision support; `GgufVariant` lacks digest |
| Artifact size/selection | `Catalogs.GgufShardSet` / `GgufVariant` | no size-budget / preferred-size selection; no quant selection over sharded sets; no unsupported-format discrimination |
| HTTP transfers | `DownloadManager` | SHA-256 verify, Range resume and cancel exist; no bounded retry; cancels delete `.part`; progress lacks current file/speed/ETA |
| Sharded orchestration | `ShardedModelDownloader` | HF repo+quant only; no abstract manifest/direct/local; staging keyed by random job id (retry loses prior verified shards); copies in `ModelStore.importGgufShards` (duplicates large files); no full `GgufReader` validation/architecture constraint; no native adapter readiness; no listener |
| Model store | `ModelStore` | `importGgufShards` copies; manifest metadata has shard list but no acquisition revision/source manifest; `verify()` checks only first shard; `managedModels()` is suitable ENR-native inventory |
| Native readiness | `NativeReadiness`, `ArchitectureRegistry`, `GgufInspector` | can be applied after registration; currently not reported on download jobs |
| Provider framework | `ModelProvider`, `ModelProviderFactory`, `ModelManagementService` | only Ollama factory; provider pull receives only a string model id (not an acquisition request); no provider context for ENR dependencies |
| UI | `app.js` Model Manager | only provider dropdown + free-text model; no source selector, discovery preview, shard count/size, rich progress, or ENR/Ollama inventory distinction |
| Security/validation | `ModelStore.sanitizeId`, modelsDir containment in `CleanupService`/`ModelStore.remove` | download destination not validated against workspace models root; arbitrary path/URL input not validated |

## 3. Existing behavior to preserve

- Ollama `ModelProvider` and `/api/pull`, `/api/tags`, `/api/show`, `/api/delete` behavior.
- Existing `/api/v1/models/providers`, `/providers/{id}/installed|available|pull`, `/models/downloads`.
- Existing `/api/v1/hf/*` and `/api/v1/catalog/pull` behavior (tests in
  `HuggingFaceCatalogTest`, `HuggingFacePullApiTest`, `RealHuggingFaceRepoTest`).
- Existing `ShardedModelDownloaderTest` expected `start(repo, quant, id)` behavior.
- Existing model store layouts (`modelsDir/<id>/...` and `manifest.json`).
- Existing uncommitted changes in the repository; no Git state-changing operations.
