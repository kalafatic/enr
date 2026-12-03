# ENR — Dual Inference Runtime: Architecture Audit

Phase 1 deliverable. Investigated against the actual source in `/home/petr/git/enr-221126`
(no capability is assumed from names or docs alone).

## 1. Executive summary

ENR already contains a **complete, working native LLM inference engine** (llama-family GGUF +
`.evo` models, CPU and CUDA backends, KV cache, sampling, streaming, cancellation) and a
**complete Ollama-compatible API surface**. What is missing for the dual-backend objective is
the *orchestration layer*: there is no backend abstraction, no automatic Ollama detection, no
runtime failover/recovery, no unified model registry with backend availability, and **native
embeddings are not implemented** (currently proxy-only, returning `501` for local models).

The routing between "native" and "external provider (incl. Ollama)" already exists inside
`EnrManager`/`ModelRouter` (LOCAL → native runtime, PROVIDER → `ProviderClient`). Ollama can
already be used as an inference provider, but only when explicitly configured — there is no
automatic discovery or failover, which is the central new capability this task requires.

## 2. Capability classification

| Capability | Status | Evidence |
|---|---|---|
| GGUF v2/v3 loading (llama family) | **FULLY IMPLEMENTED** | `loader/gguf/GgufReader.java` (mmap, quantized weights, tokenizer, RoPE metadata) |
| `.evo` model loading (v1 + v2) | **FULLY IMPLEMENTED** | `loader/evo/EvoModelReader.java`, `EvoV1Reader.java` |
| Native transformer inference | **FULLY IMPLEMENTED** | `inference/Transformer.java` (RMSNorm, RoPE + sinusoidal PE, GQA, SwiGLU FFN, tied/un-tied output) |
| Generation loop (prefill + decode) | **FULLY IMPLEMENTED** | `inference/GenerationEngine.java` (KV cache, streaming listener, stop tokens, cancellation) |
| KV cache | **FULLY IMPLEMENTED** | `inference/KVCache.java` |
| Sampling (temp, top-k, top-p, repeat/freq/presence penalty, greedy, seed) | **FULLY IMPLEMENTED** | `inference/sample/Sampler.java`, `SamplingConfig.java` |
| CPU inference (SIMD) | **FULLY IMPLEMENTED** | `compute/cpu/CpuBackend.java`, `SimdOps.java` |
| CUDA inference (FFM + PTX, VRAM accounting) | **FULLY IMPLEMENTED** | `compute/cuda/CudaBackend.java`, `CudaDriver.java` (verified by `CudaInferenceIntegrationTest` vs CPU + llama.cpp oracle) |
| Tokenization / detokenization (BPE, byte fallback, incremental decode) | **FULLY IMPLEMENTED** | `tokenizer/EvoBpeTokenizer.java` |
| Model lifecycle (load/unload/evict, residency, session guard) | **FULLY IMPLEMENTED** | `runtime/ModelManager.java`, `ModelInstance.java` |
| Streaming token generation | **FULLY IMPLEMENTED** | `runtime/EnrRuntime.inferStream`, `EnrManager.chatStream`, Ollama NDJSON + OpenAI SSE handlers |
| Cancellation | **FULLY IMPLEMENTED** | `EnrRuntime.cancelStream`, session cancellation, client-disconnect handling |
| Ollama-compatible REST (`/api/tags`, `/api/show`, `/api/chat`, `/api/generate`, `/api/ps`, `/api/version`, `/api/pull`, `/api/delete`, `/api/copy`) | **FULLY IMPLEMENTED** | `server/OllamaApiHandlers.java` |
| OpenAI-compatible REST (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`) | **PARTIALLY IMPLEMENTED** | `server/OpenAiApiHandlers.java` — embeddings are proxy-only |
| Ollama as an inference provider | **PARTIALLY IMPLEMENTED** | `ProviderType.OLLAMA` → `ProviderClient` via Ollama `/v1` OpenAI surface; no auto-detection |
| Ollama model management (pull/list/remove/describe) | **FULLY IMPLEMENTED** | `models/ollama/OllamaModelProvider.java` |
| Native embeddings (`/api/embed`, `/api/embeddings`, `/v1/embeddings`) | **NOT IMPLEMENTED** (proxy only) | `OllamaApiHandlers.embed` returns `501` for LOCAL; `OpenAiApiHandlers.embeddings` returns `501` for LOCAL; no `/api/embeddings` route |
| Native sampling parameter passthrough (top_p/top_k/repeat_penalty/stop) | **PARTIALLY IMPLEMENTED** | `EnrManager.samplingFrom` maps only temperature+seed; `stopTokensFrom` always empty |
| Backend abstraction (`InferenceBackend`) | **NOT IMPLEMENTED** | no such type; routing is inline in `EnrManager` |
| Backend Manager + states + discovery | **NOT IMPLEMENTED** | no `BackendManager`; no automatic Ollama probe |
| Backend monitoring / failover / recovery | **NOT IMPLEMENTED** | no runtime monitoring of Ollama availability |
| Unified model registry (native + Ollama + `.evo`, backend availability) | **PARTIALLY IMPLEMENTED** | `EnrManager.listModels` (store+runtime) + `ProviderRegistry` are separate; no merged catalog with a "can actually run" flag |
| Observability (active backend, backend status) | **PARTIALLY IMPLEMENTED** | dashboard/diagnostics expose runtime + hardware but no backend concept |

## 3. Reusable components (no new implementation needed)

- `inference.*` — Transformer, GenerationEngine, Sampler, KVCache, ModelWeights, InferenceSession.
- `loader.*` — GGUF + EVO readers, TensorStore/TensorStores (mmap/lazy/quantized).
- `compute.*` — CPU/CUDA backends and `Backends` discovery.
- `runtime.*` — EnrRuntime, ModelManager, SessionManager, Metrics.
- `tokenizer.EvoBpeTokenizer`.
- `manager.provider.*` — Provider/ProviderType/ProviderClient/ProviderRegistry.
- `manager.models.ollama.OllamaModelProvider` — Ollama model management.
- `server.*` — API handlers (Ollama + OpenAI + native + family).

## 4. Gaps to implement

1. **`InferenceBackend` abstraction** — a single contract implemented by Native and Ollama
   backends (chat, chatStream, embeddings, listModels, available/status).
2. **`BackendManager`** — state machine (`INITIALIZING`, `OLLAMA_AVAILABLE`, `NATIVE_AVAILABLE`,
   `OLLAMA_ACTIVE`, `NATIVE_ACTIVE`, `SWITCHING_BACKEND`, `DEGRADED`, `ERROR`), automatic Ollama
   detection, periodic monitoring, thread-safe failover to Native and optional return to Ollama,
   never interrupting in-flight requests.
3. **Unified model registry** — one catalog merging native (`.evo`/GGUF) and Ollama models with
   backend availability and a "runnable" flag.
4. **Native embeddings** — hidden-state embedding extraction so `/api/embed`, `/api/embeddings`,
   and `/v1/embeddings` work without Ollama.
5. **Native sampling/stop passthrough** — forward top_p/top_k/repeat_penalty/stop to the native
   sampler.
6. **Status/diagnostics integration** — expose active backend and per-backend availability.
7. **Tests** — scenarios A–E with a real local GGUF and a mock Ollama server.

## 5. Implementation map

- **Phase 2 — Backend abstraction:** new `ai.enr.manager.backend` package
  (`InferenceBackend`, `BackendManager`, `BackendState`).
- **Phase 3 — Native inference:** reuse existing engine; add hidden-state embeddings + sampling
  passthrough.
- **Phase 4 — Ollama backend:** wrap the existing Ollama integration behind `InferenceBackend`.
- **Phase 5 — Switching:** discovery + monitoring + failover + recovery in `BackendManager`.
- **Phase 6 — API compatibility:** ensure `/api/embed`, `/api/embeddings`, `/api/chat`,
  `/api/generate` behave identically across backends.
- **Phase 7 — Validation:** scenario tests A–E.
