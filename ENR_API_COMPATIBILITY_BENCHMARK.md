# ENR API Compatibility Benchmark

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126` · **Mode:** verification

## Endpoints exercised (current build)

- `GET /api/v1/health` → `{"status":"healthy"}`; `GET /api/version` → ENR 2.6.12; Ollama `/api/version` → 0.40.16.
- Model loading/unloading via `/api/v1/models/start` / `/api/v1/models/stop` — worked for Llama, MIMO, Qwen4, DeepSeek (DeepSeek load succeeded; generation failed — see correctness report).
- `/api/chat` non-streaming: ENR returns `content`, `reasoning_content`/`thinking` (when reasoning present), `backend=ENR_NATIVE`, `done_reason`, `prompt_eval_count`/`eval_count`. Backend routing proof: native requests return `backend=ENR_NATIVE` (no silent fallback; `fallback:false`).
- Unknown model → ENR 404 (`Model ... is not registered ...`), Ollama 404 — both correct.
- Streaming + cancellation/recovery: verified in the frozen clean benchmark for Llama and MIMO (close-after-first-chunk → recovery OK).

## Frozen clean reference (2026-12-17, same code)

- `/api/version` latency median: ENR 0.292–0.537 ms, Ollama 0.446–0.647 ms.
- `/api/chat` and `/api/generate` non-streaming OK for both engines (ENR `backend=ENR_NATIVE`).
- OpenAI-compatible `/v1` and native `/enr/v1` endpoints present (server adapters map `reasoning_content`/`thinking`).

## Compatibility notes

- ENR `content` for MIMO returns the clean final answer (`Paris`), not the raw `<think>…</think>` — consistent with Ollama's final-content semantics plus the reasoning split.
- Provider modes: explicit `ENR_NATIVE` never silently uses Ollama; routing is deterministic (verified by `TwoModeRoutingTest` 27/27, `OllamaCompatibilityTest`, `ApiIntegrationTest` in the 469-test suite).

## Status

API compatibility: **PASS** (schema/status/backend proof/streaming/cancellation/errors verified; latency figures from the frozen clean run).
