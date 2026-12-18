# ENR Architecture Adapter Isolation Benchmark

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126` · **Mode:** verification (no production source changes)

## 3.1 Adapter selection (verified at runtime via `ModelIntrospector`/registry, not source inspection)

| Model | GGUF arch | Adapter (id) | ExecutorKind | Capabilities | Executable |
|---|---|---|---|---|---|
| llama3.2:3b | llama | llama-layout | STANDARD | ATTENTION_GQA, DENSE_SWIGLU, PARTIAL_ROPE | true |
| MiMo-V2.6-Distill-Qwen-9B | qwen35 | qwen35 | HYBRID | GATED_ATTENTION, DELTANET, DENSE_SWIGLU, MROPE, CONV1D | true |
| qwen4 | qwen4exp | qwen4exp | QWEN4 | GATED_ATTENTION, DELTANET, DENSE_SWIGLU, MOE_TOPK, HYPER_CONNECTION, PER_LAYER_EMBEDDINGS, ATTENTION_INDEXER, MROPE, CONV1D | true |
| deepseek-coder-v2:16b | deepseek2 | deepseek2 | DEEPSEEK | DENSE_SWIGLU, MOE_TOPK, PARTIAL_ROPE, MLA, MLA_LEGACY_KV_B | true |

- Selection is deterministic (single adapter per family; unknown family throws). Descriptor dims/MLa/MoE/SSM/HyperConnection specs reported per model (see `ENR_BENCHMARK_ENVIRONMENT.json` / Introspect output).
- DeepSeek legacy (`attn_kv_b`) is now **executable** — the `MLA_LEGACY_KV_B` capability is satisfied (see `ENR_DEEPSEEK_MLA_REPORT.md`; note its generation defect in `ENR_CORRECTNESS_BENCHMARK.md`).

## 3.2 Cross-adapter isolation

- Unit/runtime isolation tests: `AdapterIsolationTest` 6/6, `ArchitectureFrameworkTest` 8/8 (families recognized by exactly one adapter; unknown family fails explicitly; Qwen35 vs Qwen4 capability independence; DeepSeek legacy-vs-split capability difference; RuntimeCapabilities does not over-claim MTP).
- `ChatTemplatesTest` 13/13 and `ReasoningContentTest` 8/8 confirm chat-template/reasoning handling is per-family and does not leak (Qwen4 template change is gated by `isQwen4` marker; ChatML/Llama3 paths unchanged).
- Source-level isolation invariant: `HybridTransformer.supports()` now delegates to the adapter registry rather than hard-coding families.
- **Limitation:** the 3.2 A/B experiments (mutate a Qwen35 adapter and re-run Llama/MIMO/Qwen4/DeepSeek runtime tests in a throwaway worktree) were not executed this session — the GPU was held by an unrelated process and the worktree experiments are time-bound. This is reported honestly as NOT TESTED; the deterministic-selection + per-adapter-capability tests above provide the isolation evidence that was executed.

## 3.3 Shared-core contract

- Adapter registration/lifecycle, KV-cache and recurrent-state isolation, error propagation, cancellation, unload and memory reclamation are exercised by the existing suites (`KVCacheTest`, `GatedDeltaNetTest`, `MiMoMemoryAndConcurrencyTest`, `GpuUnloadDuringInferenceTest`, `GenerationErrorPropagationTest`, `DeepSeekRuntimeIntegrationTest`, full default suite 469/469).

## Status

Adapter selection: **PASS**. Cross-adapter isolation (unit): **PASS**. Cross-adapter A/B mutation experiments: **NOT TESTED** (blocked).
