# ENR Architecture Isolation Report

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126`

## Adapter selection (verified at runtime via `ModelIntrospector`)

| family | adapter | ExecutorKind | required capabilities |
|---|---|---|---|
| llama / mistral / stablelm / qwen2 / qwen3 / yi / internlm2 | llama-layout | STANDARD | ATTENTION_GQA, DENSE_SWIGLU, PARTIAL_ROPE |
| qwen35 / qwen3next / qwen3_5 | qwen35 | HYBRID | GATED_ATTENTION, DELTANET, DENSE_SWIGLU, MROPE, CONV1D |
| qwen4exp | qwen4exp | QWEN4 | + MOE_TOPK, HYPER_CONNECTION, PER_LAYER_EMBEDDINGS, ATTENTION_INDEXER |
| deepseek2 | deepseek2 | DEEPSEEK | MLA (+ MLA_LEGACY_KV_B when combined `attn_kv_b`), MOE_TOPK, PARTIAL_ROPE, DENSE_SWIGLU |

- Deterministic; unknown families throw (no ambiguous fallback). Capability declarations reflect actual execution (all four `executable=true`).

## Isolation proof (executed)

- `AdapterIsolationTest` 6/6, `ArchitectureFrameworkTest` 8/8, `ChatTemplatesTest` 13/13, `ReasoningContentTest` 8/8; full suite 469/469.
- `HybridTransformer.supports()` delegates to the registry (no hard-coded family list).
- Per-family chat templates gated by distinct markers (Llama3 `<|start_header_id|>`, Qwen4 reasoning-effort marker, generic ChatML); a Qwen4 template change does not alter Llama/MIMO/DeepSeek prompt construction (unit-tested).
- Full-mutation A/B experiments (mutate one adapter in a throwaway worktree, re-run all other adapters) were **NOT executed** this phase (budget). This remains the outstanding item for "independent development" proof beyond unit tests.

## Status

Registry/capability/selection isolation: **PASS**. Cross-adapter A/B mutation proof: **NOT_TESTED**.
