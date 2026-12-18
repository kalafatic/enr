# ENR Quality Benchmark

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126` · **Mode:** verification

Frozen clean quality run from 2026-12-17 (same code for Llama/MIMO/Qwen4), 20 deterministic temperature-0 prompts per architecture covering factual, extraction, summarization, JSON, structured output, arithmetic, logic, Java generation/correction, long-context retrieval, instruction following, stop/EOS, multi-turn, tool formatting, and reasoning/final-answer separation.

## Results

| Architecture | ENR pass | Ollama pass | Divergences | Notes |
|---|---|---|---|---|
| Llama 3.2 3B | 17/20 | 17/20 | 3 | Shared failures `extract_csv`, `math_apples`, `code_trace`; `json_object`/`java_fib` formatting-only (both pass); `extract_csv` both fail (different prose). Both long-context answers exact (`COBALT-2749`, `ZEBRA-8317`); Java compiles; JSON parses. |
| MIMO/Qwen35 | 19/20 | 19/20 | 0 | Both fail only the ambiguous `extract_csv`; both long-context retrieval pass; 0 normalized-output differences. |
| Qwen4 | n/a (no Ollama) | — | — | ENR real generation coherent; single-word test returns `Paris` with **no reasoning leak** after the reasoning/final-answer split (see below). |
| DeepSeek | FAIL (native) | " 4" (correct) | — | ENR native generation broken (see correctness report); Ollama correct. |

## Reasoning / final-answer separation (new)

- `ReasoningContentTest` 8/8; API check on MIMO: `content='Paris'` with no `<think>` leak and no `reasoning_content` for an empty reasoning block; reasoning is surfaced separately via `reasoning_content`/`thinking` when present.
- Qwen4 concise-answer test: returns the correct single answer with reasoning separated from final content (per the implemented splitter); full 20-case Qwen4 suite is **NOT_COMPLETED** (no Ollama reference + GPU contention).

## Status

Quality (Llama/MIMO): **PASS** (no unexplained regression vs Ollama). Reasoning separation: **PASS** (unit + MIMO API). Qwen4 20-case suite: **NOT_TESTED/BLOCKED**. DeepSeek native quality: **FAIL** (generation broken).
