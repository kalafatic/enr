# ENR Qwen4 Validation Report

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126`

## Verified

- Architecture detection: `qwen4exp` → `Qwen4ExpAdapter` (QWEN4), executable. Tokenizer/chat template: `isQwen4` renders the embedded template (`Reasoning effort is set to high.` + `<|im_start|>assistant\n<think>`).
- Reasoning/final-answer separation: `ReasoningContent` (one-shot + streaming splitter) wired into `EnrManager`; `content` is the final answer, `reasoning_content`/`thinking` separate. `ReasoningContentTest` 8/8; MIMO API returns clean `content='Paris'`.
- Real generation (local `qwen4.gguf`, temp 0): coherent answer ending in `Paris`; finish `stop`.

## Not verified / limitations

- Ollama 0.40.16 cannot load the `qwen4` pre-tokenizer (`unknown pre-tokenizer type: 'qwen4'`) — **no cross-runtime comparison** (reported honestly).
- The local export emits its reasoning as a plain-text `Thinking Process:` section in some runs rather than a `</think>`-closed block; the generic `<think>` splitter applies to MiMo/Qwen3.5 (which does emit `<think></think>`), but a Qwen4-specific reasoning-protocol contract is not finalized.
- Qwen4 deterministic 20-case quality suite + load/TTFT/prefill/decode/memory/cancellation metrics: **NOT_COMPLETED** (GPU contention + no reference; the phase budget was spent on MIMO decode).
- `attention` beyond indexer top-k throws; MTP not executed; `forwardHidden` unsupported.

## Status

- Reasoning/final separation: **IMPLEMENTED + UNIT_TESTED**.
- Qwen4 concise-answer quality: **PARTIAL** (correct answer observed; no strict 20-case suite).
- Full Qwen4 performance/correctness: **NOT_COMPLETED**.
