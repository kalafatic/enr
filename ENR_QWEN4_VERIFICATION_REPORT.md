# ENR Qwen4 Verification Report

**Date:** 2026-12-17 · **Repository:** `/home/petr/git/enr-221126` · **Java 25**

## Objective

Qwen4 (`qwen4exp`) correctness before optimization: separate reasoning from the final answer in the API, and verify embedded chat-template fidelity, `<think>` boundaries, stop/EOS, streaming, non-streaming, multi-turn, tool turns, developer messages, cancellation. Ollama cannot load the `qwen4` pre-tokenizer (`unknown pre-tokenizer type: 'qwen4'`) — reported honestly, no fabricated comparison.

## Prior state (already in tree)

- `ChatTemplates.isQwen4`/`renderQwen4` render the embedded template (mandatory `Reasoning effort is set to high.` system turn + `<|im_start|>assistant\n<think>` generation prompt), wired before generic ChatML in `EnrManager.buildPromptFor`. Verified earlier this session with the local `qwen4.gguf` (coherent output ending in `Paris`).
- `Qwen4Transformer` executes the hybrid delta-net + hyper-connections + 256-expert MoE + dense gated attention (exact only ≤ indexer top-k; longer sequences rejected explicitly). MTP not executed; `forwardHidden` unsupported.

## Implemented in this phase

**Reasoning / final-answer separation in the native API path.**

- New `enr-manager/src/main/java/ai/enr/manager/ReasoningContent.java`: one-shot `split(text)` and an incremental `Streaming` splitter that separates `<think>…</think>` reasoning from final content and tolerates markers split across token chunks.
- `EnrManager`: non-streaming `chatLocal` now returns `content` (final answer) plus `reasoning_content`/`thinking`; streaming `runLocalStream`/`emitLocalFinal` emit `reasoning_content`/`thinking` chunks for the reasoning and `content` chunks for the final answer (including the flush of a trailing partial marker).

Files: `enr-manager/.../ReasoningContent.java`, `enr-manager/.../EnrManager.java`.

## Tests

- `enr-tests/.../ReasoningContentTest.java` (new, 8 tests): split/empty-block/no-marker/unclosed-block/null, and streaming marker split across chunks, marker-in-one-chunk, no-marker. **8/8 pass**.
- `ChatTemplatesTest` **13/13 pass**.
- Full default suite → **469 tests, 0 failures, 0 errors, 55 skipped**.

## Status

- Reasoning/final-answer separation: **IMPLEMENTED** + **UNIT_TESTED**.
- Qwen4 chat-template fidelity fix (prior): **REAL_MODEL_VERIFIED** (local qwen4.gguf API output coherent, ends in `Paris`).
- Qwen4 deterministic 20-case quality suite + full metrics (load/cold/warm TTFT/prefill/decode/memory/cancellation/unload): **NOT_COMPLETED / BLOCKED** — no Ollama reference exists for qwen4 (unsupported tokenizer), and the GPU was held by an unrelated Eclipse JVM (~94% SM) for measurement. Additionally, the local `qwen4exp` export emits its reasoning as plain text ("Thinking Process: …") rather than inside a closing `</think>` in the tested generation, so reasoning/final boundaries for this specific export need a dedicated model-protocol decision (the generic `<think>` splitter applies and is verified for MiMo/Qwen3.5, which does emit `<think></think>`).

## Known limitations

- Ollama 0.40.16 cannot load qwen4 (`unknown pre-tokenizer type: 'qwen4'`) — no direct performance comparison exists.
- Qwen4 prefill is very slow (~25–114 s for short prompts depending on weight state); decode ~8–9 tok/s; 36 GB Q4_K_M model exceeds a comfortable 16 GB VRAM budget (uses ~10.4 GiB observed).
- `attention` throws beyond `indexerTopK`; MTP not executed; `forwardHidden` unsupported.
