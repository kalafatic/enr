# ENR Quality Regression Report

**Date:** 2026-12-16  
**Artifact:** `llama3.2:3b`, SHA-256 `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`  
**Reference runtime:** Ollama 0.40.16 (llama.cpp) on the same host/GPU  
**Prior evidence:** `ENR_PERFORMANCE_VALIDATION_REPORT.md` (v2 benchmark, 2026-12-15)

---

## 1. Executive Summary

The v2 quality regression (`COBALT-27` instead of `COBALT-2749`, deterministic EOS
after 6 evaluation tokens) was **not** caused by CUDA kernels, EOS handling, stop
sequences, sampling, KV state, or the faithful Llama-3 date preamble. The first
divergence was in **tokenization**:

- `EvoBpeTokenizer` implemented byte-level BPE merges but ignored the GGUF
  `tokenizer.ggml.pre` field (`llama-bpe`, Llama 3 / tiktoken cl100k style).
- Without the cl100k pre-tokenizer split, numeric runs were merged differently:
  `2023 -> [20,23]`, `2026 -> [20,26]`, `2749 -> [27,49]` instead of
  llama.cpp/Ollama's `[202,3]`, `[202,6]`, `[274,9]`.
- The long-context fact `COBALT-2749` was therefore tokenized as
  `[CO,B,ALT,-,27,49]` instead of `[CO,B,ALT,-,274,9]`. The model's greedy
  distribution under the resulting prompt peaked at `COBALT-27` and then emitted
  EOS (`128009`).

The fix implements the faithful `llama-bpe` pre-tokenization in
`EvoBpeTokenizer` using `tokenizer.ggml.pre` from `TokenizerInfo`/`GgufReader`.
After the fix, ENR's rendered GGUF Llama-3 template prompt token IDs are **exactly
equal** to Ollama's raw prompt token IDs for the same text, and the long-context
prompt deterministically answers `COBALT-2749`.

**Status: IMPLEMENTED / VERIFIED** on the real model (CPU/GPU batch and sequential
prefill agree; regression tests added).

---

## 2. Artifact Prompt / Tokenizer Forensics

### 2.1 Exact effective prompt

The user message used for the quality test (from the benchmark harness) is:

> `The vault code is COBALT-2749.` embedded in a 1000-token repeated English-word
> context, followed by:
> `\n\nWhat is the vault code? Reply with only the code.`

The faithful GGUF Llama-3 chat template rendered by ENR (`ChatTemplates.renderLlama3Template`,
date `15 Dec 2026`) emits:

```text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 15 Dec 2026

<|eot_id|><|start_header_id|>user<|end_header_id|>

<1000-token filler with embedded fact>

What is the vault code? Reply with only the code.<|eot_id|><|start_header_id|>assistant<|end_header_id|>

```

Prompt statistics:
- ENR rendered prompt: 7,113 chars, **1,053 tokens** (BOS `128000` + 1,052 content tokens).
- Ollama `/api/generate` with `template: "{{ .Prompt }}"` on the exact same text
  (without the literal BOS; Ollama auto-prepends `128000`):
  **1,053 prompt tokens**, token IDs byte-for-byte equal to ENR's 1,053 IDs after
  the fix.
- Ollama `/api/chat` uses its own built-in Go template (1,429 chars in `/api/show`)
  which includes **only** `Cutting Knowledge Date` and omits the GGUF template's
  `Today Date` line; it produces 1,043 prompt tokens. This is a constant +10 token
  template difference, not a tokenizer defect. `ENR` follows the GGUF metadata as
  required and does not hard-code Ollama's template.

### 2.2 Tokenizer divergence before remediation

Ollama context IDs (raw template, generated token `8445` excluded) vs ENR content
token IDs (BOS excluded) had identical length (1,052) but three ID replacements:

| Position | Text | ENR before fix | Ollama / llama.cpp |
|---:|---|---|---|
| 11–12 | `2023` | `508, 1419` (`20`,`23`) | `2366, 18` (`202`,`3`) |
| 21–22 | `2026` | `508, 1627` (`20`,`26`) | `2366, 21` (`202`,`6`) |
| 535–536 | `2749` (inside `COBALT-2749`) | `1544, 2491` (`27`,`49`) | `16590, 24` (`274`,`9`) |

The cause: GGUF metadata `tokenizer.ggml.pre = "llama-bpe"` was not parsed or
passed to `EvoBpeTokenizer`; the encoder ran byte-level BPE over the entire text.
llama.cpp's `llama-bpe` pre-tokenizer first splits contractions, optional-space
letter runs, **digit runs of at most 3 characters**, punctuation and whitespace,
then applies BPE merges inside each chunk. `"2023"` therefore splits into
`"202" + "3"` and `"2749"` into `"274" + "9"`.

### 2.3 First output divergence and numerical checks

Before the tokenizer fix, with `temperature=0`, `seed=42`, `top_k=40`,
`top_p=0.9`, `num_ctx=4096`:

| Step | ENR generated token | Token text | EOS logit (`128009`) | Top logits |
|---:|---|---|---:|---|
| 0 | `8445` | `CO` | 5.863 | `8445:23.593`, `4155:15.350`, ... |
| 1 | `33` | `B` | 5.093 | `33:24.642`, ... |
| 2 | `36930` | `ALT` | 3.449 | `36930:27.464`, ... |
| 3 | `12` | `-` | 15.691 | `12:26.070`, `128009:15.691`, ... |
| 4 | `1544` | `27` | 7.108 | `1544:24.002`, ... |
| 5 | `128009` | EOS | **14.521** | `128009:14.521`, `12:13.457`, ... |

`GpuTransformer` batched prefill and `forwardSequential` (token-by-token prefill)
produced identical logits/argmax through all steps (top-5 logits equal to 3
decimals), so the divergence was **not** a CUDA numerical or batch-prefill error.
The model genuinely preferred EOS after `COBALT-27` for the mismatched token
sequence.

After the pre-tokenizer fix, the same prompt and settings produce:

```text
[0] 8445 CO
[1] 33   B
[2] 36930 ALT
[3] 12   -
[4] 16590 274
[5] 24   9
[6] 128009 EOS
```

Decoded answer: **`COBALT-2749`**. Greedy generation was not forced or altered;
EOS is still selected by the sampler when the model emits it. `COBALT-2749` was
also reproduced with the current date (16 Dec 2026), so the date line does not
change the result.

---

## 3. Implementation Changes

| File | Change |
|---|---|
| `enr-model-loader/src/main/java/ai/enr/loader/api/TokenizerInfo.java` | Added `preTokenizer` property parsed from GGUF `tokenizer.ggml.pre` |
| `enr-model-loader/src/main/java/ai/enr/loader/gguf/GgufReader.java` | Reads `tokenizer.ggml.pre` into `TokenizerInfo` |
| `enr-tokenizer/src/main/java/ai/enr/tokenizer/EvoBpeTokenizer.java` | Added pre-tokenizer field and constructor overload; `llama-bpe`/`llama3` uses cl100k regex segmentation before byte-level BPE; legacy no-pre behavior preserved |
| `enr-runtime/src/main/java/ai/enr/runtime/ModelInstance.java` | Passes `TokenizerInfo.preTokenizer()` into the runtime tokenizer |
| `enr-tests/.../ChatMLTokenizationTest.java`, `GpuPrefillAndLifecycleTest.java`, `PrefillPerformanceTest.java`, `Qwen4GenerationTest.java` | Model-derived test tokenizers pass the GGUF pre-tokenizer too |

New/updated tests:
- `enr-tokenizer/src/test/java/ai/enr/tokenizer/LlamaBpePretokenizerTest.java`
  (synthetic merges): verifies `2023 -> [202,3]`, `2749 -> [274,9]`,
  leading-space digit chunking, and that empty pre-tokenizer keeps legacy splits.
- `enr-tests/src/test/java/ai/enr/tests/LlamaQualityRegressionTest.java` (gated
  `-Denr.model.path`): asserts exact real-model token IDs for `2023`, `2026`,
  `2749`, `COBALT-2749`; renders the 1,053-token Llama-3 template prompt and
  verifies end-to-end greedy generation contains `COBALT-2749`.
- Result: `quality regression answer: COBALT-2749` (PASS, run 2026-12-16).

---

## 4. Verification Summary

| Check | Result |
|---|---|
| ENR prompt token IDs == Ollama raw prompt token IDs (1,053 tokens) | **PASS** (exact array equality) |
| Numeric tokenization matches llama.cpp | **PASS** |
| Batched prefill == sequential prefill logits (pre/post) | **PASS** |
| Long-context greedy answer contains `COBALT-2749` | **PASS** |
| `LlamaBpePretokenizerTest` | **PASS** (tokenizer module 16/16 tests) |
| `LlamaQualityRegressionTest` | **PASS** |
| No EOS suppression / forced token overrides | Verified: EOS remains sampler-driven |
| v2 quality subset re-run (final benchmark) | **PASS 8/8** vs Ollama 8/8; long-context answer `COBALT-2749` (see `ENR_FINAL_BENCHMARK_REPORT.md`) |

Remaining disclosure: Ollama 0.40.16's built-in chat template differs from the
GGUF metadata template (missing Today Date), so raw chat prompt token counts are
not expected to be identical; content tokenization and template semantics are
verified separately with Ollama's raw template endpoint.

The `llama-bpe` pre-tokenizer is implemented and validated against llama.cpp
Ollama token IDs. Other GGUF `tokenizer.ggml.pre` values present in local models
(`qwen35`, `qwen4`) currently retain the legacy byte-level BPE path; their
pre-tokenizer fidelity against llama.cpp has not been independently validated in
this task and remains a compatibility note.
