# ENR — Correctness and Numerical Equivalence Report Against llama.cpp and Ollama

**Date:** 19 December 2026  
**Repository:** `/home/petr/git/enr-221126` (branch `master`, Git HEAD `c7904bc0e4c18c5a515b6eef7a373021c34173c4`)  
**Reference llama.cpp:** `/home/petr/git/llama.cpp`, commit `eb25b7263e1604b4382295563f5a924002d6f87c` (build 10618)  
**Reference Ollama:** production service `0.40.16`, bundled runner `llama.cpp 0.9.0-dev` commit `6c01da627`  
**Model (all three engines):** `/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf`, SHA-256 `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`, 2,019,377,376 bytes. Ollama blob `sha256-dde5aa3f...f7ccdff` is byte-identical.  
**Raw evidence:** `/tmp/opencode/threeway_2026-12-19/raw/` (repository copy: `ENR_LLAMA_CPP_OLLAMA_EVIDENCE_2026-12-19/raw/`)

This report covers tokenization parity, 20-prompt raw completion comparison, 8-category chat-quality comparison, full-model logit equivalence, stop-string semantics, streaming/cancellation/error behavior, and chat-template/BOS differences. All tests used greedy sampling (`temperature=0, top_p=1.0, top_k=0, repeat_penalty=1.0, seed=42`) on the same model weights.

## 1. Correctness Verdict

| Area | Result | Status |
|---|---|---|
| Tokenization parity (ENR vs llama.cpp) | 278/278 exact token-ID sequence and sequence-hash matches (including BOS and prompts up to 32K tokens) | **PASS** |
| Ollama token-count parity | All 20 raw prompts and all 8 chat prompts reported identical prompt-token counts between ENR and Ollama (Ollama exposes no tokenizer endpoint) | **PASS (API prompt count)** |
| Raw 20-prompt deterministic behavior | Prompt tokens equal 20/20 across all engines; first token equal ENR vs llama 18/20; exact text/token sequence equal 8/20 ENR vs llama, 4/20 ENR vs Ollama | **PARTIAL / documented numerical tolerance** |
| Chat 8-category quality | Pass ENR 6/8, llama 5/8, Ollama 6/8; ENR vs Ollama text equal 7/8; ENR/Ollama prompt tokens equal 8/8; llama prompt tokens +10 due GGUF Today Date template | **PASS for parity; model/evaluator failures disclosed** |
| Full-model logits | Argmax matches 4/4 cases; top-5 overlap 5/5 on all 4 cases; abs/relRMS logit divergence grows with prompt length (relRMS 3.3%–18.6%) | **PASS on ranking; tolerance caution** |
| Stop-token/stop-string semantics | ENR stop `"Paris"` leaked stop text pre-fix (`"Paris"`); fixed in `GenerationEngine`; post-fix all three return content `""`, `completion_tokens=1`; stop `" Paris"` all return `"Paris."` | **PASS after fix** |
| Streaming | 60 content events for each engine; ENR first content 32.36 ms (post-fix rerun), llama 18.58 ms, Ollama 12.61 ms; all terminate correctly | **PASS** |
| Cancellation | ENR explicit request-id cancel returns `{"cancelled":true}`, 0 events after cancel, reason `CANCELLED`; llama stream-close returns slots to idle; Ollama leaves model loaded after disconnect | **PASS with protocol differences** |
| Error semantics | ENR malformed/missing/unknown-model = 400/400/400; llama malformed=500, missing prompt=400, unknown model ignored (200); Ollama malformed=400, missing/unknown=404/404 | **PASS for ENR validation; protocol differences documented** |
| Non-greedy sampling parity | Not tested for stochastic equivalence (different RNG/penalty chains) | **NOT VERIFIED** |
| Real-model MiMo/Qwen4/DeepSeek correctness | Only descriptor/planner verified; real inference not run in this three-way audit | **NOT VERIFIED** |

## 2. Tokenization Audit

`tokenization_compare.py` compared ENR `EvoBpeTokenizer` (BOS prepended, matching the raw API request convention) against `llama-server /tokenize` with `add_special=true` over 278 prompt texts drawn from every benchmark set plus the curated prompts (`tokenization_corpus.json`).

| Metric | Result |
|---|---|
| Corpus entries | 278 |
| Exact token-ID sequence and SHA-256 match | **278 / 278** |
| Mismatches | **0** |
| Maximum prompt length covered | 32K-token prefill prompts |
| BOS / special-token handling | ENR prepends BOS; llama-server adds BOS; raw request prompt-token counts equal across ENR/llama/Ollama |

Ollama does not expose a `/tokenize` endpoint. Its API-reported `prompt_eval_count` matched ENR and llama for all 20 raw prompts (`correctness_20prompts_raw.json`) and matched ENR for all 8 chat-quality prompts (`chat_quality_8categories.json`).

Raw evidence: `raw/tokenization_compare.json`, `raw/tokenization_corpus.json`, `raw/enr_tokenize.jsonl`; log `logs/tokenize_compare.log`.

## 3. Raw 20-Prompt Completion Comparison

Configuration: blocking raw completion APIs (`ENR /api/v1/inference`, `llama-server /completion`, `Ollama /api/generate` with `raw=true`); ENR prompt text prepends literal `<|begin_of_text|>`; llama/Ollama add BOS automatically. No chat template is applied. Greedy sampling; per-prompt max tokens listed. Raw evidence timestamps: started `2026-12-19T11:04:25.484+01:00`, finished `2026-12-19T11:05:13.126+01:00`.

| Prompt | Max tokens | Prompt tokens (ENR/llama/Ollama) | Generated (ENR/llama/Ollama) | ENR=llama text | First-token match | ENR=Ollama text | Reason ENR/llama/Ollama |
|---|---:|---|---|---|---|---|---|
| factual_capital | 96 | 15/15/15 | 3/3/3 | YES | YES | YES | EOS_REACHED/eos/stop |
| factual_planet | 32 | 15/15/15 | 3/3/3 | YES | YES | YES | EOS_REACHED/eos/stop |
| instruction_math | 32 | 15/15/15 | 10/10/10 | YES | YES | YES | EOS_REACHED/eos/stop |
| logic | 96 | 37/37/37 | 96/96/96 | NO | YES | NO | MAX_TOKENS_REACHED/limit/length |
| math_work | 160 | 45/45/45 | 160/160/160 | YES | YES | NO | MAX_TOKENS_REACHED/limit/length |
| instructions | 128 | 32/32/32 | 128/128/128 | NO | YES | NO | MAX_TOKENS_REACHED/limit/length |
| json | 128 | 53/53/53 | 128/128/128 | YES | YES | NO | MAX_TOKENS_REACHED/limit/length |
| java | 256 | 41/41/41 | 256/256/256 | NO | YES | NO | MAX_TOKENS_REACHED/limit/length |
| debug | 256 | 90/90/90 | 256/256/256 | NO | YES | NO | MAX_TOKENS_REACHED/limit/length |
| multiparagraph | 160 | 12/12/12 | 160/160/160 | NO | YES | NO | MAX_TOKENS_REACHED/limit/length |
| code_python | 160 | 23/23/23 | 160/160/160 | NO | YES | NO | MAX_TOKENS_REACHED/limit/length |
| json_nested | 128 | 41/41/41 | 128/128/128 | NO | NO | NO | MAX_TOKENS_REACHED/limit/length |
| repeat_tokens | 96 | 20/20/20 | 96/96/96 | NO | YES | NO | MAX_TOKENS_REACHED/limit/length |
| special_tokens | 128 | 21/21/21 | 128/128/128 | NO | YES | NO | MAX_TOKENS_REACHED/limit/length |
| instruction_reverse | 96 | 22/22/22 | 96/96/96 | YES | YES | NO | MAX_TOKENS_REACHED/limit/length |
| stop_probe | 64 | 10/10/10 | 64/64/34 | NO | NO | NO | MAX_TOKENS_REACHED/limit/stop |
| code_sql | 96 | 21/21/21 | 96/96/96 | YES | YES | NO | MAX_TOKENS_REACHED/limit/length |
| summary | 96 | 27/27/27 | 96/96/96 | NO | YES | NO | MAX_TOKENS_REACHED/limit/length |
| capital_long | 96 | 20/20/20 | 11/11/11 | YES | YES | YES | EOS_REACHED/eos/stop |
| context_hint | 64 | 26/26/26 | 64/64/64 | NO | YES | NO | MAX_TOKENS_REACHED/limit/length |

### Automatic checks (valid where applicable)

- **Passed all three engines:** `factual_capital` (contains Paris), `factual_planet` (contains Mars), `instruction_math` (contains 391).
- **`context_hint`:** ENR and Ollama passed (contained `ORION-7421`); llama failed due to generation divergence after the first token (prompt tokens still identical).
- **Failed all three:** `math_work` (truncated at 160 tokens before final answer), `instructions` (markdown/extra formatting in raw completion mode), `json` and `json_nested` (markdown fences/extra explanation in raw completion mode), `repeat_tokens`, `instruction_reverse` (extra explanation). These failures are not ENR-specific; raw completion without a chat template produces weak instruction-following on this model. The chat-template quality suite in Section 4 isolates this.
- **`stop_probe`:** a normal prompt text ("Reply with exactly: ALPHA STOP OMEGA"), not a request stop parameter; Ollama stopped at 34 tokens because its raw output happened to end; ENR and llama hit max tokens. Not a stop-semantics test; the explicit stop-string tests are in Section 6.
- **Divergence pattern:** ENR vs llama greedy text diverges after 8–135 tokens on long/creative/code generations while the first token matches on 18/20 prompts. This is consistent with the measured quantized-kernel numerical differences in Section 5 (argmax margins are small for near-tied continuations, and greedy selection amplifies tiny logit differences); prompt tokenization and BOS handling are identical.

Raw evidence: `raw/correctness_20prompts_raw.json`; log `logs/correctness.log`.

## 4. Chat-Templated 8-Category Quality Suite

Configuration: native chat APIs (`ENR /api/v1/chat`, `Ollama /api/chat`, `llama-server /v1/chat/completions`); max tokens 384; greedy sampling; Ollama `num_ctx=8192`; llama server `-c 40960`; ENR model context 131072. Raw evidence timestamps: `2026-12-19T11:05:31.098+01:00` to `2026-12-19T11:06:05.116+01:00`.

| Category | Pass ENR/llama/Ollama | Prompt tokens ENR/llama/Ollama | Completion tokens ENR/llama/Ollama | ENR=llama | ENR=Ollama | Finish ENR/llama/Ollama |
|---|---|---|---|---|---|---|
| general | Y/Y/Y | 39/49/39 | 2/2/2 | YES | YES | stop/stop/stop |
| logic | N/N/N | 61/71/61 | 44/57/44 | NO | YES | stop/stop/stop |
| math | Y/Y/Y | 69/79/69 | 137/137/137 | YES | YES | stop/stop/stop |
| java | N/N/N | 65/75/65 | 107/107/107 | NO | YES | stop/stop/stop |
| debug | Y/N/Y | 114/124/114 | 106/138/106 | NO | YES | stop/stop/stop |
| json | Y/Y/Y | 77/87/77 | 25/25/25 | YES | YES | stop/stop/stop |
| instructions | Y/Y/Y | 56/66/56 | 87/84/94 | NO | NO | stop/stop/stop |
| long_context | Y/Y/Y | 2904/2914/2904 | 6/6/6 | YES | YES | stop/stop/stop |

**Template explanation for the +10 prompt tokens on llama-server:** the GGUF `tokenizer.chat_template` invokes `strftime_now` and injects `Today Date: <date>`; ENR's default `llama3_chat_date=off` and Ollama's Modelfile template include `Cutting Knowledge Date` but omit `Today Date`. Thus ENR and Ollama prompt-token counts are identical 8/8, while llama-server is consistently +10 tokens. This is a configuration/template semantic difference, not tokenizer divergence.

**Evaluator notes:**
- `logic`: all three models answered "No, not all Bloops are Lazzies..." to a syllogism whose valid answer is "Yes"; evaluator requires yes + Lazzies, so all fail identically (ENR and Ollama output the exact same 191-character text).
- `java`: all three produced `sumEven` that compiled and passed runtime tests, but the evaluator requires no markdown fences; all three wrapped the class in ```java fences, so all fail format only.
- `debug`: ENR and Ollama produced unfenced code and passed format+runtime; llama wrapped the corrected class in ```java fences, so llama fails format only while its code compiled and passed runtime tests.
- `instructions`: all passed content checks but differed in wording; ENR/Ollama completion counts 87/94 differ despite identical prompt tokens, indicating greedy divergence after several tokens.
- `long_context`: 2904/2914 prompt tokens; all three answered correctly with 6 completion tokens and identical text.

Raw evidence: `raw/chat_quality_8categories.json`; log `logs/chat_quality.log`; evaluator `/tmp/opencode/enrbench/quality.py`.

## 5. Full-Model Logits Equivalence

Use the same token-ID prompts to bypass tokenization/sampling differences: `EnrLogits` (direct ENR CUDA F32 KV) vs `llama_logits` (llama.cpp CUDA F32/F16 KV, `-c 4096`) and `llama_logits_cpu` (CPU reference). Comparison is over all 128,256 vocabulary logits for the final prompt position.

| Case | Prompt tokens | ENR vs llama CUDA F32 max abs | F32 relRMS | ENR vs llama CUDA F16 max abs | F16 relRMS | Argmax match | Top-5 overlap | ENR decode ms | llama F32 decode ms |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| capital | 15 | 0.5996 | 0.0577 | 0.5996 | 0.0577 | YES | 5/5 | 48.06 | 90.49 |
| gen | 40 | 0.3577 | 0.0327 | 0.3577 | 0.0327 | YES | 5/5 | 23.17 | 90.90 |
| ttft512 | 513 | 0.6799 | 0.0512 | 0.6799 | 0.0512 | YES | 5/5 | 54.90 | 129.82 |
| ttft2048 | 2049 | 1.9837 | 0.1859 | 1.9837 | 0.1859 | YES | 5/5 | 176.01 | 229.87 |

**Prefix-length curve (ENR vs llama CUDA F32):**

| Prompt tokens | Max abs | relRMS | Argmax match | Top-5 overlap |
|---:|---:|---:|---|---:|
| 128 | 0.3935 | 0.0343 | YES | 5/5 |
| 256 | 0.4678 | 0.0426 | YES | 5/5 |
| 512 | 1.0917 | 0.0792 | YES | 5/5 |
| 1024 | 1.0979 | 0.0973 | YES | 4/5 |
| 1536 | 2.3771 | 0.1624 | YES | 4/5 |
| 2048 | 1.5230 | 0.1380 | YES | 5/5 |

**Kernel-path baselines (same logits, to bound expected quantized numerical variation):**

| Comparison | Case | Max abs | relRMS |
|---|---|---:|---:|
| ENR fused vs ENR sequential | capital (15 tok) | 0.3701 | 0.0426 |
| ENR fused vs ENR sequential | ttft512 | 0.2093 | 0.0150 |
| ENR fused vs ENR sequential | ttft2048 | 0.4095 | 0.0310 |
| llama CUDA vs llama CPU | capital | 0.5374 | 0.0474 |
| llama CUDA vs llama CPU | ttft512 | 0.2903 | 0.0238 |
| llama CUDA vs llama CPU | ttft2048 | 0.3053 | 0.0408 |
| ENR CPU vs llama CPU | capital | 0.3791 | 0.0376 |

**Interpretation:** ENR uses custom PTX/FFI kernels and INT8 MMQ prefill vs llama.cpp's CUDA kernels/cuBLAS/Flash Attention, so raw logits are not bit-identical. At short contexts ENR's difference from llama.cpp is comparable to llama.cpp's own CUDA-vs-CPU difference (relRMS ~3–6%). At 2,048 tokens ENR's relRMS reaches 18.6%, larger than llama.cpp CUDA-vs-CPU (4.1%) and larger than ENR fused-vs-sequential (3.1%), although top-5 and argmax still match on the tested prompts. This warrants caution for long-context numerical sensitivity and tie-heavy greedy decoding; it is not accompanied by any prompt-tokenization mismatch or EOS violation. `llama_logits` F32 and F16 KV produced identical metrics to four decimals on these prompts.

Raw evidence: `raw/logits_compare.json`, `raw/logits_prefix_curve.json`, `raw/diag_*.bin`, `raw/prefix_*.bin`, `raw/logits_*.bin`; log `logs/logits_compare.log`.

## 6. Stop-String Semantics (Defect ENR-3W-001)

Test prompt: `"What is the capital of France?"` (chat-templated) with greedy sampling and stop string configured. Pre-fix evidence: `raw/api_semantics_prefix_raw.json`; post-fix: `raw/api_semantics_raw.json`.

| Engine | Stop `" Paris"` content / completion_tokens | Stop `"Paris"` content / finish / completion_tokens (pre-fix) | Stop `"Paris"` content / finish / completion_tokens (post-fix) |
|---|---|---|---|
| ENR | `"Paris."` / 3 / `stop` | **`"Paris"` (leaked)** / `stop` / 1 | **`""`** / `stop` / 1 |
| llama.cpp | `"Paris."` / 3 / `stop` | `""` / `stop` / 1 | `""` / `stop` / 1 |
| Ollama | `"Paris."` / 3 / `stop` | `""` / `stop` / 1 | `""` / `stop` / 1 |

Root cause: `GenerationEngine.generateLocked` appended the stop token to the generated list and then still passed it through `incrementalDecoder.accept(nextToken)` and the token listener before checking `isStop`. Fix: detect `isStop` before emission, append the token for accounting/context, skip decoder/listener for the stop token, then terminate with `STOP_TOKEN`. Regression test: `GenerationStopTokenTest` asserts `STOP_TOKEN` reason, one generated token, empty listener emission, and no stop-token text in output. Focused test passed; full Maven reactor and 22-test gated CUDA suite passed after the change.

## 7. Streaming, Cancellation and Error Semantics

Configuration: same model; streaming prompt requesting numbers 1–20; cancellation after first content token; malformed JSON / missing prompt/model / unknown model error cases. Timestamps in `raw/api_semantics_raw.json` (`2026-12-19T11:10:57.977+01:00` to `2026-12-19T11:11:23.704+01:00`).

| Behavior | ENR | llama.cpp server | Ollama |
|---|---|---|---|
| Stream HTTP status | 200 | 200 | 200 |
| Content events | 60 | 60 | 60 |
| First content latency | 32.36 ms | 18.58 ms | 12.61 ms |
| Stream completion latency | 276.64 ms | 304.69 ms | 250.98 ms |
| Streamed text | `" \n1, 2, ..., 20."` (`cb4558…`) | `" 1, 2, ..., 20."` (`88e8fa…`) | `" \n1, 2, ..., 20."` (`cb4558…` identical to ENR) |
| Cancellation mechanism | explicit `/api/v1/inference/cancel` with request id | client closes stream | client closes stream |
| Cancellation result | `200 {"cancelled":true}`, 0 events after cancel, final reason `CANCELLED`, generated_tokens=1, full_text `" Alabama"` | slot returns `is_processing:false` after close; no explicit cancel response | client disconnect after first token; model remains loaded in `/api/ps` |
| Malformed JSON | 400 `INVALID_REQUEST` | 500 `server_error` | 400 parse error |
| Missing prompt | 400 (missing model/prompt) | 400 invalid_request_error | 404 model not found |
| Unknown model | 400 `Model not loaded: nope` | **ignored**; request executed with loaded model and returned 200 | 404 model not found |

ENR cancellation is stronger/more explicit than the other two APIs and leaves no post-cancel events. The malformed-JSON 500 from llama-server is its own server behavior; ENR correctly rejects all invalid requests with 400.

## 8. Limitations and Open Verification Items

- Stochastic/non-greedy sampling equivalence was not tested; ENR's sampler/RNG/penalty implementation is not expected to be bit-identical to llama.cpp or Ollama.
- Full-vocabulary logit comparison was run on four prompt lengths plus a prefix-length curve; it does not constitute a proof over all prompts or very long contexts.
- Long-context logit divergence (up to 18.6% relRMS at 2,048 tokens in this audit) should be treated as a numerical-risk observation for sensitive/tie-heavy decoding.
- Only Llama 3.2 3B was tested in real three-way inference. MiMo (`qwen35`) and Qwen4 (`qwen4exp`) were verified only at descriptor/planner level (`raw/arch_introspect.json`); DeepSeek real model was unavailable. Their real-model correctness is **NOT VERIFIED**.
- Ollama has no tokenizer endpoint; token-ID sequence parity was verified only against llama.cpp, while Ollama parity was verified via API prompt-token counts.
- The raw completion suite deliberately used no chat template; instruction-following failures there are model/API-mode artifacts, and chat-templated results are reported separately in Section 4.

## 9. Reproducible Commands

```bash
# Tokenization comparison (requires isolated ENR server on 28793 and llama-server on 28794)
python3 /tmp/opencode/threeway_2026-12-19/scripts/tokenize_compare.py

# Full-model logits comparison (direct ENR CUDA + llama CUDA/CPU helpers)
python3 /tmp/opencode/threeway_2026-12-19/scripts/logits_compare.py

# 20-prompt raw completion comparison
python3 /tmp/opencode/threeway_2026-12-19/scripts/bench_correctness.py

# 8-category chat quality comparison
python3 /tmp/opencode/threeway_2026-12-19/scripts/bench_chat_quality.py

# Stop/stream/cancel/error semantics (post-fix)
python3 /tmp/opencode/threeway_2026-12-19/scripts/bench_api_semantics.py

# Focused stop regression test
cd /home/petr/git/enr-221126 && \
  JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 \
  PATH=/usr/lib/jvm/java-25-openjdk-amd64/bin:$PATH \
  mvn -pl enr-inference -Dtest=GenerationStopTokenTest test
```

**Correctness status:** tokenization **PASS**; stop semantics **PASS after fix**; greedy deterministic parity **PARTIAL with documented numerical tolerance**; chat quality **PASS for ENR parity** with model/evaluator failures disclosed; stochastic and non-Llama real-model correctness **NOT VERIFIED**.
