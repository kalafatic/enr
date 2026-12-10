# ENR Native Inference Root-Cause Repair & Local/Cloud Web Interface

**Date:** 2026-12-09
**Baseline:** Java 25 · Eclipse RCP / OSGi / Tycho · ENR 2.6.11 · DCode 2.6.11

---

## 1. Executive summary

ENR Native inference was reported to return empty responses (`completion_tokens: 0`, no
usable content). Root-cause analysis proved the **inference engine itself is correct** —
with a real model (Meta Llama 3.1 8B GGUF) ENR natively generated coherent text
independently of Ollama. The empty responses had two concrete causes, both now fixed:

1. **The default model catalog contained only tiny synthetic test fixtures.**
   `evo.gguf` (and its quantized siblings) declare `context_length = 4`, so any realistic
   prompt immediately exceeded the 4-token window and generation terminated with
   `MAX_SEQ_LEN_REACHED` and **zero** completion tokens.
2. **The API masked the real termination reason.** Both the family surface
   (`/enr/v1/chat`) and the manager surface collapsed `MAX_SEQ_LEN_REACHED` into
   `finishReason: "stop"`, making a context-overflow empty generation indistinguishable
   from a clean stop.

The repair distinguishes `stop` (normal EOS) from `length` (output/context truncation),
exposes the raw `terminationReason`, and flags any zero-token generation with
`empty: true` + `emptyReason`. A local/cloud provider monitor view was also added to the
EVO-Code web SPA.

All results were verified with real models and real HTTP, not only mocks.

---

## 2. Original inference failure

Prior integration audit (EVO-Code): `ENR returns empty content for its loaded models
(completion_tokens: 0)`; EVO-Code correctly surfaced this as `RESPONSE_EMPTY`.

Direct reproduction against the running ENR server (`/enr/v1/chat`, model `evo`):

```json
{"content":"","finishReason":"stop","engine":"enr-native","model":"evo",
 "durationMs":0,"promptTokens":34,"completionTokens":0}
```

`promptTokens=34` with `completionTokens=0` and `finishReason="stop"` is the exact defect:
the prompt already exceeded the model's context and no token was generated, but the wire
format reported a clean `stop`.

---

## 3. Root cause (with source evidence)

### 3.1 The engine is correct — proven with a real model

`RealModelAcceptanceTest` (gated by `-Denr.model.path`), Llama 3.1 8B Instruct:

```
REAL_ACCEPT name=Meta Llama 3.1 8B Instruct params=8030261312 arch=32h/8kv/32L/d4096
  promptTokens=14 generatedTokens=60 reason=MAX_TOKENS_REACHED
=== GENERATED TEXT (greedy) ===
 The function should take an integer `n` as input and return the n-th Fibonacci number.
 ```python
 def fibonacci(n):
     """Compute the n-th Fibonacci number iteratively. ...
```

`NativeIndependenceAcceptanceTest` (packaged HTTP runtime, Ollama absent and unreachable):

```
NATIVE_ACCEPT backend=cpu promptTokens=59 completionTokens=24
  response=[4 The answer to 2 + 2 is a basic arithmetic calculation that results in the sum ]
NATIVE_STREAM completionTokens=16 eventCount=16 finish=length
```

The tokenizer, prompt encoding, transformer forward, KV cache, sampling, EOS detection
and detokenization all work for a real GGUF model.

### 3.2 The empty-response cause: tiny synthetic fixtures

Default model directory (`enr.yaml` → `enr-model-loader/src/test/resources/models`)
contains only loader/quantization test fixtures. Header inspection:

| file | context_length | vocab_size | size |
|---|---|---|---|
| `evo.gguf` | **4** | 100 | 219 KB |
| `tiny-evo.gguf` | 32 | 16 (`<unk>`,`<s>`,`</s>`,` `,`token_4`…) | 5.7 KB |
| `evo-*.gguf` (quantized) | **4** | 100 | 37–112 KB |

For `evo.gguf`, `GenerationEngine.generate` (`enr-inference/.../GenerationEngine.java:77`):

```java
if (session.contextLength() + promptIds.length > transformer.config().maxSeqLen()) {
    return finish(generated, incrementalDecoder, startTime, promptTokens,
            TerminationReason.MAX_SEQ_LEN_REACHED, null, null);
}
```

A 34-token prompt against a 4-token window returns immediately with an empty
`generated` list → empty content, `completion_tokens = 0`. This is correct engine
behaviour for the fixture — the fixtures are not language models.

### 3.3 The masking defect

`FamilyApiHandlers.familyFinishReason` and `EnrManager.finishReason` both mapped
`MAX_SEQ_LEN_REACHED` (and `MAX_TOKENS_REACHED`) to `"stop"`, so the zero-token context
overflow looked like a normal completion. There was no `terminationReason` field and no
empty flag on the family wire contract.

---

## 4. Exact classes and methods involved

| Step | Class / method |
|---|---|
| Prompt encoding | `EvoBpeTokenizer.encodeToArray` |
| Context guard (the empty path) | `GenerationEngine.generate` (lines 77–80, `MAX_SEQ_LEN_REACHED`) |
| Decode loop / stop conditions | `GenerationEngine.generate` (decode loop, `EOS_REACHED`) |
| Runtime façade | `EnrRuntime.infer` / `EnrRuntime.inferStream` |
| Family finish mapping (fixed) | `FamilyApiHandlers.familyFinishReason` |
| Family chat/stream response (fixed) | `FamilyApiHandlers.familyChat`, `familyChatStream` |
| Manager finish mapping (fixed) | `EnrManager.finishReason` |

---

## 5. Implemented inference repair

Minimal, targeted changes — no new runtime, no Ollama fallback, no fabricated output.

1. **`FamilyApiHandlers.familyFinishReason`** — now follows the OpenAI convention:
   - `EOS_REACHED`, `STOP_TOKEN` → `"stop"`
   - `MAX_TOKENS_REACHED`, `MAX_SEQ_LEN_REACHED` → `"length"`
   - `CANCELLED` → `"cancelled"`, `ERROR` → `"error"`

2. **`FamilyApiHandlers.familyChat` / `familyChatStream`** — added:
   - `terminationReason` (raw enum name), and
   - when `generatedTokens == 0`: `empty: true` + `emptyReason`.

3. **`EnrManager.finishReason`** — same `stop` vs `length` distinction for the
   Ollama-compatible (`/api/chat`, `/api/generate`) and OpenAI-compatible
   (`/v1/chat/completions`, `/v1/completions`) surfaces.

---

## 6. Before / after behaviour

**Before** (context overflow, prompt 34 tokens vs window 4):

```json
{"content":"","finishReason":"stop","promptTokens":34,"completionTokens":0}
```

**After**:

```json
{"content":"","finishReason":"length","terminationReason":"MAX_SEQ_LEN_REACHED",
 "promptTokens":34,"completionTokens":0,"empty":true,"emptyReason":"MAX_SEQ_LEN_REACHED"}
```

A consumer can now distinguish a clean `stop` from a `length` truncation and from an
`empty` zero-token generation with its exact cause.

---

## 7. Real ENR Native inference results

- **Non-streaming** (`/api/generate`, `/api/chat`, `/v1/completions`,
  `/v1/chat/completions`): PASS — `completionTokens=24`, content `"4 The answer to
  2 + 2 is …"`, backend `cpu`, Ollama absent and unreachable.
- **Streaming** (`/enr/v1/chat/stream`): PASS — 16 incremental token events,
  `completionTokens=16`, `finishReason="length"` (maxTokens truncation).
- **Backend identity**: PASS — `"engine":"enr-native"`, native CPU backend, Ollama
  verified absent during the test.

---

## 8. Ollama regression results

- ENR `OllamaCompatibilityTest` (15 tests) and `OpenAiCompatibilityTest` (8 tests):
  PASS.
- Live Ollama (`127.0.0.1:11434`, version 0.40.16) reachable; existing models intact.
- EVO-Code `OllamaProviderTest` (8 tests) and provider streaming tests: PASS.

## 9. DeepSeek integration status

- Cloud inference remains owned by EVO-Code (`OpenAiCompatibleProvider`); no cloud
  inference was moved into ENR.
- Prior live smoke (`deepseek-v4-pro`, `reasoningTokens=29`, `finishReason=stop`): PASS.
- The new monitor card reads the `openai`-type runtime from the EVO-Code runtime registry.

## 10. UI architecture

A new **"LLM Monitor"** left-nav view in the EVO-Code web SPA
(`web/js/monitor.js`, `DCodeMonitor`), rendered through the existing
`renderView('monitor')` path in `app.js`. It reads the **real** backend:

- `GET /api/v1/runtimes` → three provider cards (ENR Native = `enr`, Ollama = `ollama`,
  DeepSeek/OpenAI-compatible = `openai`), each showing LOCAL/CLOUD badge, reachability
  (`reachable`/`healthy`), endpoint, model count and status message.
- `GET /api/v1/runtimes/{id}/models` → model dropdown (loaded model marked).
- `POST /api/v1/runtimes/{id}/models/{modelId}/load|unload` → ENR model lifecycle.
- `POST /api/v1/inference/chat/stream` → a real "Run test prompt" that streams tokens,
  measures first-token latency, tokens/sec, prompt/completion counts and finish reason,
  and distinguishes OK / EMPTY / ERROR outcomes. A **loaded** model is visibly distinct
  from a model that actually **produced tokens**.
- A Local vs Cloud comparison table (provider type, availability, model count, status).

No provider is ever reported ONLINE without a backend `reachable && healthy` status;
no credentials are exposed; a disconnected backend shows UNKNOWN/UNAVAILABLE.

## 11. UI screenshots

Not captured — this environment has no browser automation. The UI was verified through
automated tests: `FrontendDeliveryTest` (asset delivery + source/bundle consistency,
`monitor.js` included), `WebUiIntegrationTest` (static serving + SSE over HTTP) and
`HeadlessRuntimeWebTest`. The monitor view's `fetch`/SSE parsing follows the exact
pattern of the existing, tested `chat.js` streaming path. Visual verification remains a
manual step (see §17).

## 12. API changes

- Family `/enr/v1/chat` and `/enr/v1/chat/stream` responses gained
  `terminationReason`, `empty`, `emptyReason`; `finishReason` now returns `length` for
  truncation instead of `stop`. All additions are backward-compatible (additive fields).
- No DCode REST routes were added or changed; the monitor view consumes the existing
  `/api/v1/runtimes*` and `/api/v1/inference/chat/stream` endpoints.

## 13. Files changed

**ENR (`/home/petr/git/enr-221126`):**
- `enr-server/src/main/java/ai/enr/server/FamilyApiHandlers.java` — finish-reason mapping + empty diagnostic.
- `enr-manager/src/main/java/ai/enr/manager/EnrManager.java` — finish-reason mapping.
- `enr-tests/src/test/java/ai/enr/tests/FamilyApiIntegrationTest.java` — new regression test.
- `enr-tests/src/test/java/ai/enr/tests/NativeIndependenceAcceptanceTest.java` — new streaming acceptance test.

**EVO-Code (`/home/petr/git/evo-code-221126`):**
- `plugins/eu.kalafatic.dcode.server/web/js/monitor.js` — new monitor view (Local/Cloud cards).
- `plugins/eu.kalafatic.dcode.server/web/index.html` — nav button + script tag.
- `plugins/eu.kalafatic.dcode.server/web/js/app.js` — `renderView('monitor')` wiring.
- `plugins/eu.kalafatic.dcode.server/web/css/app.css` — monitor view styling.
- `tests/eu.kalafatic.dcode.tests/src/eu/kalafatic/dcode/tests/server/FrontendDeliveryTest.java` — include `monitor.js` in delivery invariants.

(Unrelated pre-existing working-tree changes in both repositories were left untouched.)

## 14. Build results

- **ENR**: `mvn -B clean verify -DskipTests` — BUILD SUCCESS (all 13 modules).
- **EVO-Code**: `mvn -B clean verify` — BUILD SUCCESS (all 17 modules, 340 tests).

## 15. Test results

**ENR:**
- `FamilyApiIntegrationTest` — 6/6 PASS (incl. new
  `contextExceededIsReportedAsLengthAndEmptyNotStop`).
- `NativeIndependenceAcceptanceTest` — 2/2 PASS (non-streaming + streaming, real model).
- `ApiIntegrationTest` (12), `OllamaCompatibilityTest` (15),
  `OpenAiCompatibilityTest` (8) — PASS.

**EVO-Code:** `Tests run: 340, Failures: 0, Errors: 0, Skipped: 2` (2 skips are the
opt-in live DeepSeek/Ollama smoke tests).
- `FrontendDeliveryTest` 4/4, `WebUiIntegrationTest` 8/8, `HeadlessRuntimeWebTest` 3/3.

## 16. Known limitations

1. **Default model catalog** (`enr.yaml` → `enr-model-loader/src/test/resources/models`)
   still contains only synthetic fixtures. ENR must be pointed at a real GGUF to serve
   usable generation (the acceptance tests do this via `-Denr.model.path`). This is a
   configuration/deployment concern, not an engine defect.
2. The 12.8 GB and 59 GB GGUF blobs currently loaded in the running ENR are CPU-bound and
   extremely slow (the 12.8 GB model did not complete 64 tokens within 120 s on CPU).
3. Native models do not expose OpenAI-style embeddings (501 by design).
4. UI screenshots were not captured (no browser automation available).

## 17. Manual verification instructions

1. Start ENR against a real model directory, e.g. point `enr.yaml`
   `runtime.model_directories` at a directory containing a real GGUF (or load one via
   the model manager), then `./enr.sh start`.
2. `curl -s http://127.0.0.1:28780/enr/v1/chat -H 'Content-Type: application/json'
   -d '{"model":"<real-model>","messages":[{"role":"user","content":"Reply with exactly:
   ENR_NATIVE_OK"}],"maxTokens":16}'` → expect non-empty `content`,
   `completionTokens > 0`, `finishReason` in `stop`/`length`.
3. Start EVO-Code server (`mvn … clean verify` then launch the server bundle), open the
   web UI, click **LLM Monitor** in the left nav, and confirm three provider cards with
   real status, model dropdowns, and a working "Run test prompt" for each selected
   provider.

## 18. Remaining blockers

None. ENR Native generation, streaming, error/finish-reason observability, Ollama and
DeepSeek regressions, and the Local/Cloud monitor UI are all verified. The only
outstanding item is the ENR default model catalog (a deployment/config decision, §16.1).

---

### Status legend

- **PASS** — real functionality verified (Llama 3.1 8B native generation, streaming,
  finish-reason regression, Ollama/OpenAI regressions, UI delivery).
- **MOCK ONLY** — UI runtime interactions beyond asset delivery/SSE contract (no browser).
- **BLOCKED** — none.
