# ENR — Native DeepSeek V2 / V3 / R1 CPU Inference Implementation Report

**Date:** 2026-12-13 · **Repository:** `/home/petr/git/enr-221126` · **Java 25** · **Backend:** CPU

This report documents turning the existing DeepSeek architecture recognition and the
verified MLA primitive into a complete native CPU inference path integrated into the
single shared ENR runtime. It distinguishes implemented, compiled, unit-tested,
integrated, synthetic-GGUF-verified and real-model status, and states explicitly that
**real DeepSeek model validation is BLOCKED** because no DeepSeek GGUF is installed and
downloading one was not authorized.

---

## 1. Executive summary

| Deliverable | Status |
|---|---|
| `deepseek2` GGUF loader family + full metadata parsing | **IMPLEMENTED / VERIFIED** (synthetic GGUF) |
| Tensor mapping (MLA, dense, MoE, shared experts, output) | **IMPLEMENTED / VERIFIED** (synthetic GGUF) |
| Full MLA execution (Q LoRA, KV latent, decoupled RoPE, absorption) | **IMPLEMENTED / VERIFIED** (unit + synthetic full forward) |
| Latent KV cache (kv_c + k_pe), prefill + incremental decode | **IMPLEMENTED / VERIFIED** (prefill ≡ decode ≤ 1e-5) |
| Dense lead FFN + routed MoE + shared expert + group routing + bias | **IMPLEMENTED / VERIFIED** |
| Packed quantized expert execution | **IMPLEMENTED / VERIFIED** (Q8_0 unit test) |
| Standard runtime path `GgufReader → Registry → Adapter → Planner → ModelInstance → EnrRuntime` | **IMPLEMENTED / VERIFIED** (synthetic GGUF generation) |
| Real DeepSeek model (V2/V3/R1) loading, forward, generation | **BLOCKED** (no local GGUF) |
| Reference numerical validation against llama.cpp/HF | **BLOCKED** (needs a real model) |
| CUDA | **NOT IMPLEMENTED** (explicitly out of this phase) |

---

## 2. Repository state (pre-existing changes preserved)

`git status` before/after contains the previous MiMo/Qwen4/DeepSeek workstream
(modifications to `CudaBackend`, `GgufQuant`, `QuantizedWeight`, `ChatTemplates`,
`EvoBpeTokenizer`, `app.js`, existing reports) plus this round's additions. No commit,
push, reset, checkout or cleanup was performed. No model files were added, removed or
downloaded.

---

## 3. Implemented components

### 3.1 Loader and metadata (`enr-model-loader`)

- `GgufReader.metadataPrefix/supportedFamilies` now accept `deepseek2`. Unsupported
  DeepSeek variants (`deepseek`, `deepseek2-ocr`, `deepseek32`, `deepseek4`,
  `deepseek41`) are rejected with a specific hint instead of a generic tensor error.
- `GgufReader.parseArchitecture` parses: `attention.q_lora_rank`,
  `attention.kv_lora_rank`, `attention.key_length_mla`,
  `attention.value_length_mla`, `leading_dense_block_count`,
  `expert_shared_count`, `expert_group_count`, `expert_group_used_count`,
  `expert_weights_scale`, `expert_weights_norm`, `rope.scaling.type`,
  `rope.scaling.yarn_log_multiplier`, `rope.scaling.yarn_ext_factor`,
  `rope.scaling.yarn_beta_fast/slow`, `attention.temperature_scale`,
  `attention.temperature_length` (plus the existing generic/or `qwen4exp` keys).
- `Architecture` gained the corresponding typed accessors. Existing accessors and
  parsing for other families are unchanged (`isMoe()` etc. still work).

Tensor mapping is unchanged and already correct for `deepseek2`, because GGUF names
(`attn_q_a`, `attn_q_a_norm`, `attn_q_b`, `attn_kv_a_mqa`, `attn_kv_a_norm`,
`attn_k_b`, `attn_v_b`, `attn_output`, `ffn_gate/up/down`, `ffn_gate_inp`,
`ffn_exp_probs_b.bias`, `ffn_*_exps`, `ffn_*_shexp`, `output_norm`, `output`,
`token_embd`) use the same canonical layout the shared engine consumes. Packed 3-D
expert tensors remain packed (no F32 expansion); 2-D quantized weights remain packed.

### 3.2 Shared operations (`enr-inference`)

- `MlaAttention` (existing, verified) — latent-KV absorption + decoupled RoPE.
- `RopeFrequencies` (**new**) — per-pair angular frequencies for standard, linear and
  YaRN (llama.cpp `rope_yarn` ramp) scaling.
- `HybridOps.partialRopeHalf` refactored to build frequencies and delegate to the new
  `partialRopeHalfFreqs` (identical behavior; additive shared entry point).
- `MoeRouting.route` (**new**) — softmax gating, optional selection bias (DeepSeek V3
  score-correction bias, selection only), expert-group masking, top-k, re-normalisation
  with the F16 clamp, and routing scale. `topKSoftmax` now delegates to it (unchanged
  behavior for the Qwen4 call site).
- `MoeBlock.routedExpertsQuantized` + `MoeBlock.gemvQuantized` (**new**) — routed expert
  SwiGLU over packed `QuantizedWeight` slices, one expert at a time.
- `ModelWeights.supportsQuantizedSlices` (**new**) — detects packed slice-capable
  tensors so the executor picks the quantization-preserving path.

### 3.3 Executor (`enr-inference`)

`DeepSeekTransformer extends Transformer`:

- MLA: Q LoRA (`attn_q_a → attn_q_a_norm → attn_q_b`) or direct `attn_q`; KV latent
  projection `attn_kv_a_mqa` split into `kv_c` (`kv_lora_rank`) + `k_pe`
  (`qk_rope_head_dim`); RoPE on `k_pe` and the per-head `q_pe`; `attn_kv_a_norm` on
  `kv_c`; `q_nope` absorbed through per-head `wk_b`; attention computed in latent space
  plus the RoPE score with `kq_scale = mscale² / sqrt(key_length_mla)`; output projected
  by per-head `wv_b`; then `attn_output`. Optional attention temperature.
- FFN: leading `leading_dense_block_count` SwiGLU blocks, then routed MoE via
  `MoeRouting.route` + `MoeBlock.routedExpertsQuantized` (packed) or
  `MoeBlock.routedExperts` (F32 fallback), plus the ungated shared expert
  (`ffn_*_shexp`, width `expert_feed_forward_length × expert_shared_count`).
- State: per-session latent cache (`kv_c` + `k_pe`) in a `State` keyed by the session
  `KVCache` identity (weak-keyed, no leak), with the authoritative position taken from
  `KVCache.size()` (advanced by a one-token sentinel append). Session reset
  (`KVCache.clear()`) clears the latent state.
- `ModelInstance` constructs `DeepSeekTransformer` for family `deepseek2`, so the
  standard lifecycle (`EnrRuntime.infer`, generation, sampling, EOS, cancellation,
  unload) is used; no second engine, lifecycle or generation pipeline was added.

---

## 4. Files changed

| File | Change |
|---|---|
| `enr-model-loader/.../api/Architecture.java` | MLA/DeepSeek fields + accessors |
| `enr-model-loader/.../gguf/GgufReader.java` | `deepseek2` family, hints, metadata parsing |
| `enr-inference/.../inference/DeepSeekTransformer.java` | **new** executor |
| `enr-inference/.../inference/RopeFrequencies.java` | **new** RoPE frequency builder |
| `enr-inference/.../inference/HybridOps.java` | `partialRopeHalfFreqs` |
| `enr-inference/.../inference/MoeRouting.java` | `route` (bias/groups/norm/scale) |
| `enr-inference/.../inference/MoeBlock.java` | quantized routed experts + GEMV |
| `enr-inference/.../inference/ModelWeights.java` | `supportsQuantizedSlices` |
| `enr-inference/.../arch/DeepSeekAdapter.java` | recognition narrowed to `deepseek2` |
| `enr-inference/.../arch/RuntimeCapabilities.java` | `MLA`, `MOE_TOPK` executable |
| `enr-runtime/.../runtime/ModelInstance.java` | DeepSeek construction branch |
| `enr-tests/.../ArchitectureFrameworkTest.java` | DeepSeek now executable; Qwen4 MoE no longer "missing" |
| `enr-tests/.../MoeRoutingTest.java` | bias / group / scale tests |
| `enr-tests/.../DeepSeekFixtures.java` | **new** synthetic `deepseek2` fixture + GGUF writer |
| `enr-tests/.../DeepSeekTransformerTest.java` | **new** forward/decode/reset/error tests |
| `enr-tests/.../DeepSeekRuntimeIntegrationTest.java` | **new** GGUF → EnrRuntime tests |
| `enr-tests/.../RopeFrequenciesTest.java` | **new** standard/linear/YaRN tests |
| `enr-tests/.../MoeBlockQuantizedTest.java` | **new** Q8_0 expert-path test |

---

## 5. Test evidence

### 5.1 Focused DeepSeek tests

Command:

```bash
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -pl enr-tests -am test \
  -Dtest='DeepSeekTransformerTest,DeepSeekRuntimeIntegrationTest,RopeFrequenciesTest,MoeRoutingTest,ArchitectureFrameworkTest,MlaAttentionTest' \
  -Dsurefire.failIfNoSpecifiedTests=false
```

| Test class | Result | Verification |
|---|---|---|
| `DeepSeekTransformerTest` | **5/5 PASS** | finite logits; prefill vs incremental decode ≤ 1e-5; reset ≡ fresh session; bounded latent cache; missing `attn_k_b` fails explicitly |
| `DeepSeekRuntimeIntegrationTest` | **4/4 PASS** | GGUF loads with mapped MLA/MoE tensors; planner executable; EnrRuntime generation (`"abc"`, 3 prompt tokens); unload removes the model |
| `RopeFrequenciesTest` | **5/5 PASS** | standard closed form; linear 1/factor; YaRN ext=0 ≡ linear; high-frequency extrapolated / low-frequency interpolated; monotonic bound |
| `MoeRoutingTest` | **5/5 PASS** | top-k reference; k>n; bias affects selection not weights; group masking; scale after normalisation |
| `MoeBlockQuantizedTest` | **2/2 PASS** | Q8_0 routed experts vs F32 reference (≤ 2% of max); quantized GEMV vs explicit dot |
| `ArchitectureFrameworkTest` | **6/6 PASS** | DeepSeek descriptor + executable plan; MiMo/Qwen4 unchanged |
| `MlaAttentionTest` | **1/1 PASS** | absorption vs materialized K/V ≤ 1e-5 |

### 5.2 Synthetic GGUF path (loader → runtime)

`DeepSeekRuntimeIntegrationTest` writes a real GGUF v3 binary (metadata + F32 tensors,
`deepseek2` architecture, MLA + dense + MoE + shared-expert tensors) and exercises:

- `GgufReader.read` → family/dims/MLA ranks/dense-lead/expert fields asserted;
  `blk.1.ffn_gate_exps.weight` shape `[nEmb, ffExp, experts]`, MLA tensors present.
- `ModelIntrospector` → `DeepSeekAdapter` descriptor + `ExecutionPlanner` **executable**.
- `EnrRuntime.loadModel` → `ModelInstance` selects `DeepSeekTransformer` → `infer`
  generates tokens; `unloadModel` releases it.

**This is synthetic evidence, not real-model validation.**

### 5.3 Full regression

```
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn clean test
```

Result: **375 tests, 0 failures, 0 errors, 0 skipped** (exit 0). The count grows from the
previous 356 by `DeepSeekTransformerTest` (5), `DeepSeekRuntimeIntegrationTest` (4),
`RopeFrequenciesTest` (5), `MoeBlockQuantizedTest` (2) and three new `MoeRoutingTest`
cases.

> Note: one intermediate rerun stalled in the unrelated, pre-existing
> `ModelManagementServiceTest.tearDown` (its stub downloader loop) while a second Maven
> build was competing for CPU; the clean rerun above completed normally. This is an
> environmental test-timing flake in code untouched by this phase, not a regression.

No test was deleted, weakened, skipped or mocked. Existing Llama/Mistral/Qwen2/Qwen3,
MiMo and Qwen4 tests are unchanged and pass.

---

## 6. Numerical evidence (synthetic)

- MLA latent absorption vs naive materialized K/V: max abs diff **≤ 1e-5**
  (`MlaAttentionTest`).
- Prefill vs token-by-token decode through the full 2-layer MLA+dense+MoE model: max
  abs logit diff **≤ 1e-5** (`DeepSeekTransformerTest`).
- Q8_0 routed-expert path vs F32 reference: max abs diff within **2% of max activation**
  (`MoeBlockQuantizedTest`).
- `kq_scale` with no RoPE scaling: `1 / sqrt(key_length_mla)` (asserted positive by the
  transformer test; matches llama.cpp `mscale=1`).

These are unit/synthetic bounds; they do not substitute for a reference comparison on a
real DeepSeek GGUF.

---

## 7. Memory behaviour

The latent MLA cache is the only new persistent per-session state. `State` stores, per
trunk layer, `capacity × (kv_lora_rank + qk_rope_head_dim)` floats and grows
geometrically from 256 tokens (doubling), released when the session is collected
(weak-keyed map) or cleared on reset.

- Tiny synthetic model (`kvLora 6`, `rope 4`, 2 layers, 256 tokens): **20 480 bytes**
  (observed via `latentCacheBytes`).
- DeepSeek-V3 dimensions (60 trunk layers, `kv_lora 512`, `rope 64`): ≈ **35 MB** at
  256 tokens, ≈ **566 MB** at 4096 tokens (analytic; not measured against a real model).

Weights remain packed: 3-D expert tensors are never expanded to F32 (per-expert
`QuantizedWeight` slice views), and the 2-D quantized projections are consumed by
`matmulQuantized`. MLA per-head `wk_b`/`wv_b` are materialized **one layer at a time**
inside the forward pass (bounded transient memory, not cached across layers); this is a
deliberate correctness-first choice and a known performance limitation for real models.

---

## 8. Remaining limitations and blockers

| Item | Status | Reason |
|---|---|---|
| Real DeepSeek V2/V2-Lite/V3/V3.1/R1 load + forward + generation | **BLOCKED** | no DeepSeek GGUF installed; multi-GB download not authorized |
| Reference numerical validation (llama.cpp / HF) | **BLOCKED** | requires a real model |
| Real-model memory/admission measurement | **BLOCKED** | requires a real model |
| MLA `wk_b`/`wv_b` per-layer materialization performance | **LIMITATION** | correctness-first; a quantized-GEMV-based absorption path is the next optimization if real-model throughput matters |
| DeepSeek V1 (`deepseek`), OCR (`deepseek2-ocr`), V3.2 (`deepseek32`), V4/V4.1 | **NOT IMPLEMENTED** | distinct architectures/semantics; rejected explicitly |
| MTP/NextN execution | **NOT IMPLEMENTED** | `block_count − nextn` trunk is executed; MTP head is mapped but unused |
| CUDA | **NOT IMPLEMENTED** | out of scope for this phase |
| Streaming/cancellation/concurrency on a real model | **NOT VERIFIED** | exercised only synthetically |

Known architectural notes:

- `RuntimeCapabilities.current()` now reports `MLA` and `MOE_TOPK` as executable. This
  also means Qwen4's `MOE_TOPK` is no longer reported missing (Qwen4 MoE is implemented
  and exercised by `Qwen4RuntimeTest`); its remaining reported gap is
  `ATTENTION_INDEXER`. The Qwen4 test was updated accordingly (strengthened, not
  weakened).
- `DeepSeekAdapter.recognizes` was narrowed from a speculative
  `deepseek2/deepseek3/deepseek/deepseek2ocr` set to the real GGUF architecture name
  `deepseek2` (V2, V2-Lite, V3, V3.1, native R1). Distilled R1 models carry Llama/Qwen
  identifiers and use `LlamaLayoutAdapter`.

---

## 9. Acceptance status

1. DeepSeek GGUF tensor mapping — **IMPLEMENTED / VERIFIED (synthetic)**
2. Synthetic GGUF loading tests — **PASS**
3. Full MLA execution — **PASS (unit + synthetic forward)**
4. Latent KV cache — **PASS (prefill ≡ decode)**
5. Dense + MoE FFN — **PASS (routing, group masking, bias, shared expert, Q8_0 slices)**
6. Full transformer forward — **PASS (synthetic)**
7. Prefill — **PASS (synthetic)**
8. Incremental decode — **PASS (synthetic)**
9. Synthetic generation — **PASS**
10. Standard `EnrRuntime` integration — **PASS (synthetic)**
11. Memory bounded — **PASS (bounded latent cache; analytic V3 sizing)**
12. Existing tests intact — **PASS**
13. Full regression — **PASS** (see §5.3)
14. Real-model validation — **BLOCKED**
