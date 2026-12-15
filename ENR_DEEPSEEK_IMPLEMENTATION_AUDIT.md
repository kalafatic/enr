# ENR — Native DeepSeek Implementation Audit

**Date:** 2026-12-13 · **Repo:** `/home/petr/git/enr-221126` · **Java 25**

This audit covers native DeepSeek support added to the shared ENR framework. It is
explicit about what is implemented/verified versus BLOCKED by the absence of a local
DeepSeek model and a reference oracle.

---

## A. Architecture analysis (authoritative: llama.cpp `src/models/deepseek2.cpp`)

DeepSeek **V2, V3 and R1 (native)** all use GGUF architecture `deepseek2` and the
same Multi-head Latent Attention (MLA) topology:

- **Q**: optional low-rank `attn_q_a` (`q_lora_rank`) → `attn_q_a_norm` → `attn_q_b`
  (`n_head * key_length_mla`); or direct `attn_q` when `q_lora_rank == 0`.
- **KV (latent)**: `attn_kv_a_mqa` → `[kv_lora_rank + qk_rope_head_dim]`; the first
  `kv_lora_rank` is the compressed **latent KV** (`attn_kv_a_norm`), the tail is the
  **decoupled RoPE key** `k_pe` (shared across heads).
- **Absorption**: query `q_nope` (nope dims) is multiplied by the per-head `wk_b`
  into the latent space; attention is computed in the latent space plus the RoPE
  score, and the output is projected back by per-head `wv_b`. The KV cache therefore
  stores only `kv_c` (latent) + `k_pe`, never full per-head K/V.
- **QK splits**: `nope_head_dim = key_length_mla − qk_rope_head_dim`,
  `qk_rope_head_dim = rope.dimension_count`, `v_head_dim = value_length_mla`.
- **FFN**: leading `leading_dense_block_count` layers are dense SwiGLU; the rest are
  routed MoE (`expert_count`, `expert_used_count`, `expert_shared_count` shared
  experts, `expert_feed_forward_length`).
- **MTP**: `nextn_predict_layers` (NextN head).
- **Distilled** models marketed as DeepSeek R1 that are actually Llama or Qwen carry
  `llama`/`qwen2`/`qwen3` architecture identifiers and are executed by the existing
  `LlamaLayoutAdapter` path — **not** by the DeepSeek adapter.

---

## B. What was implemented and verified

| Component | Status | Evidence |
|---|---|---|
| `DeepSeekAdapter` (`ai.enr.inference.arch`) | **PASS** | `ArchitectureFrameworkTest.deepSeekDescriptorFromMetadataIsExecutable` (renamed scope: now executable) |
| MLA spec in `ArchitectureDescriptor` (`MlaSpec`) | **PASS** | same test (qLora, kvLora, nope, rope, v) |
| Moe spec + dense-lead layer schedule | **PASS** | same test (experts / top-k) |
| `deepseek2` GGUF loader family + metadata parsing | **PASS** | `DeepSeekRuntimeIntegrationTest.ggufLoadsWithMappedDeepSeekTensors` |
| `DeepSeekTransformer` (full MLA + dense/MoE + shared expert) | **PASS** | `DeepSeekTransformerTest` (forward, prefill ≡ decode, reset, bounded cache, explicit missing-tensor failure) |
| Latent KV cache (`kv_c` + `k_pe`) | **PASS** | `DeepSeekTransformerTest.prefillMatchesIncrementalDecode` (≤1e-5) |
| `MoeRouting.route` (bias, groups, normalisation, scale) | **PASS** | `MoeRoutingTest` |
| Packed quantized routed experts (`MoeBlock.routedExpertsQuantized`) | **PASS** | `MoeBlockQuantizedTest` (Q8_0 vs F32 ≤2%) |
| `RopeFrequencies` (standard / linear / YaRN) | **PASS** | `RopeFrequenciesTest` |
| `MlaAttention` shared primitive (latent-KV absorption + decoupled RoPE + per-head `wk_b`/`wv_b`) | **PASS** | `MlaAttentionTest` (absorbed vs naive materialized attention, ≤1e-5) |
| Standard runtime integration (`EnrRuntime` generation) | **PASS (synthetic)** | `DeepSeekRuntimeIntegrationTest.generationThroughEnrRuntime` |
| Registration in `ArchitectureRegistry.withBuiltins()` | **PASS** | registry recognises `deepseek2` |

All of the above except the registration/adapter tests use a **synthetic** tiny
`deepseek2` GGUF; no real DeepSeek model was executed. The executor is a composition of
shared primitives (not a second engine).

---

## C. Architecture matrix (honest)

| Variant | Recognition | GGUF loading | CPU forward | CPU generation | Runtime integration | Reference | CUDA | Final |
|---|---|---|---|---|---|---|---|---|
| DeepSeek V2 | PASS | **PASS (synthetic)** | **PASS (synthetic)** | **PASS (synthetic)** | **PASS (synthetic)** | BLOCKED | NOT IMPLEMENTED | **PARTIAL** (native CPU path implemented; real-model validation BLOCKED) |
| DeepSeek V2 Lite | PASS | **PASS (synthetic)** | **PASS (synthetic)** | **PASS (synthetic)** | **PASS (synthetic)** | BLOCKED | NOT IMPLEMENTED | **PARTIAL** (lite variant: `attn_q` path implemented via tensor presence) |
| DeepSeek V3 | PASS | **PASS (synthetic)** | **PASS (synthetic)** | **PASS (synthetic)** | **PASS (synthetic)** | BLOCKED | NOT IMPLEMENTED | **PARTIAL** (group routing + selection bias + shared experts implemented) |
| DeepSeek V3.1 | PASS (same arch family) | **PASS (synthetic)** | **PASS (synthetic)** | **PASS (synthetic)** | **PASS (synthetic)** | BLOCKED | NOT IMPLEMENTED | **PARTIAL** |
| DeepSeek R1 (native) | PASS | **PASS (synthetic)** | **PASS (synthetic)** | **PASS (synthetic)** | **PASS (synthetic)** | BLOCKED | NOT IMPLEMENTED | **PARTIAL** |
| DeepSeek R1 distilled (Llama/Qwen) | handled by `LlamaLayoutAdapter` | PASS (existing) | PASS (existing) | PASS (existing) | PASS (existing) | PASS (existing) | PASS (existing, fused Q4_K/Q6_K) | **PASS** (existing path) |

> The `deepseek2` executor is shared by all listed native variants; "synthetic" means a
> generated `deepseek2` GGUF of tiny dimensions, never a real DeepSeek model.

### Exact BLOCKER

- **No local DeepSeek GGUF.** Installed models are only MiMo (8.9 GB Q8_0) and Qwen4
  (34 GB). Downloading a multi-GB DeepSeek model requires explicit user approval, which
  was not given. Therefore **real-model** loading, forward, generation, reference
  comparison and memory measurement are **BLOCKED** — not "passing".
- The loader now accepts `deepseek2` and the executor is wired through `ModelInstance` /
  `EnrRuntime`; the planner reports DeepSeek executable (`MLA`, `MOE_TOPK`, `PARTIAL_ROPE`,
  `DENSE_SWIGLU`).

---

## D. Implemented in the CPU phase (was previously "remaining work")

1. `DeepSeekTransformer` composing embedding → MLA (`MlaAttention` absorption, Q LoRA,
   latent KV, decoupled RoPE) → dense/MoE FFN + shared expert → output, with a per-session
   latent cache (`kv_c` + `k_pe`) and `KVCache`-driven position/reset.
2. Loader support for `deepseek2` metadata and tensor mapping (MLA tensor names) with
   packed expert storage preserved.
3. DeepSeek-specific details: YaRN-derived `kq_scale` (`mscale`), attention temperature,
   `expert_weights_norm`/`scale`, expert-group routing, V3 selection bias, ungated shared
   expert.
4. `ModelInstance`/`EnrRuntime` integration (standard lifecycle, no second engine).
5. CUDA for MLA/MoE — **still not implemented** (out of phase).
6. MTP/NextN execution — **still not implemented** (trunk = `block_count − nextn`).
7. Real-model validation against a compatible llama.cpp/HF reference — **BLOCKED**
   (no model).

---

## E. Shared-runtime consistency

- No second inference engine, model lifecycle, generation pipeline or cache manager was
  added. `DeepSeekTransformer` extends the shared `Transformer` and composes shared
  primitives (`MlaAttention`, `MoeRouting`, `MoeBlock`, `RopeFrequencies`, `HybridOps`),
  using `ModelWeights` for packed quantized storage and the session `KVCache` for
  position/reset semantics.
- Shared operations added this phase are architecture-neutral:
  `MoeRouting.route` (softmax gating + bias + groups + norm + scale),
  `MoeBlock.routedExpertsQuantized`/`gemvQuantized`, `RopeFrequencies`, and
  `HybridOps.partialRopeHalfFreqs` (`partialRopeHalf` behavior preserved).
- Existing architectures (Llama/Mistral/Qwen2/Qwen3, MiMo, Qwen4) are unchanged apart
  from: the additive `MlaSpec` descriptor component (`null` for other families);
  `Architecture` gaining DeepSeek accessors; `RuntimeCapabilities` now reporting `MLA`
  and `MOE_TOPK` executable (the latter also affects Qwen4's plan, which is correct).

---

## F. Regression

Full `mvn clean test`: see §G. Focused DeepSeek suite:
`DeepSeekTransformerTest` 5/5, `DeepSeekRuntimeIntegrationTest` 4/4,
`RopeFrequenciesTest` 5/5, `MoeBlockQuantizedTest` 2/2, `MoeRoutingTest` 5/5,
`ArchitectureFrameworkTest` 6/6, `MlaAttentionTest` 1/1.

## G. Regression result

Full `mvn clean test` → **375 tests, 0 failures, 0 errors, 0 skipped** (previous round: 356; this round
adds the DeepSeek executor, loader, RoPE, MoE-routing and quantized-expert tests). No
test was deleted, weakened or skipped.

## H. Implementation reference

See `ENR_DEEPSEEK_CPU_IMPLEMENTATION_REPORT.md` for the file list, test commands,
numerical evidence, memory sizing and the acceptance status.
