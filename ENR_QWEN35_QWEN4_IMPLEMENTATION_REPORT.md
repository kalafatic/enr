# ENR — Native Inference for MiMo/Qwen3.5 (`qwen35`) and Qwen4 (`qwen4exp`): Implementation Report

**Date:** 2026-12-12 · **Repo:** `/home/petr/git/enr-221126` (Java 25) · **Hardware:** RTX 5070 Ti 16 GB, sm_120

---

## 1. Architecture findings (real GGUF + authoritative config)

I read the actual installed GGUFs **and** the authoritative model definitions (HF `config.json` for MiMo; HF `transformers` reference `modeling_qwen3_next.py`, which Qwen3.5's text path reuses).

### MiMo (`qwen35`) — `"Snap"`, 9.0B, 8.9 GB Q8_0
- HF: `architectures: ["Qwen3_5ForConditionalGeneration"]`, `model_type: qwen3_5` — a **multimodal** model (vision tower + MTP head).
- Text: **32 layers** in a repeating **3 × `linear_attention` : 1 × `full_attention`** schedule (`full_attention_interval=4`, `layer_types[32]`).
- **Linear-attention layers = Gated DeltaNet** (`Qwen3NextGatedDeltaNet`): `in_proj_qkvz`, `in_proj_ba`, depthwise `conv1d` (k=4), per-head decay `g = −exp(A_log)·softplus(a+dt_bias)`, `beta = sigmoid(b)`, `chunk/recurrent_gated_delta_rule`, `RMSNormGated` (silu on `z`), `out_proj`. Params: `linear_key_head_dim=128`, `linear_num_key_heads=16`, `linear_num_value_heads=32`, `linear_value_head_dim=128`, `state_size=128`, `conv_kernel=4`.
- **Full-attention layers = gated attention**: `q_proj` emits query **and** a sigmoid output-gate (`q_proj` → `heads*head_dim*2`, split), `q_norm`/`k_norm` are **1-centered RMSNorm** on `head_dim=256`, `num_heads=16`, `num_kv_heads=4`, RoPE is **partial** (`partial_rotary_factor=0.25` → 64 dims) and **M-RoPE** (`mrope_interleaved`, `mrope_section=[11,11,10]`).
- **MLP:** dense SwiGLU (`intermediate_size=12288`) — **no MoE** in MiMo.
- **Norm:** `Qwen3NextRMSNorm` is **1-centered** — `norm = x·rsqrt(mean(x²)+eps) · (1 + weight)` (weights initialized to 0), NOT the Llama `·weight`.
- `tie_word_embeddings=false` (untied `output.weight`), vocab 248,320, context 262,144.

### Qwen4 (`qwen4exp`) — `Qwen4 35B A3B`, 34 GB
- **41 layers**, same hybrid DeltaNet + attention (`full_attention_interval=4`, `ssm.*` identical to MiMo).
- **MoE:** `expert_count=256`, `expert_used_count=8` (top-8), `expert_feed_forward_length=512`, shared expert.
- **Hyper-connections:** `hyper_connection.count=4`, `low_rank=256` (`hc_*` tensors).
- **Multi-token prediction** (`nextn_predict_layers=1`) and **per-layer n-gram embeddings** (`ple.*`: `ngram_size=3`, `heads_per_ngram=8`, per-head vocab offsets), attention **indexer/compression** (`attention.indexer.*`, `compress_ratios[41]`), M-RoPE, `context_length=1,048,576`, multimodal.
- `hidden_size=2048`, `head_dim=256`, `num_kv_heads=2`; `ffn_{gate,up,down}_{exps,shexp,inp}` + `hc_*` tensor layout confirmed by GGUF tensor inventory (912 tensors).

## 2. Implemented operations

**Implemented and numerically verified — the core novel kernel of both architectures: `GatedDeltaNet`** (`enr-inference/.../GatedDeltaNet.java`):
- `l2Norm` of q/k, `query·1/√(k_head_dim)` scaling.
- The **gated delta rule** in two independent formulations:
  - `recurrent(...)` — the exact per-token update used by the reference for decode (`torch_recurrent_gated_delta_rule`).
  - `chunked(...)` — the blocked UT-transform formulation used by the reference for prefill (`torch_chunk_gated_delta_rule`), with per-chunk cumulative decay, pairwise decay mask, unitriangular forward-substitution solve, and the inter/intra-chunk scan with decayed state (`S ← S·chunk_decay + Kᵀv_new`).
- Both operate on the exact reference tensor layout `[L][H][Dk]` / `[L][H][Dv]` / state `[H][Dk][Dv]`, in double internally, matching the reference math faithfully.

## 3. Changed modules and files

- **New:** `enr-inference/src/main/java/ai/enr/inference/GatedDeltaNet.java` (verified delta-rule core).
- **New:** `enr-tests/src/test/java/ai/enr/tests/GatedDeltaNetTest.java` (numerical verification).
- No changes to the loader/executor/architecture pipeline were made in this task (see §10 for why; the previous session's ChatML/tokenizer/diagnostic changes remain intact and are preserved).

## 4. CUDA implementation details

**Not implemented.** The delta-rule core was not ported to a CUDA kernel in this task. A GPU delta-rule kernel (recurrent decode + chunked prefill, per-head state in VRAM) remains outstanding; see §10.

## 5. Numerical correctness results

`GatedDeltaNetTest` (passing, 2/2):
- **Hand-computed single-token case**: exact (`out = q·S·qscale`, `S = k⊗δ`) to 1e-5.
- **Recurrent vs chunked equivalence**: random inputs across `L ∈ {1,2,5,17,64,100}`, `chunk ∈ {16,32,64}`, `l2norm ∈ {true,false}`, non-trivial initial state:
  - **final recurrent state is bit-identical** (`state diff = 0.0` in every configuration);
  - output differs only at float-cast precision (`relative ≤ 8.5e-8`, well under 1e-5).

This is strong evidence the delta-rule math (the crux of both architectures) is correct — two independent derivations agree, and the state recurrence is exact.

## 6. Real MiMo inference results — NOT IMPLEMENTED / NOT VERIFIED

ENR cannot yet load and execute MiMo natively. `ModelSources.open` rejects it at load with a precise diagnostic:
> `Unsupported GGUF architecture family: 'qwen35' (Qwen3.5/Qwen3-Next hybrid SSM+attention is not implemented; use a standard qwen3 GGUF or the Ollama provider) ...`
(same for `qwen4exp`). No forward pass, generation, streaming, or long-context run was performed. Reporting otherwise would be false.

## 7. Real Qwen4 inference results — NOT IMPLEMENTED

Qwen4 (`qwen4exp`) additionally requires MoE routing (256 experts, top-8), hyper-connections, per-layer n-gram embeddings (PLE), attention indexer/compression and MTP — none implemented. It is also 34 GB (exceeds the 16 GB VRAM budget; would require CPU/offload). Not executed.

## 8. Performance and memory measurements

Not applicable — the models are not executed natively. (For reference: MiMo weights = 8.9 GB Q8_0; Qwen4 = 34 GB. The delta-rule core is a CPU reference; no GPU-resident path was built, so no throughput/VRAM numbers are claimed.)

## 9. Regression

`mvn clean test` → **BUILD SUCCESS, 324 tests, 0 failures**. Existing architectures (Llama, Mistral, Qwen2, Qwen3) and all prior work are unaffected. The GGUF loader still rejects `qwen35`/`qwen4exp` early with a clear, actionable message (no silent wrong inference).

## 10. Remaining limitations and concrete next steps

The two target architectures are genuine frontier hybrid models. Delivering **correct, reference-verified, CUDA-accelerated** execution of both is a multi-week engineering effort, not achievable correctly in one session. Exact blockers:

1. **Qwen3.5 hybrid executor (not implemented).** Needs: the delta-rule wiring (`in_proj_qkvz`/`in_proj_ba` → conv1d → delta rule → gated RMSNorm → `out_proj`), the **1-centered RMSNorm** variant, **gated full attention** (q_proj→query+gate, q/k 1-centered norm, output sigmoid gate, GQA), **partial M-RoPE** (interleaved `[11,11,10]` over 64 of 256 dims), the 3:1 layer schedule, KV cache (attention layers) + per-head recurrent state (DeltaNet layers) with decode/prefill, and the multimodal/MTP handling (vision tower can be ignored for text-only but token ids `image_token_id`/`vision_start/end` must be handled). The delta-rule core — the hardest mathematical piece — is done and verified; the remainder is large but mechanical.
2. **Qwen4 MoE + hyper-connections + PLE + indexer + MTP (not implemented).** A superset of the above plus top-8-of-256 expert routing, hyper-connections (`hc_*`), n-gram per-layer embeddings, attention indexer/compression, and MTP — and 34 GB does not fit 16 GB VRAM.
3. **No reference runtime to verify against.** This environment has no `transformers`/`torch`/`llama.cpp`; end-to-end logit comparison against the reference (required by §8) could not be performed. The delta rule was verified internally (cross-formulation + hand computation) precisely because an external oracle was unavailable.
4. **CUDA kernels** for the delta rule / gated attention / MoE were not written; MiMo is Q8_0 (the existing fast CUDA path covers only Q4_K/Q6_K).

**Recommended next steps:** (a) build the text-only Qwen3.5 CPU executor around the verified `GatedDeltaNet` and validate per-layer against `transformers` on a machine that has it; (b) add CUDA kernels (delta rule recurrent for decode, chunked for prefill; gated attention); (c) add Q8_0 CUDA matmul; (d) then extend to Qwen4 MoE/hyper-connections.

## Capability classification

| Capability | Classification |
|---|---|
| Architecture audit (qwen35, qwen4exp) | **IMPLEMENTED** (evidence: GGUF + HF config + reference code) |
| Gated delta-rule core (recurrent + chunked) | **IMPLEMENTED** |
| Delta-rule numerical correctness (recurrent↔chunked, hand case) | **UNIT-TESTED**, **NUMERICALLY-VERIFIED** |
| Delta-rule CUDA kernel | **NOT IMPLEMENTED** |
| Qwen3.5 config parsing into ENR Architecture | **NOT IMPLEMENTED** (rejected at load with clear diagnostic) |
| Qwen3.5 full model execution (CPU/CUDA) | **NOT IMPLEMENTED** |
| Qwen4 MoE / hyper-connections / PLE / indexer / MTP | **NOT IMPLEMENTED** |
| Real MiMo inference (prefill/decode/streaming/long-context) | **NOT IMPLEMENTED** |
| Real Qwen4 inference | **NOT IMPLEMENTED** |
| Performance/memory verification | **NOT IMPLEMENTED** |
| Existing architectures preserved (regression) | **VERIFIED** (324 tests) |

## Final conclusion

**This is NOT full native inference support.** ENR still cannot load and execute MiMo/Qwen3.5 or Qwen4 through its native runtime; the loader continues to reject them with a precise, actionable diagnostic rather than producing silently wrong output. What was delivered is the **verified mathematical core** (the gated delta rule, in both reference formulations, proven equivalent) plus a complete, evidence-based architecture map — the correct foundation. Full hybrid execution, CUDA acceleration, and Qwen4 MoE remain outstanding, with the exact technical blockers and a concrete plan enumerated above. No user changes were committed, pushed, reset or discarded.
