# ENR DeepSeek MLA Correction Report

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126`

## Defect (not yet corrected)

The legacy combined `attn_kv_b` MLA layout now loads and routes to `ENR_NATIVE`, but native generation is incorrect:

- **CUDA:** `D2H copy failed: 201` (CUDA_ERROR_INVALID_CONTEXT) during prefill, 0 tokens.
- **CPU:** prompt `What is 2+2? Reply with the number only.` → garbage `""""""""` vs **Ollama `" 4"`** on the identical artifact.

## Tensor layout (measured from the GGUF)

- `attn_kv_a_mqa.weight` (2048, 576) = W_KV_A → latent `kv_c` (512) + decoupled rope key `k_pe` (64).
- `attn_kv_b.weight` (512, 4096) = W_KV_B → 16 heads × (nope 128 + v 128).
- No `attn_k_b`/`attn_v_b` split; no Q-lora (`attn_q.weight`).

## Suspected root cause (not yet confirmed)

`DeepSeekTransformer.layerHeadsLegacy()` splits the combined W_KV_B into per-head `wkB`/`wvB`. The exact per-head ordering/strides are unverified against a trusted reference — plausible error candidates are `[k_nope|v]` vs `[v|k_nope]` per-head ordering, or head-major vs block-major layout. Additionally the CUDA `201` (invalid context) is treated as a **separate** failure mode from the tensor-mapping error and must be fixed independently (the task requires investigating both).

## Status

- Model loading / routing: **PASS**.
- CPU numerical correctness: **FAIL** (garbage vs Ollama).
- CUDA correctness: **FAIL** (`201`).
- Acceptance: **FAIL** — not corrected this phase (the phase budget was spent on the MIMO decode attempt; the DeepSeek mapping requires per-layout verification against an independent reference).

## Plan (next)

1. Enumerate the plausible per-head layouts and verify offsets against the dequantized tensor + an independent implementation (llama.cpp DeepSeek V2 legacy convert).
2. Fix `layerHeadsLegacy` + a real-model CPU run must reproduce `4` (token/semantic match with Ollama).
3. Then investigate the CUDA `201` context failure separately.
