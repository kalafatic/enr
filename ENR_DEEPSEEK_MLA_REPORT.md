# ENR DeepSeek MLA Report (independent verification + defect)

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126` · **Mode:** verification (no production source changes; defect documented, not patched)

## 1. What was verified

- GGUF metadata/tensors inspected directly (not assumed): `deepseek2`; `key_length=192`, `value_length=128`, `rope.dimension_count=64`, `kv_lora_rank=512`, `head_count=16`, `block_count=27`, `expert_count=64` (top-6, shared 2), `leading_dense_block_count=1`.
- Legacy layout tensors: `attn_kv_a_mqa.weight` dims `(2048, 576)` = W_KV_A (d_model→latent 512 + decoupled rope key 64); `attn_kv_b.weight` dims `(512, 4096)` = W_KV_B (latent 512 → 16 heads × (nope 128 + v 128)); no split `attn_k_b`/`attn_v_b`; no Q-lora (`attn_q.weight`).
- Adapter/planner: adapter `deepseek2`, executor `DEEPSEEK`, `MLA_LEGACY_KV_B` now **executable** (`native_missing=[]`). Load via ENR API succeeds (`execution_path=cuda`, `native_executable=true`).

## 2. Defect found

**DeepSeek native generation FAILS.** Evidence preserved:
- `/tmp/opencode/deepseek_native_verify.log` — CUDA: HTTP 500 `D2H copy failed: 201` (CUDA_ERROR_INVALID_CONTEXT) during prefill, 0 generated tokens.
- `/tmp/opencode/deepseek_cpu_verify.log` — CPU: returns garbage `""""""""` for "What is 2+2? Reply with the number only." (Ollama on the byte-identical artifact returns `" 4"`).
- `/tmp/opencode/enr_service_bench.log` — `Native inference failed ... after 0 generated token(s): D2H copy failed: D2H copy failed: 201`.

## 3. Root-cause hypothesis (to be confirmed in remediation, not silently patched)

- The CPU-path garbage output indicates the legacy combined `attn_kv_b` per-head projection mapping in `DeepSeekTransformer.layerHeadsLegacy()` is **numerically incorrect** (wrong slicing/ordering of the `[512 → 4096]` W_KV_B into per-head `wkB`/`wvB`). Candidate ordering errors: per-head block `[k_nope | v]` vs `[v | k_nope]`, or head-major vs block-major layout.
- The CUDA `201` (invalid context) is a separate failure mode observed only on the CUDA path (may be a downstream effect of the wrong projection shape, or an independent context/thread issue in the MLA decode upload path).
- This path was previously unreachable (the model was rejected with `MLA_LEGACY_KV_B`), so the defect was never exercised until now.

## 4. Impact on the architecture matrix

DeepSeek: model loads and routes to `ENR_NATIVE`, but real native generation is **FAIL**. Ollama loads and generates the same artifact correctly (`" 4"`).

## 5. Status

- Loading / tensor mapping / capability planning: **PASS**.
- MLA dimensions and legacy slicing: **FAIL** (numerical) — needs remediation against the Ollama reference token stream.
- Real-model native generation: **FAIL**.
- Ollama comparison: **PASS (Ollama correct)**.

Remediation is deliberately deferred to a separate task per the benchmark rules (no production source changes during benchmark execution).
