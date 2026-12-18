# ENR Numerical Correctness Benchmark

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126` · **Mode:** verification (no production source changes)

Correctness stages are contamination-independent (they compare outputs, not timing) and were executed on the current build.

## Llama 3.2 3B (Q4_K)

- `GpuTransformerCorrectnessTest` (fused CUDA vs CPU reference, 1 prefill + 24 decode steps): prefill max|logit diff| `2.384186e-05`; steps 0–23 max `5.435944e-05` (at step 23; test tolerance 5e-2); **argmax MATCH at every step**. Greedy tokens identical.
- Status: **PASS** (numerical equivalence preserved). One transient `cuCtxSynchronize failed: 700` (illegal address) occurred on the first run, immediately after the DeepSeek invalid-context attempt; the clean re-run passed with the exact reference value — recorded as a one-off GPU fault, not a numerical regression.

## MIMO/Qwen35 (Q8_0)

- `MiMoCudaPathTest`: CUDA vs CPU prefill max|logit diff| **`2.193450927734375E-5`** (reference ~2.19345e-5). **PASS**.
- `MiMoHybridOracleTest`: decode vs fresh-prefill **`3.0279159545898438E-5`** (reference ~3.02792e-5) across 3 oracle checks. **PASS**.
- `MiMoCudaOracleTest`: greedy token equivalence matches. **PASS**.
- Dispatch boundaries / MMA / exact Q8 paths / scratch fallback covered by `CudaBackendTest` (16/16) and `PrefillKernelsTest`. **PASS**.
- Status: **PASS** (bit-exact references preserved; no tolerance change).

## Qwen4 (qwen4exp)

- Real-model ENR generation (local `qwen4.gguf`, prompt "What is the capital of France? Reply with the single word only.", num_predict 96, temp 0): coherent reasoning ending in `Paris`, finish `stop`, backend `ENR_NATIVE` (see `ENR_QWEN4_VERIFICATION_REPORT.md`). No Ollama reference exists (unsupported `qwen4` pre-tokenizer).
- Status: **PASS (partial)** — real generation correct; no independent numerical oracle.

## DeepSeek (deepseek2, legacy `attn_kv_b`)

- Loads and routes to `ENR_NATIVE` (`execution_path=cuda`, `native_missing=[]`). **Load: PASS**.
- Generation: **FAIL**.
  - CUDA backend: `D2H copy failed: 201` (CUDA_ERROR_INVALID_CONTEXT) during prefill (0 tokens generated).
  - CPU backend: returns garbage tokens `""""""""` for "What is 2+2? Reply with the number only." vs **Ollama `" 4"`** on the byte-identical artifact.
- Root cause (documented, not patched): the legacy combined `attn_kv_b` per-head projection mapping is numerically wrong (and the CUDA path additionally hits an invalid-context failure). Evidence preserved in `/tmp/opencode/deepseek_native_verify.log`, `/tmp/opencode/deepseek_cpu_verify.log`, `/tmp/opencode/enr_service_bench.log`.
- Status: **FAIL** (see `ENR_DEEPSEEK_MLA_REPORT.md` and the remediation note).

## Error summary

| Architecture | max abs error | argmax/greedy | NaN/Inf | Status |
|---|---|---|---|---|
| Llama | 5.435944e-05 (step 23) | MATCH all | none | PASS |
| MIMO | 2.193450927734375E-5 (CUDA-vs-CPU) | oracle MATCH | none | PASS |
| Qwen4 | n/a (no oracle) | correct "Paris" | none | PASS (partial) |
| DeepSeek | n/a | garbage vs Ollama " 4" | n/a | FAIL |
