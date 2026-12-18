# ENR Architecture Execution Report

**Date:** 2026-12-16  
**Repository:** `/home/petr/git/enr-221126`  
**Runtime:** ENR 2.6.12-SNAPSHOT, Java 25, shared runtime + architecture adapters/executors  
**Companion reports:** `ENR_CUDA_PERFORMANCE_REPORT.md`, `ENR_QUALITY_REGRESSION_REPORT.md`, `ENR_FINAL_BENCHMARK_REPORT.md`

---

## 1. Executive Summary

The shared architecture remains:

```text
EnrRuntime → ModelInstance → ArchitectureAdapter/ExecutorKind
  → Architecture-specific executor → shared ComputeBackend (CUDA/CPU)
```

No duplicate inference engine, scheduler, tokenizer or lifecycle manager was
added. Architecture work in this task:

- **Llama / standard layout:** kept the shared `GpuTransformer` fused CUDA path
  and accelerated it with tensor-core prefill, tiled prefill attention,
  warp-parallel decode attention with fused KV append, fused QKV+RoPE, Q8_0
  kernels and bounded/slice-aware weight caching. No silent fallback; explicit
  `fused_fallback_reason` remains for unsupported shapes/quant formats.
- **MIMO / Qwen35 / Qwen3-Next:** real MiMo GGUF is `general.architecture=qwen35`;
  it remains implemented by `Qwen35Adapter` (`ExecutorKind.HYBRID`) and
  `HybridTransformer`, now dispatching batched Gated DeltaNet recurrence,
  causal conv1d, gated RMSNorm, partial RoPE, gating and SwiGLU to the shared
  CUDA backend through `HybridKernels` when CUDA is available. CPU fallbacks are
  counted and reported. Real CUDA path matches the llama.cpp reference tokens;
  a full device-resident hybrid graph is still future work.
- **DeepSeek `deepseek2`:** `DeepSeekTransformer` now dispatches absorbed MLA
  decode to a CUDA `mla_decode` kernel through `MlaKernels` when available;
  synthetic CUDA vs CPU max|logit diff| is 1.49e-8 with no CPU fallback.
  Real split-layout DeepSeek validation remains **BLOCKED** (no local artifact);
  legacy combined `attn_kv_b` remains explicitly unsupported.
- **Qwen4 `qwen4exp`:** fixed two real defects (duplicated hyper-connection
  residual add; CPU packed-slice byte offset ignored), dispatched major
  architecture ops to shared backend kernels and verified real 34 GB GGUF
  end-to-end generation on both CPU and CUDA. CPU and CUDA both produce
  `[11751, 13, 561, 6511]` → `" Paris. The capital"` for "The capital of France is".
- **Qwen2/Qwen3 dense:** remain on `LlamaLayoutAdapter`/standard executor;
  no new real-model validation this task.
- **MIMO CUDA lifecycle:** session state remains owned by `HybridTransformer`
  and cleared by `releaseSession`/`releaseAllSessions`; per-op CUDA methods
  allocate and free device buffers in `finally`; cancellation is checked by the
  shared `GenerationEngine` between decode steps. Tests verify token correctness
  and session release calls.

---

## 2. Architecture / Executor / Support Status

| Architecture family | Adapter / ExecutorKind | Real artifact test status in this task | Execution path / limitations |
|---|---|---|---|
| `llama` (and standard Mistral/StableLM) | `LlamaLayoutAdapter` / `STANDARD` → `GpuTransformer` or `Transformer` | **PASS** on real `llama3.2:3b`: `GpuTransformerCorrectnessTest`, `GpuPrefillAndLifecycleTest`, `GpuUnloadDuringInferenceTest`, `PrefillKernelsTest`, `RealQuantizedCudaTest`, `QuantizedCudaKernelTest`, `LlamaQualityRegressionTest`, final benchmark | Fused CUDA for Q4_K/Q6_K, tied embeddings, RoPE, bias-free; explicit fallback reason otherwise. Q5_K/Q4_0 etc not fast-pathed. |
| `qwen2` / `qwen3` dense | `LlamaLayoutAdapter` / `STANDARD` | **NOT_TESTED real** this task (existing `Qwen3TemplateTest` passes) | Standard executor supports Q/K/V biases in `Transformer`; fused path rejects bias-bearing shapes explicitly to per-op CUDA. |
| `qwen35` / `qwen3next` / MiMo | `Qwen35Adapter` / `HYBRID` → `HybridTransformer` | **PASS (real CUDA token oracle)** `MiMoCudaOracleTest` 10/10 reference token IDs exact; **PASS** `MiMoCudaPathTest` max logit diff 1.72e-5 (<1e-2); CPU oracle `MiMoHybridOracleTest` 10/10 exact | CUDA kernels for Gated DeltaNet batch recurrence, causal conv1d batch, gated RMSNorm, partial rope, sigmoid gating, SwiGLU, Q8_0 GEMV/GEMM. Host orchestration/transfers remain; no fully device-resident graph yet. |
| `deepseek2` split MLA + MoE | `DeepSeekAdapter` / `DEEPSEEK` → `DeepSeekTransformer` | **PASS (synthetic CUDA MLA)** `DeepSeekCudaMlaTest` max logit diff 1.49e-8, no `mla_decode` fallback; existing CPU synthetic `DeepSeekTransformerTest`/`DeepSeekRuntimeIntegrationTest` PASS | Dense/shared projections and quantized routed MoE use shared backend; MLA absorption via CUDA `mla_decode`; RoPE/latent state host orchestration remains. **Real model BLOCKED**. |
| DeepSeek legacy combined `attn_kv_b` | `DeepSeekAdapter` → **not executable** (`MLA_LEGACY_KV_B`) | Existing `ArchitectureFrameworkTest` PASS; catalog inspection confirms local `deepseek-coder-v2:16b-lite...` explicitly unsupported | No silent fallback or claim of support. |
| `qwen4exp` | `Qwen4ExpAdapter` / `QWEN4` → `Qwen4Transformer` | **PASS real model**: `Qwen4LoadTest`, `Qwen4DeltaLayerTest`, `Qwen4ForwardTest`, `Qwen4GenerationTest` (CPU), `Qwen4CudaGenerationTest` (CUDA), `Qwen4RuntimeTest` (CPU runtime) | Q4_K/Q6_K dense/expert slices accelerated via bounded cache + GPU kernels; conv/delta/norm/rope/attention-gate/shared-SwiGLU dispatched via HybridKernels; MTP and QSA indexer >2048 explicit unsupported. |
| Unsupported loader families (`qwen3moe`, `nemotron_h_moe`, Mamba, DeepSeek OCR/V3.2/V4) | Loader gate rejects | Existing tests/catalog checks report unsupported | Explicit diagnostic, no dense fallback. |

---

## 3. DeepSeek MLA / MoE GPU Implementation

### 3.1 Acceptance and layout

Supported split `deepseek2` tensor layout:
- `blk.N.attn_q_a.weight`/`attn_q_b.weight` (optional Q LoRA) and direct
  `attn_q.weight`;
- `attn_kv_a_mqa.weight` producing latent `kv_c [kvLora]` + decoupled `k_pe [rope]`;
- per-head `attn_k_b.weight` (`wkB [head][nopeDim][kvLora]`) and
  `attn_v_b.weight` (`wvB [head][kvLora][vDim]`);
- dense lead layers and MoE layers with `ffn_gate/up/down_exps.weight`
  (packed expert slices via `ModelWeights.expertQuantized`) and shared experts.

The legacy combined `attn_kv_b.weight` layout remains detected by the adapter as
`Capability.MLA_LEGACY_KV_B` and rejected by `ExecutionPlanner`/`NativeReadiness`.

### 3.2 CUDA MLA kernel (`mla_decode`)

`enr-compute-cuda/src/main/cuda/prefill_kernels.cu::mla_decode`, exposed through
`ai.enr.compute.MlaKernels` and implemented by `CudaBackend`:
1. One block per head; `qAbs[j] = sum_i qNope[i] * wkB[i][j]` written to shared
   memory.
2. Scores for all cached latent positions parallelised across warps (lanes split
   `kvLora` and `ropeDim` dimensions, warp reduction), written to a temporary
   score buffer.
3. Block-wide max/sum softmax, normalized probabilities in place.
4. `latent[j] = sum_c p_c * kvC[c][j]` in shared memory.
5. `out[head][v] = sum_j latent[j] * wvB[j][v]`.

`DeepSeekTransformer` uses the GPU path when `MlaKernels.mlaCudaAvailable()`;
otherwise it records a `mla_decode` CPU fallback counter. MLA head projection
matrices are materialized once per layer/name (`headProjectionCache`) and cached
on device by float-array identity; dense/quantized linear projections use
`CudaBackend.matmulQuantized` (Q4_K/Q6_K/Q8_0) or shared matmul; quantized
routed MoE uses `MoeBlock.routedExpertsQuantized(backend, ...)`.

### 3.3 Verification and limitations

- `DeepSeekCudaMlaTest` (synthetic `deepseek2` GGUF fixture, real CUDA):
  - CUDA prefill vs CPU max|logit diff| **1.49e-8**.
  - Incremental decode matches CPU within 2e-3 gate.
  - `cpuFallbackCounts()` has no `mla_decode` entry on CUDA.
- DeepSeek CLI/runtime synthetic tests continue to pass on CPU.
- **Real-model validation: BLOCKED** — no split-layout DeepSeek GGUF is present
  locally; `deepseek-coder-v2:16b-lite-instruct-q4_K_M` uses the legacy combined
  layout and is rejected explicitly. Real DeepSeek MLA/MoE support is **not**
  claimed based on synthetic tests alone.
- Remaining host-side ops in `DeepSeekTransformer`: RoPE of q/kv vectors, latent
  cache copy/update, Q/KV projection output splitting and MoE routing are host
  arrays; projections and MLA absorption are GPU. Attention score scratch is
  allocated per call and freed.

---

## 4. MiMo / Qwen35 Hybrid CUDA Execution

### 4.1 CUDA kernels added (`hybrid_kernels.cu`)

| Kernel | Purpose | CPU fallback key |
|---|---|---|
| `delta_rule_batch` | L-token gated delta recurrence, H heads, l2norm + qscale, in-place state | `gated_delta_rule` |
| `conv1d_batch_causal_silu` | causal depthwise conv over L tokens with carry state + SiLU | `conv1d_causal_silu` |
| `rmsnorm_gated_silu` | per-head RMSNorm + silu gate (Qwen35) | `rmsnorm_gated_silu` |
| `rmsnorm_gated_sigmoid` | per-head RMSNorm + sigmoid gate (Qwen4) | `rmsnorm_gated_sigmoid` |
| `rope_half_batch` | batched rotate-half partial RoPE | `partial_rope_half` |
| `sigmoid_mul` | x *= sigmoid(gate) | `attention_sigmoid_mul` |
| `silu_mul` (existing) | SwiGLU gate/up product | `dense_mlp_swiglu`, `moe_swiglu` |
| `gemv_q8_0_warp`, `gemv_q8_0_batch_exact` | Q8_0 decode/batch projections | through `ComputeBackend` |
| `gemm_f16_mma` + `dequant_q8_0_to_f16` | tensor-core Q8_0 prefill conversion path | through `ComputeBackend` |

`HybridTransformer` checks `backend instanceof HybridKernels && hybridCudaAvailable()`
and dispatches; if the backend does not provide accelerated kernels (e.g.,
`CpuBackend`, expected CPU execution), it runs the portable Java primitives and
increments per-op fallback counters. `HybridTransformer.cpuFallbackCounts()`
returns the inventory; an empty map on CUDA means none of the tracked ops ran on
CPU.

### 4.2 Verified MiMo real-model results (gated)

- `MiMoHybridOracleTest` (CPU path, reference captured from llama.cpp via
  Ollama): 10/10 greedy tokens exact; decode vs fresh prefill max diff 3.0e-5.
- `MiMoCudaPathTest` (CUDA vs CPU, final build): first token 248068 matches
  reference; **max|logit diff| = 1.72e-5** (<1e-2 gate); cold prefill 16.14 s.
- `MiMoCudaOracleTest` (CUDA path, final build): **10/10 reference greedy
  tokens exact**, prefill 18.34 s; tracked `cpuFallbackCounts()` empty.
- `MiMoProfile` final build: first cold forward **17.36 s**, warm second forward
  **303 ms**; CPU-side lazy read/materialization of the 9.5 GB Q8_0 GGUF
  dominates cold time. Profiled GPU kernels across two forwards totalled
  130.45 ms (~65 ms/forward): `gemv_q8_0_batch_exact` 107.12 ms (496 calls;
  exact public Q8 path), `delta_rule_batch` 6.60 ms, `rmsnorm` 6.13 ms,
  `gemv_q8_0_warp` 4.27 ms, gated norm/conv1d/rope/silu/gating ~6 ms.

### 4.3 Remaining MIMO/Qwen35 gaps

- The executor still transfers activations/state between host and device per
  operation; a persistent device-resident hybrid graph with fused DeltaNet/
  conv/RoPE/gating kernels would remove host orchestration overhead and is not
  yet implemented.
- g/beta softplus/sigmoid, head expansion/reorder loops, q/k per-head RMSNorm
  and layout copies remain Java host work (small relative to moved ops but
  explicitly not claimed as GPU).
- Cancellation is at token boundaries via `GenerationEngine`; no mid-kernel
  cancellation. `releaseSession`/`releaseAllSessions` clear host state and
  per-call device buffers are freed in `finally`; registry/reload tests remain
  covered by shared lifecycle tests.

---

## 5. Qwen4 End-to-End Generation

### 5.1 Defects fixed

1. **`Qwen4Transformer.hcCombine` duplicated residual add** — removed the
   duplicate `res += blockOut*w` accumulation.
2. **`CpuBackend.matmulQuantized` ignored `QuantizedWeight.byteOffset`** for
   packed 3-D expert slices; all CPU expert projections read from the wrong
   offset, producing incoherent greedy text. Fixed in both parallel and
   reference paths; regression test `QuantizedSliceMatmulTest` added.
3. **`CudaBackend.uploadQuantized` uploaded full backing tensors for expert
   slices and cached by wrapper identity** — caused unbounded device growth and
   OOM on Qwen4. Fixed with slice-offset uploads, composite cache keys and a
   bounded LRU cache (`min(totalMemory*3/4, 12 GiB)`) that also accounts for
   free device memory minus a reserve and evicts/retries on allocation failure.
4. Qwen4 `HybridKernels` dispatch wired for conv1d, Gated DeltaNet, sigmoid-gated
   RMSNorm, partial RoPE, gating, shared-expert SwiGLU and attention core.

### 5.2 Real 34 GB GGUF verification

Artifact: `/home/petr/.enr/models/qwen4/qwen4.gguf` (912 tensors; Q4_K/Q6_K
dense and 256-expert tensors, 22 BF16 indexer tensors, Q5_0/PLE embedding).

| Test | Result |
|---|---|
| `Qwen4LoadTest` | **PASS** — metadata/tensor mapping, packed expert slices, load+parse 0.17–0.33 s |
| `Qwen4DeltaLayerTest` | **PASS** — real trunk delta layer 0 finite output (949 ms) |
| `Qwen4ForwardTest` | **PASS** — full 40-layer trunk forward, 2 tokens, finite logits, vocab 248320 (22.66 s CPU) |
| `Qwen4GenerationTest` (CPU backend) | **PASS** — prompt 5 tokens, greedy 4 generated `[11751,13,561,6511]`, text `" Paris. The capital"` (37.64 s) |
| `Qwen4CudaGenerationTest` (CUDA backend) | **PASS** — JUnit 26.39 s, same `[11751,13,561,6511]` text, `fallbacks={}`; profiling: cold prefill 25.51 s, decode steps 415/475/421/337 ms, peak VRAM 4.18 GB |
| `Qwen4RuntimeTest` | **PASS** — production `EnrRuntime` CPU path generated 4 coherent tokens `[11751,13,561,242476]` → `" Paris. The Eiff"` under default sampled decoding (40.48 s) |

Limitations:
- Qwen4 `forward` processes prompt tokens one token at a time (seq=1 per
  call), so prefill is not tensor-core batched for Qwen4; expert weights use
  bounded LRU device cache and may evict/re-upload for long multi-token runs.
- QSA indexer beyond top-k 2048 throws explicit `UnsupportedOperationException`
  (dense attention is exact only up to top-k); MTP optional head is not executed;
  PLE conv loop and some hyper-connection loops remain host Java.
- `per_layer_token_embd.weight` (14 GB Q5_0) is accessed row-wise through
  `ModelWeights.getRow`; it is never uploaded wholesale.

---

## 6. CPU Fallback Inventory and Diagnostics

| Executor | Accelerated ops (CUDA) | Explicit fallback keys / remaining host ops |
|---|---|---|
| `GpuTransformer` (Llama standard) | embedding, RMSNorm, Q4_K/Q6_K prefill MMA+conversion, prefill attention, QKV+RoPE, KV append+decode attention, gate/up/SiLU, residual GEMV, logits | Unsupported shape/format uses explicit `fallbackReason` → inherited per-op `Transformer` (CPU/CUDA per-op). No silent cross-architecture fallback. |
| `HybridTransformer` (MIMO/Qwen35) | Q8_0/Q4/Q6 matmuls, delta rule, conv1d, gated RMSNorm, partial RoPE, sigmoid gate, SwiGLU | `cpuFallbackCounts()` keys: `gated_delta_rule`, `conv1d_causal_silu`, `rmsnorm_gated_silu`, `rmsnorm_gated_sigmoid`, `partial_rope_half`, `attention_sigmoid_mul`, `dense_mlp_swiglu`. Remaining host orchestration: g/beta prep, head expansion/reorder, q/k RMSNorm loops, attention layout copies, residual adds. CUDA MiMo oracle confirmed tracked fallback map empty. |
| `Qwen4Transformer` | delta rule, conv1d, gated RMSNorm (sigmoid), rope, gating, shared SwiGLU, attention core, Q4_K/Q6_K expert/dense GEMV | `cpuFallbackCounts()` same keys; CUDA run confirmed `fallbacks={}`. Host: PLE embedding/conv loops, hyper-connection mixing/gating, expert gate combine, output normalization helper loops. |
| `DeepSeekTransformer` | quantized/dense linear projections, routed MoE via backend, `mla_decode` CUDA | `cpuFallbackCounts()` key `mla_decode`; CUDA synthetic test has zero. Host: RoPE, latent split/cache copy, MoE routing, output head helpers. |
| `Transformer` (CPU/per-op) | CPU backend primitives | Expected portable CPU path; architecture math/primitives live in `HybridOps`, `GatedDeltaNet`, `MlaAttention`, `MoeBlock`. |

---

## 7. Test Coverage and Blocked/Not-Tested Matrix

| Test / area | Status |
|---|---|
| Full Java 25 Maven test suite | **PASS** — 431 total, 379 passed, 0 failures, 0 errors, 52 gated skips (final run; see `ENR_FINAL_BENCHMARK_REPORT.md`) |
| Llama gated GPU tests (`GpuTransformerCorrectnessTest`, `GpuPrefillAndLifecycleTest`, `GpuUnloadDuringInferenceTest`, `PrefillKernelsTest`, `RealQuantizedCudaTest`, `QuantizedCudaKernelTest`, `LlamaQualityRegressionTest`, `PrefillPerformanceTest`, `DecodeBandwidthTest`) | **PASS** — 16/16 on final build |
| Quality regression (`LlamaBpePretokenizerTest`, `LlamaQualityRegressionTest`) | **PASS** (`COBALT-2749`) |
| MiMo CPU oracle (`MiMoHybridOracleTest`) | **PASS** (10/10 tokens exact) |
| MiMo CUDA path (`MiMoCudaPathTest`, `MiMoCudaOracleTest`) | **PASS** on final build (max logit diff 1.72e-5; 10/10 reference tokens; no tracked CPU fallback) |
| MiMo cancellation/unload via shared runtime | Covered by shared unload/cancellation tests and releaseSession/All; dedicated MiMo cancellation test not separately added |
| DeepSeek synthetic CPU + CUDA MLA (`DeepSeek*Test`, `DeepSeekCudaMlaTest`) | **PASS** (CUDA MLA max diff 1.49e-8) |
| DeepSeek real split-layout model | **BLOCKED** (no local artifact; legacy combined layout explicitly unsupported) |
| DeepSeek real MoE quantized model | **BLOCKED** with real DeepSeek model; synthetic quantized/expert routing tests PASS |
| Qwen4 load/delta/full-forward | **PASS** |
| Qwen4 end-to-end generation CPU + CUDA + runtime | **PASS** — CPU/CUDA generation 5/5 + CUDA 1/1 + runtime 1/1 |
| Qwen4 QSA indexer > top-k 2048 / MTP | **UNSUPPORTED / NOT_TESTED** (explicit exception / optional head not executed) |
| Qwen2/Qwen3 dense real model | **NOT_TESTED** this task |
| 16K/32K Llama context | **TESTED on final build** — 16K 14.839 s TTFT, 32K 54.060 s TTFT, no OOM after KV-growth fix (see final report) |
| Per-op CUDA profiler | Source instrumentation implemented; exercised by temp profiling harness; a dedicated gated profiler assertion test is recommended future hardening |
| `Qwen4GenerationTest` expected text | Verified `" Paris. The capital"` on both CPU and CUDA after fixes |
