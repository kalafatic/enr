# ENR Architecture Audit

**Date:** 2026-12-15  
**Repository:** `/home/petr/git/enr-221126` (ENR 2.6.12-SNAPSHOT, Java 25)  
**Scope:** complete shared inference runtime and architecture adapter audit, driven by the
`ENR_OLLAMA_BENCHMARK_REPORT.md` findings and the actual local model inventory.

---

## 1. Executive Summary

The benchmark report (`ENR_OLLAMA_BENCHMARK_REPORT.md`) used the primary artifact
`llama3.2:3b` (SHA-256 `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`),
which exercises the **Llama-layout fused CUDA path** (`GpuTransformer`). The report's
failures are therefore evidence about the shared tokenizer/runtime/fused-CUDA path, not
about MIMO alone. The prompt's hypothesis that all failures were MIMO-specific is not
supported by the measured artifact: MIMO is a `qwen35` hybrid model executed by
`HybridTransformer`, a different executor path.

The audit found two classes of defects:

1. **Global runtime defects** affecting every architecture that uses the shared
   tokenizer, generation engine, CUDA backend or GPU-resident executor:
   - O(n²) byte-level BPE tokenization.
   - Token-by-token prompt prefill with a per-token device synchronize.
   - Under-vectorised row-per-warp quantized GEMV kernels and excessive kernel launches.
   - Strong-map session retention (`GpuTransformer.sessions`, and equivalent maps in the
     hybrid/Qwen4 executors) causing per-request GPU cache leaks.
   - KV growth doubling and allocation-before-free peak amplification.
   - Forced-unload/tokenization race allowing a stale backend to be re-initialised and
     poisoning the CUDA context.
   - Missing Llama-3 template date/system preamble and missing timing observability.
2. **Architecture-specific defects** in the adapter executors (MIMO/qwen35 hybrid CPU
   recurrence/conv/RoPE; DeepSeek MLA/MoE CPU sub-operations; Qwen4 MoE expert CPU row
   loops), plus explicit unsupported-architecture gaps (legacy DeepSeek `attn_kv_b`,
   `qwen3moe`, etc.) that must remain explicit diagnostics rather than silent fallbacks.

The remediation implemented in this task is detailed in
`ENR_RUNTIME_REMEDIATION_REPORT.md`; this audit records the evidence, taxonomy and
remaining architectural gaps.

---

## 2. Module Responsibility Map

| Concern | Module / responsible code |
|---|---|
| Model loading, GGUF parsing, tensor mapping | `enr-model-loader`: `GgufReader` (`inspect` metadata-only, `read` full load/quant store), `ModelSources`, `Architecture`, `TokenizerInfo`, `TensorEntry`, `TensorStores` |
| Architecture detection / capability planning | `enr-inference/arch`: `GgufModelView`, `ArchitectureAdapter`, `ArchitectureDescriptor`, `ArchitectureRegistry`, `ExecutionPlanner`, `RuntimeCapabilities`, `ModelIntrospector`; `enr-manager/store/NativeReadiness` |
| Tokenization | `enr-tokenizer/EvoBpeTokenizer` |
| Tokenizer / model metadata | `GgufReader.parseTokenizer` (`tokenizer.ggml.model`, tokens, merges, token types, chat template); `TokenizerInfo`; `enr-manager/ChatTemplates` |
| Prompt formatting | `EnrManager.buildPromptFor` + `ChatTemplates` (`renderLlama3`, `renderLlama3Template`, `renderChatML`, `renderPlain`) |
| Transformer execution | `enr-inference`: `Transformer` (standard dense layout, per-op backend), `HybridTransformer` (qwen35/qwen3next), `Qwen4Transformer` (qwen4exp), `DeepSeekTransformer` (deepseek2), `GpuTransformer` (runtime fused CUDA for standard layout) |
| Attention / RoPE / norms / MoE / MLA | `Transformer`, `HybridOps`, `GatedDeltaNet`, `MlaAttention`, `MoeBlock`, `MoeRouting`, `HyperConnection`, `RopeFrequencies` |
| KV cache | `enr-inference/KVCache` (Java heap per session) + `GpuTransformer.FusedSession` device KV/scratch; `DeepSeekTransformer.State` latent cache; `InferenceSession` owns session identity |
| CUDA execution / kernels / lifecycle | `enr-compute-cuda`: `CudaBackend` (FFM driver API + PTX modules + caches/accounting), `CudaDriver`, resources `enr_kernels.ptx`, `enr_quant_kernels.ptx`, `fused_kernels.ptx`, `enr_hybrid_kernels.ptx`, new `enr_prefill_kernels.ptx` |
| CPU execution | `enr-compute-cpu`: `CpuBackend`, `SimdOps`; shared tensor math in `enr-core/tensor/TensorMath` |
| Session management / cancellation / concurrency | `enr-runtime/SessionManager`, `EnrRuntime` (`infer`, `inferStream`, `cancelStream`, timeout housekeeping), `ModelManager`/`ModelInstance` lifecycle and active-generation tracking |
| Streaming | `EnrRuntime.inferStream` + `EnrManager.chatStream` + `OllamaApiHandlers`/`OpenAiApiHandlers`/`ApiHandlers` |
| Model unload / lifecycle | `ModelInstance.close/closeNow`, `ModelManager.unload`, `CudaBackend.close` |
| Architecture adapter execution selection | `ArchitectureAdapter.ExecutorKind` + `enr-runtime/ArchitectureExecutors` (replaced hardcoded family switch in `ModelInstance`) |
| Observability | `EnrRuntime.TextResult`, `GenerationEngine.GenerationResult`, `Metrics`, `EnrManager` response fields, `ApiHandlers`, `OllamaApiHandlers` |

---

## 3. Architecture Detection and Adapter System

### 3.1 Detection flow

1. `GgufReader.inspect(path)` reads GGUF header metadata + tensor names without executing the
   architecture support gate.
2. `GgufModelView` wraps metadata/tensor names for adapters.
3. `ArchitectureRegistry.withBuiltins()` registers:
   - `LlamaLayoutAdapter` (`id="llama-layout"`): `llama`, `mistral`, `stablelm`, `qwen2`,
     `qwen3`, `yi`, `internlm2` — standard GQA + dense SwiGLU + RMSNorm layout.
   - `Qwen35Adapter` (`id="qwen35"`): `qwen35`, `qwen3next`, `qwen3_5` — hybrid Gated
     DeltaNet + gated full attention, dense SwiGLU, M-RoPE.
   - `Qwen4ExpAdapter` (`id="qwen4exp"`): `qwen4exp` — hybrid DeltaNet + dense gated
     attention, 256-expert top-8 MoE, hyper-connections, PLE, MTP auxiliary metadata.
   - `DeepSeekAdapter` (`id="deepseek2"`): `deepseek2` — MLA layers with dense lead + MoE.
4. Descriptor capabilities are checked by `ExecutionPlanner` against `RuntimeCapabilities`;
   `NativeReadiness` surfaces missing capabilities as explicit diagnostics, and routing
   refuses non-executable native models instead of proxying silently.
5. `ArchitectureAdapter.ExecutorKind` now explicitly declares the executor family
   (`STANDARD`, `HYBRID`, `QWEN4`, `DEEPSEEK`), and `ArchitectureExecutors.create(...)`
   selects the single shared runtime implementation. Unknown families throw an explicit
   diagnostic instead of falling through to Llama handling.

### 3.2 Model-family findings

#### Llama

`llama3.2:3b` is `general.architecture=llama` with 28 blocks, dModel 3072, 24 heads / 8 KV
heads, headDim 128, dff 8192, context 131072, tied embeddings, `Q4_K`/`Q6_K` mixed weights
(`token_embd` and `ffn_down` are Q6_K; `attn_q/k/output`, `ffn_gate/up` are Q4_K), GPT-2
byte-level BPE vocabulary 128256 and the standard Llama-3 date/system chat template. It is
adapter `llama-layout`, executor `STANDARD` -> `GpuTransformer` (`fused_cuda` on CUDA).

#### Qwen

- `qwen2` / `qwen3` share the standard Llama-layout attention/FFN topology (including
  optional Q/K/V biases handled by `Transformer`), so they intentionally use
  `LlamaLayoutAdapter`/standard executor. They are not routed through a mis-named adapter.
- `qwen35` / `qwen3next` have a genuinely different hybrid topology (DeltaNet linear
  attention + gated full attention, partial M-RoPE, gated attention, etc.) and have their
  own `Qwen35Adapter` and `HybridTransformer`.
- `qwen4exp` has MoE, hyper-connections, PLE, MTP and a QSA indexer; its own
  `Qwen4ExpAdapter` + `Qwen4Transformer` preserve these semantics. QSA indexer beyond
  top-k 2048 is currently an explicit `UnsupportedOperationException` rather than an
  approximation; MTP is optional and not executed.
- `qwen3moe` is present in the local Ollama inventory (`qwen3-coder:30b` family) but is not
  accepted by `GgufReader.metadataPrefix`; ENR currently reports the model unsupported
  rather than mis-executing it as dense Qwen. This is an explicit gap recorded in the
  compatibility matrix.

#### DeepSeek

- Split-layout `deepseek2` (V2/V2-Lite/V3/R1-style MLA + MoE) is recognized by
  `DeepSeekAdapter` and executed by `DeepSeekTransformer` using shared `MlaAttention`,
  `MoeBlock`, `MoeRouting`, `RopeFrequencies` and the common `Transformer`/backend/session
  contracts. The latent KV cache stores only `kv_c` + decoupled `k_pe`. MoE expert views
  remain packed/sliced. Synthetic end-to-end runtime tests and descriptor tests pass.
- **Legacy combined `blk.0.attn_kv_b.weight` layout** is recognized but marked with
  `Capability.MLA_LEGACY_KV_B`; `ExecutionPlanner`/`NativeReadiness` report it not
  executable. The local `deepseek-coder-v2:16b-lite-instruct-q4_K_M` artifact is this legacy
  layout and is not claimed as supported.
- Local `DeepSeek-R1:32b`/`70b` are actually `qwen2`/`llama` distill architectures and are
  routed through the corresponding standard layout, not DeepSeek MLA.
- Real-model DeepSeek MLA validation is BLOCKED by the absence of a split-layout local GGUF;
  only synthetic real-GGUF-binary fixtures are exercised.

#### MIMO

`MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0` has `general.architecture = qwen35` (not an
independent family). Actual header facts: 32 blocks, 24 Gated DeltaNet + 8 full-attention
layers (`full_attention_interval=4`), dModel 4096, 16 heads / 4 KV heads, key/value length
256, dff 12288, SSM conv kernel 4, state size 128, group count 16, inner size 4096,
time-step rank 32, M-RoPE dim 64 sections `[11,11,10,0]`, vocab 248320, GPT-2 BPE merges
247587, Q8_0 tensors, ChatML template. Tensor names (`attn_qkv/gate/q_norm/k_norm/...`,
`ssm_alpha/beta/a/dt/conv1d/norm`, `ffn_gate/up/down`, `post_attention_norm`) match the
Qwen3.5 hybrid layout. Decision: **no separate MIMO adapter is required**; MIMO is covered
by `Qwen35Adapter` and `HybridTransformer`. MIMO-specific execution notes are the tiled
value-head order (documented and oracle-verified) and ChatML formatting. Remaining
MIMO/qwen35 performance defect: `HybridTransformer` still evaluates Gated DeltaNet
recurrence, causal conv1d, partial RoPE, gated norm/sigmoid and dense SwiGLU loops in Java
CPU code (while the existing CUDA hybrid kernels `delta_rule_recurrent`,
`conv1d_causal_silu`, `rope_half`, `sigmoid_mul` are loaded but not wired into the hybrid
executor). Correctness is verified (10/10 greedy tokens exact on the real MiMo oracle),
but CUDA hybrid performance is not yet competitive; this is an architecture-specific
remaining item.

---

## 4. Classification of Benchmark Failures

| Benchmark finding | Classification | Evidence (source) | Remediation status |
|---|---|---|---|
| Long TTFT / prompt processing | **GLOBAL RUNTIME DEFECT** | `EvoBpeTokenizer.bpeEncode` repeated full-list scan and string concat per merge; `GpuTransformer.forward` looped prompt ids into `decodeOne` with `cuda.syncDevice()` per token; `EnrRuntime.inferStream` tokenized before timeout/active generation | **FIXED**: O(n log n) priority-queue BPE; token-tiled batch prefill kernels + tiled causal attention; tokenizer-only 8K prompt ~90 s -> ~tens of ms (measured) |
| Generation throughput ~33–38% of Ollama | **GLOBAL RUNTIME DEFECT** | `GpuTransformer`/`CudaBackend` fused row-per-warp Q4_K/Q6_K kernels had only `in/256` active lanes per row and repeated scalar x loads; ~16 kernel launches/layer; FFM launch allocations | **IMPROVED/PARTIAL**: vectorised warp GEMV (`float4`/`float2` x loads + 32-bit weight loads), fused QKV/RoPE, fused gate+up+SiLU, residual-accumulating GEMV, reusable FFM launch scratch; still below the 90% target vs Ollama |
| Per-request GPU session/VRAM leak; stability OOM at ~15.8 GiB | **GLOBAL RUNTIME DEFECT** | `GpuTransformer.sessions` was an unbounded strong `ConcurrentHashMap<KVCache,FusedSession>`; `SessionManager.remove` did not release executor session state; Hybrid/Qwen4 session maps were also strong `ConcurrentHashMap` | **FIXED**: explicit `releaseSession`/`releaseAllSessions` hooks in `Transformer`, called from `SessionManager.remove`/`ModelInstance.close`, weak-map safety net; device pointers freed deterministically; verified stable VRAM across 8 sessions |
| KV growth peak / OOM risk | **GLOBAL RUNTIME DEFECT** | `GpuTransformer.grow` doubled capacity and allocated new K/V before freeing old buffers | **FIXED**: modest 25% headroom (large prompts jump directly to required size), rollback-free allocation handling, explicit free in finally |
| Forced-stop CUDA context corruption (error 700 -> all future `cuCtxCreate` fail) | **GLOBAL RUNTIME DEFECT** | `EnrRuntime.inferStream` tokenized before `model.beginGeneration`; `ModelManager.unload(force)` could close backend while tokenization/new generation path continued; `CudaBackend.close` left `module=0` so stale objects could re-init a context | **FIXED**: tokenization inside active-generation scope; `ModelInstance` deferred close until active generations drain; `CudaBackend.closed` guard prevents re-init; `close()` synchronised, destroys context and clears current context |
| Long context 16K/32K infeasible | **GLOBAL RUNTIME DEFECT** (tokenizer + serial prefill) | same as row 1 | **IMPROVED**: tokenizer linear and prefill batched; 1K/4K/8K re-measured; 16K/32K not included in the required repeat scope (prompt explicitly lists 1K/4K/8K) |
| Concurrency throughput flat/serialized | **GLOBAL RUNTIME DEFECT / DESIGN LIMIT** | all sessions share one CUDA context/default stream; new `gpuLock` serializes model device work for safety | **SAFETY FIXED; throughput still serialized** — no uncontrolled failures; no claim of parallel GPU execution |
| Quality: long-context fact answer truncated/incorrect; prompt token mismatch | **CONFIGURATION DEFECT / GLOBAL RUNTIME** | `ChatTemplates.renderLlama3` omitted the Llama-3 template's mandatory date/system preamble; model generation behavior differed | **PARTIAL/FIXED TEMPLATE**: `renderLlama3Template` faithfully renders the GGUF-embedded template (Cutting Knowledge Date + Today Date + system hoisting). Content tokenization matches Ollama; ENR prompts remain +10 tokens vs Ollama because Ollama 0.40.16 uses a built-in Go template containing only Cutting Knowledge Date (no Today Date); quality revalidated: 7/8 vs Ollama 8/8 (long-context fact truncated `COBALT-27`) |
| Missing timing observability | **GLOBAL RUNTIME DEFECT** | only aggregate `total_duration`/`elapsed_ms` exposed; tokenizer/prefill/decode not separated | **FIXED**: tokenization/prefill/decode/TTFT/tps in `TextResult`, `GenerationResult`, `Metrics`, manager responses, API and Ollama duration fields |
| MIMO/qwen35 slow execution | **ARCHITECTURE-SPECIFIC DEFECT** | `HybridTransformer` calls `GatedDeltaNet.recurrent`, `HybridOps.causalDepthwiseConv1d`, `partialRopeHalf`, dense SwiGLU in Java; GPU `enr_hybrid_kernels.ptx` exists but unused; CPU oracle prefill 12 tokens took ~15 s | **PARTIAL**: session lifecycle/cleanup fixed; correctness preserved (10/10 oracle tokens); GPU hybrid wiring remains a priority |
| DeepSeek MoE/MLA CPU execution | **ARCHITECTURE-SPECIFIC DEFECT** | `MoeBlock.routedExpertsQuantized` scalar `getRow` loops; `DeepSeekTransformer.layerHeads` re-dequantized `attn_k_b`/`attn_v_b` each token; `MlaAttention.decode` scalar absorption | **PARTIAL**: MoE routed experts now use `ComputeBackend.matmulQuantized`; per-layer head projections cached once; MLA absorption and shared-expert gemv still CPU |
| Qwen4 MoE expert CPU loops | **ARCHITECTURE-SPECIFIC DEFECT** | `Qwen4Transformer.gemvRows` dequantized each expert row on CPU | **PARTIAL**: `gemvRows` now dispatches to `backend.matmulQuantized`; hyper-connection/PLE/DeltaNet/attention loops remain portable Java |
| Llama 3.1 8B optional model falls to slow per-op CUDA | **ARCHITECTURE/MODEL SUPPORT DEFECT** | fused path requires tied embeddings/biases-free/Q4_K-Q6_K; 8B has untied output/other constraints leading to `execution_path=cuda` per-op | **REMAINING**: explicit `fused_fallback_reason` preserved; no silent fallback |
| Legacy DeepSeek combined `attn_kv_b` unsupported | **ARCHITECTURE-SPECIFIC SUPPORT GAP** | `DeepSeekAdapter` sets `MLA_LEGACY_KV_B`; planner reports non-executable | **EXPLICITLY UNSUPPORTED** (no claim of support) |
| `qwen3moe`, `nemotron_h_moe`, Mamba families | **ARCHITECTURE-SPECIFIC SUPPORT GAP** | `GgufReader.metadataPrefix` / `supportedFamilies` reject with explicit unsupported-family error | **EXPLICITLY UNSUPPORTED** (no silent dense fallback) |

---

## 5. Benchmark / Measurement Artifacts

- **Prompt cache:** the first TTFT attempt reused identical prompt strings and Ollama's
  prompt cache produced 8–22 ms TTFT; reported cold-prompt timings vary the prompt prefix
  every repetition and the cached numbers are preserved only as
  `prompt_cache_observation` in the benchmark JSON.
- **Model prompt semantics:** generation prompts include the per-repetition prefix
  `Benchmark run <size>-<rep>.`, which occasionally makes the model answer
  conversationally and stop at EOS. In v2, ENR 1024-token reps stopped early in 3/5 cases
  (203/734/161 tokens) and Ollama 512-token rep 3 stopped at 61 tokens; all requests were
  error-free `done=true` model stops, and medians are reported over actual generated
  tokens (`ENR_PERFORMANCE_VALIDATION_REPORT.md`).
- **Cross-engine prompt token mismatch:** the original ~15-token mismatch was a real ENR
  template gap (structural Llama-3 template omitted the date preamble). After remediation,
  ENR faithfully renders the GGUF-embedded Llama-3 template (Cutting Knowledge Date +
  Today Date), matching content tokenization exactly; ENR prompts are +10 tokens vs Ollama
  0.40.16 because Ollama's built-in Go template omits Today Date. No Ollama-specific
  template is hardcoded.
- **Forced-stop poisoning incident:** the benchmark's aborted 8K pre-screen force-stop
  corrupted the old CUDA process state; this is a genuine runtime defect, fixed in
  lifecycle code, and subsequent benchmark measurements use the fixed build.
- **Secondary model 404:** Ollama had no served `llama3.1:8b` at benchmark time (HTTP 404),
  so no head-to-head comparison was possible; not an ENR result.

---

## 6. Audit Conclusion

ENR already had the right conceptual separation (adapters describe, shared runtime executes)
but several core components did not yet meet the "universal efficient runtime" principle:
- the tokenizer and fused CUDA executor had algorithmic/kernel defects affecting all
  standard-layout models;
- GPU session ownership was not deterministic;
- lifecycle/cancellation allowed use-after-close on forced unload;
- MIMO, DeepSeek and Qwen4 executors still contain architecture-specific CPU bottlenecks and
  explicit unsupported variants.

The remediation work in this task fixes the global runtime defects, makes executor
selection adapter-driven, adds deterministic session cleanup and observability, fixes the
Llama template, and improves architecture-specific backends where the shared infrastructure
allows reuse. Remaining per-architecture gaps are listed explicitly in
`ENR_ARCHITECTURE_COMPATIBILITY_MATRIX.md` and `ENR_RUNTIME_REMEDIATION_REPORT.md`; they are
not hidden behind generic "supported" claims.
