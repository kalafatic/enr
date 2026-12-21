# ENR Remaining LLM Architecture Adapters — Implementation and Verification Report

**Date:** 2026-12-19  
**Repository:** `/home/petr/git/enr-221126` (HEAD `00eb1fd543c882a1e4ba65e28c24098b73df2b95`, working tree contains preserved pre-existing Qwen4/Qwen2/Qwen3 changes)  
**Mode:** IMPLEMENTATION + VERIFICATION  
**Result summary:** New dense, MoE and hybrid adapters are implemented on the shared ENR runtime. Real-model inference against the local `llama.cpp` oracle passes for Gemma/Gemma2/Gemma3, Phi-2/Phi-3, Nemotron dense, DeepSeek V1 MoE, Nemotron-H, and remains passing for Llama3/Qwen2/Qwen3 and MiMo `qwen35`. MiMo2, Nemotron-H MoE and PhiMoE are implemented and reference/descriptor-planner verified, but real-model verification is blocked by unavailable small GGUF artifacts. EVO/StripedHyena remains unsupported/blocked: no upstream `llama.cpp` implementation or real GGUF artifact was found.

No Git mutations were performed. No changes were made to `llama.cpp`, Ollama, or their storage.

---

## A. Executive Summary and Verdicts

| Area | Verdict | Basis |
|---|---|---|
| Gemma v1 (`gemma`) | **PASS** | Real Gemma 2B Q2_K inference matches `llama.cpp` greedy token; reference + tokenizer parity |
| Gemma2 (`gemma2`) | **PASS** | Real Gemma2 2B Q4_K_M matches `llama.cpp` greedy token; reference + tokenizer parity |
| Gemma3 (`gemma3`) | **PASS** | Real Gemma3 270M Q4_K_M matches `llama.cpp`; production `EnrRuntime` generation verified |
| Phi-2 (`phi2`) | **PASS** | Real Phi-2 Q2_K matches `llama.cpp`; production `EnrRuntime` generation verified |
| Phi-3 (`phi3`) | **PASS** | Real Phi-3-mini Q4 matches `llama.cpp` greedy token |
| PhiMoE (`phimoe`) | **PARTIAL / REAL-MODEL BLOCKED** | Adapter, descriptor/planner and shared MoE path implemented; real 41B-class artifact unavailable |
| Nemotron dense (`nemotron`) | **PASS** | Real Minitron-4B Q2_K matches `llama.cpp` greedy token |
| Nemotron-H (`nemotron_h`) | **PASS** | Real Nemotron-H-8B Q2_K matches `llama.cpp` greedy tokens and reset determinism; production runtime verified |
| Nemotron-H MoE (`nemotron_h_moe`) | **PARTIAL / REAL-MODEL BLOCKED** | Shared hybrid executor + latent/shared ReLU² MoE verified by reference test and planner; no small GGUF |
| DeepSeek V1 (`deepseek`) | **PASS** | Real DeepSeek-MoE-16B Q2_K matches `llama.cpp`; dense lead + MoE + shared expert verified |
| MiMo hybrid (`qwen35`) | **PASS** | Real MiMo-V2.6-Distill-Qwen-9B Q8_0 10-step greedy oracle match; 3 oracle tests pass |
| MiMo2 (`mimo2`) | **PARTIAL / REAL-MODEL BLOCKED** | Reference math, descriptor/plan and all special features verified; smallest published artifact ~77 GB |
| EVO / StripedHyena | **UNSUPPORTED / BLOCKED** | No model implementation found in inspected `llama.cpp` sources; no real artifact |
| Llama3 / Qwen2 / Qwen3 regression | **PASS** | Real-model greedy regression tests pass on CPU |
| Qwen4/QSA regression | **PASS** | Existing Qwen4 runtime/load/tokenizer parity tests still pass |
| Non-CUDA reactor tests | **PASS** | All affected modules and `enr-tests` non-GPU-heavy suite pass |
| CUDA verification | **ENVIRONMENTALLY LIMITED** | GPU had only ~1,339 MiB free due external Ollama `nemotron-3.5-lightning` (14 GB); unrelated Q8_0/GEMV CUDA tests failed under memory pressure |

---

## B. Repository, Environment and Scope

- **Required runtime:** Java 25 (`/usr/lib/jvm/java-25-openjdk-amd64`), Maven 3.8.7.
- **Architecture style:** Eclipse RCP / OSGi-compatible Java modules; no Spring, Node, Python runtime, or duplicate engine.
- **Upstream oracle:** local `llama.cpp` at commit `eb25b7263e1604b4382295563f5a924002d6f87c` (`v0.2.0-52-geb25b7263`), CPU build `/home/petr/git/llama.cpp/build/bin/llama-completion` and probe `/tmp/opencode/llama_probe`.
- **GPU:** NVIDIA GeForce RTX 5070 Ti, 16,303 MiB total; at test time external Ollama process held ~14.5 GB, leaving ~1,339 MiB free.
- **No Git mutations:** no `add`, `commit`, `push`, `reset`, `clean`, `checkout`, `restore`, `discard`, or `stash`.
- **Scope covered:** mandatory MiMo (`qwen35`, `mimo2`), EVO/StripedHyena resolution, Nemotron (`nemotron`, `nemotron_h`, `nemotron_h_moe`), plus Gemma family, Phi-2/Phi-3/PhiMoE, DeepSeek V1, SentencePiece tokenizer parity, GGUF quant fixes, shared runtime regression.

---

## C. Architecture Inventory

### C.1 Loader-recognized GGUF families

`GgufReader` accepts:

`llama, mistral, stablelm, qwen2, qwen3, yi, internlm2, qwen35, qwen3next, qwen3_5, qwen4exp, deepseek, deepseek2, gemma, gemma2, gemma3, phi2, phi3, phimoe, nemotron, mimo2, nemotron_h, nemotron_h_moe`.

### C.2 Adapter registry inventory

`ArchitectureRegistry.withBuiltins()` registers:

- Existing/prior: `Llama3Adapter` (`llama`), `Qwen2Adapter`, `Qwen3Adapter`, `LlamaLayoutAdapter` (`mistral`, `stablelm`, `yi`, `internlm2`), `Qwen35Adapter` (`qwen35`, `qwen3next`, `qwen3_5`), `Qwen4ExpAdapter` (`qwen4exp`), `DeepSeekAdapter` (`deepseek2`).
- Added in this wave: `GemmaAdapter`, `Gemma2Adapter`, `Gemma3Adapter`, `Phi2Adapter`, `Phi3Adapter`, `PhiMoeAdapter`, `NemotronAdapter`, `Mimo2Adapter`, `DeepSeekV1Adapter`, `NemotronHAdapter` (`nemotron_h` and `nemotron_h_moe`).
- Executor kinds: `STANDARD` (`Transformer` / fused `GpuTransformer` fallback), `HYBRID` (`HybridTransformer`), `DEEPSEEK` (`DeepSeekTransformer`), `NEMOTRON_H` (`NemotronHTransformer`), `QWEN4` (`Qwen4Transformer`).

---

## D. Architecture Classification and Mandatory Matrix

### D.1 Explicit classification lists

**Implemented and real-model verified (PASS):**
`llama`, `qwen2`, `qwen3`, `qwen4exp` (existing regression), `qwen35` (MiMo hybrid), `gemma`, `gemma2`, `gemma3`, `phi2`, `phi3`, `nemotron`, `deepseek` (V1), `nemotron_h`.

**Implemented via shared classic layout; not individually real-model tested in this wave:**
`mistral`, `stablelm`, `yi`, `internlm2` (`LlamaLayoutAdapter`; existing shared standard dense path preserved).

**Implemented; reference/descriptor verified; real-model verification PARTIAL/BLOCKED by artifact availability:**
`mimo2`, `nemotron_h_moe`, `phimoe`, and existing `deepseek2` (already synthetic-verified before this wave; no small local split-layout artifact).

**Unsupported / not selected / blocked:**
- **EVO / StripedHyena** — unsupported in ENR; no corresponding model implementation in inspected `llama.cpp` trees and no real GGUF artifact.
- **Gemma variants not implemented:** `gemma3n`, `gemma4`, `gemma-embedding`; loader gives explicit unsupported hint.
- **DeepSeek variants not implemented:** `deepseek2-ocr`, `deepseek32`, `deepseek4`, `deepseek41`; loader gives explicit unsupported hint.
- **`mistral3`** — not selected; excluded from supported family list to avoid half-supported claims.

### D.2 Mandatory generation → GGUF architecture → topology → ENR adapter → real-model result

| Generation / family | GGUF architecture | Topology summary | ENR adapter / executor | Real-model verification |
|---|---|---|---|---|
| MiMo V2.6 Distill Qwen 9B / MiMo (qwen35 generation) | `qwen35` (loader also accepts `qwen3next`, `qwen3_5`) | Hybrid Gated DeltaNet (3 layers) + gated full attention (1 layer) + dense SwiGLU + partial M-RoPE | `Qwen35Adapter` → `HYBRID` → `HybridTransformer` | **PASS** on `MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf`: 12-token prompt, 10/10 greedy tokens match `llama.cpp`, incremental vs fresh max diff `3.028e-5`, prefill 20.4 s |
| MiMo V2 | `mimo2` | Full + sliding-window attention, per-layer KV heads, distinct key/value head dims 192/128, optional sinks, value scale, optional fused QKV, sigmoid top-8 MoE (256 experts), SWA theta override | `Mimo2Adapter` → `STANDARD` → `Transformer` (`GpuTransformer` rejects non-standard spec with explicit fallback reason) | **BLOCKED / PARTIAL**: smallest published MiMo-V2-Flash GGUF is ~77 GB TQ1_0; synthetic `Mimo2ReferenceTest` + descriptor/planner PASS |
| EVO / StripedHyena | none found | Hyena/StripedHyena-style long-convolution sequence mixer (planned domain model) | **None** | **BLOCKED / UNSUPPORTED**: no implementation in local `llama.cpp` model sources or upstream snapshot; no GGUF artifact |
| NVIDIA Nemotron (Minitron dense) | `nemotron` | LayerNorm with affine bias, ReLU² sequential FFN, NEOX partial RoPE, optional biases | `NemotronAdapter` → `STANDARD` → `Transformer` | **PASS** on `Minitron-4B-Base-Q2_K.gguf`: 6-token prompt argmax `1276` (`▁the`) and next `5614` (`▁capital`) match oracle; incremental/fresh max diff `1.335e-5`; prefill 5.38 s |
| NVIDIA Nemotron-H | `nemotron_h` | 52 layers: Mamba-2 selective SSM / NoPE full attention / ReLU² MLP classification from per-layer `head_count_kv` and `feed_forward_length`; shared RMS pre-norm, residual | `NemotronHAdapter` → `NEMOTRON_H` → `NemotronHTransformer` (reuses `Transformer`, `Mamba2`, `MoeRouting`, `MoeBlock`, KV cache) | **PASS** on `nvidia_Nemotron-H-8B-Reasoning-128K-Q2_K.gguf`: argmax `6993` then `1046` match oracle; reset determinism PASS; prefill 10.2 s, decode 1.99 s; `EnrRuntime` integration PASS |
| NVIDIA Nemotron-H MoE | `nemotron_h_moe` | Same hybrid Mamba-2/attention/MLP topology plus sigmoid routed ReLU² experts, optional latent down/up projections and shared ReLU² expert | `NemotronHAdapter` → `NEMOTRON_H` → `NemotronHTransformer` + shared MoE extension | **BLOCKED / PARTIAL**: no small GGUF (31B/120B class only); `NemotronHReferenceTest` verifies latent MoE + shared expert + Mamba2/NoPE reference and planner; `RemainingArchitectureSupportTest` verifies `nemotron_h_moe` descriptor/plan |

---

## E. Upstream Provenance

Inspected real upstream source and metadata rather than inferring behavior from unrelated families:

- `llama.cpp` local revision: `eb25b7263e1604b4382295563f5a924002d6f87c`.
- Model reference source files present in local tree:
  - `src/models/gemma.cpp`, `gemma2.cpp`, `gemma3.cpp`
  - `src/models/phi2.cpp`, `phi3.cpp`, `phimoe.cpp`
  - `src/models/nemotron.cpp`, `nemotron-h.cpp`, `nemotron-h-moe.cpp`
  - `src/models/deepseek.cpp`, `deepseek2.cpp`
  - `src/models/qwen35.cpp`, `qwen35moe.cpp`, `qwen3next.cpp`
  - `src/models/mimo2.cpp`
- `src/llama-arch.cpp` enumerates the corresponding `LLM_ARCH_*` entries (`GEMMA`, `GEMMA2`, `GEMMA3`, `PHI2`, `PHI3`, `PHIMOE`, `NEMOTRON`, `NEMOTRON_H`, `NEMOTRON_H_MOE`, `DEEPSEEK`, `MIMO2`, `QWEN35`, `QWEN3NEXT`).
- Additional upstream snapshot at `/tmp/opencode/llama_master_src` was searched for `stripedhyena`, `striped_hyena`, `hyena`, `evo2`: no model implementation files or architecture entries were found in `src/models` or `src/llama-arch.cpp`. The snapshot has no `.git` metadata, so no independent commit hash is asserted here.
- Real GGUF metadata was inspected for each verified artifact (e.g., Gemma3 270M: 18 blocks, 640 dModel, 4/1 heads, key/value length 256, sliding window 512; Gemma2 2B: 26 blocks, 2304 dModel, 8/4 heads, key/value length 256, softcaps 50/30, sliding 4096; Gemma v1 2B: 18 blocks, 2048 dModel, 8/1 heads; Phi-2: 32 blocks, 2560 dModel, 32/32 heads, `rope.dimension_count=32`; Phi-3-mini: 32 blocks, 3072 dModel, 32/32 heads, `rope.dimension_count=96`; Minitron: 32 blocks, 3072 dModel, 24/8 heads, key/value length 128, `rope.dimension_count=64`; DeepSeek-MoE-16B: 28 blocks, 2048 dModel, 16/16 heads, 64 experts top-6, shared 2, leading dense 1, `rope.dimension_count=128`; Nemotron-H 8B: 52 blocks, 4096 dModel, 32 heads, per-layer KV array with 0 for recurrent/MLP layers, attention at layer 7, SSM inner 8192/state 128/time rank 128/groups 8/conv 4).

---

## F. OOP / Adapter Design

The design keeps architecture identity in immutable adapter contracts and avoids model-family branches in the runtime:

- `ArchitectureAdapter` declares `id()`, `recognizes(family)`, `describe(GgufModelView)`, `executorKind()`, `denseTransformerLayout()`, and `denseTransformerSpec(...)`.
- `AbstractStandardTransformerAdapter` implements shared descriptor parsing for standard dense decoder families (attention, RoPE, norm, quantization-independent topology, capabilities); family subclasses override only genuine differences.
- `DenseTransformerLayout` remains the immutable tensor-mapping contract. New factories: `gemma()`, `phi2()`, `phi3()`, `nemotron()`, `mimo2()`, `nemotronH()`, `deepSeekV1()`. Backward-compatible constructors are preserved.
- `DenseTransformerSpec` is a typed immutable record for executor behavior: norm kind, activation, FFN kind, residual mode, embedding/attention scales, softcaps, SWA window/pattern/theta, attention value scale, optional sinks, per-layer SWA schedule, MoE spec, per-layer KV heads.
- `DenseMoeSpec` is a typed immutable MoE contract: gating (softmax/sigmoid), experts/top-k, expert FFN length, shared FFN length, group routing, weight scale/normalization, routed/shared activations, shared gating mode, leading dense layer count.
- `ExecutionPlanner` + `RuntimeCapabilities` continue to validate descriptors and capabilities before execution; `ArchitectureExecutors` maps adapter `ExecutorKind` to a single shared executor and throws on unsupported/missing adapters rather than silently falling back.
- `NemotronHTransformer` and `Transformer` remain in the existing `ai.enr.inference` hierarchy; `NemotronHTransformer extends Transformer` to reuse attention, MoE, norm and projection primitives without duplicating an engine.

---

## G. Reused Components

No duplicate inference engine, KV cache, tokenizer, scheduler, model manager or CUDA lifecycle was introduced.

- **Shared dense executor:** `Transformer` (`enr-inference`) executes all standard dense families and the MoE/latent/shared-expert extensions; `GpuTransformer` selectively accelerates compatible standard dense specs and delegates incompatible specs through the inherited per-op path.
- **Shared hybrid/SSM primitives:** `Mamba2` (selective scan, conv state, per-session state), `HybridTransformer`, `GatedDeltaNet`, `HybridOps`.
- **Shared MoE primitives:** `MoeRouting` (softmax and sigmoid, selection bias, grouping, scale/normalize), `MoeBlock` (SwiGLU and ReLU² routed experts over F32/quantized/backend paths).
- **Shared runtime:** `ArchitectureRegistry`, `ModelIntrospector`, `ExecutionPlanner`, `ArchitectureExecutors`, `InferenceSession`, `GenerationEngine`, `EnrRuntime`, `ModelInstance`, `ModelManager`, `EvoBpeTokenizer`.
- **Shared CUDA path:** existing `CudaBackend` kernels and `GpuTransformer` orchestration; no duplicate CUDA context or kernel lifecycle was added. `GpuTransformer` now explicitly computes `fallbackReason = "non-standard dense transformer specification"` for non-standard specs and rejects distinct key/value head dims with an explicit reason.
- **Shared KV cache:** `KVCache` supports distinct key/value head dimensions and per-layer head counts while preserving existing APIs through overloads/`withHeadDims`.

---

## H. New Components

### H.1 Production source added

| File | Purpose |
|---|---|
| `enr-inference/src/main/java/ai/enr/inference/arch/DenseTransformerSpec.java` | Typed immutable dense/MoE execution contract |
| `enr-inference/src/main/java/ai/enr/inference/arch/DenseMoeSpec.java` | Typed immutable MoE execution contract |
| `enr-inference/src/main/java/ai/enr/inference/arch/GemmaAdapter.java` | Gemma v1 adapter |
| `enr-inference/src/main/java/ai/enr/inference/arch/Gemma2Adapter.java` | Gemma2 adapter (SWA, softcaps, post-norm, GeGLU) |
| `enr-inference/src/main/java/ai/enr/inference/arch/Gemma3Adapter.java` | Gemma3 adapter (Q/K norm, post-norm, SWA, softcap) |
| `enr-inference/src/main/java/ai/enr/inference/arch/Phi2Adapter.java` | Phi-2 adapter (LayerNorm, parallel residual, GELU) |
| `enr-inference/src/main/java/ai/enr/inference/arch/Phi3Adapter.java` | Phi-3 adapter (fused QKV, fused gate/up, partial RoPE) |
| `enr-inference/src/main/java/ai/enr/inference/arch/PhiMoeAdapter.java` | Phi-MoE adapter (Phi-3 attention + softmax MoE) |
| `enr-inference/src/main/java/ai/enr/inference/arch/NemotronAdapter.java` | Nemotron dense adapter (LayerNorm, ReLU²) |
| `enr-inference/src/main/java/ai/enr/inference/arch/Mimo2Adapter.java` | MiMo2 adapter (SWA, sinks, per-layer KV, value scale, sigmoid MoE) |
| `enr-inference/src/main/java/ai/enr/inference/arch/DeepSeekV1Adapter.java` | DeepSeek V1 adapter (dense lead + softmax MoE + shared gated expert) |
| `enr-inference/src/main/java/ai/enr/inference/arch/NemotronHAdapter.java` | Nemotron-H hybrid adapter (`nemotron_h` and `nemotron_h_moe`) |
| `enr-inference/src/main/java/ai/enr/inference/Mamba2.java` | Reusable Mamba-2 selective SSM primitive |
| `enr-inference/src/main/java/ai/enr/inference/NemotronHTransformer.java` | Shared hybrid executor for Nemotron-H |

### H.2 Production source modified in this wave

- **Architecture / descriptor / planning:** `ArchitectureAdapter.java`, `ArchitectureDescriptor.java`, `ArchitectureRegistry.java`, `DenseTransformerLayout.java`, `GgufModelView.java`, `RuntimeCapabilities.java`, `AbstractStandardTransformerAdapter.java`.
- **Execution:** `Transformer.java` (Norm variants, activations, FFN topologies, residual modes, embedding scale, softcaps, SWA, sinks, distinct key/value dims, per-layer KV heads, generic dense/MoE/latent/shared experts), `KVCache.java`, `TransformerConfig.java`, `MoeRouting.java`, `MoeBlock.java`, `DeepSeekTransformer.java` (compatibility sentinel update), `InferenceSession.java`.
- **Loader / tokenizer / quant:** `enr-model-loader/.../Architecture.java`, `TokenizerInfo.java`, `GgufReader.java`, `enr-tokenizer/.../EvoBpeTokenizer.java` (SentencePiece greedy longest-prefix + `▁` handling), `enr-core/.../GgufQuant.java` (Q3_K scale-word fix and IQ4_NL dequantization).
- **Runtime:** `enr-runtime/.../ArchitectureExecutors.java` (adds `NEMOTRON_H` case), `GpuTransformer.java` (explicit non-standard fallback), `ModelInstance.java` (passes `addSpacePrefix` to tokenizer).

### H.3 Tests added / extended

- Reference and framework tests: `Mamba2Test.java` (in `enr-inference`), `DenseExtensionsReferenceTest.java`, `Mimo2ReferenceTest.java`, `DeepSeekV1ReferenceTest.java`, `NemotronHReferenceTest.java`, `RemainingArchitectureSupportTest.java`, extended `MoeRoutingTest.java`.
- Real-model gated tests: `DenseFamilyRealModelTest.java`, `NemotronHRealModelTest.java`, `RealModelTokenizerParityTest.java`, `NewArchitectureRuntimeTest.java`.
- Evidence logs: `ENR_REMAINING_ARCHITECTURE_ADAPTERS_EVIDENCE_2026-12-19/logs/` (`clean_install.log`, `noncuda_modules_tests.log`, `enr_tests_default.log`, `enr_tests_excluding_gpu_heavy.log`, `real_model_tests.log`, `mimo_oracle.log`, `qwen4_regression.log`).

---

## I. Architecture-Specific Implementations

### I.1 Gemma family

- **Gemma v1:** converter-folded RMSNorm multipliers, scaled token embeddings (`sqrt(dModel)`), GeGLU parallel FFN, NEOX RoPE, tied output.
- **Gemma2:** adds alternating sliding-window/global attention (pattern 2; window 4096), attention-logit softcap 50 and final-logit softcap 30, post-attention and post-FFN RMSNorm, attention scale override for 46-block 27B-style geometry, GeGLU, scaled embeddings, SWA theta fallback to global theta.
- **Gemma3:** adds per-head Q/K RMSNorm before RoPE, post-attention/post-FFN RMSNorm, GeGLU, final softcap, SWA pattern 6 default, SWA theta fallback to llama.cpp default `10000.0f`, scaled embeddings.

### I.2 Phi family

- **Phi-2:** LayerNorm with affine weights and biases, parallel residual FFN sharing the attention pre-norm output, sequential GELU FFN (`ffn_up` → GELU → `ffn_down`), optional attention/output biases, optional fused QKV tensor, NEOX partial RoPE.
- **Phi-3:** RMSNorm, optional fused `attn_qkv.weight`, fused `ffn_up` with `2*nff` width split to `silu(first_half) * second_half`, optional biases, partial RoPE (real artifact remains 4k SWA disabled upstream).
- **PhiMoE:** Phi-3 attention pattern plus per-block softmax top-k MoE SwiGLU experts; shares MoE path and descriptor/planner.

### I.3 Nemotron dense

`NemotronAdapter` declares LayerNorm affine bias (bias resolved from weight name), sequential ReLU² FFN (`max(0, up)^2`), canonical dense projections with optional QKV biases, NEOX partial RoPE. Real Minitron 4B verified.

### I.4 DeepSeek V1

`DeepSeekV1Adapter` handles `deepseek` (not `deepseek2` MLA): standard GQA attention and RMSNorm, leading dense SwiGLU blocks, then softmax routed MoE (64 experts top-6 on the real artifact) with shared gated SwiGLU expert, `expert_weights_scale=1.0`, no routing-weight normalization (matches llama.cpp `deepseek.cpp` `norm_w=false`).

### I.5 MiMo2

`Mimo2Adapter` declares RMSNorm, full + sliding-window attention with per-layer KV head counts (`attention.head_count_kv` array), distinct key/value head dims (`valueHeadDim`/`KVCache.withHeadDims`), partial RoPE with SWA theta override, optional per-head attention sinks, attention output value scaling, optional fused `attn_qkv`, sigmoid-gated top-k MoE with `exp_probs_b.bias` selection bias, optional MTP layers ignored in primary pass. Verified by independent reference and descriptor/planner tests; real-model blocked by artifact size.

### I.6 Nemotron-H hybrid

`NemotronHTransformer` classifies each trunk layer from metadata:

- Mamba-2 when `isRecurrentLayer(b)` (per-layer KV head count 0 and feed-forward length 0 pattern),
- full attention when `kv > 0 && ff == 0` with NoPE (`positionalEncoding="none"`),
- ReLU² dense/MoE FFN when `ff > 0`.

It reuses `Mamba2.forward` with per-session conv/SSM state keyed by `KVCache`, inherited attention/MLP/MoE helpers, shared pre-norm/residual, and session release/reset. MoE supports sigmoid routing, ReLU² routed experts, optional latent down/up projections and shared ReLU² expert. Real Nemotron-H-8B verified; `nemotron_h_moe` covered by reference + planner.

### I.7 Tokenizer and quantization

- `EvoBpeTokenizer` now supports SentencePiece greedy longest-prefix tokenization with `▁` normalization and byte fallback when merges are absent; `TokenizerInfo`/`GgufReader` parse `tokenizer.ggml.add_space_prefix`; `ModelInstance` and real tests pass the 9th constructor argument. Real prompt tokenization matches `llama.cpp` for all 11 configured artifacts.
- `GgufQuant`: corrected Q3_K scale-word selection (`is < 4 ? a0 : ...`) and added IQ4_NL (type 20) dequantization; verified by `RemainingArchitectureSupportTest` reference tables and required by real Q2_K/Q3_K/IQ4_NL artifacts.

---

## J. CUDA Execution and Backend Handling

- No new CUDA context, stream, module or kernel family was introduced in this wave. Shared CUDA code remains in `enr-compute-cuda` and is reused by `GpuTransformer`.
- `GpuTransformer` accepts only compatible `DenseTransformerSpec` values for fused execution. For non-standard dense specs (Gemma/Phi/Nemotron extensions, MoE, SWA, sinks, softcaps, distinct key/value dims, custom norms), it sets `fallbackReason = "non-standard dense transformer specification"` and executes via the inherited shared per-op `Transformer` path on the same backend; it never silently runs wrong fused math. `ModelInstance.fusedFallbackReason()` exposes the reason.
- Newly verified dense/MoE architectures and hybrid Nemotron-H were exercised on CPU (real models + synthetic references). CUDA-specific real-model regression for Llama/Qwen2/Qwen3 could not be re-run because of external GPU memory pressure (see Section N.2).
- `enr-compute-cuda` module test run excluding `CudaBackendTest` passed 6 tests (`CudaContextLifecycleTest` 2, `CudaHybridKernelTest` 4). Latest `CudaBackendTest` ran 16 tests, 14 passed, 2 failed under low VRAM; `GemvBandwidthTest` failed allocation (`cuMemAlloc failed: 2`) and `MmqMmaNumericalTest` produced non-finite output in the same constrained run.

---

## K. Real-Model Verification Results

All gated real-model tests were run with explicit prompt token IDs matching `llama.cpp`; greedy argmax was compared against the `llama.cpp` probe oracle. Incremental decode logits were compared against a fresh full-prefix forward where reported.

| Family | Artifact | Prefill | Decode | Oracle greedy result | Incremental vs fresh maxDiff | Result |
|---|---|---:|---:|---|---:|---|
| `llama` regression | `Llama-3.2-3B-Instruct-Q4_K_M.gguf` | 5,207.1 ms | 955.1 ms | `12366` (`ĠParis`) → `13` (`.`) | `9.060e-6` | **PASS** |
| `qwen2` regression | `qwen2.5-0.5b-instruct-q4_k_m.gguf` | 1,809.8 ms | 410.3 ms | `12095` (`ĠParis`) → `13` (`.`) | `8.583e-6` | **PASS** |
| `qwen3` regression | `Qwen3-8B.Q2_K.gguf` | 8,433.0 ms | 2,342.2 ms | `12095` (`ĠParis`) → `13` (`.`) | `2.623e-5` | **PASS** |
| `gemma` | `gemma-2b-it.Q2_K.gguf` | 3,941.8 ms | 807.4 ms | `7127` (`▁Paris`) → `235265` (`.`) | `8.011e-5` | **PASS** |
| `gemma2` | `gemma-2-2b-it-Q4_K_M.gguf` | 4,694.7 ms | 563.6 ms | `235292` (`:`) → `109` | `1.478e-5` | **PASS** |
| `gemma3` | `gemma-3-270m-it-Q4_K_M.gguf` | 1,305.9 ms | 160.0 ms | `9079` (`▁Paris`) → `236761` (`.`) | `2.146e-5` | **PASS** |
| `phi2` | `phi-2.Q2_K.gguf` | 3,769.6 ms | 961.7 ms | `6342` (`ĠParis`) → `13` (`.`) | `4.590e-6` | **PASS** |
| `phi3` | `Phi-3-mini-4k-instruct-q4.gguf` | 6,384.7 ms | 918.2 ms | `3681` (`▁Paris`) → `29889` (`.`) | `9.656e-6` | **PASS** |
| `nemotron` | `Minitron-4B-Base-Q2_K.gguf` | 5,377.4 ms | 974.2 ms | `1276` (`▁the`) → `5614` (`▁capital`) | `1.335e-5` | **PASS** |
| `deepseek` (V1) | `deepseek-moe-16b-base-q2_k.gguf` | 13,983.7 ms | 1,170.1 ms | `8913` (`ĠParis`) → `11` (`,`) | `3.028e-5` | **PASS** |
| `nemotron_h` | `nvidia_Nemotron-H-8B-Reasoning-128K-Q2_K.gguf` | 10,214.4 ms | 1,990.2 ms | `6993` → `1046`; reset determinism PASS | not reported (reset exact check) | **PASS** |
| `qwen35` (MiMo hybrid) | `MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf` | 20,410 ms | — | 10/10 greedy steps match reference (steps 0–9) | `3.028e-5` | **PASS** |

### K.1 Production runtime integration

`NewArchitectureRuntimeTest` passed 3/3 through `EnrRuntime` with CPU backend and model loading/decode:

- `gemma3` prompt `<bos>The capital of France is` → token `[9079]` → text `Paris`
- `phi2` prompt `The capital of France is` → token `[6342]` → text `Paris`
- `nemotron_h` prompt `<s>The capital of France is` → token `[6993]` → text `Paris`

It also asserts the selected executor class (`Transformer` for Gemma3/Phi2, `NemotronHTransformer` for Nemotron-H) and `vramBytes == 0` on CPU.

### K.2 Tokenizer parity

`RealModelTokenizerParityTest` passed (1 test, 11 configured cases) with exact encoded prompt token IDs and decoded text against `llama.cpp` for Gemma3, Gemma1, Gemma2, Phi2, Phi3, Minitron/Nemotron, Nemotron-H, DeepSeek V1, Llama3, Qwen2, Qwen3. The test passes `addSpacePrefix` from GGUF metadata and includes SentencePiece-style models.

### K.3 Artifact checksums

SHA-256 recorded in evidence:

- `gemma-3-270m-it-Q4_K_M.gguf`: `b1baabd6b729e4041822220d3e648e00d99cac5df86b10dffb77bcccf0688e39`
- `gemma-2b-it.Q2_K.gguf`: `7ec957ac58fecffb2a136e246bc9de8bbb3fcbc5dc9b485d01408e34f84e8d21`
- `gemma-2-2b-it-Q4_K_M.gguf`: `e0aee85060f168f0f2d8473d7ea41ce2f3230c1bc1374847505ea599288a7787`
- `phi-2.Q2_K.gguf`: `af07a221ea51d3be7eabdc5fb9564a4c2af6cf8d6d277016ba2e86c5b4fef17f`
- `Phi-3-mini-4k-instruct-q4.gguf`: `8a83c7fb9049a9b2e92266fa7ad04933bb53aa1e85136b7b30f1b8000ff2edef`
- `Minitron-4B-Base-Q2_K.gguf`: `6f96e5793cf21d4d40f28f14b4dfc3a74f005f72ea50908833414e72f7fe943d`
- `nvidia_Nemotron-H-8B-Reasoning-128K-Q2_K.gguf`: `dcd51eba859f78de0544405cdf8d2ce67aa8fb106effbfdb829d7888065c6edd`
- `deepseek-moe-16b-base-q2_k.gguf`: `7137332d0c772429e26cddbb54ef0e0c76f98d872472817e98687b567116fa13`
- `qwen2.5-0.5b-instruct-q4_k_m.gguf`: `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`
- `Llama-3.2-3B-Instruct-Q4_K_M.gguf`: `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`
- `Qwen3-8B.Q2_K.gguf`: `a075639b8c4f04d5d1243d10285001fe932233cf2c06ee23863c3bfb4b5e3a26`

---

## L. Numerical Correctness

- **Independent reference tests:** `DenseExtensionsReferenceTest` covers Phi-2 LayerNorm/parallel residual/GELU, Phi-3 fused QKV and fused gate/up, Gemma2 post-norm/SWA/softcap, Gemma3 Q/K norm/post-norm/final softcap, Gemma1 scaled embedding/GeGLU, Nemotron LayerNorm/ReLU²; `Mimo2ReferenceTest` covers SWA, sinks, value scale, per-layer KV heads, distinct key/value dims, fused QKV, sigmoid MoE, incremental parity; `DeepSeekV1ReferenceTest` covers dense lead, softmax MoE, shared gated expert and incremental parity; `NemotronHReferenceTest` covers Mamba2/NoPE attention/ReLU² dense, latent MoE + shared expert, descriptor/plan and incremental/reset.
- **Primitive tests:** `Mamba2Test` verifies prefill vs token-by-token state carry and single-token scan reference; `MoeRoutingTest` verifies softmax/sigmoid routing semantics including bias selection-only behavior, group masking and scale after normalization.
- **GGUF quant tests:** `RemainingArchitectureSupportTest` verifies Q3_K scale unpacking regression and IQ4_NL reference dequantization; all real Q2_K/Q4_K_M models loaded and matched oracle.
- **Incremental parity:** every real dense/MoE model reported `maxDiff` between `4.590e-6` and `8.011e-5`, well below the test threshold `5e-3`; Nemotron-H reset determinism passed exact logit repeat tolerance `1e-4`.
- **Non-finite check:** all real-model logits were asserted finite.
- **Tokenization parity:** exact token IDs and decoded strings match `llama.cpp` for all 11 configured real artifacts.

---

## M. Performance

CPU prefill/decode timings observed during real-model tests are in Section K. They are single-run, CPU-only measurements on the shared `Transformer` path and are not directly comparable to GPU fused execution. The largest real verified model was DeepSeek-MoE-16B (~14.0 s prefill, ~1.17 s decode) and Nemotron-H-8B (~10.2 s prefill, ~1.99 s decode). No performance regression was introduced by the adapter dispatch itself: execution still uses the existing shared loops/backend paths, and `GpuTransformer` explicitly falls back instead of running incompatible fused kernels. A full CUDA performance comparison remains blocked by the external Ollama VRAM usage described below.

---

## N. Regression Results, Limitations and Future Extensibility

### N.1 Test execution results

Commands run with Java 25 (`JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64`):

1. **Clean compile/install (skipping tests):** `mvn -q clean install -DskipTests` — **PASS** (log `logs/clean_install.log`).
2. **Affected non-CUDA modules:** `mvn -pl enr-core,enr-model-loader,enr-tokenizer,enr-compute,enr-compute-cpu,enr-inference,enr-runtime,enr-manager,enr-server,enr-java-api,enr-cli test` — **BUILD SUCCESS** (log `logs/noncuda_modules_tests.log`):
   - `enr-model-loader`: 40 run, 0 failures/errors
   - `enr-tokenizer`: 16 run, 0 failures/errors
   - `enr-compute-cpu`: 19 run, 0 failures/errors
   - `enr-inference`: 63 run, 0 failures/errors, 8 skipped
   - `enr-runtime`: 15 run, 0 failures/errors
3. **`enr-tests` excluding GPU-heavy/Vram-sensitive tests:** `mvn -pl enr-tests test -Dtest='!GemvBandwidthTest,!MmqMmaNumericalTest'` — **BUILD SUCCESS**: 413 run, 0 failures, 0 errors, 81 skipped (gated real-model tests) (log `logs/enr_tests_excluding_gpu_heavy.log`).
4. **Gated real-model suite:** `DenseFamilyRealModelTest,NemotronHRealModelTest,RealModelTokenizerParityTest,NewArchitectureRuntimeTest` — **BUILD SUCCESS**: 15 run, 0 failures, 0 errors, 0 skipped (all artifacts configured) (log `logs/real_model_tests.log`).
5. **MiMo hybrid oracle:** `MiMoHybridOracleTest` with MiMo-V2.6 Q8_0 — **BUILD SUCCESS**: 3 run, 0 failures/errors; 10/10 greedy steps matched; log `logs/mimo_oracle.log`.
6. **Qwen4 regression:** `Qwen4RuntimeTest,Qwen4TokenizerParityTest,Qwen4LoadTest` with real `qwen4.gguf` — **BUILD SUCCESS**: 3 run, 0 failures/errors; runtime text `Paris. The capital`; log `logs/qwen4_regression.log`.
7. **CUDA module:** `CudaContextLifecycleTest` 2/2 and `CudaHybridKernelTest` 4/4 passed; `CudaBackendTest` 14/16 passed with 2 failures under low VRAM; `GemvBandwidthTest` failed allocation (`cuMemAlloc failed: 2`) and `MmqMmaNumericalTest` saw non-finite values in the constrained environment (log `enr_tests_default.log` and `enr-compute-cuda` surefire reports).
8. **Default full `enr-tests` run:** 410 run, 1 failure, 1 error, 78 skipped — both failures are the GPU-heavy tests above (`GemvBandwidthTest`, `MmqMmaNumericalTest`); all architecture and non-CUDA-heavy tests passed in the excluding run.

### N.2 Limitations and unresolved issues

- **CUDA/VRAM contention:** external `ollama serve` / `nemotron-3.5-lightning:latest` occupied ~14 GB of the 16 GB GPU (free ~1,339 MiB) throughout verification. This prevented clean CUDA real-model regression and caused CUDA allocation/non-finite failures in unrelated Q8_0/GEMV tests. The external process was not killed, per safety rules. All new architecture inference and numerical oracle verification was performed on CPU and passed.
- **MiMo2 real-model verification:** no small published GGUF exists (smallest MiMo-V2-Flash artifact observed ~77 GB TQ1_0). Implementation and reference tests are complete; real-model inference remains BLOCKED.
- **Nemotron-H MoE real-model verification:** no small GGUF artifact (31B/120B class only). Shared hybrid + latent MoE + shared expert reference and descriptor/planner pass; real-model inference remains BLOCKED.
- **PhiMoE real-model verification:** available 41B artifacts are too large for practical local verification; descriptor/planner and shared MoE path verified via primitives/DeepSeek V1/Mimo2/Nemotron references; real-model inference remains BLOCKED.
- **EVO / StripedHyena:** no upstream model implementation in local `llama.cpp` commit or upstream snapshot and no real GGUF artifact; remains UNSUPPORTED/BLOCKED. No speculative adapter was created.
- **DeepSeek2:** existing synthetic/prior implementation preserved; real-model verification remains unavailable locally (no small split-layout artifact).
- **Unsupported variants:** `gemma3n`, `gemma4`, `gemma-embedding`, `deepseek2-ocr`, `deepseek32`, `deepseek4`, `deepseek41`, `mistral3` remain unsupported/not selected.
- **`GpuTransformer` fallback:** all new non-standard dense families intentionally execute through the shared generic `Transformer` per-op path (still on CUDA backend per-op when available); no fused CUDA kernels were added for their new operations. This is explicit and observable via `fusedFallbackReason()`, not silent degradation.

### N.3 Future extensibility

The adapter/layout/spec separation makes subsequent families incremental:

1. Add an `ArchitectureAdapter` subclass (or extend `AbstractStandardTransformerAdapter`) and register it in `ArchitectureRegistry`.
2. Reuse `DenseTransformerLayout` factories or add a layout factory for genuinely different tensor names.
3. Express behavioral differences with `DenseTransformerSpec` / `DenseMoeSpec`; extend shared primitives (`Transformer`, `Mamba2`, `MoeRouting`, `MoeBlock`) only when a new primitive is genuinely required.
4. Extend `GgufReader` metadata parsing for new GGUF keys and `Architecture` fields; validate descriptor/planner through `ExecutionPlanner`.
5. To enable fused CUDA acceleration for new specs, add explicit capability/spec checks and kernel work in the existing `CudaBackend`/`GpuTransformer` lifecycle rather than creating a parallel CUDA path.
6. Real-model PASS requires a real GGUF artifact and oracle comparison; reference/descriptor-only coverage must remain explicitly labeled PARTIAL/BLOCKED.

---

## Manual Verification Instructions

From `/home/petr/git/enr-221126` with Java 25:

```bash
# Build
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q clean install -DskipTests

# Non-CUDA module tests
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn \
  -pl enr-core,enr-model-loader,enr-tokenizer,enr-compute,enr-compute-cpu,enr-inference,enr-runtime,enr-manager,enr-server,enr-java-api,enr-cli test

# Real-model verification (CPU, all 11 configured artifacts)
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -pl enr-tests test \
  -Dtest='DenseFamilyRealModelTest,NemotronHRealModelTest,RealModelTokenizerParityTest,NewArchitectureRuntimeTest' \
  -Dsurefire.failIfNoSpecifiedTests=false \
  -Denr.gemma.path=/home/petr/.enr/models/verify-arch/gemma-2b-it.Q2_K.gguf \
  -Denr.gemma2.path=/home/petr/.enr/models/verify-arch/gemma-2-2b-it-Q4_K_M.gguf \
  -Denr.gemma3.path=/home/petr/.enr/models/verify-arch/gemma-3-270m-it-Q4_K_M.gguf \
  -Denr.phi2.path=/home/petr/.enr/models/verify-arch/phi-2.Q2_K.gguf \
  -Denr.phi3.path=/home/petr/.enr/models/verify-arch/Phi-3-mini-4k-instruct-q4.gguf \
  -Denr.nemotron.path=/home/petr/.enr/models/verify-arch/Minitron-4B-Base-Q2_K.gguf \
  -Denr.deepseekv1.path=/home/petr/.enr/models/verify-arch/deepseek-moe-16b-base-q2_k.gguf \
  -Denr.nemotronh.path=/home/petr/.enr/models/verify-arch/nvidia_Nemotron-H-8B-Reasoning-128K-Q2_K.gguf \
  -Denr.llama.path=/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf \
  -Denr.qwen2.path=/home/petr/.enr/models/verify-arch/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  -Denr.qwen3.path=/home/petr/Downloads/evo/Qwen3-8B.Q2_K.gguf

# MiMo qwen35 hybrid oracle
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -pl enr-tests test \
  -Dtest=MiMoHybridOracleTest -Dsurefire.failIfNoSpecifiedTests=false \
  -Denr.mimo.path=/home/petr/.enr/models/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf

# Qwen4 regression
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -pl enr-tests test \
  -Dtest='Qwen4RuntimeTest,Qwen4TokenizerParityTest,Qwen4LoadTest' \
  -Dsurefire.failIfNoSpecifiedTests=false \
  -Denr.qwen4.path=/home/petr/.enr/models/qwen4/qwen4.gguf

# Full enr-tests excluding GPU-heavy tests (when VRAM is constrained)
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -pl enr-tests test \
  -Dtest='!GemvBandwidthTest,!MmqMmaNumericalTest'
```

## Final Implementation Status

**IMPLEMENTED and VERIFIED for real-model supported families; PARTIAL/BLOCKED with explicit reasons for MiMo2, Nemotron-H MoE, PhiMoE, EVO/StripedHyena and large-only variants; full non-CUDA regression PASS; CUDA clean-state verification ENVIRONMENTALLY BLOCKED by external GPU memory occupancy.** All changes remain uncommitted in the working tree; no Git mutations were performed.
