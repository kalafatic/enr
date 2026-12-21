# ENR CUDA Architecture Execution Report

**Date:** 2026-12-19  
**Repository:** `/home/petr/git/enr-221126`  
**Version:** ENR 2.6.12-SNAPSHOT (Java 25, shared runtime and adapter/executor architecture)  
**Head:** `00eb1fd543c882a1e4ba65e28c24098b73df2b95`  
**Companion JSON:** `ENR_CUDA_ARCHITECTURE_EXECUTION_REPORT.json`  
**Evidence directory:** `ENR_CUDA_ARCHITECTURE_EXECUTION_EVIDENCE_2026-12-19/logs/`

---

## A. Executive Summary and Verdicts

The existing shared ENR architecture and CUDA backend were extended rather than duplicated:

```text
EnrRuntime -> ModelInstance -> ArchitectureAdapter / ExecutorKind
  -> shared architecture executor (GpuTransformer / Transformer /
     HybridTransformer / NemotronHTransformer / Qwen4Transformer /
     DeepSeekTransformer) -> shared ComputeBackend (CUDA / CPU)
```

All implemented architecture adapters were brought through the existing shared CUDA runtime. No second CUDA backend, transformer engine, model-session manager, KV-state lifecycle, or duplicate MoE/hybrid state system was introduced.

### A.1 Final Verdicts

| Area | Verdict | Evidence |
|---|---|---|
| Dense extension families on CUDA (`gemma`, `gemma2`, `gemma3`, `phi2`, `phi3`, `nemotron`) | **PASS — real-model CUDA verified** | `DenseFamilyCudaTest` 7/7 cases; greedy tokens match `llama.cpp`; CPU reference, batch-vs-seq, no-fallback, session/VRAM assertions pass |
| Standard dense CUDA (`llama`, `qwen2`, `qwen3`) | **PASS — real-model CUDA verified** | `LlamaQualityRegressionTest` 2/2; `QwenRealModelCudaTest` Qwen2.5-1.5B + Qwen3-8B; `DenseFamilyCudaTest` Qwen3-0.6B + Qwen3-8B Q2_K |
| DeepSeek V1 MoE (`deepseek`) | **PASS — real-model CUDA verified** | `DeepSeekV1RealModelCudaTest`: tokens `8913 -> 11`, CPU relRms `5.3732e-7`, no fallback |
| Nemotron-H hybrid (`nemotron_h`) | **PASS — real-model CUDA verified** | `NemotronHRealModelCudaTest`: tokens `6993 -> 1046`, CPU relRms `1.7190e-6`, Mamba2 reset determinism |
| Qwen35 / MiMo hybrid (`qwen35`) | **PASS — real-model CUDA verified** | `MiMoCudaPathTest` max logit diff `2.19345e-5`; `MiMoCudaOracleTest` 10/10 greedy tokens exact, fallback map empty |
| Qwen4 (`qwen4exp`) | **PASS — real-model CUDA and CPU verified** | `Qwen4CudaGenerationTest`: `[11751,13,561,6511]` → `" Paris. The capital"`, `fallbacks={}`; CPU runtime/generation/load/tokenizer PASS |
| Kernel numerics | **PASS** | `DenseExtensionKernelsTest` 6/6, `Mamba2CudaTest` 1/1; all max differences printed and recorded below |
| CUDA module tests | **PASS** | 22/22 tests (`CudaBackendTest` 16, `CudaContextLifecycleTest` 2, `CudaHybridKernelTest` 4) |
| Full Maven reactor | **PASS** | 605 tests, 0 failures, 0 errors, 98 skipped (`mvn -q test`) |
| Gated real-model CPU suite | **PASS** | 15/15 tests (`DenseFamilyRealModelTest` 10, `NemotronHRealModelTest` 1, `RealModelTokenizerParityTest` 1, `NewArchitectureRuntimeTest` 3) |
| `phimoe`, `nemotron_h_moe`, `mimo2`, `deepseek2` | **PARTIAL / real-model blocked by artifact** | Reference/descriptor/planner and shared CUDA primitives verified; no local real GGUF for the blocked topology |
| `mistral`, `stablelm`, `yi`, `internlm2` | **BLOCKED by unavailable model** | Shared Llama-layout CUDA path preserved and exercised through Llama/Qwen regressions; no local artifacts |
| `EVO / StripedHyena` | **UNSUPPORTED / BLOCKED** | No model implementation in inspected `llama.cpp` and no real artifact |

### A.2 Important Qualification

A successful compilation is not proof of functional correctness. The PASS verdicts above are based on executed real-model CUDA tests with independent `llama.cpp` greedy-token oracles, CPU-reference comparisons, kernel-level numerical tests, and the executed Maven reactor. Remaining blocked and partial cases are stated explicitly in Sections D and N; they are not reported as completed.

---

## B. Repository, Environment and Scope

### B.1 Repository

- Repository: `/home/petr/git/enr-221126`
- HEAD: `00eb1fd543c882a1e4ba65e28c24098b73df2b95`
- Working tree contains the preserved pre-existing dirty changes plus this implementation wave; all changes remain uncommitted.
- No Git mutation, commit, push, destructive reset, or unrelated repository modification was performed.
- `llama.cpp` oracle/probe repository `/home/petr/git/llama.cpp` was inspected read-only and was not modified.

### B.2 Environment

- Java: OpenJDK `25.0.5.1` (`JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64`)
- GPU: NVIDIA GeForce RTX 5070 Ti, 16303 MiB, driver `595.112.07`
- Independent oracle tool: `/home/petr/git/llama.cpp/build/bin/llama-completion`, local revision `eb25b7263e1604b4382295563f5a924002d6f87c` (`2026-08-25T09:05:24+03:00`)
- External GPU contention: `/tmp/evo-llm-benchmark/phase2/run_test.py --provider ollama` and Ollama `llama-server` repeatedly occupied up to ~14.5 GB of the 16 GB GPU. No external benchmark or Ollama process was terminated. Tests were retried during free-VRAM windows; transient OOMs (`cuMemAlloc failed: 2`) occurred only under external contention and final runs below passed.

### B.3 Scope

The task covered all implemented ENR architecture adapters:

- Standard dense: `llama`, `mistral`, `stablelm`, `yi`, `internlm2`, `qwen2`, `qwen3`.
- Extended dense: `gemma`, `gemma2`, `gemma3`, `phi2`, `phi3`, `nemotron`.
- MoE: `deepseek` (V1), `deepseek2`, `phimoe`, `mimo2`, `nemotron_h_moe`, `qwen4exp`.
- Hybrid: `qwen35`/`qwen3next`/`qwen3_5` (MiMo), `nemotron_h`.
- Unsupported/not selected: `EVO/StripedHyena`, `gemma3n`, `gemma4`, `gemma-embedding`, `deepseek2-ocr`, `deepseek32`, `deepseek4`, `deepseek41`, `mistral3`.

---

## C. Architecture Inventory

### C.1 Loader-Recognized GGUF Families

`GgufReader` accepts:

`llama, mistral, stablelm, qwen2, qwen3, yi, internlm2, qwen35, qwen3next, qwen3_5, qwen4exp, deepseek, deepseek2, gemma, gemma2, gemma3, phi2, phi3, phimoe, nemotron, mimo2, nemotron_h, nemotron_h_moe`.

### C.2 Adapter Registry Inventory

`ArchitectureRegistry.withBuiltins()` registers:

- Existing/prior: `Llama3Adapter` (`llama`), `Qwen2Adapter`, `Qwen3Adapter`, `LlamaLayoutAdapter` (`mistral`, `stablelm`, `yi`, `internlm2`), `Qwen35Adapter` (`qwen35`, `qwen3next`, `qwen3_5`), `Qwen4ExpAdapter` (`qwen4exp`), `DeepSeekAdapter` (`deepseek2`).
- Added for remaining families: `GemmaAdapter`, `Gemma2Adapter`, `Gemma3Adapter`, `Phi2Adapter`, `Phi3Adapter`, `PhiMoeAdapter`, `NemotronAdapter`, `Mimo2Adapter`, `DeepSeekV1Adapter`, `NemotronHAdapter` (`nemotron_h`, `nemotron_h_moe`).
- Executor kinds: `STANDARD` (`Transformer` / fused `GpuTransformer`), `HYBRID` (`HybridTransformer`), `DEEPSEEK` (`DeepSeekTransformer`), `NEMOTRON_H` (`NemotronHTransformer`), `QWEN4` (`Qwen4Transformer`).

---

## D. Architecture Classification and Mandatory Matrix

### D.1 Explicit Classification Lists

**Implemented and real-model CUDA verified:**
`llama`, `qwen2`, `qwen3`, `qwen4exp`, `qwen35`, `gemma`, `gemma2`, `gemma3`, `phi2`, `phi3`, `nemotron`, `deepseek` (V1), `nemotron_h`.

**Synthetic CUDA verified; real model blocked by artifact availability:**
`deepseek2` (CUDA MLA synthetic test passes; no local split-layout real GGUF).

**Shared CUDA primitives verified; full topology real model blocked by artifact availability:**
`phimoe`, `nemotron_h_moe`.

**Reference/descriptor/planner only; real model blocked by artifact availability:**
`mimo2`.

**Shared classic layout implemented; blocked by unavailable local artifact:**
`mistral`, `stablelm`, `yi`, `internlm2` (`LlamaLayoutAdapter`; no per-family real artifact).

**Unsupported / not selected / blocked:**
- **EVO / StripedHyena** — unsupported in ENR; no corresponding model implementation in inspected `llama.cpp` sources or upstream snapshot and no real GGUF artifact.
- **Gemma variants not implemented:** `gemma3n`, `gemma4`, `gemma-embedding`; loader gives an explicit unsupported hint.
- **DeepSeek variants not implemented:** `deepseek2-ocr`, `deepseek32`, `deepseek4`, `deepseek41`; loader gives an explicit unsupported hint.
- **`mistral3`** — not selected; excluded from supported family list to avoid half-supported claims.

### D.2 Mandatory Generation → GGUF Architecture → Topology → ENR Adapter → Real-Model Result

| Generation / family | GGUF architecture | Topology summary | ENR adapter / executor | CUDA status and real-model result |
|---|---|---|---|---|
| Llama 3 / Llama | `llama` | Dense decoder, RoPE, GQA, SwiGLU; standard fused CUDA path | `Llama3Adapter` → `GpuTransformer` | **PASS (real CUDA)** `Llama-3.2-3B-Instruct-Q4_K_M`, 1053-token prompt → `COBALT-2749`, 2/2 tests |
| Qwen2 | `qwen2` | Dense decoder, QKV biases, untied output, SwiGLU | `Qwen2Adapter` → `GpuTransformer` | **PASS (real CUDA)** `Qwen2.5-1.5B-Instruct-Q4_K_M`: prefill/decode/KV-growth/concurrency/cancel/reload all PASS; argmax matches |
| Qwen3 | `qwen3` | Dense decoder, QK norm, tied/untied output, Q4_K/Q6_K/Q2_K/Q3_K extended quant path | `Qwen3Adapter` → `GpuTransformer` | **PASS (real CUDA)** Qwen3-0.6B Q4_K_M: `12095 -> 13`; Qwen3-8B Q2_K: `12095 -> 13` in both `DenseFamilyCudaTest` and `QwenRealModelCudaTest` |
| Qwen4 / Qwen4Exp | `qwen4exp` | Hybrid delta/attention/MoE/MLA + QSA indexer; per-token forward; bounded quant cache | `Qwen4ExpAdapter` → `Qwen4Transformer` | **PASS (real CUDA + CPU)** `qwen4.gguf`: CUDA generated `[11751,13,561,6511]` → `" Paris. The capital"`, `fallbacks={}`; CPU runtime/generation/load/tokenizer PASS |
| MiMo V2.6 / Qwen35 generation | `qwen35` (aliases `qwen3next`, `qwen3_5`) | Hybrid Gated DeltaNet (3 layers) + gated full attention (1 layer) + dense SwiGLU + partial M-RoPE | `Qwen35Adapter` → `HybridTransformer` | **PASS (real CUDA)** `MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0`: `MiMoCudaPathTest` max logit diff `2.19345e-5`, first `248068`; `MiMoCudaOracleTest` 10/10 greedy tokens exact, `fallbacks={}` |
| Gemma | `gemma` | GeGLU, scaled embedding, RMSNorm, GQA | `GemmaAdapter` → `GpuTransformer` extended | **PASS (real CUDA)** `gemma-2b-it.Q4_K_M`: tokens `7127 -> 235265`; CPU relRms `1.4414e-4`; batch/seq relRms `4.060e-3` |
| Gemma2 | `gemma2` | Post-attention/FFN norm, attention/final softcaps, SWA/global schedule, GQA | `Gemma2Adapter` → `GpuTransformer` extended | **PASS (real CUDA)** `gemma-2-2b-it-Q4_K_M`: tokens `235292 -> 109`; CPU relRms `1.8526e-4`; batch/seq `8.219e-3` |
| Gemma3 | `gemma3` | Q/K norm, headDim 256, SWA/global, post-norm, final softcap | `Gemma3Adapter` → `GpuTransformer` extended | **PASS (real CUDA)** `gemma-3-270m-it-Q8_0`: tokens `9079 -> 236761`; CPU relRms `9.5605e-7`; batch/seq `9.662e-7` |
| Phi2 | `phi2` | LayerNorm + affine bias, parallel residual, GELU, fused QKV, no RoPE | `Phi2Adapter` → `GpuTransformer` extended | **PASS (real CUDA)** `phi-2.Q4_K_M`: tokens `6342 -> 13`; CPU relRms `3.2689e-4`; batch/seq `4.878e-3` |
| Phi3 | `phi3` | Fused QKV, fused gate/up slices, partial RoPE headDim 96, SWA/global | `Phi3Adapter` → `GpuTransformer` extended | **PASS (real CUDA)** `Phi-3-mini-4k-instruct-Q4_K_M`: tokens `3681 -> 29889`; CPU relRms `7.5491e-4`; batch/seq `2.914e-3` |
| PhiMoE | `phimoe` | MoE Phi variant using shared MoE primitives | `PhiMoeAdapter` → shared MoE path | **PARTIAL / real-model blocked** No local 41B-class artifact; descriptor/planner/reference PASS; shared MoE CUDA primitives verified via DeepSeek V1 and Qwen4 |
| Nemotron (Minitron dense) | `nemotron` | LayerNorm + affine bias, ReLU² sequential FFN, partial RoPE, GQA | `NemotronAdapter` → `GpuTransformer` extended | **PASS (real CUDA)** `Minitron-4B-Base-Q4_K_M`: tokens `8045 -> 252327`; CPU relRms `9.7385e-4`; batch/seq `9.396e-3` |
| Nemotron-H | `nemotron_h` | 52-layer Mamba2 selective SSM / NoPE attention / ReLU² MLP classification | `NemotronHAdapter` → `NemotronHTransformer` | **PASS (real CUDA)** `nvidia_Nemotron-H-8B-Reasoning-128K-Q2_K`: tokens `6993 -> 1046`; CUDA vs CPU maxAbs `2.5749e-5`, relRms `1.7190e-6`; reset determinism PASS |
| Nemotron-H MoE | `nemotron_h_moe` | Same hybrid topology plus sigmoid routed ReLU² experts, optional latent down/up, shared ReLU² expert | `NemotronHAdapter` → `NemotronHTransformer` + shared MoE | **PARTIAL / real-model blocked** No small GGUF (31B/120B class); reference/planner PASS; Mamba2 CUDA verified via Nemotron-H; shared MoE primitives verified via DeepSeek V1 |
| DeepSeek V1 | `deepseek` | Dense lead layer + softmax top-6 MoE + shared gated expert | `DeepSeekV1Adapter` → shared `Transformer` (explicit non-fused) | **PASS (real CUDA)** `deepseek-moe-16b-base-q2_k`: tokens `8913 -> 11`; CUDA vs CPU maxAbs `2.0027e-5`, relRms `5.3732e-7`; `fallbacks={}`; prefill `11.37s`, decode `191.4ms` |
| DeepSeek2 | `deepseek2` | MLA + MoE split layout | `DeepSeekAdapter` → `DeepSeekTransformer` | **PARTIAL / real-model blocked** `DeepSeekCudaMlaTest` synthetic CUDA vs CPU PASS; no local split-layout real artifact |
| MiMo2 | `mimo2` | Full + SWA, per-layer KV heads, distinct key/value dims 192/128, optional sinks, value scale, fused QKV, sigmoid top-8 MoE | `Mimo2Adapter` → shared non-fused Transformer path | **PARTIAL / real-model blocked** `Mimo2ReferenceTest` + descriptor/planner PASS; smallest published MiMo-V2-Flash GGUF ~77 GB TQ1_0 |
| Mistral / StableLM / Yi / InternLM2 | `mistral`, `stablelm`, `yi`, `internlm2` | Standard Llama-compatible dense layout | `LlamaLayoutAdapter` → `GpuTransformer` | **BLOCKED by unavailable model** Shared standard CUDA path preserved and exercised through Llama/Qwen; no local real artifacts |
| EVO / StripedHyena | none found | Hyena/StripedHyena-style long-convolution sequence mixer (planned domain model) | **none** | **UNSUPPORTED / BLOCKED** No implementation in inspected `llama.cpp` model sources (`eb25b726...`) or upstream snapshot; no GGUF artifact |

### D.3 Blocked / Not-Tested Matrix

| Family / variant | Reason | What was actually verified |
|---|---|---|
| `phimoe` real model | 41B-class artifact not locally available | Adapter, descriptor/planner, reference tests; shared MoE CUDA primitives |
| `nemotron_h_moe` real model | No small GGUF (31B/120B class) | Adapter, reference/planner; Mamba2 CUDA via Nemotron-H; MoE CUDA via DeepSeek V1 |
| `mimo2` real model | Smallest published ~77 GB TQ1_0 | Adapter/spec/layout/reference/planner (CPU) |
| `deepseek2` real model | No local split-layout artifact | Existing synthetic MLA/MoE tests; `DeepSeekCudaMlaTest` synthetic CUDA PASS |
| `mistral`/`stablelm`/`yi`/`internlm2` | No local artifacts | Standard layout code path preserved; exercised by Llama/Qwen regressions |
| `EVO`/`StripedHyena` | Unsupported upstream and no artifact | Read-only search of local and upstream `llama.cpp` sources; no implementation created |
| `gemma3n`, `gemma4`, `gemma-embedding`, `deepseek2-ocr`, `deepseek32`, `deepseek4`, `deepseek41`, `mistral3` | Unsupported / not selected | Explicit loader unsupported hints; not claimed |

---

## E. Upstream Provenance

The implementation was derived by inspecting real upstream model and CUDA sources, not from family-name assumptions.

### E.1 Model Sources Inspected (`llama.cpp` `eb25b7263e1604b4382295563f5a924002d6f87c`)

- `src/models/gemma.cpp`, `src/models/gemma2.cpp`, `src/models/gemma3.cpp`
- `src/models/phi2.cpp`, `src/models/phi3.cpp`, `src/models/phimoe.cpp`
- `src/models/nemotron.cpp`, `src/models/nemotron-h.cpp`, `src/models/nemotron-h-moe.cpp`
- `src/models/deepseek.cpp`, `src/models/deepseek2.cpp`
- `src/models/qwen35.cpp`, `src/models/qwen3next.cpp`, `src/models/mimo2.cpp`
- `src/llama-arch.cpp`, `src/llama-graph.cpp` (including `build_moe_ffn`)

### E.2 CUDA / Graph Sources Inspected

- `ggml/src/ggml-cuda/ggml-cuda.cu` — dispatch and graph paths
- `ggml/src/ggml-cuda/norm.cu` — RMSNorm / LayerNorm behavior
- `ggml/src/ggml-cuda/unary.cu` — GELU/ReLU/SiLU family behavior
- `ggml/src/ggml-cuda/fattn.cu`, `fattn-common.cuh`, `fattn-mma-f16.cuh` — attention, mask, logit softcap
- `ggml/src/ggml-cuda/convert.cu` — GGML quant block conversion/dequantization
- `ggml/src/ggml-cuda/mmq.cu`, `mmvq.cu` — quantized GEMM/GEMV dispatch
- `ggml/src/ggml-cuda/ssm-conv.cu`, `ssm-scan.cu` — Mamba2 causal convolution and selective scan
- `src/llama-graph.cpp` — MoE routing/shared-expert graph construction

### E.3 Kernel Provenance Mapping

| ENR kernel(s) | Provenance / matching semantics |
|---|---|
| `row_norm` | RMSNorm with affine/bias and LayerNorm semantics matching `ggml-cuda/norm.cu` and Gemma/Phi2/Nemotron model definitions |
| `gated_activation`, `inplace_activation`, `logit_softcap` | GeGLU/GELU/SiLU/ReLU² and Gemma attention/final tanh softcap semantics following `unary.cu` and model graph definitions |
| `attention_prefill_ext`, `attention_decode_ext*` | Sliding-window masks, distinct key/value dims vs query dims, attention softcap, per-layer SWA/global schedule following `fattn*.cu(h)` semantics; verified against CPU reference |
| `embedding_q8_0_split*`, `gemv_q5_k*`, `embedding_q5_k*`, `gemv_extra_*`, `embedding_extra_*` | GGML Q8_0, Q5_K, Q2_K, Q3_K, IQ4_NL block layout/dequantization and matvec semantics following `convert.cu`, `mmq.cu`, `mmvq.cu` |
| `mamba2_conv_batch`, `mamba2_scan_batch`, `mamba2_group_norm` | Mamba2 causal depthwise convolution, selective scan (A/B/C/dt) and grouped RMSNorm following `ssm-conv.cu`, `ssm-scan.cu`, `nemotron-h.cpp` topology |
| Pinned quantized weight cache | Lifetime/eviction hardening for model-level `GpuTransformer` weights; no duplicate cache or context |

Note: the kernels are ENR-native implementations matched to upstream numerical semantics and verified against independent references; they are not claimed to be line-for-line copies of `llama.cpp` kernels. The local `llama.cpp` revision is recorded above; additional upstream snapshot search for `StripedHyena`/`Hyena`/`evo2` found no model implementation, and the snapshot has no `.git` metadata, so no independent commit hash is asserted for it.

---

## F. OOP / Adapter Design

- `ArchitectureAdapter` remains the single extension contract (`id`, `recognizes`, `describe`, `executorKind`, `denseTransformerLayout`, `denseTransformerSpec`).
- `AbstractStandardTransformerAdapter` shares descriptor parsing across architecture families.
- `DenseTransformerLayout` remains the immutable tensor-mapping contract; new factories (`gemma`, `phi2`, `phi3`, `nemotron`, `mimo2`, `nemotronH`, `deepSeekV1`) and null-safe accessors were added; existing constructors preserved.
- `DenseTransformerSpec` and `DenseMoeSpec` are typed immutable records expressing behavior (norm kind, activation, FFN kind, residual mode, embedding/attention scales, softcaps, SWA window/schedule/theta, value scale, sinks, per-layer KV heads, MoE gating/experts/shared experts/groups).
- `GpuTransformer` remains the single fused dense executor. Its legacy fused path for standard Llama3/Qwen2/Qwen3 is preserved; the spec/layout-driven extended path (`decodeOneExtended`, `prefillBatchedExtended`) lives inside the same class and reuses the same session/KV/graph lifecycle.
- `NemotronHTransformer extends Transformer`; `HybridTransformer`, `Qwen4Transformer`, and `DeepSeekTransformer` remain in the existing hierarchy.
- `ExecutionPlanner`/`RuntimeCapabilities` continue descriptor/capability validation; `ArchitectureExecutors` maps `ExecutorKind` to a shared executor and fails explicitly for unsupported adapters.
- `Architecture.ropeDim()` default was corrected from `headDim()` to `keyLength()` to match `llama.cpp` `n_rot_full = n_embd_head_k_full` (critical for Qwen3 and Gemma3 key-length semantics); it is clamped to `headDim` in `GpuTransformer`.

---

## G. Reused Components

- Single CUDA context, module/stream setup, driver wrapper and error propagation in `CudaBackend`.
- Existing `GpuTransformer` decode graph, KV cache growth, session release, VRAM accounting and greedy-token path.
- Existing `CudaBackend` quantized weight cache (now with pinned entries and additional quant formats), scratch allocation and kernel registration.
- Existing `DenseTransformerLayout`/`DenseTransformerSpec`/`DenseMoeSpec` adapter contracts.
- Existing `Transformer`, `HybridTransformer`, `NemotronHTransformer`, `Qwen4Transformer`, `DeepSeekTransformer` executor hierarchy.
- Existing `MoeRouting`, `MoeBlock`, `Mamba2` portable reference primitives.
- Existing `HybridKernels` contract with new generic `mamba2Forward` and CUDA implementation.
- Existing `ComputeBackend` interface extended with default `rowNorm`, `gatedActivation` and `inplaceActivation` methods (defaults preserve CPU behavior; CUDA overrides dispatch shared kernels).

---

## H. New and Modified Components

### H.1 Production Source Added (Prior and Current Waves)

- Adapters/specs: `DenseTransformerSpec`, `DenseMoeSpec`, `GemmaAdapter`, `Gemma2Adapter`, `Gemma3Adapter`, `Phi2Adapter`, `Phi3Adapter`, `PhiMoeAdapter`, `NemotronAdapter`, `Mimo2Adapter`, `DeepSeekV1Adapter`, `NemotronHAdapter`.
- Executors/ops: `Mamba2`, `NemotronHTransformer`, `QsaIndexer` (Qwen4 QSA support from prior wave).

### H.2 Production Source Modified

- `enr-runtime/src/main/java/ai/enr/runtime/GpuTransformer.java` — extended dense CUDA path, extended graph-compatible dynamic decode, FP16-MMA extended prefill default, pinned model-weight pointers, layer offsets, extended quant support in extended check, diagnostics.
- `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java` — kernel registration, pinned quantized weight cache, expanded quant dispatch (`Q2_K`, `Q3_K`, `Q5_K`, `IQ4_NL`), extended `matmulQuantized`, `rowNorm`/`gatedActivation`/`inplaceActivation`, `mamba2Forward`.
- `enr-compute-cuda/src/main/cuda/prefill_kernels.cu` + `enr_prefill_kernels.ptx` — `row_norm`, `gated_activation`, `inplace_activation`, `add_bias_batch`, `logit_softcap`, `attention_decode_ext*`, `attention_prefill_ext`, `embedding_q8_0_split*`, `gemv_q5_k*`, `embedding_q5_k*`, `gemv_extra_*`, `embedding_extra_*`, extended `rmsnorm_heads_batch` values.
- `enr-compute-cuda/src/main/cuda/hybrid_kernels.cu` + `enr_hybrid_kernels.ptx` — `mamba2_conv_batch`, `mamba2_scan_batch`, `mamba2_group_norm`.
- `enr-compute/src/main/java/ai/enr/compute/ComputeBackend.java` — generic norm/activation backend contracts.
- `enr-compute/src/main/java/ai/enr/compute/HybridKernels.java` — generic Mamba2 forward contract.
- `enr-inference/src/main/java/ai/enr/inference/Transformer.java` — backend-routed norm/activation/MoE/shared-expert paths.
- `enr-inference/src/main/java/ai/enr/inference/NemotronHTransformer.java` — Mamba2 CUDA dispatch and resident state reset/release.
- `enr-inference/src/main/java/ai/enr/inference/arch/DenseTransformerLayout.java` — null-safe accessors, `hasFfnGate`/`hasSeparateAttentionQkv`.
- `enr-model-loader/src/main/java/ai/enr/loader/api/Architecture.java` — `ropeDim()` default `keyLength()`.
- Other preserved modified files from prior waves: loader/tokenizer/arch descriptor/layout files, `DeepSeekTransformer`, `HybridOps`, `HybridTransformer`, `KVCache`, `MoeBlock`, `MoeRouting`, `Qwen4Transformer`, `TransformerConfig`, `GpuTransformer` integration files, etc.

### H.3 Tests Added / Extended

`DenseFamilyCudaTest`, `DenseExtensionKernelsTest`, `Mamba2CudaTest`, `DenseFamilyRealModelTest`, `DenseExtensionsReferenceTest`, `NemotronHRealModelCudaTest`, `NemotronHRealModelTest`, `NemotronHReferenceTest`, `DeepSeekV1RealModelCudaTest`, `DeepSeekV1ReferenceTest`, `Mimo2ReferenceTest`, `RemainingArchitectureSupportTest`, `NewArchitectureRuntimeTest`, `RealModelTokenizerParityTest`, `QwenRealModelCudaTest`, `QwenTransformerReferenceTest`, `QwenKernelNumericalTest`, `Qwen4CudaGenerationTest`, `Qwen4RuntimeTest`, `Qwen4GenerationTest`, `Qwen4LoadTest`, `Qwen4TokenizerParityTest`, `CudaMutableUploadTest`, `AdapterIsolationTest`, `MoeRoutingTest`, `PrefillKernelsTest`.

### H.4 Generated PTX

Both `enr_prefill_kernels.ptx` and `enr_hybrid_kernels.ptx` were regenerated from their `.cu` sources with the existing scripts (`scripts/compile_prefill_ptx.py`, `scripts/compile_hybrid_ptx.py`). `git diff --check` finds only trailing whitespace on generated PTX register lines emitted by `nvcc`; no source whitespace defects were introduced.

---

## I. Architecture-Specific Implementation Details

### I.1 Gemma family

- **Gemma v1:** scaled embedding, GeGLU, RMSNorm; extended path handles embedding scale and gated activation; headDim/keyLength semantics from GGUF.
- **Gemma2:** post-attention and post-FFN norm, attention and final logit softcaps, sliding-window/global schedule, GQA; extended attention supports softcap and SWA.
- **Gemma3:** Q/K norm, `headDim=256`, final softcap, sliding window/global schedule; `row_norm` and attention kernels support headDim up to 256 and extended key/value dims.

### I.2 Phi family

- **Phi2:** LayerNorm with affine bias, parallel residual, GELU, fused QKV; no RoPE. `row_norm` mode covers LayerNorm and affine bias; `inplace_activation` covers GELU.
- **Phi3:** fused QKV and fused gate/up pointer slices, partial RoPE `headDim=96`, SWA/global schedule. Fused gate/up is handled by pointer slices inside `GpuTransformer` without duplicating weight storage.
- **PhiMoE:** adapter/descriptor/planner and shared MoE execution path; real 41B artifact unavailable.

### I.3 Nemotron dense

- LayerNorm + affine bias, ReLU² sequential FFN, partial RoPE, GQA; extended path routes normalization/activation through backend and matches oracle tokens on `Minitron-4B-Base-Q4_K_M`.

### I.4 DeepSeek V1

- Dense lead block, softmax top-6 MoE, shared gated expert. The fused `GpuTransformer` path explicitly declines MoE (`fallbackReason` non-null); execution uses the inherited shared `Transformer` orchestration with CUDA backend matrix/norm/activation/attention/expert primitives. Expert slices stay quantized (`Q2_K`, `Q3_K`, `IQ4_NL`) and are cached per slice; no fallback to CPU occurred (`cpuFallbackCounts()` empty).

### I.5 DeepSeek2

- Existing MLA implementation preserved; synthetic `DeepSeekCudaMlaTest` verifies CUDA MLA vs CPU; no local real split-layout GGUF, so real-model verification remains blocked.

### I.6 MiMo2

- Reference/spec/layout/planner implemented; real model blocked by artifact size (~77 GB smallest published).

### I.7 Nemotron-H hybrid

- `NemotronHTransformer` classifies per-layer Mamba2 / NoPE attention / ReLU² MLP from GGUF metadata.
- Mamba2 CUDA kernels implement causal convolution, selective scan and group norm; recurrent state is device-resident keyed by host arrays and released on session reset/release.
- Real Nemotron-H 8B Q2_K matches `llama.cpp` greedy tokens, CPU reference (relRms `1.7190e-6`), reset determinism, and has no CPU fallback.

### I.8 Qwen35 / MiMo hybrid

- `HybridTransformer` dispatches Gated DeltaNet batch recurrence, causal conv1d, gated RMSNorm, partial RoPE, sigmoid gating and SwiGLU to shared `HybridKernels`/CUDA.
- Real MiMo Q8_0 CUDA path matches CPU logits (`max|diff| = 2.19345e-5`) and 10/10 greedy oracle tokens with empty tracked fallback map. Host orchestration/transfers remain (documented limitation).

### I.9 Qwen4

- `Qwen4Transformer` dispatches delta-rule/conv1d/gated RMSNorm/RoPE/gating/SwiGLU/attention and quantized dense/expert slices through shared CUDA backend; bounded quantized cache. QSA indexer beyond top-k 2048 and MTP remain explicit unsupported limitations (not silently approximated). Real 34 GB `qwen4.gguf` CUDA generation produced the same token sequence as CPU (`[11751,13,561,6511]` → `" Paris. The capital"`) with `fallbacks={}`.

### I.10 Quantization and tokenizer

- Added CUDA dispatch for `Q5_K`, `Q2_K`, `Q3_K`, `IQ4_NL` alongside `Q4_K`, `Q6_K`, `Q8_0` using shared kernels and cache. Existing GGUF quant tests (`RemainingArchitectureSupportTest`) cover Q3_K scale and IQ4_NL dequantization.
- Tokenizer parity preserved and verified in `RealModelTokenizerParityTest` (11 configured artifacts) and `LlamaQualityRegressionTest`.

---

## J. CUDA Execution, Kernels, Memory Management and Fallback Handling

### J.1 Shared Runtime Only

No new CUDA context, stream, module, or kernel family was introduced. All CUDA work is inside the existing `CudaBackend`/PTX module mechanism and shared executors. `GpuTransformer` uses one binary with explicit legacy vs extended selection driven by `DenseTransformerLayout`/`DenseTransformerSpec` and detected extended quantization/layout features.

### J.2 Extended Dense Prefill Default

- Standard dense Llama3/Qwen2/Qwen3 keeps the existing verified MMQ-MMA prefill default.
- Extended dense path (`needsExtendedPath` or extended quant weights) defaults to the exact FP16-MMA prefill path (`useMmqMmaEffective=false` unless `-Denr.prefill.mmq.mma.extended=true`) to keep CPU-reference logits tightly aligned across LayerNorm/GeGLU/ReLU²/SWA architectures. This is observable via the property and documented; it is an explicit accuracy choice, not a silent fallback.
- The previous default MMQ-MMA extended run on Nemotron Q4_K_M had `cuda-vs-cpu relRms=0.080179`; with the exact FP16-MMA extended default the same model now measures `relRms=9.7385e-4`, while oracle tokens remain `8045 -> 252327`.

### J.3 New / Extended Kernels

| Kernel | Purpose |
|---|---|
| `row_norm` | RMSNorm/LayerNorm with affine/bias, normalization modes 0/1 |
| `gated_activation` | GeGLU, GELU, SiLU/SwiGLU gated activations |
| `inplace_activation` | In-place activation (GELU/SiLU/ReLU² modes) |
| `add_bias_batch` | Batched bias addition |
| `logit_softcap` | Tanh logit softcap |
| `attention_prefill_ext`, `attention_decode_ext*` | Extended attention with SWA, distinct key/value dimensions, softcap, dynamic decode variants |
| `embedding_q8_0_split*`, `gemv_q5_k*`, `embedding_q5_k*`, `gemv_extra_*`, `embedding_extra_*` | Quantized embedding/GEMV for Q8_0 split, Q5_K, Q2_K, Q3_K, IQ4_NL |
| `mamba2_conv_batch`, `mamba2_scan_batch`, `mamba2_group_norm` | Mamba2 hybrid sequence mixer |

### J.4 Pinned Weight Lifetime

Model-level quantized weights owned by `GpuTransformer` are uploaded through `pinnedQuantizedWeightDevicePtr`; the LRU cache marks them pinned and `evictOldestWeight` skips pinned entries. This prevents stale device pointers when memory pressure shrinks the cache. Allocation failure remains an explicit `IllegalStateException` OOM; tests assert session release and VRAM accounting returns to the post-warm baseline.

### J.5 Fallback Policy

- No silent CPU or Ollama fallback exists.
- `GpuTransformer.fallbackReason()` / `ModelInstance.fusedFallbackReason()` expose non-fused decisions.
- DeepSeek V1 intentionally uses the shared non-fused `Transformer` path on the CUDA backend with explicit reason; MoE is not falsely claimed as fused.
- Real CUDA tests assert `cpuFallbackCounts().isEmpty()` (and `MiMoCudaOracleTest` asserts empty hybrid fallback map).
- Unsupported/blocked architectures are explicit loader/adapter errors or documented unavailable artifacts, not fabricated support.

---

## K. Real-Model Verification Results

All gated real-model tests were executed with Java 25 against real GGUF artifacts and independent `llama.cpp` greedy-token oracles. Dense-family and Qwen real-model tests also compare against CPU reference logits and batched-vs-sequential execution.

### K.1 Dense Extended CUDA Results

| Family | Artifact (quant) | Load / VRAM | Prefill | Decode | Oracle greedy tokens | CUDA vs CPU maxAbs / relRms | Batch vs seq maxDiff / relRms | Result |
|---|---|---:|---:|---:|---|---|---|---|
| Gemma | `gemma-2b-it.Q4_K_M.gguf` (Q4_K_M) | 1150.7 ms / 1555.7 MB | 34.7 ms (172.71 tok/s) | 3.9 ms (259.69 tok/s) | `7127 -> 235265` | `1.844e-2 / 1.4414e-4` | `4.004e-1 / 4.060e-3` | **PASS** |
| Gemma2 | `gemma-2-2b-it-Q4_K_M.gguf` (Q4_K_M) | 1161.8 ms / 1624.4 MB | 38.2 ms (157.16 tok/s) | 5.7 ms (174.21 tok/s) | `235292 -> 109` | `5.7793e-3 / 1.8526e-4` | `3.038e-1 / 8.219e-3` | **PASS** |
| Gemma3 | `gemma-3-270m-it-Q8_0.gguf` (Q8_0) | 640.4 ms / 287.1 MB | 12.4 ms (485.82 tok/s) | 5.0 ms (200.55 tok/s) | `9079 -> 236761` | `3.2425e-5 / 9.5605e-7` | `2.480e-5 / 9.662e-7` | **PASS** |
| Phi2 | `phi-2.Q4_K_M.gguf` (Q4_K_M) | 1541.2 ms / 1706.3 MB | 45.6 ms (109.54 tok/s) | 6.4 ms (157.41 tok/s) | `6342 -> 13` | `3.6473e-3 / 3.2689e-4` | `5.704e-2 / 4.878e-3` | **PASS** |
| Phi3 | `Phi-3-mini-4k-instruct-Q4_K_M.gguf` (Q4_K_M) | 1743.3 ms / 2281.9 MB | 56.0 ms (107.10 tok/s) | 8.2 ms (122.14 tok/s) | `3681 -> 29889` | `1.0855e-2 / 7.5491e-4` | `5.132e-2 / 2.914e-3` | **PASS** |
| Nemotron | `Minitron-4B-Base-Q4_K_M.gguf` (Q4_K_M) | 2311.7 ms / 2566.9 MB | 45.4 ms (132.02 tok/s) | 6.2 ms (162.54 tok/s) | `8045 -> 252327` | `1.6881e-2 / 9.7385e-4` | `1.074e-1 / 9.396e-3` | **PASS** |
| Qwen3-0.6B | `Qwen3-0.6B-Q4_K_M.gguf` (Q4_K_M) | 713.8 ms / 393.7 MB | 30.9 ms (161.89 tok/s) | 7.4 ms (135.09 tok/s) | `12095 -> 13` | `1.4197e-2 / 8.2368e-4` | `1.262e-1 / 8.846e-3` | **PASS** |
| Qwen3-8B | `Qwen3-8B.Q2_K.gguf` (Q2_K/Q3_K/Q6_K) | 2068.7 ms / 3124.3 MB | 84.4 ms (59.25 tok/s) | 20.1 ms (49.67 tok/s) | `12095 -> 13` | `1.0839e-2 / 4.8222e-4` | `2.081e-1 / 1.039e-2` | **PASS** |

Every dense case asserted finite logits, greedy token match, CPU-reference agreement, batched-vs-sequential agreement, greedy fast-path agreement, empty `cpuFallbackCounts()`, session count/device bytes release, and VRAM return to the post-warm baseline. Logs: `logs/{gemmaCuda,gemma2Cuda,gemma3Cuda,phi2Cuda,phi3Cuda,nemotronCuda,qwen3SmallCuda,qwen3Small8BCuda}.log`.

### K.2 Standard Llama / Qwen CUDA Regression

| Test / artifact | Result | Details |
|---|---|---|
| `LlamaQualityRegressionTest` — `Llama-3.2-3B-Instruct-Q4_K_M.gguf` | **PASS** 2/2 | llama-bpe numeric tokenization exact (`2023→[2366,18]`, `2026→[2366,21]`, `2749→[16590,24]`, `COBALT-2749→[8445,33,36930,12,16590,24]`); 1053-token CUDA prompt answered `COBALT-2749` |
| `QwenRealModelCudaTest#qwen2FusedPrefillDecodeAndLayout` — `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` | **PASS** | Fused GPU path; prefill vs seq relRms `0.034000` (argmax `12095`); decode steps relRms `0.027849`, `0.030721`, `0.030040`, `0.024778` with argmax `13,576,6722,315`; KV-growth relRms `0.036233`; concurrent sessions deterministic; cancellation, reload and VRAM reclamation PASS |
| `QwenRealModelCudaTest#qwen3FusedPrefillDecodeAndLayout` — `Qwen3-8B.Q2_K.gguf` | **PASS** | Fused GPU path; prefill vs seq relRms `0.010395` (argmax `12095`); decode steps relRms `0.001141`, `0.001558`, `0.002505`, `0.002276` with argmax `13,2160,279,5114`; KV-growth relRms `0.008151` (argmax `12095`); lifecycle assertions PASS |

Logs: `logs/llamaQualityRegression.log`, `logs/qwen2CudaReal.log`, `logs/qwen3CudaReal.log`.

### K.3 MoE / Hybrid / Qwen4 CUDA Real-Model Results

| Architecture | Artifact | Test result | Exact observations |
|---|---|---|---|
| DeepSeek V1 | `deepseek-moe-16b-base-q2_k.gguf` | **PASS** | GPU prefill `11369.1 ms`, first `8913`; GPU decode `191.4 ms`, second `11`; CPU prefill `24838.9 ms`, first `8913`; CUDA vs CPU maxAbs `2.0027e-5`, relRms `5.3732e-7`; `cpuFallbackCounts()` empty |
| Nemotron-H | `nvidia_Nemotron-H-8B-Reasoning-128K-Q2_K.gguf` | **PASS** | GPU prefill `7486.7 ms`, first `6993`; GPU decode `60.2 ms`, second `1046`; CUDA vs CPU maxAbs `2.5749e-5`, relRms `1.7190e-6`; reset determinism `assertArrayEquals(..., 1e-3f)` PASS |
| MiMo / Qwen35 | `MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf` | **PASS** | `MiMoCudaPathTest`: CUDA first `248068`, prefill `16170 ms`, CUDA vs CPU max logit diff `2.193450927734375E-5`; `MiMoCudaOracleTest`: prefill `14462 ms`, 10/10 greedy tokens exact, tracked fallback map empty |
| Qwen4 | `qwen4.gguf` | **PASS** | `Qwen4CudaGenerationTest`: elapsed `35.26 s`, generated `[11751,13,561,6511]`, text `" Paris. The capital"`, `fallbacks={}` |
| Qwen4 CPU regression | `qwen4.gguf` | **PASS** | `Qwen4RuntimeTest` `52.62 s`: `[11751,13,561,6511]` `" Paris. The capital"`; `Qwen4GenerationTest` `45.76 s`: same; `Qwen4LoadTest`, `Qwen4TokenizerParityTest` PASS |

Logs: `logs/deepseekV1Cuda.log`, `logs/nemotronHCuda.log`, `logs/mimoCudaPath.log`, `logs/mimoCudaOracle.log`, `logs/qwen4_cuda_generation.log`, `logs/qwen4_regression.log`.

### K.4 CPU Reference and Tokenizer Verification

- Gated `real_model_tests.log`: **15/15 PASS**:
  - `DenseFamilyRealModelTest` (10 tests) — Gemma, Gemma2, Gemma3, Phi2, Phi3, Nemotron, DeepSeek V1, Nemotron-H, Llama3, Qwen2, Qwen3 configured artifacts; incremental vs fresh max diff `6e-6` to `8.011e-5`.
  - `NemotronHRealModelTest` (1) — CPU reference, oracle, reset determinism.
  - `RealModelTokenizerParityTest` (1) — exact token IDs and decoded strings vs `llama.cpp` for 11 configured artifacts.
  - `NewArchitectureRuntimeTest` (3) — `EnrRuntime` CPU integration: Gemma3/Phi2/Nemotron-H executor selection, generation `9079 -> Paris`, `6342 -> Paris`, `6993 -> Paris`, `vramBytes == 0` on CPU.
- `Qwen4RuntimeTest`, `Qwen4TokenizerParityTest`, `Qwen4LoadTest`, `Qwen4GenerationTest` passed with `qwen4.gguf`.

### K.5 Artifact Checksums (SHA-256)

| Artifact | SHA-256 |
|---|---|
| `gemma-2b-it.Q4_K_M.gguf` | `f551e32944bb95f79ff69f45271cb4f885b75b4b933dd547c69ba013688133ff` |
| `gemma-3-270m-it-Q8_0.gguf` | `d156a5159f2f79c1b1d53c7c1cc20f1ff28ab8d00f17a292620aad13399b9698` |
| `Minitron-4B-Base-Q4_K_M.gguf` | `d9ce641918a5d410e2eeaf964c11810b766190d9b520357c47a998151bdad368` |
| `phi-2.Q4_K_M.gguf` | `324356668fa5ba9f4135de348447bb2bbe2467eaa1b8fcfb53719de62fbd2499` |
| `Phi-3-mini-4k-instruct-Q4_K_M.gguf` | `28a89b4ddb5766355f24e362ae4078b4c35b9ca9568df5fc9e6d9aeee4dee834` |
| `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` | `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e` |
| `Qwen3-0.6B-Q4_K_M.gguf` | `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a` |
| `MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf` | `c97c89c47c99b41bada8544236693deb8f40e2bc4979daf14a9acd9b153c787b` |
| `qwen4.gguf` | `daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5` |
| `gemma-2-2b-it-Q4_K_M.gguf` | `e0aee85060f168f0f2d8473d7ea41ce2f3230c1bc1374847505ea599288a7787` |
| `nvidia_Nemotron-H-8B-Reasoning-128K-Q2_K.gguf` | `dcd51eba859f78de0544405cdf8d2ce67aa8fb106effbfdb829d7888065c6edd` |
| `deepseek-moe-16b-base-q2_k.gguf` | `7137332d0c772429e26cddbb54ef0e0c76f98d872472817e98687b567116fa13` |
| `Qwen3-8B.Q2_K.gguf` | `a075639b8c4f04d5d1243d10285001fe932233cf2c06ee23863c3bfb4b5e3a26` |
| `Llama-3.2-3B-Instruct-Q4_K_M.gguf` | `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff` |

Additional prior-wave checksums for Q2_K artifacts (`gemma-2b-it.Q2_K`, `phi-2.Q2_K`, `Phi-3-mini-4k-instruct-q4`, `Minitron-4B-Base-Q2_K`, `qwen2.5-0.5b-instruct-q4_k_m`) remain recorded in `ENR_REMAINING_ARCHITECTURES_IMPLEMENTATION_REPORT.md`.

---

## L. Numerical Correctness

### L.1 Direct Kernel Numerical Tests

`DenseExtensionKernelsTest` (6 tests) and `Mamba2CudaTest` (1 test) passed:

| Kernel test | Observed max absolute difference vs reference |
|---|---:|
| Q5_K warp / batch / embedding | `2.098e-5` / `3.433e-5` / `0.0` |
| Q2_K warp / batch / embedding | `5.960e-7` / `8.047e-7` / `0.0` |
| Q3_K warp / batch / embedding | `1.311e-6` / `3.576e-6` / `0.0` |
| `row_norm` RMSNorm / LayerNorm modes | `0.0` / `0.0` |
| `gated_activation` modes 0/1/2 | `3.072e-8` / `8.491e-8` / `5.034e-8` |
| `inplace_activation` modes 0/1/2 | `6.163e-8` / `1.146e-7` / `0.0` |
| `logit_softcap` | `1.280e-7` |
| `attention_prefill_ext` / `attention_decode_ext` | `5.960e-8` / `4.470e-8` |
| Mamba2 CUDA scan / token-carry | `1.192e-7` / `1.192e-7` |

Log: `logs/denseExtensionKernels.log`. The `CudaBackendTest` suite additionally verified core matmul, norm, softmax, attention, Q8_0 dispatch boundaries, MMA tolerance and determinism; `CudaHybridKernelTest` verified delta-rule, conv1d, RoPE-half and sigmoid-mul CUDA kernels against CPU (`logs/cudaModuleTests.log`).

### L.2 Real-Model Numerical Agreement

- Dense extended CUDA vs CPU relRms ranged from `9.5605e-7` (Gemma3 Q8_0) to `9.7385e-4` (Nemotron Q4_K_M); all CPU/GPU and batch/sequence argmax values matched.
- Batch-vs-sequential GPU relRms ranged from `9.662e-7` (Gemma3) to `1.039e-2` (Qwen3-8B Q2_K); all argmax values matched within test tolerances.
- Qwen2.5-1.5B and Qwen3-8B real fused tests passed all decode steps, KV-growth and concurrent-session determinism assertions.
- DeepSeek V1 CUDA vs CPU relRms `5.3732e-7`; Nemotron-H CUDA vs CPU relRms `1.7190e-6`; MiMo CUDA vs CPU max logit diff `2.19345e-5`; Qwen4 CUDA generated identical tokens/text to CPU with empty fallbacks.
- No numerical tolerance was weakened in existing assertions; new real tests use `relRms < 0.02` and `maxDiff <= 0.08*maxAbs + 0.5` for dense extended, existing `relRms < 0.06` for Qwen real-model, `relRms < 5e-2` for DeepSeek/Nemotron-H real tests, and `maxDiff < 1e-2` for MiMo path.

### L.3 CPU Reference Tests

`DenseExtensionsReferenceTest`, `Mimo2ReferenceTest`, `DeepSeekV1ReferenceTest`, `NemotronHReferenceTest`, `Mamba2Test`, `MoeRoutingTest`, `RemainingArchitectureSupportTest` all passed in the full Maven reactor (including this wave's rerun). They cover:
- Gemma/Phi/Nemotron norm/activation/residual/SWA/softcap semantics;
- Phi2 LayerNorm/parallel residual/GELU, Phi3 fused QKV/gate-up;
- Gemma2 post-norm/SWA/softcap, Gemma3 Q/K norm/post-norm/final softcap, Gemma1 scaled embedding/GeGLU;
- MiMo2 SWA/sinks/value scale/per-layer KV/fused QKV/sigmoid MoE/incremental parity;
- DeepSeek V1 dense lead/softmax MoE/shared gated expert/incremental parity;
- Nemotron-H Mamba2/NoPE/ReLU² dense/latent MoE/shared expert/descriptor/planner;
- Mamba2 prefill vs token-by-token carry and scan reference;
- MoE softmax/sigmoid routing, selection-only bias, group masking and scaling.

---

## M. Performance

### M.1 Measurements Present

All timings below are single-run measurements from gated real-model tests, taken while external Ollama/benchmark workloads occupied varying portions of the 16 GB GPU. They are indicative, not controlled microbenchmarks.

| Family / model | GPU prefill | GPU decode / generation | Notes |
|---|---:|---:|---|
| Gemma 2B Q4_K_M | 34.7 ms | 3.9 ms/token | 6-token prompt; 172.71 prefill tok/s |
| Gemma2 2B Q4_K_M | 38.2 ms | 5.7 ms/token | 6-token prompt; 157.16 prefill tok/s |
| Gemma3 270M Q8_0 | 12.4 ms | 5.0 ms/token | 6-token prompt; 485.82 prefill tok/s |
| Phi2 2.7B Q4_K_M | 45.6 ms | 6.4 ms/token | 5-token prompt; 109.54 prefill tok/s |
| Phi3-mini 3.8B Q4_K_M | 56.0 ms | 8.2 ms/token | 6-token prompt; 107.10 prefill tok/s |
| Minitron 4B Q4_K_M | 45.4 ms | 6.2 ms/token | 6-token prompt; 132.02 prefill tok/s |
| Qwen3-0.6B Q4_K_M | 30.9 ms | 7.4 ms/token | 5-token prompt; 161.89 prefill tok/s |
| Qwen3-8B Q2_K | 84.4 ms | 20.1 ms/token | 5-token prompt; extended quant path |
| Nemotron-H 8B Q2_K | 7486.7 ms | 60.2 ms/token | 6-token prompt; shared per-op CUDA backend, host orchestration remains |
| DeepSeek V1 16B Q2_K | 11369.1 ms | 191.4 ms/token | 6-token prompt; same-artifact CPU reference prefill `24838.9 ms` under constrained VRAM; MoE cache-thrash limited |
| MiMo V2.6 9B Q8_0 | 16170 ms (Path) / 14462 ms (Oracle) | — (10-step greedy total in oracle) | Cold-start dominated by host GGUF materialization; prior profiling measured ~65 ms/forward warm GPU kernel time |
| Qwen4 34 GB | 35.26 s total CUDA generation | 4 tokens generated | Bounded VRAM cache; prior profiling peak ~4.18 GB; host file 34 GB |

### M.2 Performance Notes and Limitations

- No controlled performance comparison against `llama.cpp` was performed in this wave. The GPU timings are real-model end-to-end test timings and are affected by external benchmark contention and cold host GGUF reads.
- DeepSeek V1/MiMo/Qwen4 use bounded host/device weight caches and per-op host orchestration in places; performance under low free VRAM is dominated by cache eviction/re-upload and host transfers rather than kernel throughput.
- Dense extended path intentionally defaults to exact FP16-MMA prefill for numerical fidelity; `-Denr.prefill.mmq.mma.extended=true` remains available for opt-in slower/approximate MMQ-MMA comparison.
- No regression was observed in standard Llama/Qwen/Qwen4 paths in the full Maven reactor; standard dense prefill MMQ-MMA default is unchanged.

---

## N. Regression Results, Limitations and Future Extensibility

### N.1 Test Execution Results

All commands run with `JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64`:

1. **Clean build/install (skip tests):** `mvn -q clean install -DskipTests` — **PASS** (`logs/clean_install.log`).
2. **Non-CUDA affected modules:** `mvn -q -pl enr-core,enr-model-loader,enr-tokenizer,enr-compute,enr-compute-cpu,enr-inference,enr-runtime,enr-manager,enr-server,enr-java-api,enr-cli test` — **PASS**: `enr-model-loader` 40 run/0 fail; `enr-tokenizer` 16/0; `enr-compute-cpu` 19/0; `enr-inference` 63/0 (8 skipped); `enr-runtime` 15/0 (`logs/noncuda_modules_tests.log`).
3. **`enr-tests` excluding GPU-heavy:** `mvn -q -pl enr-tests test -Dtest='!GemvBandwidthTest,!MmqMmaNumericalTest'` — **PASS**: 428 run, 0 failures, 0 errors, 90 skipped (`logs/enr_tests_excluding_gpu_heavy.log`).
4. **CUDA module tests:** `mvn -q -pl enr-compute-cuda test -Dtest='CudaContextLifecycleTest,CudaHybridKernelTest,CudaBackendTest'` — **PASS**: 22 run, 0 failures, 0 errors (`logs/cudaModuleTests.log`; `CudaBackendTest` 16/16, `CudaContextLifecycleTest` 2/2, `CudaHybridKernelTest` 4/4), including under ~4.6 GB free VRAM.
5. **Dense/hybrid kernel tests:** `mvn -q -pl enr-tests test -Dtest='DenseExtensionKernelsTest,Mamba2CudaTest'` — **PASS**: 7 tests, 0 failures/errors (`logs/denseExtensionKernels.log`).
6. **Gated real-model CPU suite:** `DenseFamilyRealModelTest,NemotronHRealModelTest,RealModelTokenizerParityTest,NewArchitectureRuntimeTest` with 11 configured artifacts — **PASS**: 15 run, 0 failures/errors (`logs/real_model_tests.log`).
7. **Qwen4 regression:** CPU tests `Qwen4RuntimeTest,Qwen4TokenizerParityTest,Qwen4LoadTest,Qwen4GenerationTest` — **PASS** 4/4; CUDA `Qwen4CudaGenerationTest` — **PASS** 1/1 with `fallbacks={}` (`logs/qwen4_regression.log`, `logs/qwen4_cuda_generation.log`).
8. **Real-model CUDA cases:** `DenseFamilyCudaTest` 8 cases (7 properties + Qwen3-8B Q2_K rerun), `QwenRealModelCudaTest` 2, `NemotronHRealModelCudaTest` 1, `DeepSeekV1RealModelCudaTest` 1, `MiMoCudaPathTest` 1, `MiMoCudaOracleTest` 1, `LlamaQualityRegressionTest` 2, `Qwen4CudaGenerationTest` 1 — all **PASS** after transient external-VRAM retries.
9. **Full Maven reactor:** `mvn -q test` — **PASS**: 605 tests, 0 failures, 0 errors, 98 skipped; per module `enr-compute-cpu` 19, `enr-compute-cuda` 22, `enr-inference` 63 (8 skipped), `enr-model-loader` 40, `enr-runtime` 15, `enr-tests` 430 (90 skipped), `enr-tokenizer` 16 (`logs/full_reactor_test.log`).

The 98 skipped tests are property-gated model tests not supplied properties in the default reactor; the gated real-model suite above ran the relevant architecture tests explicitly.

### N.2 Limitations and Unresolved Issues

- **External VRAM contention:** `/tmp/evo-llm-benchmark/phase2/run_test.py` and Ollama `llama-server` repeatedly held up to ~14.5 GB of the 16 GB GPU. No external process was killed, per safety rules. Several GPU attempts failed temporarily with `cuMemAlloc failed: 2` and were retried; all final recorded GPU runs passed, but timings and cache behavior are affected by contention.
- **MiMo2 real-model verification:** blocked by artifact availability (smallest published MiMo-V2-Flash GGUF ~77 GB TQ1_0). Reference/spec/planner tests pass.
- **Nemotron-H MoE real-model verification:** blocked by artifact availability (31B/120B class only). Shared Mamba2 CUDA and MoE primitives are verified through real Nemotron-H and DeepSeek V1; full hybrid MoE real model not run.
- **PhiMoE real-model verification:** blocked by unavailable 41B-class artifact; descriptor/planner and shared MoE primitives only.
- **DeepSeek2 real-model verification:** blocked by no local split-layout artifact; existing synthetic MLA/MoE CUDA tests pass.
- **Mistral/StableLM/Yi/InternLM2 real-model verification:** blocked by no local real GGUF artifacts; shared Llama-layout CUDA compatibility path preserved and exercised through Llama/Qwen regressions.
- **EVO/StripedHyena:** unsupported/blocked; no implementation in inspected `llama.cpp` sources and no artifact.
- **Unsupported variants:** `gemma3n`, `gemma4`, `gemma-embedding`, `deepseek2-ocr`, `deepseek32`, `deepseek4`, `deepseek41`, `mistral3` remain unsupported/not selected.
- **DeepSeek V1 execution shape:** intentionally runs through the shared non-fused Transformer per-op CUDA path (explicit `fallbackReason`), not a fused MoE CUDA graph; performance is cache-thrash limited under low free VRAM.
- **Hybrid execution shape:** MiMo/Qwen35 `HybridTransformer` still performs per-op host orchestration and transfers; a persistent device-resident hybrid graph is future work. Qwen4 per-token forward, bounded cache eviction, QSA indexer >2048 and MTP limitations remain documented.
- **Timing validity:** GPU timings are single-run and not controlled benchmark measurements; CPU baselines in earlier reports used different artifacts for some families. No claim of exact speedup is made.
- **Generated PTX whitespace:** `git diff --check` reports trailing whitespace on generated PTX lines emitted by `nvcc`; this is benign generated artifact formatting, not a source change.

### N.3 Future Extensibility

1. Add new families by implementing an `ArchitectureAdapter` and registering it in `ArchitectureRegistry`, reusing `DenseTransformerLayout` factories and typed `DenseTransformerSpec`/`DenseMoeSpec`.
2. Add model metadata fields in `GgufReader`/`Architecture` and validate via `ExecutionPlanner`.
3. Extend CUDA execution only in the existing `CudaBackend`/shared kernel modules; keep legacy and extended dense paths in the single `GpuTransformer` lifecycle.
4. Extend quantized dispatch for additional GGML block formats in `CudaBackend` without creating parallel caches.
5. Add gated real-model tests with independent `llama.cpp` oracle tokens, CPU reference comparison and explicit artifact-blocked labels.
6. Future hybrid optimization should introduce persistent device-resident graphs without weakening explicit fallback diagnostics or session/VRAM lifecycle guarantees.

---

## Manual Verification Instructions

From `/home/petr/git/enr-221126` with Java 25:

```bash
# Clean build
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q clean install -DskipTests

# Full reactor tests
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q test

# CUDA module tests
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q -pl enr-compute-cuda test \
  -Dtest='CudaContextLifecycleTest,CudaHybridKernelTest,CudaBackendTest'

# Kernel numerical tests
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q -pl enr-tests test \
  -Dtest='DenseExtensionKernelsTest,Mamba2CudaTest' -Dsurefire.failIfNoSpecifiedTests=false

# Dense extended real-model CUDA (one case per property; all seven properties can be supplied together)
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q -pl enr-tests test \
  -Dtest='DenseFamilyCudaTest' -Dsurefire.failIfNoSpecifiedTests=false \
  -Denr.gemma.cuda.path=/home/petr/.enr/models/cuda-verify/gemma-2b-it.Q4_K_M.gguf \
  -Denr.gemma2.cuda.path=/home/petr/.enr/models/verify-arch/gemma-2-2b-it-Q4_K_M.gguf \
  -Denr.gemma3.cuda.path=/home/petr/.enr/models/cuda-verify/gemma-3-270m-it-Q8_0.gguf \
  -Denr.phi2.cuda.path=/home/petr/.enr/models/cuda-verify/phi-2.Q4_K_M.gguf \
  -Denr.phi3.cuda.path=/home/petr/.enr/models/cuda-verify/Phi-3-mini-4k-instruct-Q4_K_M.gguf \
  -Denr.nemotron.cuda.path=/home/petr/.enr/models/cuda-verify/Minitron-4B-Base-Q4_K_M.gguf \
  -Denr.qwen3.small.cuda.path=/home/petr/.enr/models/cuda-verify/Qwen3-0.6B-Q4_K_M.gguf

# Qwen2/Qwen3 real-model CUDA regression
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q -pl enr-tests test \
  -Dtest='QwenRealModelCudaTest' -Dsurefire.failIfNoSpecifiedTests=false \
  -Denr.qwen2.model.path=/home/petr/.enr/models/cuda-verify/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf \
  -Denr.qwen3.model.path=/home/petr/Downloads/evo/Qwen3-8B.Q2_K.gguf

# Llama regression
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q -pl enr-tests test \
  -Dtest='LlamaQualityRegressionTest' -Dsurefire.failIfNoSpecifiedTests=false \
  -Denr.model.path=/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf

# DeepSeek V1 and Nemotron-H real-model CUDA
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q -pl enr-tests test \
  -Dtest='DeepSeekV1RealModelCudaTest,NemotronHRealModelCudaTest' -Dsurefire.failIfNoSpecifiedTests=false \
  -Denr.deepseekv1.cuda.path=/home/petr/.enr/models/verify-arch/deepseek-moe-16b-base-q2_k.gguf \
  -Denr.nemotronh.cuda.path=/home/petr/.enr/models/verify-arch/nvidia_Nemotron-H-8B-Reasoning-128K-Q2_K.gguf

# MiMo/Qwen35 CUDA
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q -pl enr-tests test \
  -Dtest='MiMoCudaPathTest,MiMoCudaOracleTest' -Dsurefire.failIfNoSpecifiedTests=false \
  -Denr.mimo.path=/home/petr/.enr/models/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf

# Qwen4 regression and CUDA generation
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q -pl enr-tests test \
  -Dtest='Qwen4RuntimeTest,Qwen4TokenizerParityTest,Qwen4LoadTest,Qwen4GenerationTest,Qwen4CudaGenerationTest' \
  -Dsurefire.failIfNoSpecifiedTests=false \
  -Denr.qwen4.path=/home/petr/.enr/models/qwen4/qwen4.gguf

# Gated real-model CPU suite
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q -pl enr-tests test \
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
```

**Note:** real-model CUDA tests require free GPU VRAM. Under external Ollama/benchmark contention, retry when free VRAM is sufficient; tests assert no silent fallback and expose OOM explicitly. Do not terminate external processes.

---

## Final Implementation Status

**IMPLEMENTED and REAL-MODEL VERIFIED on CUDA for 13 architecture families:** `llama`, `qwen2`, `qwen3`, `qwen4exp`, `qwen35` (MiMo), `gemma`, `gemma2`, `gemma3`, `phi2`, `phi3`, `nemotron`, `deepseek` (V1), `nemotron_h`.

**KERNEL / UNIT / REACTOR VERIFICATION PASS:** 7 direct dense/hybrid kernel tests, 22 CUDA module tests, 15 gated CPU real-model tests, Qwen4 CPU/CUDA regressions, Llama/Qwen real-model CUDA tests, and full Maven reactor **605 tests, 0 failures, 0 errors, 98 skipped**.

**PARTIAL / BLOCKED (explicit):** `mimo2`, `nemotron_h_moe`, `phimoe`, `deepseek2` (artifact unavailable / synthetic-or-primitives verification only); `mistral`, `stablelm`, `yi`, `internlm2` (no local artifacts, shared standard layout preserved); `EVO/StripedHyena` (unsupported/blocked); unsupported variants `gemma3n`, `gemma4`, `gemma-embedding`, `deepseek2-ocr`, `deepseek32`, `deepseek4`, `deepseek41`, `mistral3`.

All changes remain uncommitted in `/home/petr/git/enr-221126`; no Git mutations, commits, or pushes were performed. Existing dirty changes were preserved.
