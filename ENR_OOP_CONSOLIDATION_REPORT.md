# ENR OOP Architecture Consolidation Report

**Date:** 2026-12-20  
**Repository:** `/home/petr/git/enr-221126`  
**Baseline:** 13 real-model CUDA-verified families, 608-test stabilization baseline preserved  
**Companion JSON:** `ENR_OOP_CONSOLIDATION_REPORT.json`  
**Evidence:** `ENR_OOP_CONSOLIDATION_EVIDENCE_2026-12-20/logs/`  
**New adapter guide:** `docs/ENR-NEW-ADAPTER-GUIDE.md`

---

## 1. Executive Summary

This task consolidated the shared architecture infrastructure so concrete adapters implement only genuine identity, metadata interpretation, layout/spec configuration and mathematical differences. The shared runtime and baseline behavior were preserved; no new inference engine, CUDA backend, manager, KV lifecycle or duplicate architecture engine was introduced.

### Key Results

- Added `AbstractDenseTransformerAdapter` template base (`buildSpec(Architecture)`), with `AbstractStandardTransformerAdapter` now extending it.
- Added `ArchitectureAdapter.SupportStatus` (`EXPERIMENTAL`, `PARTIAL`, `VERIFIED`, `UNSUPPORTED`), independent of adapter registration, exposed through `ArchitectureRegistry.supportStatus(...)`, `supportsExecutor(...)` and `ExecutionPlan.supportStatus()`.
- Added `GgufModelView` typed metadata helpers and array helpers; all built-in adapters now use shared metadata extraction instead of duplicating raw key/default logic.
- Added fluent `DenseTransformerSpec.Builder` and `DenseTransformerLayout.Builder`; refactored all dense adapters/layout factories onto them. Added array-aware value equality to `DenseTransformerSpec`.
- Added `DenseMoeSpec.fromArchitecture(...)` and `ArchitectureDescriptor.moeSpec(...)` shared MoE mapping.
- Consolidated executor duplication:
  - `Transformer.matmulWeight`, `embedTokens`/`embedTokenRow`, `addInPlace`, protected `cpuFallback`/inherited `cpuFallbackCounts`.
  - Reused by `HybridTransformer`, `Qwen4Transformer`, `DeepSeekTransformer`.
  - `HybridOps.sigmoid`/`softplus`/`silu` shared; `MoeBlock.expertSlices` shared by Transformer/Qwen4/DeepSeek.
- `PhiMoeAdapter` now extends `Phi3Adapter`, inheriting Phi-3 layout and fused-QKV capability check.
- `QwenHybrid` gained shared `mlps()`/`describe()` helpers used by `Qwen35Adapter`/`Qwen4ExpAdapter`.
- `GgufReader` now has one `FAMILY_METADATA_PREFIX` map driving both metadata namespace lookup and the supported-family error list.
- `EvoBpeTokenizer` resolves GGUF pre-tokenizer family once into `PreTokenizerMode` enum strategy instead of branching on strings per encode.
- Added `AdapterReuseTest` (7 tests), real-model CPU regression rerun and MiMo CPU oracle rerun; baseline outputs and numerical differences are preserved.

---

## 2. Actual OOP Architecture Diagram

```mermaid
classDiagram
  class ArchitectureAdapter {
    <<interface>>
    +id()
    +recognizes(family)
    +describe(view)
    +executorKind()
    +denseTransformerLayout()
    +denseTransformerSpec()
    +denseTransformerSpec(arch)
    +supportStatus()
  }
  class AbstractDenseTransformerAdapter {
    <<abstract>>
    +denseTransformerSpec()
    +denseTransformerSpec(arch)
    #buildSpec(arch)
  }
  class AbstractStandardTransformerAdapter {
    <<abstract>>
    +describe(view)
    #tokenMixerKind(view, layer)
    #mlpKind(view, layer)
    #normVariant(view)
    #moeSpec(view)
    #ropeSpec(view, family, ropeDim, theta)
    #addRequiredCapabilities(required, view)
  }
  class Llama3Adapter
  class LlamaLayoutAdapter
  class Qwen2Adapter
  class Qwen3Adapter
  class GemmaAdapter
  class Gemma2Adapter
  class Gemma3Adapter
  class Phi2Adapter
  class Phi3Adapter
  class PhiMoeAdapter
  class NemotronAdapter
  class DeepSeekV1Adapter
  class Mimo2Adapter
  class NemotronHAdapter
  class Qwen35Adapter
  class Qwen4ExpAdapter
  class DeepSeekAdapter

  ArchitectureAdapter <|.. AbstractDenseTransformerAdapter
  AbstractDenseTransformerAdapter <|-- AbstractStandardTransformerAdapter
  AbstractStandardTransformerAdapter <|-- Llama3Adapter
  AbstractStandardTransformerAdapter <|-- LlamaLayoutAdapter
  AbstractStandardTransformerAdapter <|-- Qwen2Adapter
  AbstractStandardTransformerAdapter <|-- Qwen3Adapter
  AbstractStandardTransformerAdapter <|-- GemmaAdapter
  AbstractStandardTransformerAdapter <|-- Gemma2Adapter
  AbstractStandardTransformerAdapter <|-- Gemma3Adapter
  AbstractStandardTransformerAdapter <|-- Phi2Adapter
  AbstractStandardTransformerAdapter <|-- Phi3Adapter
  Phi3Adapter <|-- PhiMoeAdapter
  AbstractStandardTransformerAdapter <|-- NemotronAdapter
  AbstractStandardTransformerAdapter <|-- DeepSeekV1Adapter
  AbstractDenseTransformerAdapter <|-- Mimo2Adapter
  AbstractDenseTransformerAdapter <|-- NemotronHAdapter
  ArchitectureAdapter <|.. Qwen35Adapter
  ArchitectureAdapter <|.. Qwen4ExpAdapter
  ArchitectureAdapter <|.. DeepSeekAdapter

  class Transformer {
    +forward()
    #matmulWeight()
    #embedTokens()
    #embedTokenRow()
    #cpuFallback()
    +cpuFallbackCounts()
    #addInPlace()
    #projectLogits()
  }
  class GpuTransformer
  class HybridTransformer
  class NemotronHTransformer
  class Qwen4Transformer
  class DeepSeekTransformer
  Transformer <|-- GpuTransformer
  Transformer <|-- HybridTransformer
  Transformer <|-- NemotronHTransformer
  Transformer <|-- Qwen4Transformer
  Transformer <|-- DeepSeekTransformer
```

```text
ArchitectureAdapter (interface)
├── AbstractDenseTransformerAdapter: denseTransformerSpec()/arch -> buildSpec(arch)
│   ├── AbstractStandardTransformerAdapter: template describe + hooks
│   │   ├── Llama3Adapter, LlamaLayoutAdapter, Qwen2Adapter, Qwen3Adapter
│   │   ├── GemmaAdapter, Gemma2Adapter, Gemma3Adapter
│   │   ├── Phi2Adapter
│   │   ├── Phi3Adapter -> PhiMoeAdapter
│   │   ├── NemotronAdapter
│   │   └── DeepSeekV1Adapter
│   ├── Mimo2Adapter (custom describe, shared spec template)
│   └── NemotronHAdapter (custom describe, shared spec template)
├── Qwen35Adapter (HYBRID; QwenHybrid composition)
├── Qwen4ExpAdapter (QWEN4; QwenHybrid composition)
└── DeepSeekAdapter (DEEPSEEK; MLA custom describe)

Stable shared runtime
EnrRuntime/ModelInstance/ModelManager/SessionManager -> ArchitectureRegistry/ExecutionPlanner
  -> ArchitectureExecutors -> Transformer hierarchy -> ComputeBackend (CPU/CUDA)
```

### Inspected source components

All of the following were inspected before/after modification: all 17 adapter implementations plus `ArchitectureAdapter`, `AbstractDenseTransformerAdapter`, `AbstractStandardTransformerAdapter`, `ArchitectureDescriptor`, `ArchitectureRegistry`, `ExecutionPlan`, `ExecutionPlanner`, `ModelIntrospector`, `RuntimeCapabilities`, `DenseTransformerLayout`, `DenseTransformerSpec`, `DenseMoeSpec`, `GgufModelView`, `QwenHybrid`, and hidden adapter extraction code; executors and shared math `Transformer`, `GpuTransformer`, `HybridTransformer`, `NemotronHTransformer`, `Qwen4Transformer`, `DeepSeekTransformer`, `HybridOps`, `Mamba2`, `GatedDeltaNet`, `HyperConnection`, `QsaIndexer`, `MoeBlock`, `MoeRouting`, `RopeFrequencies`, `KVCache`, `TransformerConfig`; loader/tokenizer `GgufReader`, `Architecture`, `TokenizerInfo`, `EvoBpeTokenizer`; runtime lifecycle `EnrRuntime`/`ModelInstance`/`ModelManager`/`SessionManager`/`ArchitectureExecutors`; CUDA files `CudaBackend`, `prefill_kernels.cu`, `hybrid_kernels.cu`; and test suites in `enr-inference`, `enr-tests`, `enr-compute-cuda`, `enr-model-loader`, `enr-tokenizer`.

Inspected read-only upstream reference: `/home/petr/git/llama.cpp` at `eb25b7263e1604b4382295563f5a924002d6f87c` (model graph, GGUF schema, CUDA kernels). No upstream files were modified.

---

## 3. Adapter Inheritance and Method Inventory

All relationships below were verified from actual source files in `enr-inference/src/main/java/ai/enr/inference/arch`.

| Concrete adapter | Superclass | Directly implements (after consolidation) | Inherited unchanged / shared methods | Shared components / mathematical behavior | llama.cpp reference |
|---|---|---|---|---|---|
| `Llama3Adapter` | `AbstractStandardTransformerAdapter` | `id`, `recognizes`, `supportStatus`, `denseTransformerLayout` | `describe` template, `denseTransformerSpec` template/buildSpec default, default hooks | `DenseTransformerLayout.llama`, `DenseTransformerSpec.standard` | `src/models/llama.cpp`, `src/llama-graph.cpp` |
| `LlamaLayoutAdapter` | `AbstractStandardTransformerAdapter` | `id`, `recognizes`, `supportStatus` | `denseTransformerLayout` from `ArchitectureAdapter` default (`standard()`), `describe`, spec template | canonical layout; shared standard executor | Llama-layout families |
| `Qwen2Adapter` | `AbstractStandardTransformerAdapter` | `id`, `recognizes`, `supportStatus`, `denseTransformerLayout`, `addRequiredCapabilities(ATTENTION_BIAS)` | `describe`, spec template/default, metadata helpers | `DenseTransformerLayout.qwen2` | `src/models/qwen2.cpp` |
| `Qwen3Adapter` | `AbstractStandardTransformerAdapter` | `id`, `recognizes`, `supportStatus`, `denseTransformerLayout`, `addRequiredCapabilities(QK_NORM)` | `describe`, spec template/default, metadata helpers | `DenseTransformerLayout.qwen3` | `src/models/qwen3.cpp` |
| `GemmaAdapter` | `AbstractStandardTransformerAdapter` | `id`, `recognizes`, `denseTransformerLayout`, `buildSpec`, `supportStatus`, `mlpKind(DENSE_GEGLU)`, `addRequiredCapabilities` | `describe`, spec template, metadata helpers | `DenseTransformerLayout.gemma`, `DenseTransformerSpec.builder` | `src/models/gemma.cpp` |
| `Gemma2Adapter` | `AbstractStandardTransformerAdapter` | `id`, `recognizes`, `denseTransformerLayout`, `buildSpec`, `supportStatus`, `mlpKind`, `addRequiredCapabilities`, `spec`, `gemmaAttentionScale` | `describe`, spec template, metadata helpers | layout builder, shared attention-scale helper | `src/models/gemma2.cpp` |
| `Gemma3Adapter` | `AbstractStandardTransformerAdapter` | `id`, `recognizes`, `denseTransformerLayout`, `buildSpec`, `supportStatus`, `mlpKind`, `addRequiredCapabilities` | `describe`, spec template, metadata helpers | layout builder, inherits `Gemma2Adapter.gemmaAttentionScale` | `src/models/gemma3.cpp` |
| `Phi2Adapter` | `AbstractStandardTransformerAdapter` | `id`, `recognizes`, `denseTransformerLayout`, `buildSpec`, `supportStatus`, `normVariant(LAYER_NORM)`, `mlpKind(DENSE_GELU)`, `addRequiredCapabilities` | `describe`, spec template, metadata helpers | layout-derived bias/fused tensor names | `src/models/phi2.cpp` |
| `Phi3Adapter` | `AbstractStandardTransformerAdapter` | `id`, `recognizes`, `denseTransformerLayout`, `buildSpec`, `supportStatus`, `mlpKind(DENSE_SWIGLU_FUSED)`, `addRequiredCapabilities(FUSED_QKV)` | `describe`, spec template, metadata helpers | `DenseTransformerLayout.phi3`; non-final base for PhiMoe | `src/models/phi3.cpp` |
| `PhiMoeAdapter` | `Phi3Adapter` | `id`, `recognizes`, `buildSpec`, `supportStatus(PARTIAL)`, `mlpKind(MOE_TOPK)`, `moeSpec` | Phi3 layout, Phi3 fused-QKV capability, `describe`, spec template, metadata helpers | `DenseMoeSpec.fromArchitecture`, `ArchitectureDescriptor.moeSpec` | `src/models/phimoe.cpp`, `build_moe_ffn` |
| `NemotronAdapter` | `AbstractStandardTransformerAdapter` | `id`, `recognizes`, `denseTransformerLayout`, `buildSpec`, `supportStatus`, `normVariant(LAYER_NORM)`, `mlpKind(DENSE_RELU_SQUARED)` | `describe`, spec template, metadata helpers | layout builder | `src/models/nemotron.cpp` |
| `DeepSeekV1Adapter` | `AbstractStandardTransformerAdapter` | `id`, `recognizes`, `denseTransformerLayout`, `buildSpec`, `supportStatus`, `mlpKind` (leading dense/MoE), `moeSpec`, `addRequiredCapabilities(MOE_TOPK)` | `describe`, spec template, metadata helpers | `DenseMoeSpec.fromArchitecture`, `ArchitectureDescriptor.moeSpec` | `src/models/deepseek.cpp`, `build_moe_ffn` |
| `Mimo2Adapter` | `AbstractDenseTransformerAdapter` | `id`, `recognizes`, `denseTransformerLayout`, `buildSpec`, `supportStatus(PARTIAL)`, `describe` | `denseTransformerSpec()/arch` template | `GgufModelView` helpers, builders, MoE factories | `src/models/mimo2.cpp` |
| `NemotronHAdapter` | `AbstractDenseTransformerAdapter` | `id`, `recognizes`, `executorKind(NEMOTRON_H)`, `denseTransformerLayout`, `buildSpec`, `supportStatus`, `describe` | `denseTransformerSpec()/arch` template | metadata helpers, Mamba2/NoPE/ReLU²/MoE config | `src/models/nemotron-h*.cpp`, `mamba-base.cpp` |
| `Qwen35Adapter` | `ArchitectureAdapter` (direct) | `id`, `recognizes`, `executorKind(HYBRID)`, `describe`, `supportStatus` | interface defaults | `QwenHybrid.parse/mlps/describe`, `hybridMixers` | `src/models/qwen35.cpp`, `qwen3next.cpp` |
| `Qwen4ExpAdapter` | `ArchitectureAdapter` (direct) | `id`, `recognizes`, `executorKind(QWEN4)`, `describe`, `supportStatus` | interface defaults | `QwenHybrid.parse/mlps/describe`, `ArchitectureDescriptor.moeSpec` | pinned local checkout lacks `qwen4exp`; nearest `src/models/qwen35.cpp`, `qwen3next.cpp`; upstream Qwen4 evidence in `ENR_QWEN4_QSA_IMPLEMENTATION_REPORT.md` |
| `DeepSeekAdapter` | `ArchitectureAdapter` (direct) | `id`, `recognizes`, `executorKind(DEEPSEEK)`, `describe`, `supportStatus(PARTIAL)` | interface defaults | typed metadata helpers, shared MoE descriptor helper, MLA split/legacy logic | `src/models/deepseek2.cpp` |

### Shared methods/infrastructure reused by adapters

| Component | Shared method/field | Reused by |
|---|---|---|
| `AbstractDenseTransformerAdapter` | `denseTransformerSpec()`, `denseTransformerSpec(Architecture)`, template `buildSpec(Architecture)` | all 14 dense-spec adapters |
| `AbstractStandardTransformerAdapter` | `describe`, `tokenMixerKind`, `mlpKind`, `normVariant`, `moeSpec`, `ropeSpec`, `addMlpCapabilities`, `addRequiredCapabilities` | Llama3/LlamaLayout/Qwen2/Qwen3/Gemma*/Phi*/Nemotron/DeepSeekV1 |
| `GgufModelView` | `fieldInt/Long/Double/Float`, `intArrayOrScalarField`, `intListField/boolListField`, `tokenizerVocabSize`, `embeddingLength`, `headCount`, `blockCount`, `feedForwardLength`, `contextLength`, `normEps`, `ropeTheta`, `keyLength`, `valueLength`, `ropeDimensionCount`, `nextnPredictLayers`, `ropeFreqScale`, `maxPositive`, `layerValue` | all 17 built-in adapters/hybrid parsing |
| `DenseTransformerLayout.Builder` | `norms`, `attentionProjections`, `ffnProjections`, `biases`, `qkNorm`, `outputWeight`, `neoxRope`, `postNorms`, `fusedAttentionQkv` | layout factories and custom new adapters |
| `DenseTransformerSpec.Builder` | configured fields + standard defaults | Gemma/Gemma2/Gemma3/Phi2/Phi3/PhiMoe/Nemotron/DeepSeekV1/Mimo2/NemotronH |
| `DenseMoeSpec` | `fromArchitecture(...)`, `activation()`, `hasSharedExpert()`, `minRouteWeightSum()` | PhiMoe, DeepSeekV1, Mimo2, NemotronH |
| `ArchitectureDescriptor` | `moeSpec(view, includeShared)`, `moeSpec(view, sharedFfn)`, `hybridMixers` | PhiMoe, DeepSeekV1, Mimo2, NemotronH, Qwen4Exp, DeepSeekAdapter, QwenHybrid |
| `QwenHybrid` | `parse`, `mlps`, `describe` | Qwen35Adapter, Qwen4ExpAdapter |
| `Transformer` | `matmulWeight`, `embedTokens`, `embedTokenRow`, `addInPlace`, `projectLogits`, `cpuFallback` (protected), `cpuFallbackCounts` (inherited) | GpuTransformer, HybridTransformer, Qwen4Transformer, DeepSeekTransformer, NemotronHTransformer |
| `HybridOps` | `rmsNorm`, `layerNorm`, `gelu`, `silu`, `sigmoid`, `softplus`, `swiGlu`, `geGlu`, `reluSquared`, `partialRopeHalf(Freqs)`, `causalDepthwiseConv1d` | Transformer, HybridTransformer, Qwen4Transformer, DeepSeekTransformer, Mamba2, HyperConnection, QsaIndexer |
| `MoeBlock` | `expertSlices`, `routedExperts`, `routedExpertsQuantized`, `sharedExpert` | Transformer.moeFfn, Qwen4Transformer.moe, DeepSeekTransformer.moeFfn |
| `MoeRouting` | `route`, `routeSigmoid`, `topKSoftmax` | Transformer.moeFfn, Qwen4Transformer.moe, DeepSeekTransformer.moeFfn |
| `ArchitectureRegistry` | `find`, `describe`, `recognizes`, `supportStatus`, `supportsExecutor` | ModelIntrospector, ArchitectureExecutors, HybridTransformer.supports, NemotronHTransformer.supports |
| `GgufReader` | `FAMILY_METADATA_PREFIX` / `metadataPrefix` / `supportedFamilies` | loader family handling |
| `EvoBpeTokenizer` | `PreTokenizerMode` strategy enum | Llama/Qwen35/Qwen4 pre-tokenization |
| `TransformerConfig` | `from(Architecture)` | all executors |

---

## 4. Duplicate-Code Analysis (A/B/C/D Classification)

### A — Identical reusable behavior consolidated

1. **Typed GGUF metadata access**: `Mimo2Adapter`/`NemotronHAdapter` duplicated `intArrayOrScalar`, `maxPositive`, `layerValue`; moved to `GgufModelView.intArrayOrScalarField`, static `maxPositive`/`layerValue`. All adapters now use `GgufModelView` typed helpers instead of repeated `f + ".*"` keys/defaults.
2. **Dense spec template duplication**: every dense adapter repeated `denseTransformerSpec()` + `denseTransformerSpec(Architecture)` pairs and positional constructors; consolidated into `AbstractDenseTransformerAdapter.buildSpec(Architecture)` + `DenseTransformerSpec.Builder`. Added array-aware `equals`/`hashCode` to the value record.
3. **Layout constructor duplication**: 9 factory methods repeated 23-positional-argument constructor calls; consolidated with `DenseTransformerLayout.Builder` while preserving every field contract and public constructor.
4. **MoE spec construction**: repeated `new DenseMoeSpec(...)` blocks in PhiMoe/DeepSeekV1/Mimo2/NemotronH replaced by `DenseMoeSpec.fromArchitecture(...)`.
5. **MoE descriptor construction**: repeated `new ArchitectureDescriptor.MoeSpec(...)` blocks replaced by `ArchitectureDescriptor.moeSpec(view, includeShared/sharedFfn)`.
6. **Matmul dispatch**: `Transformer.matmulWeight`, `HybridTransformer.matmul`, `Qwen4Transformer.matmulQ`, `DeepSeekTransformer.linear` all implemented the same quantized-vs-F32 backend dispatch; subclasses now call `matmulWeight`. Qwen4 `matmulQ2` (ignored `outDim`) removed.
7. **Embedding row extraction**: duplicated quantized/F32 embedding lookup loops replaced by shared `Transformer.embedTokens`/`embedTokenRow` used by Hybrid/Qwen4/DeepSeek.
8. **Fallback diagnostics**: duplicate `cpuFallbacks` maps/counters/overrides in Hybrid/Qwen4/DeepSeek removed; shared `Transformer.cpuFallback`/`cpuFallbackCounts` used.
9. **Residual add**: duplicate `addInPlace` in Hybrid/Transformer consolidated in protected static `Transformer.addInPlace`.
10. **Activation math**: duplicate SiLU/softplus/sigmoid expressions consolidated into `HybridOps.silu/sigmoid/softplus` in Transformer/Hybrid/Qwen4/Mamba2/MoeBlock/HyperConnection(silu).
11. **Expert slice extraction**: repeated expert-offset loops in Transformer/Qwen4/DeepSeek consolidated in `MoeBlock.expertSlices`.
12. **Executor-kind registry lookup**: duplicate `supports` logic in HybridTransformer/NemotronHTransformer replaced by `ArchitectureRegistry.supportsExecutor`.

### B — Parameterized behavior consolidated via configuration

1. **Dense architecture differences** remain parameterized by `DenseTransformerSpec` fields (norm, activation, FFN topology, residual mode, scales, softcaps, SWA, MoE, per-layer KV heads); adapters only configure fields.
2. **Dense tensor naming differences** remain parameterized by `DenseTransformerLayout` builder/fields; adapters override only genuine name/schedule differences.
3. **MoE configuration** is parameterized by `DenseMoeSpec.fromArchitecture(...)` arguments (gating, activations, weightsNorm, sharedGated, sharedExpert, leading dense layers).
4. **GGUF metadata defaults/dimension fallbacks** parameterized through `GgufModelView` typed helpers.
5. **Support status** parameterized independently from registration via `SupportStatus`.
6. **Pre-tokenization strategy** parameterized by `EvoBpeTokenizer.PreTokenizerMode`.

### C — Genuinely different mathematical behavior preserved in specialized components

- **DeepSeek2 MLA** (`DeepSeekAdapter` + `DeepSeekTransformer` + `MlaKernels`/`MlaAttention`) remains specialized: low-rank Q/KV, decoupled RoPE/NoPE, split/legacy K/V tensors, MLA decode kernel. Shared descriptor metadata helpers only.
- **Mamba2** (`Mamba2` + `NemotronHTransformer` + hybrid CUDA kernels) remains distinct from **Gated DeltaNet** (`GatedDeltaNet` + `HybridTransformer`/`Qwen4Transformer`); both reuse low-level Norm/conv/RoPE/activation helpers where mathematically equivalent.
- **Qwen4 hyper-connections/PLE/QSA indexer** (`HyperConnection`, `QsaIndexer`, `Qwen4Transformer`) remains specialized; shared `QwenHybrid` metadata/descriptor and `HybridOps` primitives are reused.
- **Full-attention variants** (standard `Transformer.attentionBlock`/custom attention, Hybrid gated attention with M-RoPE, Qwen4 gated GQA/QSA, DeepSeek MLA) remain distinct mathematical implementations.
- **Fused CUDA GpuTransformer path vs generic Java Transformer path** remain distinct execution strategies behind the same adapter contracts; no attempt to collapse kernels into generic loops.

### D — Similar-looking code with different semantics/precision preserved

- **`HyperConnection` float-precision sigmoid/combine** (`1.0f/(1.0f+(float)Math.exp(-x))`, `2.0f/...`) retained to avoid changing Qwen4 rounding; only identical `silu` expression was centralized.
- **`MoeRouting` stable double sigmoid/softmax** retained; routing selection precision is semantically critical.
- **`HybridOps.causalDepthwiseConv1d` double-precision activation accumulation** retained; not replaced with float-cast `HybridOps.silu`.
- **Qwen4 `2.0/(1+exp)` direct double expression** retained.
- **`GgufReader.kvIntScalarOrArray` strict validation** (throws `LoadException`) vs planning-view `GgufModelView.intArrayOrScalarField` (lenient zero defaults for introspection) preserved as different contract boundaries.
- **Standard dense MMQ-MMA/MMVQ CUDA path vs extended exact path** intentionally preserved as separate optimization/precision strategies.

---

## 5. Implemented Refactoring Summary

| File / class | Change |
|---|---|
| `arch/ArchitectureAdapter.java` | Added `SupportStatus` enum and default `supportStatus()` = `EXPERIMENTAL`. |
| `arch/AbstractDenseTransformerAdapter.java` | New template base: `denseTransformerSpec()`/`denseTransformerSpec(Architecture)` delegate to `buildSpec(Architecture)`. |
| `arch/AbstractStandardTransformerAdapter.java` | Extends `AbstractDenseTransformerAdapter`; uses `GgufModelView` helpers for shared dimension/epsilon/RoPE/vocab extraction. |
| `arch/GgufModelView.java` | Added typed field accessors, array/list helpers, `maxPositive`/`layerValue`, `ropeFreqScale`, metadata aliases; removed raw parsing duplication from adapters. |
| `arch/DenseTransformerLayout.java` | Added fluent `Builder`; 9 factories converted to builder overrides; public constructors retained. |
| `arch/DenseTransformerSpec.java` | Added `Builder`; array-aware value `equals`/`hashCode`. |
| `arch/DenseMoeSpec.java` | Added `fromArchitecture(...)` factory. |
| `arch/ArchitectureDescriptor.java` | Added shared `moeSpec(GgufModelView, ...)` helpers. |
| `arch/ArchitectureRegistry.java` | Added `supportStatus(family)` and `supportsExecutor(family, kind)`. |
| `arch/ExecutionPlan.java` / `ExecutionPlanner.java` / `ModelIntrospector.java` | Added `supportStatus` to plan; planner overload; introspector reads adapter status. |
| `arch/QwenHybrid.java` | Added `mlps`/`describe` shared methods; uses typed metadata helpers. |
| `arch/GemmaAdapter/2/3` | Migrated to `buildSpec` + builder + metadata helpers + support status; shared `gemmaAttentionScale`. |
| `arch/Phi2Adapter`, `Phi3Adapter`, `PhiMoeAdapter` | Migrated to `buildSpec` + builder + layout-derived tensor capability names; `PhiMoeAdapter extends Phi3Adapter` inherits layout and fused-QKV capability. |
| `arch/NemotronAdapter`, `DeepSeekV1Adapter` | Migrated to `buildSpec` + builder + MoE factories + metadata helpers. |
| `arch/Mimo2Adapter`, `NemotronHAdapter` | Now extend `AbstractDenseTransformerAdapter`; custom `describe` uses shared metadata/array/MoE helpers; removed duplicated parser helpers. |
| `arch/Qwen35Adapter`, `Qwen4ExpAdapter`, `DeepSeekAdapter` | Use `QwenHybrid`/typed metadata/shared MoE descriptor helpers; explicit support statuses. |
| `Transformer.java` | Added shared `embedTokenRow`, `addInPlace`, protected `cpuFallback`; MoE routing path uses `MoeBlock.expertSlices`; activation fallback uses `HybridOps.silu`. |
| `HybridTransformer.java` | Removed duplicate embed/matmul/sigmoid/softplus/addInPlace/fallback counter logic; uses `Transformer`/`HybridOps` helpers and `ArchitectureRegistry.supportsExecutor`. |
| `Qwen4Transformer.java` | Uses `Transformer.matmulWeight`, `embedTokenRow`, inherited fallback counters, `HybridOps` activation helpers, `MoeBlock.expertSlices`; removed `matmulQ2`/softplus duplicate. |
| `DeepSeekTransformer.java` | Uses `Transformer.matmulWeight`, `embedTokenRow`, inherited fallback counters, `MoeBlock.expertSlices`, `HybridOps.swiGlu`. |
| `HybridOps.java` | Added shared `sigmoid`, `softplus`, `silu`; reused by swiGlu/siluInPlace. |
| `MoeBlock.java` | Added `expertSlices`; reusable `HybridOps` activation helpers. |
| `Mamba2.java` | `softplus` delegates to `HybridOps.softplus`; SiLU uses `HybridOps.silu`. |
| `HyperConnection.java` | Silu delegates to `HybridOps.silu`; float-specific sigmoid/combine retained as documented exception. |
| `EvoBpeTokenizer.java` | Added `PreTokenizerMode` enum strategy; constructor resolves metadata string once; encode switches enum. |
| `GgufReader.java` | Added single `FAMILY_METADATA_PREFIX` map driving namespace lookup and supported family list. |
| `docs/ENR-NEW-ADAPTER-GUIDE.md` | New practical adapter development guide with worked example and isolation rules. |
| `AdapterReuseTest.java` | New 7-test suite for shared hierarchy, support status, builders, metadata helpers and minimal new adapter. |

Net adapter-specific line reduction examples: `Mimo2Adapter` 182→129, `NemotronHAdapter` 206→146, `PhiMoeAdapter` 86→53, `DeepSeekV1Adapter` 97→71, `Qwen35Adapter` 55→48, `Qwen4ExpAdapter` 68→57, `DenseTransformerLayout` 509→424; shared infrastructure grew to hold reusable behavior (`GgufModelView` 141→273, `DenseTransformerSpec` 170→254, new `AbstractDenseTransformerAdapter` 30 lines, `QwenHybrid` 58→86).

---

## 6. llama.cpp Provenance Matrix

Upstream commit: `eb25b7263e1604b4382295563f5a924002d6f87c` (`2026-08-25T09:05:24+03:00`).

| Shared operation | llama.cpp source/function | ENR implementation | Provenance / reuse decision |
|---|---|---|---|
| GGUF interpretation | `src/llama-arch.cpp`, `gguf-py/` schema/reader | `GgufReader`, `Architecture`, `GgufModelView`, adapter `describe` | Existing ENR mapping; centralized family prefix table and typed view helpers; no mechanical C++ copy |
| Metadata/hyperparams | `src/llama-model.cpp` hparams parsing | `GgufReader.parseArchitecture`, `GgufModelView` | Shared typed accessors; loader strict validation remains |
| Attention/GQA | `ggml/src/ggml-cuda/fattn.cu`, `fattn-common.cuh`, `fattn-mma-f16.cuh`; `src/llama-graph.cpp` | `Transformer.attentionBlock/customAttention`, `GpuTransformer` fused kernels, `HybridTransformer.fullAttentionLayer`, `Qwen4Transformer.attention`, `DeepSeekTransformer.attention` (MLA) | Specialized math retained where different; shared primitives reused |
| RoPE | `src/llama-graph.cpp` rope; local `ggml/src/ggml-cuda/rope.cu` | `Architecture.ropeDim/keyLength`, `RopeFrequencies`, `Transformer.applyRope`, `HybridOps.partialRopeHalf`, `GpuTransformer` rope kernels | Shared metadata helper; per-architecture frequency/precision behavior retained |
| RMSNorm/LayerNorm | `ggml/src/ggml-cuda/norm.cu` `ggml_cuda_op_rms_norm` | `Transformer.applyNorm/applyNormArray`, `HybridOps.rmsNorm/layerNorm`, `GpuTransformer` norm kernels | Shared helpers; JIT/CPU/CUDA math preserved |
| Dense FFN/activation | `src/llama-graph.cpp` build_ffn; `ggml/src/ggml-cuda/unary.cu` `ggml_cuda_op_gelu/silu` | `Transformer.ffn` + `DenseTransformerSpec`; `HybridOps.gelu/silu/swiGlu/geGlu/reluSquared` | Shared activation helper consolidation; precision-specific exceptions preserved |
| Quantized matmul/MMQ/MMVQ | `ggml/src/ggml-cuda/mmvq.cu`, `mmq.cu`, `mmq.cuh`; `convert.cu` | `CudaBackend.matmulQuantized` and existing kernels; `GpuTransformer` legacy/extended dispatch | Existing kernels reused; no new kernels in consolidation wave |
| MoE routing/execution | `src/llama-graph.cpp` `build_moe_ffn`; `ggml-cuda.cu` `mul_mat_id` dispatch | `MoeRouting`, `MoeBlock` (`expertSlices`, `routedExpertsQuantized`), `Transformer.moeFfn/sharedExpertFfn`, Qwen4/DeepSeek MoE methods | Shared expert-slice helper; distinct gating/shared-expert semantics preserved |
| Mamba2/hybrid | `src/models/nemotron-h.cpp`, `mamba-base.cpp`; `ssm-conv.cu`, `ssm-scan.cu` | `Mamba2`, `NemotronHTransformer`, `hybrid_kernels.cu`, `HybridKernels/CudaBackend.mamba2Forward` | Shared conv/RoPE/activation helpers; Mamba2 scan/conv kernels specialized |
| Gated DeltaNet/Qwen hybrid | `src/models/qwen35.cpp`, `qwen3next.cpp`; `transformers modeling_qwen3_next.py` reference | `GatedDeltaNet`, `HybridTransformer`, `HybridOps`, `QwenHybrid` | Composition for shared metadata/descriptor; mathematical core specialized |
| KV cache/session lifecycle | `src/llama-kv-cache.cpp`, `llama-context.cpp` | `KVCache`, executor session maps/locks, `SessionManager` | No duplicate lifecycle; shared base diagnostics/helpers |
| Sampling/argmax | `ggml/src/ggml-cuda/argmax.cu`; `src/llama-sampler.cpp` | `GenerationEngine`, `Sampler`, `GpuTransformer.greedyToken`, `CudaBackend.argmax_f32` | Preserved existing shared sampling/argmax |

---

## 7. New-Adapter Development Guide

Created at `docs/ENR-NEW-ADAPTER-GUIDE.md`. Summary of the intended workflow:

1. Inspect GGUF metadata and tensor names (`ModelIntrospector` / `GgufModelView`).
2. Confirm whether it uses an existing GGUF architecture; if so, **do not add an adapter**—reuse existing adapter and verify dimensions/metadata are parsed.
3. Locate the closest llama.cpp model/graph implementation at the pinned commit.
4. Pick the smallest reusable base:
   - standard dense topology → `AbstractStandardTransformerAdapter`;
   - dense extension with custom descriptor parsing → `AbstractDenseTransformerAdapter`;
   - genuinely different executor (MLA/hybrid/Mamba2/Qwen4) → `ArchitectureAdapter` plus a shared composition helper (`QwenHybrid`) or specialized component.
5. Implement only `id`, `recognizes`, `supportStatus`, layout overrides, `buildSpec`, and genuine classification/capability hooks.
6. Use `GgufModelView` helpers, `DenseTransformerSpec.Builder`, `DenseTransformerLayout.Builder`, `DenseMoeSpec.fromArchitecture`, `ArchitectureDescriptor.moeSpec`, shared executor helpers.
7. Register in `ArchitectureRegistry` and add loader metadata namespace in `GgufReader.familyMetadataPrefixes()`; set `SupportStatus` (default `EXPERIMENTAL`).
8. Add reference/real-model tests, verify CPU/CUDA compatibility, `fallbacks={}` and session/VRAM lifecycle.
9. Run full reactor `mvn -q clean test`.

The guide contains a complete worked example adapter extending `AbstractStandardTransformerAdapter` with only identity, layout, spec and two classification hooks.

---

## 8. Experimental Adapter Isolation Design

| Layer | Contents | Change policy |
|---|---|---|
| Stable runtime | `EnrRuntime`, `ModelInstance`, `ModelManager`, `SessionManager`, `CudaBackend` context/lifecycle/memory/cache/graphs, `KVCache`, session/recurrent release, scheduling/locks | Must remain stable; experimental adapters must not alter |
| Shared architecture infrastructure | `ArchitectureAdapter`, `ArchitectureRegistry`, `ExecutionPlanner/Plan`, `AbstractDenseTransformerAdapter`, `AbstractStandardTransformerAdapter`, `DenseTransformerLayout/Spec/MoeSpec`, `GgufModelView`, `Transformer` shared helpers, `HybridOps`, `GatedDeltaNet`, `Mamba2`, `MoeRouting`, `MoeBlock` | Reusable, tested, no family-name branches |
| Experimental implementations | Concrete adapters (`buildSpec`/`describe`), specialized math (`Qwen4Transformer`, `HybridTransformer`, `NemotronHTransformer`, `DeepSeekTransformer`), experimental strategy toggles in CUDA path | May evolve; must stay behind adapter/spec/layout contracts and be observable |

**Support status is separate from registration:** every built-in adapter declares explicit `SupportStatus`:
- `VERIFIED`: llama, qwen2, qwen3, gemma, gemma2, gemma3, phi2, phi3, nemotron, deepseek (V1), nemotron_h, qwen35, qwen4exp.
- `PARTIAL`: llama-layout families (mistral/stablelm/yi/internlm2 — shared code, no local artifacts), phimoe, mimo2, deepseek2.
- `EXPERIMENTAL` default: any newly implemented adapter until promoted with real-model/reference evidence.
- `UNSUPPORTED`: registry reports this for unknown/unregistered families; loader also gives explicit unsupported hints for known unimplemented families before any adapter lookup.

Registration does not imply verified status; `ExecutionPlan.supportStatus()` and `ArchitectureRegistry.supportStatus()` expose maturity. No experimental family-name branches were added to shared runtime/backend classes.

---

## 9. Verification and Regression Results

### 9.1 New/Targeted Tests

- `AdapterReuseTest` — **PASS 7/7**: support-status separation (VERIFIED/PARTIAL/UNSUPPORTED/EXPERIMENTAL default), executor-kind registry lookup (`supportsExecutor`), `buildSpec` template equality, concrete family spec differences, `DenseMoeSpec.fromArchitecture`, GGUF view helpers/aliases/arrays/RoPE scale, layout builder/factories, minimal custom adapter behavior.
- Targeted architecture suite — **PASS**: `AdapterIsolationTest`, `RemainingArchitectureSupportTest`, `ArchitectureFrameworkTest`, `DenseExtensionsReferenceTest`, `DeepSeekV1ReferenceTest`, `NemotronHReferenceTest`, `Mimo2ReferenceTest`, `MoeBlockTest`, `MoeBlockQuantizedTest`, `MoeRoutingTest`.
- `enr-inference` tests — **PASS** (70 tests, 8 skipped, including new `AdapterReuseTest` 7/7; log `logs/inference_module_tests.log`).
- Clean per-module non-CUDA suite — **PASS**: `enr-model-loader` (40 tests), `enr-tokenizer` (16), `enr-compute-cpu` (19), `enr-runtime` (15), `enr-inference` (70, 8 skipped); 0 failures, 0 errors.
- Targeted architecture/reference/MoE tests — **PASS 42/42** across 10 classes (`logs/targeted_architecture_tests.log`).

### 9.2 Real-Model CPU Baseline Verification (All Previous Families Retained)

Log: `ENR_OOP_CONSOLIDATION_EVIDENCE_2026-12-20/logs/real_model_cpu_tests.log` — **PASS 15/15** gated tests with 11 real artifacts:

- `phi2`: `6342 -> 13`, incremental-vs-fresh maxDiff `4.590e-6`
- `qwen3`: `12095 -> 13`, maxDiff `2.623e-5`
- `llama`: `12366 -> 13`, maxDiff `9.060e-6`
- `qwen2`: `12095 -> 13`, maxDiff `8.583e-6`
- `deepseek` (V1): `8913 -> 11`, maxDiff `2.372e-5`
- `nemotron`: `1276 -> 5614`, maxDiff `1.335e-5`
- `gemma3`: `9079 -> 236761`, maxDiff `2.098e-5`
- `gemma`: `7127 -> 235265`, maxDiff `8.011e-5`
- `phi3`: `3681 -> 29889`, maxDiff `9.656e-6`
- `gemma2`: `235292 -> 109`, maxDiff `1.717e-5`
- `NemotronHRealModelTest` PASS; `RealModelTokenizerParityTest` PASS; `NewArchitectureRuntimeTest` PASS (`gemma3`/`phi2`/`nemotron_h` runtime token outputs match).

MiMo/hybrid CPU oracle log `mimo_cpu_oracle.log`: **PASS** — 10/10 reference tokens exact, decode-vs-fresh maxDiff `3.0279159545898438e-5`.

### 9.3 Full Maven Reactor

**PASS — 615 tests, 0 failures, 0 errors, 107 skipped** (`JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q clean test`, Java 25):

- Window: 2026-12-20 06:45:23–06:46:35 CET, GPU free VRAM `15558 MiB` before and after (external benchmark/Ollama process absent).
- Log: `ENR_OOP_CONSOLIDATION_EVIDENCE_2026-12-20/logs/full_reactor_test.log`; summary: `logs/full_reactor_summary.txt`.
- Per-module surefire totals:
  - `enr-compute-cpu`: 19 tests
  - `enr-compute-cuda`: 22 tests
  - `enr-inference`: 70 tests (8 skipped)
  - `enr-model-loader`: 40 tests
  - `enr-runtime`: 15 tests
  - `enr-tests`: 433 tests (99 skipped)
  - `enr-tokenizer`: 16 tests
  - **Total: 615 tests, 0 failures, 0 errors, 107 skipped** (prior baseline 608 + 7 new `AdapterReuseTest`).
- Earlier contended attempts (while the external `run_dcode_session.py`/Ollama benchmark held ~14.8 GiB VRAM) were transient GPU-allocation failures and were discarded; the accepted clean run above started and ended with `15558 MiB` free. Contended logs retained only as diagnostic history (`enr_tests_full_contended_attempt.log`, `reactor_contended_attempt_scope.log`).

### 9.4 Representative Real-Model CUDA Regression (13-Family Baseline Retained)

Logs in `ENR_OOP_CONSOLIDATION_EVIDENCE_2026-12-20/logs/`; summary: `logs/cuda_real_model_summary.txt`. All executed in the free-VRAM window with Java 25 and `fallbacks={}` on GPU paths.

| Test | Result | Evidence / observations |
|---|---|---|
| `DenseFamilyCudaTest` (7 cases: gemma, gemma2, gemma3, phi2, phi3, nemotron, qwen3-small) | **PASS 7/7** | Oracle tokens match; batch-vs-seq relRms `1.30e-7..1.72e-6`; CPU-vs-seq relRms `6.76e-7..3.96e-6`; `logs/dense_family_cuda_tests.log` |
| `QwenRealModelCudaTest` (Qwen2.5-1.5B, Qwen3-8B) | **PASS 2/2** | All prefill/decode/kv-growth argmax match; Qwen3-8B relRms `1e-6..4e-6` (kv-growth `5.05e-4`); `logs/qwen_real_model_cuda_tests.log` |
| `LlamaQualityRegressionTest` | **PASS 2/2** | Llama 3.2 3B quality answer `COBALT-2749`; `logs/llama_quality_cuda.log` |
| `DeepSeekV1RealModelCudaTest` | **PASS 1/1** | Tokens `8913 -> 11`; CUDA-vs-CPU `maxAbsDiff=2.0027e-5`, `relRms=5.3732e-7`; `logs/deepseek_nemotronh_cuda.log` |
| `NemotronHRealModelCudaTest` | **PASS 1/1** | Tokens `6993 -> 1046`; CUDA-vs-CPU `maxAbsDiff=2.5749e-5`, `relRms=1.7190e-6`; `logs/deepseek_nemotronh_cuda.log` |
| `MiMoCudaPathTest` | **PASS 1/1** | First token `248068`; CUDA-vs-CPU max logit diff `2.193e-5`; `logs/mimo_cuda_tests.log` |
| `MiMoCudaOracleTest` | **PASS 1/1** | 10/10 reference tokens match; `fallbacks={}`; `logs/mimo_cuda_tests.log` |
| `Qwen4CudaGenerationTest` | **PASS 1/1** | Tokens `[11751, 13, 561, 6511]`, text `" Paris. The capital"`, `fallbacks={}`; `logs/qwen4_cuda_generation.log` |

**Coverage:** all 13 baseline CUDA-verified families (llama, qwen2, qwen3, gemma, gemma2, gemma3, phi2, phi3, nemotron, deepseek V1, nemotron_h, qwen35/MiMo, qwen4exp) were re-verified on CUDA after the OOP consolidation, together with the 11-artifact CPU real-model suite and MiMo CPU oracle. Prior stabilization evidence remains in `ENR_CUDA_STABILIZATION_REPORT.md` and `ENR_CUDA_ARCHITECTURE_EXECUTION_REPORT.md`.

---

## 10. Remaining Technical Debt and Justified Exceptions

1. **Dual metadata interpretation layers:** `GgufReader.parseArchitecture` (load-time `Architecture`) and adapter `describe(GgufModelView)` (planning `ArchitectureDescriptor`) still both interpret overlapping GGUF fields. Adapter-side duplication is consolidated in `GgufModelView`, but full convergence would require migrating descriptor construction to consume `Architecture` + tensor names (broader public API change; not done to preserve introspection behavior).
2. **Gemma2/Gemma3 spec builders** remain separate because softcap/SWA default semantics genuinely differ; `gemmaAttentionScale` is shared. Qwen35/Qwen4 already share `QwenHybrid`.
3. **Precision-specific exceptions:** `HyperConnection` float sigmoid/combine and `MoeRouting` stable double sigmoid remain separate from `HybridOps.sigmoid`/`silu`; `HybridOps.causalDepthwiseConv1d` retains double-precision internal activation. Changing these risks numerical drift in Qwen4/MoE/reference outputs.
4. **Hybrid full-attention and specialized math components** (HybridTransformer gated M-RoPE attention, Qwen4 QSA/hyper-connections/PLE, DeepSeek MLA, Mamba2) remain specialized because they represent genuinely different mathematical behavior (category C), not adapter infrastructure duplication.
5. **Standard vs extended CUDA execution strategies** remain separate because of differing precision/performance contracts; adapters share specs/layouts and cache/lifecycle infrastructure.
6. **New adapter registration still requires** an entry in `GgufReader.familyMetadataPrefixes()` and `ArchitectureRegistry`; this is intentional explicit metadata support, not adapter proliferation. The guide documents it.
7. **Experimental support promotion** requires explicit `supportStatus()` update plus reference/real-model evidence; default remains `EXPERIMENTAL`.

---

## Final Implementation Status

**IMPLEMENTED, STRUCTURALLY CONSOLIDATED, AND REGRESSION-VERIFIED** with all existing baseline behavior and tolerances preserved. Shared adapter/base/helper reuse is demonstrated by removed duplicate implementations in concrete adapters and executors, new `AdapterReuseTest`, clean full Maven reactor PASS (615 tests, 0 failures/errors, 107 skipped), real-model CPU baseline parity, and representative real-model CUDA re-verification of all 13 baseline families with `fallbacks={}

All changes remain uncommitted in `/home/petr/git/enr-221126`; no Git mutations, commits or pushes were performed.
