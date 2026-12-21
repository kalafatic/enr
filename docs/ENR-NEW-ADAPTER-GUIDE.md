# ENR New Architecture Adapter Guide

This guide describes the supported workflow for adding a model family to ENR
using the shared runtime and reusable adapter infrastructure. It is based on
actual classes in `enr-inference/src/main/java/ai/enr/inference/arch` and
`enr-model-loader`.

## 1. Do not add an adapter for a metadata-only variant

If a model uses an already-supported GGUF architecture, reuse the existing
adapter. Dimension, layer count, head count, sliding window, softcap, RoPE,
context length, quantization and optional tensor differences are interpreted
from GGUF metadata by the existing adapter and shared execution components.

Examples:

- Another Llama/Mistral/Qwen derivative using `general.architecture=llama` or
  `qwen2`/`qwen3` needs **no new adapter**; check that its metadata is parsed by
  `GgufReader.parseArchitecture` and the existing layout/spec.
- A different-size Gemma2/Gemma3/Phi/Nemotron model uses the existing
  `Gemma2Adapter`, `Gemma3Adapter`, `Phi2Adapter`, `Phi3Adapter`,
  `NemotronAdapter`; only dimensions/metadata change.
- A MiMo/Qwen3.5/Next variant uses `Qwen35Adapter` for `qwen35`,
  `qwen3next`, `qwen3_5`; a genuinely new hybrid family needs an adapter and
  its mathematical differences.

## 2. Inspect the GGUF and llama.cpp reference

1. Read metadata with the loader/model introspector:
   ```java
   ExecutionPlan plan = new ModelIntrospector().introspect(path);
   ```
   `plan.supportStatus()` reports `EXPERIMENTAL`, `PARTIAL`, `VERIFIED` or
   `UNSUPPORTED`; this is deliberately separate from registry recognition.
2. Inspect real GGUF keys (`general.architecture`, `<arch>.*`, tensor names).
3. Identify the closest upstream implementation in `/home/petr/git/llama.cpp`
   at commit `eb25b7263e1604b4382295563f5a924002d6f87c`:
   - model topology: `src/models/<family>.cpp`;
   - graph/MoE: `src/llama-graph.cpp` (`build_moe_ffn`);
   - CUDA kernels/math: `ggml/src/ggml-cuda/{norm,unary,fattn*,convert,mmq,mmvq,ssm-conv,ssm-scan}.cu`;
   - GGUF parser/schema: `src/llama-arch.cpp`, `gguf-py/`.
4. Record the exact files/functions and confirm license/provenance before
   copying or generalizing an algorithm.

## 3. Find the closest existing adapter

Inspect the actual adapter classes, not just their names:

| Existing family | Adapter | Base class | Reuse when |
|---|---|---|---|
| `llama` | `Llama3Adapter` | `AbstractStandardTransformerAdapter` | canonical Llama dense layout |
| `mistral`, `stablelm`, `yi`, `internlm2` | `LlamaLayoutAdapter` | `AbstractStandardTransformerAdapter` | standard Llama-compatible layout |
| `qwen2`, `qwen3` | `Qwen2Adapter`, `Qwen3Adapter` | `AbstractStandardTransformerAdapter` | standard dense + biases/QK norm/NEOX RoPE |
| `gemma`, `gemma2`, `gemma3` | `GemmaAdapter`, `Gemma2Adapter`, `Gemma3Adapter` | `AbstractStandardTransformerAdapter` | GeGLU/scaled embeddings/post-norm/SWA/softcap/QK norm |
| `phi2`, `phi3`, `phimoe` | `Phi2Adapter`, `Phi3Adapter`, `PhiMoeAdapter` | `AbstractStandardTransformerAdapter` | LayerNorm/parallel FFN/fused QKV/gate-up/MoE |
| `nemotron` | `NemotronAdapter` | `AbstractStandardTransformerAdapter` | LayerNorm/ReLU² dense |
| `deepseek` (V1) | `DeepSeekV1Adapter` | `AbstractStandardTransformerAdapter` | dense lead + softmax MoE + shared expert |
| `qwen35`/`qwen3next` | `Qwen35Adapter` | `ArchitectureAdapter` + `QwenHybrid` helper | DeltaNet + gated attention hybrid |
| `qwen4exp` | `Qwen4ExpAdapter` | `ArchitectureAdapter` + `QwenHybrid` helper | DeltaNet + QSA/MoE/hyper-connections/PLE |
| `deepseek2` | `DeepSeekAdapter` | `ArchitectureAdapter` | MLA + MoE split/legacy layout |
| `mimo2` | `Mimo2Adapter` | `AbstractDenseTransformerAdapter` | SWA/sinks/value-scale/MoE standard dense extension |
| `nemotron_h`/`_moe` | `NemotronHAdapter` | `AbstractDenseTransformerAdapter` | Mamba2/NoPE/ReLU² hybrid + MoE |

## 4. Choose the reusable hierarchy

### 4.1 Standard dense decoder topology

Extend `AbstractStandardTransformerAdapter` when the model has:
full GQA attention, RMSNorm/LayerNorm, dense or standard-MoE FFN, standard
tensor names expressible by `DenseTransformerLayout`, and standard
`DenseTransformerSpec` behavior.

Implement only:

1. `id()`
2. `recognizes(String family)`
3. `supportStatus()` (start `EXPERIMENTAL`; promote after verification)
4. `denseTransformerLayout()` if non-canonical
5. `buildSpec(Architecture arch)` for genuine spec differences
6. `mlpKind`/`normVariant`/`moeSpec`/`ropeSpec`/`tokenMixerKind` hooks only when
   the descriptor classification differs
7. `addRequiredCapabilities(...)` for genuinely required execution primitives

Everything else (`denseTransformerSpec()` delegation, common descriptor
dimension/epsilon/RoPE/tie-embedding parsing, capability derivation, layout
helpers) is inherited.

### 4.2 Dense extension with custom descriptor parsing

Extend `AbstractDenseTransformerAdapter` when the family is still a dense
transformer using `DenseTransformerLayout`/`DenseTransformerSpec` but its
per-layer schedule or metadata needs custom `describe(...)` (examples:
`Mimo2Adapter`, `NemotronHAdapter`). Implement `buildSpec(Architecture)`;
`denseTransformerSpec()` and `denseTransformerSpec(Architecture)` are inherited.

### 4.3 Hybrid / MLA / MoE executor family

Implement `ArchitectureAdapter` (or a shared helper such as `QwenHybrid`) when
the family needs a different executor kind:

- `HYBRID` → `HybridTransformer` (DeltaNet/conv/RoPE/gated norm primitives)
- `NEMOTRON_H` → `NemotronHTransformer` (Mamba2/NoPE/ReLU² + MoE)
- `QWEN4` → `Qwen4Transformer` (hyper-connections/PLE/QSA/MoE)
- `DEEPSEEK` → `DeepSeekTransformer` (MLA/MoE)

Keep genuinely different mathematical behavior in specialized shared
components (`HybridOps`, `GatedDeltaNet`, `Mamba2`, `MoeRouting`, `MoeBlock`,
`QsaIndexer`, `HyperConnection`, `RopeFrequencies`) rather than
forcing it through dense FFN parameters.

## 5. Configure existing shared functionality

Use the shared helpers rather than repeating key strings or constructor argument
lists:

- GGUF metadata:
  ```java
  int dModel = view.embeddingLength();
  int heads = view.headCount();
  int kvHeads = view.fieldInt("attention.head_count_kv", heads);
  int blocks = view.blockCount();
  int dff = view.feedForwardLength();
  int context = view.contextLength(0);
  float eps = view.normEps(1e-5f);
  float theta = view.ropeTheta(10000f);
  int vocab = view.tokenizerVocabSize();
  int[] perLayerKv = view.intArrayOrScalarField("attention.head_count_kv");
  ```
- Dense layout:
  ```java
  return DenseTransformerLayout.builder()
          .biases(null, null, null)
          .qkNorm("attn_q_norm.weight", "attn_k_norm.weight")
          .neoxRope(true)
          .build();
  ```
- Dense behavior:
  ```java
  return DenseTransformerSpec.builder()
          .normKind(DenseTransformerSpec.NormKind.RMS_NORM)
          .activation(DenseTransformerSpec.Activation.GEGLU)
          .ffnKind(DenseTransformerSpec.FfnKind.PARALLEL_GATED)
          .embeddingScale(embeddingScale)
          .build();
  ```
- MoE behavior:
  ```java
  DenseMoeSpec moe = DenseMoeSpec.fromArchitecture(arch,
          DenseMoeSpec.Gating.SOFTMAX,
          DenseTransformerSpec.Activation.SWIGLU,
          DenseTransformerSpec.Activation.SWIGLU,
          false, true, true, arch.leadingDenseBlockCount());
  ```
- MoE descriptor:
  ```java
  ArchitectureDescriptor.MoeSpec moe = ArchitectureDescriptor.moeSpec(view, true);
  ```
- Shared executor utilities: `Transformer.matmulWeight(...)`,
  `Transformer.embedTokens/embedTokenRow`, `Transformer.addInPlace`,
  `HybridOps.{rmsNorm,layerNorm,gelu,silu,sigmoid,softplus,swiGlu,partialRopeHalf,...}`,
  `MoeRouting.route/routeSigmoid`, `MoeBlock.expertSlices/routedExpertsQuantized`.

## 6. Implement only missing behavior

- Add a new layout factory only for genuinely different tensor names, using
  `DenseTransformerLayout.builder()`.
- Add a new spec field only for behavior that cannot be expressed by existing
  `DenseTransformerSpec`/`DenseMoeSpec` fields. Never add family-name branches to
  `Transformer`, `GpuTransformer`, `HybridTransformer` or `CudaBackend`.
- Add a shared primitive to `HybridOps`/`MoeBlock`/`RopeFrequencies`/etc. when
  at least one other family could reuse it; document provenance.
- Register the adapter in `ArchitectureRegistry.withBuiltins()` and add its
  supported GGUF family/metadata namespace to
  `GgufReader.familyMetadataPrefixes()` (the single source for the supported
  family list).
- Set `supportStatus()` explicitly. Do not promote to `VERIFIED` without real
  model oracle + CPU/CUDA evidence.

## 7. Worked example: a new standard dense family

```java
public final class ExampleDenseAdapter extends AbstractStandardTransformerAdapter {
    @Override public String id() { return "example_dense"; }
    @Override public boolean recognizes(String family) { return "example_dense".equals(family); }
    @Override public SupportStatus supportStatus() { return SupportStatus.EXPERIMENTAL; }

    @Override public DenseTransformerLayout denseTransformerLayout() {
        return DenseTransformerLayout.builder()
                .neoxRope(true)
                .outputWeight("output.weight", "output.bias")
                .build();
    }

    @Override protected DenseTransformerSpec buildSpec(Architecture arch) {
        return DenseTransformerSpec.builder()
                .normKind(DenseTransformerSpec.NormKind.LAYER_NORM)
                .activation(DenseTransformerSpec.Activation.GELU)
                .ffnKind(DenseTransformerSpec.FfnKind.SEQUENTIAL_UP_DOWN)
                .build();
    }

    @Override protected ArchitectureDescriptor.NormVariant normVariant(GgufModelView view) {
        return ArchitectureDescriptor.NormVariant.LAYER_NORM;
    }

    @Override protected ArchitectureDescriptor.MlpKind mlpKind(GgufModelView view, int layer) {
        return ArchitectureDescriptor.MlpKind.DENSE_GELU;
    }
}
```

If the model also uses biases or Q/K norm, reuse the existing layout/spec
fields rather than creating a new executor. Add a test like `AdapterReuseTest`
(minimal adapter) plus a model-specific reference test.

## 8. Tests and verification

1. Add a reference test for each genuine mathematical difference (CPU vs
   independent reference/real model).
2. Add/extend descriptor/planner tests for family identity, capabilities and
   support status.
3. Add gated real-model tests (CPU and, where supported, CUDA) with explicit
   oracle tokens and model SHA-256.
4. Run:
   ```bash
   JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q clean test
   ```
5. Verify `fallbacks={}` on CUDA paths and session/VRAM reclamation; do not
   silently fall back to CPU/Ollama.

## 9. Experimental isolation rules

- Registering an adapter does not promote it: report `supportStatus()`
  separately (`EXPERIMENTAL` default, `PARTIAL`, `VERIFIED`, `UNSUPPORTED` for
  unknown families).
- Experimental adapters must not change the stable shared runtime or existing
  adapters' behavior; keep differences in adapter spec/layout or explicit
  executor components.
- Any new optimization path must be explicit and safe to disable/observe; do
  not remove fallback diagnostics or weaken numerical tolerances.
- Keep shared runtime (`EnrRuntime`, CUDA lifecycle, sessions, KV/recurrent
  state, scheduling) separate from adapter metadata and experimental execution
  strategy.
