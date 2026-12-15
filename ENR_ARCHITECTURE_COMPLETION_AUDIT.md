# ENR — Architecture Completion & Audit

**Date:** 2026-12-13 · **Repo:** `/home/petr/git/enr-221126` · **Java 25** · RTX 5070 Ti 16 GB / 121 GiB RAM

This document is the authoritative architecture audit. It separates *recognition*,
*loading*, *CPU execution*, *runtime integration*, *reference validation* and *CUDA*,
and only claims what executable evidence supports.

---

## A. Architecture inventory

| Architecture | Adapter | Loader family | Executor | Registered |
|---|---|---|---|---|
| Llama | `LlamaLayoutAdapter` | `llama` | `Transformer` / `GpuTransformer` | yes |
| Mistral | `LlamaLayoutAdapter` (llama prefix) | `mistral` | `Transformer` / `GpuTransformer` | yes |
| StableLM | `LlamaLayoutAdapter` (llama prefix) | `stablelm` | `Transformer` / `GpuTransformer` | yes |
| Qwen2 | `LlamaLayoutAdapter` | `qwen2` | `Transformer` / `GpuTransformer` | yes |
| Qwen3 | `LlamaLayoutAdapter` | `qwen3` | `Transformer` / `GpuTransformer` | yes |
| Yi | `LlamaLayoutAdapter` | `yi` | `Transformer` / `GpuTransformer` | yes |
| InternLM2 | `LlamaLayoutAdapter` | `internlm2` | `Transformer` / `GpuTransformer` | yes |
| MiMo / Qwen3.5 | `Qwen35Adapter` | `qwen35`, `qwen3next` | `HybridTransformer` | yes |
| Qwen4 | `Qwen4ExpAdapter` | `qwen4exp` | `Qwen4Transformer` | yes |
| DeepSeek V2/V3/R1 | `DeepSeekAdapter` | `deepseek2` | `DeepSeekTransformer` | yes |

**DeepSeek is natively supported (CPU) for the `deepseek2` family** (V2, V2-Lite, V3,
V3.1, native R1): the loader parses the metadata, the adapter describes MLA + MoE, the
`DeepSeekTransformer` executes MLA, dense/MoE FFN and shared experts, and it runs through
`ModelInstance`/`EnrRuntime`. **Real-model validation is BLOCKED** (no local DeepSeek
GGUF); all DeepSeek execution evidence is synthetic. `deepseek` (V1), `deepseek2-ocr`,
`deepseek32`, `deepseek4`, `deepseek41` are explicitly rejected. See
`ENR_DEEPSEEK_CPU_IMPLEMENTATION_REPORT.md`.

---

## B. Capability matrix

| Architecture | Recognition | Loading | CPU forward | CPU generation | Runtime integration | Reference validation | CUDA | Final |
|---|---|---|---|---|---|---|---|---|
| Llama / Mistral / StableLM / Qwen2 / Qwen3 / Yi / InternLM2 | PASS | PASS | PASS | PASS | PASS (`ModelInstance`/`EnrRuntime`) | PASS (existing suite + Ollama-API tests) | PASS (fused Q4_K/Q6_K) | PASS (preserved) |
| MiMo / Qwen3.5 | PASS | PASS | PASS | PASS | PASS | **PASS** (Ollama, 368/370 tokens, 2 near-ties ≤0.05 nats) | **PARTIAL** (Q8_0 GEMV + delta/conv/rope/sigmoid kernels; no device-resident transformer) | PARTIAL |
| Qwen4 | PASS | PASS (34 GB, no F32 expansion) | PASS (40 layers) | **PASS** (" Paris. The Eiff") | **PASS** (`EnrRuntime`, this round) | **NOT VERIFIED** (oracle pre-tokenizer `qwen4` unsupported) | **FAIL** (not started) | PARTIAL |
| DeepSeek V2/V3/R1 (`deepseek2`) | PASS | **PASS (synthetic)** | **PASS (synthetic)** | **PASS (synthetic)** | **PASS (synthetic, `EnrRuntime`)** | BLOCKED (no local model) | NOT IMPLEMENTED | PARTIAL |

Legend: PASS / PARTIAL / FAIL / BLOCKED. Every PASS below cites evidence.

---

## C. Test evidence

### C1. Llama/Mistral/Qwen2/Qwen3 (existing, preserved)
- Full `mvn clean test` (this round) — see §C4. Existing model tests
  (`GpuAcceptanceTest`, `CudaInferenceIntegrationTest`, `CpuThroughputTest`, …) remain
  part of the suite; no execution path was modified. `TransformerConfig.from` only
  changes `numBlocks` when `nextn_predict_layers > 0` (MiMo/Qwen4), so standard models
  are untouched.

### C2. MiMo / Qwen3.5 (`qwen35`)
- Real model: `~/.enr/models/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0/…Q8_0.gguf` (8.9 GB, Q8_0).
- `MiMoHybridOracleTest` (Ollama 0.40.16 / llama.cpp b12177): 10/10 greedy tokens exact.
- `MiMoMultiPromptOracleTest`: 8 prompts, 370 tokens, **368 exact**, 2 near-ties
  (0.034 / 0.043 nats, native = reference #2), 0 structural.
- `MiMoCudaPathTest`: CUDA backend prefill, first token 248068, CUDA-vs-CPU max logit
  diff **3.05e-5**.
- `CudaHybridKernelTest` 4/4, `CudaBackendTest` Q8_0 2/2.
- Command:
  `mvn -pl enr-tests -am test -Dtest=MiMoHybridOracleTest -Denr.mimo.path=…`

### C3. Qwen4 (`qwen4exp`)
- Real model: `~/.enr/models/qwen4/qwen4.gguf` (34 GB; Q4_K/Q6_K/BF16/Q5_0/F16).
- `Qwen4LoadTest`: loads in **283 ms**, 912 tensors, no F32 expansion; expert slices dequantize.
- `Qwen4DeltaLayerTest`: real delta layer, **935 ms**, finite.
- `Qwen4ForwardTest`: **40 layers, 35 s**, 248320 logits, finite (`argmax=4199`).
- `Qwen4GenerationTest`: "The capital of France is" → **" Paris. The capital"**.
- `Qwen4RuntimeTest`: through **`EnrRuntime`** → **" Paris. The Eiff"**
  (tokens `[11751, 13, 561, 242476]`).
- **Reference: NOT VERIFIED.** `qwen4-oracle` imported but llama.cpp b12177 fails with
  `unknown pre-tokenizer type: 'qwen4'`. No token-level oracle comparison is claimed.
- **CUDA: FAIL** (not implemented).

### C4. DeepSeek V2/V3/R1 (`deepseek2`) — **synthetic only**
- No real DeepSeek GGUF is installed (`~/.enr/models` contains only MiMo and Qwen4);
  no model was downloaded.
- `DeepSeekRuntimeIntegrationTest`: a generated `deepseek2` GGUF v3 loads through
  `GgufReader` with mapped MLA/dense/MoE/shared-expert tensors, the planner reports it
  executable, and `EnrRuntime.infer` generates tokens; unload releases it.
- `DeepSeekTransformerTest`: full 2-layer MLA+dense+MoE forward; prefill vs incremental
  decode ≤ 1e-5; reset ≡ fresh session; bounded latent cache; missing `attn_k_b` fails
  explicitly.
- `MoeRoutingTest`: selection bias, group masking, normalisation, scale.
- `MoeBlockQuantizedTest`: Q8_0 routed experts vs F32 reference.
- `RopeFrequenciesTest`: standard / linear / YaRN.
- **Reference validation: BLOCKED** (no model). **CUDA: NOT IMPLEMENTED.**
- Command:
  `mvn -pl enr-tests -am test -Dtest='DeepSeekTransformerTest,DeepSeekRuntimeIntegrationTest,RopeFrequenciesTest,MoeBlockQuantizedTest,MoeRoutingTest,ArchitectureFrameworkTest,MlaAttentionTest'`

### C5. Regression
Full `mvn clean test`: **375 tests, 0 failures, 0 errors, 0 skipped**. No tests were deleted, weakened or
converted to skips.

---

## D. Implementation changes (DeepSeek CPU round)

| File | Change |
|---|---|
| `enr-model-loader/.../api/Architecture.java` | DeepSeek MLA/expert/rope/temperature fields + accessors |
| `enr-model-loader/.../gguf/GgufReader.java` | `deepseek2` family + metadata parsing + variant hints |
| `enr-inference/.../DeepSeekTransformer.java` | **new** native MLA+dense/MoE executor |
| `enr-inference/.../RopeFrequencies.java` | **new** standard/linear/YaRN frequencies |
| `enr-inference/.../HybridOps.java` | `partialRopeHalfFreqs` (behavior preserved) |
| `enr-inference/.../MoeRouting.java` | `route` (bias/groups/norm/scale) |
| `enr-inference/.../MoeBlock.java` | quantized routed experts + GEMV |
| `enr-inference/.../ModelWeights.java` | `supportsQuantizedSlices` |
| `enr-inference/.../arch/DeepSeekAdapter.java` | recognize `deepseek2` only |
| `enr-inference/.../arch/RuntimeCapabilities.java` | `MLA`, `MOE_TOPK` executable |
| `enr-runtime/.../ModelInstance.java` | construct `DeepSeekTransformer` |
| `enr-tests/...` | DeepSeek fixtures + 4 new test classes; Qwen4/architecture test updates |

Prior-round (still present): quantized-preserving 34 GB Qwen4 load (`QuantizedWeight`
offset views, `TensorStores.packed`/`rowMapped`, BF16), `HyperConnection`,
`MoeRouting`, `MoeBlock`, `Qwen4Transformer`, five MiMo CUDA kernels + NVRTC toolchain,
`MlaAttention`.

---

## E. Performance (measured, CPU, this environment)

| Model | Load | Prefill / first token | Decode | Notes |
|---|---|---|---|---|
| MiMo Q8_0 (8.9 GB) | ~0.3 s parse | 12-token prefill ~19 s (cold) | ~0.9–1.1 tok/s | CPU |
| Qwen4 (34 GB) | 283 ms (mapped, not fully resident) | ~17 s/token (40 layers + MoE + PLE) | ~17 s/token | CPU; no F32 expansion |
| Llama3.2:3b fused CUDA | existing | existing | existing | unchanged |

These are CPU numbers only; no CUDA numbers for MiMo/Qwen4 full paths are claimed.
The 283 ms Qwen4 load is metadata + mmap + lazy stores, **not** 34 GB resident.

---

## F. Architectural findings

1. **One shared runtime is preserved.** Adapters describe; `HybridTransformer` /
   `Qwen4Transformer` / `DeepSeekTransformer` extend the shared `Transformer` and reuse
   `ComputeBackend`, `ModelWeights`, `KVCache`, generation and lifecycle. No second
   engine was added.
2. **DeepSeek (`deepseek2`) is now native on CPU** — MLA, latent KV, dense/MoE FFN,
   shared experts, group routing and V3 selection bias — integrated through
   `ModelInstance`/`EnrRuntime`. Real-model validation is BLOCKED (no local GGUF); the
   evidence is synthetic. V1/OCR/V3.2/V4/V4.1 and MTP execution are not implemented.
3. **Qwen4 reference oracle is unusable here** (`qwen4` pre-tokenizer unknown to the
   bundled llama.cpp). Independent numerical validation is required before claiming
   reference parity; the semantic output ("Paris") is strong but not token-verified.
4. **KV-cache sizing defect fixed**: MTP/NextN layers are extra blocks; the cache now
   sizes to the trunk, so Qwen4 and DeepSeek decode advance correctly.
5. **Quantization-preserving storage** (packed experts, row-mapped PLE table, BF16, MLA
   per-head slice materialization) is the correct model for 30B+ MoE; no whole-model F32
   expansion.
6. **CUDA coverage is partial**: MiMo has verified Q8_0 + hybrid kernels but no
   device-resident transformer; Qwen4 and DeepSeek have no CUDA. Execution placement is
   not yet surfaced per-op in production diagnostics.
7. **DeepSeek MLA `wk_b`/`wv_b` are materialized per layer per token** (bounded memory,
   correctness-first). A quantized-GEMV absorption path is the next real-model
   performance step.

---

## G. Honest completion statement

1. **Recognized:** Llama/Mistral/StableLM/Qwen2/Qwen3/Yi/InternLM2, MiMo, Qwen4,
   DeepSeek `deepseek2` (V2/V2-Lite/V3/V3.1/native R1).
2. **Loadable:** all recognized families; Qwen4 quantization-preserving; DeepSeek
   synthetic GGUF (no real model installed).
3. **CPU executable:** all recognized families; Qwen4 40-layer forward; DeepSeek full
   MLA+dense+MoE forward.
4. **CPU generation verified:** Llama/… (existing); MiMo (368/370 vs oracle); Qwen4
   (semantic "Paris", through `EnrRuntime`) — token-level reference **not** available;
   DeepSeek synthetic generation through `EnrRuntime` (not real-model).
5. **Production runtime integrated:** Llama/…, MiMo, Qwen4, **DeepSeek**.
6. **Reference validated:** MiMo (Ollama); Llama/… (existing oracle-API tests). Qwen4
   **NOT VERIFIED**; DeepSeek **BLOCKED** (no model).
7. **CUDA executable:** Llama/… (fused Q4_K/Q6_K) — PASS. MiMo — **PARTIAL** (kernels +
   GPU projections, not device-resident). Qwen4, DeepSeek — **FAIL / NOT IMPLEMENTED**.
8. **Full CUDA execution verified:** only the pre-existing fused Llama/Mistral/Qwen2/
   Qwen3 path.

**Not claimed:** real DeepSeek inference (no model), Qwen4 reference parity, Qwen4 or
DeepSeek CUDA, MiMo device-resident CUDA. These are the exact remaining work items.
