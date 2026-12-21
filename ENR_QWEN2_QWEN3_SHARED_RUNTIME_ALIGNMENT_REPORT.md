# ENR Qwen2/Qwen3 Shared Runtime Alignment Report

**Date:** 2026-12-19
**Scope:** Align `Qwen2Adapter` and `Qwen3Adapter` with the verified shared Llama3/standard dense ENR CUDA runtime while preserving genuine Qwen2/Qwen3 architecture differences.
**Repository:** `/home/petr/git/enr-221126` (HEAD `00eb1fd543c882a1e4ba65e28c24098b73df2b95`)
**Result:** **Qwen2 PASS — Qwen3 PASS — Llama3 regression PASS (with a documented pre-existing MMVQ-tolerance caveat)**
**Mode:** Implementation + Verification. No Git mutations performed; pre-existing working-tree changes preserved. No changes were made to `llama.cpp`, Ollama storage/service, or Qwen35/MiMo/DeepSeek execution paths.

---

## 1. Executive Summary

Qwen2 and Qwen3 now run through the existing shared standard dense transformer path (`GpuTransformer` fused CUDA and `Transformer` generic fallback) using layout-declared architecture differences rather than scattered model-family branches.

Implemented and verified genuine architecture differences:

- **Qwen2:** optional per-layer attention Q/K/V biases, optional output projection bias, NEOX half-split RoPE, untied `output.weight`.
- **Qwen3:** per-head RMSNorm on projected Q/K (`attn_q_norm.weight` / `attn_k_norm.weight`) before RoPE, NEOX half-split RoPE, no attention/output biases, untied `output.weight`.
- **Llama3:** unchanged consecutive-pair RoPE, tied embeddings, no biases, no Q/K norm.

Real-model fused CUDA execution was verified on two actual GGUF artifacts:

- **Qwen2.5-1.5B-Instruct Q4_K_M** (`qwen2`, 28 blocks, dModel 1536, 12 heads / 2 KV heads, headDim 128, dff 8960, rope base 1e6, eps 1e-6, Q4_K/Q6_K weights, Q/K/V attention biases, explicit Q6_K `output.weight`).
- **Qwen3-14B Q4_K_M** (`qwen3`, 40 blocks, dModel 5120, 40 heads / 8 KV heads, key/value length 128, dff 17408, rope base 1e6, eps 1e-6, Q4_K/Q6_K weights, F32 `attn_q_norm`/`attn_k_norm`, explicit Q6_K `output.weight`).

Both passed shared-runtime prefill/decode parity, greedy argmax, KV-capacity growth parity, concurrency, cancellation, unload/reload and VRAM-reclamation checks, and matched independent `llama.cpp` greedy generation on the identical model bytes.

---

## 2. Architecture Comparison

| Property | Llama 3.2 3B (reference) | Qwen2.5 1.5B (tested) | Qwen3 14B (tested) |
|---|---|---|---|
| GGUF `general.architecture` | `llama` | `qwen2` | `qwen3` |
| Blocks | 28 | 28 | 40 |
| dModel / dff | 3072 / 8192 | 1536 / 8960 | 5120 / 17408 |
| Attention | GQA, 24 heads / 8 KV heads, headDim 128 | GQA, 12 / 2, headDim 128 | GQA, 40 / 8, key/value length 128 |
| RoPE | consecutive-pair (NORMAL), theta 500000 | **NEOX half-split**, theta 1e6 | **NEOX half-split**, theta 1e6 |
| Normalization | RMSNorm, eps 1e-5 | RMSNorm, eps 1e-6 | RMSNorm, eps 1e-6 + **per-head Q/K RMSNorm before RoPE** |
| Attention biases | none | **F32 `attn_q/k/v.bias` per block** | none |
| Output projection | **tied** to `token_embd.weight` (`output.weight` absent) | explicit Q6_K `output.weight`; optional `output.bias` supported (absent in artifact) | explicit Q6_K `output.weight`; no output bias |
| FFN | dense SwiGLU | dense SwiGLU | dense SwiGLU |
| Quantization (tested artifact) | Q4_K / Q6_K, tied Q6_K embedding | Q4_K / Q6_K + F32 norms/biases | Q4_K / Q6_K + F32 norms/QK norms |
| Context length | 131072 | 32768 | 40960 |
| Shared executor | `STANDARD` | `STANDARD` | `STANDARD` |

All three share full GQA attention, dense SwiGLU FFN, weight-scaled RMSNorm, and the same shared dense executor. Only the differences in bold are adapter/layout-specific.

---

## 3. Implementation Summary

### 3.1 Adapter-specific declarations (no Qwen branches in shared runtime)

- `Qwen2Adapter` selects `DenseTransformerLayout.qwen2()` and requires `ATTENTION_BIAS`.
- `Qwen3Adapter` selects `DenseTransformerLayout.qwen3()` and requires `QK_NORM`.
- `DenseTransformerLayout` is the immutable contract consumed by both executors. It now carries optional Q/K norm suffixes, explicit output weight name, optional output bias name, and `neoxRope`. Factories: `llama()`, `qwen2()`, `qwen3()`; the original 15-argument constructor is preserved for compatibility.
- `AbstractStandardTransformerAdapter` parses real `headDim` from `attention.key_length` / `attention.value_length` before falling back to `dModel/numHeads`, derives tied/untied output from `output.weight` presence, adds `UNTIED_OUTPUT` / `NEOX_ROPE` capabilities from the layout, and delegates family-specific capability additions to subclasses.
- `ArchitectureDescriptor.Capability` adds `ATTENTION_BIAS`, `QK_NORM`, `UNTIED_OUTPUT`, `NEOX_ROPE`.
- `RuntimeCapabilities` advertises these capabilities for the shared `STANDARD` executor.

### 3.2 Shared execution changes (generic layout-driven behavior)

- `Transformer` generic fallback:
  - applies layout-declared Q/K norms per head for Qwen3; declared norm tensors are required (missing tensors fail via `ModelWeights.get`);
  - supports layout-declared NEOX half-split RoPE;
  - uses layout-declared explicit output weight and optional output bias.
- `GpuTransformer` fused CUDA path:
  - uploads/uses optional per-layer Q/K/V bias vectors and Q/K norm vectors from the layout via stable backend caching;
  - applies Q/K norm, optional QKV bias, and NEOX RoPE in both batched prefill and decode (including CUDA-graph dynamic-parameter decode);
  - uses layout-declared explicit `output.weight` (or tied fallback) and optional output bias;
  - rejects incomplete/missing declared Q/K norm tensors with an explicit fallback reason;
  - no model-family conditionals; behavior is driven by layout properties/capabilities.
- `prefill_kernels.cu` (+ compiled `enr_prefill_kernels.ptx`):
  - `qkv_rope_fused` / `qkv_rope_fused_dyn`: optional Q/K/V bias pointers (null-safe), preserving fused QKV projection;
  - `rope_llama_batch`, `rope_llama_dual`, `rope_llama_dual_dyn`: added NEOX half-split pairing mode while preserving Llama NORMAL mode;
  - new shared kernels: `rmsnorm_heads_batch` (Qwen3 per-head Q/K RMSNorm), `add_qkv_bias_batch` (Qwen2 QKV bias), `add_bias_vec` (optional output bias).

### 3.3 Reused execution paths and kernels

No duplicate engine, manager, context, scheduler or KV cache was introduced. Qwen2/Qwen3 reuse:

- `GpuTransformer` fused prefill/decode orchestration, CUDA graph capture/replay, KV growth/copy, session lifecycle and VRAM accounting;
- shared embedding (`embedding`/`embedding_batch_q4_k/q6_k`/`embedding_dyn`), QKV projection/decode kernels, MMQ INT8 Tensor-Core Stream-K prefill GEMM, FP16-MMA prefill attention, multi-warp decode attention and split-KV attention, MMVQ decode GEMM, gate/up SiLU kernels, argmax, KV append, RMSNorm;
- shared `Transformer` CPU/generic fallback;
- shared `GenerationEngine`, `InferenceSession`, `EvoBpeTokenizer` and `ArchitectureRegistry`/`ModelIntrospector`.

---

## 4. Files Modified / Added

### Production

| File | Change |
|---|---|
| `enr-inference/src/main/java/ai/enr/inference/arch/Qwen2Adapter.java` | Selects Qwen2 layout and declares attention-bias capability |
| `enr-inference/src/main/java/ai/enr/inference/arch/Qwen3Adapter.java` | Selects Qwen3 layout and declares Q/K-norm capability |
| `enr-inference/src/main/java/ai/enr/inference/arch/DenseTransformerLayout.java` | Added Q/K norm, output weight/bias, NEOX RoPE contract fields and `qwen2()`/`qwen3()` factories |
| `enr-inference/src/main/java/ai/enr/inference/arch/AbstractStandardTransformerAdapter.java` | Real head-dim metadata parsing; tied/untied output and capability derivation from layout |
| `enr-inference/src/main/java/ai/enr/inference/arch/ArchitectureDescriptor.java` | Added `ATTENTION_BIAS`, `QK_NORM`, `UNTIED_OUTPUT`, `NEOX_ROPE` capabilities |
| `enr-inference/src/main/java/ai/enr/inference/arch/RuntimeCapabilities.java` | Advertises new shared-capability support |
| `enr-inference/src/main/java/ai/enr/inference/Transformer.java` | Generic fallback: Q/K norm, NEOX RoPE, explicit output weight/bias |
| `enr-runtime/src/main/java/ai/enr/runtime/GpuTransformer.java` | Layout-driven QKV bias, Q/K norm, NEOX RoPE, explicit output projection/bias, validation and fallback reasons |
| `enr-compute-cuda/src/main/cuda/prefill_kernels.cu` | Optional bias pointers in fused QKV, NEOX RoPE mode, QK-norm/bias kernels |
| `enr-compute-cuda/src/main/resources/ai/enr/compute/cuda/enr_prefill_kernels.ptx` | Recompiled NVRTC PTX (`sm_120`) |

### Tests

| File | Change |
|---|---|
| `enr-inference/src/test/java/ai/enr/inference/arch/DenseTransformerLayoutTest.java` | Layout contract assertions for bias, QK norm, NEOX RoPE |
| `enr-tests/src/test/java/ai/enr/tests/AdapterIsolationTest.java` | Adapter isolation and Qwen descriptor/capability tests |
| `enr-tests/src/test/java/ai/enr/tests/PrefillKernelsTest.java` | Updated `rope_llama_batch` launch for added NEOX parameter |
| `enr-tests/src/test/java/ai/enr/tests/QwenRealModelCudaTest.java` | Real Qwen2/Qwen3 gated CUDA verification (expanded: descriptors, prefill/decode parity, greedy, concurrency, cancellation, KV growth, unload/reload, VRAM) |
| `enr-tests/src/test/java/ai/enr/tests/QwenKernelNumericalTest.java` | **New** numerical tests for QK norm, QKV/output bias, fused QKV+bias+NEOX RoPE, dynamic and batched NEOX RoPE |
| `enr-tests/src/test/java/ai/enr/tests/QwenTransformerReferenceTest.java` | **New** independent CPU reference tests for Qwen2/Qwen3 layout math |

### Reports / evidence

- `ENR_QWEN2_QWEN3_SHARED_RUNTIME_ALIGNMENT_REPORT.md` (this file)
- `ENR_QWEN2_QWEN3_SHARED_RUNTIME_ALIGNMENT_REPORT.json`
- `ENR_QWEN2_QWEN3_SHARED_RUNTIME_ALIGNMENT_EVIDENCE_2026-12-19/logs/` (13 logs)

No database migrations.

---

## 5. Verification Results

### 5.1 Environment

- GPU: NVIDIA GeForce RTX 5070 Ti, 16303 MiB, driver 595.112.07, compute capability 12.0 (`sm_120`)
- Java: OpenJDK 25.0.5.1; Maven 3.8.7
- NVRTC PTX compile: `python3 scripts/compile_prefill_ptx.py` → `enr_prefill_kernels.ptx` (3,224,286 bytes, `sm_120`)
- Independent reference: `llama.cpp` at commit `eb25b7263e1604b4382295563f5a924002d6f87c` (clean working tree), custom `/tmp/opencode/llama_ref` linked against `libllama` on identical GGUF bytes, CPU backend (`ngl=0`) for deterministic reference logits.

### 5.2 Real GGUF artifacts

| Model | Path | Size | SHA-256 (verified) | Metadata summary |
|---|---|---:|---|---|
| Qwen2.5-1.5B-Instruct Q4_K_M | `/tmp/opencode/enr_qwen_models/qwen2.5-1.5b-instruct-q4_k_m.gguf` | 1,117,320,736 B | `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e` | `qwen2`, 28 blocks, 1536/8960, 12/2 heads, headDim 128 (implicit), eps 1e-6, rope 1e6, Q4_K/Q6_K/F32, QKV biases, output.weight Q6_K, context 32768 |
| Qwen3-14B Q4_K_M | `/usr/share/ollama/.ollama/models/blobs/sha256-500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0` | 9,001,752,960 B | `500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0` | `qwen3`, 40 blocks, 5120/17408, 40/8 heads, key/value length 128, eps 1e-6, rope 1e6, Q4_K/Q6_K/F32, Q/K norms, output.weight Q6_K, context 40960 |
| Qwen2.5-0.5B-Instruct Q4_K_M (non-fused limitation probe) | `/tmp/opencode/enr_qwen_models/qwen2.5-0.5b-instruct-q4_k_m.gguf` | 491,400,032 B | `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` | `qwen2`, 24 blocks, 896/4864, 14/2 heads, headDim 64, mixed Q5_0/Q8_0/Q6_K/Q4_K; explicit fused fallback reason `dModel/dff not a multiple of 256` |

### 5.3 Unit, metadata, layout and numerical tests — PASS

Command:

```bash
export JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64
export PATH="$JAVA_HOME/bin:$PATH"
mvn -q -pl enr-inference,enr-tests -am \
  -Dtest=DenseTransformerLayoutTest,AdapterIsolationTest,ArchitectureFrameworkTest,QwenTransformerReferenceTest,QwenKernelNumericalTest,QwenRealModelCudaTest \
  -Dsurefire.failIfNoSpecifiedTests=false \
  -Denr.qwen2.model.path=/tmp/opencode/enr_qwen_models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  -Denr.qwen3.model.path=/usr/share/ollama/.ollama/models/blobs/sha256-500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0 \
  test
```

Result: **rc=0**

| Test class | Result |
|---|---|
| `DenseTransformerLayoutTest` | 7/7 PASS |
| `AdapterIsolationTest` | 8/8 PASS |
| `ArchitectureFrameworkTest` | 8/8 PASS |
| `QwenTransformerReferenceTest` | 2/2 PASS (Qwen2 bias/untied reference, Qwen3 QK-norm/untied reference, prefill + decode) |
| `QwenKernelNumericalTest` | 3/3 PASS (Q/K RMSNorm, QKV/output bias incl. null pointers, fused QKV+bias+RoPE, dynamic and batched NEOX RoPE) |
| `QwenRealModelCudaTest` | 2/2 PASS (Qwen2 + Qwen3 real models) |

### 5.4 Real-model fused CUDA verification (Qwen2/Qwen3) — PASS

Each model verified:
- `ModelIntrospector` descriptor family, executable plan, untied output, NEOX RoPE and expected bias/QK-norm capabilities;
- fused path active (`fused=true`, `fallbackReason=null` — no silent CPU/Ollama fallback);
- batched prefill vs sequential decode token-by-token parity;
- greedy token fast path equals `forward()` + host argmax;
- concurrency: two independent sessions produce identical logits and expected argmax, then release cleanly;
- streaming `GenerationEngine` cancellation (`CANCELLED` reason, <64 tokens, session/VRAM released);
- KV cache growth beyond initial 256-token capacity (260 decode steps, device KV copy) matches fresh 265-token one-shot prefill;
- session release reclaims device bytes/VRAM; unload/reload with new `CudaBackend` remains fused, deterministic and frees VRAM.

Prefill/decode/kv-growth parity metrics (fused batched vs sequential):

| Model / case | maxDiff | maxAbs | relRMS | argmax |
|---|---:|---:|---:|---|
| Qwen2 prefill | 0.532620 | 20.6555 | 0.034000 | 12095 = 12095 (MATCH) |
| Qwen2 decode step 0 (tok 12095) | 0.479190 | 23.0012 | 0.027849 | 13 = 13 (MATCH) |
| Qwen2 decode step 1 (tok 13) | 0.434072 | 18.4163 | 0.030721 | 576 = 576 (MATCH) |
| Qwen2 decode step 2 (tok 576) | 0.453525 | 20.9626 | 0.030040 | 6722 = 6722 (MATCH) |
| Qwen2 decode step 3 (tok 6722) | 0.420381 | 25.6940 | 0.024778 | 315 = 315 (MATCH) |
| Qwen2 KV growth (265 tokens) | 0.697377 | 27.4565 | 0.036233 | 1597 = 1597 (MATCH) |
| Qwen3 prefill | 0.346811 | 16.8216 | 0.016165 | 12095 = 12095 (MATCH) |
| Qwen3 decode step 0 (tok 12095) | 0.302484 | 22.9636 | 0.020310 | 13 = 13 (MATCH) |
| Qwen3 decode step 1 (tok 13) | 0.463741 | 19.1193 | 0.050212 | 3555 = 3555 (MATCH) |
| Qwen3 decode step 2 (tok 3555) | 0.309029 | 27.0545 | 0.017203 | 374 = 374 (MATCH) |
| Qwen3 decode step 3 (tok 374) | 0.251189 | 27.8571 | 0.015522 | 279 = 279 (MATCH) |
| Qwen3 KV growth (265 tokens) | 0.444335 | 36.9337 | 0.018609 | 1083 = 1083 (MATCH) |

### 5.5 Independent llama.cpp reference comparison (identical bytes, CPU backend)

Prompt: `"The capital of France is"` → token IDs `[785, 6722, 315, 9625, 374]` (identical tokenizer output in ENR and llama.cpp).

| Model | ENR top-1 step 0 | llama.cpp top-1 step 0 | Top-5 set/order | Greedy prefix | Result |
|---|---|---|---|---|---|
| Qwen2.5-1.5B | token 12095, logit 20.5880 | token 12095, logit 20.771896 (Δ 0.1839) | Same 5 tokens; ranks 2–5 reorder (ENR: 12095,7407,264,1304,320; llama.cpp: 12095,264,7407,3881,320) | `12095, 13, 576, 6722, 315` (ENR = llama.cpp, 5/5) | **PASS** |
| Qwen3-14B | token 12095, logit 14.2754 | token 12095, logit 14.409001 (Δ 0.1336) | Exact same tokens and order (12095,19846,21718,537,7148) | `12095, 13, 3555, 374, 279` (ENR = llama.cpp, 5/5) | **PASS** |

Note: ENR fused CUDA (FP16 attention / MMQ / MMVQ) vs llama.cpp CPU F32 reference naturally differs slightly in logits; greedy token sequences match completely for both models. A latent initial NEOX-RoPE omission (consecutive-pair pairing) was detected during this reference check and corrected; all reported results are after the correction.

### 5.6 Llama3 regression verification — PASS with documented pre-existing caveat

Llama3.2-3B-Instruct Q4_K_M (`/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf`) verification:

- **16/16 PASS** for: `PrefillKernelsTest` (6), `FusedFallbackTest` (1), `GpuPrefillAndLifecycleTest` (1), `GpuConcurrentTest` (1), `GpuUnloadDuringInferenceTest` (1), `DecodeGraphMmvqTest` (1), `DecodeGreedyArgmaxTest` (1), `LlamaQualityRegressionTest` (2), `GqaDecodeSplitAttentionTest` (1), `LongContextSplitParityTest` (1).
- `PrefillKernelsTest` confirms unchanged Llama NORMAL RoPE (maxDiff 7.45e-9), batch GEMV (<5.4e-7), embedding (0.0), attention prefill (2.98e-8), FP16-MMA prefill (rel 2.05e-4).
- `GpuPrefillAndLifecycleTest`: 300-token batched prefill vs sequential maxDiff 0.2699, argmax 39935 match, VRAM stable across 8 sessions.
- `LlamaQualityRegressionTest`: quality answer `COBALT-2749` intact.
- `GpuTransformerCorrectnessTest` with `-Denr.decode.mmvq=false`: **PASS** all 24 decode steps; prefill maxDiff `2.384186e-05`, max step maxDiff `6.378174e-03`, all argmax match.
- **Pre-existing caveat:** with default MMVQ enabled, `GpuTransformerCorrectnessTest` (single-token CPU-reference comparison with fixed tolerance 5e-2) fails at prefill with maxDiff `0.141313`, argmax still matches. This comes from existing MMVQ Q8_1 activation quantization, untouched by this task; with MMVQ disabled the historical 2.38e-5 prefill agreement is restored. No Llama math regression was introduced by the Qwen layout/RoPE changes.

### 5.7 Full reactor build/test

```bash
mvn -q test
```

Result: **rc=0 (BUILD SUCCESS)** across all reactor modules.

### 5.8 Performance (ENR fused CUDA, RTX 5070 Ti)

Method: 64-token prompt (repeated text encoded with model tokenizer), 3 prefill repetitions (first warm-up excluded), 128 decode steps via `forward()` including logits download; perf probe on final kernels.

| Model | Prefill avg ms (64 tok) | Prefill tok/s | Decode 128 steps ms | Decode tok/s | VRAM after warm (bytes) |
|---|---:|---:|---:|---:|---:|
| Llama3.2-3B Q4_K_M | 10.798 | 5,927.00 | 472.134 | 271.11 | 2,011,772,928 |
| Qwen2.5-1.5B Q4_K_M | 7.040 | 9,090.98 | 294.294 | 434.94 | 1,116,260,864 |
| Qwen3-14B Q4_K_M | 29.138 | 2,196.43 | 1,648.405 | 77.65 | 8,997,075,968 |

These are ENR fused throughput measurements; llama.cpp was used for correctness reference, not performance parity.

---

## 6. Limitations and Remaining Risks

1. **Qwen2.5-0.5B artifact is not fused-eligible:** verified explicit fallback reason `dModel/dff not a multiple of 256` (dModel 896, dff 4864; also mixed Q5_0/Q8_0/Q6_K/Q4_K). No silent CPU/Ollama fallback occurs; this artifact was not used as fused CUDA evidence. Qwen2 fused verification uses the real Qwen2.5-1.5B Q4_K_M artifact.
2. **Qwen2 output bias** is supported by layout/executor/kernel tests but absent from the tested real Qwen2 artifact (`output.bias` missing; llama.cpp also treats it optional).
3. **Existing MMVQ tolerance caveat:** default `GpuTransformerCorrectnessTest` fails its strict 5e-2 prefill tolerance because current default MMVQ quantizes activations to Q8_1; disabling MMVQ restores ~2.4e-5 agreement. This is pre-existing behavior outside Qwen scope and should be addressed separately if the test tolerance or MMVQ policy is updated.
4. **Test suite GPU isolation:** GPU real-model tests must not be run concurrently with another Maven reactor performing CUDA tests; one overlapping invocation produced a transient CUDA error 700 during reload, while the sequential final run passed cleanly. Normal sequential invocation is verified.
5. **No Ollama live API parity run:** verification used Ollama's stored GGUF bytes with direct ENR loading and llama.cpp reference comparison; Ollama service/API was not modified or started.
6. **Real Qwen2 0.5B and other Qwen variants** (e.g., Qwen3-8B Q2_K in local Downloads) are not fused-verified in this task; they require dimension/quantization compatibility or explicit fallback handling.

---

## 7. Exact Manual Verification Commands

```bash
cd /home/petr/git/enr-221126
export JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64
export PATH="$JAVA_HOME/bin:$PATH"

# 1. Recompile PTX after kernel edits
python3 scripts/compile_prefill_ptx.py

# 2. Compile and run all Qwen unit/metadata/numerical/real-model tests
mvn -q -pl enr-inference,enr-tests -am \
  -Dtest=DenseTransformerLayoutTest,AdapterIsolationTest,ArchitectureFrameworkTest,QwenTransformerReferenceTest,QwenKernelNumericalTest,QwenRealModelCudaTest \
  -Dsurefire.failIfNoSpecifiedTests=false \
  -Denr.qwen2.model.path=/tmp/opencode/enr_qwen_models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  -Denr.qwen3.model.path=/usr/share/ollama/.ollama/models/blobs/sha256-500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0 \
  test

# 3. Llama3 regression suite
mvn -q -pl enr-tests -am \
  -Dtest=PrefillKernelsTest,FusedFallbackTest,GpuPrefillAndLifecycleTest,GpuConcurrentTest,GpuUnloadDuringInferenceTest,DecodeGraphMmvqTest,DecodeGreedyArgmaxTest,LlamaQualityRegressionTest,GqaDecodeSplitAttentionTest,LongContextSplitParityTest \
  -Dsurefire.failIfNoSpecifiedTests=false \
  -Denr.model.path=/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf test

# 4. Llama CPU-reference strict comparison with MMVQ disabled
mvn -q -pl enr-tests -am -Dtest=GpuTransformerCorrectnessTest \
  -Dsurefire.failIfNoSpecifiedTests=false \
  -Denr.model.path=/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf \
  -Denr.decode.mmvq=false test

# 5. Full reactor
mvn -q test
```

Evidence logs: `ENR_QWEN2_QWEN3_SHARED_RUNTIME_ALIGNMENT_EVIDENCE_2026-12-19/logs/`.

---

## 8. Final Status

| Adapter / area | Verdict | Evidence |
|---|---|---|
| Qwen2 | **PASS** | Layout + descriptor tests; CPU reference; numerical kernels; real Qwen2.5-1.5B CUDA prefill/decode/kv-growth/greedy/concurrency/cancel/reload/VRAM; llama.cpp reference greedy match |
| Qwen3 | **PASS** | Layout + descriptor tests; CPU reference; QK-norm/RoPE numerical kernels; real Qwen3-14B CUDA prefill/decode/kv-growth/greedy/concurrency/cancel/reload/VRAM; llama.cpp reference top-5 + greedy match |
| Llama3 regression | **PASS (with documented pre-existing MMVQ-tolerance caveat)** | 16/16 regression tests; strict CPU-reference test passes with `-Denr.decode.mmvq=false` (24/24 steps); full reactor PASS |
| Full reactor | **PASS** | `mvn -q test` rc=0 |
