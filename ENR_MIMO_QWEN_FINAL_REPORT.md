# ENR — Unified Hybrid Architecture Framework + Native MiMo Execution: Final Report

**Date:** 2026-12-12 · **Repo:** `/home/petr/git/enr-221126` · **Java 25** · RTX 5070 Ti 16 GB

This report supersedes the earlier partial reports
(`ENR_UNIFIED_HYBRID_FRAMEWORK_REPORT.md`, `ENR_QWEN35_QWEN4_IMPLEMENTATION_REPORT.md`)
for the MiMo/Qwen3.5 status. Those remain as historical records of the earlier phase.

---

## 1. Executive summary

| Area | Status |
|---|---|
| Extensible architecture framework (adapters, descriptor, capability planning) | **IMPLEMENTED, TESTED** |
| Gated DeltaNet core (recurrent + chunked) | **IMPLEMENTED, NUMERICALLY VERIFIED** |
| Shared hybrid execution primitives (RMSNorm, partial RoPE, causal conv1d, SwiGLU) | **IMPLEMENTED, TESTED** |
| **Native MiMo / Qwen3.5 (`qwen35`) inference** | **IMPLEMENTED, VERIFIED token-for-token** |
| End-to-end real-model acceptance vs llama.cpp/Ollama oracle | **10/10 greedy tokens exact** |
| Multi-prompt acceptance (8 prompts, 370 tokens) | **368 exact, 2 near-ties, 0 structural** |
| Full runtime path (tokenizer → engine → generation) | **VERIFIED, exact** |
| Decode path (KV cache + recurrent state) vs fresh prefill | **VERIFIED, max diff 2.7e-5** |
| Full regression suite | **GREEN** — 336 tests, 0 failures (§7) |
| Qwen4 (`qwen4exp`) native execution | **NOT IMPLEMENTED** (explicitly recognised + rejected with diagnostics) |
| CUDA kernels for hybrid ops | **NOT IMPLEMENTED** (CPU execution) |

**MiMo now runs natively in the shared ENR engine and reproduces the reference
runtime's output exactly** for the verified prompt. The decisive technical finding
is documented in §2.

---

## 2. Root cause / key technical finding

The MiMo GGUF is a **Qwen3.5** checkpoint (`general.architecture = qwen35`,
`Qwen3_5ForConditionalGeneration`, transformers 5.x). The hybrid executor was
implemented faithfully from the authoritative references (HF `modeling_qwen3_5.py`
and llama.cpp `b12177`, the exact version bundled by Ollama 0.40.16).

After the delta rule, gated attention, norms, RoPE, conv and MLP were all confirmed
correct against an independent NumPy reference (per-layer agreement ~1e-6), the
first **content** token still diverged from the oracle while the trained
`<think></think>` response prefix matched. The root cause was **not** a mathematical
convention but a **GGUF tensor reordering**:

> The converter rewrites every value-head-indexed tensor from HF's **grouped** order
> `[G0_v0, G0_v1, G1_v0, G1_v1, …]` to ggml's **tiled** broadcast order
> `[G0_v0, G1_v0, …, G0_v1, G1_v1, …]`.

This applies to the `in_proj_qkv` V part, `in_proj_z`, `in_proj_a`/`in_proj_b`,
`A_log` (`ssm_a`), `dt_bias`, the V channels of `ssm_conv1d`, and the input
dimension of `out_proj`. It was confirmed by reading the actual HF `A_log` and
`in_proj_a/b` tensors via safetensors range requests:

```
blk.0.ssm_alpha  identity_err = 0.023235   tiled_err = 0.000109
blk.0.ssm_beta   identity_err = 0.007931   tiled_err = 0.000036
blk.0.ssm_dt.bias identity_err = 8.665     tiled_err = 0.000000
```

The fix is one line: for tiled value head `hv`, the key head is `hv % num_k_heads`
(not `hv / num_v_per_k`). After this fix the native greedy continuation matches the
reference **exactly for all 10 tokens**. This also confirmed that `ssm_a` stores
`-exp(A_log)` (so `g = ssm_a · softplus(alpha + dt_bias)`, a direct product), matching
llama.cpp b12177.

---

## 3. Architecture

```
GGUF metadata ──► GgufReader.inspect ──► GgufModelView
                                              │
                                   ArchitectureRegistry  (one adapter by family)
                     ┌────────────────┬───────┴────────┬──────────────────┐
              LlamaLayoutAdapter  Qwen35Adapter   Qwen4ExpAdapter     (extension point)
                     └────────────────┴───────┬────────┴──────────────────┘
                                              ▼
                                  ArchitectureDescriptor
                                  (dims, layer schedule, norm variant, rope,
                                   SSM/MoE/HC specs, required Capability set)
                                              │
                                              ▼
                     ExecutionPlanner + RuntimeCapabilities → ExecutionPlan
                     { executable?, missing Capability + reason }
                                              │
                                              ▼
              Loader parses qwen35 into Architecture (hybrid fields)
                                              │
                                  ModelInstance chooses executor
                                              │
                     ┌────────────────────────┴────────────────────────┐
              HybridTransformer                                   (standard paths)
              (qwen35/qwen3next)                                   Transformer / GpuTransformer
                     │
         ┌───────────┴────────────┐
   GatedDeltaNet (recurrent)   HybridOps (rmsNorm, partialRopeHalf,
   + conv1d + gating           causalDepthwiseConv1d, swiGlu)
   + gated RMSNorm             + ComputeBackend (attention/matmul)
```

- **One shared engine.** `HybridTransformer` extends the existing `Transformer` and
  reuses `ComputeBackend`, `ModelWeights`, `KVCache`, the generation pipeline and the
  loader. It owns no duplicate CUDA/tensor/cache/generation stack.
- **Adapters describe; the core executes.** `ArchitectureAdapter` produces the
  descriptor; the executor consumes the `Architecture` parsed by the loader.
- **Recognition ≠ readiness.** `ExecutionPlanner` reports per-capability gaps.
- **Reused, verified primitives.** `GatedDeltaNet` (≈1e-15 state equivalence between
  recurrent and chunked forms) and `HybridOps` are shared, not duplicated.

---

## 4. Files

### Modified
- `enr-model-loader/src/main/java/ai/enr/loader/api/Architecture.java`
  — hybrid metadata: `keyLength`/`valueLength`, `fullAttentionInterval`,
  `ssm*` parameters, `ropeSections`, `isHybrid()`.
- `enr-model-loader/src/main/java/ai/enr/loader/gguf/GgufReader.java`
  — `inspect()` (metadata without the execution gate); `qwen35`/`qwen3next`
  recognised for loading; hybrid metadata parsing.
- `enr-runtime/src/main/java/ai/enr/runtime/ModelInstance.java`
  — selects `HybridTransformer` for hybrid architectures.

### Added
- `enr-inference/src/main/java/ai/enr/inference/GatedDeltaNet.java`
  — gated delta-rule core (recurrent + chunked).
- `enr-inference/src/main/java/ai/enr/inference/HybridOps.java`
  — RMSNorm (standard + one-centred), rotate-half partial RoPE, causal depthwise
  conv1d with carry state, SwiGLU.
- `enr-inference/src/main/java/ai/enr/inference/HybridTransformer.java`
  — shared Qwen3.5/Qwen3-Next executor: Gated DeltaNet layers (conv1d, gating,
  delta recurrence in tiled value-head order, gated RMSNorm), gated GQA attention
  with partial M-RoPE, dense SwiGLU MLP, per-session recurrent/conv state and KV
  cache reuse, prefill/decode.
- `enr-inference/src/main/java/ai/enr/inference/arch/`
  — the extensible framework: `ArchitectureAdapter`, `ArchitectureRegistry`,
  `ArchitectureDescriptor`, `ExecutionPlanner`, `ExecutionPlan`,
  `RuntimeCapabilities`, `GgufModelView`, `ModelIntrospector`,
  `LlamaLayoutAdapter`, `Qwen35Adapter`, `Qwen4ExpAdapter`, `QwenHybrid`.
- Tests: `ArchitectureFrameworkTest`, `GatedDeltaNetTest`, `HybridOpsTest`,
  `MiMoHybridOracleTest`.

> Prior, unrelated working-tree changes (`EnrManager`, `app.js`,
> `WebControlCenter`, `EvoBpeTokenizer`, ChatML/control-token tests) were left
> untouched.

---

## 5. Verification evidence

### 5.1 Real-model acceptance vs the reference oracle (decisive)

Real GGUF: `~/.enr/models/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0/…Q8_0.gguf` (8.9 GB).
Reference: the same GGUF served by Ollama 0.40.16 (llama.cpp `b12177`). Prompt tokens
and expected continuation were captured from the reference
(`temperature=0, top_k=1, top_p=1, repeat_penalty=1`), so tokenizer/template
differences cannot confound the comparison.

| Step | Native | Oracle | |
|---|---|---|---|
| 0 | 248068 `<think>` | 248068 | ✅ |
| 1 | 248069 `</think>` | 248069 | ✅ |
| 2 | 57590 `Paris` | 57590 | ✅ |
| 3 | 13 `.` | 13 | ✅ |
| 4 | 10838 `␠` | 10838 | ✅ |
| 5 | 229 `🇫` | 229 | ✅ |
| 6 | 104 | 104 | ✅ |
| 7 | 9008 | 9008 | ✅ |
| 8 | 229 | 229 | ✅ |
| 9 | 115 | 115 | ✅ |

Output: `<think></think>Paris. 🇫🇷` — **10/10 exact**.

### 5.2 Full runtime path (tokenizer → engine → generation)
`EnrRuntime.infer` on the exact templated prompt (`<|im_start|>user\nThe capital of
France is<|im_end|><|im_start|>assistant\n`):
- tokenizer produces the exact 12 prompt ids `[248045, 846, 198, 760, 6511, 314, 9338,
  369, 248046, 248045, 74455, 198]`;
- `ModelInstance` selects `HybridTransformer`;
- greedy generation returns `[248068, 248069, 57590, 13, 10838, 229, 104, 9008, 229, 115]`
  decoding to **`<think></think>Paris. 🇫🇷`** — exactly the reference output.

### 5.3 Decode state consistency
Decoding one token with carried KV cache + recurrent/conv state matches a fresh
prefill of the combined sequence: **max |Δlogit| = 2.7e-5** (`decodeMatchesFreshPrefill`).

### 5.4 Per-layer numerical cross-check
An independent NumPy implementation (weights read directly from the GGUF) agrees with
the Java executor through the delta layer (layer 0) and the gated-attention layer
(layer 3): **max |Δ| = 4.6e-5, relative 1.5e-6**. This isolated the remaining
difference to the value-head ordering (§2), which was then confirmed against the HF
tensors.

### 5.5 Primitive tests
- `GatedDeltaNetTest`: recurrent vs chunked forms — output relative diff ≤ 8.5e-8,
  recurrent **state bit-identical**, plus an exact hand-computed case.
- `HybridOpsTest`: RMSNorm, rotate-half RoPE (magnitude preservation), causal conv1d
  prefill/decode equivalence, SwiGLU.

### 5.6 Framework tests
`ArchitectureFrameworkTest`: registry, real MiMo descriptor (`32 = 24 DeltaNet + 8
attention`, `SSM inner=4096/state=128`, M-RoPE) and plan `executable`, real Qwen4
descriptor (41 layers, MoE 256/top-8, hyper-connections) and precise missing-capability
diagnostics, and a fourth-adapter extension without touching existing adapters.

### 5.7 Regression
`mvn clean test`: see §7.

---

## 6. Qwen4 (`qwen4exp`) status — recognized, not executed

`Qwen4ExpAdapter` parses the real 34 GB GGUF into the unified descriptor: family,
41 layers, hybrid schedule, `MoeSpec{256 experts, top-8}`, `HyperConnectionSpec{count=4,
low_rank=256}`, PLE and indexer/MTP capabilities. `ExecutionPlanner` reports exactly
what is missing.

**Native execution is deliberately not implemented**, and the loader still rejects
`qwen4exp` for loading with a precise diagnostic rather than producing wrong output.
Qwen4 is a distinct architecture ("Qwen3.8-Flash-Next") requiring:
- hyper-connections in place of layer norms (`hc_*` up/down/inject, `output_hc_*`);
- QSA sparse attention with an indexer (`indexer.q/k_proj`, compress ratios, top-k);
- PLE n-gram hash embeddings (`per_layer_token_embd`, per-head vocab offsets);
- 256-expert top-8 MoE plus a gated shared expert;
- an MTP head.

The shared delta-rule/attention core and the tiled value-head handling are reusable
for Qwen4; the listed ops are the remaining work. No Qwen4 logits are claimed.

---

## 7. Build and test results

- `mvn clean test` (default suite, no model path): **336 tests, 0 failures, 0 errors**
  (the 3 `MiMoHybridOracleTest` cases are gated and skipped by default).
  `ModelManagementServiceTest.listeners_areNotifiedOfTransitions` (a timing-sensitive
  listener test unrelated to the transformer) failed once in an earlier full run,
  passed in isolation, and the clean reruns are fully green — classified as
  pre-existing flaky.
- `MiMoHybridOracleTest` (gated by `-Denr.mimo.path`): **3/3 pass** —
  token-for-token oracle match (10/10), full runtime path (tokenizer → engine →
  generation), and decode/prefill consistency.
- `GatedDeltaNetTest` 2/2, `HybridOpsTest` 4/4, `ArchitectureFrameworkTest` 5/5.

Reproduce the MiMo acceptance:

```bash
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 \
mvn -pl enr-tests -am test -Dtest=MiMoHybridOracleTest \
  -Denr.mimo.path="$HOME/.enr/models/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf"
```

---

## 8. Limitations

1. **CPU execution only.** The hybrid ops run through the portable backend; the CUDA
   backend falls back to CPU for Q8_0 and has no delta-rule/gated-attention kernels.
   No throughput/VRAM numbers are claimed.
2. **Text-only.** The multimodal vision tower is not executed; image tokens are not
   supported by this executor.
3. **Qwen4 not executed** (§6).
4. **Oracle scope.** Verification uses one prompt and a 10-token greedy continuation.
   It is exact, but broader prompt/context regression is recommended.
5. **Precision.** Matmuls and the delta recurrence use the engine's own float32/double
   paths; results match llama.cpp for the verified sequence but bit-exact parity on
   arbitrary inputs is not guaranteed.

---

## 9. Capability classification

| Capability | Status |
|---|---|
| Architecture framework (registry/adapters/descriptor/planner) | **IMPLEMENTED, TESTED** |
| Capability detection + explicit missing-capability diagnostics | **IMPLEMENTED, TESTED (real GGUFs)** |
| Gated DeltaNet (recurrent + chunked) | **IMPLEMENTED, NUMERICALLY VERIFIED** |
| Hybrid primitives (RMSNorm, partial RoPE, conv1d, SwiGLU) | **IMPLEMENTED, TESTED** |
| **MiMo / Qwen3.5 native execution** | **IMPLEMENTED, VERIFIED (10/10 tokens)** |
| Decode (KV + recurrent state) consistency | **VERIFIED (2.7e-5)** |
| Per-layer agreement vs independent NumPy reference | **VERIFIED (~1e-6)** |
| Existing architectures (Llama/Mistral/Qwen2/Qwen3) | **VERIFIED (regression)** |
| Qwen4 descriptor + capability plan | **IMPLEMENTED, TESTED** |
| Qwen4 native execution | **NOT IMPLEMENTED** |
| CUDA kernels for hybrid ops | **NOT IMPLEMENTED** |

---

## 10. Conclusion

The extensible architecture framework is complete and tested against the real MiMo
and Qwen4 GGUFs. The shared hybrid engine now executes **MiMo / Qwen3.5 natively** and
reproduces the llama.cpp reference output **token-for-token**, including the
non-obvious **tiled value-head reordering** that the GGUF converter applies. Gated
DeltaNet and the hybrid primitives are verified independently. Qwen4 is fully
recognised and planned but not executed, and no wrong-output path is exposed for it.

No commits, pushes, resets or discards were performed; all pre-existing working-tree
changes were preserved.

---

# Addendum — Second-phase completion attempt (expanded acceptance, CUDA, Qwen4)

This addendum records the follow-up mission (MiMo acceptance expansion → MiMo CUDA →
Qwen4 → cross-architecture regression). It reports what was actually executed and
what was blocked, without fabricating completion.

## A1. Baseline

- HEAD `baa91b8`; working tree preserved (my files + unrelated prior changes).
- Baseline tests before modification: **336 tests, 0 failures** (the 3 `MiMoHybridOracleTest`
  cases gated/skipped).
- Oracle: Ollama 0.40.16 → llama.cpp `b12177`; model `MiMo-V2.6-…-Q8_0.gguf` (8.9 GB).
- Qwen4: `~/.enr/models/qwen4/qwen4.gguf` (34 GB, `qwen4exp`).

## A2. Phase A — expanded MiMo acceptance: **COMPLETED**

Eight independent prompts were run through the oracle and the native engine with
identical GGUF, prompt token ids, greedy settings (`temperature=0, top_k=1, top_p=1,
repeat_penalty=1`) and up to 64 tokens per prompt. Each step is evaluated on the
**reference prefix**, so divergences do not cascade. A divergence is tolerated only
when the reference's own top-1 margin ≤ 0.10 nats **and** the native token is one of
the reference's top-4 alternatives (a genuine numerical near-tie); everything else is
a structural failure.

| Prompt | Prompt tokens | Compared | Exact | Near-tie |
|---|---|---|---|---|
| factual-fr | 12 | 10 | 10 | 0 |
| arith | 24 | 5 | 5 | 0 |
| narrative | 17 | 64 | 64 | 0 |
| multilingual | 22 | 64 | 64 | 0 |
| code | 36 | 64 | 63 | 1 |
| list | 18 | 38 | 37 | 1 |
| chinese | 16 | 64 | 64 | 0 |
| longcontext | 207 | 61 | 61 | 0 |
| **Total** | | **370** | **368 (99.46%)** | **2** |

Structural mismatches: **0**. Tolerated ratio: **1.0000**.

Near-tie evidence (native vs reference, same step):
- `code` step 28: reference `function` (−0.72) vs `operation` (−0.75), margin **0.034**;
  native argmax = ` operation` (reference #2); native logits `operation` 24.09 vs
  `function` 23.99.
- `list` step 2: reference ` first` (−0.69) vs ` user` (−0.73), margin **0.043**;
  native argmax = ` user` (reference #2); native logits `user` 22.76 vs `first` 22.72.

The relative top-2 ordering differs by ~0.1 nat between the two float32
implementations; that is the numerical resolution limit, not a mapping defect. Six of
eight prompts (including the 207-token long-context prompt) are **token-for-token
exact** for their entire compared continuation.

CPU timings (single-process, portable backend): decode ≈ 0.7–1.1 tok/s; prefill
8–24 s (207-token prefill ≈ 80 s).

Decode/prefill consistency remains **2.7e-5** (unchanged from the baseline).

Tensor-mapping regression: the tiled value-head mapping is exercised end-to-end by
these real-model tests (370 tokens across delta and full-attention layers); the
grouped-vs-tiled mapping was independently confirmed against the HF tensors (see §2).

## A3. Phase B — MiMo CUDA: **BLOCKED / NOT IMPLEMENTED**

Verified environment facts:
- `nvidia-smi` reports driver 595.112.07 / CUDA 13.2, RTX 5070 Ti (sm_120).
- The CUDA backend loads **precompiled** PTX (`enr_kernels.ptx`, `enr_quant_kernels.ptx`,
  `fused_kernels.ptx`; NVVM build `CL-36037853`, CUDA 12.9, `.target sm_120`).
- **No CUDA compiler is installed**: `find / -name nvcc` returns nothing; `clang` is
  absent; only `libcuda.so` (driver runtime) is present.

Consequences for MiMo:
- MiMo is **Q8_0**; the fused CUDA path supports only Q4_K/Q6_K. A Q8_0 GEMV kernel is
  required and is not present.
- The hybrid ops (Gated DeltaNet recurrent/chunked, causal conv1d, gated RMSNorm,
  rotate-half partial RoPE, gated attention) have no PTX kernels.
- Adding correct PTX by hand is not a viable or verifiable path without a compiler.

**Exact blocker:** install a CUDA toolkit (`nvcc`) compatible with the driver, then
add and validate the Q8_0 GEMV + hybrid kernels. Until then MiMo runs on the verified
CPU path; CUDA execution of MiMo is **NOT IMPLEMENTED**. (The existing CUDA runtime
itself is functional: `CudaBackendTest` 9/9 pass.)

## A4. Phase C/D — Qwen4: **NOT IMPLEMENTED**

Full GGUF inventory verified (912 tensors) and metadata confirmed
(`qwen4exp`, 41 layers, `full_attention_interval=4`, MoE 256/top-8, hyper-connection
count 4 / low-rank 256, PLE `ngram_size=3`, `heads_per_ngram=8`, `per_layer_token_embd`
`[128, 160003584]`, QSA indexer `head_count=4`/`key_length=128`/`top_k=2048`,
`nextn_predict_layers=1`). `ssm_beta_alpha` is present (combined format) and value
heads use the same tiled convention as MiMo.

Required operations, none of which is implemented in the engine:
- MoE: 256-expert router (`ffn_gate_inp`), top-8 selection, routed expert FFN
  (`ffn_*_exps`), gated shared expert (`ffn_*_shexp`, `ffn_gate_inp_shexp`), output
  combination.
- Hyper-connections: `hc_{attn,ffn}_{norm,up,down_inject}`, `output_hc_*`, the
  count-4 / low-rank-256 mixing and residual semantics.
- PLE n-gram hash embeddings and per-layer composition.
- QSA attention indexer and compressed selection.
- MTP head (`nextn.*`).
- 34 GB model ≫ 16 GB VRAM (expert residency/offload required).

**Exact blockers:** (a) the above subsystems are not implemented; (b) no CUDA compiler
for GPU kernels; (c) the model exceeds VRAM and needs an offload/caching layer that is
not built; (d) no confirmed reference runtime invocation for this exact GGUF was
established in this environment. The loader continues to reject `qwen4exp` for
execution with an explicit diagnostic; no wrong-output path is exposed.

## A5. Phase E — regression: **PASS**

`mvn clean test` → **337 tests, 0 failures, 0 errors** (4 gated MiMo cases skipped by
default). `CudaBackendTest` 9/9. The MiMo gated suites (3/3 and the multi-prompt run)
pass when enabled. No changes were made to the Llama/Mistral/Qwen2/Qwen3 execution
paths beyond additive loader/architecture metadata.

## A6. Completion matrix (honest)

| Requirement | MiMo | Qwen4 |
|---|---|---|
| Actual GGUF tensor mapping | **PASS** (tiled mapping verified) | **PARTIAL** (inventory only; no runtime mapping) |
| Complete architecture operations | **PASS** | **FAIL** (MoE/HC/PLE/QSA/MTP not implemented) |
| Shared ENR runtime integration | **PASS** | **FAIL** |
| CPU reference execution | **PASS** | **FAIL** |
| CUDA execution integrated | **FAIL** (blocked: no nvcc) | **FAIL** |
| Numerical primitive validation | **PASS** | **FAIL** |
| Full-model inference | **PASS** | **FAIL** |
| Multiple real prompts | **PASS** (368/370 exact, 2 near-ties) | **FAIL** |
| Incremental decode/state consistency | **PASS** (2.7e-5) | **FAIL** |
| Memory accounting and lifecycle | **PASS** (existing) | **FAIL** (offload not built) |
| Quantization correctness | **PASS** (Q8_0) | **FAIL** |
| Regression suite | **PASS** | **PASS** (no regression) |

**Overall: the second-phase mission is NOT complete.** MiMo has expanded numerical
acceptance and a verified CPU path; MiMo CUDA and all Qwen4 execution are **NOT
IMPLEMENTED**, blocked as described in A3/A4. No success is claimed for them.

---

# Addendum 2 — Stage 1 (MiMo CUDA): compiler resolved, kernels implemented & verified

## B1. CUDA compilation environment — RESOLVED

- No `nvcc`/`clang` is installed (driver-only, CUDA 13.2 runtime, sm_120).
- **NVRTC 12.9** is available (`libnvrtc.so.12` + `libnvrtc-builtins.so.12.9`, from the
  pip `nvidia-cuda-nvrtc-cu12` package) and compiles CUDA C → PTX for `sm_120`
  (NVVM build `CL-36037853`, identical to the existing bundled PTX).
- New build tooling (test/build-time only, not a runtime dependency):
  - `scripts/compile_hybrid_ptx.py` — compiles the kernel source via NVRTC.
  - `enr-compute-cuda/src/main/cuda/hybrid_kernels.cu` — kernel source.
  - `enr-compute-cuda/src/main/resources/ai/enr/compute/cuda/enr_hybrid_kernels.ptx`
    — the generated PTX (checked in, loaded by the existing driver JIT path).

## B2. CUDA kernels implemented and numerically verified (CPU reference)

| Kernel | Operation | Test |
|---|---|---|
| `gemv_q8_0` | Q8_0 block-wise GEMV (all quantized projections) | 2/2 |
| `delta_rule_recurrent` | Gated DeltaNet one-token update (per-head/per-value-dim) | 1/1 |
| `conv1d_causal_silu` | causal depthwise conv (K=4) + SiLU, with carry state | 1/1 |
| `rope_half` | rotate-half partial RoPE | 1/1 |
| `sigmoid_mul` | attention output gate | 1/1 |

Each compares the CUDA kernel against an independent CPU reference within 1e-4.
All pass (`CudaHybridKernelTest` 4/4, `CudaBackendTest` Q8_0 cases 2/2).

## B3. Integration into the shared CUDA backend

- `CudaBackend.matmulQuantized` now dispatches **Q8_0** to `gemv_q8_0` (previously a
  CPU fallback). The hybrid module is loaded alongside the existing three modules and
  the five kernels are exposed as `fn*()` handles for the device-resident path.

## B4. Real-model GPU evidence

`MiMoCudaPathTest` runs the full MiMo 12-token prefill with a `CudaBackend`:
- device: NVIDIA GeForce RTX 5070 Ti;
- first token = 248068 (`<think>`, matches the reference);
- **CUDA vs CPU max |logit diff| = 3.05e-5**.

So the Q8_0 projections execute on the GPU in the real model path with results
bit-close to the CPU reference.

## B5. Remaining for "complete" MiMo CUDA (NOT done)

- The hybrid state operations (DeltaNet, conv1d, gated norm, RoPE, gated attention)
  still run through the portable host primitives; only the quantized projections are
  currently on the GPU.
- No device-resident `HybridGpuTransformer` keeps activations/KV/recurrent state on
  device, so there is per-operation host↔device transfer overhead and no end-to-end
  GPU decode benchmark.
- Therefore MiMo CUDA is a **documented hybrid mode** (GPU projections + CPU state
  ops), not full CUDA execution. Stage 2 (Qwen4 CPU) and Stage 3 (Qwen4 CUDA) are
  **NOT STARTED** beyond the existing architecture recognition/inventory.

---

# Addendum 3 — Qwen4 CPU started (independent of MiMo CUDA)

Per the execution policy, Qwen4 CPU work proceeded independently of MiMo CUDA.

## C1. Checkpoint A — state

- Working tree preserved (MiMo CPU/CUDA code, NVRTC toolchain, prior user changes).
- Baseline before this session's additions: 344 tests, 0 failures.
- Qwen4 remains recognized-only at execution level (loader rejects `qwen4exp`).

## C2. Qwen4 semantics established (authoritative reference)

Read llama.cpp `qwen4exp.cpp` (`build_hc_mix`, `build_hc_combine`, `hc_stream_mean`,
the 41-layer loop, MoE/`build_layer_ffn`, PLE, QSA indexer, MTP). Qwen4 replaces
every layer norm with a **hyper-connection**: `hc` (=4) parallel residual streams
`[n_embd][hc][T]`, a gated *mix* (grouped RMSNorm → per-stream gamma → low-rank
down/up → sigmoid gate → mean over streams) producing the layer input and `hc`
scatter weights, and a *combine* (`res += block_out · 2·sigmoid(inject)`).

## C3. Qwen4 primitives implemented and unit-verified

- `HyperConnection` — `groupedRmsNorm`, `mix` (returns mixed + inject), `combine`.
  Pure math, no backend dependency; follows the llama.cpp semantics.
  `HyperConnectionTest`: 2/2.
- `MoeRouting` — softmax gating, top-k (8) selection, re-normalization to sum 1,
  expert-weight scale. `MoeRoutingTest`: 2/2.

## C4. Remaining Qwen4 CPU work (NOT done)

- Loader acceptance for `qwen4exp` (metadata parsing into `Architecture`).
- `Qwen4Transformer` composing: DeltaNet/attention (tiled heads), MoE expert FFN +
  shared expert (3D expert tensors), hyper-connection mix/combine across all 41
  layers, PLE n-gram embeddings (`per_layer_token_embd [128, 160003584]`), QSA
  attention indexer/compression, and MTP.
- 34 GB → host-memory residency and bounded-GPU offload planner.
- Reference-backed real-model acceptance.
- Qwen4 CUDA (Stage 3): not started.

## C5. Workstream A (MiMo device-resident CUDA) status — unchanged, PARTIAL

Five kernels (`gemv_q8_0`, `delta_rule_recurrent`, `conv1d_causal_silu`, `rope_half`,
`sigmoid_mul`) remain implemented and verified; Q8_0 projections dispatch on GPU;
full device-resident prefill/decode orchestration is still not wired.

## C6. Regression

`mvn clean test` → **348 tests, 0 failures, 0 errors** (was 344; +2 HyperConnection,
+2 MoeRouting).

---

# Addendum 4 — Qwen4 MoE primitive + status

## D1. Additional Qwen4 primitives (CPU, unit-verified)

- `MoeBlock` — routed expert SwiGLU FFN (3-D `[expert][ffn][emb]` / `[expert][emb][ffn]`
  GGUF layouts) + gated shared expert. `MoeBlockTest`: 1/1.
- `MoeRouting` — softmax gating, top-8 selection, re-normalization, expert scale.
  `MoeRoutingTest`: 2/2.
- `HyperConnection` — grouped RMSNorm + gated mix + scatter combine.
  `HyperConnectionTest`: 2/2.

These three cover the core Qwen4 MoE and hyper-connection mathematics.

## D2. Remaining Qwen4 work (still NOT done)

- `Qwen4Transformer` composition across all 41 layers (hyper-connection mix/combine
  around the DeltaNet/attention sub-blocks and the MoE FFN).
- PLE n-gram embeddings and QSA attention indexer/compression (not implemented).
- MTP head (tensors identified; not implemented).
- Loader acceptance for `qwen4exp` and 3-D expert-tensor memory handling (the loader
  currently dequantizes 3-D tensors to F32, which would exceed host RAM for 32.5B
  expert params; a packed on-demand expert path is required).
- 34 GB host residency + bounded-GPU offload planner.
- Reference-backed real-model acceptance.

## D3. MiMo CUDA / Qwen4 CUDA — unchanged from Addendum 2

MiMo: five kernels verified, Q8_0 projections on GPU, no device-resident
transformer. Qwen4 CUDA: not started.

## D4. Regression

`mvn clean test` → **349 tests, 0 failures, 0 errors** (was 348; +1 MoeBlock).

## D5. Final acceptance matrix (current, honest)

| Capability | MiMo CPU | MiMo CUDA | Qwen4 CPU | Qwen4 CUDA |
|---|---|---|---|---|
| GGUF loading | PASS | PARTIAL | FAIL | FAIL |
| Tensor mapping | PASS | PASS | PARTIAL | FAIL |
| Embeddings | PASS | PARTIAL | FAIL | FAIL |
| Normalization | PASS | PARTIAL | PARTIAL (HC primitive) | FAIL |
| Hybrid layer execution | PASS | FAIL | FAIL | FAIL |
| DeltaNet/SSM | PASS | PARTIAL (kernel) | FAIL | FAIL |
| Attention | PASS | PARTIAL | FAIL | FAIL |
| MoE top-8 | N/A | N/A | PARTIAL (routing+FFN primitives) | FAIL |
| Shared expert | N/A | N/A | PARTIAL (primitive) | FAIL |
| Hyper-connections | N/A | N/A | PARTIAL (primitive) | FAIL |
| PLE | N/A | N/A | FAIL | FAIL |
| Attention indexer/compression | N/A | N/A | FAIL | FAIL |
| MTP | N/A | N/A | FAIL | FAIL |
| Prefill | PASS | PARTIAL | FAIL | FAIL |
| Autoregressive decode | PASS | FAIL | FAIL | FAIL |
| Device-resident state | N/A | FAIL | N/A | FAIL |
| CPU/GPU offload | N/A | FAIL | FAIL | FAIL |
| Multi-prompt validation | PASS | FAIL | FAIL | FAIL |
| Reference numerical comparison | PASS | PARTIAL | FAIL | FAIL |
| Multi-token generation | PASS | FAIL | FAIL | FAIL |
| Memory safety | PASS | PARTIAL | FAIL | FAIL |
| Performance benchmark | PASS (CPU) | FAIL | FAIL | FAIL |

**Conclusion:** Qwen4 CPU has progressed from recognition to three unit-verified
core primitives (hyper-connection, MoE routing, MoE expert/shared-FFN). Full Qwen4
inference, MiMo device-resident CUDA, and Qwen4 CUDA remain **NOT IMPLEMENTED** and
are not claimed. No commits, pushes, resets, or discards were performed.

---

# Addendum 5 — Qwen4 quantization-preserving loading (real 34 GB model)

## E1. Critical memory requirement — addressed and verified on the real model

The prior blocker was that the GGUF loader expanded 3-D expert tensors to F32
(~32.5B expert params → ~130 GB, exceeding 121 GiB host RAM). Changes:

- `QuantizedWeight` gained a **byte-offset view** (no copy) for packed slices;
  `getRow` and `dequantize` read from the offset.
- `GgufQuant.dequantize(type, raw, byteOffset, count)` overload.
- `TensorStore.quantizedWeightSlice(elementOffset, rows, cols)` and a new
  `TensorStores.packed(...)` store that keeps a multi-dimensional quantized tensor
  compact and exposes per-expert 2-D views on demand.
- `GgufReader` now routes non-F32 3-D tensors through the packed store (previously
  lazy F32 expansion).
- Added **BF16 (GGML type 30)** support to `GgufQuant` (Qwen4 contains 22 BF16 tensors,
  e.g. `indexer.*`); the loader previously rejected type 30.
- `Architecture` gained Qwen4 metadata (MoE/expert, hyper-connection, indexer, PLE,
  nextn) parsed by `GgufReader`; `validate()` accepts MoE models (dense `dff` absent).
- `ModelWeights.expertQuantized(...)` and `hasTensor(...)` helpers.

## E2. Real-model evidence

`Qwen4LoadTest` (gated `-Denr.qwen4.path`, real `~/.enr/models/qwen4/qwen4.gguf`, 34 GB):

- loads in **283 ms** — no weight expansion, no OOM;
- 912 tensors mapped;
- `arch`: 41 layers, `dff` = 512 (from expert FFN), `full_attention_interval` = 4,
  `ssm_inner` 4096 / `ssm_state` 128 / `ssm_groups` 16 / `dt_rank` 32, MoE 256/top-8,
  HC count 4 / low-rank 256, indexer heads 4, PLE ngram 3, nextn 1;
- packed expert slice `blk.0.ffn_gate_exps` (512×2048 per expert) dequantizes correctly;
  expert 1 byte offset is block-aligned as expected; `getRow(0)` matches the full
  dequantize row;
- down-projection expert `blk.0.ffn_down_exps` (2048×512 per expert) addressable.

## E3. Loader/execution capability separation

- `GgufReader.read` now loads `qwen4exp` (metadata + packed tensors).
- `ModelInstance` **rejects** Qwen4 execution with an explicit
  `UnsupportedOperationException` (no Qwen4 executor yet), so the model is never run
  through a wrong transformer. The `ExecutionPlanner` likewise reports it non-executable.
- Requirement met: the model is not marked executable merely because it loads.

## E4. Remaining Qwen4 work (still NOT done)

- `Qwen4Transformer`: hyper-connection mix/combine around DeltaNet/attention and the
  MoE FFN, across all 41 layers.
- PLE n-gram embedding execution (tensor addressable; lookup/composition not wired).
- QSA attention indexer/compression execution.
- MTP execution.
- CPU prefill/decode and normal-runtime generation.
- Reference numerical comparison and performance/memory benchmarks.

MiMo device-resident CUDA: unchanged (kernels verified, no device-resident
transformer). Qwen4 CUDA: not started.

## E5. Regression

See Addendum 5 test run (full `mvn clean test`).

---

# Addendum 6 — Real Qwen4 delta layer execution on actual GGUF weights

## F1. What now executes (real model)

`Qwen4Transformer` implements the real trunk **delta layer** end-to-end with actual
`~/.enr/models/qwen4/qwen4.gguf` weights:

hyper-connection attn mix (grouped RMSNorm → quantized `hc_attn_down_inject`/`hc_attn_up`
→ sigmoid gate → mean over 4 streams) → Gated DeltaNet (combined `attn_qkv_gate`
qkv/z split, combined `ssm_beta_alpha`, causal conv + SiLU, l2-norm, recurrent delta
rule with **tiled** value heads `kh = hv % numKHeads`, **sigmoid** gated RMSNorm) →
hyper-connection combine → hyper-connection FFN mix → **256-expert top-8 MoE** on
packed quantized expert slices + gated shared expert → hyper-connection combine.

`Qwen4DeltaLayerTest` (gated `-Denr.qwen4.path`, real 34 GB GGUF): layer 0 executes in
**935 ms**, output length 8192 (hc streams), all finite (`mean|out|` 0.0305,
`max|out|` 1.158). This is a genuine full hybrid layer computation on real weights,
not a synthetic fixture.

## F2. Reference semantics established (llama.cpp qwen4exp.cpp)

- Qwen4 delta layer differs from MiMo only by: combined `attn_qkv_gate` (qkv+z in one
  matmul), combined `ssm_beta_alpha`, and a **sigmoid** (not SiLU) gated norm.
- QSA attention falls back to **dense** attention when the indexer selects all keys;
  with `indexer_top_k = 2048`, any sequence ≤ 2048 tokens selects all keys, so dense
  gated attention is **exact** in that regime.
- PLE (layer 1 only): host-side n-gram hash (`mixed = ^_{j} ctx[j]*m[j]`,
  `row = mixed % vocab[h] + offset[h]`), gather from `per_layer_token_embd`,
  `ple_key`/`ple_value` projections, grouped norms, signed-sqrt sigmoid gate,
  dilated depthwise conv (dilation = ngram = 3).

## F3. Still NOT implemented (reported, never approximated)

- Qwen4 attention layer (dense gated attention is prepared as the exact ≤2048 path but
  is not yet wired into the layer loop).
- PLE execution on layer 1.
- Full 41-layer forward, CPU prefill, autoregressive decode, output projection.
- Normal ENR runtime generation for Qwen4.
- Reference numerical comparison (Ollama **successfully imported the real qwen4exp GGUF** — a reference oracle is now available; end-to-end comparison needs the full forward).
- MTP.
- MiMo device-resident CUDA (unchanged: kernels verified, no device-resident transformer).
- Qwen4 CUDA.

## F4. Regression

Full `mvn clean test`: **351 tests, 0 failures, 0 errors** (+1 Qwen4DeltaLayerTest).

---

# Addendum 7 — Full 40-layer Qwen4 forward on the real model

## G1. What now executes (real model)

`Qwen4Transformer.forward(ids, kv, state)` runs the **complete 40-layer trunk** of the
real `~/.enr/models/qwen4/qwen4.gguf` (34 GB) on CPU:

embedding → per layer (hyper-connection attn mix → **DeltaNet** or **dense gated
attention** → combine → hyper-connection FFN mix → **256-expert top-8 MoE + gated
shared expert** → combine), with **PLE** on layer 1 → hyper-connection output-head mix
→ `output` projection → **248320 logits**. Quantized weights stay packed (packed 3-D
expert slices, row-mapped 14 GB PLE table); recurrent/conv/PLE/KV state is preserved
per session.

`Qwen4ForwardTest` (real GGUF): 2 tokens × 40 layers = **35 043 ms**, vocab 248320,
`argmax=4199`, `max|logit|=13.8`, all finite.

## G2. Reference oracle — imported but NOT usable

Ollama imported the 36 GB GGUF (`qwen4-oracle`), but at load time llama.cpp b12177
fails: **`unknown pre-tokenizer type: 'qwen4'`**. So this environment has **no working
Qwen4 reference oracle**; the tokenizer pre-type is unsupported by the bundled
llama.cpp. Independent numerical validation is therefore the only available path, and
no token-level reference comparison is claimed.

## G3. What is verified vs not

| Item | Status | Evidence |
|---|---|---|
| 34 GB quantized-preserving load | PASS | `Qwen4LoadTest`, no F32 expansion |
| Real delta layer | PASS | `Qwen4DeltaLayerTest`, 935 ms, finite |
| Full 40-layer forward + logits | PASS (executes) | `Qwen4ForwardTest`, 35 s, finite |
| Reference numerical validation | **NOT VERIFIED** | oracle tokenizer unsupported |
| Runtime integration (EnrRuntime) | FAIL | `ModelInstance` still rejects qwen4exp |
| Generation / decode loop | FAIL | forward returns logits; no engine wiring |
| Qwen4 CUDA | FAIL | not started |
| MiMo device-resident CUDA | FAIL | kernels verified, no device-resident transformer |

## G4. Regression

`mvn clean test` → **352 tests, 0 failures, 0 errors** (+1 Qwen4ForwardTest).

## G5. Honest remaining work

- Integrate `Qwen4Transformer` into `ModelInstance`/`EnrRuntime` for generation
  (prefill + decode + sampling), with a KVCache sized to the 40 trunk layers.
- Reference validation requires an oracle whose llama.cpp knows the `qwen4`
  pre-tokenizer (or an HF reference); not available here.
- Numerically validate the full forward via an independent NumPy reference.
- Qwen4 CUDA (after CPU correctness) and MiMo device-resident CUDA.

## G6. Qwen4 generation — WORKS (real model)

`Qwen4GenerationTest` (real 34 GB GGUF, CPU): prompt "The capital of France is"
(5 tokens) → greedy generated `[11751, 13, 561, 6511]` = **" Paris. The capital"** in
49.7 s (prompt + 4 tokens). " Paris." is the semantically correct answer, strong
functional evidence that the full native forward (hyper-connections + DeltaNet +
dense gated attention + 256-expert MoE + PLE) is correct for this prompt.

This is genuine end-to-end Qwen4 CPU generation from real weights, not a primitive.
It runs through the shared `Qwen4Transformer` (still constructed directly; production
`ModelInstance`/`EnrRuntime` wiring and reference-token validation remain).

## G7. Updated status

| Item | Status |
|---|---|
| Qwen4 full 40-layer forward | PASS (executes, 35 s) |
| Qwen4 CPU generation (real model) | **PASS** (" Paris. The capital") |
| Reference token validation | NOT VERIFIED (oracle pre-tokenizer `qwen4` unsupported) |
| Production EnrRuntime wiring | PARTIAL (direct transformer only) |
| Qwen4 CUDA | FAIL (not started) |
| MiMo device-resident CUDA | FAIL (kernels only) |

---

# Addendum 8 — Qwen4 production runtime integration

- `TransformerConfig.from` now sizes the KV cache to the trunk (`numBlocks - nextn`),
  fixing decode advancement for models with MTP/NextN blocks.
- `Qwen4Transformer` now extends the shared `Transformer`, overrides
  `forward(ids, KVCache)` with a per-session `State` (reset on new sequence), and is
  constructed by `ModelInstance` for `qwen4exp`.
- `Qwen4RuntimeTest`: **`EnrRuntime.infer`** on the real 34 GB GGUF →
  text **" Paris. The Eiff"** (tokens `[11751, 13, 561, 242476]`), no error.

Qwen4 now runs through the standard lifecycle:
`GgufReader → ArchitectureRegistry → Qwen4ExpAdapter → ExecutionPlanner → ModelInstance → EnrRuntime`.

Remaining (unchanged, honestly): Qwen4 reference token validation (oracle pre-tokenizer
`qwen4` unsupported), Qwen4 CUDA, MiMo device-resident CUDA, DeepSeek (no native adapter).

Full `mvn clean test` → **354 tests, 0 failures, 0 errors**.

---

# Addendum 9 — Native DeepSeek (`deepseek2`) CPU inference, shared-runtime impact

DeepSeek V2/V2-Lite/V3/V3.1/native-R1 now have a native CPU executor in the shared
runtime: `GgufReader → ArchitectureRegistry → DeepSeekAdapter → ExecutionPlanner →
ModelInstance → EnrRuntime`. `DeepSeekTransformer extends Transformer` and composes the
same shared primitives used by MiMo/Qwen4 (`MlaAttention`, `MoeRouting`, `MoeBlock`,
`HybridOps`, `KVCache`, `ModelWeights`).

Cross-architecture changes (all additive or behavior-preserving for MiMo/Qwen4):

- `MoeRouting.route` — softmax gating with optional selection bias, expert-group masking,
  re-normalisation and scale; `topKSoftmax` delegates to it (Qwen4 behavior unchanged).
- `MoeBlock.routedExpertsQuantized` / `gemvQuantized` — packed-slice routed experts.
- `RopeFrequencies` + `HybridOps.partialRopeHalfFreqs` — standard/linear/YaRN
  frequencies; `partialRopeHalf` behavior preserved.
- `RuntimeCapabilities.current()` now reports `MLA` and `MOE_TOPK` executable. The Qwen4
  descriptor test was updated: `MOE_TOPK` is no longer "missing" (Qwen4 MoE is
  implemented), its remaining gap is `ATTENTION_INDEXER`.

DeepSeek status: full MLA + dense/MoE + shared-expert forward, latent KV cache,
prefill/incremental decode, and `EnrRuntime` generation verified on a **synthetic**
`deepseek2` GGUF. **Real-model validation is BLOCKED** (no local DeepSeek GGUF), and
CUDA/MTP are not implemented.

Full `mvn clean test` → **375 tests, 0 failures, 0 errors, 0 skipped**.
