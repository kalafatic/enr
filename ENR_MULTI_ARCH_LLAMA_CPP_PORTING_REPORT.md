# ENR — Multi-Architecture Runtime: llama.cpp Porting Report

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126` · **Branch:** `master` @ `c7904bc` (no Git mutations)

---

## 1. Executive summary

This phase ported proven llama.cpp implementations into ENR's shared CUDA infrastructure and strengthened the adapter hierarchy with a genuine shared abstract base class, while preserving ENR's independent multi-architecture runtime.

**Delivered and verified:**
1. **Branchless FP16→FP32 conversion** ported from llama.cpp `ggml_compute_fp16_to_fp32` (ggml-impl.h) into both CUDA kernel modules. **Decode +20–24%** (199→247 tok/s @128) because it removes the branchy denormal loop from every Q4_K/Q6_K block decode.
2. **MMA Flash Attention for prefill** (`attention_prefill_mma`) ported from llama.cpp's `fattn-mma-f16` tiling/MMA strategy, using the same `mma.sync.m16n8k16` tensor-core instruction and the online-softmax query×key tiling. **Attention 769→377 ms (2.04×); 4096-token prefill 3014→4433 tok/s (+47%)**. Generated text is **identical** to the exact path.
3. **OOP abstraction**: `AbstractStandardTransformerAdapter` — a template-method base applying the shared standard dense-decoder topology parsing for Llama3/Qwen2/Qwen3/LlamaLayout; each adapter supplies only `id()` and `recognizes()`.

**Verified:** full reactor **338 tests / 0 failures / 0 errors / 47 skipped — BUILD SUCCESS**; Llama quality tests pass; 197-tensor CUDA-vs-CPU 0 mismatches; 100 load/unload cycles (0 failures, shared context alive, weights freed); MIMO unchanged.

**Not reached:** prefill is ~25–30% of Ollama (GEMM ~52% + attention ~41% of prefill). Decode is ~90% of Ollama at short generation (81–94% by length). The prefill GEMM (`gemm_f16_mma`) is the remaining structural gap; a full MMQ port was not undertaken this phase.

---

## 2. Initial architecture assessment

- **Shared runtime:** `CudaBackend` (shared context, memory pools, weight cache, scratch pool, kernel launch), `TransformerConfig`, `ModelWeights`, `KVCache`, `GenerationEngine`, `EnrRuntime`/`ModelManager`/`SessionManager`.
- **Adapter framework:** `ArchitectureAdapter` (id, recognizes, describe, executorKind), `ArchitectureRegistry`, `ExecutionPlanner`, `ModelIntrospector`, `ArchitectureExecutors` (single selection point).
- **Adapters before this phase:** `Llama3Adapter`/`Qwen2Adapter`/`Qwen3Adapter`/`LlamaLayoutAdapter` (all delegating `describe()` to a static helper), `Qwen35Adapter`, `Qwen4ExpAdapter`, `DeepSeekAdapter`.
- **CUDA kernels:** shared `hybrid_kernels.cu` (MIMO/DeltaNet/MLA + Q8_0 GEMV) and `prefill_kernels.cu` (Q4_K/Q6_K GEMV, quantized prefill, attention, MMA GEMM); compiled by NVRTC to PTX (`scripts/compile_*_ptx.py`), sm_120.
- **Upstream revisions inspected:** `/home/petr/git/llama.cpp` @ `eb25b7263e1604b4382295563f5a924002d6f87c` (2026-08-25), `/home/petr/llama.cpp` @ `65091386227039bfb81ee3426537656e3b4a3f83` (2026-08-14). llama2.c not present locally (used as numerical reference only).

---

## 3. Source-level provenance table

| ENR implementation | Upstream source | Provenance | Status |
|---|---|---|---|
| `f16_to_f32` (prefill_kernels.cu, hybrid_kernels.cu) | `ggml_compute_fp16_to_fp32`, ggml/src/ggml-impl.h | **DIRECT_PORT** | Implemented; bit-exact for non-NaN (verified all 65536) |
| `attention_prefill_mma` (prefill_kernels.cu) | `fattn-mma-f16.cuh` tiling/MMA strategy | **ADAPTED_PORT** | Implemented; 2.04× attention |
| `GgufQuant` dequant (Q4_0…Q6_K) | ggml/src/ggml-quants.c | DIRECT_PORT (prior) | unchanged |
| `scale_min_k4` | `get_scale_min_k4`, ggml-quants.c | DIRECT_PORT (prior) | unchanged |
| `gemm_f16_mma` (prefill GEMM) | `mmq.cuh` (tensor-core GEMM) | REFERENCE_INSPIRED | retained (not MMQ) |
| decode GEMV (float-FMA) | `mmq.cuh`/`vecdotq.cuh` (DP4A) | REFERENCE_INSPIRED/INDEPENDENT | retained (exact) |
| Q8_0 split-layout GEMV | (none for GEMV) | INDEPENDENT (prior) | preserved |
| `Llama3Adapter`/`Qwen2Adapter`/`Qwen3Adapter` | — | INDEPENDENT | refactored to shared base |

---

## 4. OOP and class hierarchy changes

```
ArchitectureAdapter (interface)
 |
 +-- AbstractStandardTransformerAdapter (abstract, shared describe() topology)
 |       +-- Llama3Adapter          (id "llama3", family "llama")
 |       +-- Qwen2Adapter           (id "qwen2", family "qwen2")
 |       +-- Qwen3Adapter           (id "qwen3", family "qwen3")
 |       +-- LlamaLayoutAdapter     (id "llama-layout", mistral/stablelm/yi/internlm2)
 |
 +-- Qwen35Adapter   (HYBRID, implements ArchitectureAdapter directly)
 +-- Qwen4ExpAdapter (QWEN4)
 +-- DeepSeekAdapter (DEEPSEEK)
```

- **Genuine shared behavior:** the standard dense-decoder topology parsing (GQA, dense SwiGLU, RMSNorm, partial RoPE) is implemented once in the abstract base; subclasses only declare identity. No artificial inheritance; hybrid/MoE adapters do not extend it.
- **Isolation preserved:** each adapter remains independently implementable; `AdapterIsolationTest` (7) + `ArchitectureFrameworkTest` (8) pass.

---

## 5. Shared vs architecture-specific decisions

- **Shared CUDA infrastructure:** `mma_m16n8k16`, `f32_to_f16`, `f16_to_f32`, `fast_exp`, `warp_reduce_*`, `gemm_f16_mma`, `attention_prefill_mma` (selected via the Llama3 adapter's standard-executor path).
- **Adapter-owned:** topology/metadata (Llama3 etc.), tensor mapping.
- **Architecture-specific:** MIMO DeltaNet/conv/MLA kernels stay in `hybrid_kernels.cu`; the shared attention is reachable to any standard dense-decoder adapter with headDim=128.

---

## 6. Files changed

- `enr-compute-cuda/src/main/cuda/prefill_kernels.cu` — branchless `f16_to_f32`; new `attention_prefill_mma` kernel (+FA_* constants).
- `enr-compute-cuda/src/main/cuda/hybrid_kernels.cu` — branchless `f16_to_f32`.
- `enr-compute-cuda/src/main/resources/.../enr_hybrid_kernels.ptx`, `enr_prefill_kernels.ptx` — regenerated (NVRTC, sm_120).
- `enr-compute-cuda/.../CudaBackend.java` — `fnAttentionPrefillMma` field/load/name/accessor.
- `enr-runtime/.../GpuTransformer.java` — `useMmaAttention` toggle; `attentionPrefill` dispatch to `attention_prefill_mma` for headDim==128 (fallback to `attention_prefill` otherwise).
- `enr-inference/.../arch/AbstractStandardTransformerAdapter.java` — new.
- `enr-inference/.../arch/Llama3Adapter.java`, `Qwen2Adapter.java`, `Qwen3Adapter.java`, `LlamaLayoutAdapter.java` — extend the abstract base.

---

## 7. Algorithms and kernels ported

### 7.1 Branchless FP16→FP32 (DIRECT_PORT)
`f16_to_f32` now uses the branchless magic-mask algorithm from `ggml_compute_fp16_to_fp32`. Verified over all 65536 fp16 inputs in Python: **63434/63434 finite/infinite bit-identical**; 1022 NaN inputs differ only in the quiet bit (both NaN).

### 7.2 MMA Flash Attention (ADAPTED_PORT)
`attention_prefill_mma`: one warp per (16-query tile, head); key tile = 32 (4 N-tiles of 8); headDim=128.
- QK^T: `Q[16][128] @ K^T[128][32]` via 32 `mma_m16n8k16` (FP32 accumulate).
- Online softmax: per-row max/sum reduced across the 4-lane `tig` subgroup via `shfl_xor`; P staged to shared as FP16.
- PV: `P[16][32] @ V[32][128]` via 32 `mma_m16n8k16` (V staged transposed).
- Attention 769.5 → 376.8 ms (2.04×); 3/3 prompts produce identical greedy text; max logit diff ~3.3e-3 (FP16-staging, argmax match).

---

## 8. Not ported and technical reasons

- **MMQ (quantized tensor-core GEMM):** ENR's prefill GEMM is dequant→FP16 + FP16 MMA. Dequant is 2.6% of prefill; the remaining cost is MMA tiling utilization (~48 TFLOP/s). A full MMQ port (quantized block operands + per-block scale/min + tensor cores) is a large, numerically-sensitive effort not completed this phase.
- **CUDA Graphs:** decode host-launch overhead is ~16% (measured); not ported (requires cuGraph bindings + graph lifecycle/cancellation). Documented as a measured remaining lever.
- **MMVQ DP4A:** measured +5–6% but lossy (int8 activation); not adopted, exact path retained.
- **KV-cache paging / scheduler:** no profiling evidence they are the bottleneck; retained.

---

## 9. Numerical correctness and quality

| Check | Result |
|---|---|
| Full reactor (`mvn -o test`) | 338 tests / 0 failures / 0 errors / 47 skipped — BUILD SUCCESS |
| RealQuantizedCudaTest (CUDA vs CPU Q4_K/Q6_K) | 197 tensors, 0 mismatches |
| LlamaQualityRegressionTest | PASS (COBALT-2749; BPE) |
| f16_to_f32 port vs prior | 63434/63434 non-NaN bit-identical |
| Generated text (3 prompts) | identical to pre-port exact path |
| AdapterIsolationTest / ArchitectureFrameworkTest | 7 + 8 pass |

---

## 10. Performance before/after (RTX 5070 Ti, clean GPU)

### Decode tok/s
| Steps | Before | After | Δ |
|---:|---:|---:|---:|
| 32 | 209 | 256 | +22% |
| 128 | 199 | 247 | +24% |
| 512 | 193 | 235 | +22% |
| 1024 | 179 | 220 | +23% |

### Prefill tok/s
| Tokens | Before | After | Δ |
|---:|---:|---:|---:|
| 128 | 2462 | 2909 | +18% |
| 512 | 4531 | 5278 | +16% |
| 1024 | 4900 | 5988 | +22% |
| 4096 | 3045 | 4433 | +46% |
| 8192 | 1942 | 3082 | +59% |

### Prefill kernel breakdown (4096 tokens)
| Kernel | Before | After |
|---|---:|---:|
| `attention_prefill(_mma)` | 769.5 ms | 377 ms |
| `gemm_f16_mma` | 482 ms | 481 ms |
| total | 1359 ms (3014 tok/s) | 928 ms (4433 tok/s) |

### Comparison
- **Decode vs Ollama (273 tok/s):** 256/273=94% @32, 247/273=90% @128, 235/273=86% @512, 220/273=81% @1024.
- **Prefill vs Ollama (clean ~18–25K tok/s):** ~25–30% (up from ~16–25%).

---

## 11. CUDA memory and lifecycle

- Shared persistent CUDA context preserved; `close()` frees weights/modules without `cuCtxDestroy`.
- 100-cycle LOAD→INFERENCE→UNLOAD: **0 failures**, weights freed each cycle, VRAM returns to baseline at shutdown; residual ~4–6 MiB/cycle is the driver's compiled-module cache.

---

## 12. License compliance

- `f16_to_f32` (both `.cu`) carries the ggml authors notice (MIT, Copyright (c) 2023-2026 The ggml authors).
- `attention_prefill_mma` carries the llama.cpp fattn-mma-f16 provenance notice (MIT).
- `GgufQuant.java` is a pre-existing direct port; the ggml copyright should be added there (open item from the forensic audit).

---

## 13. Remaining bottlenecks

1. **Prefill GEMM** (`gemm_f16_mma`, 52% of prefill): ~48 TFLOP/s; needs MMQ-style quantized tensor-core GEMM or improved tiling (128×128 tiles).
2. **Prefill attention** (41%): 1-warp-per-block, ~50% occupancy; multi-warp cooperative tiles could go further.
3. **Decode host-launch overhead** (~16%): CUDA Graphs.
4. **Prefill vs Ollama ~25–30%**: the combined GEMM+attention gap.

---

## 14. Verification commands

```
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64
mvn -o test -Dmaven.repo.local=/home/petr/.m2/repository
mvn -o -pl enr-tests test -Dtest=LlamaQualityRegressionTest,RealQuantizedCudaTest \
    -Denr.model.path=/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf
python3 scripts/compile_prefill_ptx.py && python3 scripts/compile_hybrid_ptx.py
```
Harnesses (in `/tmp/opencode`): `LlamaFullBench.java`, `LlamaPrefillProfile.java`, `LlamaProfile.java`, `LlamaAttnCheck.java`, `LlamaGen.java`, `LlamaLoadUnload100.java`, `MimoBench.java`.
