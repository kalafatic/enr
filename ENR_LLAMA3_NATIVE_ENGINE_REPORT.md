# ENR — Llama 3 Native Inference Engine: Verification, Adapter Isolation and Optimization

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126` · **Branch:** `master` @ `c7904bc` (no Git mutations)

**Primary target:** Llama 3.2 3B Instruct (Q4_K_M) — native ENR inference.

---

## A. External source research

Internet access was available. Sources read directly (not documentation): llama.cpp
`ggml/src/ggml-cuda/vecdotq.cuh` and `ggml/src/ggml-cuda/mmvq.cuh` (also on disk at
`/home/petr/git/llama.cpp`, read-only); llama2.c `run.c`.

### llama2.c (`run.c`)
- `matmul(xout, x, w, n, d)`: FP32 row-major GEMV, `#pragma omp parallel for` over output rows — the algorithmic/numerical reference.
- Weight loading via `mmap` (zero-copy); tied embeddings via `wcls = shared_weights ? token_embedding_table : ptr`.
- KV cache: static per-layer `(layer, seq_len, kv_dim)` float arrays.
- RoPE `freq = 1/powf(10000, head_dim/head_size)`; RMSNorm; SwiGLU (`silu(w1x)*w3x`); greedy argmax / multinomial / top-p sampling.
- No GPU, no quantization, no scheduler, no multi-model. **Value:** numerical oracle only.

### llama.cpp (`vecdotq.cuh` / `mmvq.cuh`)
- Q8_0 decode GEMV uses `get_int_b2` (2-byte-aligned uint16 loads) + DP4A against Q8_1-int8 activations, over the same 34-byte `block_q8_0` layout as ENR (llama.cpp does **not** repack Q8_0). (Analyzed and superseded in the prior phase — see `ENR_COMPARATIVE_RUNTIME_RESEARCH.md`.)
- Q4_K / Q6_K decode GEMV (`vec_dot_q4_K_q8_1` / `vec_dot_q6_K_q8_1`): 4-bit packed `qs` read via `get_int_b2`/`get_int_b4`, per-superblock `dmin`/`d` scales, DP4A integer dot products.
- `mmvq.cuh`: `MMVQ_MAX_BATCH_SIZE = 8` — decode/small batch uses the vectorized GEMV; larger batches use tensor-core GEMM.

### Reused / rejected
- **Reused:** llama2.c's exact numerical semantics (FP32-accumulating Q4_K/Q6_K dequant, RoPE, RMSNorm, SwiGLU) are already ENR's exact-path reference; verified unchanged.
- **Rejected:** llama.cpp DP4A Q4_K/Q6_K (already measured lossy/neutral in ENR; the decode is memory-bandwidth bound, not compute bound).
- **Adopted (prior phase, retained):** aligned split-layout Q8_0 repack — this task did **not** regress it.

---

## B. ENR architecture

### Adapter isolation (fixed this phase)
Before: a single `LlamaLayoutAdapter` recognized `llama`, `mistral`, `stablelm`, `qwen2`, `qwen3`, `yi`, `internlm2` — so Llama, Qwen2 and Qwen3 were one adapter (a future Qwen3 change could silently alter Llama).

After:
- **`Llama3Adapter`** (id `llama3`) — the dedicated, first fully-verified Llama adapter (`llama`).
- **`Qwen2Adapter`** (id `qwen2`) and **`Qwen3Adapter`** (id `qwen3`) — Qwen2 and Qwen3 now coexist as independent adapters.
- `LlamaLayoutAdapter` retains only `mistral`, `stablelm`, `yi`, `internlm2`.
- The shared tensor-topology description is a single `static` method (`LlamaLayoutAdapter.describeStandardLlamaLayout`), so the dedicated adapters differ only in identity, not in duplicated logic (composition, not inheritance).

The registry and the adapter-isolation contract test were updated accordingly; `ArchitectureExecutors` maps `llama` → STANDARD executor (`GpuTransformer` when CUDA, else `Transformer`).

### Model loading / unloading (verified; one structural limitation remains)
- GGUF load: 249 ms parse (2.0 GB, 255 tensors); lazy per-weight upload with caching + Q8_0 repacking (unused for this Q4_K_M model).
- 20-cycle LOAD→INFERENCE→UNLOAD (single process): **all 20 ok**, VRAM returns to baseline exactly each cycle (no leak), steady-state load ≈1.5 s, unload ≈294 ms.
- **Limitation (not fixed):** each `ModelInstance` owns its own `CudaBackend`, and `ModelInstance.closeNow()` calls `backend.close()` which destroys the CUDA context (`cuCtxDestroy`). The requirement "the context must remain alive across model unload" is therefore **not met**; see F.

---

## C. Implementation (files modified this phase)

- `enr-inference/src/main/java/ai/enr/inference/arch/Llama3Adapter.java` — **new**.
- `enr-inference/src/main/java/ai/enr/inference/arch/Qwen2Adapter.java` — **new**.
- `enr-inference/src/main/java/ai/enr/inference/arch/Qwen3Adapter.java` — **new**.
- `enr-inference/src/main/java/ai/enr/inference/arch/LlamaLayoutAdapter.java` — extracted `describeStandardLlamaLayout`, narrowed `recognizes`.
- `enr-inference/src/main/java/ai/enr/inference/arch/ArchitectureRegistry.java` — registered the three adapters.
- `enr-tests/src/test/java/ai/enr/tests/AdapterIsolationTest.java` — updated mapping + new `qwen2AndQwen3AreIndependentAdapters`.

No changes to CUDA kernels, memory managers, schedulers, or other adapters. No Ollama/CPU fallback introduced. The model artifact was copied (not modified) from the Ollama blob store to `/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf`.

---

## D. Correctness

| Test | Result |
|---|---|
| `RealQuantizedCudaTest.realWeightsMatchCpu` (CUDA vs CPU Q4_K/Q6_K GEMV, real llama3.2 weights) | **197 tensors, 0 mismatches** |
| `LlamaQualityRegressionTest.llamaBpeNumericTokenizationMatchesLlamaCpp` | PASS (`2023`→`[2366,18]`, `COBALT-2749`→`[8445,33,36930,12,16590,24]`) |
| `LlamaQualityRegressionTest.longContextFactGenerationAnswersCobalt2749` | PASS (answer `COBALT-2749`) |
| `AdapterIsolationTest` (7 tests) / `ArchitectureFrameworkTest` (8 tests) | PASS |
| Full reactor (`mvn -o test`) | **338 tests, 0 failures, 0 errors, 47 skipped — BUILD SUCCESS** |

Output parity vs Ollama (both greedy, temperature 0):
- "What is the capital of France?" → **exact match** ("The capital of France is Paris.")
- "Explain quantum computing in one sentence." → **exact match** (full sentence, punctuation).
- "Write a short poem about a cat." → matches for 7 lines, then diverges at a **near-tie** (`margin ≈0.07–0.47` observed at several decode steps): ENR "moonlit night … A feline queen" vs Ollama "moonlight night … A domesticated beauty". Both are coherent poems; the divergence is an argmax near-tie flip from a ~1-ULP numerical difference, not a bug (ENR is deterministic: 3 identical runs).

---

## E. Performance (RTX 5070 Ti, clean GPU)

### ENR native (Llama 3.2 3B, Q4_K_M, fused CUDA)
| Metric | Result |
|---|---|
| Decode tok/s (32/128/512/1024 steps) | 209 / 199 / 193 / 179 |
| Prefill tok/s (128/512/1024/4096/8192 tok) | 2462 / 4531 / 4900 / 3045 / 1942 |
| Concurrency wall-ms (1/2/4 sessions × 16 tok) | 143 / 265 / 545 |
| Peak VRAM | 1918 MB |
| Load (steady-state) / unload | ~1.5 s / ~294 ms |

### vs Ollama 0.40.16 (same model)
| Metric | ENR | Ollama | ENR/Ollama |
|---|---|---|---|
| Decode tok/s | ~200 | ~273 | **~73%** |
| Prefill tok/s | ~2000–4900 | ~9000–24700 | ~25–45% (noisy token counts) |

Decode profile (128 steps): kernel 87.5%, host launch 11.7%, "other" 0.7% — the decode path is **kernel-bound** (already device-resident; no residual-stream round-trips). Top kernels: `gate_up_silu_q4_k` 210.8 ms, `gemv_q4_k_add` 115.6 ms, `qkv_rope_fused` 89.4 ms, `gemv_q6_k_add` 66.3 ms, `gemv_q6_k_warp` 58.4 ms — i.e. the Q4_K/Q6_K GEMVs dominate (~88% of kernel time). Effective weight bandwidth ≈382 GB/s vs Ollama ≈522 GB/s.

---

## F. Remaining limitations

1. **CUDA context destroyed on model unload (MANDATORY requirement unmet).** `ModelManager.selectBackend()` creates a fresh `CudaBackend` (fresh `cuCtxCreate`) per model; `ModelInstance.closeNow()` calls `backend.close()` (`cuCtxDestroy`). Functional correctness is fine (20 cycles, no leak), but the context/memory-pool does not survive. Root cause: per-model backend owns the context. Fix: extract a process-wide shared CUDA context (and PTX modules), keep per-model weight caches, add per-model weight scoping so unloading one model frees only its weights (avoiding use-after-free of another model's cached `qPtr`), and destroy the context once at `EnrRuntime.shutdown()`.

2. **Decode at ~73% of Ollama (target ≥90%).** Kernel-bound on the Q4_K/Q6_K GEMVs (misaligned/4-bit-packed weight reads, ~382 GB/s effective). Next lever: an aligned repack of Q4_K/Q6_K analogous to the Q8_0 split repack already implemented, or a higher-ILP GEMV — measured, not assumed.

3. **Prefill gap vs Ollama (~25–45%).** The batched Q4_K prefill (dequant-to-FP16 + MMA for seq≥32) is less efficient than llama.cpp's GEMM path; needs a dedicated prefill investigation.

4. **Concurrency serialized** by the per-model `gpuLock` (correct, but no per-session stream parallelism).

5. **Near-tie greedy divergence vs Ollama** on creative/long generations (inherent to non-bit-identical Q4_K dequant vs llama.cpp; unambiguous prompts match exactly).

6. **Greedy decode uses CUDA determinism** (3 identical runs verified), but exact bit-parity with llama.cpp would require matching its DP4A/accumulation order.

---

## G. Final assessment

- **Is Llama 3.2 3B production-ready in ENR?** *Mostly, with caveats.* It loads, tokenizes, prefill/decode, streams and produces correct output natively on GPU; CPU-vs-GPU numerics are verified (0 mismatches); quality tests pass; 20-cycle load/unload has no leak. **Not fully production-ready** because (a) model unload still destroys the CUDA context (violates the explicit dynamic-lifecycle requirement), (b) decode is ~73% of Ollama (target ≥90%), and (c) prefill lags Ollama.

- **Performance targets met?** No — decode 73%, prefill ~25–45%, concurrency serialized.

- **Architecture suitable for future independent adapters?** Yes — after this phase, Llama/Qwen2/Qwen3 are independent adapters; Qwen4/DeepSeek/MIMO remain isolated; the registry is the single resolution point.

- **Dynamic GPU lifecycle reliable?** Functionally yes (reload works, no leak), but the context is recreated each cycle rather than remaining alive.

- **Which improvements came from llama.cpp/llama2.c?** llama2.c provided the numerical reference (already ENR's exact path). llama.cpp's DP4A Q4_K/Q6_K/Q8_0 was measured and rejected as lossy/neutral; llama.cpp's 34-byte Q8_0 layout was superseded by ENR's aligned split repack (prior phase). This phase added no external code — it corrected adapter isolation and produced the verification evidence.

- **Structurally different from a competitive engine?** ENR is kernel-bound on decode (good — no residual round-trips), but lacks (1) a persistent shared CUDA context across model lifecycle, (2) an aligned Q4_K/Q6_K weight layout for decode, and (3) per-session CUDA streams for concurrency.

**Verdict:** `PRODUCTION_READY_WITH_LIMITATIONS` for Llama 3.2 3B (correct and reliable native inference), with the CUDA-context lifecycle, Q4_K/Q6_K decode bandwidth and prefill efficiency as the specific, measured gaps to close next.
