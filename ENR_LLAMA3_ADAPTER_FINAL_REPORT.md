# ENR — Complete Llama 3.2 Adapter: Architecture Finalization, OOP Reuse, CUDA Optimization and Production Verification

**Date:** 19 December 2026  
**Repository:** `/home/petr/git/enr-221126` (branch `master`, HEAD `c7904bc0e4c18c5a515b6eef7a373021c34173c4`; pre-existing uncommitted changes preserved)  
**Reference llama.cpp:** `/home/petr/git/llama.cpp`, commit `eb25b7263e1604b4382295563f5a924002d6f87c` (unmodified); locally built CUDA 13.2 out-of-source at `/tmp/opencode/llama-cuda-build`  
**Reference Ollama:** production service `0.40.16` on port 11434, `llama3.2:3b`, bundled runner `llama.cpp 0.9.0-dev` commit `6c01da627` (unchanged)  
**Model:** `/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf`, SHA-256 `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`, 2,019,377,376 bytes (Ollama blob byte-identical)  
**Platform:** NVIDIA GeForce RTX 5070 Ti (16,303 MiB reported; 15,841 MiB CUDA-visible; 70 SMs; sm_120), driver 595.112.07, 2× AMD EPYC 7302 (64 logical CPUs), 121 GiB RAM, Java 25.0.5.1, no `nsys`/`ncu` available  
**Evidence root (working):** `/tmp/opencode/llama_adapter_2026-12-19_v2/` (`raw/`, `logs/`, `telemetry/`, `scripts/`)  
**Evidence copy (repository):** `/home/petr/git/enr-221126/ENR_LLAMA3_ADAPTER_EVIDENCE_2026-12-19/`  
**Prior audit evidence preserved unchanged:** `ENR_LLAMA_CPP_OLLAMA_EVIDENCE_2026-12-19/` and `/tmp/opencode/threeway_2026-12-19/`

> **Final-code timing:** the last source modification (decode attention load-path and conditional prefill scratch in `prefill_kernels.cu`/`GpuTransformer.java`) was at 14:37 on 2026-12-19. The full Maven reactor (`logs/mvn_final.log`) finished at 14:38, the gated real-model CUDA suite (`logs/gated_final.log`) at 14:40, and the complete three-way verification chain (`logs/run_verify3.log`) ran from 14:41 to 15:22 against that build. No source changes occurred after 14:37. Fresh API-semantics, explicit-F16 logits, final profiles and final engine-direct benchmarks were then run at 15:23–15:25.

## 1. Executive Summary

This task completed the ENR Llama 3.2 adapter as the canonical reference implementation of the shared dense-transformer runtime: a reusable tensor-layout contract, shared configurable KV precision, shared CUDA execution and lifecycle, optimized quantized prefill, optimized long-context decode attention, regression tests, and fresh three-way verification against llama.cpp and Ollama.

### 1.1 Implemented and verified outcomes

- **Architecture/OOP:** introduced immutable `DenseTransformerLayout` consumed by both the shared CPU `Transformer` and fused CUDA `GpuTransformer`; introduced shared `KvCachePrecision` (`F16`/`F32`) for the fused KV mechanism; adapter-driven executor selection passes adapter-declared tensor mappings. Llama is the reference adapter; Qwen2/Qwen3 inherit the canonical standard layout unchanged; hybrid/MoE adapters keep their distinct executor kind. No second runtime, manager, session system, CUDA context, or parallel execution engine was introduced.
- **Prefill optimization:** GQA-grouped multi-warp FP16-MMA Flash-Attention (shared K/V staging across the query-head group, `ldmatrix` operand loads, register-packed P fragments, reverse heavy-first scheduling), Q4_K MMQ local-spill elimination, Q6_K packed scale state, activation-quantization reuse across Q/K and gate/up, fused SwiGLU+MMQ activation quantization, residual-add MMQ write-back, configurable F16/F32 device KV (default F16), and prefill chunk cap 16,384.
- **Decode optimization:** grouped split-KV decode attention with GQA head sharing and a compact combine kernel for long KV lengths; retained short-KV single-block path; preloaded K/V vectors in F16/F32 decode loops; F16 KV default.
- **Correctness and tests:** full Maven reactor **BUILD SUCCESS — 522 tests run, 0 failures, 0 errors, 65 skipped**; gated real-model CUDA suite **23/23 pass**; tokenization **278/278 exact** vs llama.cpp; full-model logits **argmax 4/4 and top-5 5/5**; split-vs-unsplit decode **100/100 greedy tokens identical**, max absolute logit difference `5.6839e-4`; fresh API semantics (stop tokens, streaming, cancellation, errors) pass; `GenerationStopTokenTest` passes.
- **Lifecycle/memory:** 100-cycle unload/reload **100/100 successful for ENR, Ollama and llama.cpp**; ENR GPU checkpoint memory constant at **1,487 MiB, drift 0.0 MiB**; 32K prefill peak **10,151 MiB** (down 1,842 MiB from the 11,993 MiB F32-KV baseline; 5,690 MiB below the 15,841 MiB CUDA-visible limit); loaded model **3,539 MiB** vs Ollama 8,369 MiB and llama.cpp 8,027 MiB.
- **Stability:** 5-minute-per-engine sustained run: ENR **569/569 success**, median decode **260.4 tok/s**, reload valid; llama.cpp 468/468, 212.2 tok/s; Ollama 581/581, 268.4 tok/s.
- **Prefill performance:** API throughput improved vs baseline by **+2.5% to +41.4%** across 128–32768 tokens (32K: 4,664.5 → **6,595.1 tok/s**, +41.4%); engine-direct 32K improved 4,714.6 → **6,631.8 tok/s** (+40.7%). ENR exceeds Ollama at **32–8192** tokens (5.22×, 4.22×, 2.40×, 1.92×, 1.49×, 1.19×, 1.03×).
- **Decode performance:** API decode vs baseline improved at **512 (+9.3%)** and **1024 (+7.9%)**; ENR beats llama.cpp at all tested lengths (**1.18×–1.22×**).

### 1.2 Honest target assessment

- **Prefill target `ENR/Ollama > 1.0` at 32..32768:** **PARTIALLY ACHIEVED.** Met at 32, 128, 512, 1024, 2048, 4096 and 8192 (1.026× at 8192); NOT met at **16384 (0.930×)** or **32768 (0.981×)**. ENR remains below llama.cpp API prefill at all lengths (0.546×–0.976×), though the long-context gap narrowed strongly from baseline (32768 ratio 0.688× → 0.976×).
- **Decode target `ENR/Ollama > 1.0` at 32..1024:** **NOT ACHIEVED.** Final API ratios are 0.989×, 0.963×, 0.956×, 0.980× and 0.940×; ENR beats llama.cpp (1.179×–1.217×) and improved long-generation API throughput, but short-generation throughput is within −1.8% to −2.8% of baseline.
- **Concurrency:** **PARTIALLY VERIFIED / NOT MATERIALLY IMPROVED.** ENR aggregate throughput stayed ~220–232 tok/s from concurrency 1 to 8 (level 8: 228.0 vs baseline 218.3, +4.4%, within run variance), whereas llama.cpp scaled 189.1 → 343.7 tok/s. Per-model `GpuTransformer.gpuLock` and the single default CUDA stream still serialize device work; no sequence batching was added (no duplicate scheduler/engine introduced).
- **Other limitations:** `nsys`/`ncu` unavailable (hardware counters NOT VERIFIED); only Llama 3.2 3B was run with real weights; Qwen2/Qwen3 reuse is contract/unit verified only; Qwen4/MiMo/DeepSeek were not real-model verified in this task.

## 2. Initial Baseline Measurements

The verified baseline from the 2026-12-19 three-way audit (preserved before changes; raw evidence `ENR_LLAMA_CPP_OLLAMA_EVIDENCE_2026-12-19/` and `/tmp/opencode/threeway_2026-12-19/`) was:

### API prefill (tokens/s, prior code)

| Prompt tokens | ENR | Ollama | llama.cpp |
|---:|---:|---:|---:|
| 32 | 2,138.8 | 393.1 | 3,875.5 |
| 128 | 5,747.6 | 1,396.0 | 8,593.1 |
| 512 | 10,291.1 | 4,444.4 | 12,878.1 |
| 1,024 | 12,326.3 | 6,400.4 | 13,968.6 |
| 2,048 | 11,806.0 | 8,638.0 | 14,367.7 |
| 4,096 | 10,918.6 | 10,638.3 | 13,727.6 |
| 8,192 | 9,458.8 | 11,069.4 | 12,453.7 |
| 16,384 | 7,184.0 | 9,882.1 | 10,019.2 |
| 32,768 | 4,664.5 | 6,760.2 | 6,778.2 |

### API decode (engine gen−1 tokens/s, prior code)

| Generated tokens | ENR | Ollama | llama.cpp |
|---:|---:|---:|---:|
| 32 | 260.5 | 261.4 | 210.4 |
| 128 | 258.0 | 264.9 | 211.4 |
| 256 | 257.3 | 265.1 | 211.1 |
| 512 | 235.3 | 263.2 | 210.6 |
| 1,024 | 227.4 | 258.9 | 209.2 |

Prior engine-level measurements: llama-bench prefill 4,485.9→6,781.2 tok/s and decode 296.5–303.4 tok/s; ENR direct prefill 2,139.1→4,714.6 tok/s and decode 222.7–250.7 tok/s (ENR direct decode includes per-token argmax). Prior memory: ENR loaded 3,537 MiB, after unload 1,487 MiB, 32K prefill peak 11,993 MiB with F32 KV; llama loaded 8,027 MiB; Ollama 8,369 MiB. Prior 100-cycle lifecycle: ENR load median 2,875.0 ms / unload 197.9 ms, GPU constant 1,487 MiB; llama 1,284.2 / 264.2 ms, constant 1,259 MiB; Ollama 3,335.2 / 653.3 ms (prior report; the preserved old raw summary had an Ollama `load_status` field bug, fixed in the final run harness). Prior baseline profiling (CUDA events): 8K prefill 843 ms wall with attention 279 ms; 512 prefill 49.8 ms with attention 2.21 ms; decode 128 ~4.12 ms kernel/token with attention 0.43 ms/token; decode 1024 attention 1.46 ms/token.

## 3. Source-Code Architecture Map

Complete Llama inference path inspected and modified:

`GGUF file -> GgufReader (enr-model-loader) -> ModelIntrospector -> ArchitectureRegistry -> Llama3Adapter/AbstractStandardTransformerAdapter -> ArchitectureDescriptor -> ExecutionPlanner/ExecutionPlan -> ModelInstance/ArchitectureExecutors -> TransformerConfig -> shared standard executor (GpuTransformer on CUDA / Transformer on CPU) -> tensor operations / CudaBackend + PTX kernels -> KVCache / fused session KV -> GenerationEngine -> EnrRuntime/API response`.

| Stage | Classes / methods | Responsibility |
|---|---|---|
| GGUF metadata and tensors | `GgufReader`, `GgufModelView`, `GgufInspector`, `ModelIntrospector.introspect` | parse/validate GGUF v3 header, metadata, tensor directory, alignment/offset bounds, quant block sizes; expose metadata + tensor names without materializing weights |
| Architecture recognition/description | `ArchitectureRegistry`, `ArchitectureAdapter`, `AbstractStandardTransformerAdapter.describe`, `Llama3Adapter`, `Qwen2Adapter`, `Qwen3Adapter`, `LlamaLayoutAdapter`, `Qwen35Adapter`, `Qwen4ExpAdapter`, `DeepSeekAdapter`, `ArchitectureDescriptor` | identify family and produce immutable execution-agnostic descriptor (dimensions, heads, layers, RoPE, norm, mixer/MLP lists, SSM/MoE/MLA specs, required capabilities) |
| Execution planning | `ExecutionPlanner.plan`, `ExecutionPlan`, `RuntimeCapabilities.current` | compare descriptor capabilities against executable capabilities; report missing capabilities explicitly; never silently approximate |
| Tensor mapping | `DenseTransformerLayout` (new), `ArchitectureAdapter.denseTransformerLayout`, `Llama3Adapter.denseTransformerLayout` | immutable tensor-name/layout contract (prefix, embedding, output norm, per-layer norms/projections, optional biases); consumed by both CPU and fused standard executors |
| Executor selection | `ArchitectureExecutors.create` | select shared executor by `ArchitectureAdapter.ExecutorKind` (`STANDARD -> GpuTransformer/Transformer`, `HYBRID -> HybridTransformer`, `QWEN4 -> Qwen4Transformer`, `DEEPSEEK -> DeepSeekTransformer`); pass adapter layout to standard executor |
| Weight loading | `ModelSources`, `ModelWeights`, `TensorEntry`, `QuantizedWeight` | lazy model open, quantized weight views, per-row/slice access, no F32 expansion of quantized weights |
| Configuration | `TransformerConfig.from`, loader `Architecture` | dimensions, heads/kv heads, blocks (trunk excluding MTP), dff, context, eps, positional encoding, RoPE theta/dim/scale, tied embeddings |
| CPU shared executor | `Transformer` (`run`, `embedTokens`, `matmulWeight`, `applyRope`, `releaseSession`, `releaseAllSessions`, `layout`) | reference per-op semantics; consumes `DenseTransformerLayout`; used by tests and non-CUDA backends; base of hybrid/Qwen4/DeepSeek executors |
| Fused CUDA executor | `GpuTransformer` (`forward`, `prefillBatched`, `decodeOne`, `attentionPrefill`, `attention`, `qkvGemv`, `gateUpSilu`, `gemvBatch`, `gemvBatchMmq`, `gemvBatchMmqAdd`, `gemvBatchPrepared`, `quantizeMmqBatch`, `prefill` allocation/growth, `releaseSession/AllSessions`, `prepare`, `computeFallbackReason`) | device-resident standard dense execution: fused session KV, chunks, grouped attention, MMQ GEMM, decode split attention, deterministic resource release; explicitly declines unsupported shapes/weights with reason |
| CUDA runtime | `CudaBackend`, `CudaDriver`, shared FFM driver context, PTX resources (`enr_prefill_kernels.ptx`, `enr_hybrid_kernels.ptx`, `enr_kernels.ptx`, `enr_quant_kernels.ptx`, `fused_kernels.ptx`) | context ownership/binding, device allocation/cache/scratch pool, module/function loading, kernel launch and error propagation, staging transfers, profiling, attribute validation; `maxMultiWarpAttentionSharedBytes`, `maxWarpsForMultiWarpAttention` |
| Kernels | `prefill_kernels.cu` (`gemm_*_mmq_mma[_add]`, `silu_mul_quantize_mmq`, `attention_prefill_mma_mw*`, `attention_decode_warps[_f16]`, `attention_decode_gqa_split_g1..g4`, `attention_decode_combine`, `kv_append_batch[_f16]`, GEMV/QKV/GateUp/RoPE/embedding kernels), `hybrid_kernels.cu` | shared tensor primitives; no duplicate engine |
| KV cache | `KVCache` (host F32 per-session CPU/facade), `GpuTransformer.FusedSession` device KV (layout `[layer][kvHead][capacity][headDim]`), `KvCachePrecision` (F16/F32 selection), `growthCapacity`/`grow` | per-session isolation, dynamic capacity growth with bounded headroom, precision-configurable device storage, explicit release and unload safety |
| Session/generation | `InferenceSession`, `GenerationEngine`, `Sampler`, `EvoBpeTokenizer`, `CancellationToken`, `EnrRuntime`, `SessionManager`, `ModelManager`, `ModelInstance` | session context/KV/state, generation loop, stop/cancel semantics, streaming, request scheduling, safe unload drain, API adaptation |
| API | `ApiHandlers`, `FamilyApiHandlers`, `OpenAiApiHandlers`, `OllamaApiHandlers` (existing shared server) | request validation, chat template rendering, tokenizer/stop mapping, routing mode (`ENR_NATIVE`/`AUTO`/`FALLBACK`/`OLLAMA`) |

## 4. Llama Adapter Responsibility Map

Llama-specific code is limited to architecture identity, metadata interpretation and tensor-layout declaration:

- `Llama3Adapter` (`id=llama3`, recognizes `"llama"`, `ExecutorKind.STANDARD`, `denseTransformerLayout() -> DenseTransformerLayout.llama()`).
- `AbstractStandardTransformerAdapter.describe` parses standard dense metadata keys (`embedding_length`, `attention.head_count[_kv]`, `block_count`, `feed_forward_length`, `context_length`, `rope.*`, `attention.layer_norm_rms_epsilon`, tokenizer vocab) into `ArchitectureDescriptor` (full attention mixers, dense SwiGLU MLPs, RMS norm, partial RoPE).
- `DenseTransformerLayout.llama()` supplies exact GGUF tensor names (`blk.%d.attn_q.weight`, `blk.%d.attn_k.weight`, `blk.%d.attn_v.weight`, `blk.%d.attn_output.weight`, `blk.%d.ffn_gate.weight`, `blk.%d.ffn_up.weight`, `blk.%d.ffn_down.weight`, norms, `token_embd.weight`, `output_norm.weight`, optional bias names). No Llama-specific execution logic was added to shared runtimes or kernels.
- Llama 3.2 3B is the only architecture benchmarked and correctness-tested against real weights in this task; all shared optimizations are gated by generic shape/capability checks in `GpuTransformer`/`CudaBackend` (headDim=128 for F16 multi-warp/split paths, dModel/dff multiples, supported K-quants Q4_K/Q6_K, tied embeddings, RoPE, no attention biases) and fall back explicitly with a reason or to per-op CPU when unsupported. F16 KV requires `headDim==128`, MMA attention and multi-warp attention support; otherwise `kvHalf` falls back to F32 storage.

## 5. Shared OOP Component Map and Reuse Contract

| Shared component | Canonical implementation | Responsibility / inputs / outputs / ownership / numerical behavior | Evidence of reuse |
|---|---|---|---|
| Tensor layout contract | `DenseTransformerLayout` (immutable record) | layer prefix + tensor suffixes + optional bias names; methods produce names for block N; layout = data, no lifecycle | Llama, Qwen2, Qwen3, LlamaLayout adapters return the same canonical layout (`ArchitectureAdapter` default `standard()` / Llama explicit `llama()`); `DenseTransformerLayoutTest` 5/5 verifies equality, custom override, precision parsing; CPU and CUDA standard executors both consume it |
| Architecture framework | `ArchitectureAdapter`, `ArchitectureDescriptor`, `ArchitectureRegistry`, `ExecutionPlanner`, `ModelIntrospector`, `RuntimeCapabilities` | family recognition, metadata → immutable descriptor, capability planning with explicit missing reasons | registry contains Llama3/Qwen2/Qwen3/LlamaLayout/Qwen35/Qwen4Exp/DeepSeek; `ArchitectureFrameworkTest` 8/8, `AdapterIsolationTest` 7/7; prior real MiMo/Qwen4 introspection |
| CUDA runtime | `CudaBackend`, `CudaDriver`, shared FFM CUDA context | context creation/destruction, per-thread binding, device alloc/free/cache/scratch pool, module/function load, launch/error propagation, staging copy, profiling; owned process-wide by runtime, released at shutdown | `GpuTransformer`, `HybridTransformer`, `Qwen4Transformer`, `DeepSeekTransformer` all use one `CudaBackend`; `CudaContextLifecycleTest` 2/2, `GpuConcurrentTest`, `GpuUnloadDuringInferenceTest`, 100-cycle lifecycle |
| KV cache mechanism | `KVCache` (host), fused session KV + `KvCachePrecision` (`F16`/`F32`) | per-session storage, dynamic growth, explicit release; layout `[layer][kvHead][capacity][headDim]`; precision configurable via shared enum | Llama fused path uses F16 default; CPU/reference uses F32; `DenseTransformerLayoutTest` covers precision parsing; `KVCacheTest` 8/8; lifecycle zero-drift tests |
| Quantization/dequantization | `GgufQuant`, `GgufReader`, MMQ/GEMV PTX kernels | GGUF block parsing/validation, Q4_0..Q8_0/K-quant dequant, quantized matmul formats (MMQ Q8_1 for Q4_K/Q6_K, DP4A opt-in) | shared by CPU backend and all fused executors; `GgufQuantTest` 7/7, `GgufQuantizedModelTest` 6/6, `GgufReaderValidationTest` 13/13, `MmqMmaNumericalTest` 1/1 |
| Standard dense executor | `Transformer` (CPU/reference), `GpuTransformer` (CUDA fused) | layer composition, norms/RoPE/GQA/MLP, prefill/decode orchestration, session state; fallback reason contract | used by Llama/Qwen2/Qwen3/LlamaLayout standard adapters; CPU `Transformer` is base of hybrid/Qwen4/DeepSeek; gated real-model tests |
| Generation/session/lifecycle | `GenerationEngine`, `InferenceSession`, `Sampler`, `EnrRuntime`, `SessionManager`, `ModelManager`, `ModelInstance`, `CancellationToken` | single generation loop, cancellation/stop, stream listener, session lifecycle, safe unload draining, metrics | all executors/adapters use same classes; `GenerationStopTokenTest` 1/1, `InferenceSessionConcurrencyTest`, `StreamingFallbackGuardTest`, `FamilyApiIntegrationTest` 7/7 |
| Tokenizer | `EvoBpeTokenizer` | byte-level BPE + `llama-bpe` pretokenizer + incremental decoder | 278/278 tokenization parity vs llama.cpp; shared by all architectures/API |

## 6. Confirmed Defects and Root Causes

| ID | Component | Finding / root cause | Remediation / status |
|---|---|---|---|
| ENR-3.2-001 | Prefill attention | Legacy multi-warp prefill processed one query head per block; GQA query heads sharing a KV head re-read/re-staged identical K/V tiles three times per block, and shared-memory P staging added bank/bandwidth overhead. | Implemented GQA-grouped blocks (all query heads sharing a kvHead share K/V staging), `ldmatrix` operand loads, register-packed P, FP16 KV path, reverse heavy-first block schedule. Verified with CPU oracle and real-model logits (`MultiWarpAttentionTest` 3/3; `prefill final profile`). |
| ENR-3.2-002 | Prefill Q4_K/Q6_K MMQ | `mmq_vec_dot_q4_k_mma` spilled 48 bytes/thread to local memory; Q6 spilled 72 bytes/thread; extra spill traffic and instruction overhead. | Kept raw packed `dmW` (Q4) and packed `scP` (Q6); Q4 local spill eliminated (48→0 B); Q6 local spill reduced (72→64 B). Gated numerical tests (`MmqMmaNumericalTest`), real quality regression and final profiles pass. |
| ENR-3.2-003 | Prefill projections/FFN | Activation re-quantized independently for Q and K, gate and up; SwiGLU wrote full `h` then separate quantize kernel read it back; residual add required an extra kernel and global round-trip for `attn_output` and `ffn_down`. | Shared activation quantization for same-type projections; fused `silu_mul_quantize_mmq`; residual-add MMQ write-back (`gemm_q4_k_mmq_mma_add`/`gemm_q6_k_mmq_mma_add`). Logits checks and quality regression pass; final profiles show `silu_mul_quantize_mmq` and no separate add kernel on the default MMQ path. |
| ENR-3.2-004 | KV cache memory/bandwidth | Fixed F32 dynamic KV consumed 11,993 MiB peak at 32K prefill and doubled attention KV traffic relative to llama.cpp/Ollama F16 KV. | Configurable shared `KvCachePrecision` (F16 default for fused standard path, F32 selectable via `-Denr.kv.precision=F32` or `ENR_KV_PRECISION=F32`); F16 append/prefill/decode kernels; dynamic growth accounts for element width; memory/perf measured in Sections 14–15. |
| ENR-3.2-005 | Decode long-context attention | Single-block-per-head decode used only 24 blocks on 70 SMs and read the same KV head three times for GQA; attention grew to 1.46 ms/token at 1024 tokens. | Grouped split-KV decode kernel (`kvHead × split blocks`, 16 warps, GQA head sharing, shared-memory partial reduction) + combine kernel for kvLen ≥ 192 (configurable); short KV keeps single-block kernel. Initial combine bug found by 100-step trace and fixed; `GqaDecodeSplitAttentionTest` verifies 100 identical greedy tokens and maxAbs logit diff `5.6839e-4`. |
| ENR-3.2-006 | Prefill scheduling/scratch | 2048-token chunk cap produced many small launches and tail imbalance at long context; legacy DP4A/weight-FP16 scratch was allocated even on the default MMQ-MMA path. | Chunk cap default 16,384 via `-Denr.prefill.chunk`; reverse q-block schedule; legacy weight-FP16 and DP4A Q8 scratch allocated only when MMA is disabled (`legacyScratch = !useMmqMma`); measured profile improvement at 16K/32K and memory results in Section 14. |
| ENR-3.2-007 | Architecture contract | `GpuTransformer` and CPU `Transformer` hard-coded `blk.*` tensor names; adapter metadata was not connected to executor tensor mapping; KV precision was a local string flag. | Added `DenseTransformerLayout` contract and `KvCachePrecision` enum; adapter-driven layout passed through `ArchitectureExecutors`; `Transformer` consumes layout for all standard tensor names; tests verify reuse. |
| ENR-3.2-008 | Numerical acceptance | NKEY16 prefill attention tiling changes FP16 softmax accumulation order vs prior NKEY32; full-model logits relRMS vs llama.cpp changed slightly (513 tokens: 0.0512→0.0608; 2049 tokens: 0.1859→0.1910) while argmax/top-5 remained exact. F16 KV introduces small decode differences vs F32 (split-vs-unsplit F16 compared; full F16 vs F32 not re-quantified at every length). | Documented as explicit numerical tolerance; greedy tokens, argmax, top-5 and quality regression preserved on tested prompts; NKEY32 `ldmatrix` variant rejected because its 253-register configuration limited occupancy to 6 warps and regressed performance. |

**Negative/rejected experiments (measured and removed from production):** J=128 and J=80 MMQ token tiles regressed prefill due occupancy/register limits (J128 1 block/SM, 459 ms vs 376 ms Q4 at 8K); shared-x GEMV decode kernels regressed gate/up 161→192 ms; fused RMSNorm-in-QKV/gate-up decode kernels increased combined kernel time and were disabled; row-major V + `ldmatrix.trans` regressed attention 701→763 ms at 16K; vectorized K/V staging regressed at 8K. These remain documented as evidence and are not active production paths.

## 7. Performance Bottlenecks and Measurements

### 7.1 Profiling methodology

- `nsys`/`ncu` unavailable; hardware occupancy/register/DRAM counters are **NOT VERIFIED**. Bottlenecks are measured with ENR's internal CUDA-event kernel profiler, client wall timing, and three-way API/server benchmarks. All kernels run on one shared CUDA context/default stream; event profiling adds measurable host/event overhead (visible in decode profile wall vs API wall).
- GPU limits: 70 SMs, 65,536 registers/SM, 102,400 B shared/SM, 101,376 B max opt-in shared/block (queried via CUDA driver). These limits governed decisions: attention blocks are limited by shared memory (one 15-warp grouped block/SM for NKEY16) and registers (124/thread); MMQ kernels target two 256-thread blocks/SM at ≤48 KiB shared and ≤128 registers/thread.

### 7.2 Baseline vs optimized kernel profile (CUDA events)

| Case | Baseline (prior audit) | Optimized final code | Main change |
|---|---:|---:|---|
| Prefill 512 | 49.8 ms wall / 2.21 ms attention | 49.0 ms profile wall (40.2 ms kernels) / 2.0 ms attention; API engine 47.4 ms | grouped GQA / ldmatrix / F16 KV / fusion |
| Prefill 2048 | attention 19.5 ms | 152.3 ms profile wall / 15.8 ms attention; API 157.4 ms | grouped GQA / ldmatrix / reverse |
| Prefill 8192 | 843 ms wall / 279 ms attention | 731.5 ms profile wall / 183.0 ms attention; API 719.8 ms | grouped GQA / register P / reverse |
| Prefill 16384 | API equivalent ≈2,280 ms (7,184 tok/s) | 1,765.1 ms profile wall / 705.3 ms attention; API 1,792.8 ms | grouped GQA + chunk 16,384 + fusion |
| Prefill 32768 | API equivalent ≈7,025 ms (4,664.5 tok/s) | 4,906.1 ms profile wall / 2,797.5 ms attention; API 4,968.7 ms | chunk 16,384 + reverse + attention/F16 KV |
| Decode 128 | attention ~0.43 ms/token; kernel ~4.12 ms/token | 675.5 ms profile decode (531.7 ms kernels, 38.3 ms attention ≈0.30 ms/token); API 250.7 tok/s vs 258.0 baseline | F16 KV + preloaded decode loads |
| Decode 1024 | attention 1.46 ms/token | 5,052.7 ms profile decode (4,378.1 ms kernels; attention 519.8 ms ≈0.508 ms/token = split 371.3 + combine 102.8 + warps 45.7); API 245.4 tok/s vs 227.4 baseline | grouped split-KV decode + combine |

### 7.3 Final kernel profile snapshots (final defaults: F16 KV, ktile16, chunk 16384, reverse schedule, fused residual add)

**Prefill (`raw/prefill_final_profile.json`):**

| Prompt | Profile wall | Attention | Q4_K MMQ (base + add) | Q6_K MMQ (base + add) | Other notable (ms) |
|---:|---:|---:|---:|---:|---|
| 512 | 49.0 ms | 2.0 ms | 26.6 ms | 8.4 ms | silu-quant 0.6, quant 0.6, rmsnorm 0.6, rope 0.6 |
| 2048 | 152.3 ms | 15.8 ms | 93.8 ms | 24.8 ms | silu-quant 4.6, quant 2.2, rope 2.1, rmsnorm 1.7 |
| 8192 | 731.5 ms | 183.0 ms | 369.7 ms | 91.1 ms | silu-quant 20.7, quant 16.7, rmsnorm 13.8, rope 9.3 |
| 16384 | 1,765.1 ms | 705.3 ms | 734.0 ms | 179.0 ms | silu-quant 41.9, quant 35.0, rmsnorm 28.7, rope 19.1 |
| 32768 | 4,906.1 ms | 2,797.5 ms | 1,468.7 ms | 358.3 ms | silu-quant 84.0, quant 69.8, rmsnorm 57.4, rope 38.2 |

Prefill is dominated by Q4_K/Q6_K MMQ at short/medium prompts and by GQA attention at long prompts (attention is 40% at 16K and 57% at 32K of profile wall). At 16K/32K the attention kernel is the main remaining gap versus llama.cpp/Ollama.

**Decode (`raw/dec_finalprof.json`, CUDA-event profile includes host/event overhead):**

| Case | Prefill | Decode wall | Kernel | Host/event | Attention total | gate_up_silu | Other top kernels (ms) |
|---|---:|---:|---:|---:|---:|---:|---|
| decode128 | 24.0 ms | 675.5 ms | 531.7 ms | 93.5 ms | 38.3 ms | 162.3 ms | gemv_q4_k_add 99.3, qkv_rope_fused 72.2, gemv_q6_k_add 53.2, gemv_q6_k_warp 49.5, rmsnorm 37.9 |
| decode512 | 18.1 ms | 2,535.1 ms | 2,143.0 ms | 358.0 ms | 209.1 ms | 651.3 ms | gemv_q4_k_add 401.0, qkv_rope_fused 298.8, gemv_q6_k_add 214.4, gemv_q6_k_warp 196.7, rmsnorm 151.2 |
| decode1024 | 24.7 ms | 5,052.7 ms | 4,378.1 ms | 716.9 ms | 519.8 ms | 1,306.7 ms | gemv_q4_k_add 812.5, qkv_rope_fused 579.0, gemv_q6_k_add 430.6, gemv_q6_k_warp 393.1, rmsnorm 311.5 |

Decode is dominated by weight-streaming GEMV (`gate_up_silu_q4_k`, `gemv_q4_k_add`, `qkv_rope_fused`, `gemv_q6_k_*`) and attention at long KV. Split decode reduced attention from the prior ~1.46 ms/token at 1024 to ~0.51 ms/token total; the remaining per-token cost is dominated by Q4/Q6 GEMV and per-token launch/RMSNorm overhead. Split decode is enabled only for F16 KV (`kvHalf`), GQA group 1–4, headDim ≤128 and kvLen ≥192; F32 KV uses the single-block decode kernel.

## 8. Implemented Optimizations (exact)

1. **GQA-grouped prefill attention** (`prefill_kernels.cu` `attention_prefill_mma_mw_impl`): blocks indexed by `(qTile, kvHead)`; `nwarpsPerHead = blockWarps/group`; each staged K/V tile shared across all `group` query heads; `ldmatrix.x4` Q loads, `ldmatrix.x2` K/V loads; P kept in registers as packed half2 A fragments (shared P removed); vectorized float4 Q staging; CUDA `f32_to_f16` moved earlier; F16 KV templated variants read half cache directly; reverse block order launches late/heavy q blocks first.
2. **F16 KV shared mechanism**: `KvCachePrecision` enum; `GpuTransformer.kvHalf/kvElementBytes`; F16 `kv_append_batch_f16`, `attention_prefill_mma_mw*_f16`, `attention_decode_warps_f16`; session growth/free/sessionDeviceBytes account element width; F32 selectable via `-Denr.kv.precision=F32` (or `ENR_KV_PRECISION=F32`); default F16; unsupported shapes fall back to F32 storage.
3. **Q4_K/Q6_K MMQ optimization**: `mmq_vec_dot_q4_k_mma` stores raw packed `dmW` (Q4 local spill 48→0 B); `mmq_vec_dot_q6_k_mma` stores raw packed `scP` (Q6 local 72→64 B); `gemm_q4_k_mmq_mma_add` / `gemm_q6_k_mmq_mma_add` write-back accumulates into the residual buffer; J64 kept (J80/J128 rejected).
4. **Prefill activation reuse and fusion**: `GpuTransformer.prefillBatched` quantizes activation once for Q/K same type and once for gate/up same type via `quantizeMmqBatch`/`gemvBatchPrepared`; `silu_mul_quantize_mmq` fuses SwiGLU activation with MMQ Q8_1 quantization; `gemvBatchMmqAdd` uses residual-add MMQ for attention output and FFN down; no raw `h` write/read on the MMQ path (the `h` buffer remains allocated for fallback safety; legacy weight-FP16 and DP4A Q8 scratch are allocated only when MMA is disabled).
5. **Prefill scheduling and scratch**: chunk cap configurable via `-Denr.prefill.chunk` default 16,384; per-chunk temporary buffers allocated/freed deterministically; legacy weight-FP16 and DP4A Q8 scratch conditional on `!useMmqMma`; reverse block scheduling; default attention key tile 16 via `enr.prefill.attention.ktile`/`ENR_PREFILL_ATTENTION_KTILE` (valid 16/32/64; NKEY16 best measured with ldmatrix/occupancy).
6. **Decode long-context attention**: `attention_decode_gqa_split_g1..g4` (grouped heads, split KV, 16 warps/block, shared-memory partial reduction) + `attention_decode_combine`; threshold defaults `minlen=192`, `targetblocks=64` via `-Denr.decode.split.minlen`/`-Denr.decode.split.targetblocks`; scratch partial buffers appended to shared session scratch (`MAX_DECODE_SPLITS=8`); short KV uses existing single-block kernel; final decode kernel loop preloads K/V vectors into registers before dot/accumulate (avoids repeated address/type branches).
7. **Architecture/OOP**: `DenseTransformerLayout` + adapter contract; `Transformer` and `GpuTransformer` consume layout; `ArchitectureExecutors` passes layout; `KvCachePrecision`; `Llama3Adapter` explicit layout; new tests.
8. **Kernel cleanup/removal**: rejected experimental `J128/J80`, decode norm fusion, shared-GEMV switches, vectorized staging, `ldmatrix.trans` V staging, and test-only properties removed from production paths; PTX regenerated via `scripts/compile_prefill_ptx.py` (sm_120).

## 9. Exact Modified Files and Methods

| File | Changes |
|---|---|
| `enr-compute-cuda/src/main/cuda/prefill_kernels.cu` | Grouped GQA prefill attention (`attention_prefill_mma_mw_impl`, `DEFINE_ATTENTION_MW`); ldmatrix x4/x2 operand loads; register-packed P; F16 KV templates; reverse scheduling; Q4 `dmW`/Q6 `scP` spill reduction; `gemm_q4_k_mmq_mma_add`, `gemm_q6_k_mmq_mma_add`; `silu_mul_quantize_mmq`; `kv_append_batch_f16`; `attention_decode_warps_f16`; `attention_decode_gqa_split_g1..g4` (`attention_decode_gqa_split_impl`); `attention_decode_combine`; preloaded decode K/V vector loads in `attention_decode_warps_impl` and split impl; rejected norm/J-tile/trans-V variants removed |
| `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java` | Kernel handles/registration/attrs: F16 KV prefill/append/decode kernels, split decode/combine (`fnAttentionDecodeWarpsF16`, `fnAttentionDecodeSplitG1..G4`, `fnAttentionDecodeCombine`), residual-add MMQ (`fnGemmQ4KMmqMmaAdd`, `fnGemmQ6KMmqMmaAdd`), fused silu-quant (`fnSiluMulQuantizeMmq`); shared-memory/warps budget helpers `maxMultiWarpAttentionSharedBytes`, `maxWarpsForMultiWarpAttention`; layout-independent kernel config |
| `enr-runtime/src/main/java/ai/enr/runtime/GpuTransformer.java` | `DenseTransformerLayout` and `KvCachePrecision` integration; `kvHalf`/`kvElementBytes` F16 KV lifecycle; `prefillChunkMax` default 16384; `legacyScratch` conditional scratch in `prefillBatched`; grouped GQA `attentionPrefill` dispatch/warps-per-head; activation quantization reuse (`quantizeMmqBatch`/`gemvBatchPrepared`), fused `silu_mul_quantize_mmq`, `gemvBatchMmqAdd` (`gemvBatchMmqAdd`/`gemvBatchMmq`); split decode dispatch `decodeSplitCount`/`attention` and scratch offsets; cleanup of rejected paths |
| `enr-inference/src/main/java/ai/enr/inference/Transformer.java` | Optional `DenseTransformerLayout` constructor/field/layout accessor; tensor names sourced from layout (`attentionQ/K/V`, `attentionOutput`, `ffnGate/Up/Down`, norms); null-safe optional attention bias handling |
| `enr-inference/src/main/java/ai/enr/inference/arch/DenseTransformerLayout.java` | **New** immutable reusable tensor-mapping contract (`llama()`, `standard()`, per-block name methods, `projectionTensors`) |
| `enr-inference/src/main/java/ai/enr/inference/KvCachePrecision.java` | **New** shared F16/F32 KV precision enum with parse/bytesPerElement/isHalf |
| `enr-inference/src/main/java/ai/enr/inference/arch/ArchitectureAdapter.java` | Default `denseTransformerLayout()` contract (standard layout for `STANDARD`, null otherwise) |
| `enr-inference/src/main/java/ai/enr/inference/arch/Llama3Adapter.java` | Explicit canonical Llama layout override `DenseTransformerLayout.llama()` |
| `enr-runtime/src/main/java/ai/enr/runtime/ArchitectureExecutors.java` | Pass adapter `denseTransformerLayout()` to `GpuTransformer` / `Transformer` |
| `enr-tests/src/test/java/ai/enr/tests/MultiWarpAttentionTest.java` | Launch helper updated to grouped-GQA block contract and dynamic shared/register-safe warps-per-head; numerical assertions preserved |
| `enr-inference/src/test/java/ai/enr/inference/arch/DenseTransformerLayoutTest.java` | **New** layout/reuse/non-standard/null/KV precision contract tests (5 tests) |
| `enr-tests/src/test/java/ai/enr/tests/GqaDecodeSplitAttentionTest.java` | **New** real-model split-vs-unsplit decode parity test (gated on `enr.model.path`) |
| `enr-compute-cuda/src/main/resources/ai/enr/compute/cuda/enr_prefill_kernels.ptx` | Regenerated from modified CUDA source via NVRTC (`scripts/compile_prefill_ptx.py`, sm_120) |
| `ENR_LLAMA3_ADAPTER_FINAL_REPORT.md` | This report |
| `ENR_LLAMA3_ADAPTER_EVIDENCE_2026-12-19/` | **New** repository copy of raw/logs/scripts/telemetry evidence (binary logits and tokenization input blob excluded; full workspace preserved in `/tmp/opencode/llama_adapter_2026-12-19_v2/`) |

No database migrations. No changes to llama.cpp source, Ollama configuration/model store, or production services. No Git mutations (add/commit/push/reset/checkout/restore/stash) performed; pre-existing uncommitted work and prior reports/evidence preserved. Benchmark harness scripts in `/tmp/opencode/llama_adapter_2026-12-19_v2/scripts/` include two accuracy fixes: `logits_compare.py` now passes explicit `-Denr.kv.precision=F16` and records actual ENR KV precision; `bench_lifecycle_memory.py` now sets Ollama `load_status` and explicitly unloads before timing.

## 10. Numerical Correctness Results

### 10.1 Maven and gated real-model tests

- Full Maven reactor after final source build (14:38): **BUILD SUCCESS** — 14 modules built; tests executed in 7 modules (model-loader 40, tokenizer 16, compute-cpu 19, compute-cuda 22, inference 49 with 8 skipped, runtime 15, tests 361 with 57 skipped): **522 tests run, 0 failures, 0 errors, 65 skipped** (`logs/mvn_final.log`). Skipped tests are model/gated tests not enabled in the default reactor.
- Gated real-model CUDA suite (14:40): **23 tests run, 0 failures, 0 errors, 0 skipped** (`logs/gated_final.log`). Classes: `CriticalRemediationRealGpuTest` 5, `GpuConcurrentTest` 1, `GpuAcceptanceTest` 1, `MultiWarpAttentionTest` 3, `RealQuantizedCudaTest` 1, `PrefillKernelsTest` 6, `MmqMmaNumericalTest` 1, `GpuUnloadDuringInferenceTest` 1, `GqaDecodeSplitAttentionTest` 1, `LlamaQualityRegressionTest` 2, `GpuPrefillAndLifecycleTest` 1, `CudaContextLifecycleTest` 2.
- New/affected test evidence:
  - `DenseTransformerLayoutTest` 5/5: Llama canonical layout; Qwen2/Qwen3/LlamaLayout reuse unchanged; custom layer names; non-standard executors return null; KV precision parsing/default/errors.
  - `MultiWarpAttentionTest` 3/3: grouped GQA prefill vs FP32 CPU reference / one-warp reference within tolerances, boundary/partial tiles, GQA ratios, prefix KV, score scale extremes, alternative key tiles, determinism.
  - `GqaDecodeSplitAttentionTest`: 100 decode steps with split enabled vs disabled (F16 KV) produced identical greedy tokens; final logits max abs diff `5.68389892578125E-4`, relRMS ≈ `7.6e-6` in the broader trace evidence; session release counts exact.
  - `GpuPrefillAndLifecycleTest`: 300-token batched prefill vs sequential reference maxDiff `0.220296`, argmax match 39935, VRAM before/after release equal (`2,011,772,928` bytes); no session leak.
  - `LlamaQualityRegressionTest`: numeric tokenizer fragments and long-context fact generation `COBALT-2749` pass.
  - `GenerationStopTokenTest` 1/1 (full reactor); `api_semantics` fresh run at 15:23 confirms ENR stop tokens (`' Paris'` → `"Paris."` finish stop; `'Paris'` → empty content, completion 1, finish stop), streaming (200, first content 23.1 ms, done 268.9 ms, 72 chars, `EOS_REACHED`), explicit cancel (`POST /api/v1/inference/cancel` returned 200 `{"cancelled":true}`, zero events after cancel, reason `CANCELLED`), and error handling (malformed JSON, missing model, unknown model all 400 `INVALID_REQUEST`).

### 10.2 Tokenization

Fresh final-code comparison (`raw/tokenization_compare.json`, 14:41): **278/278 exact matches**, 0 mismatches, against llama.cpp `/tokenize` `add_special=true`; ENR raw requests prepend BOS as documented; model SHA verified.

### 10.3 Full-model logits (final, ENR F16 KV default vs llama.cpp)

`raw/logits_compare.json` regenerated at 15:24 with explicit `-Denr.kv.precision=F16`; llama.cpp F32 and F16 KV runs generated byte-identical logit binaries in this build, so the comparison is reported once:

| Case | Tokens | max abs diff | rel RMS | argmax match | top-5 overlap | ENR ms | llama ms |
|---|---:|---:|---:|---|---:|---:|---:|
| capital | 15 | 0.5996 | 0.0577 | yes (12366) | 5/5 | 25.3 | 89.0 |
| gen | 40 | 0.3815 | 0.0314 | yes (29438) | 5/5 | 23.9 | 107.1 |
| ttft512 | 513 | 0.6598 | 0.0608 | yes (14198) | 5/5 | 55.8 | 121.9 |
| ttft2048 | 2049 | 2.1338 | 0.1910 | yes (13) | 5/5 | 161.3 | 225.5 |

Comparison to baseline (same cases): capital unchanged (0.0577); gen relRMS 0.0327→0.0314; ttft512 0.0512→0.0608; ttft2048 0.1859→0.1910; argmax and top-5 remained exact in all cases. The slight increase is the documented FP16 softmax accumulation-order change from NKEY16 grouped attention (Section 6 ENR-3.2-008) and F16 KV; argmax/top-5 and tested greedy outputs remain preserved.

### 10.4 20-prompt correctness and 8-category chat quality

- Raw correctness (`raw/correctness_20prompts_raw.json`, 14:47): 20 prompts all HTTP 200 with generated tokens; prompt token counts all equal across ENR/llama/Ollama; ENR vs llama text equal **9/20** (baseline 8/20), token-sequence equal 9/20, first token equal **18/20**; ENR vs Ollama text equal **5/20** (baseline 4/20); llama vs Ollama text equal 9/20. Deterministic rule-checklist pass counts: ENR 4/20, llama 3/20, Ollama 4/20; all failures are greedy text differences/evaluation rules, not API or token-count errors.
- Raw chat quality (`raw/chat_quality_8categories.json`, 14:48): pass ENR **6/8**, llama **5/8**, Ollama **6/8**; text equal ENR/llama **4/8**, ENR/Ollama **7/8**. ENR matches Ollama on 7/8 categories including debug/java; logic and java rule checks fail across all three engines/identically where noted (logic fails all; java fails ENR/llama/ollama under the checklist). Long-context category (2904 prompt tokens) passes for all.
- API semantics suite fresh (`raw/api_semantics_raw.json`, 15:23) completed for all three engines with 0 harness errors; ENR rejected malformed/missing/unknown requests with proper 400 responses.

## 11. Prefill Benchmark Comparison

### 11.1 Three-way API prefill (final code, medians; `raw/prefill_decode_raw.json`)

| Prompt tokens | ENR tok/s | Ollama tok/s | llama.cpp tok/s | ENR/Ollama | ENR/llama | ENR prefill ms | ENR wall ms | Baseline ENR tok/s | Delta vs baseline |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 2,078.6 | 398.0 | 3,805.4 | 5.223 | 0.546 | 15.9 | 19.6 | 2,138.8 | −2.8% |
| 128 | 5,889.0 | 1,395.0 | 8,409.4 | 4.222 | 0.700 | 21.9 | 24.4 | 5,747.6 | +2.5% |
| 512 | 10,823.0 | 4,507.4 | 12,706.5 | 2.401 | 0.852 | 47.4 | 51.9 | 10,291.1 | +5.2% |
| 1,024 | 13,135.7 | 6,828.3 | 13,896.0 | 1.924 | 0.945 | 78.0 | 83.6 | 12,326.3 | +6.6% |
| 2,048 | 13,017.4 | 8,761.5 | 14,195.7 | 1.486 | 0.917 | 157.4 | 167.1 | 11,806.0 | +10.3% |
| 4,096 | 12,663.3 | 10,613.7 | 13,788.6 | 1.193 | 0.918 | 323.5 | 347.7 | 10,918.6 | +16.0% |
| 8,192 | 11,383.2 | 11,093.5 | 12,406.6 | 1.026 | 0.918 | 719.8 | 740.0 | 9,458.8 | +20.3% |
| 16,384 | 9,139.3 | 9,830.8 | 10,025.7 | 0.930 | 0.912 | 1,792.8 | 1,839.8 | 7,184.0 | +27.2% |
| 32,768 | 6,595.1 | 6,719.6 | 6,759.8 | 0.981 | 0.976 | 4,968.7 | 5,060.7 | 4,664.5 | +41.4% |

Prompt token counts in this run: ENR/Ollama/llama all 33, 129, 513, 1025, 2049, 4097, 8193, 16385, 32769 for the sizes above (BOS included in raw tokenization); `prefill_tps_full_prompt` uses each engine's reported prompt tokens and prefill time. ENR wall includes request/response overhead beyond `prefill_ms`.

**Verdict vs stated prefill target (`ENR/Ollama > 1.0` at 32..32768):** achieved at 32–8192; **not achieved at 16,384 (0.930) or 32,768 (0.981)**. ENR remains below llama.cpp at all sizes; baseline vs llama at 32768 was 4,664.5/6,778.2=0.688×, now 0.976× (gap reduced ~4.4×). Long-context prefill is the remaining gap.

### 11.2 Engine-direct comparison (final code rerun at 15:25; `raw/enr_engine_bench_final.json`)

| Phase | Size | ENR baseline | ENR final | Delta | llama-bench | ENR/llama-bench |
|---|---:|---:|---:|---:|---:|---:|
| prefill | 32 | 2,139.1 | 2,124.9 | −0.7% | 4,485.9 | 0.474 |
| prefill | 128 | 6,899.8 | 7,010.0 | +1.6% | 9,870.4 | 0.710 |
| prefill | 512 | 11,210.6 | 11,742.7 | +4.7% | 13,779.3 | 0.852 |
| prefill | 1,024 | 12,717.5 | 13,466.8 | +5.9% | 14,813.0 | 0.909 |
| prefill | 2,048 | 12,441.0 | 13,494.3 | +8.5% | 14,640.7 | 0.922 |
| prefill | 4,096 | 11,377.1 | 12,668.7 | +11.4% | 13,971.7 | 0.907 |
| prefill | 8,192 | 9,734.6 | 11,353.3 | +16.6% | 12,410.6 | 0.915 |
| prefill | 16,384 | 7,348.0 | 9,250.9 | +25.9% | 10,011.3 | 0.924 |
| prefill | 32,768 | 4,714.6 | 6,631.8 | +40.7% | 6,781.2 | 0.978 |
| decode | 32 | 250.7 | 247.7 | −1.2% | 301.3 | 0.822 |
| decode | 128 | 246.7 | 245.6 | −0.4% | 302.2 | 0.813 |
| decode | 256 | 240.1 | 239.8 | −0.1% | 303.4 | 0.790 |
| decode | 512 | 244.3 | 246.3 | +0.8% | 300.4 | 0.820 |
| decode | 1,024 | 222.7 | 237.8 | +6.8% | 296.5 | 0.802 |

Engine-direct ENR measurements include per-token Java argmax in the timed loop; llama-bench values come from the prior audit's unmodified llama.cpp binary/model reference (`raw/llama_bench_engine.json`). The engine prefill profile explains the remaining long-context gap: attention is 705 ms of 1,765 ms at 16K and 2,798 ms of 4,906 ms at 32K.

## 12. Decode Benchmark Comparison

### 12.1 Three-way API decode (final code, medians; `raw/prefill_decode_raw.json`)

| Generated tokens | ENR tok/s (gen−1) | Ollama tok/s | llama.cpp tok/s | ENR/Ollama | ENR/llama | ENR wall ms | ENR wall tok/s | Baseline ENR tok/s | Delta vs baseline |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 254.3 | 257.0 | 211.6 | 0.989 | 1.202 | 144.7 | 221.2 | 260.5 | −2.4% |
| 128 | 250.7 | 260.4 | 209.1 | 0.963 | 1.199 | 534.8 | 239.3 | 258.0 | −2.8% |
| 256 | 252.6 | 264.2 | 212.7 | 0.956 | 1.188 | 1,045.5 | 244.9 | 257.3 | −1.8% |
| 512 | 257.3 | 262.6 | 211.5 | 0.980 | 1.217 | 2,038.0 | 251.2 | 235.3 | +9.3% |
| 1,024 | 245.4 | 261.2 | 208.1 | 0.940 | 1.179 | 4,249.7 | 241.0 | 227.4 | +7.9% |

ENR API decode rate is `(generated_tokens−1)/decode_ms`; all responses 200 with exact requested generated token counts. Wall includes prefill/tokenize/HTTP overhead; ENR wall throughput is 221.2/239.3/244.9/251.2/241.0 tok/s at 32..1024.

**Verdict vs stated decode target (`ENR/Ollama > 1.0` at 32..1024):** **not achieved**; ENR is 0.940×–0.989× of Ollama, within 1–6% across lengths. ENR **beats llama.cpp at all tested lengths (1.179×–1.217×)**. Long-generation throughput improved materially over baseline (+9.3% at 512, +7.9% at 1024) due to grouped split-KV attention; short generation is slightly below baseline (−1.8% to −2.8%), a small run-to-run/regression trade-off that remains within ~3% and is reported honestly.

### 12.2 Engine-direct decode (final rerun)

Values are in Section 11.2: ENR 247.7 / 245.6 / 239.8 / 246.3 / 237.8 tok/s at 32/128/256/512/1024; improvements vs baseline at 512 (+0.8%) and 1024 (+6.8%), short sizes −0.1% to −1.2%; llama-bench reference 301.3 / 302.2 / 303.4 / 300.4 / 296.5 tok/s. The decode profile (Section 7.3) shows attention reduced to ~0.51 ms/token at 1024; remaining cost is weight-streaming Q4/Q6 GEMV and per-token launch/RMSNorm overhead. No shared/global GEMV or fused-norm variant was kept because each regressed measured performance.

## 13. Concurrency Results

Final concurrency harness (`raw/concurrency_raw.json`, 14:46–14:47; 20 requests per level, max 32 tokens, temperature 0, unique case prefixes to defeat prefix cache, barrier launch): all 3 engines × 4 levels × 20 requests = 240/240 HTTP 200 requests, **0 failures**.

| Engine | Level | OK | Fail | Aggregate tok/s | Baseline agg | Per-request tok/s | p95 latency ms | Median TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ENR | 1 | 20 | 0 | 220.2 | 225.5 | 254.7 | 150.9 | 17.0 |
| ENR | 2 | 20 | 0 | 225.9 | 221.5 | 125.2 | 319.9 | 18.3 |
| ENR | 4 | 20 | 0 | 232.5 | 236.1 | 62.2 | 639.1 | 26.1 |
| ENR | 8 | 20 | 0 | 228.0 | 218.3 | 30.8 | 1,166.4 | 63.6 |
| llama.cpp | 1 | 20 | 0 | 189.1 | 188.7 | 210.3 | 178.7 | 8.7 |
| llama.cpp | 2 | 20 | 0 | 256.5 | 253.3 | 160.2 | 261.8 | 12.5 |
| llama.cpp | 4 | 20 | 0 | 314.2 | 318.2 | 100.9 | 419.8 | 18.8 |
| llama.cpp | 8 | 20 | 0 | 343.7 | 342.4 | 62.8 | 701.8 | 30.0 |
| Ollama | 1 | 20 | 0 | 223.1 | 223.9 | 260.4 | 150.5 | 8.1 |
| Ollama | 2 | 20 | 0 | 229.1 | 236.6 | 259.1 | 293.6 | 8.3 |
| Ollama | 4 | 20 | 0 | 225.0 | 239.4 | 260.4 | 602.5 | 8.2 |
| Ollama | 8 | 20 | 0 | 235.0 | 232.3 | 265.0 | 1,094.3 | 7.9 |

**Interpretation:** ENR aggregate throughput stays flat (~220–232 tok/s) as concurrency increases because `GpuTransformer.gpuLock` and the single default CUDA stream serialize each model's device work; requests are time-sliced rather than batched, so per-request throughput drops proportionally while p95 latency rises to 1.17 s at level 8. llama.cpp scales to 343.7 tok/s at level 8 via multi-slot/continuous batching; Ollama stays flat ~223–235 tok/s. ENR level 8 is +4.4% vs baseline aggregate (218.3→228.0), which is not a material concurrency improvement and is reported as **PARTIALLY VERIFIED / NOT ACHIEVED** against the "improved concurrency" objective. No duplicate scheduler or second engine was added; changing this requires continuous multi-session batching in the shared runtime.

The in-process shared-session probe (`raw/concurrency_raw.json` `engines.enr.shared`) attempted the HTTP path with `X-ENR-Session: audit-shared-session` and returned HTTP 400 `Session not found: audit-shared-session` for both concurrent requests (ENR has no HTTP session-creation endpoint in this server); therefore true shared-session concurrent decoding is covered by in-process tests (`InferenceSessionConcurrencyTest`, `GpuConcurrentTest`, `GpuUnloadDuringInferenceTest` 1/1 pass) rather than HTTP. This limitation is unchanged from baseline.

## 14. GPU Memory and KV Cache Results

Final memory phase (`raw/lifecycle_memory_raw.json`, 14:49–15:07; 80 ms peak polling; isolated engines with unload/process stop between engines; GPU baseline idle includes desktop/other fixed processes ≈1,259 MiB):

| Engine | Loaded MiB | After unload MiB | After server stop MiB | ctx 4096 peak | ctx 8192 peak | ctx 16384 peak | ctx 32768 peak | decode 512 peak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ENR (final) | 3,539 | 1,487 | 1,259 | 4,711 | 5,859 | 8,135 | 10,151 | 3,627 |
| ENR baseline | 3,537 | 1,487 | — | 4,937 | 5,945 | 7,961 | 11,993 | 3,711 |
| ENR delta vs baseline | +2 | 0 | — | −226 | −86 | **+174** | **−1,842** | −84 |
| Ollama (final) | 8,369 | 1,272 | — | 8,389 | 8,391 | 8,393 | 8,395 | 8,399 |
| llama.cpp (final) | 8,027 | 1,259 | — | 8,035 | 8,035 | 8,035 | 8,035 | 8,037 |

Peaks include the active prefill temporary buffers and the context KV; baseline ENR numbers are from the preserved prior audit with F32 KV and the old 2,048 chunk cap. Nominal KV formula for Llama 3.2 3B (28 layers × 2 K/V × 8 kv heads × 128 head dim × ctx × bytes): F16 = 3,584 MiB at 32K (1,792 at 16K, 896 at 8K, 448 at 4K); F32 = 7,168 MiB at 32K (3,584 at 16K). The 32K peak delta over loaded baseline is 6,612 MiB, down from 8,456 MiB baseline delta; measured difference is −1,842 MiB. At 16K the final delta is 4,596 MiB vs 4,424 MiB baseline (+174 MiB). Explanation: F16 KV halves KV bytes (nominal savings 1,792 MiB at 16K, 3,584 MiB at 32K), while the chunk-16,384 prefill path increases temporary prefill scratch by roughly 1.7–2.0 GiB relative to the old 2,048 chunk cap; at 16K the scratch increase slightly exceeds the F16 KV saving (+174 MiB net), while at 32K the larger F32-KV saving dominates (−1,842 MiB net). Peak 10,151 MiB at 32K leaves 5,690 MiB headroom below the 15,841 MiB CUDA-visible limit (GPU reported total 16,303 MiB); no OOM occurred. Decode 512 peak is 3,627 MiB (delta 88 MiB over loaded), 84 MiB lower than baseline 3,711 MiB (delta 174 MiB) due to F16 KV.

**F16 vs F32 trade-off:** F16 KV halves device KV bytes and matches llama.cpp/Ollama's F16 KV; it is the default for the fused standard path. F32 remains selectable via `-Denr.kv.precision=F32` / `ENR_KV_PRECISION=F32` for strict numerical comparison or shapes without F16 kernel support; F32 disables the split-KV decode path (single-block attention), and its memory/bandwidth are higher. Numerical checks: split-vs-unsplit F16 decode parity max abs logit diff `5.6839e-4` over 100 tokens; full-model F16 logits vs llama.cpp pass argmax/top-5; split-vs-unsplit trace relRMS ~7.6e-6. Full F16-vs-F32 logit delta was not re-quantified across every length in this task; this remains a documented limitation.

## 15. Lifecycle and Stability Results

### 15.1 100-cycle unload/reload lifecycle

Final lifecycle (`raw/lifecycle_memory_raw.json`, 15:07; each engine isolated; ENR uses `/api/v1/models/load` + unload per cycle, llama.cpp restarts `llama-server`, Ollama unloads/reloads model; baseline idle GPU 1,259 MiB):

| Engine | Cycles | Successful | Load median ms | Unload median ms | GPU checkpoint min/max MiB | Drift MiB |
|---|---:|---:|---:|---:|---:|---:|
| ENR | 100 | **100/100** | **2,783.088** | **197.892** | 1,487 / 1,487 | **0.0** |
| Ollama | 100 | **100/100** | 2,959.592 | 655.570 | 1,259 / 1,283 | 24.0 |
| llama.cpp | 100 | **100/100** | 1,326.026 | 264.216 | 1,259 / 1,259 | 0.0 |
| ENR baseline (prior) | 100 | 100/100 | 2,875.046 | 197.923 | 1,487 / 1,487 | 0.0 |
| llama baseline (prior) | 100 | 100/100 | 1,284.186 | 264.162 | 1,259 / 1,259 | 0.0 |

ENR cycle load range 2,246.8–3,857.1 ms (first cycle cold 3,857.1 ms; median 2,783.1 ms), unload range 179.2–247.1 ms; first inference median wall 16.8 ms after load; 100/100 HTTP 200 loads/first-infer/unloads. Ollama GPU checkpoints vary 1,259–1,283 MiB (24 MiB residual process/runtime variation; settles mostly 1,274–1,279 MiB) and its 100-cycle load/unload medians include Ollama's runner lifecycle; its prior raw summary had `successful: 0` due the missing `load_status` harness field (prior report values 3,335.2 / 653.3 ms); the final run used the corrected script and reports 100/100. llama.cpp GPU constant 1,259 MiB. No leaked VRAM/processes remained after phases (isolated ports closed; production Ollama on 11434 and stale ENR pid on 28780 untouched).

### 15.2 Sustained 5-minute-per-engine stability

Final run (`raw/sustained_raw.json`, 15:07–15:22; 128-token generations; 128 unique stability prompts with idx prefix; 300 s per engine; reload check after each):

| Engine | Duration s | Requests | Success | Failures | Mean wall ms | Median wall ms | P95 wall ms | Median decode tok/s | Median prefill ms | GPU mem min/max MiB | Reload OK |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ENR | 300.104 | 569 | **569** | 0 | 522.225 | 514.488 | 545.012 | **260.422** | 16.683 | 3,545 / 3,545 | yes |
| llama.cpp | 300.301 | 468 | **468** | 0 | 635.765 | 634.311 | 653.088 | 212.160 | 11.117 | 8,031 / 8,031 | yes |
| Ollama | 300.137 | 581 | **581** | 0 | 510.712 | 508.509 | 525.911 | 268.399 | 10.184 | 8,373 / 8,373 | yes |

Prior audit 5-minute baseline (`/tmp/opencode/threeway_2026-12-19/raw/sustained_5min_raw.json`) was ENR 568/568, 258.6 decode tok/s, 518.9 ms median wall; llama 470/470, 212.4 tok/s; Ollama 568/568, 268.0 tok/s. ENR sustained decode median improved slightly (258.6→260.4 tok/s) and memory stayed constant at ~3,545 MiB; all engines had zero failures and successful unload+reload. The preserved 30-minute prior-audit stability run (`/tmp/opencode/threeway_2026-12-19/raw/sustained_30min_raw.json`) remains prior baseline evidence and is not conflated with this final 5-minute run.

## 16. Full Maven Test Results

- **Full Maven reactor (final code, 14:38): `BUILD SUCCESS`** (`logs/mvn_final.log`, copied from `/tmp/opencode/threeway_2026-12-19/logs/mvn_final.log`). 14 modules built; tests reported by 7 modules: Model Loader 40, Tokenizer 16, Compute CPU 19, Compute CUDA 22, Inference 49 (8 skipped), Runtime 15, Tests 361 (57 skipped). Totals: **522 tests run, 0 failures, 0 errors, 65 skipped**.
- **Gated real-model CUDA suite (final code, 14:40): `BUILD SUCCESS` — 23 tests run, 0 failures, 0 errors, 0 skipped** (`logs/gated_final.log`). The command included `CriticalRemediationRealGpuTest` (5), `GpuConcurrentTest` (1), `GpuAcceptanceTest` (1), `MultiWarpAttentionTest` (3), `RealQuantizedCudaTest` (1), `PrefillKernelsTest` (6), `MmqMmaNumericalTest` (1), `GpuUnloadDuringInferenceTest` (1), `GqaDecodeSplitAttentionTest` (1), `LlamaQualityRegressionTest` (2), `GpuPrefillAndLifecycleTest` (1), `CudaContextLifecycleTest` (2).
- **New focused tests:** `DenseTransformerLayoutTest` 5/5 (ran in full reactor); `GqaDecodeSplitAttentionTest` 1/1 (ran in gated suite; maxAbsLogitDiff `5.68389892578125E-4`); `GenerationStopTokenTest` 1/1 in full reactor.
- **Note:** the default reactor skips model/gated tests (65 skipped, including heavy GPU and model-path tests); the gated suite explicitly enables model-path tests with `-Denr.model.path=/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf`. No source changes occurred after 14:37; test logs are valid for the final benchmarked build.

## 17. Architecture Reuse Matrix for Future Adapters

| Component / method | Llama 3.2 (reference) | Qwen2 | Qwen3 | Qwen4 (`qwen4exp`) | MiMo (`qwen35`) |
|---|---|---|---|---|---|
| `DenseTransformerLayout` contract | `DenseTransformerLayout.llama()` (verified real model) | Same canonical layout inherited through `ArchitectureAdapter.denseTransformerLayout()` (`AdapterIsolationTest`, `DenseTransformerLayoutTest` 5/5); not real-model executed | Same canonical layout inherited; not real-model executed | Returns null (QWEN4 executor kind); would need layout only for its full-attention layers | Returns null (HYBRID executor kind) |
| `AbstractStandardTransformerAdapter.describe` metadata parsing | Reference; real GGUF metadata/descriptor verified | Inherited; descriptor metadata only | Inherited; descriptor metadata only | Uses `QwenHybrid.parse` + MoE/hyper/PLE metadata | Uses `QwenHybrid.parse` + SSM/M-RoPE metadata |
| Shared `Transformer` CPU/reference executor | Verified via all tests and real model | Reusable unchanged when metadata/topology standard; attention bias support exists via layout bias methods; real verification not run | Same; real verification not run | `Qwen4Transformer` subclass; shares `Transformer` base, `HybridOps`, `MoeRouting`, `MoeBlock`, `GatedDeltaNet`, `KVCache`, `CudaBackend` | `HybridTransformer` subclass; shares `HybridOps`, `GatedDeltaNet`, `KVCache`, `CudaBackend`, tokenizer/generation/session |
| Shared `GpuTransformer` fused standard CUDA executor | Fully verified real-model (this task) | Same executor contract for standard shapes/weights; currently requires no attention biases and supported Q4_K/Q6_K shapes; otherwise explicit fallback reason/CPU path. Not real-model verified | Same conditions; not real-model verified | `Qwen4Transformer` (separate composition) reusing shared `CudaBackend`, CUDA context/memory lifecycle, hybrid kernels, generation/session; not Llama prefill/decode kernels | `HybridTransformer` (separate composition) reusing shared `CudaBackend`, `HybridKernels`, `GatedDeltaNet`, `KVCache`, generation/session; not Llama kernels |
| Shared CUDA quantized GEMM/MMQ/GEMV primitives | Reference; grouped GQA attention + split decode + F16 KV are generic shape-gated shared components (headDim/group/weights), available to standard dense adapters | Reusable when shape/capability matches; not real-model run | Reusable when shape/capability matches; not real-model run | Hybrid/MoE executor currently uses its own `HybridOps`/CUDA hybrid kernels; may reuse shared runtime/allocator/context; Llama attention kernels require standard GQA head shape and would need validation | Hybrid executor uses hybrid kernels; shared CudaBackend/lifecycle; Llama attention split/group path would require validation for its full-attention layers |
| KV cache/precision (`KVCache`, `KvCachePrecision`, fused session KV) | Reference F16 device default, F32 selectable | Reusable shared mechanism; configurable precision; not real-model verified | Reusable; not real-model verified | Uses shared `KVCache` CPU/hybrid storage; device fused session not using Llama grouped kernel | Uses shared `KVCache`/hybrid resident buffers; Llama fused session code is standard-executor-specific |
| Tokenizer, generation, stop/cancel, session lifecycle, scheduler, CUDA context | Fully shared/verified | Reused unchanged by architecture-independent runtime; not real-model verified | Reused unchanged | Reused unchanged (`Qwen4Transformer` via `ArchitectureExecutors`) | Reused unchanged (`HybridTransformer` via `ArchitectureExecutors`) |
| Architecture-specific code | `Llama3Adapter` identity/layout only; standard math in shared components | `Qwen2Adapter` metadata identity; optional attention biases via layout | `Qwen3Adapter` metadata identity/ChatML template | `Qwen4ExpAdapter`, `Qwen4Transformer` MLA/QSA/DeltaNet/MoE/PLE/hyper; genuinely different topology | `Qwen35Adapter`, `HybridTransformer` DeltaNet/full attention; genuinely different topology |

**Reuse conclusion:** shared components are implemented once and consumed by composition. Llama-specific code contains only identity, metadata parsing inherited through the standard adapter, and tensor-layout declaration; the shared `DenseTransformerLayout`, `KvCachePrecision`, CUDA runtime/context, KV lifecycle, tokenizer/generation/session, and standard executor are ready for standard dense adapters (Qwen2/Qwen3). Qwen4/MiMo honestly remain separate executor compositions for genuinely different topology, sharing the runtime/lifecycle/primitive infrastructure but not claiming unverified reuse of Llama-specific fused attention/decode paths. No duplicate runtime/manager/context/engine was created.

## 18. Remaining Limitations

- **Performance acceptance targets:** prefill `ENR/Ollama > 1.0` is achieved at 32–8192 but **not at 16,384 (0.930×) or 32,768 (0.981×)**; API decode vs Ollama is **0.940×–0.989×** (target >1.0 not met), though ENR exceeds llama.cpp at all decode lengths (1.179×–1.217×) and improved long-generation API decode vs baseline (+9.3% at 512, +7.9% at 1024). ENR API prefill remains below llama.cpp at all lengths (0.546×–0.976×), with the long-context gap heavily narrowed. Short-prompt prefill at 32 tokens is −2.8% vs baseline (run variance), and short decode is −1.8% to −2.8% vs baseline; this is disclosed rather than hidden.
- **Concurrency:** ENR aggregate throughput is flat ~220–232 tok/s at concurrency 1→8 because per-model `gpuLock` and the single default CUDA stream serialize all work; no continuous batching was implemented. Level 8 is +4.4% vs baseline (within variance), below llama.cpp's 343.7 tok/s at level 8 and p95 latency rises to 1.17 s. True HTTP shared-session concurrency is not exposed (HTTP header attempt returns 400 Session not found); in-process concurrency tests pass. This target is **PARTIALLY VERIFIED / NOT ACHIEVED**.
- **Numerical tolerance:** NKEY16 prefill attention changes FP16 softmax accumulation order; logits relRMS vs llama.cpp changed from 0.0512→0.0608 at 513 tokens and 0.1859→0.1910 at 2049 tokens (argmax/top-5 remain exact). F16 KV is default; split-vs-unsplit F16 decode parity verified within `5.6839e-4` over 100 steps; full F16-vs-F32 comparison was not re-quantified at all lengths, and in this llama.cpp build F32/F16 KV logits were byte-identical. Long-context numerical risk remains documented.
- **Profiling:** `nsys`/`ncu` unavailable; hardware occupancy/register/DRAM counters remain **NOT VERIFIED**; conclusions rely on CUDA-event profiles and timing breakdowns.
- **Memory:** 32K peak is 10,151 MiB (safe, 5,690 MiB headroom below 15,841 MiB CUDA-visible) and 1,842 MiB lower than baseline, but 16K peak is 174 MiB higher than baseline (8,135 vs 7,961) because chunk 16,384 allocates larger shared prefill scratch. If lower 16K peak is required, `-Denr.prefill.chunk=4096`/`8192` can trade some long-context speed for memory; the default 16,384 was kept because 32K peak is safe and prefill faster.
- **Architecture verification scope:** only Llama 3.2 3B was executed with real weights; Qwen2/Qwen3 reuse is contract/unit verified only (not real-model run); Qwen4/MiMo were only introspection-verified in prior audit and not real-inference verified; DeepSeek real model unavailable.
- **Rejected optimizations:** shared-memory/shared-x GEMV, fused decode RMSNorm, J80/J128 MMQ tiles, row-major `ldmatrix.trans` V staging, and vectorized K/V staging regressed and were removed; CUDA graphs were not implemented due dynamic token/positions capture complexity and kernel-correctness risk.
- **Harness notes:** prior preserved baseline Ollama lifecycle raw summary had `successful: 0` due a missing `load_status` field; the final run script was fixed and reports 100/100. Final logits metadata now explicitly records ENR F16 KV; earlier raw label was stale and regenerated. Binary logits/tokenization input blobs are excluded from the repository evidence copy but remain in `/tmp/opencode/llama_adapter_2026-12-19_v2/`.

## 19. Evidence Locations and Reproducible Commands

### 19.1 Evidence locations

**Working evidence root:** `/tmp/opencode/llama_adapter_2026-12-19_v2/`
- `raw/prefill_decode_raw.json` — final three-way API prefill/decode (14:41–14:46, final code)
- `raw/enr_engine_bench_final.json` — final direct ENR engine benchmark (15:25); `raw/enr_engine_bench_initial.json` — preserved baseline; `raw/llama_bench_engine.json` — llama-bench reference from prior audit
- `raw/prefill_final_profile.json`, `raw/dec_finalprof.json`, `raw/chunk_final_4096.json`, `raw/chunk_final_8192.json`, `raw/chunk_final_16384.json` — final CUDA-event profiles/chunk study
- `raw/concurrency_raw.json` (14:46–14:47), `raw/correctness_20prompts_raw.json` (14:47–14:48), `raw/chat_quality_8categories.json` (14:48–14:49), `raw/tokenization_compare.json` (14:41), `raw/logits_compare.json` (15:24, explicit ENR F16), `raw/api_semantics_raw.json` (15:23), `raw/lifecycle_memory_raw.json` (14:49–15:07), `raw/sustained_raw.json` + `raw/sustained_requests.csv` (15:07–15:22)
- `logs/` — per-stage logs: `run_verify3.log`, `prefill_decode.log`, `concurrency.log`, `correctness.log`, `chat_quality.log`, `logits_compare_f16.log`, `api_semantics.log`, `lifecycle_memory.log`, `sustained_5min.log`, `prefill_final_profile.log`, `dec_finalprof.log`, `enr_engine_bench_final.log`, `mvn_final.log`, `gated_final.log`, `summary_final.txt`, server logs
- `telemetry/` — `prefill_decode_telemetry.csv`, `concurrency_telemetry.csv`, `sustained_telemetry.csv`
- `scripts/` — reproducible benchmark scripts (`bench_lib.py`, `bench_prefill_decode.py`, `bench_concurrency.py`, `bench_correctness.py`, `bench_chat_quality.py`, `bench_api_semantics.py`, `bench_lifecycle_memory.py` patched, `bench_sustained.py`, `logits_compare.py` patched, `tokenize_compare.py`, Java helper sources `EnrEngineBench.java`, `EnrLogits.java`, `EnrProfileDecode.java`, `EnrProfilePrefill.java`, `llama_logits.cpp`, `run_verify3.sh`, `summarize_final.py`)
- `enr/enr.yaml` — isolated ENR server config (port 28793, `ENR_NATIVE`, fallbacks disabled)

**Repository copy:** `/home/petr/git/enr-221126/ENR_LLAMA3_ADAPTER_EVIDENCE_2026-12-19/` (raw without `*.bin`/`*.b64`, logs, scripts sources, telemetry, README, `manifest_sha256.txt`).  
**Preserved prior audit evidence:** `/home/petr/git/enr-221126/ENR_LLAMA_CPP_OLLAMA_EVIDENCE_2026-12-19/` and `/tmp/opencode/threeway_2026-12-19/` (unmodified; includes prior 30-minute sustained run and prior baseline raw/logs).

### 19.2 Reproducible commands

Environment:
```bash
export JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64
export PATH="$JAVA_HOME/bin:$PATH"
MODEL=/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf
```

Build/regenerate PTX and run tests:
```bash
cd /home/petr/git/enr-221126
python3 scripts/compile_prefill_ptx.py
mvn -q -pl enr-compute-cuda,enr-runtime -am -DskipTests package
mvn test > /tmp/opencode/llama_adapter_2026-12-19_v2/logs/mvn_final.log 2>&1

mvn -pl enr-tests -am \
  -Dtest=CriticalRemediationRealGpuTest,GpuConcurrentTest,GpuAcceptanceTest,MultiWarpAttentionTest,RealQuantizedCudaTest,PrefillKernelsTest,MmqMmaNumericalTest,GpuUnloadDuringInferenceTest,LlamaQualityRegressionTest,GpuPrefillAndLifecycleTest,CudaContextLifecycleTest,GqaDecodeSplitAttentionTest \
  -Dsurefire.failIfNoSpecifiedTests=false -Denr.model.path="$MODEL" test \
  > /tmp/opencode/llama_adapter_2026-12-19_v2/logs/gated_final.log 2>&1
```

Three-way verification chain (isolated ENR 28793, isolated llama.cpp 28794, production Ollama 11434 untouched; scripts in `/tmp/opencode/llama_adapter_2026-12-19_v2/scripts`, ENR server must be started once before `prefill_decode`/`concurrency`):
```bash
cd /tmp/opencode/llama_adapter_2026-12-19_v2/scripts
python3 tokenize_compare.py
python3 -c 'import bench_lib as B; print(B.start_enr_server("enr_server_final.log"))'
python3 bench_prefill_decode.py
python3 bench_concurrency.py
python3 bench_correctness.py
python3 bench_chat_quality.py
python3 bench_api_semantics.py
python3 logits_compare.py F16
python3 bench_lifecycle_memory.py
python3 bench_sustained.py 300
# Full wrapper used for the final run:
# /tmp/opencode/llama_adapter_2026-12-19_v2/run_verify3.sh
```

Final profiles and engine-direct benchmark:
```bash
CP=$(cat /tmp/opencode/enr_remediation/server_cp.txt)
SCR=/tmp/opencode/threeway_2026-12-19/scripts
NEW=/tmp/opencode/llama_adapter_2026-12-19_v2
java -Xmx8g --enable-native-access=ALL-UNNAMED -cp "$CP:$SCR" EnrProfilePrefill "$MODEL" 512,2048,8192,16384,32768 "$NEW/raw/prefill_final_profile.json"
java -Xmx4g --enable-native-access=ALL-UNNAMED -cp "$CP:$SCR" EnrProfileDecode "$MODEL" 128,512,1024 "$NEW/raw/dec_finalprof.json"
java -Xmx8g --enable-native-access=ALL-UNNAMED -cp "$CP:$SCR" EnrEngineBench "$MODEL" "$NEW/raw/enr_engine_bench_final.json"
python3 "$NEW/summarize_final.py"
```

Manual verification instructions:
1. Inspect `ENR_LLAMA3_ADAPTER_EVIDENCE_2026-12-19/logs/mvn_final.log` for `Tests run: 522, Failures: 0, Errors: 0, Skipped: 65` and `BUILD SUCCESS`.
2. Inspect `logs/gated_final.log` for 23 tests and `split decode parity: tokens=100 maxAbsLogitDiff=5.68389892578125E-4`.
3. Inspect `raw/prefill_decode_raw.json` for all HTTP 200 entries; verify server logs `logs/enr_*_server.log` show model load/unload without fallback messages.
4. Inspect `raw/lifecycle_memory_raw.json` summaries: ENR 100/100, GPU drift 0.0; `raw/sustained_raw.json`: ENR 569/569, reload_ok true.
5. Verify `ENR_LLAMA3_ADAPTER_EVIDENCE_2026-12-19/logs/run_verify3.log` shows all stages `rc=0` and `ALL_VERIFY_DONE`; confirm no benchmark process remains (`ss -ltnp` shows only production Ollama 11434 and pre-existing stale ENR 28780 untouched).

### 19.3 Final status classification

- **IMPLEMENTED:** GQA-grouped FP16-MMA prefill attention with ldmatrix/register-P/FP16 KV/reverse schedule; Q4/Q6 MMQ spill reduction; activation quantization reuse; fused SwiGLU+MMQ quantization; residual-add MMQ; configurable `KvCachePrecision` (F16/F32); grouped split-KV decode attention + combine with preloaded loads; `DenseTransformerLayout` contract and adapter/executor wiring; `Transformer`/`GpuTransformer` layout consumption; conditional prefill scratch; new unit/gated tests; regenerated PTX.
- **VERIFIED:** full Maven reactor BUILD SUCCESS (522 run, 0 failures, 0 errors, 65 skipped); gated real-model CUDA suite 23/23; tokenization 278/278; full-model logits argmax 4/4/top-5 5/5; 100-step split decode parity (`5.6839e-4`); fresh 20-prompt correctness (9/20 text equal ENR/llama, 18/20 first token; all HTTP 200), 8-category chat quality (6/8 ENR, 6/8 Ollama, 5/8 llama), API stop/stream/cancel/error semantics; 100-cycle lifecycle 100/100 all engines with ENR zero GPU drift; 5-min sustained 569/569 ENR, 468/468 llama, 581/581 Ollama with successful reloads; 32K prefill peak 10,151 MiB and lower decode peak.
- **PARTIALLY VERIFIED:** prefill `ENR/Ollama > 1.0` (met 32–8192, 0.930× at 16K, 0.981× at 32K); decode `ENR/Ollama > 1.0` not met (0.940×–0.989×, beats llama.cpp 1.179×–1.217×); concurrency aggregate throughput flat at 1→8 (level 8 +4.4% vs baseline, no batching; llama.cpp scales 189→343.7); long-context numerical tolerance; F16 vs F32 full-length comparison; Qwen2/Qwen3 reuse contract only (not real-model run); memory at 16K +174 MiB vs baseline due chunk 16,384 (32K −1,842 MiB, safe headroom).
- **NOT VERIFIED:** `nsys`/`ncu` hardware counters/occupancy/DRAM; real MiMo/Qwen4/DeepSeek inference; non-greedy/stochastic sampling parity; CUDA-graph performance; HTTP shared-session concurrency (no server endpoint; in-process tests pass); >32K prompt overflow behavior.
