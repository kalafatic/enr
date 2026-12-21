# ENR Qwen4 (`qwen4exp`) Genuine Runtime and QSA Indexer Implementation Report

**Date:** 2026-12-19 · **Repository:** `/home/petr/git/enr-221126` · **Java:** 25 · **Status:** IMPLEMENTED + REAL-MODEL VERIFIED (with explicit limitations)

## A. Executive Summary

Qwen4 (`qwen4exp`) support in ENR has been extended from a short-context dense-attention implementation to a genuine QSA (Query-Sparse Attention) k-pool lightning-indexer implementation that matches the upstream `llama.cpp` `qwen4exp` semantics. The work:

1. Added a reusable `QsaIndexer` component implementing per-token raw-key buffering, k-pool block mean pooling, RMSNorm, partial split-half RoPE, query normalization/RoPE, rectified lightning scoring, top-block budget selection (`top_k / compress_ratio = 512` blocks) and incomplete-tail retention. It removes the old `UnsupportedOperationException` beyond `indexer_top_k = 2048`.
2. Wired QSA into `Qwen4Transformer` using shared KV-cache, backend attention and hyper-connection/DeltaNet/MoE components, reused `MoeBlock.routedExpertsQuantized(backend, ...)`, fixed the PLE gate clamp (`sqrt(max(|s|, 1e-6))`), supported dense FFN when `expert_count == 0`, used shared expert width metadata, and parsed explicit `attention.recurrent_layers` metadata for the layer schedule and descriptor.
3. Fixed Qwen4 tokenizer parity for the `qwen4` pre-tokenizer (`qwen35` split + `ignore_merges`), verified token-for-token against upstream `llama-tokenize` for whitespace, contractions, digits, combining marks, Unicode and ChatML prompts.
4. Diagnosed and fixed a significant shared CUDA correctness defect discovered during Qwen4 verification: `CudaBackend.upload(float[])` auto-cached device buffers by `float[]` identity after two uploads, so reused mutable activation buffers (the MoE expert hidden vector) silently produced stale results on CUDA (`relRMS = 0.628`, wrong tokens `[264, 3177, 303, 279]`). The auto-cache was removed and an explicit `ComputeBackend.matmulStableWeight` / `CudaBackend.matmulStableWeight` path was added for immutable model weights. After the fix, Qwen4 CPU and CUDA logits agree to `maxDiff = 0.000019` (prefill) / `0.000015` (decode), and both produce upstream-matching tokens `[11751, 13, 561, 6511]` (`" Paris. The capital"`).
5. Verified real-model CPU/CUDA execution, GPU allocation, prefill/decode, KV growth, greedy and seeded sampling, cancellation, concurrency, runtime unload/reload and VRAM reclamation. Full Maven reactor: **380 tests, 0 failures, 0 errors, 66 skipped** (external-model tests gated by properties).

## B. Objective and Scope

- Extend the existing ENR OOP architecture (not replace it): `ArchitectureAdapter`, `ArchitectureDescriptor`, `ArchitectureRegistry`, `Qwen4ExpAdapter`, `AbstractStandardTransformerAdapter`, `Transformer`, `Qwen4Transformer`, `ModelWeights`, `KVCache`, shared `ComputeBackend`, `HybridKernels`, `HybridOps`, `HyperConnection`, `GatedDeltaNet`, `MoeRouting`, `MoeBlock`, `GgufReader`, `Architecture`, `EvoBpeTokenizer`.
- Analyze upstream `llama.cpp` source and real GGUF metadata/bytes rather than inferring Qwen4 behavior from Qwen2/Qwen3.
- Keep architecture-specific behavior in reusable components/adapters; do not create parallel inference engines, caches or managers.
- Verify metadata parsing, tensor mapping, descriptor/plan, loading, GPU allocation, prefill/decode, KV growth, greedy/sampling, cancellation, concurrency, unload/reload and VRAM reclamation.
- Compare against independent upstream references on identical model bytes; investigate significant discrepancies honestly.
- Do not modify `llama.cpp` or Ollama; perform no Git mutations; preserve pre-existing dirty changes and prior Qwen2/Qwen3 deliverables.

## C. Upstream Provenance and Real Artifact

- Local `/home/petr/git/llama.cpp` checkout `eb25b7263e1604b4382295563f5a924002d6f87c` does **not** contain `qwen4exp`.
- Authoritative upstream source used read-only from `llama.cpp` `master` commit `ca6e2e460e78f6f2ae2771ceb532136a3b4f1db2`, downloaded/extracted under `/tmp/opencode/llama_master_src`:
  - `src/models/qwen4exp.cpp` (QSA k-pool, hyper-connections, DeltaNet, PLE, MoE, MTP, ROPE/IMROPE),
  - `src/llama-memory-hybrid-idx.cpp` (k-pool grouping/visibility, `indexer_kpool_by_order`, tail),
  - `src/llama-vocab.cpp`, `src/unicode.cpp` (`LLAMA_VOCAB_PRE_TYPE_QWEN35`, `unicode_split_qwen35`, `qwen4` `ignore_merges`),
  - `ggml/src/ggml-cpu/ops.cpp` (`ggml_compute_forward_lightning_indexer`, `ggml_compute_forward_rope_flt`).
- CPU reference binaries built from that upstream tree were used previously and retained under `/tmp/opencode` (`qwen4_ref`, `qwen4_layers_attn`, `qwen4_tensor_probe`, build and norepack variants).
- Real artifact: `/home/petr/.enr/models/qwen4/qwen4.gguf`, **36,078,191,648 bytes**, manifest digest `daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5`, architecture `qwen4exp`.
- Real metadata: 41 blocks (40 trunk + 1 MTP), 30 linear DeltaNet layers and 10 full-attention QSA layers (every 4th), dModel 2048, 16 heads, 2 KV heads, key/value length 256, RoPE dim 64, sections `[11,11,10,0]`, theta 1e7, eps 1e-6; SSM group 16, dt rank 32, state 128, inner 4096, conv 4; 256 experts top-8, expert FFN 512, shared FFN 512; hyper-connections 4 with low-rank 256; PLE layer 1, n-gram 3, 8 heads/ngram, head dim 128, conv 4, eos 248044, image token 248056; indexer 4 heads, key length 128, top-k 2048; `compress_ratios = 4` on full-attention layers and 0 on linear layers; explicit `attention.recurrent_layers` length 41.

### Verified upstream Qwen4 math alignment

- RMSNorm is standard stored-weight RMSNorm; hyper-connection grouped RMSNorm uses `[n_embd, hc]` stream-major gamma (verified against upstream layer dumps).
- RoPE is split-half partial rotary over the first 64 dims; upstream `LLAMA_ROPE_TYPE_IMROPE` with sections `[11,11,10,0]` collapses to the same rotation as ENR `HybridOps.partialRopeHalf` for text positions.
- Gated DeltaNet uses sigmoid output gate (`build_norm_gated`), tiled value-head mapping `hv % num_k_heads`.
- QSA: raw per-token indexer keys cached; complete blocks of `kpool=compress_ratio` raw keys averaged, RMSNormed with `indexer.k_norm`, partial-RoPE at block first-member position; query projected to `4x128`, RMSNormed per head with `indexer.q_norm`, partial-RoPE at token position; score `sum_h max(dot(q_h, pooled_k), 0) / sqrt(128)`; keep top `top_k / kpool = 512` visible complete blocks plus incomplete tail cells `(rank+1) % kpool`; attention over selected KV cells in ascending order.
- PLE n-gram hash uses unsigned 64-bit products/XOR, EOS window reset, per-stream signed square root gate with `sqrt(max(|s|, 1e-6))` clamp, dilated depthwise causal conv with history.
- MoE softmax top-8 routed experts plus sigmoid-gated shared expert.

## D. Architecture Findings and Changes

### Reused shared components (no duplicate engines/caches/managers)

- `Transformer` / `GpuTransformer` / `EnrRuntime` / `ExecutionPlanner` / `ArchitectureRegistry` / `Qwen4ExpAdapter` untouched as entry points.
- `Qwen4Transformer` continues to extend `Transformer` and uses shared `KVCache`, `ComputeBackend`, `HybridKernels`, `HybridOps`, `HyperConnection`, `GatedDeltaNet`, `MoeRouting`, `MoeBlock` and packed `QuantizedWeight`.
- Added `QsaIndexer` as a standalone reusable helper/state class (no model-family branching, no engine/lifecycle logic) rather than a new executor or cache service.
- MoE routed experts now call the existing shared `MoeBlock.routedExpertsQuantized(backend, ...)`.
- QSA attention reuses the existing shared backend attention path by constructing compact selected K/V rows and calling `backend.attention(...)` with unchanged `attentionScale`/`startPos` contract.

### Modified production files

| File | Change |
|---|---|
| `enr-inference/src/main/java/ai/enr/inference/QsaIndexer.java` (new) | Per-layer QSA k-pool cache: raw tail buffer, pooled complete blocks, block start positions, mean/RMSNorm/partial-RoPE pooling, query normalization/RoPE, rectified lightning scores, top-budget selection with deterministic tie-break, ascending selected cells plus incomplete tail; reset. |
| `enr-inference/src/main/java/ai/enr/inference/Qwen4Transformer.java` | Removed temporary debug instrumentation; added QSA indexer state/cache in `State`; integrated QSA selection in attention and removed old >top_k rejection; added metadata validation (hc>1, dims, last-layer attention, single kpool>1 dividing topK, required indexer tensors); explicit `attention.recurrent_layers` schedule; `matmulIndexer` uses canonical F32 dequantized BF16/F16 projections via `backend.matmulStableWeight`; MoE reuses `MoeBlock.routedExpertsQuantized(backend,...)`; shared-expert width uses `expert_shared_feed_forward_length`; dense FFN path for `n_expert == 0`; PLE gate clamp fix; F32 token embedding fallback; clearer `forwardHidden` unsupported message. |
| `enr-model-loader/src/main/java/ai/enr/loader/api/Architecture.java` | Added `recurrentLayers` metadata property/accessors. |
| `enr-model-loader/src/main/java/ai/enr/loader/gguf/GgufReader.java` | Parses `attention.recurrent_layers` via `kvBoolArray`. |
| `enr-inference/src/main/java/ai/enr/inference/arch/GgufModelView.java` | Added `boolList` view helper. |
| `enr-inference/src/main/java/ai/enr/inference/arch/QwenHybrid.java` | Builds layer mixer schedule from explicit `recurrent_layers` when present, else interval. |
| `enr-inference/src/main/java/ai/enr/inference/arch/RuntimeCapabilities.java` | Updated `ATTENTION_INDEXER` capability comment to reflect implemented QSA sparse selection. |
| `enr-tokenizer/src/main/java/ai/enr/tokenizer/EvoBpeTokenizer.java` | Added `qwen35`/`qwen4` pre-tokenizer split and `qwen4` `ignore_merges` exact byte-encoded word emission. |
| `enr-compute/src/main/java/ai/enr/compute/ComputeBackend.java` | Added default `matmulStableWeight(a, b)` contract for immutable weight operands. |
| `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java` | Removed unsafe auto-cache of any `float[]` seen twice; added `matmulStableWeight` using explicit `uploadStableFloats` caching for stable weight operands; activation uploads are always fresh. |
| `enr-inference/src/main/java/ai/enr/inference/Transformer.java`, `HybridTransformer.java`, `DeepSeekTransformer.java` | Use `matmulStableWeight` only for stable F32 model weight operands; activation/tied-transposed operands keep normal fresh `matmul`. |

### CUDA correctness defect investigation (significant discrepancy)

- Initial Qwen4 CUDA run generated `[264, 3177, 303, 279]` (`" a city in the"`) versus CPU/upstream `[11751, 13, 561, 6511]` (`" Paris. The capital"`); logit `relRMS = 0.6284`, `maxDiff = 8.55`.
- Prior logs (`/tmp/opencode/qwen4_remediation_tests.log`, 2026-12-16 21:32) show the same mismatch existed before this task, while `/tmp/opencode/qwen4_cuda_final.log` (2026-12-16 12:27) produced correct tokens.
- Isolation showed every individual CUDA kernel matched CPU (`Q4_K`/`Q6_K` warp GEMV, F32 matmul, partial RoPE, causal conv, DeltaNet, gated RMSNorm sigmoid, sigmoid mul, SwiGLU), but `MoeBlock.routedExpertsQuantized` differed (`relRMS = 0.539`) because the expert loop reuses one `float[] h` activation buffer while `CudaBackend.upload(float[])` cached it after the second upload and returned stale device data for later experts.
- Fix: removed implicit identity caching from `CudaBackend.upload`; introduced explicit `matmulStableWeight` using `uploadStableFloats` for immutable model weights; regression test `CudaMutableUploadTest` covers both mutated `matmul` operands and mutated `matmulQuantized` activations.
- Post-fix measurement: CPU vs CUDA Qwen4 prefill `maxDiff = 0.000019`, decode step 0 `0.000015`, decode step 1 `0.000015`, identical argmax; CUDA generated tokens equal CPU and upstream.

## E. Metadata Parsing, Descriptor and Loading Verification

Verified by `Qwen4LoadTest`, `ArchitectureFrameworkTest`, `Qwen4IndexerRealModelTest` and `ModelIntrospector`:

- GGUF family `qwen4exp`, 41 blocks, 912 tensors, header load ~146–262 ms.
- Parsed fields validated: vocab 248320, dModel 2048, heads 16, kvHeads 2, keyLength 256, valueLength 256, ropeDim 64, ropeSections `[11,11,10,0]`, theta 1e7, eps 1e-6, context 1048576, expert 256/8, expertFfn 512, sharedFfn 512, hc 4/256, indexer 4/128/2048, nextn 1, PLE ngram 3, 8 heads/ngram, conv 4, layer `[1]`, embeddingLengthPerLayerInput 128, compress ratios length 41 with 4 at attention layers and MTP layer, recurrentLayers length 41 (`[0]=true`, `[3]=false`, `[40]=false`).
- Descriptor: `qwen4exp` → `Qwen4ExpAdapter`, `ExecutorKind.QWEN4`, hybrid, MoE spec, hyper-connection spec, required capabilities including `ATTENTION_INDEXER`; `ExecutionPlanner` reports executable with empty missing capabilities.
- Packed 3-D MoE expert slices addressed without full F32 expansion (`Q4_K`/`Q6_K` byte offsets verified in `Qwen4LoadTest`).
- QSA indexer tensors in real GGUF are BF16 (`blk.N.indexer.q_proj.weight`, `k_proj.weight`); norms are F32 length 128; canonical F32 dequantized layout `[in][out]` verified against independent direct matvec in `Qwen4IndexerRealModelTest`.

## F. QSA Implementation Details

- `QsaIndexer.Cache` stores raw incomplete-block keys `[kpool][128]` and pooled complete-block keys `[blocks][128]` with block start positions; grows pooled arrays geometrically.
- Pooling: mean of `kpool` raw keys → standard RMSNorm (`indexer.k_norm`, eps 1e-6) → partial split-half RoPE (`rope_dim=64`) at block first-member position.
- Query: per-head RMSNorm (`indexer.q_norm`) → partial split-half RoPE at token position.
- Score: `sum_h max(dot(q_h, pooled_k), 0) / sqrt(128)`; all visible complete blocks scored; top budget `top_k / kpool = 512` retained using deterministic min-heap (lower block index wins ties at boundary); selected block cells sorted ascending, followed by incomplete tail cells.
- Selection is activated per full-attention layer when `compress_ratios[il] > 0`; ratio 0 layers keep dense attention. Constructor rejects `kpool == 1`, non-dividing top_k, mixed nonzero ratios, missing indexer metadata/tensors, `hc <= 1`, invalid attention dimensions, or a non-attention last trunk layer.
- `Qwen4Transformer.attention` computes selected cells, builds compact selected K/V rows from previous KV cache + current token local K/V, attends with the shared backend, applies sigmoid gate, output projection, then appends current K/V to shared `KVCache`.
- Long-context behavior is bounded to at most `512*4 + tail` = ≤2051 cells per query after the 2048-token boundary.
- Indexer BF16/F16 projections are dequantized once into canonical F32 `ModelWeights` cache and executed through `matmulStableWeight`, avoiding silent CUDA-to-CPU fallback of `matmulQuantized` for non-Q4/Q6/Q8 types; in real CUDA runs `cpuFallbackCounts()` is `{}`.

## G. Numerical Verification and Synthetic Tests

New tests:

- `enr-inference/src/test/java/ai/enr/inference/QsaIndexerTest.java` (5 tests)
  - pooled keys match independent mean/RMSNorm/RoPE reference for block 0 and block 1 at their own start positions;
  - query norm/RoPE matches reference at position 9;
  - lightning score matches independent rectified head sum and all-negative rectification;
  - selection keeps all cells and tail while visible blocks fit budget;
  - real geometry selection beyond top-k: 515 blocks (`kpool=4`, `top_k=2048`) keeps exactly 512 blocks = 2048 cells, matches independent top-512 cell list, and keeps tail cells appended at 2052/2053.
- `enr-tests/src/test/java/ai/enr/tests/Qwen4IndexerRealModelTest.java`
  - real BF16→F32 q_proj canonical layout vs independent matvec;
  - real 4-head/128-dim/rope-64 geometry with 513 blocks + 2 tail cells produces 2048+2 selected cells, finite non-negative scores, unique ascending cells.
- `enr-inference/src/test/java/ai/enr/inference/Qwen4SparseAttentionTest.java` (4 tests)
  - synthetic all-attention Qwen4 model with `kpool=2`, `top_k=4` (budget 2 blocks) and independent full-model reference;
  - at 4 and 5 tokens QSA selects every cell and matches the dense path;
  - at 10 tokens sparse selection matches independent reference;
  - incremental decode across forced KV-cache growth (`initialCapacity=3`, 10 tokens) matches a fresh full-prefix reference at every step;
  - `forwardHidden` throws explicit `UnsupportedOperationException` mentioning hidden-state/MTP.
- `enr-tests/src/test/java/ai/enr/tests/CudaMutableUploadTest.java` (2 tests)
  - repeated mutated `matmul` operands match CPU each iteration (would fail under old identity auto-cache);
  - repeated mutated `matmulQuantized` activations match CPU; stable-weight path matches CPU.

## H. Real-Model Results and Upstream Comparison

All tests gated on `-Denr.qwen4.path=/home/petr/.enr/models/qwen4/qwen4.gguf`.

| Test | Result |
|---|---|
| `Qwen4LoadTest` | PASS: metadata/tensor assertions, packed expert addressability |
| `Qwen4TokenizerParityTest` | PASS: 7 prompts match upstream `llama-tokenize` exactly (normal, leading/multiple spaces, contractions, digits/underscore, combining accent `e\u0301`, Chinese, ChatML control tokens) |
| `Qwen4DeltaLayerTest` | PASS: real layer-0 delta layer output length 8192, mean|out| 0.0305, max|out| 1.158 |
| `Qwen4GenerationTest` (CPU) | PASS: 5 prompt tokens → greedy `[11751, 13, 561, 6511]`, text `" Paris. The capital"`, 39,309 ms; matches upstream reference tokens exactly (`/tmp/opencode/qwen4_ref_out.txt`) |
| `Qwen4CudaGenerationTest` (CUDA) | PASS: same tokens `[11751, 13, 561, 6511]`, `fallbacks={}` |
| `Qwen4ForwardTest` (CPU) | PASS: 2 tokens × 40 layers, 24,538 ms, argmax 4199, finiteness |
| `Qwen4RuntimeTest` (CPU runtime) | PASS: chat prompt runtime output tokens `[11751, 13, 561, 242476]`, reason `MAX_TOKENS_REACHED` |
| `Qwen4RealModelLifecycleTest` | PASS: see below |

`Qwen4RealModelLifecycleTest` details:

- CPU prefill `31,305 ms` vs CUDA prefill `2,747 ms` on a previously host-cache-warmed model (speedup 11.40×).
- CPU vs CUDA logits: prefill `maxDiff=0.000019` argmax 11751; decode step 0 `maxDiff=0.000015` argmax 13; decode step 1 `maxDiff=0.000015` argmax 561; identical greedy tokens.
- Concurrent CUDA sessions on shared executor: byte-identical logits, `fallbacks={}`.
- Cancellation via shared `GenerationEngine`: `reason=CANCELLED`, generated 2 tokens (<64 max).
- Seeded non-greedy sampling (`temperature 0.8, top_p 0.9, top_k 40, seed 123`): deterministic across two sessions, tokens `[11751, 11]`.
- Production runtime two full load→infer→unload cycles on CUDA: tokens `[11751]` each, backend closed, `vramAfterUnload=0` each cycle.
- CUDA backend VRAM after `close()`: 0.

### Upstream CPU vs ENR comparison notes

- ENR CPU logits differ from upstream `llama.cpp` CPU logits on the real Qwen4 model (upstream reference top logits e.g. step0 `11751=16.8566`; ENR CPU step0 `11751=17.2640`) while greedy tokens and top-5 ordering/argmax agree over the tested 4-step prefix. This difference is consistent with `llama.cpp` CPU Q4_K/Q6_K GEMV using Q8 activation quantization/repacking versus ENR F32 activations, and with different accumulation orders; it is not a Qwen4 math mismatch (individual ENR/Python F32 math checks and layer-0 HC comparisons were previously verified against upstream Qwen4 dumps).
- ENR CUDA after the upload-cache fix is numerically equal to ENR CPU within ~2e-5, and therefore also produces the upstream-matching greedy tokens on identical bytes.

## I. Performance and GPU Allocation / VRAM

Measured in `qwen4_cuda_perf.log` (cold process, RTX 5070 Ti 16 GiB, no concurrent external GPU workload; external Ollama was not running):

| Metric | Value |
|---|---|
| Cold CUDA prefill (5 tokens, includes lazy host GGUF weight materialization) | `21,765 ms` |
| Warm CUDA prefill (5 tokens, host/device caches warm in JVM) | `2,747–2,816 ms` |
| CPU prefill (5 tokens, warmed model) | `30,719–31,305 ms` |
| CUDA decode steps (4 tokens) | `140.5, 146.2, 107.1, 101.2 ms` → `6.8–9.9 tok/s` |
| CUDA VRAM after prefill | `5.03 GB` allocated |
| CUDA VRAM peak over prefill + 4 decodes | `6.15 GB` |
| CUDA VRAM after backend close | `0 B` |
| CUDA fallback counters | `{}` (no tracked CPU fallback ops) |
| Qwen4 CPU generation total (5 prompt + 4 decode) | `39,309 ms` |

Notes: CUDA Qwen4 uses host-side compact KV arrays per attention step and Java control-path for hyper-connection mixing, PLE and indexer pooling/scoring; major matmuls, attention, DeltaNet and MoE expert GEMV execute on GPU. Cold prefill dominates because quantized tensor raw bytes are lazily materialized from GGUF into Java heap on first touch (`QuantStore`/`PackedQuantStore`); model VRAM peak is well below the 16 GiB device capacity but host heap usage is significant (~tens of GB for full 36 GB GGUF lazy materialization across all layers).

## J. Regression Verification

| Command / suite | Result |
|---|---|
| `mvn test` (full reactor, Java 25, default properties) | **PASS** – 380 tests in `enr-tests`, 0 failures, 0 errors, 66 skipped (gated external-model tests); reactor `BUILD SUCCESS` in 1:03 |
| `mvn -q -pl enr-inference,enr-tokenizer,enr-model-loader -am test` | PASS (includes `QsaIndexerTest`, `Qwen4SparseAttentionTest`, tokenizer/loader tests) |
| `mvn ... -Dtest=Qwen4LoadTest,Qwen4TokenizerParityTest,Qwen4IndexerRealModelTest,Qwen4DeltaLayerTest -Denr.qwen4.path=...` | PASS |
| `mvn ... -Dtest=CudaMutableUploadTest` | PASS |
| `mvn ... -Dtest=Qwen4GenerationTest -Denr.qwen4.path=...` | PASS |
| `mvn ... -Dtest=Qwen4CudaGenerationTest -Denr.qwen4.path=...` | PASS |
| `mvn ... -Dtest=Qwen4ForwardTest,Qwen4RuntimeTest -Denr.qwen4.path=...` | PASS |
| `mvn ... -Dtest=Qwen4RealModelLifecycleTest -Denr.qwen4.path=...` | PASS |
| `LlamaQualityRegressionTest` (`-Denr.model.path=llama3.2-3b...`) | PASS – quality answer `COBALT-2749` |
| `GpuTransformerCorrectnessTest` (`llama3`, `-Denr.decode.mmvq=false`) | PASS – prefill `maxDiff=2.38e-5`, 24 decode steps all argmax MATCH, max step `6.38e-3` |
| `GpuPrefillAndLifecycleTest` (`llama3`) | PASS – 300-token prefill vs sequential argmax 39935 MATCH, `maxDiff=0.2446`, VRAM stable over 8 sessions |
| `GpuTransformerCorrectnessTest` default MMVQ | Pre-existing known caveat: prefill `maxDiff=0.1413`, argmax still MATCH (same as prior Qwen2/Qwen3 report; caused by existing MMVQ Q8_1 activation quantization, not this task) |
| Prior Qwen2/Qwen3 deliverables | Preserved untouched (`ENR_QWEN2_QWEN3_SHARED_RUNTIME_ALIGNMENT_REPORT.md/.json` and evidence dir); `QwenTransformerReferenceTest` and `QwenKernelNumericalTest` pass in full reactor |

Artifacts/logs in `ENR_QWEN4_QSA_EVIDENCE_2026-12-19/logs/`:
- `full_reactor_test.log`
- `qwen4_unit_tests.log`
- `qwen4_focused_real_tests.log`
- `cuda_mutable_upload_test.log`
- `qwen4_cpu_generation.log`
- `qwen4_cuda_generation.log`
- `qwen4_forward_cpu.log`
- `qwen4_runtime_cpu.log`
- `qwen4_real_model_lifecycle.log`
- `qwen4_cuda_perf.log`
- `llama3_cuda_regressions.log`

## K. Limitations and Unsupported Cases

1. **MTP / NextN block not executed**: the optional MTP draft block (layer 40, and `nextn.*` tensors) is metadata-recognized and excluded from the primary 40-layer trunk; draft decoding is not implemented.
2. **`forwardHidden` unsupported**: throws explicit `UnsupportedOperationException`; Qwen4's final hyper-connection output state is not a single per-token residual stream.
3. **Multimodal/image inputs not supported**: PLE image/embd-batch behavior (`ple.image_token_id` 248056) is not implemented; this executor is text-token only. `ple.image_token_id` is not parsed into `Architecture`.
4. **Real full-model >2048-token sparse forward not executed**: synthetic end-to-end sparse QSA tests (including KV growth and >budget selection) and real-tensor real-geometry indexer budget tests pass; short real-model full forward CPU/CUDA passes and matches upstream. A full real-model 2049+ token forward was not executed: CPU sequential prefill is ~6 s/token (hours for 2049 tokens), and CUDA sequential prefill/attention is hours-scale risk/several minutes at cold/warm; report this test as **NOT VERIFIED** rather than claiming it.
5. **Sequential token processing**: no batched/parallel prefill for Qwen4; performance is dominated by per-token host↔device transfers and lazy host weight materialization on cold start.
6. **CPU control-path ops on CUDA**: hyper-connection mixes, PLE gating/dilated conv, indexer pooling/scoring/selection are Java host math; major linear algebra/attention/DeltaNet/MoE execute on CUDA. The `cpuFallbackCounts()` counter tracks only explicit fallback wrappers, which is empty.
7. **Host memory behavior**: lazy quantized tensor caching materializes large raw byte arrays in Java heap on first touch; running multiple full Qwen4 model tests in one JVM can require tens of GB of heap unless caches are released (`LoadedModel.releaseHostCaches()` / unload).
8. **Tokenizer parity scope**: verified on selected prompts against upstream `llama-tokenize`; not exhaustive fuzz-tested.
9. **Qwen2/Qwen3 real-model artifacts absent**: real Qwen2/Qwen3 model files are not present in this environment; their prior verified deliverables are preserved and their unit/reference tests pass in the full reactor. Llama3 GPU regressions confirm the shared CUDA caching change is safe for the fused path.

## L. Future Reuse and Extension Points

- `QsaIndexer` is architecture-agnostic k-pool lightning indexer state/selection; reusable for other QSA/glm5-next-style sparse indexer architectures; can later be backed by a GPU sparse-attention kernel to avoid host compact K/V arrays and unlock fast real long-context prefill.
- `ComputeBackend.matmulStableWeight` provides an explicit safe caching contract for immutable F32 model weights; future executors should use it for weights and keep mutable activations on `matmul`.
- `Architecture.recurrentLayers` / `GgufModelView.boolList` improve metadata fidelity for hybrid schedules beyond interval-only models.
- Existing `MoeBlock.routedExpertsQuantized(backend,...)`, `GatedDeltaNet`, `HyperConnection`, `HybridOps` and `KVCache` are directly reusable for future Qwen4 variants (dense FFN, different shared widths, additional QSA layers).
- MTP could reuse the same Qwen4 trunk layer executor plus `nextn` projections/hyper-connection output mix if draft decoding is added later.

## M. Final Verdict

| Area | Verdict |
|---|---|
| QSA k-pool indexer + sparse selection (including >top_k, budget and tail) | **IMPLEMENTED + VERIFIED** (unit + synthetic end-to-end + real-tensor geometry) |
| Qwen4 real-model metadata/descriptor/loading/tensor mapping | **VERIFIED** |
| Qwen4 real-model CPU short-context prefill/decode/generation | **VERIFIED** (matches upstream greedy tokens) |
| Qwen4 real-model CUDA execution/GPU allocation/prefill/decode | **VERIFIED** (CPU/CUDA logits agree ~2e-5; no tracked CPU fallback; VRAM reclaimed) |
| KV growth (Qwen4 executor path) | **VERIFIED** (synthetic end-to-end incremental growth + shared KVCache) |
| Greedy and seeded sampling | **VERIFIED** |
| Cancellation | **VERIFIED** (shared GenerationEngine cancellation on real Qwen4 CUDA) |
| Concurrency | **VERIFIED** (identical concurrent CUDA sessions) |
| Unload/reload + VRAM reclamation | **VERIFIED** (production runtime cycles + backend close reports 0 B) |
| Tokenizer parity for `pre=qwen4` | **VERIFIED** on 7 prompts vs upstream `llama-tokenize` |
| Full real-model >2048-token sparse forward | **NOT VERIFIED** (covered synthetically + real indexer geometry; real long run cost prohibitive) |
| MTP / `forwardHidden` / multimodal PLE | **UNSUPPORTED (explicitly reported)** |
| Full Maven reactor regression | **PASS** (380 tests, 0 failures/errors, 66 gated skips) |
| Shared CUDA mutable-upload defect | **FIXED + REGRESSION TESTED** |

**Overall: IMPLEMENTED, with real-model CPU/CUDA verification passing and all remaining unsupported/unverified areas explicitly disclosed.**
