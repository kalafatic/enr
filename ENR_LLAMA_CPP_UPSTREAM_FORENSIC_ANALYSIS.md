# ENR — llama.cpp / Ollama Forensic Upstream Analysis

**Date:** 2026-12-19  
**ENR repository:** `/home/petr/git/enr-221126` (HEAD `c7904bc0e4c18c5a515b6eef7a373021c34173c4`, pre-existing dirty tree preserved; no Git mutations)  
**Upstream reference:** `/home/petr/git/llama.cpp` (HEAD `eb25b7263e1604b4382295563f5a924002d6f87c`, clean/unchanged)  
**Ollama:** 0.40.16; installed runner `/usr/local/lib/ollama/llama-server` reports `0.9.0-dev (build 1, commit 6c01da627)`  
**Model:** `Llama-3.2-3B-Instruct-Q4_K_M.gguf`, SHA-256 `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff` (2,019,377,376 bytes; Ollama blob byte-identical)  
**GPU / runtime:** NVIDIA RTX 5070 Ti, driver 595.112.07, compute capability 12.0 (sm_120), 70 SMs; CUDA 13.2; Java 25.0.5.1

## 1. Scope and Method

This audit compared the real source/execution paths, not documentation or prior report claims:

- Verified both repository versions and working-tree states before work.
- Inspected actual llama.cpp CUDA/C++ source at commit `eb25b7263e…`.
- Inspected the installed Ollama runner binary/library metadata, exported sampler symbols, embedded option/sampler strings, and live runner journal logs from the current benchmark window.
- Inspected ENR's current `GpuTransformer`, `Transformer`, `GenerationEngine`, `Sampler`, `CudaBackend`, `CudaDriver`, and CUDA/PTX kernels.
- Implemented only transferable/adaptable improvements that had measurable verification, and rejected changes whose real-path measurements regressed.

**Important provenance distinction:** Ollama's bundled runner is version `0.9.0-dev build 1 commit 6c01da627`, while the local llama.cpp checkout is commit `eb25b7263e1604b4382295563f5a924002d6f87c`. Both contain the same core llama.cpp algorithms inspected here (MMVQ, CUDA graph capture/replay, Flash Attention vector kernel, and the optional backend-sampling API), but the binaries are not claimed byte-identical or same-commit. The installed binary's own version, symbols, and strings are evidence for what Ollama actually executes; local llama.cpp source is the detailed algorithmic reference.

## 2. Exact Upstream Provenance

Evidence files: `ENR_UPSTREAM_FORENSIC_EVIDENCE_2026-12-19/raw/upstream_provenance_refs.txt`, `llama_cpp_head.txt`, `ollama_binary_sha256.txt`, `ollama_version.txt`, `ollama_sampler_symbols.txt`, `ollama_backend_sampling_strings.txt`, `ollama_server_sampling_strings.txt`, `ollama_runner_final.log`.

Installed Ollama binaries SHA-256:

| Binary | SHA-256 |
| --- | --- |
| `/usr/local/lib/ollama/llama-server` | `234b05b2138264f8fb263c3205e85f4c290e8afe5067e280a4f6f90cdac5696b` |
| `libllama.so.0.9.0` | `0d380c14df1d5ba0ed3f2c1fed0d6cba8fd2af863e183540e56239fd2bce74c7` |
| `libllama-common.so.0.9.0` | `9db088432d489b295d8c3f1d5dc7ad5267b38a2f85d884b9a8ae9a675d0905f2` |
| `libllama-server-impl.so` | `780b5d1604fabcbe7829d17ef20a5b8f46d6b234c5df82c0df1345c87f1f5b64` |
| `cuda_v13/libggml-cuda.so` | `647e33e0b7f3bb08495b6cf868591692dcd9f0b4faf973d166d3ed8c6d0b391f` |

Key upstream symbols/locations:

- CUDA graphs: `ggml/src/ggml-cuda/common.cuh` (`ggml_cuda_graph` at 1231, cache at 1428-1452, non-blocking stream at 1488-1496), `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_graph_check_compability` 2548, key 2581, property/exec update 2585-2653, capture/evaluate 4012-4228, backend graph compute/warmup 4247-4302, stream cleanup 703-725), `src/llama-context.cpp` (`process_ubatch` 1339), `src/llama-graph.cpp` (`llm_graph_input_embd::set_input` 69, `llm_graph_input_pos::set_input` 127, `llm_graph_input_sampling::set_input` 1267, `llm_graph_result::set_inputs` 1353).
- Q8_1/MMVQ: `quantize.cu:54` `quantize_q8_1`, `:558` `quantize_row_q8_1_cuda`; `mmvq.cu:289` `ggml_cuda_should_use_mmvq`, `:397` `calc_nwarps`, `:524` `calc_rows_per_block`, `:546` `mul_mat_vec_q`, `:850` `mul_mat_vec_q_switch_fusion`, `:1249` `ggml_cuda_mul_mat_vec_q` (quantizes `src1` at `:1332`); `vecdotq.cuh:508` Q4_K and `:627` Q6_K MMVQ vector dots; `ggml-cuda.cu:1787` `ggml_cuda_should_fuse_mul_mat_vec_q`, `:3599/:3693/:3754/:3793` fused GLU call sites, `:3886/:3951` bias fusion call sites.
- Sampling/logits: `ggml/src/ggml-cuda/argmax.cu:8` `argmax_f32`, `:69` `ggml_cuda_argmax`; `src/llama-sampler.cpp:1021` greedy, `:1062` greedy `backend_init`, `:1076` greedy `backend_apply` (adds `ggml_argmax` node), `:1263` dist backend_init, `:1440/:1537/:1739/:2012/:2122/:2856` top-k/top-p/min-p/temp/temp-ext/penalties backend paths; `src/llama-graph.cpp:3711` `build_sampling`; `src/llama-context.cpp:1209` `set_sampler`, `:1584` `copy_tensor_async_rows`, `:1618` `needs_raw_logits`, `:843/:878/:1018/:1066/:1074` logits/sampled accessors; `common/sampling.cpp:120-159` `set_logits`, `:594` `common_sampler_sample`, `:762` `common_sampler_print`; `common/common.h:295` `backend_sampling = false` default (experimental), `:331` speculative draft backend sampling default true.
- Long-context attention: `ggml/src/ggml-cuda/fattn.cu:358` `ggml_cuda_get_best_fattn_kernel`, `:570` dispatch, `:259` vector dispatch; `fattn-vec.cuh:21` `flash_attn_ext_vec`, `:534/:547` cases, vectorized loads/dot and `V_DOT2_F32_F16` half2 accumulation; `fattn-common.cuh:973` `launch_fattn` occupancy/wave `parallel_blocks` selection. For this model on sm_120 (`Q.ne[1]==1`, `D=128`, F16 KV, GQA ratio 3, cc>=Ada), `fattn.cu:438-447` selects `BEST_FATTN_KERNEL_VEC`.
- Concurrency/scheduling: `src/llama-context.cpp` `process_ubatch`/`decode`/`graph_params`, `src/llama-graph.cpp` batch graph construction, `llama_batch`/`llama_seq_id` in `include/llama.h`, KV slot allocation in llama KV cache, server continuous batching in `tools/server/server-context.cpp`.

## 3. Installed Ollama Runner's Actual Implementation

The installed binary exposes the full backend-sampling API:

- `libllama.so` exports `llama_set_sampler`, `llama_get_sampled_token_ith`, `llama_get_sampled_logits_ith`, `llama_get_sampled_probs_ith`, `llama_get_sampled_candidates_*`, `llama_sampler_backend_begin`, `llama_sampler_backend_n_nodes`.
- `libllama-server-impl.so` contains the option description `Use backend sampling instead of llama.cpp sampling`.
- `libllama-common.so` contains `enable backend sampling (experimental) (default: disabled)` and the backend-selected-token log string.

However, the actual running path does **not** enable backend sampling:

- The service environment does not set the backend-sampling option; the live journal for this run prints sampler chains as `logits -> ?penalties -> ?dry -> ?top-n-sigma -> ?top-k -> ?typical -> ?top-p -> ?min-p -> ?xtc -> temp-ext -> greedy`, with no backend-sampled token message. Prior captured `/props` evidence also shows `"backend_sampling": false`.
- Journal graph logs confirm CUDA Graph reuse: `graphs reused = 9716`, `graph reallocs = 0 / 0`.
- Runner command line captured from the live journal (`raw/ollama_runner_final.log`): `/usr/local/lib/ollama/llama-server --model <blob> --port <port> --host 127.0.0.1 --no-webui --offline -c 40960 -np 1 --log-verbosity 4 --no-log-prefix --no-log-timestamps --no-jinja --chat-template chatml --flash-attn auto -b 2048 -ub 2048 --context-shift --keep 4`; `n_slots = 1`, `n_ctx_slot = 40960`, `n_keep = 4`; `--backend_sampling` is **not** passed.

Therefore Ollama's normal HTTP requests use **CPU sampling over full vocabulary logits**, even though the underlying library contains the experimental GPU sampling implementation. Our ENR optimization uses the proven GPU greedy argmax mechanism only where semantics are exactly equivalent (temperature 0, no penalties), while preserving host full-logits sampling for every other mode.

## 4. Existing ENR Implementation (Before This Task)

Exact files/methods inspected:

- `enr-runtime/src/main/java/ai/enr/runtime/GpuTransformer.java`: `forward`, `forwardSequential`, `prefill/prefillBatched/prefillTokenByToken`, `decodeOne/decodeOneLaunch`, `quantizeMmvq`, `launchMmvqGemv`, `launchMmvqGateUp`, `attentionDyn`, `decodeSplitCount`, `grow/freeSession/releaseSession`, `FusedSession`, `DecodeGraph`, `gpuLock`.
- `enr-compute-cuda/src/main/cuda/prefill_kernels.cu`: FF32 decode GEMV kernels, fused `qkv_rope_fused`, attention decode/split kernels, `quantize_q8_1_decode`, `vec_dot_q4_K_q8_1_mmvq`/`vec_dot_q6_K_q8_1_mmvq`, `mmvq_q4_k/q6_k[_add]`, `mmvq_gate_up_silu_*`, dynamic-param graph kernels, Stream-K/MMQ prefill kernels.
- `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java` / `CudaDriver.java`: module loading, stream/graph/capture APIs, kernel launch ABI, device scratch/weight cache, `downloadFloats`, `close()` lifecycle.
- `enr-inference/src/main/java/ai/enr/inference/Transformer.java`, `GenerationEngine.java`, `sample/Sampler.java`, `sample/SamplingConfig.java`: autoregressive loop does host `forward()` -> full logits `float[vocab]` D2H -> Java `Sampler.sample()`; per-request session/stop/cancellation logic.

Prior to this task ENR already had (inherited from the previous Stream-K/CUDA graph/MMVQ work, preserved):

- Shared decode MMVQ port for O, fused gate/up+SiLU, down and logits (Q8_1 activation quantization; QKV kept fused FP32).
- Per-session CUDA graph warmup/capture/replay on a dedicated non-blocking stream, fixed `[token,pos]` device params block and dynamic-parameter kernels.
- Long-context decode attention split-KV kernels (`attention_decode_gqa_split_g{1..4}`) with default `minlen=192`, `targetblocks=64`, `MAX_DECODE_SPLITS=8`, and 16 warps/block.
- Stream-K INT8 tensor-core MMQ prefill, tiled fallback, F16 KV cache fast path, host-side sampler with penalties/temperature/top-K/top-P semantics.

## 5. Concrete Differences that Matter

1. **Logits transfer / sampling:** ENR transferred full `float[128256]` (~513 KB) per token to Java and scanned/sampled on the host. Upstream llama.cpp contains a CUDA argmax kernel + backend-sampling graph integration; when enabled it returns only the sampled token (and compact sampled rows if requested) and `common_sampler_sample` skips CPU samplers. Upstream default/Ollama actual path still transfers full logits, but the proven GPU argmax implementation is available and exact for ENR greedy no-penalty requests. ENR now uses it for that exact case and retains full-logits host sampling elsewhere.
2. **Graph parameter synchronization:** Upstream graph input updates use `ggml_backend_tensor_set`/`set_tensor_async` on the stream with stream-order semantics; ENR's previous single pinned 8-byte host param buffer required an unconditional `cuStreamSynchronize` before every replay. ENR now uses a 4-slot pinned host parameter ring with per-slot completion events (`cuEventQuery`/`cuEventRecord`) so synchronous decode never blocks on a redundant pre-replay stream sync while queued/async callers cannot overwrite in-flight host data.
3. **Long-context attention parallelism and conversion:** Upstream `flash_attn_ext_vec` uses 128-thread blocks, occupancy/wave-based parallel KV blocks, vectorized loads and hardware half2/F16 conversion/dot instructions. ENR's old decode split path used a fixed 8 splits × 8 KV heads = 64 blocks of 512 threads (under-filled on 70 SMs), software branchy `f16_to_f32` conversion per F16 K/V element, and no long-context split scaling. ENR now scales splits with SM count/wave heuristic (16 splits ≤8K, 35 splits ≥16K on this 70-SM GPU) and uses hardware `cvt.f32.f16` in the decode attention inner loop. Measured 32K decode improved from 63.0 to 119.0 tok/s forward-only internal (1.89×; production greedy fast path 123.3 tok/s), 16K from 104.9 to 170.6 tok/s forward-only (production greedy 173.8 tok/s).
4. **Quantization launches:** Upstream MMVQ invokes `quantize_row_q8_1_cuda` inside each `ggml_cuda_mul_mat_vec_q` call (no cross-MATMUL Q8_1 activation cache); gate/up share one call only through the graph fusion pass (same `src1`). ENR's 85 launch/token correspond to distinct activation tensors; no duplicate activation quantization was found. An experimental ENR producer fusion (`rmsnorm + q8_1`) was tested and rejected because the single-block fused kernel serialized quantization that previously ran in parallel blocks (production A/B regressed ~4%).
5. **Concurrency:** llama.cpp/Ollama support multi-sequence/continuous batching at the context/server scheduler layer; ENR's shared `GpuTransformer` still serializes per-model GPU work with `gpuLock` and decodes one token per forward. Aggregate throughput stays flat (~273→282 tok/s from 1→8 simultaneous requests) while per-request latency grows; removing `gpuLock` alone is neither safe (shared model scratch/graph stream/CUDA context) nor sufficient without batch decode scheduling. This remains a documented architectural gap.

## 6. Existing ENR vs Upstream Reuse Decisions

- **Direct/adapted transfers implemented:** CUDA argmax kernel (with deterministic lower-index tie-break matching ENR), graph integration of argmax, event-ring graph parameter update, SM/wave-informed split-KV heuristic inspired by upstream `launch_fattn` occupancy selection, hardware F16 conversion in decode attention inner loop matching upstream half conversion behavior.
- **Already ported/preserved from prior work:** Q8_1 quantization, Q4_K/Q6_K MMVQ dp4a, generic 4-warp/1-row config, fused gate/up+SiLU, residual add, CUDA graph capture/replay and dynamic kernels, Stream-K MMQ prefill.
- **Investigated but rejected/not reused:** Fusing QKV MMVQ (2× slower than fused FP32 `qkv_rope_fused`), enabling existing DP4A flags (slower), fused RMSNorm+Q8_1 producer fusion (production regression despite fewer launches), removing `gpuLock` or introducing a new continuous-batching scheduler without a demonstrated safe batch-decode path (would duplicate scheduler/engine and require major shared runtime work), upstream graph `cudaGraphExecUpdate` (ENR deliberately re-captures per split/capacity because topology/pointers change on KV growth; simpler and verified), full GPU top-k/top-p/temperature sampling (ENR sampling semantics/RNG differ and Ollama itself does not enable backend sampling by default; only exact greedy fast path adopted).
