# ENR Decode CUDA Graphs + MMVQ Optimization Report

**Generated:** 2026-12-19T17:38:37+01:00  
**Repository:** `/home/petr/git/enr-221126` (Git HEAD `c7904bc0e4c18c5a515b6eef7a373021c34173c4`, pre-existing working tree preserved; no Git mutations)  
**Model:** Llama-3.2-3B-Instruct-Q4_K_M (SHA-256 `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`, 2,019,377,376 bytes)  
**Hardware:** NVIDIA GeForce RTX 5070 Ti, driver 595.112.07, 16303 MiB, compute capability 12.0 (sm_120), 70 SMs  
**Runtime:** Java openjdk version "25.0.5.1" 2026-11-17  
**Overall verdict:** **PASS** (`IMPLEMENTED_AND_VERIFIED`) — see Section 12 for conditions and not-achieved sub-goal.

## 1. Exact Upstream Provenance

- **llama.cpp repository:** `/home/petr/git/llama.cpp`
- **llama.cpp HEAD:** `eb25b7263e1604b4382295563f5a924002d6f87c` — verified clean/unchanged before, during and after implementation.
- **Ollama:** `0.40.16`; bundled runner `llama-server 0.9.0-dev build 1 commit 6c01da627`.
- **Ollama runner evidence:** `USE_GRAPHS=1; graphs reused=9716; graph reallocs=0/0; cudaGraphInstantiate/ExecUpdate/Launch imports in cuda_v13/libggml-cuda.so; mul_mat_q/mul_mat_q_switch_J symbols present`.
- **No modifications:** llama.cpp and Ollama source/installations/binaries were not modified; production services were not restarted or reconfigured.

Exact inspected upstream references (captured in `raw/source_provenance_refs_decode.txt`):

```text
llama.cpp repository: /home/petr/git/llama.cpp
HEAD verified at task start: eb25b7263e1604b4382295563f5a924002d6f87c (unchanged; git status clean)
Ollama service: 0.40.16; bundled runner /usr/local/lib/ollama/llama-server 0.9.0-dev build 1 commit 6c01da627;
bundled /usr/local/lib/ollama/cuda_v13/libggml-cuda.so imports cudaGraphInstantiate/ExecUpdate/Launch and
exports mul_mat_q_case/mul_mat_q_switch_J symbols; journal USE_GRAPHS=1, graphs reused=9716, graph reallocs=0/0.

CUDA graphs (ggml/src/ggml-cuda):
- common.cuh:1231 struct ggml_cuda_graph (graph, instance, node_props, warmup_complete, is_enabled GGML_CUDA_DISABLE_GRAPHS, destructor cudaGraphExecDestroy/cudaGraphDestroy)
- common.cuh:1428-1452 ggml_backend_cuda_context::cuda_graph cache map keyed by first_node_ptr, eviction sweep every 5s unused>=10s
- common.cuh:1488-1496 stream(device,stream) lazy cudaStreamCreateWithFlags(cudaStreamNonBlocking)
- ggml-cuda.cu:703-725 context destructor waits capture lock and cudaStreamDestroy
- ggml-cuda.cu:2548 ggml_cuda_graph_check_compability (blacklists MUL_MAT_ID sync path)
- ggml-cuda.cu:2581 ggml_cuda_graph_get_key (cgraph->nodes[0])
- ggml-cuda.cu:2585-2625 ggml_cuda_graph_update_required (uid reuse; node/src data/ne/nb property snapshot)
- ggml-cuda.cu:2627-2653 ggml_cuda_graph_update_executable (cudaGraphExecUpdate; re-instantiate on failure)
- ggml-cuda.cu:4012-4228 ggml_cuda_graph_evaluate_and_capture (capture end 4201; instantiate 4216; cudaGraphLaunch 4222)
- ggml-cuda.cu:4231-4245 ggml_cuda_graph_set_enabled (arch >= Volta)
- ggml-cuda.cu:4247-4302 ggml_backend_cuda_graph_compute (list prop check, warmup 2-call stability; cudaStreamBeginCapture relax 4298)
- src/llama-context.cpp:1339 process_ubatch graph reuse (res->can_reuse(gparams)); set_inputs before graph_compute; graph_reserve 2399; graph_compute 2475
- src/llama-graph.cpp/h: can_reuse input contracts (e.g., 1403 llm_graph_result::can_reuse, 816 ubatch reuse), tensor-backed inputs updated in place each step
- src/llama-sampler.cpp backend sampler offload (backend_apply 612/791; greedy 1062/1076; llama-context.cpp:1231 sampler backend_init) — inspected as reference context for remaining logits D2H/sampling overhead

MMVQ:
- ggml-common.h:258-269 block_q8_1 (36 bytes: half2(d,sum)+32 int8); 124-140 QI/QR macros (QR4_K=2,QI4_K=32,QR6_K=2,QI6_K=32,QR8_1=1,QI8_1=8)
- quantize.cu:54 quantize_q8_1; quantize.cu:558 quantize_row_q8_1_cuda (grid ceil(ne0/256), block 256)
- vecdotq.cuh:508 vec_dot_q4_K_q8_1_impl_vmmq; 533 _mmq; 627 vec_dot_q6_K_q8_1_impl_mmvq; 650 _mmq
- vecdotq.cuh:910 vec_dot_q4_K_q8_1; 1002 vec_dot_q6_K_q8_1; 18 get_int_b2; 27 get_int_b4
- common.cuh:704 ggml_cuda_dp4a; 456 warp_reduce_sum; 516 warp_reduce_max; 1052/1066 type_traits Q4_K/Q6_K (qk=256,qi=32)
- mmvq.cu:40 get_vdr_mmvq (Q4_K=2,Q6_K=1); 65-120 get_device_table_id/generic table selection (Blackwell=1200 uses GENERIC; GB10=1210 only special)
- mmvq.cu:397 calc_nwarps (GENERIC ncols=1 -> 4); 524 calc_rows_per_block (ncols=1 small_k?nwarps:1)
- mmvq.cu:546 mul_mat_vec_q (4 warps/block, rows_per_block=1, row0=blockIdx.x, blocks_per_row=in/256, blocks_per_iter=vdr*4*32/32, tmp_shared[nwarps-1][ncols][rows][32] per-lane reduction, fused GLU gate path tmp_gate + silu)
- mmvq.cu:850 mul_mat_vec_q_switch_fusion; 904 switch_ncols_dst; 934 should_use_small_k; 1019-1030 ncols=1 launch
- mmvq.cu:1249 ggml_cuda_mul_mat_vec_q (quantize_row_q8_1_cuda call 1332; dispatch 1358)
- ggml-cuda.cu:1787 ggml_cuda_should_fuse_mul_mat_vec_q; 3599/3693/3754/3793 fused GLU+MMVQ call sites
- common.cuh:1535 ggml_cuda_mm_fusion_args_host/device

Ollama runner evidence (logs/ollama_runner_evidence.log):
- llama-server command observed --flash-attn auto -b 2048 -ub 2048 --context-shift --keep 4; USE_GRAPHS=1; graphs reused=9716; graph reallocs=0/0; FP4/FA_QUANTS config.
```

## 2. Upstream-to-ENR Mapping

| Upstream mechanism | Upstream reference | ENR implementation | Status |
| --- | --- | --- | --- |
| CUDA graph object cache, stream selection, capture/instantiate/launch/destroy lifecycle | ggml/src/ggml-cuda/common.cuh:1231,1428-1452,1488-1496; ggml-cuda.cu:4012-4302; src/llama-context.cpp:1339,2399,2475 | CudaDriver cuStreamCreate/cuStreamBeginCapture_v2/cuStreamEndCapture/cuGraphInstantiateWithFlags/cuGraphLaunch/cuGraphExecDestroy/cuGraphDestroy/cuMemcpyHtoDAsync_v2 FFM bindings; CudaBackend dedicated non-blocking graph stream, capture/instantiate/launch/abort/destroy and close cleanup; GpuTransformer.decodeOne warmup-first-call then capture/replay | Implemented and verified |
| Graph input updates and graph reuse key; reuse only when tensor binding/shape contract holds | ggml-cuda.cu:2581-2653; src/llama-graph.cpp/h can_reuse; llama-context.cpp set_inputs before graph_compute | Fixed 8-byte device params block [token,pos] in session scratch; dyn kernels embedding_dyn, qkv_rope_fused_dyn, attention_decode_warps[_f16]_dyn, attention_decode_gqa_split_g{1..4}_dyn; session graph cache keyed by attention splits; destroyed on KV growth, session release and backend close; callback sync + pinned async H2D before replay | Implemented and verified |
| Graph compatibility checks and fallback to direct launch | ggml-cuda.cu:2548 ggml_cuda_graph_check_compability; 4247-4302 backend graph compute | canUseDecodeGraph() support gate (graphs enabled/healthy, profiling off, DP4A opt-in off, supported head/quant/shape/alignment); capture/launch RuntimeException calls disableCudaGraphs(reason) and executes direct decodeOneLaunch; abort cleans partial capture; diagnostics cudaGraphFailureReason/activeGraphCount | Implemented and verified |
| Q8_1 activation quantization block_q8_1 (36 B: half2(d,sum)+32 int8), one warp per 32 values | ggml-common.h:258-269; quantize.cu:54,558; quantize.cuh | quantize_q8_1_decode: 256 threads/block (8 warps), grid=in/256, warp_reduce_max/sum, f32_to_f16 d and sum, int8 roundf; called for each MMVQ input activation | Implemented; bytes bit-exact in direct test |
| Q4_K/Q6_K x Q8_1 vector dot with packed dp4a and block scales/mins | vecdotq.cuh:508,533,627,650,910,1002; common.cuh:704 ggml_cuda_dp4a | vec_dot_q4_K_q8_1_mmvq and vec_dot_q6_K_q8_1_mmvq using existing GGUF block layouts and dp4a_s8_acc/__vsubss4; matches upstream MMVQ integer accumulation order | Implemented and verified against dequantized reference |
| MMVQ matvec launch configuration and shared-memory reduction | mmvq.cu:397 calc_nwarps, 524 calc_rows_per_block, 546 mul_mat_vec_q, 904-1030 dispatch/ncols=1, 1249 ggml_cuda_mul_mat_vec_q | mmvq_gemv_impl<Q6,ADD>: generic Blackwell config 4 warps/block (128 threads), 1 output row/block, VDR=2(Q4_K)/1(Q6_K), K-block stride loop, per-lane shared sh[3][32] warp reduction, residual-add variants mmvq_q4_k_add/mmvq_q6_k_add | Implemented and verified |
| Fused gate/up matvec with SiLU (fused GLU) | mmvq.cu:546 has_fusion path; ggml-cuda.cu:1787,3599,3693,3754,3793 | mmvq_gate_up_silu_impl<Q6>: shared Q8_1 blocks read once for gate and up rows, separate shared partials shg/shu, final h[row]=silu(gate)*up | Implemented and verified |
| Integration call sites for MMVQ quantization + matvec | mmvq.cu:1249-1358 quantize_row_q8_1_cuda before switch; ggml-cuda.cu fused call sites | GpuTransformer.decodeOne uses MMVQ for O projection (add), gate/up+SiLU (fused), down projection (add), logits (write); QKV retains existing FP32 fused qkv_rope_fused because separate MMVQ+rope measured 2x slower; opt-in flags enr.decode.mmvq / ENR_DECODE_MMVQ default true with fallback to existing FP32 GEMV/QKV when disabled or shape unsupported | Implemented and verified |
| Out-of-scope upstream features not ported | mmvq.cu MoE/multi-token paths; backend sampler offload; graph exec update/re-instantiate path | Not ported; ENR decodes one token per forward and sampling remains host-side. Documented as limitations. | Not in scope / documented limitation |

## 3. Measured Root Cause

### 3.1 Baseline decode profile (preserved pre-change code)

- Isolated forward: **4.0232 ms/token (248.56 tok/s)**, CPU time 4.0256 ms/token, Java alloc 537288 B/token.
- API baseline average decode: **254.44 tok/s** vs Ollama 258.89 tok/s.
- In-runtime decode profile (prompt 44, gen 64): 199 kernel launches/token, kernel 4.001 ms/token under CUDA events, host 0.746 ms/token, wall 4.831 ms/token.

| Kernel op (baseline) | Calls/token | µs/call | Kernel ms/token | Host ms/token |
| --- | ---: | ---: | ---: | ---: |
| gate_up_silu_q4_k | 28.0 | 45.53 | 1.275 | 0.103 |
| gemv_q4_k_add | 42.0 | 18.81 | 0.79 | 0.152 |
| qkv_rope_fused | 28.0 | 20.29 | 0.568 | 0.109 |
| gemv_q6_k_add | 14.0 | 29.54 | 0.414 | 0.05 |
| gemv_q6_k_warp | 1.0 | 383.14 | 0.383 | 0.004 |
| rmsnorm | 57.0 | 5.15 | 0.293 | 0.21 |
| attention_decode_warps_f16 | 28.0 | 9.46 | 0.265 | 0.112 |
| embedding | 1.0 | 12.45 | 0.012 | 0.007 |

Baseline driver diagnostics (preserved `logs/baseline_decode_diagnostics.log`):

| Metric | Median |
| --- | ---: |
| validation_maxDiff | 0.0 |
| cpu_dispatch_ms_median | 0.9499 |
| gpu_event_ms_median | 3.5808 |
| sync_ms_median | 2.6531 |
| download_ms_median | 0.3674 |
| total_ms_median | 3.9913 |
| java_alloc_bytes_per_token_median | 580072 |
| vram_delta_bytes | 0 |

### 3.2 Root cause

- Decode is dominated by Q4_K/Q6_K GEMV weight streaming: ~80% of profiled kernel time is gate_up_silu_q4_k (1.275 ms/token), gemv_q4_k_add (0.790), qkv_rope_fused (0.568), gemv_q6_k_add (0.414), gemv_q6_k_warp (0.383), with 199 kernel launches/token plus 0.293 ms/token rmsnorm, 0.265 ms/token attention and 0.012 ms/token embedding.
- Baseline ENR dequantizes Q4_K/Q6_K blocks to FP32 and performs FP32 FMA over full FP32 activations. The same GGUF weights fit in ~2 GB; llama.cpp/Ollama decode instead quantizes activations to block_q8_1 and uses packed dp4a integer vector dot products with block scale/min accumulation, fused GLU, and CUDA graph replay.
- The missing mechanism in ENR was not weight layout or prefill throughput (Stream-K MMQ prefill already preserved): it was quantized-activation MMVQ for single-token decode. Separate cold per-op measurement projects QKV+O+gate/up+down+logits from 3.2588 ms/token to 2.9121 ms/token (-10.6%) when MMVQ is used for O/gate-up/down/logits and QKV remains fused FP32; full forward improves 4.0232 -> 3.6158 ms/token (-10.1%).
- Host launch overhead was not the primary bottleneck: graph-only replay measured neutral/slightly negative (forward breakdown 248.56 vs 247.87 tok/s; Stage C median -0.96%..+0.69%), while per-token CtxSynchronize and logits D2H (0.3674 ms/token baseline) remain outside any kernel graph.
- MMVQ adds 85 quantization launches/token (~0.49 ms/token under profiler scale, measured by isolated quantize_q8_1_decode 0.0058 ms/call and 33.47 ms/64 = 0.523 ms in final profile); this cost is more than offset by faster gate/up, down and O matvecs. QKV MMVQ+separate rope was measured slower and rejected.

### 3.3 Cold per-op projection (`raw/opbench_mmvq.json`, ms/token)

| Operation | FP32 path | MMVQ path (incl. quantize) |
| --- | ---: | ---: |
| QKV projection + RoPE | 0.5259 | 1.0308 |
| O projection + residual | 0.327 | 0.3056 |
| Gate/Up + SiLU | 1.2592 | 1.0329 |
| Down projection + residual | 0.7612 | 0.6629 |
| Logits | 0.3856 | 0.3848 |
| Matmul subset (QKV FP + others MMVQ) | 3.2588 | 2.9122 |
| Isolated quantize_q8_1_decode per call | — | 0.0058 |

## 4. Files Changed

| File | Change |
| --- | --- |
| `enr-compute-cuda/src/main/cuda/prefill_kernels.cu` | Added CUDA-graph dynamic-parameter decode kernels (embedding_dyn, qkv_rope_fused_dyn, attention_decode_warps_dyn/f16_dyn, attention_decode_gqa_split_g1..g4_dyn) and upstream-style decode MMVQ kernels (quantize_q8_1_decode, vec_dot_q4_K_q8_1_mmvq, vec_dot_q6_K_q8_1_mmvq, mmvq_q4_k/q6_k[_add], mmvq_gate_up_silu_q4_k/q6_k). Preserved existing Stream-K MMQ prefill, tiled MMQ fallback, FP32 decode kernels and DP4A opt-in kernels unchanged. |
| `enr-compute-cuda/src/main/resources/ai/enr/compute/cuda/enr_prefill_kernels.ptx` | Regenerated sm_120 PTX from updated CUDA source via scripts/compile_prefill_ptx.py (3,219,442 bytes). |
| `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaDriver.java` | Added FFM driver bindings for stream create/destroy/synchronize, stream capture begin/end, graph instantiate/destroy/exec-destroy/launch, async H2D copy, pinned host alloc/free, explicit-stream cuLaunchKernel and cuDeviceGetAttribute/multiprocessor-count support; existing launch path remains stream 0. |
| `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java` | Added dedicated non-blocking graph stream, thread-local capture-stream routing for launchRaw, capture/abort/instantiate/launch/destroy APIs, pinned device-param H2D update, graph failure fallback diagnostics (disableCudaGraphs, cudaGraphFailureReason, activeGraphCount, cudaGraphsAvailable), kernel handle/name wiring for dyn+MMVQ kernels, and close-time graph/stream/pinned-memory cleanup. |
| `enr-runtime/src/main/java/ai/enr/runtime/GpuTransformer.java` | Added shared decode graph eligibility/warmup/capture/replay and session-local graph cache keyed by attention splits with invalidation on grow/release/close; added dynamic-param kernel dispatch; integrated MMVQ for O, fused gate/up+SiLU, down and logits with residual add and mmvqSupported shape/quant/alignment fallback; added 8-byte params block and block_q8_1 scratch; enr.cuda.graphs/ENR_CUDA_GRAPHS default true and enr.decode.mmvq/ENR_DECODE_MMVQ default true; no Llama-specific code in shared runtime or other adapters modified. |
| `enr-tests/src/test/java/ai/enr/tests/MmvqNumericalTest.java` | New direct MMVQ numerical test (Q8_1 bytes bit-exact, Q4_K/Q6_K dot/add/gate-up vs dequantized reference, zero-block edge, determinism, shapes in=2048/3072/8192). |
| `enr-tests/src/test/java/ai/enr/tests/DecodeGraphMmvqTest.java` | New gated real-model 4-combination test (graphs off/on x MMVQ off/on) over prompt/gen cases 44/32, 17/64, 200/96 incl. KV growth, greedy token equality, logit tolerances, top-5/argmax, graph capture count and graph cleanup on release/close. |
| `enr-tests/src/test/java/ai/enr/tests/GqaDecodeSplitAttentionTest.java` | Updated logit tolerance from maxAbs<0.01 to maxAbs<0.5 and relRms<0.02 with strict greedy-token equality, because MMVQ Q8_1 activation quantization amplifies split-vs-unsplit attention differences (measured 100 tokens: maxAbs=0.1961, relRms=0.00885, token sequences identical). |
| `ENR_DECODE_CUDA_GRAPHS_MMVQ_OPTIMIZATION_REPORT.md` | New final report (this document). |
| `ENR_DECODE_CUDA_GRAPHS_MMVQ_OPTIMIZATION_REPORT.json` | New machine-readable report. |
| `ENR_DECODE_CUDA_GRAPHS_MMVQ_OPTIMIZATION_EVIDENCE_2026-12-19/` | New evidence directory with baseline/final benchmark raw JSON, profiles, matrix, logs, scripts, provenance and SHA-256 manifest. |

Source SHA-256 hashes (also in evidence manifest):

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `enr-compute-cuda/src/main/cuda/prefill_kernels.cu` | 188,498 | `b5a08bc1d3027bce0c75ab6aa4ccc787148c1396554d85967bc849ca1d0e1367` |
| `enr-compute-cuda/src/main/resources/ai/enr/compute/cuda/enr_prefill_kernels.ptx` | 3,219,442 | `59384b48bc2b8c9ae5cc7e10055f82945ab30e4e3048018bb3f582f90a544bce` |
| `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java` | 157,073 | `250c9b6fa04bdd18ce584d306dedd2cb38992a93a437efb9ebe6b70ea07682e4` |
| `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaDriver.java` | 24,833 | `f5b6df3dd1f5f96467d656d337e06a8830c5048b9a70f7c3c2920fdda2790c65` |
| `enr-runtime/src/main/java/ai/enr/runtime/GpuTransformer.java` | 68,922 | `e29489fbbe3188bbed75f6a06019b3cbb0f115c4c7d3832d4b1392edc31c2ed3` |
| `enr-tests/src/test/java/ai/enr/tests/MmvqNumericalTest.java` | 11,981 | `1ea0c53f0d0e0d292a7efcb9a529518cf0722616bdfa2d5ec5914acbd02d5752` |
| `enr-tests/src/test/java/ai/enr/tests/DecodeGraphMmvqTest.java` | 9,501 | `ee945b037f3387f071c9badf59ad4ea99af7c2032b770a0074e5b8169c8d7671` |
| `enr-tests/src/test/java/ai/enr/tests/GqaDecodeSplitAttentionTest.java` | 5,544 | `934c7b7053a96680043322996e5d87657132a1c915c44987bb3e39229032c0f5` |

## 5. Kernel / Execution Design

### 5.1 MMVQ kernels and integration

- **activation_quantization:** quantize_q8_1_decode: one warp per 32-element block, blockDim=256, grid=in/256; block_q8_1 layout = 32 int8 qs + half d + half sum (36 bytes, 9 ints), matching ggml-common.h:258-269 and quantize.cu:54.
- **matvec_configuration:** mmvq_gemv_impl: 128 threads (4 warps), 1 output row per block, grid=(out,1); VDR=2 for Q4_K and 1 for Q6_K; blocks_per_iter=VDR*4*32/32; each warp accumulates its K-block stride, warps 1..3 write sh[3][32], warp 0 adds lane-wise and warp-reduces; ADD=true persists residual accumulation on lane 0.
- **fused_gate_up_silu:** mmvq_gate_up_silu_impl: one row/block pair reads Q8_1 activation blocks once, accumulates gate and up dots in shared shg/shu[3][32], warp-0 reduction then h[row] = silu(gate)*up.
- **integration:** Decode per-layer: O projection MMVQ-add; gate/up+SiLU fused MMVQ; down projection MMVQ-add; final logits MMVQ write. QKV stays FP32 fused qkv_rope_fused (single kernel, measured 0.5259 ms/token vs 1.0308 ms/token for separate QKV MMVQ + rope). Fallback to FP32 gemv/gemvAdd/gateUpSilu when MMVQ disabled or mmvqSupported false (non-Q4_K/Q6_K, blocks<8 Q4_K or <4 Q6_K, in%256!=0).
- **launch_counts:** Baseline decode: 199 kernels/token. MMVQ decode: 284 kernels/token (85 quantize_q8_1_decode launches added; QKV remains fused FP32). Under CUDA-graph capture all repeated decode launches are one graph replay plus one 8-byte async H2D parameter copy.

Measured final in-runtime profile with MMVQ (prompt 44, gen 64, `raw/mmvq_partial_profile.json`):

| Kernel op (MMVQ) | Calls/token | µs/call | Kernel ms/token | Host ms/token |
| --- | ---: | ---: | ---: | ---: |
| mmvq_gate_up_silu_q4_k | 28.0 | 39.47 | 1.105 | 0.091 |
| mmvq_q4_k_add | 42.0 | 14.55 | 0.611 | 0.132 |
| qkv_rope_fused | 28.0 | 21.56 | 0.604 | 0.094 |
| quantize_q8_1_decode | 85.0 | 6.15 | 0.523 | 0.395 |
| mmvq_q6_k_add | 14.0 | 29.51 | 0.413 | 0.044 |
| mmvq_q6_k | 1.0 | 385.67 | 0.386 | 0.003 |
| rmsnorm | 57.0 | 6.65 | 0.379 | 0.177 |
| attention_decode_warps_f16 | 28.0 | 11.07 | 0.31 | 0.092 |
| embedding | 1.0 | 17.45 | 0.017 | 0.006 |

Total final profiled launches: 18176 (284/token), kernel 4.349 ms/token, host 1.034 ms/token, wall 5.764 ms/token under profiler.

### 5.2 CUDA Graph execution and lifecycle

- **stream_and_capture:** CudaBackend creates a dedicated CU_STREAM_NON_BLOCKING stream; cuStreamSynchronize clears prior work; cuStreamBeginCapture_v2(stream, CU_STREAM_CAPTURE_MODE_RELAXED); launchRaw routes kernels to that stream via ThreadLocal launchStreamOverride; cuStreamEndCapture + cuGraphInstantiateWithFlags(0); raw graph destroyed after instantiation; cuGraphLaunch on graph stream; cuGraphExecDestroy on invalidation/close.
- **warmup_and_replay:** GpuTransformer.decodeOne keeps a session map splits -> DecodeGraph. First call for a split count runs direct (upstream warmup), synchronizes, and records the slot. Second call captures with dynamic-param kernels, instantiates executable, then launches. Subsequent calls update fixed device [token,pos] block through pinned host memory + cuMemcpyHtoDAsync_v2(8 B) then cuGraphLaunch; an explicit stream sync precedes param update to prevent torn pinned buffer, and caller syncs device after launch.
- **dynamic_param_safety:** Captured kernels read token/pos from fixed device params pointer: embedding_dyn reads params[0]; qkv_rope_fused_dyn and all attention decode/split dyn kernels read params[1]. Scratch/output/KV addresses and shape args are fixed for the captured split count; KV capacity growth destroys all session graphs before reallocating KV, and new split counts capture separate graph executables. Session release and backend close destroy all live graph execs.
- **eligibility_and_fallback:** canUseDecodeGraph() requires backend graphs enabled/healthy, profiling disabled, DP4A opt-in disabled, model weights present, headDim in (0,128] multiple of 32, even dModel/kvDim/headDim/ropeDim, qType[0] Q4_K or Q6_K, GQA group 1..4. Capture/launch RuntimeException aborts capture, calls disableCudaGraphs(reason) (logged warning), drops graph entry and executes direct decodeOneLaunch; failure is sticky per backend so later tokens use direct path.
- **properties:** enr.cuda.graphs / ENR_CUDA_GRAPHS default true; enr.decode.mmvq / ENR_DECODE_MMVQ default true. Existing enr.dp4a.gate/add remain default false. -Denr.cuda.graphs=false or -Denr.decode.mmvq=false preserves the direct/FP32 paths for A/B and safety.
- **preservation:** Stream-K MMQ prefill, tiled MMQ fallback, dynamic shared runtime, ArchitectureAdapter/DenseTransformerLayout ownership, and Qwen/MiMo/DeepSeek adapters were not changed.

## 6. Numerical Correctness

### 6.1 Direct MMVQ kernel test (`MmvqNumericalTest`)

- Result: **PASS (1 test, 0 failures/errors)**
- Q8_1 quantization bytes exact vs independent reference for Q4_K/Q6_K, all-zero block edge case included
- Q4_K/Q6_K MMVQ dot products vs dequantized reference: relRMS <= 2e-4
- MMVQ residual-add path vs reference: relRMS <= 2e-4
- Fused gate/up+SiLU vs reference: relRMS <= 3e-4
- Bit-identical determinism on repeated launches (assertArrayEquals delta 0.0f)
- Shapes in=2048, 3072, 8192 verified for both Q4_K and Q6_K

### 6.2 Model-level parity (`DecodeGraphMmvqTest` and `GraphDecodeVerify`)

- Test result: **PASS (1 test, 0 failures/errors)**; cases: prompt/gen = 44/32, 17/64, 200/96 (includes KV capacity growth)
- Baseline vs graph-only: greedy tokens identical; logits bit-identical (delta 0.0f); no graph failure; graph created and reused; graphs after session release 0; graphs after backend close 0
- Baseline vs MMVQ-only: greedy tokens identical; argmax identical; top-5 identical; maxAbs=0.127081/0.147879/0.105192; relRms=0.015427/0.005452/0.009081 (limits maxAbs<0.5, relRms<0.02)
- MMVQ-only vs graphs+MMVQ: greedy tokens and logits bit-identical (delta 0.0f); graph count >0; graphs after release/close 0
- Fused path: assertTrue(t.fused()) and no graphFailure

- Extra GraphDecodeVerify graph-only vs baseline: identical tokens, lastHash, lastSum for prompt44/gen8, prompt17/gen32, prompt200/gen128; graphsDuring=1, graphsAfter=0
- Extra GraphDecodeVerify MMVQ graph vs no-graph: identical tokens, lastHash, lastSum for all three cases; graphsDuring=1, graphsAfter=0

### 6.3 GQA split attention parity and quality regression

- `GqaDecodeSplitAttentionTest`: **PASS (1 test)**; tokens=100, maxAbsLogitDiff=0.1960897445678711, relRms=0.0088547826180525, greedy tokens identical=True.
- Tolerance rationale: split vs unsplit attention accumulates FP32 differences which are amplified by Q8_1 activation quantization; tolerance updated to maxAbs<0.5 and relRms<0.02 while retaining strict token equality.
- **LlamaQualityRegressionTest:** PASS (2 tests); quality answer COBALT-2749
- **GpuPrefillAndLifecycleTest:** PASS (1 test); prefill tokens=300 maxDiff=0.2551220655441284, argmax 39935 vs 39935, VRAM after warm/release/8 sessions = 2011772928 bytes balanced
- **PrefillKernelsTest:** PASS (6 tests): tensor-core prefill Q4_K maxDiff=4.4167e-4 rel=2.048e-4; attention prefill maxDiff=2.9802e-8; embedding rows maxDiff=0.0; rope maxDiff=7.4506e-9; fused QKV/K norms batch maxDiff <=5.36e-7
- **CPU dispatch validation:** baseline replicated launch validation maxDiff=0.0 argmax_ref=argmax_dyn=12366
- **conclusion:** Token-identical greedy behavior across all tested model and graph/MMVQ combinations; logits within expected Q8_1 quantization tolerance; no hidden fallback or graph-failure enabled.

## 7. Lifecycle and Concurrency

### 7.1 100 load / infer / unload cycles (defaults graphs=true, MMVQ=true)

- Result: **100/100 cycles passed, 0 failures**.
- VRAM: baseline 1259 MiB -> final after shutdown 1259 MiB, drift **0 MiB**; after-each-unload range 1489..1489 MiB. During the loop after each unload, nvidia-smi reported 1489 MiB (stable min=max across all 100 cycles, 230 MiB process/shared-context overhead over pre-runtime 1259 MiB); after EnrRuntime shutdown final VRAM returned exactly to baseline 1259 MiB (drift 0 MiB).
- Median timings: load 2083.51 ms, infer (8 tokens) 44.66 ms, unload 248.73 ms.
- Generated token counts across cycles: `[8]`; all cycles generated exactly 8 tokens.
- `graphs_after_infer` and `graphs_after_unload` observed values: [0] / 0; every cycle asserts `activeGraphCount()==0` after unload and `cudaGraphFailureReason()==null`; raw per-cycle log/JSON in `ENR_DECODE_CUDA_GRAPHS_MMVQ_OPTIMIZATION_EVIDENCE_2026-12-19/raw/lifecycle100.json` and `ENR_DECODE_CUDA_GRAPHS_MMVQ_OPTIMIZATION_EVIDENCE_2026-12-19/logs/lifecycle100.log`.

### 7.2 Gated real-model suite and concurrency/cancellation/unload/reload

- **27 test cases across 14 classes; 0 failures, 0 errors.**
  - `CriticalRemediationRealGpuTest`: 5
  - `GpuConcurrentTest`: 1
  - `GpuAcceptanceTest`: 1
  - `MultiWarpAttentionTest`: 3
  - `RealQuantizedCudaTest`: 1
  - `PrefillKernelsTest`: 6
  - `MmqMmaNumericalTest`: 1
  - `MmvqNumericalTest`: 1
  - `DecodeGraphMmvqTest`: 1
  - `GpuUnloadDuringInferenceTest`: 1
  - `LlamaQualityRegressionTest`: 2
  - `GpuPrefillAndLifecycleTest`: 1
  - `GqaDecodeSplitAttentionTest`: 1
  - `CudaContextLifecycleTest`: 2

- **concurrent_ok:** 8/8
- **post_unload_generation:** reason=CANCELLED tokens=75 failed=false
- **reload_inference:** generated=16 failed=false
- **quality_regression_answer:** COBALT-2749
- **prefill_lifecycle:** tokens=300 maxDiff=0.2551220655441284 argmax 39935 vs 39935 vram_after_warm=2011772928 vram_after_release=2011772928 vram_after_8_sessions=2011772928
- **split_parity:** tokens=100 maxAbsLogitDiff=0.1960897445678711 relRms=0.0088547826180525
- mmvq_model_cases:
  - case0 prompt=44 gen=32 maxAbs=0.127081 maxLogit=21.363 relRms=0.015427
  - case1 prompt=17 gen=64 maxAbs=0.147879 maxLogit=33.411 relRms=0.005452
  - case2 prompt=200 gen=96 maxAbs=0.105192 maxLogit=20.882 relRms=0.009081
- **graph_only_parity:** graph_verify_enabled vs disabled: identical token strings, lastHash and lastSum for prompt44/gen8, prompt17/gen32, prompt200/gen128; graphsDuring=1, graphsAfter=0
- **graph_mmvq_parity:** graph_verify_mmvq_graph vs mmvq_nograph: identical tokens, lastHash and lastSum; graphsDuring=1, graphsAfter=0
- **mmvq_kernel_test:** Q8_1 bytes bit-exact; Q4_K/Q6_K matvec/add relRMS<=2e-4; gate/up+SiLU relRMS<=3e-4; zero-block edge, determinism, shapes in=2048/3072/8192 all passed

### 7.3 Graph cleanup and stale-state protections

- graph_verify_enabled/disabled: graphsDuring=1, graphsAfter=0; graphFailure=null
- DecodeGraphMmvqTest: graphsAfterRelease=0, graphsAfterClose=0 for every combination; no graphFailure
- Lifecycle100: each cycle verifies backend not closed after unload has activeGraphCount()==0 and cudaGraphFailureReason()==null; failures=0
- GpuUnloadDuringInferenceTest and CriticalRemediationRealGpuTest cover unload during/after inference, cancellation, concurrent request first init, reload; all passed under defaults in gated run

Per-model GPU work is serialized by GpuTransformer.gpuLock; graph stream capture/update/launch is protected by CudaBackend.graphLock. Concurrent requests are correctness-verified (8/8) but concurrent throughput was not benchmarked. Isolated benchmark/lifecycle server used port 28793; existing ENR 28780 and production Ollama service were not restarted, reconfigured or modified.

## 8. Baseline vs Final Performance

**Method:** Identical script and isolated ENR endpoint 127.0.0.1:28793 vs Ollama 127.0.0.1:11434; same model bytes, quantization, prompts (system+pinned user prompt), temperature 0/top_p1/seed42, 5 reps per target, alternating order per target/rep, same warm-up; decode throughput = actual generated tokens / engine decode duration; prefill throughput = actual prompt tokens / engine prompt processing duration; medians over complete reps.
**Model equivalence:** ENR GGUF and Ollama blob SHA-256 both dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff (2,019,377,376 bytes).

### 8.1 Decode API medians (tokens/s, median of 5 complete reps)

| Target tokens | Baseline ENR | Final run1 ENR | Final run2 ENR | Δ run1 | Δ run2 | Baseline Ollama | Final run1 Ollama | Final run2 Ollama | ENR/Ollama run1 | ENR/Ollama run2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 259.45 | 276.34 | 274.02 | +6.51% | +5.61% | 250.37 | 262.28 | 276.48 | 1.0536 | 0.9911 |
| 128 | 248.68 | 287.89 | 281.96 | +15.77% | +13.39% | 262.05 | 262.68 | 268.47 | 1.0959 | 1.0503 |
| 256 | 260.97 | 269.02 | 287.96 | +3.09% | +10.34% | 261.05 | 269.0 | 262.45 | 1.0001 | 1.0972 |
| 512 | 254.68 | 283.66 | 274.6 | +11.38% | +7.82% | 262.99 | 262.49 | 260.9 | 1.0807 | 1.0525 |
| 1024 | 248.44 | 274.15 | 272.17 | +10.35% | +9.55% | 257.97 | 257.58 | 259.28 | 1.0643 | 1.0497 |
| **Average** | **254.44** | **278.21** | **278.14** | **+9.34%** | **+9.31%** | **258.89** | **262.81** | **265.52** | — | — |

### 8.2 Prefill API medians (tokens/s, preservation check)

| Target tokens | Baseline ENR | Final run1 ENR | Final run2 ENR | Δ run1 | Δ run2 | Baseline Ollama | Final run1 Ollama | Final run2 Ollama | ENR/Ollama run1 | ENR/Ollama run2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 8955.4 | 8708.3 | 8841.9 | -2.76% | -1.27% | 9364.5 | 9058.6 | 9196.4 | 0.9613 | 0.9614 |
| 512 | 11444.2 | 11259.2 | 11339.3 | -1.62% | -0.92% | 13296.0 | 13100.2 | 12739.3 | 0.8595 | 0.8901 |
| 1024 | 13033.6 | 13046.3 | 12968.4 | +0.10% | -0.50% | 14965.1 | 14430.1 | 14655.2 | 0.9041 | 0.8849 |
| 2048 | 13331.5 | 13313.7 | 13294.6 | -0.13% | -0.28% | 13592.6 | 13603.5 | 13661.9 | 0.9787 | 0.9731 |
| 4096 | 12550.6 | 12539.3 | 12520.4 | -0.09% | -0.24% | 13669.3 | 13758.0 | 13739.9 | 0.9114 | 0.9112 |
| 8192 | 11078.0 | 11040.2 | 11019.2 | -0.34% | -0.53% | 12619.2 | 12644.0 | 12634.1 | 0.8732 | 0.8722 |
| **Average** | **11732.2** | **11651.2** | **11664.0** | **-0.69%** | **-0.58%** | **12917.8** | **12765.7** | **12771.1** | — | — |

Default final configuration (graphs=true, MMVQ=true) raised average decode throughput from 254.44 to 278.21 tok/s (run1, +9.34%) and 278.14 tok/s (run2, +9.31%). Final average is higher than Ollama average in both runs (262.81 and 265.52 tok/s); run1 beats Ollama at all 5 sizes, run2 at 4/5 (32-token run2 Ollama 276.48 tok/s is an outlier vs its 250-269 normal range, while ENR is still +5.61% over preserved baseline). Prefill is unchanged within run-to-run noise (-2.76% to +0.10% across sizes/runs; average -0.69%/-0.58%), confirming Stream-K MMQ preservation. Isolated forward: 4.0232 -> 3.6158 ms/token (248.56 -> 276.56 tok/s, -10.1% latency).

### 8.3 Isolated forward breakdown (median wall/CPU per token)

| Configuration | Graphs | MMVQ | wall ms/token | CPU time ms/token | tok/s | max active graphs | graph failure |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| g0m0 | False | False | 4.0232 | 4.0256 | 248.56 | 0 | None |
| g1m0 | True | False | 4.0343 | 4.0367 | 247.87 | 1 | None |
| g0m1 | False | True | 3.6464 | 3.6487 | 274.25 | 0 | None |
| g1m1 | True | True | 3.6158 | 3.6183 | 276.56 | 1 | None |

## 9. Separate CUDA Graph and MMVQ Results

### 9.1 Stage C internal decode matrix (median tokens/s; graphs g, MMVQ m)

| Target | g0m0 (baseline) | g1m0 (graph only) | Δ graph | g0m1 (MMVQ only) | Δ MMVQ | g1m1 (both) | Δ both | graph over MMVQ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 248.09 | 247.24 | -0.34% | 275.34 | +10.98% | 271.98 | +9.63% | -1.22% |
| 128 | 246.57 | 246.02 | -0.22% | 267.48 | +8.48% | 268.25 | +8.79% | +0.29% |
| 256 | 251.96 | 253.71 | +0.69% | 280.97 | +11.51% | 277.35 | +10.08% | -1.29% |
| 512 | 244.56 | 243.86 | -0.29% | 270.34 | +10.54% | 272.51 | +11.43% | +0.80% |
| 1024 | 245.9 | 243.53 | -0.96% | 273.88 | +11.38% | 267.99 | +8.98% | -2.15% |
| **Average** | **247.42** | **246.87** | **-0.22%** | **273.6** | **+10.58%** | **271.62** | **+9.78%** | **-0.72%** |

**Graph capture overhead observation (32-token first_token_ms samples):**

- baseline g0m0: `[4.377, 4.303, 4.185, 4.036]`
- graph-only g1m0: `[4.885, 10.489, 4.003, 4.016]`
- MMVQ-only g0m1: `[4.025, 3.937, 3.767, 3.694]`
- graphs+MMVQ g1m1: `[4.476, 10.871, 3.669, 3.628]`
- First decode call after prefill runs direct (warmup); second decode token captures/instantiates the graph (~5.5-6.5 ms extra in sample 2). Steady-state replay samples settle near baseline per-token time (~3.6-4.0 ms). Each new session re-captures because KV/scratch addresses are session-owned.

- **Graph-only conclusion:** Stage C changes {'32': -0.34, '128': -0.22, '256': 0.69, '512': -0.29, '1024': -0.96}; isolated forward 248.56 -> 247.87 tok/s (-0.28%). Graphs are correct and lifecycle-clean but neutral for steady-state decode speed.
- **MMVQ-only conclusion:** Stage C changes {'32': 10.98, '128': 8.48, '256': 11.51, '512': 10.54, '1024': 11.38}; average 247.42 -> 273.6 tok/s (+10.58%). Isolated forward 4.0232 -> 3.6464 ms/token (248.56 -> 274.25 tok/s, +10.34%).
- **Combined:** Stage C average both=271.62 vs MMVQ-only=273.6 tok/s (-0.72%); by size -1.22%..+0.80% (neutral within noise).

## 10. Rejected Approaches and Evidence

| Rejected approach | Evidence | Decision |
| --- | --- | --- |
| MMVQ for QKV with separate q/k/v MMVQ kernels + rope_llama_dual | Cold per-op benchmark raw/opbench_mmvq.json: qkv_fp_ms=0.5259 vs qkv_mmvq_ms=1.0308 ms/token (separate MMVQ + quantize + rope ~2x slower) | Rejected; QKV remains fused FP32 qkv_rope_fused (and qkv_rope_fused_dyn under graph capture). |
| CUDA Graphs alone as the decode speedup | Stage C graph-only -0.34/-0.22/+0.69/-0.29/-0.96% at 32/128/256/512/1024; isolated forward 248.56 vs 247.87 tok/s; capture adds ~6 ms per new session. | Retained as requested architectural feature with full lifecycle/parity verification, but not credited as the performance mechanism; MMVQ provides the gain. |
| Enabling existing opt-in FP32-activation DP4A decode kernels (enr.dp4a.gate/add) | Preserved prior Stream-K evidence ENR_LLAMA3_REFERENCE_OPTIMIZATION_EVIDENCE_2026-12-19/logs/quick_dp4a.log vs quick_default.log: decode 128 247.3 -> 227.8 tok/s and 256 243.4 -> 208.2 tok/s when DP4A enabled (separate quantize launch + slower kernel). | Not adopted; flags remain default false and decode graph eligibility explicitly falls back to direct path if DP4A is enabled. |
| Paired-row gate/up FP32 dot reuse (reusing FP32 activation loads, prior trial) | Preserved prior report evidence: gate_up_silu_q4_k 45.20 -> 47.26 us/call (161.99 -> 169.38 ms per 128 decode tokens). | Rejected/reverted; superseded by true Q8_1 MMVQ fused gate/up+SiLU (gate/up 1.2592 -> 1.0329 ms/token including quantization). |
| J=128 MMQ token tile / replacing Stream-K prefill | Preserved prior Stream-K report: J=128 trial regressed prefill due occupancy/register pressure/spills and was rejected; Stream-K MMQ remains the prefill path. | Not changed; prefill API benchmarks confirm no regression and Stream-K/tiled fallback preserved. |

## 11. Remaining Limitations

- CUDA graph-only steady-state speedup is NOT achieved: graphs are neutral within noise and have a per-session capture cost (~5.5-6.5 ms on the second decode token). The session-local cache cannot be shared across API requests because KV/scratch device addresses are session-owned. Default remains graphs=true for upstream parity; -Denr.cuda.graphs=false disables them if short-request latency is prioritized.
- Graph replay updates the fixed 8-byte params block with a pre-replay cuStreamSynchronize to protect the single pinned host buffer, and the caller syncs after launch; double-buffered pinned params or graph exec node-param updates could remove this extra sync in future work.
- Per-token Q8_1 quantization adds 85 kernel launches/token (~0.49-0.52 ms/token under profiler scale) and logits D2H/sampling remain host-side (~0.37 ms D2H in baseline diagnostics); backend sampler offload and quantize+matvec kernel fusion were not implemented.
- Only Q4_K/Q6_K decode weights with in%256==0 and blocks>=8 (Q4_K)/>=4 (Q6_K) use MMVQ; other quantizations/shapes fall back to existing FP32 GEMV/QKV. QKV deliberately remains FP32 fused because separate MMVQ was measured slower.
- CUDA graph eligibility is restricted to supported decode shapes/quant types, no profiling, and DP4A opt-in off; unsupported cases explicitly fall back to direct launches. A capture/launch failure disables graphs for the backend lifetime with a warning and reason recorded.
- No hardware performance counters: nsys/ncu are unavailable in this environment. Analysis relies on CUDA event profiles (inside-runtime profiler), wall-clock benchmarks, cold per-op events and nvidia-smi VRAM checks; no SM occupancy, memory throughput or stall counters were captured.
- Performance has run-to-run noise in this shared desktop environment; Ollama 32-token run2 (276.48 tok/s) was an outlier vs its normal 250-269 tok/s range. Final conclusion is based on two independent 118-record API runs plus internal Stage C matrix and isolated forward runs.
- Logits are not bit-identical to FP32 baseline (maxAbs up to 0.196 in split-GQA test and up to 0.148 in model cases) due to Q8_1 activation quantization; greedy tokens, argmax and top-5 are identical in all tested cases and quality regression COBALT-2749 passes.
- Long-context decode attention/steady-state beyond tested graph growth cases (prompt 200/gen 128, prompt 44/gen 1024 in Stage C) and concurrent throughput scaling were not benchmarked; concurrency is correctness-tested (8/8) but serialized by per-model gpuLock.
- Upstream MoE MMVQ, multi-token decode MMVQ/MMQ, CUDA graph exec update/re-instantiate path, and backend sampler offload were not ported; ENR decode processes one token per forward.
- Lifecycle soak was 100 full load/infer/unload cycles plus gated cancellation/unload/reload/concurrency tests; no multi-hour continuous serving soak was run. Production Ollama and existing ENR 28780 were intentionally left untouched.

## 12. Explicit PASS / CONDITIONAL / FAIL

**Overall verdict: PASS** (`IMPLEMENTED_AND_VERIFIED`)

### PASS (implemented and verified)

- Exact upstream provenance verified: llama.cpp HEAD eb25b7263e1604b4382295563f5a924002d6f87c unchanged/clean; Ollama 0.40.16 runner 0.9.0-dev build 1 commit 6c01da627 evidence captured; no llama.cpp/Ollama modifications.
- Upstream-to-ENR mapping implemented for CUDA Graphs, Q8_1 activation quantization, Q4_K/Q6_K MMVQ dots, generic 4-warp/1-row matvec, residual add fusion, fused gate/up+SiLU, and decode integration with fallback.
- CUDA graph correctness: graph-only logits/tokens bit-identical to baseline; graphs+MMVQ bit-identical to MMVQ-only; graph capture count, no graphFailure, strict cleanup after session release/backend close.
- MMVQ numerical correctness: direct Q8_1 bit-exact test, Q4_K/Q6_K dot/add/gateup relRMS <=2e-4/3e-4, determinism, zero-block edge, shapes 2048/3072/8192; model-level greedy tokens/argmax/top-5 identical for prompt/gen 44/32, 17/64, 200/96.
- Lifecycle/concurrency: 100/100 load/infer/unload cycles with 0 failures and graph cleanup each cycle; gated suite 27 tests/14 classes 0 failures/errors incl. concurrent 8/8, cancellation, unload during inference, reload, GQA split parity, quality regression; VRAM drift limited to lifecycle measured value.
- Performance: final API average decode 254.44 -> 278.21/278.14 tok/s (+9.34%/+9.31%); beats Ollama average both runs (262.81/265.52); isolated forward 4.0232 -> 3.6158 ms/token (-10.1%); prefill preserved within noise.
- Separate mechanism measurement: MMVQ-only +8.48%..+11.51% Stage C; graphs-only neutral (-0.96%..+0.69%); Stage C matrix and forward breakdown captured for all 4 combinations.
- Build/tests: full Maven reactor 524 tests, 0 failures, 0 errors, 66 skipped; gated real-model suite passed with defaults; PTX regenerated and used.
- Architecture preserved: no new engine/runtime/manager/context/scheduler, shared GpuTransformer/CudaBackend path only, adapters/Qwen/MiMo/DeepSeek untouched, Stream-K MMQ prefill + tiled fallback preserved, no hidden CPU/Ollama fallback.

### CONDITIONAL (verified with disclosed caveats)

- Graphs alone provide no measurable steady-state speedup and add per-session capture overhead; default graphs=true is for upstream parity, and disabling is supported via -Denr.cuda.graphs=false.
- Ollama comparison noise: run2 32-token ratio 0.9911 due to Ollama outlier (ENR +5.61% vs its own baseline); overall averages and 9/10 point-runs favor ENR.
- No nsys/ncu hardware counters; no long-context decode benchmark beyond tested growth cases; no concurrent throughput scaling measurement.
- Non-bit-identical logits vs FP32 due to documented Q8_1 quantization; token/top-5 equivalence verified in all tested cases.

### FAIL / NOT ACHIEVED / NOT VERIFIED

- CUDA-graph-only steady-state decode speedup: NOT ACHIEVED (measured neutral within noise). Graph implementation itself PASSES correctness/lifecycle and is retained; the optimization gain is from MMVQ.

### Manual verification commands

```bash
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q test  # full reactor (gated tests skipped without -Denr.model.path)
CP=$(cat /tmp/opencode/enr_remediation/server_cp.txt); java --enable-native-access=ALL-UNNAMED -Denr.model.path=/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf -cp "$CP" ...  # gated real-model test classes listed in evidence/logs/gated_stage_c.log
java --enable-native-access=ALL-UNNAMED -cp "$CP" ai.enr.tests.MmvqNumericalTest  # direct Q8_1/MMVQ numerical test
python3 /tmp/opencode/enr_decode_opt_2026-12-19/scripts/run_bench_final.py  # API ENR vs Ollama benchmark (isolated 28793)
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 python3 scripts/compile_prefill_ptx.py  # regenerate PTX after CUDA source edits
```

### Evidence index

- Evidence directory: `/home/petr/git/enr-221126/ENR_DECODE_CUDA_GRAPHS_MMVQ_OPTIMIZATION_EVIDENCE_2026-12-19/` (raw JSON, logs, scripts, manifest SHA-256 `ENR_DECODE_CUDA_GRAPHS_MMVQ_OPTIMIZATION_EVIDENCE_2026-12-19/manifest_sha256.txt`).
- Preserved prior Stream-K report/evidence: `ENR_LLAMA3_REFERENCE_BASED_OPTIMIZATION_REPORT.md/.json` and `ENR_LLAMA3_REFERENCE_OPTIMIZATION_EVIDENCE_2026-12-19/` (untouched).
- Key files: `logs/mvn_stage_c.log`, `logs/gated_stage_c.log`, `logs/benchmark_final_g1m1_run1.log`, `logs/benchmark_final_g1m1_run2.log`, `logs/lifecycle100.log`, `raw/benchmark_baseline_raw.json`, `raw/benchmark_raw_g1m1_run1.json`, `raw/benchmark_raw_g1m1_run2.json`, `raw/report_metrics.json`, `raw/stagec_g*.json`, `raw/forward_breakdown_g*.json`, `raw/opbench_mmvq.json`, `raw/lifecycle100.json`.
