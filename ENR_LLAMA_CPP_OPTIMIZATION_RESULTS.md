# ENR — llama.cpp Upstream Reuse Optimization Results

**Generated:** 2026-12-19T18:29:19+01:00  
**Verdict:** **PASS** (`IMPLEMENTED_AND_VERIFIED`)  
**ENR:** `/home/petr/git/enr-221126` HEAD `c7904bc0e4c18c5a515b6eef7a373021c34173c4` (pre-existing dirty tree preserved; no Git mutations)  
**Upstream:** llama.cpp HEAD `eb25b7263e1604b4382295563f5a924002d6f87c`; Ollama 0.40.16 runner `llama-server 0.9.0-dev build 1 commit 6c01da627`  
**Model:** `/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf` SHA-256 `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`  
**Hardware:** NVIDIA GeForce RTX 5070 Ti, driver 595.112.07, 16303 MiB, compute capability 12.0 (sm_120), 70 SMs; Java openjdk version "25.0.5.1" 2026-11-17

Related deliverables: `ENR_LLAMA_CPP_UPSTREAM_FORENSIC_ANALYSIS.md` (full source audit), `ENR_LLAMA_CPP_UPSTREAM_REUSE_MATRIX.md` (all upstream components/decisions), and `ENR_UPSTREAM_FORENSIC_EVIDENCE_2026-12-19/` (raw JSON, logs, scripts, sha256 manifest).

## A. Upstream Provenance

- llama.cpp: `/home/petr/git/llama.cpp` HEAD `eb25b7263e1604b4382295563f5a924002d6f87c`, clean/unchanged.
- Installed Ollama: version 0.40.16; runner `/usr/local/lib/ollama/llama-server` reports `0.9.0-dev (build 1, commit 6c01da627)`; binaries hashed in `ENR_UPSTREAM_FORENSIC_EVIDENCE_2026-12-19/raw/ollama_binary_sha256.txt`.
- Actual runner command observed in journal: `/usr/local/lib/ollama/llama-server --model <blob> --port <port> --host 127.0.0.1 --no-webui --offline -c 40960 -np 1 --log-verbosity 4 --no-log-prefix --no-log-timestamps --no-jinja --chat-template chatml --flash-attn auto -b 2048 -ub 2048 --context-shift --keep 4`.
- Actual sampler chain: `logits -> ?penalties -> ?dry -> ?top-n-sigma -> ?top-k -> ?typical -> ?top-p -> ?min-p -> ?xtc -> temp-ext -> greedy`; no `Backend sampler selected token` log; backend sampling symbols/options exist in binaries but are disabled by default and not passed by the service.
- Graph evidence: `graphs reused = 9716`, `graph reallocs = 0/0`; upstream CUDA graph and FlashAttention/MMVQ/argmax source locations are listed in the forensic analysis and `raw/upstream_provenance_refs.txt`.

## B. Existing ENR Implementation

- GenerationEngine.generateLocked -> Transformer/GpuTransformer.forward(ids, KVCache) -> GpuTransformer.prefill or decodeOne -> CUDA kernels -> final logits in session scratch -> downloadFloats -> Java Sampler.sample -> emit token
- GpuTransformer shares fused weights/scratch per FusedSession and serializes per-model GPU work with gpuLock; CUDA graph path captures dynamic-parameter decode kernels keyed by split count.
- Before this task decode always downloaded full float[128256] logits per token and sampled on CPU; decode split-KV used fixed 8 splits, 16 warps/block, software f16_to_f32 conversion in attention inner loop.

Files: `enr-runtime/src/main/java/ai/enr/runtime/GpuTransformer.java`, `enr-inference/src/main/java/ai/enr/inference/GenerationEngine.java`, `enr-inference/src/main/java/ai/enr/inference/Transformer.java`, `enr-inference/src/main/java/ai/enr/inference/sample/Sampler.java`, `enr-inference/src/main/java/ai/enr/inference/sample/SamplingConfig.java`, `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java`, `enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaDriver.java`, `enr-compute-cuda/src/main/cuda/prefill_kernels.cu`, `enr-compute-cuda/src/main/resources/ai/enr/compute/cuda/enr_prefill_kernels.ptx`

## C. Concrete Differences

| Area | Upstream | ENR before | ENR after |
| --- | --- | --- | --- |
| Sampling/logits transfer | CUDA argmax kernel + backend sampling graph integration can return only sampled token/compact rows; common/llama server default/Ollama actual path disables backend sampling and copies full logits | full float[vocab] D2H per token + host Java argmax/sampling | greedy no-penalty path runs ported GPU argmax inside decode graph and copies 4-byte token; non-greedy/penalty paths unchanged full-logits host sampler |
| Graph replay parameter update | set_inputs copies token/pos into stable graph input tensors before async graph launch; buffer set is synchronous on per-thread stream or async on context stream | single pinned host params buffer + unconditional pre-replay cuStreamSynchronize | 4-slot pinned host ring + per-slot CUDA completion events; only synchronizes stream if slot event not ready |
| Long-context decode attention | flash_attn_ext_vec with occupancy/wave-based parallel KV blocks and hardware F16 half/half2 ops selected for sm_120 decode | fixed 8 split-KV blocks under-filled 70-SM grid; software branchy f16_to_f32 per F16 K/V value | SM/wave-informed split target (16 splits ≤8K, 35 splits ≥16K on 70 SM) and hardware cvt.f32.f16 inner-loop conversion |
| Quantization launches | one quantize_row_q8_1_cuda per MMVQ MUL_MAT node; fusion shares one call for paired gate/up only; no cross-tensor activation Q8_1 reuse | 85 quantize launches/token for distinct attention/shared gateup/down/logits activations (plus fused gate/up sharing) | same 85 launches; tested producer RMSNorm+quantize fusion reduced calls to 255/token but regressed real decode ~4%, reverted |
| Concurrency | llama.cpp context batch/ubatch scheduling and Ollama server slot scheduling; actual Ollama runner uses -np 1 (one slot) | per-model gpuLock serializes decode and prefill; one token per decode forward | unchanged; measured flat aggregate throughput and growing per-request latency; removing lock unsafe and insufficient without shared batch-decode scheduler |

## D. Reused/Adapted Code

| Component | Upstream provenance | ENR implementation | Modifications | Verification |
| --- | --- | --- | --- | --- |
| CUDA greedy argmax kernel | ggml/src/ggml-cuda/argmax.cu:8 argmax_f32 / :69 ggml_cuda_argmax; src/llama-sampler.cpp:1076 greedy backend_apply | prefill_kernels.cu argmax_f32 + CudaBackend fnArgmax/downloadInt + GpuTransformer.greedyToken/lastLogits + GenerationEngine greedy fast path + Transformer API hooks | deterministic lower-token-id tie-break matching ENR Sampler; one-row last-token logits output; integrated into decode CUDA graph as an extra kernel only for greedy mode; 4-byte token readback instead of full logits | ArgmaxKernelTest; DecodeGreedyArgmaxTest; GenerationGreedyFastPathTest; GreedyArgmaxVerify bit-identical tokens/logits; internal 3.374→3.187 ms/token and alloc 513792→496 B/token |
| Graph params event ring | src/llama-graph.cpp set_inputs + ggml-cuda buffer/async tensor copy stream ordering | CudaDriver cuEventQuery binding + CudaBackend 4-slot pinned param ring/per-slot events + launchDecodeGraph | event-based stale host slot protection; device params ordering on graph stream; no blocking pre-replay sync in steady state | graph parity/lifecycle tests; measured neutral/slightly noisy (~-0.2%); safety requires event completion before slot reuse |
| Long-context attention tuning | fattn.cu:358 selection; fattn-common.cuh:973 launch_fattn occupancy/wave parallel_blocks; fattn-vec.cuh hardware half/half2 ops | GpuTransformer.decodeSplitCount property max/target/longblocks with cuda.smCount(); prefill_kernels.cu f16_to_f32_hw cvt.f32.f16 in attention decode/split loads | ENR keeps its shared GQA split-KV kernels; adapts upstream occupancy/wave idea and hardware conversion; no full flash-attn vec kernel port | LongContextSplitParityTest maxAbs0.110761/relRms0.008659 tokens equal at 16K; GqaDecodeSplitAttentionTest tokens100; long-context internal 32K 63.0→123.3 tok/s (1.96×), 16K 104.9→173.8 (1.66×) |
| Previously ported MMVQ/Q8_1/Stream-K | quantize.cu, vecdotq.cuh, mmvq.cu, ggml-cuda fusion sites, mmq*, CUDA graph lifecycle | preserved existing ported code in prefill_kernels.cu/CudaBackend/GpuTransformer | none in this task beyond adding argmax kernel and split/heuristic changes; all prior provenance retained | full reactor + gated suite; short API decode 254.44→305.7 tok/s vs baseline; prefill unchanged run2 (+0.77/+0.63/-0.03/-0.21/-0.26/-0.34%) |

## E. Rejected Approaches

| Approach | Evidence | Reason |
| --- | --- | --- |
| Fusing decode RMSNorm with Q8_1 activation quantization (FFN + final norm; 29 fewer launches) | kernel profile showed calls 284→255 and apparent kernel-event time reduction, but controlled production A/B (greedy fast path 64 tokens) regressed: fuse=false 3.2502/3.2463 ms vs fuse=true 3.3832/3.3827 ms; reverted | single-block RMSNorm must loop over all 12-21 quantization blocks serially, losing the parallel 12-block quantize kernel; fewer launches did not mean faster real path |
| QKV MMVQ with separate q/k/v MMVQ + rope (prior preserved evidence) | cold per-op benchmark qkv_fp_ms=0.5259 vs qkv_mmvq_ms=1.0308 ms/token | separate quantize+3 matvec+rope is ~2× slower than fused FP32 qkv_rope_fused; kept fused path |
| Removing gpuLock or adding a new continuous-batching scheduler | concurrency 1/2/4/8 API: ENR aggregate 273/280/281/282 tok/s flat, per-request wall P95 239/462/913/1819 ms, errors 0; GPU util rises 13.5→82.5%; Ollama -np1 aggregate ~227-235 flat | shared CUDA context/graph stream/model scratch require exclusive ownership; removing lock does not create batch decode and risks races; continuous batching would require a shared batch-decode executor/scheduler beyond smallest safe change/architecture preservation |
| Full GPU backend top-k/top-p/dist sampler port | installed Ollama runner command has no --backend_sampling; sampler chain shows CPU path and default backend_sampling disabled; ENR RNG/sampler semantics differ | would change sampling semantics/RNG and require unsupported-op/grammar/penalty handling; only exact greedy no-penalty argmax was safe to transfer |

## F. Performance

### F.1 Short decode API (tokens/s, median of 5 reps; isolated ENR vs Ollama, same methodology as preserved baseline)

| Target | Baseline ENR | Run1 ENR | Run2 ENR | Δ run1 | Δ run2 | Baseline Ollama | Run1 Ollama | Run2 Ollama | Run1 ratio | Run2 ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 259.45 | 317.08 | 316.25 | +22.21% | +21.89% | 250.37 | 277.11 | 270.9 | 1.1442 | 1.1674 |
| 128 | 248.68 | 311.27 | 310.81 | +25.17% | +24.98% | 262.05 | 264.17 | 263.75 | 1.1783 | 1.1784 |
| 256 | 260.97 | 302.72 | 304.74 | +16.00% | +16.77% | 261.05 | 259.95 | 267.49 | 1.1645 | 1.1393 |
| 512 | 254.68 | 300.84 | 300.05 | +18.12% | +17.81% | 262.99 | 259.69 | 260.53 | 1.1585 | 1.1517 |
| 1024 | 248.44 | 296.61 | 295.67 | +19.39% | +19.01% | 257.97 | 256.76 | 260.23 | 1.1552 | 1.1362 |
| **Average** | **254.44** | **305.7** | **305.5** | **+20.15%** | **+20.07%** | **258.89** | **263.53** | **264.58** | — | — |

### F.2 Short prefill API (tokens/s; preservation check)

| Target | Baseline ENR | Run1 ENR | Run2 ENR | Δ run1 | Δ run2 | Baseline Ollama | Run1 Ollama | Run2 Ollama | Run1 ratio | Run2 ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 8955.4 | 8354.0 | 9024.4 | -6.72% | +0.77% | 9364.5 | 8849.6 | 9120.1 | 0.944 | 0.9895 |
| 512 | 11444.2 | 11249.8 | 11516.8 | -1.70% | +0.63% | 13296.0 | 12552.6 | 13296.6 | 0.8962 | 0.8661 |
| 1024 | 13033.6 | 12998.8 | 13030.3 | -0.27% | -0.03% | 14965.1 | 14212.8 | 14604.4 | 0.9146 | 0.8922 |
| 2048 | 13331.5 | 13328.0 | 13303.8 | -0.03% | -0.21% | 13592.6 | 13267.2 | 13758.2 | 1.0046 | 0.967 |
| 4096 | 12550.6 | 12553.7 | 12518.0 | +0.02% | -0.26% | 13669.3 | 13581.7 | 13743.0 | 0.9243 | 0.9109 |
| 8192 | 11078.0 | 11064.7 | 11040.7 | -0.12% | -0.34% | 12619.2 | 12575.5 | 12649.5 | 0.8799 | 0.8728 |
| **Average** | **11732.2** | **11591.5** | **11739.0** | **-1.20%** | **+0.06%** | **12917.8** | **12506.6** | **12862.0** | — | — |

Run2 confirms prefill is preserved (+0.77/+0.63/-0.03/-0.21/-0.26/-0.34%); run1 short-target dip (-6.7% at 128, -1.7% at 512) coincided with an Ollama dip over the same window (-5.5% at 128) and does not indicate a prefill code regression (prefill kernels were not modified).

### F.3 Internal short decode: baseline vs final greedy fast path

| Mode | Wall ms/token median | P05 | P95 | tok/s | Java alloc B/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline forward (preserved) | 3.6321 | — | — | 275.32 | 513712 |
| Final forward+full logits | 3.374 | 3.3078 | 3.7946 | 296.38 | 513792 |
| Final greedy fast path (GPU argmax) | 3.1874 | 3.1547 | 3.2403 | 313.73 | 496 |

Final greedy vs preserved baseline: **3.6321 → 3.1874 ms/token (12.24% lower latency)**, **275.32 → 313.73 tok/s**; Java allocation **513,712 → 496 B/token**. Initial controlled argmax A/B (before split/hw attention): full 3.4441 ms / greedy 3.2476 ms (-5.7%).
Final short profile mode (CUDA event profiler, graphs disabled): 284 calls/token, kernel 4.157 ms/token, host dispatch 0.978 ms/token, attention_decode_warps_f16 0.198 ms/token, quantize_q8_1_decode 0.315 ms/token. Final decode logits are bit-identical (maxAbs=0.0) to the preserved pre-task MMVQ logits dump for all 4 tested cases.

### F.4 Long-context decode (exact populated KV, 32 tokens; internal ENR + isolated API ENR/Ollama)

| Context | Baseline ENR tok/s | Final forward tok/s | Final greedy tok/s | Final greedy ms/token med | P05 | P95 | Speedup vs baseline | Final VRAM MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 191.77 | 234.38 | 257.62 | 3.8368 | 3.8267 | 3.9152 | 1.34× | 4045 |
| 8192 | 153.75 | 219.44 | 226.18 | 4.4089 | 4.3998 | 4.4241 | 1.47× | 4549 |
| 16384 | 104.9 | 170.6 | 173.78 | 5.7317 | 5.7218 | 5.7933 | 1.66× | 5557 |
| 32768 | 63.02 | 119.04 | 123.32 | 8.0541 | 8.0299 | 8.3197 | 1.96× | 7573 |

| API Context | ENR prompt tokens | Ollama prompt tokens | ENR decode tok/s | Ollama decode tok/s | Ratio | ENR TTFT ms | Ollama TTFT ms | ENR prefill ms | Ollama prefill ms | ENR mem max MiB | Ollama mem max MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | [4142, 4141] | [4142, 4141] | 253.683 | 221.562 | 1.145 | 376.143 | 308.556 | 347.47 | 306.323 | 4758.0 | 8618.0 |
| 8192 | [8205, 8206] | [8205, 8206] | 220.045 | 200.729 | 1.0962 | 757.005 | 652.929 | 722.537 | 650.902 | 5867.0 | 8620.0 |
| 16384 | [16339, 16341] | [16339, 16341] | 176.32 | 158.475 | 1.1126 | 1845.463 | 1580.536 | 1763.319 | 1576.184 | 8135.0 | 8618.0 |
| 32768 | [32601, 32599] | [32601, 32599] | 121.828 | 118.691 | 1.0264 | 4995.471 | 4660.694 | 4866.735 | 4655.618 | 10135.0 | 8628.0 |

Attention profile breakdown (ms/token, CUDA event profiler; graphs disabled under profiler):

| Context | Baseline attention split+combine | Final attention split+combine | Baseline MMVQ total | Final MMVQ total | Baseline quantize | Final quantize | Baseline calls/tok | Final calls/tok | Final host dispatch ms/tok |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 1.908 | 0.961 | 2.486 | 2.602 | 0.375 | 0.479 | 312.0 | 312.0 | 1.561 |
| 8192 | 3.432 | 1.466 | 2.417 | 2.414 | 0.287 | 0.278 | 312.0 | 312.0 | 1.135 |
| 16384 | 6.522 | 2.803 | 2.465 | 2.468 | 0.29 | 0.293 | 312.0 | 312.0 | 0.912 |
| 32768 | 12.61 | 5.1 | 2.456 | 2.46 | 0.297 | 0.293 | 312.0 | 312.0 | 1.049 |

Split-KV tuning on the same 32-token internal benchmark (context 4096/8192/16384/32768 ms/token; targetblocks→splits): {"12": {"4096": 4.7382, "8192": 5.6203, "16384": 8.5401, "32768": 12.8789}, "16": {"4096": 4.5944, "8192": 5.1791, "16384": 6.9014, "32768": 10.437}, "24": {"4096": 4.8886, "8192": 5.6828, "16384": 7.9153, "32768": 11.9921}, "35": {"4096": 4.6714, "8192": 5.1922, "16384": 6.7594, "32768": 10.1103}, "20": {"4096": 4.9793, "8192": 5.96, "16384": 8.4636, "32768": 13.4982}}

### F.5 Concurrency API (1/2/4/8 simultaneous requests)

| Requests | ENR agg tok/s | Ollama agg tok/s | ENR engine-reported per-req tok/s | ENR wall-derived per-req tok/s | Ollama engine-reported per-req tok/s | ENR TTFT med/P95 ms | Ollama TTFT med/P95 ms | ENR wall med/P95 ms | Ollama wall med/P95 ms | ENR GPU util % | ENR GPU mem MiB | Errors |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 272.986 | 226.681 | 299.554 | 273.8 | 256.558 | 17.115/17.851 | 17.794/19.881 | 233.662/238.622 | 282.086/289.61 | 13.5 | 10692.0 | 0/0 |
| 2 | 280.207 | 232.012 | 288.999 | 202.61 | 265.133 | 26.148/242.517 | 15.918/16.605 | 346.169/462.291 | 413.407/551.056 | 59.0 | 10706.0 | 0/0 |
| 4 | 280.671 | 230.95 | 146.441 | 90.31 | 265.438 | 56.123/486.876 | 16.59/31.193 | 708.54/913.4 | 698.847/1126.008 | 95.0 | 10734.0 | 0/0 |
| 8 | 281.887 | 235.042 | 66.399 | 47.26 | 268.755 | 118.652/313.138 | 17.871/42.716 | 1369.832/1819.083 | 1224.07/2173.884 | 82.5 | 10805.5 | 0/0 |

ENR aggregate throughput is flat (~273–282 tok/s) across 1→8 simultaneous requests while per-request throughput/latency degrades (wall P95 239→1819 ms): measured evidence of per-model `gpuLock` serialization. Ollama runs with `-np 1` and is also aggregate-flat (~227–235 tok/s). No unsafe lock removal or parallel scheduler was added.

## G. Correctness and Verification

- **Full Maven reactor:** 528 tests, 0 failures, 0 errors, 68 skipped (`logs/mvn_final.log`).
- **Gated real-model/kernel suite:** 30 tests across 17 classes, 0 failures, 0 errors (`logs/gated_final.log`).

| Gated class | Tests | Failures | Errors | Skipped |
| --- | ---: | ---: | ---: | ---: |
| ai.enr.compute.cuda.CudaContextLifecycleTest | 2 | 0 | 0 | 0 |
| ai.enr.tests.LongContextSplitParityTest | 1 | 0 | 0 | 0 |
| ai.enr.tests.GpuConcurrentTest | 1 | 0 | 0 | 0 |
| ai.enr.tests.GpuAcceptanceTest | 1 | 0 | 0 | 0 |
| ai.enr.tests.MultiWarpAttentionTest | 3 | 0 | 0 | 0 |
| ai.enr.tests.DecodeGraphMmvqTest | 1 | 0 | 0 | 0 |
| ai.enr.tests.DecodeGreedyArgmaxTest | 1 | 0 | 0 | 0 |
| ai.enr.tests.RealQuantizedCudaTest | 1 | 0 | 0 | 0 |
| ai.enr.tests.PrefillKernelsTest | 6 | 0 | 0 | 0 |
| ai.enr.tests.CriticalRemediationRealGpuTest | 5 | 0 | 0 | 0 |
| ai.enr.tests.MmqMmaNumericalTest | 1 | 0 | 0 | 0 |
| ai.enr.tests.MmvqNumericalTest | 1 | 0 | 0 | 0 |
| ai.enr.tests.GpuUnloadDuringInferenceTest | 1 | 0 | 0 | 0 |
| ai.enr.tests.GqaDecodeSplitAttentionTest | 1 | 0 | 0 | 0 |
| ai.enr.tests.ArgmaxKernelTest | 1 | 0 | 0 | 0 |
| ai.enr.tests.LlamaQualityRegressionTest | 2 | 0 | 0 | 0 |
| ai.enr.tests.GpuPrefillAndLifecycleTest | 1 | 0 | 0 | 0 |

Key numerical/lifecycle outputs:

- **long_context_split_parity:** long-context split parity: context=16384 gen=8 maxAbsLogitDiff=0.1107610 relRms=0.008659398
- **concurrent_ok:** concurrent ok=8/8
- **post_unload_generation:** post-unload generation reason=CANCELLED tokens=78 failed=false
- **reload_inference:** reload inference generated=16 failed=false
- **split_decode_parity:** split decode parity: tokens=100 maxAbsLogitDiff=0.1960897445678711 relRms=0.0088547826180525
- **quality_regression_answer:** quality regression answer: COBALT-2749
- **prefill_lifecycle:** prefill tokens=300 maxDiff=0.2699248790740967 argmax 39935 vs 39935 vram_after_warm=2011772928 vram_after_release=2011772928
- **vram_after_unload:** vram_after_unload=[1489, 1489, 1489, 1489, 1489]
- **mmvq_only_case0:** MMVQ-only case=0 prompt=44 gen=32 maxAbs=0.127081 maxLogit=21.363 relRms=0.015427
- **mmvq_only_case1:** MMVQ-only case=1 prompt=17 gen=64 maxAbs=0.147879 maxLogit=33.411 relRms=0.005452
- **mmvq_only_case2:** MMVQ-only case=2 prompt=200 gen=96 maxAbs=0.111575 maxLogit=20.882 relRms=0.010893
- **graph_mmvq_case0:** graphs+MMVQ case=0 prompt=44 gen=32 maxAbs=0.127081 maxLogit=21.363 relRms=0.015427

### Lifecycle (100 load / infer / unload cycles)

- **100/100 cycles passed, 0 failures**.
- VRAM: baseline 1259 MiB -> final after shutdown 1259 MiB; after-unload range 1489..1489 MiB; drift 0 MiB.
- Median timings: load 2026.66 ms, infer 41.75 ms, unload 246.22 ms; graphs_after_infer=[0], tokens=[8], failures=[].

Additional targeted tests added: `ArgmaxKernelTest` (exact tie/negative/full-vocab argmax), `DecodeGreedyArgmaxTest` (gated real model graphs off/on, bit-identical tokens and logits, graph cleanup), `LongContextSplitParityTest` (gated 16K split35 vs unsplit), `GenerationGreedyFastPathTest` (only greedy no-penalty uses fast path; penalized and non-greedy stay host Sampler; lastLogits preserved).

## H. Remaining Bottlenecks (Measured)

- Per-token Q8_1 quantization still costs ~0.49-0.52 ms/token under profiler (85 launches/token) for MMVQ; upstream also quantizes per MUL_MAT; tested RMSNorm+quantize fusion was slower and rejected; attention-output/producer-quantize fusion not implemented (would require custom kernel adaptation beyond upstream).
- Non-greedy / penalized sampling still transfers full 513 KB logits per token and samples on CPU (same semantics as Ollama actual path); only exact greedy no-penalty uses 4-byte token readback.
- Long-context decode attention still dominates at 16K/32K (profile 2.55/4.78 ms/token attention vs ~2.46 ms MMVQ matvecs); ENR scalar horizontal K/V lane loads remain vs upstream 128-bit vectorized flash-attn vec; prefill long-context remains ~5-13% slower than Ollama (ENR 32K prefill 4867 ms vs Ollama 4656 ms; TTFT heavier).
- Concurrency: per-model gpuLock serializes GPU work; aggregate throughput is flat 273→282 tok/s at 1→8 simultaneous requests while per-request tail latency grows; continuous batching/multi-session batch decode would require a shared batch executor/scheduler not present in ENR; no unsafe lock removal done.
- CUDA graph replay remains neutral/slightly noisy for steady state and incurs per-session capture overhead (~5.5-6.5 ms on second token); graph replay still synchronizes host per token in GenerationEngine; non-blocking pipelining not possible without changing synchronous decode contract.
- No hardware counters (nsys/ncu unavailable); timing from CUDA events/wall/nvidia-smi; profiled kernel times include event overhead; synchronize/wall residual includes driver scheduling.
- GPU memory at 32K ENR ~10.1 GB including model/allocator/KV headroom vs Ollama ~8.6 GB; growthCapacity adds ~12.5% KV headroom at large prefill; fits 16 GB isolated but leaves less headroom with concurrent models.
- No multi-session continuous batching, no tensor-parallel/multi-GPU, no upstream MoE paths, no GPU top-k/top-p/dist sampling ported; model coverage verified on Llama-3.2-3B-Q4_K_M on sm_120 only.

## I. Architecture Impact

- enr-inference/Transformer.java: optional supportsGreedyToken/greedyToken/lastLogits default contract (CPU default unchanged)
- enr-inference/GenerationEngine.java: exact greedy no-penalty fast path with preserved lastLogits contract; all other sampling unchanged
- enr-inference/sample/SamplingConfig.java: penaltiesActive() helper shared semantics
- enr-runtime/GpuTransformer.java: shared GPU argmax decode path, graph key split+argmax, SM/wave split-KV heuristic, hardware-conversion attention path/scratch, event-ring integration; no Llama-specific branch
- enr-compute-cuda/CudaDriver.java: cuEventQuery binding; CudaBackend: argmax kernel, downloadInt, 4-slot pinned param event ring/cleanup; prefill_kernels.cu/PTX: argmax_f32 + hardware f16 conversion

- **Adapters reusing:** ArchitectureExecutors routes every ExecutorKind.STANDARD / DenseTransformerLayout adapter supported by GpuTransformer.computeFallbackReason gates (Llama3Adapter, LlamaLayoutAdapter, and bias-free RoPE/tied Q4_K/Q6_K Qwen2/Qwen3 standard-layout models) to the same GpuTransformer implementation. Qwen35/Qwen4Exp/DeepSeek/Hybrid adapters keep their own executors and are unaffected. No adapter, descriptor, registry or planner changes were needed or made.
- **No new engine/manager/context/scheduler:** True; llama.cpp/Ollama modified: False; Stream-K/tiled prefill preserved: True; hidden fallback: False.

## J. Final Decision

**Verdict: PASS** (`IMPLEMENTED_AND_VERIFIED`)

### PASS (implemented and verified)

- Upstream provenance verified from source and installed Ollama binaries/journal; no llama.cpp/Ollama source or service changes.
- Transferred/adapted proven upstream mechanisms: CUDA greedy argmax + graph integration + 4-byte token readback; event-ring graph param ordering; SM/wave split-KV heuristic; hardware F16 conversion in decode attention; preserved prior MMVQ/Q8_1/Stream-K/CUDA graph port.
- Measurable repeatable performance improvement: short API decode average 254.44→305.70/305.50 tok/s (+20.1%/+20.1%) across 32-1024 tokens, beating Ollama 263.53/264.58 average; internal 3.6321→3.1874 ms/token (-12.2%, 275.32→313.73 tok/s) and alloc 513,712→496 B/token; long-context decode 4K/8K/16K/32K 191.8/153.8/104.9/63.0→257.6/226.2/173.8/123.3 tok/s (1.34×/1.47×/1.66×/1.96×), beating Ollama API 221.6/200.7/158.5/118.7 at all four contexts.
- Numerical correctness: argmax kernel exact; greedy fast path bit-identical tokens and last logits graphs off/on; long-context 16K split35 vs unsplit tokens identical maxAbs0.1108 relRms0.00866; existing MMVQ/FP32 model parity tokens/argmax/top5 preserved; COBALT-2749 quality; prefill argmax same/no regression run2.
- Lifecycle/concurrency: full reactor 528 tests 0 failures/errors 68 skipped; gated 30 real-model/kernel tests across 17 classes 0 failures/errors; 100 load/infer/unload cycles with 0 failures, stable VRAM 1489 MiB loop/1259 MiB after shutdown drift0 MiB, graph cleanup 0; concurrent 8/8, cancellation, unload during inference, reload passed.
- Architecture preserved: shared Transformer/GenerationEngine/GpuTransformer/CudaBackend/CudaDriver/kernel changes only; no new engine/manager/scheduler; no Llama-specific forks; other adapters untouched; tests added; no destructive Git operations.

### CONDITIONAL / REMAINING GAPS

- Quantization launch reduction (Phase B): no safe new upstream reuse found; RMSNorm+Q8_1 fusion tested and rejected as slower; 85 quantize launches remain (upstream also quantizes per matmul).
- Concurrency aggregate scaling (Phase F): remains flat due per-model gpuLock and no batch decode; removing lock without a shared batching scheduler would be unsafe; documented as remaining gap/measured limitation, not implemented.
- Long-context prefill/TTFT is still slower than Ollama (about 5-13%) even though decode is faster; attention kernel remains scalar-load based vs upstream full vectorized FlashAttention.
- Non-greedy sampling still uses full logits D2H/host sampler (preserving ENR semantics and Ollama actual path); GPU top-k/top-p not ported.
- No hardware performance counters available; long-context GPU memory is higher than Ollama due KV headroom/allocator behavior.

### FAIL

None for the implemented scope. Reported sub-goals that were not achieved: reducing quantization launches via a safe upstream transfer (no upstream reuse exists; producer fusion measured slower and was reverted), and aggregate concurrent-throughput scaling (requires a shared batch-decode scheduler; removing the per-model lock alone is unsafe).

### Manual verification commands

```bash
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn test  # full reactor, 528 tests, no model path needed
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -pl enr-tests -am test -Dtest=<gated classes> -Denr.model.path=/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf -Dsurefire.failIfNoSpecifiedTests=false
python3 /tmp/opencode/enr_upstream_analysis_2026-12-19/scripts/bench_short_final.py  # isolated ENR 28793 vs Ollama 11434
python3 /tmp/opencode/enr_upstream_analysis_2026-12-19/scripts/bench_api_extended.py --skip-conc  # isolated long-context API benchmark
python3 /tmp/opencode/enr_upstream_analysis_2026-12-19/scripts/bench_api_extended.py --skip-long  # concurrency API benchmark
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 python3 scripts/compile_prefill_ptx.py  # regenerate PTX after CUDA source edits
```

Raw evidence: `/home/petr/git/enr-221126/ENR_UPSTREAM_FORENSIC_EVIDENCE_2026-12-19/` with `manifest_sha256.txt`; provenance `raw/upstream_provenance_refs.txt`; benchmark records `raw/benchmark_baseline_preserved_raw.json`, `raw/benchmark_raw_run1.json`, `raw/benchmark_raw_run2.json`, `raw/api_longctx_final_raw.json`, `raw/api_concurrency_raw.json`; profiles and logs as listed in the forensic analysis report.