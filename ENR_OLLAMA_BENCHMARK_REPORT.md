# ENR Native vs Ollama Benchmark Report

**Date:** 2026-12-15  **Host:** `petr-rome2-epyc`  **Primary model:** `llama3.2:3b`  **ENR:** 2.6.12 (PID 647418 after recovery restart; measurements from same build)  **Ollama:** 0.40.16

## 1. Executive Summary

**Final decision: FAIL — not ready to replace Ollama as the primary local inference runtime** for the evaluated primary workload on this host.

Artifact equivalence was verified byte-for-byte (same GGUF blob, SHA-256 `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`). ENR executed natively on CUDA (`ENR_NATIVE` / `fused_cuda`) and the GPU was genuinely active during ENR requests (manual 1 s telemetry showed GPU utilization up to 100%). The gap is therefore an **implementation/runtime performance and memory-management gap**, not a model mismatch or CPU fallback.

Key measured findings:

- **Generation throughput:** ENR reached 103.9–90.2 tok/s vs Ollama 281.9–272.3 tok/s (38.2% of Ollama at 128 tokens, 33.1% at 1024 tokens). Acceptance target ≥90% **FAILED**.
- **TTFT / prompt processing:** ENR TTFT was 0.297 s at 32 prompt tokens and **32.79 s at 2048 prompt tokens** vs Ollama 0.0176 s and 0.305 s (≈17× and ≈107× slower). Targets ≤110% TTFT and ≥90% prompt-processing throughput **FAILED**.
- **Long context:** ENR 8K prompt TTFT was **296.97 s** vs Ollama 0.714 s; 16K/32K ENR tests could not be completed within budget. Measured tokenizer-only cost for the 8K prompt was ≈89.8 s, and ENR prefill runs prompt tokens one at a time with a device sync per token.
- **Memory / lifecycle:** a single ENR request uses ~2.6 GiB VRAM (comparable to Ollama ~2.8 GiB), but ENR **leaks GPU KV/scratch memory per request** (e.g. +56 MiB after one tiny extra request; VRAM reached 8967 MiB during the TTFT stage) because `GpuTransformer` keeps every `KVCache`/`FusedSession` alive forever. ENR also retains ~5.2 GB (controlled test) to ~10 GB (after long-context stage) JVM RSS after unload until GC (active heap drops to 7.3 MiB after diagnostic GC).
- **Concurrency:** ENR produced no protocol failures up to 8 concurrent requests, but aggregate throughput stayed ~69.7–74.5 tok/s vs Ollama ~244.4–257.5 tok/s; ENR request latency grew roughly linearly with concurrency (serialized/device-synchronized execution).
- **Quality:** Ollama passed 8/8 objective prompts; ENR passed 7/8 (only the 1K long-context fact prompt differed: ENR returned `COBALT-27` instead of `COBALT-2749`; both Java outputs compiled).
- **API/streaming:** both expose `/api/chat` streaming NDJSON and `/api/generate`; unknown-model requests return HTTP 404; client-disconnect cancellation recovered on both. ENR native lacks Ollama-style timing durations and its unknown-model error path is slower (~0.59 s vs ~3 ms).
- **Stability:** Ollama completed the full 30-min target (1803 s, 1903 requests, 0 errors); ENR aborted at 340.5 s / 136 requests with 20 consecutive CUDA OOM errors (`Device allocation failed: cuMemAlloc failed: 2`) after its VRAM leak filled device memory (peak telemetry 15815 MiB); unload/reload recovery succeeded. See §4.10.

Root causes found in source (not modified during this benchmark):

1. **No batched GPU prefill** — `GpuTransformer.forward()` loops over every prompt token and calls `decodeOne()`; `decodeOne()` ends with `cuda.syncDevice()` per token (`enr-runtime/src/main/java/ai/enr/runtime/GpuTransformer.java:94-105,168`). Prompt tokens therefore execute at decode-like speed with one device synchronization per token. `GenerationEngine` passes the whole prompt to `forward()` (`GenerationEngine.java:82`), so the loop is on the hot path for every request.
2. **Quadratic BPE tokenizer** — `EvoBpeTokenizer.bpeEncode()` repeatedly scans the entire symbol list to find the lowest merge rank and builds concatenated strings on every candidate (`enr-tokenizer/src/main/java/ai/enr/tokenizer/EvoBpeTokenizer.java:252-279`). This is O(n²) with heavy allocation; measured tokenizer-only latency for an 8K-token prompt was ≈90 s and dominated long-context TTFT. `EnrRuntime.inferStream()` tokenizes synchronously before arming the request timeout (`EnrRuntime.java:264`).
3. **Per-request GPU KV/scratch leak** — `GpuTransformer.sessions` is a strong `ConcurrentHashMap<KVCache, FusedSession>` that is never pruned (`GpuTransformer.java:56,94,226-233`). Each request creates a fresh `InferenceSession`/`KVCache` (`SessionManager.java:31`, `EnrRuntime.java:253-263`); `SessionManager.remove()` drops the Java session but never notifies/removes the corresponding `FusedSession` and its device allocations. Observed VRAM grew monotonically during multi-request stages and reached ~8.3–9.0 GiB in the TTFT stage. `grow()` also doubles capacity and allocates new K/V before freeing old buffers, creating a large transient peak (`GpuTransformer.java:240-268`).
4. **Process-level CUDA fragility under forced stop** — a force stop during an active request allowed the delayed request thread to reuse stale device pointers, producing CUDA error 700 and making subsequent `cuCtxCreate` calls fail until the ENR process was restarted. This is disclosed in §8; it is a robustness defect, not used as a performance measurement.

## 2. Environment and Method

- **OS:** Ubuntu 24.04.5 LTS
- **CPU:** CPU(s): 64; Model name: AMD EPYC 7302 16-Core Processor; Thread(s) per core: 2; Core(s) per socket: 16; Socket(s): 2; CPU(s) scaling MHz: 57%
- **Memory:** total 121.5 GiB, used 29.5 GiB, available 92.0 GiB (raw `free -b`: Mem:     130450137088 31662551040 59272912896   173031424 39666335744 98787586048)
- **GPU:** NVIDIA GeForce RTX 5070 Ti, 16303 MiB, 595.112.07, 300.00 W  (driver/telemetry from nvidia-smi; CUDA via system driver)
- **Java:** OpenJDK 64-Bit Server VM (build 25.0.5.1+2-1-24.04.1-Ubuntu, mixed mode, sharing)
- **ENR:** {'version': '2.6.12', 'name': 'ENR'}; health `{'status': 'healthy', 'checks': []}`; endpoints `127.0.0.1:28780` (API), `28880` (Web UI)
- **Ollama:** {'version': '0.40.16'}; endpoint `http://127.0.0.1:11434`; runner uses `llama-server` with `--flash-attn auto -b 512 -ub 512` and native GGUF exec.

### 2.1 Method and controls

- **Read-only measurement:** no repository source/config/model files were changed. The only files created in the repository are this report and the raw JSON/CSV result files. A benchmark harness was created under `/tmp/opencode`.
- **Model isolation:** the model was unloaded from the other engine before timing each engine; cold vs warm states were controlled via ENR `/api/v1/models/start|stop` and Ollama `ollama stop` / load-on-demand. All ENR requests in the reported primary runs verified `final_backend=ENR_NATIVE` and `execution_path=fused_cuda`.
- **Streaming client:** Python HTTP client posts Ollama-compatible `/api/chat` with `stream:true`, timestamps each NDJSON line, and records first-chunk/first-content latency, per-token timestamps, inter-token latency, final counts and finish reason.
- **Telemetry:** 1 s background sampler captures `nvidia-smi` VRAM, GPU utilization, power, temperature and clock, plus `/proc` RSS/CPU for ENR Java and Ollama/llama-server, and `jstat -gc` JVM heap every 5 s. Raw samples are in the JSON file.
- **Prompt cache control:** the first TTFT iteration reused identical prompts and Ollama served them from its prompt cache (8–22 ms TTFT; preserved under `prompt_cache_observation` in the JSON for evidence, but NOT used as cold-prompt timings). The reported TTFT run varies the prompt prefix every repetition to defeat prefix-cache reuse. Order was Ollama→ENR for main measurements plus ENR→Ollama reverse-order checks at 128 tokens (TTFT) and 128/512 tokens (generation).

**Shared generation parameters (both engines):** `temperature=0`, `seed=42`, `top_p=0.9`, `top_k=40`, `repeat_penalty=1.0`, option `num_ctx` per test, `num_predict` = target length, streaming. Requested message/system content was identical; no system message was used.

**Disclosed parameter/template differences:** both endpoints accept the same options, but the rendered prompts are not token-identical. Ollama runs the GGUF llama3.2 Jinja chat template (including "Cutting Knowledge Date / Today Date"); ENR renders a structural Llama-3 template without the date block (`ChatTemplates.renderLlama3`). Consequently Ollama prompt counts are ~15 tokens higher for the same message (e.g. 47 vs 32 at the 32-token TTFT target; 2063 vs 2048 at 2048; 46 vs 31 in generation). This slightly favors ENR in prompt work; it does not explain the large TTFT gap. ENR native does not report server-side `prompt_eval_duration`/`eval_duration` in streaming chat, so `n/a` appears for ENR server timings.

## 3. Model Artifact Equivalence

| Item | Value |
| --- | --- |
| Model | llama3.2:3b |
| ENR catalog source | ollama-registry |
| ENR catalog digest | dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff |
| Ollama manifest model-layer digest | dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff |
| Shared blob path | /usr/share/ollama/.ollama/models/blobs/sha256-dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff |
| Blob size (bytes) | 2019377376 |
| Recomputed SHA-256 | dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff |
| SHA-256 matches manifest | True |
| ENR digest matches blob SHA-256 | True |
| Architecture / quantization | llama / Q4_K |
| ENR native_capable | True |

ENR loaded the exact Ollama blob directly for native execution (`/api/v1/models/start {"id":"llama3.2:3b","backend":"cuda"}`), and runtime state reported `backend=cuda`, `execution_path=fused_cuda`, `fused=true`, `selected_backend=ENR_NATIVE`. Both engines therefore evaluated the identical GGUF artifact.

## 4. Results

### 4.1 Loading Benchmark (Test A)

| Engine | API load median (s) | Cold→first token median (s) | First inference after load median (s) | 2nd warm request first token median (s) | Unload median (s) |
| --- | --- | --- | --- | --- | --- |
| ENR (native CUDA) | 3.179 | 4.721 | 1.280 | 0.115 | 0.128 |
| Ollama (llama-server) | n/a | 2.576 | includes load | 0.017 | 0.166 |

- ENR per-repetition API load times: 2.256, 3.179, 3.914 s; cold→first-token: 3.492, 4.721, 5.194 s. The API returns after model load, but the first native inference lazily uploads/prepares CUDA weights (~1.2–1.5 s); the second request drops to ~0.115 s.
- Ollama per-repetition server `load_duration`: 2.631, 2.487, 2.425 s; cold→first-token: 2.728, 2.576, 2.521 s; second warm request ~17 ms.
- Cold means the model was unloaded from the runtime before the test; OS page cache was warm (page-cache drop is a system modification and was not performed).

### 4.2 TTFT and Prompt Processing (Test B)

| Target prompt tokens | Ollama actual tokens | ENR actual tokens | Ollama TTFT median (s) | ENR TTFT median (s) | ENR / Ollama TTFT | Ollama prompt tok/s (client) | ENR prompt tok/s (client) | Ollama prompt tok/s (server) | ENR prompt tok/s (server) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 47 | 32 | 0.0176 | 0.2966 | 16.9× | 2733 | 109 | 7062 | n/a |
| 128 | 143 | 128 | 0.0321 | 1.1942 | 37.2× | 4452 | 107 | 11740 | n/a |
| 512 | 527 | 512 | 0.0917 | 5.3850 | 58.7× | 5744 | 95 | 16282 | n/a |
| 2048 | 2063 | 2048 | 0.3053 | 32.7929 | 107.4× | 6756 | 62 | 19063 | n/a |

- 5 repetitions per size; ENR min/max TTFT at 2048 tokens: 31.72–33.03 s; Ollama: 0.231–0.324 s.
- Reverse order (ENR first) at 128 tokens confirmed the result: ENR median 1.192 s vs Ollama 0.029 s.
- End-to-end client TTFT includes HTTP/template/tokenization on the ENR side. For 2048 prompt tokens, ENR still takes ~32.8 s while Ollama takes ~0.305 s; acceptance target TTFT ≤110% of Ollama and prompt processing ≥90% of Ollama both fail by a wide margin.

### 4.3 Generation Throughput (Test C)

| Target generated tokens | Ollama actual | ENR actual | Ollama gen tok/s median | ENR gen tok/s median | ENR % of Ollama | Ollama ITL median (ms) | ENR ITL median (ms) | Ollama total median (s) | ENR total median (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 32 | 32 | 281.86 | 103.89 | 36.9% | 3.62 | 9.86 | 0.14 | 0.59 |
| 128 | 128 | 128 | 275.26 | 105.11 | 38.2% | 3.63 | 9.29 | 0.50 | 1.50 |
| 512 | 512 | 512 | 274.89 | 99.32 | 36.1% | 3.58 | 10.14 | 1.91 | 5.46 |
| 1024 | 1024 | 1024 | 272.31 | 90.21 | 33.1% | 3.63 | 11.17 | 3.84 | 11.64 |

- Ollama effectively constant at ~275.1 tok/s; ENR declines with sequence length (103.9 → 90.2 tok/s), consistent with growing attention/KV work and per-token synchronization.
- Reverse order confirmed 128/512 tok/s: ENR 108.73 / 99.79 vs Ollama 266.62 / 266.79 tok/s.
- One Ollama 512-target repetition stopped at [512, 512, 61, 512, 512] tokens (model-finish stop); the median remains 512 and throughput is unaffected. ENR produced exact target lengths in all reported generation repetitions.

### 4.4 Long Context (Test D)

| Prompt target tokens | Ollama num_ctx | Ollama prompt tokens | Ollama TTFT (s) | Ollama prompt tok/s | ENR prompt tokens | ENR TTFT (s) | ENR prompt tok/s | ENR tokenizer-only measured (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | 2304 | 1054 | 0.088 | 11957 | 1039 | 12.861 | 80.8 | 2.04 |
| 4096 | 6144 | 4126 | 0.321 | 12855 | 4111 | 94.518 | 43.5 | 26.37 |
| 8192 | 11264 | 8223 | 0.714 | 11521 | 8208 | 296.975 | 27.6 | 89.77 |
| 16384 | 21504 | 16414 | 1.663 | 9869 | n/a | NOT_TESTED | n/a | n/a |
| 32768 | 41984 | 32798 | 5.027 | 6524 | n/a | NOT_TESTED | n/a | n/a |

- ENR 1024/4096/8192 completed on clean CUDA (`ENR_NATIVE`); ENR 16384/32768 were **NOT_TESTED** within the benchmark budget. Why: tokenizer-only measurements (from the aborted pre-recovery run where inference failed immediately after API tokenization, so total time is tokenization) were 2.04 s, 26.37 s and 89.77 s for the 1K/4K/8K prompts, matching a quadratic BPE implementation; ENR prefill then adds a serial per-token device-sync cost. The 8K request took ~297 s, just under the configured 300 s request timeout, so 16K/32K cannot complete in a reasonable/reproducible scope.
- The long-context ENR requests also diverge from Ollama in prompt token count due to the template difference described in §2.

### 4.5 GPU Telemetry (Test E, 1 s sampling)

| Stage | Label | Samples | GPU util mean / max (%) | VRAM mean / max (MiB) | Power mean / max (W) | Temp mean / max (°C) |
| --- | --- | --- | --- | --- | --- | --- |
| loading | loading_ENR | 13 | 5.2 / 31.0 | 913.9 / 2625.0 | 53.3 / 94.26 | 32.0 / 33.0 |
| loading | loading_OLLAMA | 7 | 2.7 / 18.0 | 1043.6 / 2763.0 | 58.3 / 65.0 | 32.7 / 33.0 |
| ttft | ttft_ENR | 185 | 80.1 / 100.0 | 5866.2 / 8349.0 | 177.0 / 247.69 | 56.7 / 64.0 |
| ttft | ttft_OLLAMA | 4 | 36.5 / 91.0 | 2320.2 / 2999.0 | 93.2 / 146.88 | 42.5 / 52.0 |
| generation | generation_ENR | 91 | 91.5 / 100.0 | 4518.4 / 6549.0 | 216.0 / 243.14 | 63.6 / 66.0 |
| generation | generation_OLLAMA | 30 | 76.2 / 89.0 | 2899.7 / 2991.0 | 229.5 / 255.77 | 61.0 / 65.0 |
| longctx | longctx_ENR | 370 | 69.9 / 100.0 | 7571.7 / 9553.0 | 119.4 / 239.3 | 47.4 / 53.0 |
| longctx | longctx_OLLAMA | 13 | 18.6 / 100.0 | 1462.1 / 3874.0 | 71.3 / 179.45 | 39.0 / 56.0 |
| concurrency | concurrency_ENR | 27 | 82.9 / 100.0 | 3248.2 / 4317.0 | 215.3 / 248.48 | 57.2 / 63.0 |
| concurrency | concurrency_OLLAMA | 9 | 67.9 / 88.0 | 2491.9 / 2765.0 | 180.7 / 232.88 | 49.7 / 55.0 |

- GPU execution was confirmed for ENR: during the TTFT stage GPU utilization averaged 80.1% (max 100%) and during generation 91.5% (max 100%). CPU-only fallback is ruled out. The problem is kernel efficiency/serialization, not absence of GPU execution.
- ENR telemetry VRAM maximums include per-request leaked sessions; the controlled single-lifecycle memory test (§4.6) separates baseline/loaded/unloaded values.
- Raw 1 s telemetry samples are preserved under `telemetry` in the JSON result file.

### 4.6 CPU / RAM / JVM Heap / Unload (Test F)

| Snapshot | GPU VRAM used (MiB) | ENR RSS (MB) | ENR JVM heap used (MB) | Ollama RSS (MB) | ENR loaded | Ollama loaded |
| --- | --- | --- | --- | --- | --- | --- |
| baseline_idle_both_unloaded | 284 | 10397.7 | 2860.9 | 42.7 | False | False |
| enr_after_api_load_before_inference | 284 | 4160.4 | 2465.2 | 42.1 | True | False |
| enr_after_first_inference | 2617 | 4335.8 | 2497.2 | 42.1 | True | False |
| enr_after_second_inference | 2673 | 4351.7 | 2497.2 | 42.1 | True | False |
| enr_after_2048prompt_inference | 3569 | 5288.3 | 2913.9 | 41.6 | True | False |
| enr_after_unload | 284 | 5170.8 | 2929.9 | 41.6 | False | False |
| enr_after_unload_and_jcmd_gc_run | 284 | 2303.4 | 7.3 | 41.6 | False | False |
| ollama_after_first_inference | 2765 | 2303.4 | 23.3 | 885.4 | False | True |
| ollama_after_second_inference | 2765 | 2303.4 | 23.3 | 891.4 | False | True |
| ollama_after_2048prompt_inference | 2999 | 2303.4 | 23.3 | 889.0 | False | True |
| ollama_after_unload | 284 | 2303.4 | 39.3 | 43.1 | False | False |

- Note: the baseline idle RSS snapshot is high (10.4 GB) because the ENR JVM had already processed the long-context stage in this process and had not returned retained heap/native memory; the diagnostic GC row demonstrates the retained portion is reclaimable. VRAM baseline is 284 MiB (no loaded model).
- ENR API load does not move VRAM until first inference (lazy CUDA upload): after API load before inference VRAM 284 MiB; after first inference 2617 MiB; after one additional tiny inference 2673 MiB (+56 MiB — per-session leak).
- ENR 2048-token prompt lifecycle: VRAM 3569 MiB, RSS 5288.3 MB, heap 2913.9 MB, request TTFT 32.25 s.
- After ENR unload, VRAM returns to 284 MiB (backend context destroy works), but RSS stays 5170.8 MB / heap 2929.9 MB until a diagnostic `jcmd GC.run` drops heap to 7.3 MB and RSS to 2303.4 MB. JVM does not proactively return/reclaim this memory after unload.
- Ollama lifecycle: after first load/inference VRAM 2765 MiB, RSS 885.4 MB; second tiny request leaves VRAM unchanged (2765 MiB); 2048-token prompt reaches 2999 MiB; unload returns VRAM to 284 MiB and RSS to 43.1 MB.
- Controlled ENR lifecycle requests: first native inference TTFT 1.121 s; second warm tiny inference 0.136 s; 2048-token prompt 32.25 s. Ollama equivalents: 2.542 s, 0.031 s, 3.828 s.
- CPU note: ENR active inference showed ~100% of one CPU core alongside 100% GPU utilization (sync/poll cost); Ollama runner used multiple CPU cores during generation. Telemetry CPU percentages for Ollama include process restarts and were not used as an acceptance metric.

### 4.7 Concurrency (Test G)

| Level | Engine | Wall median (s) | Aggregate tok/s median | Eval tokens per rep median | TTFT median (s) | TTFT max (s) | Per-request tok/s median | Failed per rep |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | OLLAMA | 0.262 | 244.4 | 64 | 0.025 | 0.037 | 272.1 | [0, 0] |
| 1 | ENR | 0.918 | 69.7 | 64 | 0.312 | 0.326 | 105.8 | [0, 0] |
| 2 | OLLAMA | 0.532 | 240.5 | 128 | 0.175 | 0.306 | 273.9 | [0, 0] |
| 2 | ENR | 1.753 | 73.0 | 128 | 0.597 | 0.600 | 55.5 | [0, 0] |
| 4 | OLLAMA | 0.989 | 258.9 | 256 | 0.390 | 0.768 | 281.4 | [0, 0] |
| 4 | ENR | 3.436 | 74.5 | 256 | 1.190 | 1.214 | 28.4 | [0, 0] |
| 8 | OLLAMA | 1.926 | 257.5 | 496 | 0.880 | 1.737 | 281.5 | [0, 0] |
| 8 | ENR | 6.877 | 74.5 | 512 | 2.346 | 2.636 | 14.3 | [0, 0] |

- 2 repetitions per level, 64 max tokens per request. ENR had zero protocol failures at all tested levels (1/2/4/8), so "no uncontrolled failures" passes, but ENR throughput does not scale: aggregate throughput stays ~69–75 tok/s (≈3.4× slower than Ollama) and per-request latency/TTFT grows almost linearly with concurrency, indicating serialized GPU execution/device synchronization. Ollama level 8 includes one repetition where one request stopped early at 32 tokens (model stop) while the others generated 64; this does not alter the median aggregate rate materially.

### 4.8 Quality (Test I — 8 objective prompts)

| Prompt | Ollama check | Ollama TTFT (s) | Ollama total (s) | ENR check | ENR TTFT (s) | ENR total (s) |
| --- | --- | --- | --- | --- | --- | --- |
| general | PASS | 0.016 | 0.023 | PASS | 0.230 | 0.242 |
| logic | PASS | 0.019 | 0.028 | PASS | 0.346 | 0.366 |
| math | PASS | 0.014 | 0.017 | PASS | 0.234 | 0.243 |
| java | PASS | 0.017 | 0.325 | PASS | 0.397 | 1.218 |
| debug | PASS | 0.027 | 0.210 | PASS | 0.664 | 1.193 |
| json | PASS | 0.025 | 0.078 | PASS | 0.482 | 0.679 |
| longcontext | PASS | 0.090 | 0.115 | FAIL | 13.701 | 13.773 |
| instruction | PASS | 0.095 | 0.137 | PASS | 0.343 | 0.454 |

- Ollama passed 8/8 checks; ENR passed 7/8. ENR long-context output was `'COBALT-27'` (expected to contain `COBALT-2749`), while Ollama returned `'COBALT-2749'`.
- Both engines produced compilable Java for the `reverse` and `sum` debug tasks (`javac` exit 0, no forbidden `StringBuilder.reverse()`), valid JSON, correct math/logic, and identical 3-item list formatting for the instruction prompt.
- Quality timings also reflect the same performance gap: ENR long-context prompt took 13.77 s vs Ollama 0.115 s.

### 4.9 API and Streaming Comparison

| Engine | GET /api/version median (ms) | GET p95 (ms) | Unknown model status | Unknown model latency (s) | Non-stream /api/chat status | Non-stream latency (s) | /api/generate status | /api/generate latency (s) | Cancellation first chunk (s) | Recovery OK |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OLLAMA | 0.346 | 0.849 | 404 | 0.0031 | 200 | 0.016 | 200 | 0.020 | 0.026 | True |
| ENR | 0.457 | 0.661 | 404 | 0.5923 | 200 | 0.162 | 200 | 0.160 | 0.173 | True |

- Both engines stream NDJSON `/api/chat` with incremental content chunks and a final `done=true` chunk; both accept Ollama-style sampling options. ENR adds routing fields (`backend=ENR_NATIVE`, `routing_reason`) and works with both `/api/chat` and `/api/generate`.
- Both return HTTP 404 for an unknown model, but ENR's 404 path takes ~0.59 s (routing/registry diagnostics) vs ~3 ms for Ollama. Cancellation by closing the connection after the first chunk succeeded and subsequent recovery requests succeeded on both engines.
- ENR native streaming chat does not expose Ollama-equivalent server `eval_duration`/`prompt_eval_duration` fields; token counts and routing metadata are present. This limits server-side observability.

### 4.10 Stability (Test H)

| Engine | Actual duration (s) | Target duration (s) | Requests | Errors | Eval tokens | Outcome | Unload/reload recovery OK |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OLLAMA | 1803 | 1800 | 1903 | 0 | 487168 | completed | True |
| ENR | 340 | 1800 | 136 | 20 | 29928 | aborted after 20 consecutive request failures (persistent unrecoverable errors) | True |

- Ollama: target 1800 s / 30 min; actual 1803.0 s, 1903 requests, 0 errors, 487168 generated tokens; outcome: completed.
- ENR: target 1800 s / 30 min; actual 340.5 s, 136 requests, 20 errors, 29928 generated tokens; outcome: aborted after 20 consecutive request failures (persistent unrecoverable errors). Unload/reload recovery: pre_loaded=True, post_unloaded=False, reload_elapsed_s=1.96, recovery_ok=True, recovery_first_token_s=1.10.
- Ollama sustained continuous load for the full target: 1903 requests, zero errors, 487168 generated tokens (worker recovery after explicit unload succeeded: True).
- ENR failed before the 30-minute target: aborted at 340.5 s after 136 requests / 20 errors; first failure at t≈316.3 s with `Device allocation failed: cuMemAlloc failed: 2`. Telemetry for this stage peaked at ~15,815 MiB VRAM (93%+ of the 16,303 MiB device), matching the accumulation of leaked per-request `FusedSession` KV/scratch allocations. After unload and reload, the recovery request succeeded (True) in 1.96 s load + first-token latency.
- Test H was attempted with the targeted 30-minute duration per engine. The table above reports actual achieved duration and early termination; see raw `H_stability.samples` and telemetry for time series.

### 4.11 Optional Secondary Models

| Model | ENR digest | Ollama test result | ENR load ok | ENR path | ENR fused | ENR ttft128 (s) | ENR gen32 tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| llama3.1:8b | 667b0c1932bc6ffc | 404 HTTP 404: {"error":"model 'llama3.1:8b' not found"} | True | cuda | False | 29.10 | 12.32 |

- `llama3.1:8b`: ENR catalog lists it as native_capable llama Q4_K and ENR loaded it, but Ollama serving returned HTTP 404 `model 'llama3.1:8b' not found` in this environment, so no valid head-to-head comparison exists. ENR ran it via the non-fused per-operation CUDA path (`execution_path=cuda`, `fused=false`) with 128-token prompt TTFT 29.1 s and ~4.55 tok/s on the 64-token request (12.32 tok/s on the 32-token request), and peak telemetry showed ~22.4 GB RSS / ~15.3 GB JVM heap. This is a very poor optional-model path and needs separate remediation.
- Qwen3 14B / DeepSeek optional artifacts were not benchmarked head-to-head: the environment does not provide an equivalent served Ollama artifact for all candidates, and legacy DeepSeek2 (`deepseek-coder-v2:16b-lite-instruct-q4_K_M`) is reported `native_capable=false` by the ENR catalog. They are outside the verified equivalent set for this run.

## 5. Failures and Root-Cause Analysis

1. **Prompt processing/TTFT**: `GpuTransformer.forward()` treats the whole prompt as a loop of single-token decodes; `decodeOne()` calls `cuda.syncDevice()` per token. There is no batched/chunked GPU prefill kernel or async pipeline. This dominates TTFT once tokenization is done, and turns prompt length into serialized kernel launches/syncs. Additionally, BPE tokenization is O(n²) (repeated full-list lowest-rank merge scans with string concatenation), measured at ~2.0 s / 26.4 s / 89.8 s for 1K/4K/8K-token prompts. Together they produce 12.9 s / 94.5 s / 297 s ENR TTFT at 1K/4K/8K tokens vs 0.09–0.71 s for Ollama.
2. **Generation throughput**: ~90–105 tok/s (ENR) versus ~272–282 tok/s (Ollama), with ENR per-token latency rising from ~9.3 ms to ~11.2 ms as context grows. The fused path runs quantized GEMV kernels one token at a time with a device synchronize at the end of every token (`GpuTransformer.java:118-168`), leaving little opportunity for overlap; the measured GPU utilization is high but effective throughput is ~34–38% of Ollama.
3. **Memory overhead/leak**: `GpuTransformer.sessions` retains a `FusedSession` per `KVCache` forever; request sessions are removed from `SessionManager` but not from the transformer map, so device KV/scratch allocations accumulate on every request while the model stays loaded. The controlled test showed +~56 MiB per tiny request and multi-GB growth in longer stages and reached 15,815 MiB during the stability run, triggering `cuMemAlloc failed: 2`; `grow()` additionally doubles capacity and allocates new K/V before freeing old ones, creating a large transient peak. Unloading the model does release CUDA memory (VRAM returns to 284 MiB), but JVM RSS/heap stay high until GC (e.g. RSS ~5.2 GB / heap ~2.9 GB after unload; after diagnostic GC RSS 2.3 GB / heap ~7 MB).
4. **Forced-stop robustness**: during an aborted 8K pre-screen, forcing model unload while the request tokenizer thread was still active let a later request path reuse stale native pointers on a re-initialized backend; CUDA error 700 ("illegal address") poisoned the process and subsequent `cuCtxCreate` calls failed with 700 until process restart. The benchmark was recovered with an identical-build process restart and clean reruns; this incident is preserved in `bench_results_poisoned_state.json` and is also the source of the tokenizer-only timing evidence (the poisoned run failed immediately after tokenization with `cuCtxCreate failed: 700`).
5. **Template/observability discrepancies**: ENR's structural Llama-3 template omits the date/system prelude emitted by Ollama's GGUF Jinja template (15-token offset), and ENR native chat omits server timing durations. These are secondary but matter for SDK compatibility and reproducible prompt comparisons.

### Recommended engineering priorities (not implemented here; benchmark was read-only)

1. Implement batched/chunked GPU prefill (process prompt tokens in parallel blocks on device, remove per-token sync) and overlap transfer/compute; target prompt processing comparable to Ollama (≥90%).
2. Replace the O(n²) BPE merge loop with a standard rank-priority/heap BPE merge (or native tokenizer) and arm request timeouts before tokenization; target linear/near-linear tokenization and 16K/32K/131K feasibility.
3. Fix session lifecycle: evict `FusedSession` and free its device KV/scratch when the Java session is removed/unloaded; avoid allocating full doubled capacity before freeing old KV; consider a bounded session pool/arena and explicit release API.
4. Reduce resident memory and lazy-load lifecycle cost: release host-side model buffers after upload or avoid duplicate dequantized/materialized weights; encourage GC/return heap to OS on unload; align model-load/API semantics with first-token readiness.
5. Harden forced unload/concurrent cancellation: prevent stale native pointers, check cancellation during prefill and before each token, cancel tokenization if client disconnects, and avoid poisoning the process CUDA context.
6. Improve API parity: include `prompt_eval_duration`/`eval_duration` in native streaming responses, align chat template/date handling with the GGUF model template, and speed up unknown-model routing/error path.

## 6. Acceptance Matrix

| Criterion | Measured evidence | Status | Notes |
| --- | --- | --- | --- |
| Throughput ≥90% of Ollama | ENR 33.1–38.2% of Ollama across 32–1024 tokens | FAIL | ENR ~33–38% of Ollama throughput |
| TTFT ≤110% of Ollama | ENR/Ollama TTFT ratio 16.9×–107.4× | FAIL | All sizes far exceed 1.1× |
| Prompt processing ≥90% of Ollama | ENR client prompt tok/s ~62–109 vs Ollama ~2,733–6,756 (and server ~7,063–19,063) | FAIL | Prompt path is token-by-token with per-token sync and quadratic tokenizer |
| Memory no unexplained overhead | Single ENR request VRAM ~2,617 MiB vs Ollama ~2,765 MiB (comparable), but ENR leaks ~56 MiB/tiny request; telemetry peaked 8,349–8,967 MiB; RSS retained 5.2 GB after unload until GC | FAIL | Unexplained per-request GPU leak and host-memory retention |
| GPU execution correct | All reported ENR requests: backend=ENR_NATIVE, execution_path=fused_cuda; GPU util up to 100% | PASS (with caveat) | Actual GPU execution verified; efficiency and memory management fail separately |
| Stability zero crashes | ENR: 136 requests, 20 errors (CUDA OOM `cuMemAlloc failed: 2`), duration 340 s / 1800 s target, process stayed alive and reload recovery=True; Ollama: 0 errors over 1803 s | FAIL | No process crash, but ENR cannot sustain the target stability window due to GPU memory accumulation; see §4.10 |
| Quality equivalent or better | Ollama 8/8, ENR 7/8 objective checks; ENR long-context fact answer truncated (`COBALT-27`) | FAIL | Equivalent on 7/8; one long-context fact failure |
| Streaming correct | NDJSON streaming, incremental tokens, final done, cancellation/recovery, /api/generate all work on both | PASS | ENR lacks server timing durations / template parity |
| Concurrency no uncontrolled failures | 0 protocol failures for ENR levels 1/2/4/8; aggregate throughput flat ~69–75 tok/s (serialized) | PASS (failures) / FAIL (scaling) | No uncontrolled failures, but ~3.4× lower aggregate throughput and linear latency growth |

## 7. Final Decision

**FAIL** for replacing Ollama as the primary local inference runtime for `llama3.2:3b` on this host in its current form.

- Native CUDA execution works on the identical GGUF artifact; GPU utilization is real (up to 100%).
- However, throughput is ~33–38% of Ollama, TTFT/prompt processing is orders of magnitude worse at realistic prompt sizes, long context is non-viable (8K ≈ 297 s; 16K/32K not completable within budget), concurrency serializes, and there is a per-request GPU KV/scratch leak plus host-memory retention. Stability at the requested 30-minute scale fails for ENR (and the quality parity is 7/8 vs 8/8, with the long-context fact truncated).
- ENR should not replace Ollama as the default local runtime until the root causes in §5 are fixed and the acceptance matrix is re-run.

## 8. Limitations, Incidents, and Verification Notes

- **Stability duration:** ENR was attempted at the 1800 s target but aborted at 340.5 s after 20 consecutive `cuMemAlloc failed: 2` CUDA OOM errors (136 requests, peak VRAM 15,815 MiB); Ollama completed the full 1800 s with 0 errors (1,903 requests). ENR recovery after unload/reload succeeded.
- **Long context scope:** ENR completed 1K/4K/8K; 16K/32K were not executed after the measured 8K runtime (~297 s) and measured tokenizer scaling made them infeasible within the benchmark budget. Ollama 16K/32K reference results were measured.
- **Process restart incident:** after the aborted 8K pre-screen forced stop poisoned the CUDA process context, the ENR process was restarted using the identical command/config/model to recover a clean runtime for remaining tests. No source, configuration, model or system files were modified. Primary B (TTFT) and C (generation) data were collected before the poisoning; A, D, G, I, API, secondary, memory and stability data were collected after restart on the same build.
- **Template mismatch:** prompt messages/options were matched, but rendered prompt token counts differ by ~15 tokens due to Ollama GGUF Jinja date/system prelude vs ENR structural Llama-3 template; this slightly favors ENR prompt workload and is disclosed.
- **Forced-stop observation:** the forced-stop/poisoning behavior is a robustness finding; subsequent valid tests avoid forced unload while requests are active.

## 9. Reproduction and Raw Data

- Raw JSON: `/home/petr/git/enr-221126/ENR_OLLAMA_BENCHMARK_RESULTS.json`
- Normalized CSV: `/home/petr/git/enr-221126/ENR_OLLAMA_BENCHMARK_RESULTS.csv`
- Harness and auxiliary scripts: `/tmp/opencode/run_benchmark.py`, `/tmp/opencode/memory_test.py`, `/tmp/opencode/ollama_longctx_extra.py`, `/tmp/opencode/make_outputs.py`, `/tmp/opencode/build_report.py`
- Aborted pre-screen evidence: `/tmp/opencode/bench_results_poisoned_state.json`

Minimal manual reproduction (keep model state isolated):
```bash
# 1) ensure only ENR native model is loaded (Ollama unloaded), then observe TTFT
curl -s -X POST http://127.0.0.1:28780/api/v1/models/start -H 'Content-Type: application/json' \
  -d '{"id":"llama3.2:3b","backend":"cuda"}'
curl -sN http://127.0.0.1:28780/api/chat -H 'Content-Type: application/json' \
  -d '{"model":"llama3.2:3b","stream":true,"messages":[{"role":"user","content":"Count upward from 1, one number per line, without stopping."}],"options":{"temperature":0,"seed":42,"top_p":0.9,"top_k":40,"num_predict":128,"num_ctx":4096,"repeat_penalty":1.0}}'
# 2) compare Ollama after stopping ENR model (load Ollama via /api/chat)
```

**Implementation status: MEASURED / REPORTED (benchmark only); no ENR source or configuration modified.**
