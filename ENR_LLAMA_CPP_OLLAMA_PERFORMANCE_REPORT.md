# ENR — Three-Way Performance, Memory, Concurrency and Lifecycle Report

**Date:** 19 December 2026  
**Repository:** `/home/petr/git/enr-221126` (branch `master`, Git HEAD `c7904bc0e4c18c5a515b6eef7a373021c34173c4`)  
**Reference llama.cpp:** local source `/home/petr/git/llama.cpp`, commit `eb25b7263e1604b4382295563f5a924002d6f87c`, build 10618, out-of-source CUDA 13.2 build at `/tmp/opencode/llama-cuda-build` (source untouched)  
**Reference Ollama:** production service `0.40.16` on port 11434, model `llama3.2:3b`, runner `llama.cpp 0.9.0-dev` commit `6c01da627`  
**Model (all engines):** `Llama-3.2-3B-Instruct-Q4_K_M.gguf`, SHA-256 `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`, 2,019,377,376 bytes  
**Hardware:** NVIDIA GeForce RTX 5070 Ti (16,303 MiB reported; 15,841 MiB CUDA-visible), driver 595.112.07, 2× AMD EPYC 7302 (64 logical CPUs), 121 GiB RAM, no other active GPU workloads (GPU idle baseline ~1259 MiB).  
**Raw evidence:** `/tmp/opencode/threeway_2026-12-19/raw/` and `logs/` (copy: `ENR_LLAMA_CPP_OLLAMA_EVIDENCE_2026-12-19/`)

All measurements are greedy (`temperature=0, top_p=1, top_k=0, repeat_penalty=1, seed=42`), with engines isolated on separate ports and only one engine active at a time (isolated ENR server port 28793, isolated llama-server port 28794, Ollama production service 11434 unchanged). No concurrent benchmarks were run across engines.

## 1. Performance Verdict Summary

| Dimension | ENR | llama.cpp | Ollama | Verdict |
|---|---|---|---|---|
| API prefill throughput (32–32K) | 2,139–12,326 tok/s | 3,876–14,368 tok/s | 393–11,069 tok/s | ENR 0.55–0.88× llama.cpp; ENR beats Ollama 1.03–5.44× up to 4K, then 0.69–0.85× at 8K–32K |
| API decode throughput, engine (32–1024 gen) | 227–260 tok/s | 209–211 tok/s | 259–265 tok/s | ENR ≈ Ollama at 32 tokens; 2.6–12.2% slower at 128–1024; ENR 1.09–1.24× faster than llama-server API |
| Engine-level llama-bench vs ENR direct | prefill 2,139–12,717; decode 223–251 | prefill 4,486–14,813; decode 296–303 | no equivalent direct engine tool | ENR 0.48–0.86× llama-bench prefill, 0.75–0.83× llama-bench pure decode (ENR includes per-token argmax; llama-bench uses random-token no-sampler decode) |
| Concurrency 1→8 (20 req/level, 32 gen tokens) | aggregate ~218–236 tok/s flat | 189→342 tok/s scaling | 224–239 tok/s flat | ENR per-model GPU lock serializes work; 0 errors, p95 latency rises to 1,241 ms at 8 |
| Memory (GPU loaded / after unload) | 3,537 / 1,487 MiB | 8,027 / 1,259 MiB | 8,369 / 1,274 MiB | ENR lazy KV uses less at load but allocates F32 KV on demand up to 11,993 MiB at 32K prefill |
| 100 lifecycle cycles | 100/100; load 2,875 ms, unload 198 ms; 0 MiB drift | 100/100; start 1,284 ms, stop 264 ms; 0 MiB drift | 100/100; load 3,335 ms, unload 653 ms (incl. 400 ms harness wait); checkpoints 1,259–1,279 MiB (20 MiB range) | ENR functionally stable; no leak; retained shared CUDA context ~228 MiB |
| 30-minute sustained stability per engine | 3,409/3,409 ok; 257.9 decode tok/s; GPU flat 3,543 MiB; reload PASS | 2,816/2,816 ok; 212.5 decode tok/s; GPU flat 8,031 MiB; reload PASS | 3,454/3,454 ok; 266.3 decode tok/s; GPU flat 8,373 MiB; reload PASS | **PASS** — 9,679/9,679 requests, 0 errors across 3×30-minute isolated runs |

## 2. Benchmark Configuration and Measurement Definitions

### 2.1 Engine configurations

| Setting | ENR Native | llama.cpp server | Ollama |
|---|---|---|---|
| Model file | same `.gguf` path | same `.gguf` path | same blob, byte-identical SHA-256 (via `llama3.2:3b`) |
| Backend | CUDA fused path, `allow_cuda_fallback=false`, `provider_mode=ENR_NATIVE` | CUDA 13.2 custom build, `-ngl 99` | production GPU runner (full offload) |
| Context | model `max_seq_len=131072`; lazy dynamic KV | `-c 40960` | `num_ctx=40960` (raw API options), production service defaults unchanged |
| KV type | F32 dynamic | F16 (`-ctk f16 -ctv f16` default; `-kvu` unified KV) | F16 runner default, not configurable through API |
| Batch / micro-batch | prefill chunk capped at 2048; decode 1 token | `-b 2048 -ub 512` | bundled runner defaults (not exposed) |
| Parallel slots | ENR max concurrent sessions 64 config; one per-model GPU lock | `-np 8` | production default; requests serialize per model |
| Flash attention | fused MMA multiwarp prefill + warp decode | `-fa auto` | bundled default |
| Other | `enable_metrics=true`, `llama3_chat_date=off`, `max_concurrent_sessions=64` | `--metrics --no-webui --fit off --alias llama3.2-3b`; prompt cache disabled per request | `cache_prompt:false` in API options; service unchanged |

### 2.2 Prompt and cache-control protocol

- **Raw completion parity:** ENR raw API prompt text prepends literal `<|begin_of_text|>`; llama-server `/completion` and Ollama `/api/generate` with `raw=true` add BOS automatically. Prompt token counts were verified equal for every prefill/decode prompt (`targetTokens+1`, e.g. 128 target → 129 reported including BOS).
- **Prefill:** `max_tokens=1` in all engines; llama-server `cache_prompt=false`; ENR creates a fresh request/session per request; Ollama model is explicitly unloaded before every prefill request because Ollama still reused a prompt prefix (`prompt_eval_cached_count=14` observed) despite `cache_prompt:false`. This means Ollama's client wall time for prefill includes reload (~3.3–3.8 s) while its engine `prompt_eval_duration` excludes load; both are reported separately.
- **Decode:** unique `DecodeCase` prefix per request defeats prefix caches; `generated_tokens` fixed at 32/128/256/512/1024; completion excludes EOS for gen−1 token time (fair comparison of decode steps). Engine throughput uses `generated_tokens − 1` divided by server decode duration so the initial prefill/empty decode artifact is excluded; wall throughput uses all generated tokens divided by client wall time.
- **Engine-level:** llama-bench `-p 32,128,512,1024,2048,4096,8192,16384,32768 -n 0` prefill and `-p 0 -n 32,128,256,512,1024` decode, `-ngl 99 -b 2048 -ub 512 -t 32 -fa auto`, using the same GGUF; ENR direct via `EnrEngineBench` using `EnrRuntime` CUDA fused, fresh session per case with explicit `releaseSession`, greedy sampler and per-token argmax on CPU. llama-bench `test_gen` uses random token values without a sampler; the comparison is engine ceiling vs ENR end-to-end runtime.
- **Ollama engine-level:** Ollama exposes no standalone engine benchmark CLI equivalent; llama-bench on the same bundled-runtime model is used as the llama.cpp engine reference, and Ollama results are API-level only. This is a documented tooling gap, not a fabricated comparison.

## 3. Prefill Performance

### 3.1 API-level prefill (median engine prefill throughput, tok/s)

Prompt tokens reported = target +1 including BOS. Repetitions: 5 for 32/128/512, 3 for 1024/2048, 2 for 4096/8192/16384/32768. Raw timestamps: `2026-12-19T10:09:41.708+01:00` to `2026-12-19T10:14:39.379+01:00`.

| Target prompt tokens | ENR tok/s (p95) | llama.cpp tok/s (p95) | Ollama tok/s (p95) | ENR/llama | ENR/Ollama | ENR prefill ms | llama prefill ms | Ollama prefill ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 2,138.8 (2,146.5) | 3,875.5 (3,956.4) | 393.1 (393.2) | 0.55 | 5.44 | 15.43 | 8.52 | 83.95 |
| 128 | 5,747.6 (5,776.5) | 8,593.1 (8,612.1) | 1,396.0 (1,428.9) | 0.67 | 4.12 | 22.44 | 15.01 | 92.41 |
| 512 | 10,291.1 (10,347.8) | 12,878.1 (12,896.9) | 4,444.4 (4,495.8) | 0.80 | 2.32 | 49.85 | 39.84 | 115.43 |
| 1024 | 12,326.3 (12,376.8) | 13,968.6 (13,990.3) | 6,400.4 (6,686.9) | 0.88 | 1.93 | 83.16 | 73.38 | 160.15 |
| 2048 | 11,806.0 (11,827.0) | 14,367.7 (14,390.7) | 8,638.0 (8,711.9) | 0.82 | 1.37 | 173.56 | 142.61 | 237.21 |
| 4096 | 10,918.6 (11,060.8) | 13,727.6 (13,940.0) | 10,638.3 (10,750.4) | 0.80 | 1.03 | 375.30 | 298.52 | 385.16 |
| 8192 | 9,458.8 (9,463.2) | 12,453.7 (12,454.7) | 11,069.4 (11,096.1) | 0.76 | 0.85 | 866.18 | 657.88 | 740.15 |
| 16384 | 7,184.0 (7,198.2) | 10,019.2 (10,019.5) | 9,882.1 (9,891.7) | 0.72 | 0.73 | 2,280.76 | 1,635.36 | 1,658.05 |
| 32768 | 4,664.5 (4,666.6) | 6,778.2 (6,780.3) | 6,760.2 (6,771.9) | 0.69 | 0.69 | 7,025.21 | 4,834.48 | 4,847.33 |

**Client wall latency (median ms) and caveat:**

| Target tokens | ENR wall ms | llama wall ms | Ollama wall ms |
|---:|---:|---:|---:|
| 32 | 17.5 | 17.2 | 3,690.7 |
| 128 | 25.3 | 28.8 | 3,429.0 |
| 512 | 54.3 | 84.5 | 3,608.9 |
| 1024 | 89.0 | 159.6 | 3,776.6 |
| 2048 | 183.1 | 308.0 | 3,747.4 |
| 4096 | 394.4 | 552.8 | 3,884.0 |
| 8192 | 895.2 | 1,148.7 | 4,349.1 |
| 16384 | 2,335.3 | 2,614.9 | 5,173.0 |
| 32768 | 7,125.8 | 6,965.1 | 8,617.7 |

- Ollama client wall includes deliberate model reload (~3.3–3.8 s) before every prefill request due to prefix-cache isolation; its engine `prompt_eval` latency in the first table is the valid prefill compute comparison.
- llama-server client wall exceeds server `prompt_ms` by an amount that grows with prompt length (e.g. ~2.1 s at 32,769 prompt tokens), reflecting tokenization/HTTP/server work outside `prompt_ms`; ENR reports `tokenization_ms` separately (76 ms at 32K) and its wall tracks engine prefill + tokenization closely.
- At 32,768 prompt tokens, ENR engine prefill is 0.69× llama.cpp and 0.69× Ollama; ENR client wall is 7,125.8 ms vs llama 6,965.1 ms (near parity end-to-end) and Ollama 8,617.7 ms (including reload).

### 3.2 Engine-level prefill

| Prompt tokens | llama-bench avg tok/s (stddev) | ENR direct median tok/s | ENR/llama |
|---:|---:|---:|---:|
| 32 | 4,485.9 (1,905.3) | 2,139.1 | 0.48 |
| 128 | 9,870.4 (1,681.3) | 6,899.8 | 0.70 |
| 512 | 13,779.3 (1,775.6) | 11,210.6 | 0.81 |
| 1024 | 14,813.0 (29.9) | 12,717.5 | 0.86 |
| 2048 | 14,640.7 (213.6) | 12,441.0 | 0.85 |
| 4096 | 13,971.7 (31.9) | 11,377.1 | 0.81 |
| 8192 | 12,410.6 (12.8) | 9,734.6 | 0.78 |
| 16384 | 10,011.3 (30.4) | 7,348.0 | 0.73 |
| 32768 | 6,781.2 (6.2) | 4,714.6 | 0.70 |

Engine-level results closely match API-level ratios (llama.cpp +16–25% over ENR at 512–32K; ENR direct is slightly below ENR API because direct harness computes argmax per token and includes Java runtime measurement boundaries). Low-length llama-bench throughput has high variance (`samples_ts` 2,286/5,580/5,592 at 32 tokens; one cold sample), so 32-token comparisons are unstable; 1024+ samples are tight.

## 4. Decode Performance

### 4.1 API-level decode (median tok/s, 32–1024 generated tokens)

Engine tok/s = `(generated_tokens − 1) / server decode_ms`; wall tok/s = `generated_tokens / client wall_ms`. Raw timestamps and rows in `raw/prefill_decode_raw.json`; decode payloads use unique prefixes to defeat prompt caching.

| Generated tokens | ENR engine tok/s | llama engine tok/s | Ollama engine tok/s | ENR wall tok/s | llama wall tok/s | Ollama wall tok/s | ENR decode ms | llama decode ms | Ollama decode ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 260.5 | 210.4 | 261.4 | 225.8 | 190.3 | 230.8 | 119.0 | 147.3 | 118.6 |
| 128 | 258.0 | 211.4 | 264.9 | 246.4 | 205.0 | 253.7 | 492.3 | 600.7 | 479.4 |
| 256 | 257.3 | 211.1 | 265.1 | 249.4 | 205.7 | 259.0 | 991.2 | 1,208.1 | 962.0 |
| 512 | 235.3 | 210.6 | 263.2 | 228.9 | 206.2 | 256.3 | 2,171.3 | 2,425.9 | 1,941.8 |
| 1024 | 227.4 | 209.2 | 258.9 | 223.6 | 205.0 | 255.3 | 4,498.9 | 4,890.9 | 3,950.9 |

- ENR and Ollama are close at 32 generated tokens (260.5 vs 261.4 tok/s, 0.4% difference); Ollama is 2.6% faster at 128, 3.0% at 256, 11.8% at 512, and 13.9% at 1024. ENR's decode throughput degrades 12.7% from 32 to 1024 tokens as KV context grows; Ollama degrades only 0.9%.
- ENR engine decode is 1.09–1.24× faster than llama-server `/completion` (209–211 tok/s) across all lengths. llama-server API decode is ~30% below llama-bench pure decode (296–303 tok/s), indicating API/server sampling/overhead; thus comparisons must keep engine-level and API-level measurements separate.
- Client wall latency (median) for 1024 tokens: ENR 4,579.7 ms, llama 4,994.1 ms, Ollama 4,011.1 ms. At 32 tokens: ENR 141.7 ms, llama 168.2 ms, Ollama 138.7 ms.

### 4.2 Engine-level decode

| Generated tokens | llama-bench avg tok/s (stddev) | ENR direct median tok/s | ENR/llama |
|---:|---:|---:|---:|
| 32 | 301.3 (6.2) | 250.7 | 0.83 |
| 128 | 302.2 (3.1) | 246.7 | 0.82 |
| 256 | 303.4 (1.8) | 240.1 | 0.79 |
| 512 | 300.4 (1.4) | 244.3 | 0.81 |
| 1024 | 296.5 (0.6) | 222.7 | 0.75 |

ENR direct decode includes per-token argmax over 128,256 logits and Java/CUDA sync per token; llama-bench `tg` uses random token values and no sampler. The 0.75–0.83 ratio is therefore an upper bound on pure-kernel gap; no pure ENR kernel-only decode benchmark without argmax was executed in this audit.

## 5. Concurrency

20 requests per level at concurrency 1, 2, 4, 8, 32 generated tokens per request, unique prompt prefixes, barrier-synchronized start. Raw timestamps: `2026-12-19T10:38:25.438+01:00` to `2026-12-19T10:39:13.478+01:00`.

| Engine | Concurrency | Success/Total | Aggregate gen tok/s | Per-request decode tok/s (median) | TTFT median ms | Latency median / p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| ENR | 1 | 20/20 | 225.5 | 266.4 | 16.7 | 136.9 / 154.2 |
| ENR | 2 | 20/20 | 221.5 | 119.7 | 18.8 | 287.7 / 297.4 |
| ENR | 4 | 20/20 | 236.1 | 64.4 | 32.0 | 540.7 / 566.3 |
| ENR | 8 | 20/20 | 218.3 | 29.2 | 59.9 | 1,163.3 / 1,241.3 |
| llama.cpp | 1 | 20/20 | 188.7 | 211.7 | 8.8 | 167.0 / 185.3 |
| llama.cpp | 2 | 20/20 | 253.3 | 160.8 | 12.5 | 251.6 / 262.6 |
| llama.cpp | 4 | 20/20 | 318.2 | 103.5 | 19.0 | 405.7 / 411.1 |
| llama.cpp | 8 | 20/20 | 342.4 | 63.5 | 30.2 | 632.0 / 741.6 |
| Ollama | 1 | 20/20 | 223.9 | 261.4 | 8.0 | 138.4 / 148.0 |
| Ollama | 2 | 20/20 | 236.6 | 268.8 | 7.7 | 266.7 / 282.0 |
| Ollama | 4 | 20/20 | 239.4 | 270.2 | 7.9 | 530.9 / 544.1 |
| Ollama | 8 | 20/20 | 232.3 | 263.4 | 7.8 | 1,081.4 / 1,110.6 |

- All three engines completed 20/20 requests with zero errors at every level.
- **ENR:** aggregate throughput is flat (~218–236 tok/s) at all concurrency levels; individual request latency scales with concurrency (p95 154 → 1,241 ms at 8) because `GpuTransformer.gpuLock` serializes forward passes per model. ENR has no continuous batching across requests; each request serializes on the shared GPU lock while context/session state is isolated.
- **llama.cpp:** aggregate throughput rises from 189 tok/s at 1 to 342 tok/s at 8 (1.81×) through server parallel slots/continuous batching; p95 742 ms at 8, best latency among the three.
- **Ollama:** aggregate throughput stays ~224–239 tok/s with excellent TTFT (~8 ms) and p95 1,111 ms at 8; its `eval_duration` excludes inter-token scheduling waits, so aggregate client wall throughput is the meaningful comparison.
- **Shared-session check:** the isolated HTTP benchmark attempted a precreated `audit-shared-session`; ENR HTTP API returned `400 INVALID_REQUEST: Session not found: audit-shared-session` for both requests because ENR has no HTTP endpoint to create a session (sessions are created via runtime/session API). An in-process `EnrSharedSession` test using `EnrRuntime.createSession()` ran two concurrent infer calls on one session: both returned 8 tokens with 7 prompt tokens, `live_sessions=1`, `context_length=30`, total wait `wall_ms=123` (`raw/enr_shared_session.json`). HTTP shared-session concurrency is therefore **NOT VERIFIED over HTTP**; in-process runtime shared session verified functionally.

## 6. Memory, KV Cache and Lifecycle

### 6.1 Loaded and unload GPU memory

GPU baseline idle = 1,259 MiB (desktop/other fixed processes). Measured per-engine after isolated load/unload. Raw timestamps: `2026-12-19T10:40:01.323+01:00` to `2026-12-19T10:57:48.718+01:00`.

| Engine | Idle baseline MiB | Loaded GPU MiB | Delta vs idle MiB | After unload GPU MiB | Residual vs idle MiB | Loaded process RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| ENR | 1,259 | 3,537 | 2,278 | 1,487 | +228 (shared CUDA context retained until JVM exit) | 3,005.6 (EnrBenchServer JVM) |
| llama.cpp | 1,259 | 8,027 | 6,768 | 1,259 | 0 | 871.2 (llama-server) |
| Ollama | 1,259 | 8,369 | 7,110 | 1,274 | +15 (runner unload after wait) | not measured (harness grep pattern did not match Ollama runner process; NOT VERIFIED) |

ENR loads only weights plus runtime/shared context lazily and allocates KV per session on demand; llama-server and Ollama allocate fixed 40,960-token KV at load (~4.5 GiB F16 KV + weights + compute buffers), explaining the ~4.5–4.8 GiB loaded-memory difference.

### 6.2 Context-length prefill peak GPU delta

Each engine processed 4K, 8K, 16K, 32K prompts (target + BOS). For ENR, session KV grows dynamically and was released after each request (peak measured during request); llama.cpp/Ollama preallocate fixed 40,960-token KV at load, so their delta during prefill is only scratch/activation memory. Nominal KV sizes are calculated from 28 layers × 8 KV heads × 128 head_dim × 2 (K+V) = 57,344 values/token: F16 = 112 KiB/token, F32 = 224 KiB/token.

| Context tokens | Nominal KV F16 MiB | Nominal KV F32 MiB | ENR peak MiB (delta vs loaded) | Ollama peak MiB (delta) | llama peak MiB (delta) | ENR prefill ms | llama prefill ms | Ollama prefill ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 448 | 896 | 4,937 (+1,400) | 8,389 (+20) | 8,035 (+8) | 368.6 | 310.9 | 348.9 |
| 8,192 | 896 | 1,792 | 5,945 (+2,408) | 8,391 (+22) | 8,035 (+8) | 865.2 | 656.5 | 644.7 |
| 16,384 | 1,792 | 3,584 | 7,961 (+4,424) | 8,393 (+24) | 8,035 (+8) | 2,258.5 | 1,634.8 | 1,572.4 |
| 32,768 | 3,584 | 7,168 | 11,993 (+8,456) | 8,395 (+26) | 8,035 (+8) | 6,985.6 | 4,825.3 | 4,759.1 |

- ENR's dynamic F32 KV plus prefill activations/scaling buffers produce peak deltas that track the F32 KV nominal size plus ~0.5–1.3 GiB of activation/scratch (e.g. at 32K: 7,168 nominal + ~1,288 overhead = 8,456 MiB). ENR stays under 12 GiB GPU total at 32K (16.3 GiB card), but headroom is smaller than llama.cpp/Ollama because their fixed F16 allocation is already counted in loaded memory.
- 512-token decode memory peaks: ENR 3,711 MiB (+174 over loaded; ~112 MiB F32 KV for 512 tokens + activations), llama 8,037 (+10), Ollama 8,399 (+30).

### 6.3 100 load/unload cycles per engine

Cycle definitions: ENR = `/api/v1/models/load` and `/unload` in the same isolated server process; llama.cpp = stop/start of `llama-server` process; Ollama = first `/api/generate` request after unload loads model, then `keep_alive=0` unload waits for `/api/ps` empty. `unload_ms` for Ollama includes the harness's fixed 0.4 s post-unload settle wait. Checkpoints every 10 cycles plus cycle 1.

| Engine | Cycles ok/total | Load median ms (p95) | Unload median ms (p95) | First-infer median ms | After-cycle GPU range MiB | Checkpoint GPU range MiB | Max drift | Functional validation |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| ENR | 100/100 | 2,875.0 (3,132.0) | 197.9 (224.2) | 17.9 | 1,487 only | 1,487 only | 0 MiB | 100/100 HTTP 200, ≥1 token, unload 200 |
| llama.cpp | 100/100 | 1,284.2 (1,443.6) | 264.2 (273.5) | 22.8 | 1,259 only | 1,259 only | 0 MiB | 100/100 start 200, ≥1 token, stop clean |
| Ollama | 100/100 | 3,335.2 (3,617.1) | 653.3 (683.1) | 3,335.1 (includes load) | 1,259 / 1,275 / 1,289 / 1,487 | 1,259–1,279 | 20 MiB at checkpoints (228 MiB transient immediate-read max) | Manual verification: 100/100 first infer HTTP 200 + ≥1 token + unload 200; raw `ok` field false due harness missing `load_status` field for Ollama, not a runtime failure |

- ENR and llama.cpp show zero GPU memory drift across 100 cycles; ENR's constant 1,487 MiB after unload reflects the process-wide shared CUDA context + driver baseline retained for reload even after model unload (vs 1,259 baseline before ENR process start). Model load/unload itself leaves the same 1,487 MiB every cycle.
- Ollama's checkpoint memory stays 1,259–1,279 MiB (20 MiB spread) with no monotonic growth; immediate post-cycle snapshot occasionally observed 1,487 MiB (55/100 cycles), consistent with asynchronous runner process teardown after `/api/ps` reports empty. This is a reference-engine observation, not an ENR defect.
- Reload after unload was verified functionally for all engines in the memory phase (ENR unload → load → infer; llama stop → start → infer; Ollama unload → infer). Full reload details are in `raw/lifecycle_memory_raw.json`.

## 7. Sustained Stability

**Run:** 30 minutes (1,800 s) per engine, sequential with GPU isolation; started `2026-12-19T11:27:29.627+01:00`, finished `2026-12-19T12:58:05.374+01:00` (total wall ~90.6 minutes). Each engine received continuous blocking raw requests (`max_tokens=128`, greedy) from the 128-entry stability prompt set with a unique `Sustained{idx}:` prefix to defeat prompt caches; the model was loaded once per engine, then a full unload/reload check was executed after each run. GPU memory was sampled every 10 requests. Raw evidence: `raw/sustained_30min_raw.json`, `raw/sustained_30min_requests.csv`, `telemetry/sustained_30min_telemetry.csv`, `logs/sustained_30min.log`; a preliminary 5-minute run is preserved separately as `raw/sustained_5min_raw.json`.

| Engine | Actual duration s | Requests success/total | Failures | Median wall ms | p95 wall ms | Median decode tok/s | Median prefill ms | GPU memory min/max MiB | Reload check |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ENR | 1,800.429 | **3,409 / 3,409** | 0 | 518.8 | 534.9 | 257.9 | 16.96 | 3,543 / 3,543 | **PASS** — unload 200, load 200 (3,613 ms), first infer 200 (4 tokens, 27.3 ms); GPU after unload 1,487 MiB |
| llama.cpp | 1,800.415 | **2,816 / 2,816** | 0 | 628.0 | 643.4 | 212.5 | 10.96 | 8,031 / 8,031 | **PASS** — process restart 1,376 ms, first infer 200 (4 tokens, 48.0 ms); GPU after unload 1,259 MiB |
| Ollama | 1,800.224 | **3,454 / 3,454** | 0 | 505.6 | 531.4 | 266.3 | 10.08 | 8,373 / 8,373 | **PASS** — unload → reload first infer 200 (4 tokens, 3,607.6 ms); GPU after unload 1,259 MiB |

- **All 9,679 requests over the three 30-minute runs succeeded (HTTP 200, non-zero generated tokens, no errors)**: ENR 3,409, llama.cpp 2,816, Ollama 3,454. Throughput ordering matches the short decode benchmarks: Ollama 266.3 > ENR 257.9 > llama-server 212.5 median decode tok/s, with Ollama p95 wall 531.4 ms just below ENR 534.9 ms (llama 643.4 ms).
- **Memory stability:** GPU memory was exactly constant during each sustained run (ENR 3,543 MiB, llama 8,031 MiB, Ollama 8,373 MiB; zero spread across 282–346 samples), and each engine passed post-run unload/reload with successful inference. The preliminary 5-minute run likewise had 568/568 ENR, 470/470 llama.cpp and 568/568 Ollama successes with zero failures and reload pass.
- **Throughput note:** sustained requests use 128 generated tokens per request; ENR wall/decode values are consistent with the decode benchmark and show no degradation over 30 minutes. Ollama's engine `eval_duration` again excludes inter-request/HTTP scheduling, while client wall/decode medians are compared here.

## 8. Profiling and Bottleneck Analysis

### 8.1 Tooling availability

- `nsys` and `ncu` (Nsight Systems / Nsight Compute) are **not installed** on this host (`which nsys ncu` returned none); hardware-counter metrics (SM occupancy, register spills, shared-memory bank conflicts, per-kernel stall reasons) were **NOT VERIFIED**.
- Available profiling: ENR optional internal CUDA-event kernel profiler (`CudaBackend.beginKernelProfile/endKernelProfile`) aggregated per kernel name with call counts, kernel time and host launch time; llama.cpp `llama-bench` engine timings; API-level client wall vs server timings; GPU telemetry snapshots.

### 8.2 ENR direct kernel profile (`raw/enr_profile.json`)

Warmup 64 tokens discarded; `prompt_len`/`gen_len` direct `EnrRuntime`/`GpuTransformer` calls; times include host-side argmax and Java orchestration around native calls.

| Case | Total kernel calls | Wall prefill ms | Wall decode ms | Sum kernel ms | Sum host launch ms | Top kernels by kernel time (calls / ms / host ms) |
|---|---:|---:|---:|---:|---:|---|
| Prefill 512 | 647 | 51.17 | 2.45 | 41.41 | 4.23 | `gemm_q4_k_mmq_mma` 168 / 26.12 / 1.08; `gemm_q6_k_mmq_mma` 28 / 7.97 / 0.17; `attention_prefill_mma_mw` 28 / 2.21 / 0.21; `silu_mul` 28 / 1.25 / 0.18; `quantize_x_mmq_q8_1` 196 / 1.17 / 1.17 |
| Prefill 2048 | 647 | 164.21 | 0.43 | 156.80 | 3.74 | `gemm_q4_k_mmq_mma` 168 / 92.72 / 0.97; `gemm_q6_k_mmq_mma` 28 / 23.36 / 0.19; `attention_prefill_mma_mw` 28 / 19.38 / 0.20; `silu_mul` 28 / 7.07 / 0.16; `quantize_x_mmq_q8_1` 196 / 5.93 / 1.07 |
| Decode 128 tokens after 44-token prompt | 26,119 | 18.51 | 637.49 | 531.03 | 94.43 | `gate_up_silu_q4_k` 3,584 / 161.92 / 12.47; `gemv_q4_k_add` 5,376 / 103.20 / 18.80; `qkv_rope_fused` 3,584 / 72.63 / 13.37; `gemv_q6_k_add` 1,792 / 53.24 / 6.29; `gemv_q6_k_warp` 129 / 49.44 / 0.44; `attention_decode_warps` 3,584 / 36.99 / 13.33; `rmsnorm` 7,353 / 36.48 / 25.65 |

**Bottleneck findings:**
1. **Prefill:** dominated by quantized GEMM (`gemm_q4_k_mmq_mma` + `gemm_q6_k_mmq_mma` = ~82% of summed kernel time at 512 and ~74% at 2048), plus attention MMA and SiLU/quantization. Kernel sum is close to wall (41.4/51.2 ms at 512; 156.8/164.2 ms at 2048), so prefill is GPU-compute bound. ENR's prefill is 14–45% slower than llama.cpp API/llama-bench at 512–32K; the kernel structure is custom Q4_K/Q6_K MMQ MMA vs llama.cpp's tuned CUDA/cuBLAS/Flash Attention.
2. **Decode:** ~199 kernel launches per generated token (~25,472 decode launches / 128 tokens; 26,119 total including prefill). Kernel time is 531 ms of 637 ms decode wall; host launch overhead is 94 ms (14.8% of decode wall), and the remaining ~12 ms is event/measurement/orchestration. The top cost is per-layer fused operations (`gate_up_silu_q4_k`, `gemv_q4_k_add`, `qkv_rope_fused`, `gemv_q6_k_add`, `attention_decode_warps`, `rmsnorm`). This explains the 11–14% decode gap to Ollama at 512–1024 tokens and the ~0.75–0.83× ratio to llama-bench pure decode. There is no CUDA graph capture/reuse and no stream overlap; `GpuTransformer.gpuLock` serializes requests (concurrency section), so aggregate throughput does not scale beyond ~1 slot.
3. **Memory:** ENR's F32 dynamic KV is 2× nominal F16 KV per token and adds 0.5–1.3 GiB activation/scratch at prefill; at 32K prefill peak reaches 11,993 MiB vs fixed loaded 8,027–8,369 MiB for llama.cpp/Ollama. This is a deliberate accuracy/memory trade-off (`raw/env` context: F32 KV), but limits long-context concurrency headroom on 16 GB GPU.
4. **Not verified with hardware counters:** actual SM occupancy, register pressure, shared-memory bank conflicts, stall reasons and memory bandwidth utilization require `ncu`/`nsys`; conclusions above are timing-based only.

## 9. Limitations and Verification Status

- 30-minute sustained stability per engine executed and passed (Section 7); sustained requests used unique prefixes and did not exercise concurrent load.
- `nsys`/`ncu` unavailable → hardware profiling **NOT VERIFIED**.
- Ollama has no standalone engine benchmark CLI or tokenizer endpoint; engine-level direct comparison for Ollama is **NOT APPLICABLE/NOT VERIFIED**, API-level results are complete.
- ENR direct decode includes per-token argmax; pure ENR kernel-only decode without sampling/argmax was **NOT MEASURED**. llama-bench `tg` is random-token/no-sampler, so engine-level decode ratios are not apples-to-apples.
- `prefill` client wall for Ollama includes forced reload; engine `prompt_eval` is the prefill comparison. llama-server wall includes tokenization/server overhead outside `prompt_ms`.
- Concurrency used one 3B model on one RTX 5070 Ti; no multi-GPU, no multi-model simultaneous benchmark.
- 100-cycle lifecycle used warm OS page cache; cold-disk load was only measured in the first cycle (ENR 3,633 ms, llama 1,493.5 ms, Ollama 3,126.7 ms) and is not statistically separated from warm cache.
- Shared-session concurrency is verified only in-process (`EnrSharedSession`); the HTTP API exposes no session-creation endpoint, so HTTP shared-session concurrency is **NOT VERIFIED**.

## 10. Reproducible Commands

```bash
# Environment + model probe
python3 /tmp/opencode/threeway_2026-12-19/scripts/env_report.py
python3 /tmp/opencode/threeway_2026-12-19/scripts/gguf_probe.py /home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf

# API prefill/decode (isolated ports 28793 ENR, 28794 llama.cpp, Ollama 11434)
python3 /tmp/opencode/threeway_2026-12-19/scripts/bench_prefill_decode.py

# Engine-level llama-bench on the same GGUF (CUDA build)
LD_LIBRARY_PATH=/tmp/opencode/cuda13/nvidia/cu13/lib \
  /tmp/opencode/llama-cuda-build/bin/llama-bench \
  -m /home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf \
  -ngl 99 -b 2048 -ub 512 -t 32 -fa auto \
  -p 32,128,512,1024,2048,4096,8192,16384,32768 -n 0 -o json
LD_LIBRARY_PATH=/tmp/opencode/cuda13/nvidia/cu13/lib \
  /tmp/opencode/llama-cuda-build/bin/llama-bench \
  -m /home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf \
  -ngl 99 -b 2048 -ub 512 -t 32 -fa auto -p 0 -n 32,128,256,512,1024 -o json

# ENR direct engine benchmark (Java 25, gated real model)
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 PATH=/usr/lib/jvm/java-25-openjdk-amd64/bin:$PATH \
  CP=$(cat /tmp/opencode/enr_remediation/server_cp.txt) && \
  javac -cp "$CP" -d /tmp/opencode/threeway_2026-12-19/scripts \
    /tmp/opencode/threeway_2026-12-19/scripts/EnrEngineBench.java && \
  java --enable-native-access=ALL-UNNAMED -Xmx4g -cp "$CP:/tmp/opencode/threeway_2026-12-19/scripts" \
    EnrEngineBench /home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf \
    /tmp/opencode/threeway_2026-12-19/raw/enr_engine_bench.json

# Concurrency 1/2/4/8
python3 /tmp/opencode/threeway_2026-12-19/scripts/bench_concurrency.py

# Memory + 100 lifecycle cycles each
python3 /tmp/opencode/threeway_2026-12-19/scripts/bench_lifecycle_memory.py

# ENR kernel profile (CUDA events)
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 PATH=/usr/lib/jvm/java-25-openjdk-amd64/bin:$PATH \
  CP=$(cat /tmp/opencode/enr_remediation/server_cp.txt) && \
  java --enable-native-access=ALL-UNNAMED -Xmx4g -cp "$CP:/tmp/opencode/threeway_2026-12-19/scripts" \
    EnrProfile /home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf \
    /tmp/opencode/threeway_2026-12-19/raw/enr_profile.json

# In-process shared session smoke test
java --enable-native-access=ALL-UNNAMED -Xmx4g -cp "$CP:/tmp/opencode/threeway_2026-12-19/scripts" \
  EnrSharedSession /home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf \
  /tmp/opencode/threeway_2026-12-19/raw/enr_shared_session.json

# Sustained stability (duration seconds per engine)
python3 /tmp/opencode/threeway_2026-12-19/scripts/bench_sustained.py 1800
```

**Performance status:** API-level prefill/decode, engine-level llama-bench/ENR direct, concurrency, memory/KV, 100-cycle lifecycle, ENR timing-based kernel profile and 30-minute sustained stability per engine **VERIFIED**; hardware-counter profiling **NOT VERIFIED**; HTTP shared-session concurrency and Ollama direct engine-level benchmark **NOT VERIFIED**.
