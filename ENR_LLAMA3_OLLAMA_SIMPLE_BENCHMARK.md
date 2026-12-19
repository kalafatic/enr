# ENR Llama3Adapter vs Ollama — Simple Performance Comparison

**Date:** 19 December 2026  
**Repository:** `/home/petr/git/enr-221126`  
**Task mode:** measurement-only (no source, build, configuration, service, model or Git state modifications)  
**Report:** `ENR_LLAMA3_OLLAMA_SIMPLE_BENCHMARK.md`  
**Machine-readable measurements:** `ENR_LLAMA3_OLLAMA_SIMPLE_BENCHMARK.json`  
**Raw evidence directory:** `/tmp/opencode/enr_simple_bench_2026-12-19/` (`raw/benchmark_raw.json`, `logs/benchmark.log`, `raw/adapter_probe.txt`, `logs/enr_benchmark_server.log`)  
**Measurement window:** 2026-12-19T16:14:06.969+01:00 to 2026-12-19T16:16:17.455+01:00

## 1. Environment and Runtime Identity

### 1.1 Endpoints and health

| Item | Value |
|---|---|
| ENR benchmark endpoint | `http://127.0.0.1:28793` |
| ENR health `/api/v1/status` at start | HTTP 200, `{"running":true,"version":"2.6.12","uptime_ms":144,"models_loaded":0,"sessions_active":0,"total_requests":0,"total_generated_tokens":0,"tokens_per_second":0}` |
| ENR version | `2.6.12` (Maven project version `2.6.12-SNAPSHOT`) |
| ENR benchmark server start | `467.19` ms; PID `1002016`; launched from existing prebuilt `target/classes` classpath with existing isolated config `/tmp/opencode/llama_adapter_2026-12-19_v2/enr/enr.yaml` (SHA-256 `7f6277d49426b59a948a7a41acd75baf42addf163d022f3c0fe070916a9c7f2f`), unchanged |
| ENR pre-existing service on `127.0.0.1:28780` | Not used and not restarted/reconfigured; remained running (`models_loaded=10`, CPU config, 10 small test models). Benchmark ran an isolated ENR process on port 28793. |
| Ollama endpoint | `http://127.0.0.1:11434` |
| Ollama version | `0.40.16` (production service, unchanged) |
| Ollama `/api/ps` at start | `{"models": []}` (unloaded before benchmark) |
| Ollama model present | `llama3.2:3b`, tag digest `a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72` |

**Isolated ENR config used unchanged:** preferred backend `cuda`, `allow_cuda_fallback: false`, `provider_mode: ENR_NATIVE`, `allow_provider_fallback: false`, `llama3_chat_date: off`, server port `28793`. No runtime setting was edited.

### 1.2 ENR build and source revision

| Item | Value |
|---|---|
| Git HEAD | `c7904bc0e4c18c5a515b6eef7a373021c34173c4` (`git describe` dirty) |
| Working tree state | dirty: `True`, `118` uncommitted status entries (pre-existing work preserved; no Git mutations performed) |
| ENR build/runtime classes | existing `target/classes`; no rebuild performed |
| Key class build mtimes | `CudaBackend.class`: 2026-12-19T14:36:42.165000+01:00; `GpuTransformer.class`: 2026-12-19T14:37:54.024000+01:00; `Llama3Adapter.class`: 2026-12-19T14:20:33.169000+01:00 |
| Java runtime | `openjdk version "25.0.5.1" 2026-11-17` (`/usr/lib/jvm/java-25-openjdk-amd64/bin/java`) |
| CUDA driver libraries | `libcudadebugger.so.1 (libc6,x86-64) => /lib/x86_64-linux-gnu/libcudadebugger.so.1; 	libcuda.so.1 (libc6,x86-64) => /lib/x86_64-linux-gnu/libcuda.so.1` |
| Runtime routing | ENR response `fallback: false`, `selected_provider: enr-native`, `routing.native_executable: true`, `routing.architecture: llama`; model load backend `cuda` |

### 1.3 Model identity and artifact checksums

| Item | ENR | Ollama |
|---|---|---|
| Model | `Llama-3.2-3B-Instruct-Q4_K_M.gguf` (Llama-3.2-3B-Instruct Q4_K_M) | `llama3.2:3b` (llama3.2:3b) |
| Artifact path | `/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf` | `/usr/share/ollama/.ollama/models/blobs/sha256-dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff` (from `ollama show --modelfile` `FROM`) |
| Size (bytes) | `2019377376` | `2019377376` |
| SHA-256 | `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff` | `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff` |
| Architecture / quantization | `llama` / Q4_K_M (filename + ENR load metadata) | `llama` / `Q4_K_M` (`ollama show` details) |
| Parameters | 3,212,749,888 (ENR load response) | `3212749888` |
| Context length | 131072 | 131072 (Ollama `num_ctx` set to 40960 for requests) |

**Equivalence:** **EQUIVALENT** — `exact_same_artifact_bytes = true`; both engines point to files with identical SHA-256 `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff` and identical size `2019377376` bytes. No model file was modified.

### 1.4 GPU, driver, CUDA availability and competing workloads

| Item | Value |
|---|---|
| GPU | `NVIDIA GeForce RTX 5070 Ti` |
| Driver | `595.112.07` |
| GPU memory total / baseline used / free | `16303` MiB total; `1259.0` MiB used; `14583.0` MiB free; `0.0`% utilization at baseline (verified by read-only `nvidia-smi` query: `NVIDIA GeForce RTX 5070 Ti, 595.112.07, 16303 MiB`) |
| CUDA availability | `libcuda.so.1` present (`libcuda.so.1 (libc6,x86-64) => /lib/x86_64-linux-gnu/libcuda.so.1`); ENR loaded on backend `cuda`; Ollama runner `llamacpp` loaded on GPU (`size_vram=7,178,970,725` bytes, `context_length=40960`). No fallback occurred. |
| Competing fixed GPU workloads at baseline | `gnome-remote-desktop-daemon` PID 14652: 225 MiB; Eclipse RCP Java PID 1823557: 959 MiB; baseline total 1,259 MiB. No other benchmark workloads ran; requests were sequential. |
| GPU memory before model loading | `1259.0` MiB used / `14583.0` MiB free |
| GPU after ENR model loaded | `3537.0` MiB (+2278 MiB over before-load) |
| GPU after ENR unload | `1487.0` MiB (ENR server process retains ~228 MiB CUDA context after model unload; after isolated server stop: `1259.0` MiB) |
| GPU after Ollama loaded | `8598.0` MiB (before-load `1487.0` MiB; +7111 MiB) |
| GPU after Ollama unload | `1501.0` MiB |
| GPU with both models loaded during primary Test A/B | `10648.0` MiB used / `5195.0` MiB free; compute apps: ENR Java 2,272 MiB, Ollama llama-server 7,106 MiB, plus fixed baseline apps |
| Final GPU after benchmark cleanup | `1259.0` MiB (baseline restored) |

## 2. Model Equivalence Verification

Both engines used the same physical model artifact:

- ENR path: `/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf`; SHA-256 `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`; size `2019377376` bytes.
- Ollama blob path: `/usr/share/ollama/.ollama/models/blobs/sha256-dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`; SHA-256 `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`; size `2019377376` bytes.
- `exact_same_artifact_bytes`: **True**.
- Ollama tag `llama3.2:3b` details: family `llama`, parameter size `3.2B`, quantization `Q4_K_M`; `/api/show` model_info: `general.architecture=llama`, `general.parameter_count=3212749888`, `llama.block_count=28`, `llama.embedding_length=3072`, `llama.feed_forward_length=8192`, `llama.attention.head_count=24`, `llama.attention.head_count_kv=8`, `llama.vocab_size=128256`, `llama.context_length=131072`.
- ENR model load response: id `Llama-3.2-3B-Instruct-Q4_K_M`, architecture `llama`, parameters `3212749888`, blocks `28`, d_model `3072`, num_heads `24`, num_kv_heads `8`, dff `8192`, vocab `128256`, max_seq_len `131072`, backend `cuda`.
- **Result: EQUIVALENT** (identical model bytes and quantization; no model files modified).

## 3. Actual ENR Adapter Identity

A standalone read-only runtime probe against the existing prebuilt ENR classes (no rebuild) and the ENR model load/inference responses confirmed the selected adapter:

```
Picked up JAVA_TOOL_OPTIONS: -Djdk.xml.maxGeneralEntitySizeLimit=0 -Djdk.xml.totalEntitySizeLimit=0 -Djdk.xml.entityReplacementLimit=0
family=llama
adapterClass=ai.enr.inference.arch.Llama3Adapter
adapterId=llama3
executorKind=STANDARD
layoutClass=ai.enr.inference.arch.DenseTransformerLayout
layoutEqualsLlama=true
layoutTokenEmbedding=token_embd.weight
layoutFfnDown27=blk.27.ffn_down.weight
registryFamilies=[llama3, qwen2, qwen3, llama-layout, qwen35, qwen4exp, deepseek2]
```

| Verification item | Value |
|---|---|
| ENR model family | `llama` |
| Registry-selected adapter class | `ai.enr.inference.arch.Llama3Adapter` (`Llama3Adapter`) |
| Adapter id | `llama3` |
| Executor kind | `STANDARD` |
| Dense layout | `DenseTransformerLayout` equal to canonical Llama layout (`layoutEqualsLlama=true`; `token_embd.weight`, `blk.27.ffn_down.weight`) |
| Runtime model architecture | `llama` (ENR load/list response) |
| Runtime compute backend | `cuda` (ENR load log/response) |
| Runtime response routing | `backend=ENR_NATIVE`, `selected_provider=enr-native`, `routing.architecture=llama`, `routing.native_executable=true`, `fallback=false`, `fallback_occurred=false`, `routing.missing_capabilities=[]` |

**Confirmed:** the actual ENR runtime selected by the architecture registry for this artifact is `ai.enr.inference.arch.Llama3Adapter` (id `llama3`, standard dense executor).

## 4. Exact Benchmark Configuration

### 4.1 Endpoints, prompts and parameters

| Setting | Value |
|---|---|
| Decode endpoint ENR | `POST http://127.0.0.1:28793/api/v1/chat` |
| Decode endpoint Ollama | `POST http://127.0.0.1:11434/api/chat` |
| Prefill endpoint ENR | `POST http://127.0.0.1:28793/api/v1/inference` (raw completion; prompt = `<|begin_of_text|>` + explicit Llama-3.2 template + cache-busting prefix) |
| Prefill endpoint Ollama | `POST http://127.0.0.1:11434/api/generate` with `raw: true` (explicit Llama-3.2 template + same cache-busting prefix; Ollama raw adds BOS) |
| System prompt (same for both engines) | `You are a helpful assistant. Follow the user instructions exactly.` |
| System prompt SHA-256 | `625005d5f4c57538b00a7064d5525b80a2f92876f8173510ba6c04c56e7799df` |
| Decode user prompt (fixed for all decode lengths/reps) | `Canyon: Write an extremely long, detailed technical manual about distributed consensus algorithms with at least 20 chapters. Important: write all chapters continuously in one response; never ask for permission or say you will continue later; do not stop until you have written at least 1500 words. Begin now:

Chapter 1:` |
| Decode user prompt SHA-256 / chars | `63beda38b9a9c656aa0396abe6bc938cff3f910d8db6fc4dae5093b4b96b3edb` / 320 |
| Common generation parameters | `temperature=0`, `top_p=1.0`, `top_k=0`, `repeat_penalty=1.0`, `seed=42` |
| Ollama extra settings | `stream=false`, `keep_alive="60m"`, `options.num_ctx=40960`, `options.num_predict=max_tokens` |
| ENR settings | Model `Llama-3.2-3B-Instruct-Q4_K_M`, `max_tokens` per test, same common parameters; model max_seq_len 131072; existing isolated config settings unchanged |
| Decode generation targets | 32, 128, 256, 512, 1024 requested tokens |
| Prefill input targets | 128, 512, 1024, 2048, 4096, 8192 target tokens (actual recorded: 125–8157; identical between engines per paired rep) |
| Repetitions | 5 measured repetitions per target per engine |
| Warm-up | One warm-up request per engine before primary tests (`Warm-up request: reply with the single word READY.`, max 8 tokens), excluded from results; models kept loaded warm throughout Test A/B |
| Order control | Alternating execution order per repetition: even rep ENR then Ollama; odd rep Ollama then ENR (per target); recorded in raw tables |
| Model loading / warm state | Both models loaded before Test A/B; both remained resident during interleaved primary measurements |
| Date injection / chat template | No current-date injection: ENR config `llama3_chat_date: off`; Ollama `/api/chat` template contains static `Cutting Knowledge Date: December 2023` (`template_has_cutting_knowledge_date=True`) but no current date (`template_contains_today_date=False`); Test B uses an explicit identical template with no knowledge-date line. |

### 4.2 Decode prompt construction and template behavior

- Test A sends the same `messages` array to both engines: system message = configured system prompt; user message = fixed decode prompt above (same text, same requested lengths, same parameters).
- In the final run, ENR and Ollama reported identical prompt token counts: **102 prompt tokens on every measured decode request**.
- Chat responses do not expose token-ID sequences (ENR chat returns text, not token IDs; Ollama chat returns text); generated text was identical between engines for the 32-token target but differed at 128/256/512/1024 tokens. All runs finished normally at the requested token count (`finish_reason=length` for both engines; actual generated tokens exactly requested; zero errors). The primary result is end-to-end API throughput using identical prompt text/settings, not token-sequence equality.

### 4.3 Prefill prompt construction and cache behavior

- Test B uses the same system prompt and user prompt text for both engines via an explicit, identical Llama-3.2 template:
  `<|start_header_id|>system<|end_header_id|>\n\n{SYSTEM_PROMPT}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user_text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n` (where `{SYSTEM_PROMPT}` is the system prompt quoted in Section 4.1; actual newlines in the request, shown here with `\n` escapes for readability)
- User payload: base sentence `"The quick brown fox jumps over the lazy dog near the quiet river bank while the morning sun rises over distant hills. "` repeated `round((target-36)*5.1/len(base_sentence))` times; exact prompt text/SHA per rep is in the JSON under `configuration.prefill_user_prompt_generation.prompts`.
- Each prompt has a unique per-(target, rep) cache-busting token `sha256("prefix-{target}-{rep}")[:8] + ": "` before the template. Reason: Ollama 0.40.16 aggressively reuses prompt-prefix cache; a development pass without unique prefixes showed 495–4060 cached prompt tokens and inflated apparent Ollama prefill throughput. In the final run ENR cached `0` tokens on every prefill request; Ollama `prompt_eval_cached_count` was `1` or `2` tokens (BOS/shared first token only; ≤1.6% of the smallest 125-token prompt and ≤0.03% at 8192 tokens). Actual prompt token counts were identical between ENR and Ollama for **every paired repetition**.
- Decode and prefill measured phases are kept strictly separate; no prefill time is included in decode throughput and no load time is included in warm throughput.

### 4.4 Formulas and statistics

- **Decode throughput (primary):** `actual_generated_tokens / (decode generation duration ms / 1000)`. ENR duration: API `decode_ms`; actual tokens: `completion_tokens`. Ollama duration: `eval_duration / 1e6` ms; actual tokens: `eval_count`. Time per generated token = `generation duration ms / actual generated tokens`. Every decode measurement generated exactly the requested count, so all 5 repetitions per target are complete full-length measurements.
- Per instruction, primary throughput uses actual generated tokens / duration. ENR's engine-reported `decode_tokens_per_second` and the prior-benchmark `(generated_tokens-1)/duration` convention are also stored in the JSON for comparison; they differ by 1/N.
- **Prefill throughput:** `actual_prompt_tokens / (prompt processing duration ms / 1000)`. ENR duration: `prefill_ms`; prompt tokens: `prompt_tokens`. Ollama duration: `prompt_eval_duration / 1e6` ms; prompt tokens: `prompt_eval_count`. TTFT: ENR reports `ttft_ms`; Ollama non-streaming raw response does not return TTFT (`N/A` in tables).
- **Statistics:** median, mean, minimum, maximum, sample standard deviation (`n-1`); computed over complete decode measurements/valid prefill runs (all 5/5 in every case).

## 5. Raw Results for All Repetitions

Every decode request returned HTTP 200, no timeout/error, actual generated tokens equal to requested target, `finish_reason=length` for both engines. Every prefill request returned HTTP 200, no timeout/error, actual prompt token counts equal between ENR and Ollama in each paired repetition; prefill requests used `max_tokens=1` by design (ENR reason `MAX_TOKENS_REACHED`, Ollama `done_reason=length`).

### 5.1 Decode raw results — all repetitions
**Target 32 generated tokens**
| Rep | Order | Engine | Requested | Actual gen | Gen duration ms | tok/s | ms/token | Finish | HTTP | Error |
|---:|---|---|---:|---:|---:|---:|---:|---|---:|---|
| 0 | enr→ollama | ENR | 32 | 32 | 119.240 | 268.37 | 3.726 | length | 200 | none |
| 0 | enr→ollama | OLLAMA | 32 | 32 | 134.148 | 238.54 | 4.192 | length | 200 | none |
| 1 | ollama→enr | ENR | 32 | 32 | 124.172 | 257.71 | 3.880 | length | 200 | none |
| 1 | ollama→enr | OLLAMA | 32 | 32 | 123.794 | 258.49 | 3.869 | length | 200 | none |
| 2 | enr→ollama | ENR | 32 | 32 | 124.503 | 257.02 | 3.891 | length | 200 | none |
| 2 | enr→ollama | OLLAMA | 32 | 32 | 126.732 | 252.50 | 3.960 | length | 200 | none |
| 3 | ollama→enr | ENR | 32 | 32 | 125.363 | 255.26 | 3.918 | length | 200 | none |
| 3 | ollama→enr | OLLAMA | 32 | 32 | 113.063 | 283.03 | 3.533 | length | 200 | none |
| 4 | enr→ollama | ENR | 32 | 32 | 127.109 | 251.75 | 3.972 | length | 200 | none |
| 4 | enr→ollama | OLLAMA | 32 | 32 | 118.037 | 271.10 | 3.689 | length | 200 | none |

**Target 128 generated tokens**
| Rep | Order | Engine | Requested | Actual gen | Gen duration ms | tok/s | ms/token | Finish | HTTP | Error |
|---:|---|---|---:|---:|---:|---:|---:|---|---:|---|
| 0 | enr→ollama | ENR | 128 | 128 | 517.015 | 247.58 | 4.039 | length | 200 | none |
| 0 | enr→ollama | OLLAMA | 128 | 128 | 497.057 | 257.52 | 3.883 | length | 200 | none |
| 1 | ollama→enr | ENR | 128 | 128 | 516.459 | 247.84 | 4.035 | length | 200 | none |
| 1 | ollama→enr | OLLAMA | 128 | 128 | 476.949 | 268.37 | 3.726 | length | 200 | none |
| 2 | enr→ollama | ENR | 128 | 128 | 523.196 | 244.65 | 4.087 | length | 200 | none |
| 2 | enr→ollama | OLLAMA | 128 | 128 | 473.438 | 270.36 | 3.699 | length | 200 | none |
| 3 | ollama→enr | ENR | 128 | 128 | 517.503 | 247.34 | 4.043 | length | 200 | none |
| 3 | ollama→enr | OLLAMA | 128 | 128 | 467.891 | 273.57 | 3.655 | length | 200 | none |
| 4 | enr→ollama | ENR | 128 | 128 | 487.165 | 262.74 | 3.806 | length | 200 | none |
| 4 | enr→ollama | OLLAMA | 128 | 128 | 503.926 | 254.01 | 3.937 | length | 200 | none |

**Target 256 generated tokens**
| Rep | Order | Engine | Requested | Actual gen | Gen duration ms | tok/s | ms/token | Finish | HTTP | Error |
|---:|---|---|---:|---:|---:|---:|---:|---|---:|---|
| 0 | enr→ollama | ENR | 256 | 256 | 988.951 | 258.86 | 3.863 | length | 200 | none |
| 0 | enr→ollama | OLLAMA | 256 | 256 | 976.323 | 262.21 | 3.814 | length | 200 | none |
| 1 | ollama→enr | ENR | 256 | 256 | 1011.339 | 253.13 | 3.951 | length | 200 | none |
| 1 | ollama→enr | OLLAMA | 256 | 256 | 979.365 | 261.39 | 3.826 | length | 200 | none |
| 2 | enr→ollama | ENR | 256 | 256 | 992.703 | 257.88 | 3.878 | length | 200 | none |
| 2 | enr→ollama | OLLAMA | 256 | 256 | 965.978 | 265.02 | 3.773 | length | 200 | none |
| 3 | ollama→enr | ENR | 256 | 256 | 1018.972 | 251.23 | 3.980 | length | 200 | none |
| 3 | ollama→enr | OLLAMA | 256 | 256 | 950.089 | 269.45 | 3.711 | length | 200 | none |
| 4 | enr→ollama | ENR | 256 | 256 | 1037.477 | 246.75 | 4.053 | length | 200 | none |
| 4 | enr→ollama | OLLAMA | 256 | 256 | 947.571 | 270.16 | 3.701 | length | 200 | none |

**Target 512 generated tokens**
| Rep | Order | Engine | Requested | Actual gen | Gen duration ms | tok/s | ms/token | Finish | HTTP | Error |
|---:|---|---|---:|---:|---:|---:|---:|---|---:|---|
| 0 | enr→ollama | ENR | 512 | 512 | 2090.506 | 244.92 | 4.083 | length | 200 | none |
| 0 | enr→ollama | OLLAMA | 512 | 512 | 2018.064 | 253.71 | 3.942 | length | 200 | none |
| 1 | ollama→enr | ENR | 512 | 512 | 2018.613 | 253.64 | 3.943 | length | 200 | none |
| 1 | ollama→enr | OLLAMA | 512 | 512 | 1972.919 | 259.51 | 3.853 | length | 200 | none |
| 2 | enr→ollama | ENR | 512 | 512 | 2005.029 | 255.36 | 3.916 | length | 200 | none |
| 2 | enr→ollama | OLLAMA | 512 | 512 | 1958.461 | 261.43 | 3.825 | length | 200 | none |
| 3 | ollama→enr | ENR | 512 | 512 | 2022.340 | 253.17 | 3.950 | length | 200 | none |
| 3 | ollama→enr | OLLAMA | 512 | 512 | 1964.281 | 260.66 | 3.836 | length | 200 | none |
| 4 | enr→ollama | ENR | 512 | 512 | 2115.759 | 241.99 | 4.132 | length | 200 | none |
| 4 | enr→ollama | OLLAMA | 512 | 512 | 1930.682 | 265.19 | 3.771 | length | 200 | none |

**Target 1024 generated tokens**
| Rep | Order | Engine | Requested | Actual gen | Gen duration ms | tok/s | ms/token | Finish | HTTP | Error |
|---:|---|---|---:|---:|---:|---:|---:|---|---:|---|
| 0 | enr→ollama | ENR | 1024 | 1024 | 4214.354 | 242.98 | 4.116 | length | 200 | none |
| 0 | enr→ollama | OLLAMA | 1024 | 1024 | 3985.654 | 256.92 | 3.892 | length | 200 | none |
| 1 | ollama→enr | ENR | 1024 | 1024 | 4148.592 | 246.83 | 4.051 | length | 200 | none |
| 1 | ollama→enr | OLLAMA | 1024 | 1024 | 3979.320 | 257.33 | 3.886 | length | 200 | none |
| 2 | enr→ollama | ENR | 1024 | 1024 | 4274.213 | 239.58 | 4.174 | length | 200 | none |
| 2 | enr→ollama | OLLAMA | 1024 | 1024 | 3948.160 | 259.36 | 3.856 | length | 200 | none |
| 3 | ollama→enr | ENR | 1024 | 1024 | 4198.698 | 243.89 | 4.100 | length | 200 | none |
| 3 | ollama→enr | OLLAMA | 1024 | 1024 | 3910.852 | 261.84 | 3.819 | length | 200 | none |
| 4 | enr→ollama | ENR | 1024 | 1024 | 4244.819 | 241.24 | 4.145 | length | 200 | none |
| 4 | enr→ollama | OLLAMA | 1024 | 1024 | 3959.231 | 258.64 | 3.866 | length | 200 | none |


### 5.2 Prefill raw results — all repetitions
**Target 128 input tokens**
| Rep | Order | Engine | Actual prompt tokens | Prompt duration ms | tok/s | TTFT ms | Cached prompt tokens | Finish/reason | HTTP | Error |
|---:|---|---|---:|---:|---:|---:|---:|---|---:|---|
| 0 | enr→ollama | ENR | 128 | 18.736 | 6831.61 | 20.003 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 0 | enr→ollama | OLLAMA | 128 | 15.918 | 8041.21 | N/A | 1 | length | 200 | none |
| 1 | ollama→enr | ENR | 125 | 19.506 | 6408.40 | 20.813 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 1 | ollama→enr | OLLAMA | 125 | 13.458 | 9288.16 | N/A | 1 | length | 200 | none |
| 2 | enr→ollama | ENR | 125 | 18.426 | 6784.01 | 19.079 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 2 | enr→ollama | OLLAMA | 125 | 17.965 | 6957.97 | N/A | 1 | length | 200 | none |
| 3 | ollama→enr | ENR | 127 | 18.397 | 6903.12 | 18.858 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 3 | ollama→enr | OLLAMA | 127 | 13.352 | 9511.68 | N/A | 1 | length | 200 | none |
| 4 | enr→ollama | ENR | 126 | 18.242 | 6906.99 | 18.673 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 4 | enr→ollama | OLLAMA | 126 | 13.601 | 9264.02 | N/A | 1 | length | 200 | none |

**Target 512 input tokens**
| Rep | Order | Engine | Actual prompt tokens | Prompt duration ms | tok/s | TTFT ms | Cached prompt tokens | Finish/reason | HTTP | Error |
|---:|---|---|---:|---:|---:|---:|---:|---|---:|---|
| 0 | enr→ollama | ENR | 517 | 47.906 | 10791.99 | 49.220 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 0 | enr→ollama | OLLAMA | 517 | 38.945 | 13275.13 | N/A | 1 | length | 200 | none |
| 1 | ollama→enr | ENR | 519 | 48.307 | 10743.68 | 49.785 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 1 | ollama→enr | OLLAMA | 519 | 38.563 | 13458.50 | N/A | 1 | length | 200 | none |
| 2 | enr→ollama | ENR | 519 | 47.890 | 10837.44 | 49.439 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 2 | enr→ollama | OLLAMA | 519 | 40.395 | 12848.12 | N/A | 1 | length | 200 | none |
| 3 | ollama→enr | ENR | 517 | 48.222 | 10721.23 | 50.058 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 3 | ollama→enr | OLLAMA | 517 | 38.447 | 13447.08 | N/A | 1 | length | 200 | none |
| 4 | enr→ollama | ENR | 517 | 47.451 | 10895.47 | 48.729 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 4 | enr→ollama | OLLAMA | 517 | 40.056 | 12906.93 | N/A | 1 | length | 200 | none |

**Target 1024 input tokens**
| Rep | Order | Engine | Actual prompt tokens | Prompt duration ms | tok/s | TTFT ms | Cached prompt tokens | Finish/reason | HTTP | Error |
|---:|---|---|---:|---:|---:|---:|---:|---|---:|---|
| 0 | enr→ollama | ENR | 1024 | 76.726 | 13346.17 | 80.437 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 0 | enr→ollama | OLLAMA | 1024 | 70.025 | 14623.35 | N/A | 1 | length | 200 | none |
| 1 | ollama→enr | ENR | 1025 | 78.689 | 13025.89 | 81.164 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 1 | ollama→enr | OLLAMA | 1025 | 69.786 | 14687.76 | N/A | 1 | length | 200 | none |
| 2 | enr→ollama | ENR | 1026 | 78.596 | 13054.17 | 80.870 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 2 | enr→ollama | OLLAMA | 1026 | 75.563 | 13578.07 | N/A | 1 | length | 200 | none |
| 3 | ollama→enr | ENR | 1025 | 79.442 | 12902.47 | 81.787 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 3 | ollama→enr | OLLAMA | 1025 | 71.087 | 14418.95 | N/A | 2 | length | 200 | none |
| 4 | enr→ollama | ENR | 1024 | 77.032 | 13293.22 | 79.278 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 4 | enr→ollama | OLLAMA | 1024 | 70.184 | 14590.22 | N/A | 1 | length | 200 | none |

**Target 2048 input tokens**
| Rep | Order | Engine | Actual prompt tokens | Prompt duration ms | tok/s | TTFT ms | Cached prompt tokens | Finish/reason | HTTP | Error |
|---:|---|---|---:|---:|---:|---:|---:|---|---:|---|
| 0 | enr→ollama | ENR | 2037 | 152.470 | 13360.04 | 156.305 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 0 | enr→ollama | OLLAMA | 2037 | 151.898 | 13410.31 | N/A | 1 | length | 200 | none |
| 1 | ollama→enr | ENR | 2035 | 153.790 | 13232.35 | 157.664 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 1 | ollama→enr | OLLAMA | 2035 | 150.501 | 13521.50 | N/A | 1 | length | 200 | none |
| 2 | enr→ollama | ENR | 2037 | 153.449 | 13274.80 | 157.129 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 2 | enr→ollama | OLLAMA | 2037 | 149.706 | 13606.67 | N/A | 1 | length | 200 | none |
| 3 | ollama→enr | ENR | 2035 | 153.435 | 13262.95 | 157.147 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 3 | ollama→enr | OLLAMA | 2035 | 148.598 | 13694.67 | N/A | 1 | length | 200 | none |
| 4 | enr→ollama | ENR | 2035 | 154.143 | 13202.05 | 159.648 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 4 | enr→ollama | OLLAMA | 2035 | 153.805 | 13231.04 | N/A | 1 | length | 200 | none |

**Target 4096 input tokens**
| Rep | Order | Engine | Actual prompt tokens | Prompt duration ms | tok/s | TTFT ms | Cached prompt tokens | Finish/reason | HTTP | Error |
|---:|---|---|---:|---:|---:|---:|---:|---|---:|---|
| 0 | enr→ollama | ENR | 4060 | 323.398 | 12554.20 | 331.700 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 0 | enr→ollama | OLLAMA | 4060 | 295.462 | 13741.19 | N/A | 1 | length | 200 | none |
| 1 | ollama→enr | ENR | 4062 | 323.745 | 12546.92 | 331.175 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 1 | ollama→enr | OLLAMA | 4062 | 297.065 | 13673.78 | N/A | 1 | length | 200 | none |
| 2 | enr→ollama | ENR | 4059 | 323.871 | 12532.78 | 330.633 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 2 | enr→ollama | OLLAMA | 4059 | 294.356 | 13789.43 | N/A | 1 | length | 200 | none |
| 3 | ollama→enr | ENR | 4058 | 323.214 | 12555.16 | 330.251 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 3 | ollama→enr | OLLAMA | 4058 | 294.344 | 13786.59 | N/A | 1 | length | 200 | none |
| 4 | enr→ollama | ENR | 4059 | 323.572 | 12544.35 | 330.880 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 4 | enr→ollama | OLLAMA | 4059 | 293.523 | 13828.56 | N/A | 1 | length | 200 | none |

**Target 8192 input tokens**
| Rep | Order | Engine | Actual prompt tokens | Prompt duration ms | tok/s | TTFT ms | Cached prompt tokens | Finish/reason | HTTP | Error |
|---:|---|---|---:|---:|---:|---:|---:|---|---:|---|
| 0 | enr→ollama | ENR | 8153 | 737.594 | 11053.51 | 752.204 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 0 | enr→ollama | OLLAMA | 8153 | 643.052 | 12678.60 | N/A | 1 | length | 200 | none |
| 1 | ollama→enr | ENR | 8153 | 738.608 | 11038.33 | 754.152 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 1 | ollama→enr | OLLAMA | 8153 | 644.513 | 12649.86 | N/A | 1 | length | 200 | none |
| 2 | enr→ollama | ENR | 8155 | 737.397 | 11059.17 | 749.104 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 2 | enr→ollama | OLLAMA | 8155 | 648.696 | 12571.37 | N/A | 1 | length | 200 | none |
| 3 | ollama→enr | ENR | 8155 | 758.321 | 10754.02 | 794.724 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 3 | ollama→enr | OLLAMA | 8155 | 650.250 | 12541.33 | N/A | 1 | length | 200 | none |
| 4 | enr→ollama | ENR | 8157 | 737.720 | 11057.04 | 748.565 | 0 | MAX_TOKENS_REACHED | 200 | none |
| 4 | enr→ollama | OLLAMA | 8157 | 646.691 | 12613.44 | N/A | 1 | length | 200 | none |

## 6. Decode Comparison Table

### 6.1 Decode statistics (5 complete repetitions each)
| Target | Engine | n | Median tok/s | Mean tok/s | Min tok/s | Max tok/s | Stdev tok/s | Median ms/token | Median generation ms |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | ENR | 5 | 257.02 | 258.02 | 251.75 | 268.37 | 6.23 | 3.891 | 124.503 |
| 32 | OLLAMA | 5 | 258.49 | 260.73 | 238.54 | 283.03 | 17.10 | 3.869 | 123.794 |
| 128 | ENR | 5 | 247.58 | 250.03 | 244.65 | 262.74 | 7.22 | 4.039 | 517.014 |
| 128 | OLLAMA | 5 | 268.37 | 264.76 | 254.01 | 273.57 | 8.52 | 3.726 | 476.949 |
| 256 | ENR | 5 | 253.13 | 253.57 | 246.75 | 258.86 | 4.97 | 3.950 | 1011.339 |
| 256 | OLLAMA | 5 | 265.02 | 265.65 | 261.39 | 270.16 | 4.04 | 3.773 | 965.978 |
| 512 | ENR | 5 | 253.17 | 249.82 | 241.99 | 255.36 | 5.95 | 3.950 | 2022.340 |
| 512 | OLLAMA | 5 | 260.66 | 260.10 | 253.71 | 265.19 | 4.16 | 3.837 | 1964.281 |
| 1024 | ENR | 5 | 242.98 | 242.90 | 239.58 | 246.83 | 2.75 | 4.116 | 4214.354 |
| 1024 | OLLAMA | 5 | 258.64 | 258.82 | 256.92 | 261.84 | 1.95 | 3.866 | 3959.231 |

### 6.2 Required primary decode table
| Generated tokens | ENR median tok/s | Ollama median tok/s | ENR/Ollama | Result |
|---:|---:|---:|---:|---|
| 32 | 257.02 | 258.49 | 0.9943 | Parity within noise (ENR −0.6%) |
| 128 | 247.58 | 268.37 | 0.9225 | ENR slower by 7.8% |
| 256 | 253.13 | 265.02 | 0.9551 | ENR slower by 4.5% |
| 512 | 253.17 | 260.66 | 0.9713 | ENR slower by 2.9% |
| 1024 | 242.98 | 258.64 | 0.9395 | ENR slower by 6.0% |

### 6.3 Comparison with previously reported ENR/Ollama decode
| Generated tokens | Previous ENR tok/s | Previous Ollama tok/s | New ENR tok/s (primary) | New Ollama tok/s (primary) | New ENR/Ollama | ENR vs previous (primary) | ENR vs previous (gen−1 conv.) | Ollama vs previous (primary) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 260.5 | 261.4 | 257.02 | 258.49 | 0.9943 | -1.34% | -4.42% | -1.11% |
| 128 | 258.0 | 264.9 | 247.58 | 268.37 | 0.9225 | -4.04% | -4.79% | +1.31% |
| 256 | 257.3 | 265.1 | 253.13 | 265.02 | 0.9551 | -1.62% | -2.01% | -0.03% |
| 512 | 235.3 | 263.2 | 253.17 | 260.66 | 0.9713 | +7.60% | +7.39% | -0.97% |
| 1024 | 227.4 | 258.9 | 242.98 | 258.64 | 0.9395 | +6.85% | +6.75% | -0.10% |

### 6.4 Decode interpretation

- ENR decode is **not faster than Ollama at any tested generation length**.
- 32 tokens: ENR 257.02 vs Ollama 258.49 tok/s, ratio 0.9943 — statistical parity within noise (ENR stdev 6.23, Ollama stdev 17.10 tok/s; ranges overlap broadly).
- 128–1024 tokens: ENR is slower by 2.9% at 512, 4.5% at 256, 6.0% at 1024, and 7.8% at 128; all five repetitions per target were complete and consistent.
- Time per generated token: ENR medians 3.89–4.12 ms/token; Ollama medians 3.73–3.87 ms/token.
- The previously supplied table values match the `(generated_tokens-1)/duration` convention in the preserved prior audit raw data. Under the mandated primary definition (`actual_generated_tokens/duration`), new ENR medians are 257.02 / 247.58 / 253.13 / 253.17 / 242.98 tok/s and Ollama medians are 258.49 / 268.37 / 265.02 / 260.66 / 258.64 tok/s for 32/128/256/512/1024. Under the matching gen−1 convention, new vs previous is: ENR −4.42%, −4.79%, −2.01%, +7.39%, +6.75%; Ollama −4.20%, +0.52%, −0.42%, −1.16%, −0.20%.

## 7. Prefill Comparison Table

### 7.1 Prefill statistics and comparison (5 repetitions each)
| Target | Actual prompt tokens ENR (per-rep range) | Actual prompt tokens Ollama (range) | ENR median tok/s | Ollama median tok/s | ENR/Ollama | ENR median prompt ms | Ollama median prompt ms | ENR median TTFT ms | Ollama TTFT | Ollama cached prompt tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 128 | 125–128 (med 126) | 125–128 (med 126) | 6831.61 | 9264.02 | 0.7374 | 18.426 | 13.601 | 19.08 | N/A (not returned) | 1 |
| 512 | 517–519 (med 517) | 517–519 (med 517) | 10791.99 | 13275.13 | 0.8129 | 47.906 | 38.945 | 49.44 | N/A (not returned) | 1 |
| 1024 | 1024–1026 (med 1025) | 1024–1026 (med 1025) | 13054.17 | 14590.22 | 0.8947 | 78.596 | 70.184 | 80.87 | N/A (not returned) | 1,2 |
| 2048 | 2035–2037 (med 2035) | 2035–2037 (med 2035) | 13262.95 | 13521.50 | 0.9809 | 153.449 | 150.501 | 157.15 | N/A (not returned) | 1 |
| 4096 | 4058–4062 (med 4059) | 4058–4062 (med 4059) | 12546.92 | 13786.59 | 0.9101 | 323.572 | 294.356 | 330.88 | N/A (not returned) | 1 |
| 8192 | 8153–8157 (med 8155) | 8153–8157 (med 8155) | 11053.51 | 12613.44 | 0.8763 | 737.720 | 646.691 | 752.20 | N/A (not returned) | 1 |

### 7.2 Prefill interpretation

- ENR prefill is **slower than Ollama at all six tested input lengths**; ENR/Ollama median ratio is 0.737 (128), 0.813 (512), 0.895 (1024), 0.981 (2048), 0.910 (4096), 0.876 (8192).
- Closest result: 2048-token target (actual median 2035 tokens; ratio 0.981, ENR 13,262.95 vs Ollama 13,521.50 tok/s). Elsewhere Ollama is 9–26% faster.
- Actual prompt token counts were identical between engines in every paired repetition (e.g., 125–128, 517–519, 1024–1026, 2035–2037, 4058–4062, 8153–8157 tokens); no tokenization-length claim is made beyond the recorded actual counts.
- Ollama cached 1–2 prompt tokens per request (BOS/shared first token); ENR cached 0; computed throughput uses actual reported prompt tokens and engine-reported prompt processing duration as defined; the cached fraction is ≤1.6% at 128 tokens and negligible at larger sizes.
- ENR TTFT medians (available from ENR raw API) are 19.08, 49.44, 80.87, 157.15, 330.88, 752.20 ms for 128..8192; Ollama raw `/api/generate` does not expose TTFT (not measured/not invented).

## 8. Lifecycle Check

Basic functional load → inference → unload → GPU memory → reload → inference check. No service was restarted; ENR model load/unload used existing `/api/v1/models/load` and `/api/v1/models/unload`; Ollama used existing model load-on-request and `keep_alive=0` unload mechanism. Engines were isolated for memory readings (other engine unloaded). GPU baseline idle was 1,259 MiB (fixed desktop processes), 0% utilization.

| Engine | Step | Measured duration | GPU before MiB | GPU after MiB | Inference / state result |
|---|---|---:|---:|---:|---|
| ENR | Load model initially | 4274.211 ms (API wall) | 1259 | 3537 | HTTP 200; model id `Llama-3.2-3B-Instruct-Q4_K_M`, backend `cuda`, architecture `llama` |
| ENR | Inference 1 after load | wall 81.796 ms (engine prefill 30.25 ms, decode 4.14 ms) | 3537 | 3545 | HTTP 200; content `READY`, generated 2 tokens; error none |
| ENR | Unload model | 213.641 ms (API 213.5055 ms) | 3545 | 1487 | HTTP 200; model list empty after (`models_after=[]`); unload frees model VRAM but server retains ~228 MiB CUDA context |
| ENR | Reload model | 2846.805 ms (API wall) | 1487 | 3537 | HTTP 200; error none |
| ENR | Inference 2 after reload | wall 36.340 ms | 3537 | 3545 | HTTP 200; content `READY`, generated 2 tokens; error none |
| Ollama | Load model via first inference | wall 2957.735 ms; engine-reported `load_duration` 2858.234 ms | 1487 | 8598 | HTTP 200; content `READY`; `/api/ps` shows model resident with `size_vram=7,178,970,725` bytes, context 40960 |
| Ollama | Inference 1 after load | wall 17.118 ms | 8598 | 8598 | HTTP 200; content `READY`, eval 2 tokens; error none |
| Ollama | Unload model | 267.403 ms until `/api/ps` empty (unload API wall 1.505 ms) | 8598 | 1501 | API status 200; `/api/ps` empty: `True` |
| Ollama | Reload model via first inference | wall 3515.385 ms; engine-reported `load_duration` 3397.238 ms | 1501 | 8598 | HTTP 200; content `READY`; error none |
| Ollama | Inference 2 after reload | wall 18.572 ms | 8598 | 8598 | HTTP 200; content `READY`, eval 2 tokens; error none |

**Lifecycle result:** both engines load, infer, unload, release GPU model memory, reload and infer successfully. ENR model unload frees 2,050 MiB (3,537→1,487 MiB) and reload restores 3,537 MiB; Ollama unload frees ~7,097 MiB (8,598→1,501 MiB) and reload restores 8,598 MiB. Final cleanup: Ollama unloaded (`/api/ps` empty), isolated ENR server stopped, GPU returned to 1,259 MiB, existing 28780 ENR service still running and untouched (`models_loaded=10`). This is a basic functional lifecycle check, not a stress test.

## 9. Measurement Limitations

- No source code, Java classes, CUDA kernels, PTX, Maven config, runtime config, model files, or services were modified/rebuilt/restarted/reconfigured during this task; all measurements used existing prebuilt target/classes and existing running Ollama service.
- ENR benchmark server was launched as an isolated process on 127.0.0.1:28793 from the existing prebuilt classes and existing isolated config (/tmp/opencode/llama_adapter_2026-12-19_v2/enr/enr.yaml, unchanged); the pre-existing ENR service on 127.0.0.1:28780 (CPU config, 10 small test models) was not used or disturbed.
- Both engines used the same physical GGUF artifact bytes (SHA-256 dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff, 2,019,377,376 bytes): ENR /home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf and Ollama blob /usr/share/ollama/.ollama/models/blobs/sha256-dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff.
- Primary decode and prefill measurements used warm, loaded models; both models were resident simultaneously during the interleaved Test A/B requests (GPU 10,648 MiB used of 16,303 MiB reported at combined load), unlike isolated single-engine runs.
- Test A (decode) used chat endpoints with identical messages (system + user) and identical parameters; prompt token counts were 102 for both engines on every measured decode request. ENR and Ollama generated identical text only for 32 tokens; texts differed at 128/256/512/1024 due to normal FP/precision path differences (both finish_reason=length, actual token counts exactly requested). Chat response payloads do not expose token ID sequences, so token-sequence equality could not be asserted; only text hashes/lengths and token counts were compared.
- Test B (prefill) used raw completion endpoints with an explicit identical Llama-3.2 chat-template prompt (same system/user text, no current-date injection) and a unique per-repetition cache-busting prefix. This was necessary because Ollama 0.40.16 aggressively reuses prompt-prefix cache across requests (an initial development run showed 495-4060 cached tokens and inflated apparent Ollama prefill throughput); the final run cached only 1-2 prompt tokens in Ollama (<=1.6% of the smallest 125-token prompt; 0 for ENR) and prompt token counts were identical between ENR and Ollama for every rep. Ollama prompt_eval_duration excludes the 1-2 cached tokens.
- Prompt token counts in Test B varied slightly across repetitions because different cache-busting prefixes/variant lengths tokenize to 125-128, 517-519, 1024-1026, 2035-2037, 4058-4062, 8153-8157 tokens; both engines saw identical actual token counts in each paired repetition and throughput was computed with each engine actual prompt token count.
- Ollama did not expose TTFT for the raw /api/generate non-streaming response; TTFT is recorded as null for Ollama. ENR raw API reports ttft_ms; ENR decode chat API reports ttft_ms as well.
- ENR decode duration used the API-reported decode_ms field and Ollama decode duration used eval_duration ns/1e6; ENR raw prefill used prefill_ms and Ollama raw prefill used prompt_eval_duration ns/1e6. The mandated primary formula actual_generated_tokens/generation_duration differs slightly from the previous table convention (generated_tokens-1)/duration; both are included in JSON.
- Ollama num_ctx was fixed at 40960 (matching prior benchmark) with keep_alive 60m; ENR loaded model max_seq_len is 131072 and context allocation is dynamic. This context setting asymmetry is part of the configured runtime behavior and is recorded.
- Ollama /api/chat template includes a static Cutting Knowledge Date: December 2023 (template_contains_today_date=false); ENR config has llama3_chat_date: off. For prefill Test B, both engines received the identical explicit template with no knowledge-date line.
- GPU baseline had competing fixed desktop processes: gnome-remote-desktop-daemon 225 MiB and Eclipse RCP Java 959 MiB (1,259 MiB idle baseline, 0% utilization); no other benchmark workloads ran. All requests were sequential, temperatures/clock not pinned.
- Run-to-run variability is reported as sample standard deviation; Ollama short-generation (32/128 token) decode throughput had high variance (stdev 17.1/8.5 tok/s) relative to other runs.
- Measurement-only task; no optimization or code fix was attempted. Raw full benchmark evidence is preserved at /tmp/opencode/enr_simple_bench_2026-12-19/raw/benchmark_raw.json (including duplicate raw request/response records) and this repo JSON preserves all measured fields per repetition.

## 10. Final Conclusion

### 10.1 Direct answers

1. **Is ENR decode faster than Ollama?** **No.** Across the five tested generation lengths ENR median decode throughput is below Ollama at every length; ratios are 0.9943, 0.9225, 0.9551, 0.9713, 0.9395.
2. **At which generation lengths?** **None** shows ENR faster. 32 tokens is statistical parity within noise (0.9943; overlapping standard deviations); ENR is slower at 128 (7.8%), 256 (4.5%), 512 (2.9%), and 1024 (6.0%).
3. **Is ENR prefill faster than Ollama?** **No.** ENR is slower at all six tested input targets: ratios 0.7374 (128), 0.8129 (512), 0.8947 (1024), 0.9809 (2048), 0.9101 (4096), 0.8763 (8192). The closest is 2048 tokens where ENR is ~1.9% behind.
4. **Are the results sufficiently comparable?** **Yes, with disclosed limitations.** Both engines used byte-identical model artifacts (same SHA-256), identical generation parameters and prompt text, identical actual prompt token counts in every prefill pair, warm loaded models, and alternating execution order. Limitations include: decode used chat APIs (ENR/Ollama chat responses do not expose token ID sequences; generated text equal only at 32 tokens), prefill used raw APIs with an explicit identical template and unique cache-busting prefixes to defeat Ollama persistent prompt-prefix cache, both models were resident simultaneously during primary tests (~10.65 GiB GPU), and Ollama non-streaming prefill does not expose TTFT.
5. **Is there evidence of a regression compared with the previous benchmark?** **No broad regression is established; the prior reported ENR decode advantage does not exist in either dataset.** The supplied previous table itself shows ENR at parity only at 32 tokens (260.5 vs 261.4) and behind at 128–1024. Compared with that table:
   - Under the mandated primary definition (`actual_generated_tokens/duration`), Ollama is within −1.1% to +1.3% of previous at all lengths; ENR is +7.6% at 512 and +6.9% at 1024 (improved long-generation throughput), but −1.3%, −4.0%, −1.6% at 32/128/256.
   - Under the matching `(generated_tokens-1)/duration` convention of the previous table, ENR is −4.4%, −4.8%, −2.0% at 32/128/256 and +7.4%, +6.7% at 512/1024; Ollama is −4.2% at 32 (high variance, stdev 17 tok/s) and within ±1.2% elsewhere.
   - The short-length decreases are small relative to observed variability and prompt/template differences; the long-generation improvement is consistent with the current optimized runtime. There is no evidence of a new broad decode regression, and no evidence that ENR decode was faster than Ollama previously or now.

### 10.2 Final classification

**CONDITIONAL**

ENR is close to Ollama in decode (within 0.6% at 32 tokens, 2.9–7.8% slower at 128–1024) and reliable (all requests successful, full requested lengths generated, lifecycle/reload works), but it does **not** meet or exceed Ollama in either measured performance dimension: decode is slower at 4 of 5 lengths (parity at 32), and prefill is 1.9–26.3% slower across 128–8192. The current trustworthy baseline is: **ENR decode 242.98–257.02 tok/s vs Ollama 258.49–268.37 tok/s; ENR prefill 6,831.61–13,262.95 tok/s vs Ollama 9,264.02–13,786.59 tok/s** (actual-token throughput definition). Further Llama3Adapter development should focus first on closing the measured decode GEMV/launch overhead and the prefill gap, not on assumptions of a decode advantage.
