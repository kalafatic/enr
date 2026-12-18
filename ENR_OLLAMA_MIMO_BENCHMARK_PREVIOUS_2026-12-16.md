# ENR vs Ollama vs MIMO — Independent Comparative Benchmark

**Date:** 2026-12-16  
**Repository:** `/home/petr/git/enr-221126`  
**Mode:** Implementation-free benchmark; production source and configuration were not modified.  
**Raw deliverables:** `ENR_OLLAMA_MIMO_BENCHMARK.json`, `ENR_OLLAMA_MIMO_BENCHMARK.csv`, `ENR_OLLAMA_MIMO_QUALITY.md`, `ENR_OLLAMA_MIMO_ARCHITECTURE_MATRIX.md`

## Executive Summary

This is a fresh, independent benchmark of ENR 2.6.12, Ollama 0.40.16, and both engines running MIMO/Qwen35 on the local NVIDIA RTX 5070 Ti. All measurements use the actual local GGUF artifacts; SHA-256 and architecture metadata were verified and documented. Detailed tables follow; key measured outcomes:

- **Llama TTFT:** ENR/Ollama ratios at 32/128/512/1024/8K/32K = 3.15x/2.11x/1.45x/1.51x/3.35x/6.94x.
- **Llama decode throughput:** ENR/Ollama full-length server decode = 32:72.9%, 128:74.2%, 512:74.2%, 1024:70.5%.
- **MIMO:** ENR native GPU path works for short real-model prompts, but 512-token prefill caused JVM heap OOM and 1024-token prefill could not run; Ollama executes the byte-identical MIMO artifact substantially faster.
- **Quality:** identify per-model pass counts and divergences in `ENR_OLLAMA_MIMO_QUALITY.md`; no unexplained regression in Llama, while MIMO long-context is blocked by ENR heap OOM if reproduced.
- **Conclusion:** See final conclusions section; ENR is not ready to replace Ollama for the tested workload.

## 1. Environment and Model Identification

- Timestamp: 2026-12-16T16:03:54Z
- OS: Ubuntu 24.04.5 LTS
- Hostname: petr-rome2-epyc
- CPU: CPU(s):                                  64; Model name:                              AMD EPYC 7302 16-Core Processor; Thread(s) per core:                      2; Core(s) per socket:                      16; Socket(s):                               2; CPU(s) scaling MHz:                      60%
- Memory: total        used        free      shared  buff/cache   available
- Java: openjdk version "25.0.5.1" 2026-11-17 (required Java 25 verified)
- ENR version: {'version': '2.6.12', 'name': 'ENR'}
- ENR process: `3006106 2509808 53956780 04:38:12 /usr/lib/jvm/java-25-openjdk-amd64/bin/java --enable-native-access=ALL-UNNAMED -cp enr-cli/target/classes:/home/petr/.m2/repository/ai/enr/enr-server/2.6.12-SNAPSHOT/enr-server-2.6.12-SN`
- ENR status: `{"running": true, "version": "2.6.12", "uptime_ms": 16692120, "models_loaded": 10, "sessions_active": 0, "total_requests": 14, "total_generated_tokens": 46, "tokens_per_second": 0.48}`
- Ollama version: {'version': '0.40.16'}
- Ollama process: `6861       1 49508 /usr/local/bin/ollama serve`
- GPU: NVIDIA GeForce RTX 5070 Ti, 16303 MiB, 595.112.07, 300.00 W
- CUDA version line: ['| NVIDIA-SMI 595.112.07             Driver Version: 595.112.07     CUDA Version: 13.2     |']
- Clean GPU baseline before benchmark (model artifacts unloaded): {'vram_used_mib': 271.0, 'vram_free_mib': 15571.0, 'gpu_util_pct': 0.0, 'power_w': 14.97, 'gpu_temp_c': 38.0}
- Active GPU processes at clean baseline: `14652, /usr/libexec/gnome-remote-desktop-daemon, 225 MiB
3535581, [No data], 222 MiB` (a transient `[No data]` 222 MiB process observed during unload exited immediately; stable baseline was 271 MiB used / 15,571 MiB free, only desktop 225 MiB; verified before benchmark and during loading cycles)

### Model artifacts and SHA-256

| Key | Model | Architecture | Quant | Size (bytes) | Actual SHA-256 | ENR/Ollama same artifact |
|---|---|---|---|---|---|---|
| llama | llama3.2:3b | llama | Q4_K | 2019377376 | dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff | True |
| mimo | MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0 | qwen35 | Q8_0 | 9527497632 | c97c89c47c99b41bada8544236693deb8f40e2bc4979daf14a9acd9b153c787b | True |

- Llama file is the Ollama blob `/usr/share/ollama/.ollama/models/blobs/sha256-dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`; ENR catalog digest matches the computed SHA-256 and Ollama manifest layer digest.
- The task's previously supplied expected SHA-256 reference contains a typo (positions 18/20: `...e5b8...` vs actual `...b5e8...`). The actual computed digest and manifest digest agree; no model was substituted or downloaded.
- MIMO ENR native GGUF and Ollama blob are byte-identical (SHA-256 `c97c89c47c99b41bada8544236693deb8f40e2bc4979daf14a9acd9b153c787b`, 9,527,497,632 bytes). Ollama model `mimo-oracle:latest` layer digest points to this blob. Architecture metadata was read directly from the GGUF file: `qwen35`, 32 blocks, d_model 4096, 16 heads / 4 KV heads, hybrid full_interval=4, ssm_inner=4096, ssm_state=128, groups=16, dt_rank=32, max_seq=262144, Q8_0, 427 tensors.
- Llama GGUF metadata: `llama`, 28 blocks, d_model 3072, 24 heads / 8 KV heads, 8192 dff, max_seq 131072, rope_theta 500000, tied embeddings, `tokenizer.ggml.pre=llama-bpe`, 255 tensors, 2,019,377,376 bytes.
- Effective benchmark context: Llama prefill `num_ctx = max(2048, 1.25*size+1024)` (up to 41,984 for 32K); generation/concurrency/quality 4096/2048 as recorded per row; MIMO prefill context 2048–2304, generation/quality 4096; sampling: temperature 0, seed 42, top_p 0.9, top_k 40, repeat_penalty 1.0, no explicit stop strings (template stop/EOS), max output tokens per test recorded.
## 2. Test A — Llama 3.2 3B: ENR vs Ollama

### Llama 3.2 3B — loading / unload (3 cycles)

| Engine | Cycles | Load (s) | Cold first token (s) | Warm TTFT (s) | Unload (s) | GPU returned | VRAM loaded MiB | VRAM after unload MiB | RSS loaded MB | RSS after unload MB |
|---|---|---|---|---|---|---|---|---|---|---|
| OLLAMA | 3 | 3.4250 | 3.5215 | 0.0164 | 0.1485 | 3/3 | 2753.0 | 271.0 | 881.0 | 39.5 |
| ENR | 3 | 1.4793 | 2.5825 | 0.0548 | 0.2562 | 3/3 | 2547.0 | 271.0 | 4018.6 | 3913.4 |

### Llama 3.2 3B — prefill / TTFT (5 reps)

| Target | O n/err | E n/err | O TTFT med s | O TTFT p95 s | E TTFT med s | E TTFT p95 s | E/O TTFT % | O prefill ms | E prefill ms | E tokenize ms | O srv prompt tok/s | E srv prompt tok/s | E/O prompt % | O prompt tok | E prompt tok | E eval tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 5 / 0 | 5 / 0 | 0.0177 | 0.0211 | 0.0559 | 0.0563 | 315.3% | 7.76 | 48.97 | 0.59 | 7986.6 | 1470.2 | 18.4% | 62 | 72 | [8, 8, 8, 8, 8] |
| 128 | 5 / 0 | 5 / 0 | 0.0331 | 0.0374 | 0.0699 | 0.0706 | 211.4% | 14.54 | 63.08 | 1.06 | 10880.8 | 2664.8 | 24.5% | 158 | 168 | [8, 8, 8, 8, 8] |
| 512 | 5 / 0 | 5 / 0 | 0.0940 | 0.0955 | 0.1367 | 0.1368 | 145.4% | 41.08 | 127.93 | 2.76 | 13194.1 | 4320.2 | 32.7% | 542 | 552 | [8, 8, 8, 8, 8] |
| 1024 | 5 / 0 | 5 / 0 | 0.1629 | 0.1650 | 0.2467 | 0.2477 | 151.5% | 72.62 | 232.74 | 7.26 | 14513.9 | 4571.7 | 31.5% | 1054 | 1064 | [8, 8, 8, 8, 8] |
| 4096 | 5 / 0 | 5 / 0 | 0.6397 | 0.6515 | 1.4594 | 1.4598 | 228.2% | 281.51 | 1424.27 | 27.33 | 14656.8 | 2904.5 | 19.8% | 4126 | 4136 | [8, 8, 8, 8, 8] |
| 8192 | 5 / 0 | 5 / 0 | 1.3126 | 1.3186 | 4.3982 | 4.4003 | 335.1% | 627.92 | 4337.92 | 50.03 | 13094.1 | 1897.7 | 14.5% | 8222 | 8232 | [8, 8, 8, 8, 8] |
| 16384 | 5 / 0 | 5 / 0 | 2.8703 | 2.9611 | 14.7956 | 14.8001 | 515.5% | 1545.17 | 14723.13 | 65.61 | 10622.8 | 1115.5 | 10.5% | 16414 | 16424 | [2, 2, 2, 2, 2] |
| 32768 | 5 / 0 | 5 / 0 | 7.7883 | 7.9764 | 54.0498 | 54.0499 | 694.0% | 4812.42 | 53928.40 | 118.90 | 6815.3 | 608.4 | 8.9% | 32798 | 32808 | [3, 3, 3, 3, 3] |

Notes: ENR reports server-side tokenization_ms and prefill_ms; Ollama does not expose tokenization separately (included in prompt_eval). TTFT is client streaming first content time. ENR prompt token counts are +10 for Llama due to GGUF-faithful Today Date template line; MIMO prompt token counts follow GGUF chat template.

### Llama 3.2 3B — generation (5 reps; decode excludes prefill)

| Target | O actual tokens | O early/full | E actual tokens | E early/full | O srv decode tok/s all | E srv decode tok/s all | E/O all % | O srv decode full-only | E srv decode full-only | E/O full % | O mean ITL ms | E mean ITL ms | O p50 ms | E p50 ms | O p95 ms | E p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 | [32, 32, 32, 32, 32] | early=0 full=5 | [32, 32, 32, 32, 32] | early=0 full=5 | 283.47 | 206.59 | 72.9% | 283.47 | 206.59 | 72.9% | 3.638 | 5.832 | 3.626 | 5.848 | 4.216 | 6.051 |
| 128 | [128, 128, 128, 128, 128] | early=0 full=5 | [128, 128, 128, 128, 128] | early=0 full=5 | 278.62 | 206.79 | 74.2% | 278.62 | 206.79 | 74.2% | 3.621 | 5.597 | 3.600 | 5.544 | 3.785 | 5.734 |
| 512 | [512, 512, 512, 512, 512] | early=0 full=5 | [512, 512, 512, 512, 512] | early=0 full=5 | 274.35 | 203.63 | 74.2% | 274.35 | 203.63 | 74.2% | 3.652 | 5.200 | 3.574 | 5.110 | 3.800 | 5.394 |
| 1024 | [1024, 239, 222, 206, 191] | early=4 full=1 | [282, 287, 187, 187, 1024] | early=4 full=1 | 282.06 | 211.03 | 74.8% | 271.88 | 191.67 | 70.5% | 3.560 | 5.000 | 3.533 | 4.939 | 3.852 | 5.172 |

Early EOS details (excluded from equivalent-length statistics):
- llama target 1024 OLLAMA: early EOS rows [[2, 239, 'stop'], [3, 222, 'stop'], [4, 206, 'stop'], [5, 191, 'stop']] (not treated as equivalent-length runs)
- llama target 1024 ENR: early EOS rows [[1, 282, 'stop'], [2, 287, 'stop'], [3, 187, 'stop'], [4, 187, 'stop']] (not treated as equivalent-length runs)

Mean/p50/p95 token latency from streaming content-chunk arrival intervals; for Ollama MIMO chunks may group tokens, so server eval_duration/eval_count is the primary per-token mean reference.

### Llama 3.2 3B — concurrency (5 reps per level)

| Level | Engine | Reps | Aggregate tok/s med | Per-request tok/s med | TTFT s med | Completion s med | Queueing est s med | Failed | E/O agg % |
|---|---|---|---|---|---|---|---|---|---|
| 1 | OLLAMA | 5 | 241.72 | 268.53 | 0.0253 | 0.2636 | 0.0178 | 0 | N/A |
| 1 | ENR | 5 | 164.78 | 189.72 | 0.0551 | 0.3875 | 0.0067 | 0 | 68.2% |
| 2 | OLLAMA | 5 | 255.62 | 276.18 | 0.1449 | 0.2742 | 0.1409 | 0 | N/A |
| 2 | ENR | 5 | 179.85 | 99.68 | 0.0810 | 0.7097 | 0.0071 | 0 | 70.4% |
| 4 | OLLAMA | 5 | 262.88 | 279.70 | 0.2894 | 0.5130 | 0.2829 | 0 | N/A |
| 4 | ENR | 5 | 180.49 | 48.37 | 0.1368 | 1.4145 | 0.0086 | 0 | 68.7% |
| 8 | OLLAMA | 5 | 259.75 | 278.41 | 0.8654 | 1.0934 | 0.8602 | 0 | N/A |
| 8 | ENR | 5 | 181.86 | 24.41 | 0.2300 | 2.8078 | 0.0091 | 0 | 70.0% |

Cancellation/recovery:

| Engine | Closed after first chunk | First chunk s | Recovery OK | Error |
|---|---|---|---|---|
| OLLAMA | True | 0.0144 | True | None |
| ENR | True | 0.0552 | True | None |

Queueing estimate = max(0, client time-to-first-content − server-reported prefill duration); it is an estimate because queueing is not separately exposed.

### Llama API compatibility

{
  "endpoints": {
    "OLLAMA": {
      "path": "/api/version",
      "n": 20,
      "median_ms": 0.627,
      "p95_ms": 1.685,
      "min_ms": 0.54,
      "max_ms": 3.549
    },
    "ENR": {
      "path": "/api/version",
      "n": 20,
      "median_ms": 0.506,
      "p95_ms": 0.709,
      "min_ms": 0.467,
      "max_ms": 1.03
    }
  },
  "errors": {
    "OLLAMA": {
      "status": 404,
      "elapsed": 0.0020392779988469556,
      "raw": "{\"error\":\"model 'definitely-not-a-model-xyz' not found\"}"
    },
    "ENR": {
      "status": 404,
      "elapsed": 0.6129877669882262,
      "raw": "{\"error\":\"Model 'definitely-not-a-model-xyz' is not registered in the ENR native store, in Ollama, or by any configured provider. Import or pull it (enr pull definitely-not-a-model-xyz) or configure a provider (enr provider add).\",\"backend\":\"UNAVAILABLE\",\"requested_model\":\"definitely-not-a-model-xyz\",\"canonical_model\":\"definitely-not-a-model-xyz\",\"routing_reason\":\"no ENR native, Ollama or provider registration\",\"enr_registered\":false,\"ollama_registered\":false,\"routing\":{\"requested_model\":\"definitely-not-a-model-xyz\",\"canonical_model\":\"definitely-not-a-model-xyz\",\"backend\":\"UNAVAILABLE\",\"routing_reason\":\"no ENR native, Ollama or provider registration\",\"enr_registered\":false,\"enr_id\":\"\",\"enr_source\":\"\",\"enr_artifact_present\":false,\"ollama_registered\":false,\"ollama_model\":\"\",\"provider\":\"\",\"ar"
    }
  },
  "streaming": {},
  "non_streaming": {
    "OLLAMA": {
      "status": 200,
      "elapsed": 0.02069072099402547,
      "ok": true,
      "error": null,
      "content": "OK",
      "keys": [
        "created_at",
        "done",
        "done_reason",
        "eval_count",
        "eval_duration",
        "load_duration",
        "message",
        "model",
        "prompt_eval_cached_count",
        "prompt_eval_count",
        "prompt_eval_duration",
        "total_duration"
      ],
      "done_reason": "stop",
      "prompt_eval_count": 31,
      "eval_count": 2,
      "backend": null
    },
    "ENR": {
      "status": 200,
      "elapsed": 0.06643042199721094,
      "ok": true,
      "error": null,
      "content": "OK.",
      "keys": [
        "backend",
        "canonical_model",
        "created_at",
        "done",
        "done_reason",
        "eval_count",
        "eval_duration",
        "message",
        "model",
        "prompt_eval_count",
        "prompt_eval_duration",
        "requested_model",
        "routing",
        "routing_reason",
        "tokenization_duration",
        "total_duration",
        "ttft_duration"
      ],
      "done_reason": "stop",
      "prompt_eval_count": 41,
      "eval_count": 3,
      "backend": "ENR_NATIVE"
    }
  },
  "generate_endpoint": {
    "OLLAMA": {
      "status": 200,
      "elapsed": 0.015989841005648486,
      "ok": true,
      "error": null,
      "response": "OK",
      "raw": "{\"model\":\"llama3.2:3b\",\"created_at\":\"2026-12-16T16:15:23.80466869Z\",\"response\":\"OK\",\"done\":true,\"done_reason\":\"stop\",\"context\":[128006,9125,128007,271,38766,1303,33025,2696,25,6790,220,2366,18,271,128009,128006,882,128007,271,46864,10619,304,832,3492,13,128009,128006,78191,128007,271,4012],\"total_duration\":14149632,\"load_duration\":1835108,\"prompt_eval_count\":31,\"prompt_eval_cached_count\":30,\"promp"
    },
    "ENR": {
      "status": 200,
      "elapsed": 0.06285086399293505,
      "ok": true,
      "error": null,
      "response": "OK.",
      "raw": "{\"model\":\"llama3.2:3b\",\"created_at\":\"2026-12-16T16:15:27.496035512Z\",\"response\":\"OK.\",\"done\":true,\"done_reason\":\"stop\",\"total_duration\":62000000,\"prompt_eval_count\":41,\"eval_count\":3,\"prompt_eval_duration\":47550200,\"eval_duration\":9462260,\"tokenization_duration\":178969,\"ttft_duration\":48448145,\"backend\":\"ENR_NATIVE\",\"routing_reason\":\"model is loaded in the ENR native runtime\",\"canonical_model\":\"ll"
    }
  },
  "cancellation": {
    "OLLAMA": {
      "closed_after_first_chunk": true,
      "first_chunk_elapsed_s": 0.011611968002398498,
      "cancel_error": null,
      "recovery_ok": true,
      "recovery": {
        "engine": "OLLAMA",
        "model": "llama3.2:3b",
        "spec": "llama",
        "http_status": 200,
        "error": null,
        "stream_error": null,
        "done": true,
        "total": 0.04008443899510894,
        "headers_s": 0.027087930007837713,
        "first_chunk_s": 0.027132479997817427,
        "first_content_s": 0.027132479997817427,
        "prompt_tokens": 28,
        "eval_tokens": 4,
        "finish_reason": "length",
        "chunk_count": 4,
        "max_tokens": 4,
        "num_ctx": 2048,
        "final_backend": null,
        "final_routing_reason": null,
        "start_epoch": 1797437724.318216,
        "end_epoch": 1797437724.358301,
        "thinking": "",
        "prompt_eval_ns": 21274000,
        "eval_ns": 13121000,
        "load_ns": 1348552,
        "generation_span_s": 0.012952,
        "client_gen_tps_inclusive": 308.834,
        "client_decode_tps": 231.625,
        "inter_token_ms_mean": 4.164,
        "inter_token_ms_median": 4.295,
        "inter_token_ms_p95": 4.295,
        "decode_tps_from_intervals": 240134.475,
        "server_eval_tps": 304.855,
        "server_prompt_tps": 1316.161,
        "server_load_s": 0.001349,
        "prefill_ms": 21.274,
        "decode_ms": 13.121,
        "client_prompt_tps": 1031.973,
        "early_eos": false,
        "equivalent_length": true,
        "content_preview": "How can I assist"
      }
    },
    "ENR": {
      "closed_after_first_chunk": true,
      "first_chunk_elapsed_s": 0.05204272300761659,
      "cancel_error": null,
      "recovery_ok": true,
      "recovery": {
        "engine": "ENR",
        "model": "llama3.2:3b",
        "spec": "llama",
        "http_status": 200,
        "error": null,
        "stream_error": null,
        "done": true,
        "total": 0

## 3. Test B/C — MIMO/Qwen35: ENR native vs Ollama

MIMO artifact identification and architecture metadata are in Section 1. ENR native and Ollama loaded the same byte-identical GGUF (SHA-256 c97c89...). MIMO prefill 512/1024-token ENR rows include the observed heap OOM/timeout failures and are not omitted.

### MIMO/Qwen35 — loading / unload (3 cycles)

| Engine | Cycles | Load (s) | Cold first token (s) | Warm TTFT (s) | Unload (s) | GPU returned | VRAM loaded MiB | VRAM after unload MiB | RSS loaded MB | RSS after unload MB |
|---|---|---|---|---|---|---|---|---|---|---|
| OLLAMA | 3 | 5.3552 | 5.4812 | 0.1001 | 0.2175 | 3/3 | 8803.0 | 271.0 | 1702.9 | 54.7 |
| ENR | 3 | 0.3082 | 16.1452 | 0.2123 | 0.2800 | 3/3 | 8725.0 | 271.0 | 13906.8 | 14047.9 |

### MIMO/Qwen35 — prefill / TTFT (5 reps)

| Target | O n/err | E n/err | O TTFT med s | O TTFT p95 s | E TTFT med s | E TTFT p95 s | E/O TTFT % | O prefill ms | E prefill ms | E tokenize ms | O srv prompt tok/s | E srv prompt tok/s | E/O prompt % | O prompt tok | E prompt tok | E eval tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 5 / 0 | 5 / 0 | 0.1346 | 0.1375 | 0.6786 | 0.9427 | 504.3% | 65.78 | 669.49 | 0.61 | 668.9 | 67.2 | 10.1% | 44 | 45 | [8, 8, 8, 8, 8] |
| 128 | 5 / 0 | 5 / 0 | 0.1530 | 0.1533 | 2.3878 | 2.5531 | 1561.1% | 80.45 | 2380.35 | 1.27 | 1740.2 | 59.2 | 3.4% | 140 | 141 | [8, 8, 8, 8, 8] |
| 512 | 5 / 0 | 5 / 4 | 0.2469 | 0.2476 | 23.9634 | 23.9634 | 9707.6% | 168.12 | 23948.23 | 6.11 | 3122.9 | 22.0 | 0.7% | 524 | 526 | [8] |
| 1024 | 5 / 0 | 0 / ABORTED | 0.3310 | 0.3310 | N/A | N/A | N/A | 235.14 | N/A | N/A | 4406.0 | N/A | N/A | 1036 | N/A | N/A |

Notes: ENR reports server-side tokenization_ms and prefill_ms; Ollama does not expose tokenization separately (included in prompt_eval). TTFT is client streaming first content time. ENR prompt token counts are +10 for Llama due to GGUF-faithful Today Date template line; MIMO prompt token counts follow GGUF chat template.

MIMO ENR failures: 512-token prefill rep 1 succeeded in 23.96 s; reps 2–5 failed with `java.lang.OutOfMemoryError: Java heap space` / `Float download failed: Java heap space` / subsequent timeouts because the ENR HTTP dispatcher OOM-dead. The 1024-token ENR prefill stage did not complete (service OOM-unresponsive) and has no successful row; this is a failed/unfinished run, not omitted data. Ollama completed 5/5 at every size.

### MIMO/Qwen35 — generation (5 reps; decode excludes prefill)

| Target | O actual tokens | O early/full | E actual tokens | E early/full | O srv decode tok/s all | E srv decode tok/s all | E/O all % | O srv decode full-only | E srv decode full-only | E/O full % | O mean ITL ms | E mean ITL ms | O p50 ms | E p50 ms | O p95 ms | E p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 | [32, 32, 32, 32, 32] | early=0 full=5 | [32, 32, 32, 32, 32] | early=0 full=5 | 85.46 | 11.04 | 12.9% | 85.46 | 11.04 | 12.9% | 11.979 | 94.398 | 11.873 | 86.671 | 12.066 | 119.285 |
| 128 | [128, 128, 128, 128, 128] | early=0 full=5 | [128, 128, 128, 128, 128] | early=0 full=5 | 85.08 | 10.21 | 12.0% | 85.08 | 10.21 | 12.0% | 11.807 | 99.640 | 11.765 | 95.125 | 11.966 | 122.672 |
| 512 | [512, 512, 512, 512, 512] | early=0 full=5 | [512, 512, 512, 512, 512] | early=0 full=5 | 84.58 | 7.43 | 8.8% | 84.58 | 7.43 | 8.8% | 11.842 | 135.498 | 11.738 | 123.898 | 12.080 | 221.811 |
| 1024 | [1024, 1024, 1024, 1024, 1024] | early=0 full=5 | [1024, 1024, 1024, 1024, 1024] | early=0 full=5 | 84.25 | 5.32 | 6.3% | 84.25 | 5.32 | 6.3% | 11.879 | 188.948 | 11.771 | 175.270 | 12.336 | 293.425 |

Mean/p50/p95 token latency from streaming content-chunk arrival intervals; for Ollama MIMO chunks may group tokens, so server eval_duration/eval_count is the primary per-token mean reference.

### MIMO/Qwen35 — concurrency (5 reps per level)

| Level | Engine | Reps | Aggregate tok/s med | Per-request tok/s med | TTFT s med | Completion s med | Queueing est s med | Failed | E/O agg % |
|---|---|---|---|---|---|---|---|---|---|
| 1 | OLLAMA | 5 | 66.36 | 90.15 | 0.1356 | 0.4810 | 0.0678 | 0 | N/A |
| 1 | ENR | 5 | 10.06 | 11.45 | 0.5306 | 3.1808 | 0.0092 | 0 | 15.2% |
| 2 | OLLAMA | 5 | 66.18 | 91.18 | 0.3824 | 0.7221 | 0.3198 | 0 | N/A |
| 2 | ENR | 5 | 0.00 | N/A | N/A | 0.0007 | N/A | 10 | N/A |
| 4 | OLLAMA | 5 | 65.38 | 91.09 | 0.8928 | 1.2373 | 0.8310 | 0 | N/A |
| 4 | ENR | 5 | 0.00 | N/A | N/A | 0.0010 | N/A | 20 | N/A |
| 8 | OLLAMA | 5 | 64.96 | 90.52 | 1.9155 | 2.2639 | 1.8455 | 0 | N/A |
| 8 | ENR | 5 | 0.00 | N/A | N/A | 0.0017 | N/A | 40 | N/A |

Cancellation/recovery:

| Engine | Closed after first chunk | First chunk s | Recovery OK | Error |
|---|---|---|---|---|
| OLLAMA | True | 0.1408 | True | None |
| ENR | False | N/A | False | [Errno 111] Connection refused |

Queueing estimate = max(0, client time-to-first-content − server-reported prefill duration); it is an estimate because queueing is not separately exposed.

## 4. Quality and correctness

See `ENR_OLLAMA_MIMO_QUALITY.md` for all 20 deterministic prompts, exact outputs, token counts, EOS positions, JSON validity, extraction and Java compilation checks, and divergence analysis.


## 5. Stability

## Stability (30 minutes per engine/model combination)

| Model | Engine | Duration s | Requests | Errors | Eval tokens | Aborted | Recovery OK | Median TTFT s | Median decode tok/s |
|---|---|---|---|---|---|---|---|---|---|
| llama | ENR | 1800.48 | 2537 | 0 | 324736 | none | True | 0.0534 | 217.32 |
| llama | OLLAMA | 1800.17 | 3502 | 0 | 448256 | none | True | 0.0087 | 281.70 |
| mimo | ENR | 1805.22 | 298 | 0 | 19072 | none | True | 0.2994 | 11.77 |
| mimo | OLLAMA | 1800.46 | 2021 | 0 | 129344 | none | True | 0.0987 | 85.94 |

Memory trend (mean of first 5 min vs last 5 min of each 30-min run):

| Stage | Label | VRAM first MiB | VRAM last MiB | ENR RSS first MB | ENR RSS last MB | ENR heap first MB | ENR heap last MB |
|---|---|---|---|---|---|---|---|
| stability_llama_ENR | stability_llama_ENR | 2584.0 | 2581.5 | 4322.3 | 4504.2 | 3110.2 | 3105.1 |
| stability_llama_OLLAMA | stability_llama_OLLAMA | 2742.6 | 2742.6 | 3168.2 | 3182.0 | 427.8 | 541.4 |
| stability_mimo_ENR | stability_mimo_ENR | 8501.6 | 8449.2 | 21256.5 | 23099.7 | 15867.0 | 16439.5 |
| stability_mimo_OLLAMA | stability_mimo_OLLAMA | 8721.3 | 8720.6 | 3210.4 | 3010.4 | 125.9 | 252.0 |

Stability interpretation: all four single-stream 30-minute runs completed with 0 request errors and 0 CUDA OOMs; each ended with a successful unload/reload recovery check. However, MIMO ENR host RSS rose from ~21.3 GB to ~23.1 GB across the 30-min run (first vs last 5-min means) and JVM heap reached a 20.9 GB peak, versus Llama ENR heap peak 3.8 GB and RSS ~4.5 GB, even while GPU VRAM stayed ~8.7 GiB. This host-heap pressure is consistent with the 512-token prefill OOM and long-context quality OOM. MIMO ENR also suffered a native libcuda SIGSEGV under concurrent level-2 load. Therefore ENR stability is acceptable for Llama single-stream 30-min load, but NOT robust for MIMO long-context/concurrent workloads.

## ENR Prefill Decomposition and MIMO GPU Kernel Profile

### Real-model ENR Llama prefill op breakdown (Java GpuTransformer + CudaBackend profiler)

| Tokens | Wall ms | Kernel ms | Host launch ms | Non-kernel wall ms | Kernel calls |
|---|---|---|---|---|---|
| 128 | 57.02 | 51.48 | 4.25 | 5.54 | 647 |
| 512 | 114.95 | 108.20 | 3.56 | 6.76 | 647 |
| 1024 | 209.13 | 202.53 | 3.60 | 6.60 | 647 |
- 128 tokens: attention=1.67ms/28calls; embedding=0.26ms/1calls; kv_write=0.10ms/28calls; norm_activation_elementwise=1.01ms/141calls; projection_and_gemm=48.15ms/393calls; rope=0.29ms/56calls
- 512 tokens: attention=14.45ms/28calls; embedding=0.05ms/1calls; kv_write=0.16ms/28calls; norm_activation_elementwise=2.91ms/141calls; projection_and_gemm=90.05ms/393calls; rope=0.58ms/56calls
- 1024 tokens: attention=51.37ms/28calls; embedding=0.06ms/1calls; kv_write=0.28ms/28calls; norm_activation_elementwise=5.68ms/141calls; projection_and_gemm=144.06ms/393calls; rope=1.08ms/56calls

Tokenizer (EvoBpeTokenizer encode mean of 5): 128 target = 129 tokens / 0.43 ms; 1024 target = 1025 tokens / 3.33 ms; 8192 target = 8193 tokens / 18.14 ms

### Real-model MIMO (qwen35) GPU verification (HybridTransformer + CudaBackend profiler)

- Cold first forward: 17670 ms; warm second forward: 317 ms; argmax: 248068; fallback counters: `{}`
- Profiled GPU kernels (warm forward): 54.868 ms kernel, 5.322 ms host launch, 474 calls
| Kernel | Calls | Kernel ms | Host ms |
|---|---|---|---|
| gemv_q8_0_batch_exact | 248 | 46.233 | 2.524 |
| delta_rule_batch | 24 | 3.078 | 0.430 |
| gemv_q8_0_warp | 1 | 2.094 | 0.014 |
| rmsnorm | 65 | 1.196 | 0.672 |
| rmsnorm_gated_silu | 24 | 0.633 | 0.460 |
| conv1d_batch_causal_silu | 24 | 0.423 | 0.269 |
| silu_mul | 32 | 0.265 | 0.411 |
| rope_half_batch | 16 | 0.230 | 0.140 |
| matmulT | 8 | 0.212 | 0.077 |
| matmul | 8 | 0.142 | 0.074 |
| kernel_140509857553824 | 8 | 0.139 | 0.094 |
| kernel_140509857555904 | 8 | 0.122 | 0.077 |
| sigmoid_mul | 8 | 0.101 | 0.079 |
- Generated greedy tokens (5): [248068, 248069, 57590, 13, 10838] text=`<think></think>Paris. �`

## GPU / Memory Telemetry Evidence

| Stage | Label | Samples | GPU util mean/max % | VRAM mean/max MiB | Power max W | Temp max C | ENR RSS max MB | Ollama RSS max MB | ENR heap max MB |
|---|---|---|---|---|---|---|---|---|---|
| concurrency_llama | cancel_llama_ENR | 1 | 0.0/0.0 | 2547.0/2547.0 | 216.4 | 56.0 | 5677.4 | 39.0 | N/A |
| concurrency_llama | cancel_llama_OLLAMA | 1 | 89.0/89.0 | 2753.0/2753.0 | 219.7 | 65.0 | 3806.4 | 1352.4 | N/A |
| concurrency_llama | concurrency_llama_ENR | 27 | 78.1/96.0 | 2635.1/3001.0 | 301.1 | 71.0 | 5677.4 | 39.0 | 3359.8 |
| concurrency_llama | concurrency_llama_OLLAMA | 18 | 67.8/89.0 | 2596.6/2753.0 | 245.7 | 65.0 | 3806.4 | 2352.9 | 392.0 |
| concurrency_mimo | cancel_mimo_OLLAMA | 1 | 14.0/14.0 | 8808.0/8808.0 | 181.2 | 45.0 | 3466.2 | 5919.8 | 104.9 |
| concurrency_mimo | concurrency_mimo_ENR | 617 | 1.0/41.0 | 8582.9/8808.0 | 103.0 | 43.0 | 18046.6 | 306.5 | 16533.7 |
| concurrency_mimo | concurrency_mimo_OLLAMA | 38 | 72.1/95.0 | 8132.9/8808.0 | 204.7 | 49.0 | 30223.9 | 9535.3 | 104.9 |
| generation_llama | generation_llama_ENR | 30 | 79.1/94.0 | 2413.2/2773.0 | 289.5 | 69.0 | 6037.1 | 155.0 | 3223.1 |
| generation_llama | generation_llama_OLLAMA | 23 | 66.6/89.0 | 2495.0/2979.0 | 252.2 | 64.0 | 3526.9 | 2351.8 | 392.0 |
| generation_mimo | generation_mimo_ENR | 1287 | 26.2/44.0 | 8663.2/8744.0 | 128.3 | 55.0 | 30672.2 | 39.9 | 30629.0 |
| generation_mimo | generation_mimo_OLLAMA | 102 | 86.3/95.0 | 8369.8/8874.0 | 242.7 | 64.0 | 310.8 | 9536.4 | 224.7 |
| loading_llama | loading_llama_ENR | 8 | 5.4/22.0 | 939.8/2547.0 | 63.7 | 41.0 | 4035.7 | 38.6 | 2394.8 |
| loading_llama | loading_llama_OLLAMA | 10 | 10.7/70.0 | 1030.8/2753.0 | 65.4 | 43.0 | 3409.7 | 1021.6 | 391.9 |
| loading_mimo | loading_mimo_ENR | 47 | 5.4/38.0 | 4500.5/8727.0 | 70.9 | 39.0 | 14852.8 | 41.2 | 12400.1 |
| loading_mimo | loading_mimo_OLLAMA | 15 | 16.7/54.0 | 2571.6/8803.0 | 83.9 | 40.0 | 12010.5 | 9536.8 | 106.2 |
| prefill_llama | prefill_llama_ENR | 347 | 98.8/100.0 | 9499.6/10977.0 | 268.5 | 68.0 | 4647.7 | 144.9 | 2948.9 |
| prefill_llama | prefill_llama_OLLAMA | 76 | 49.3/100.0 | 4913.1/7525.0 | 302.1 | 67.0 | 3420.7 | 8394.0 | 407.9 |
| quality_llama | quality_llama_ENR | 8 | 43.2/100.0 | 1858.0/2605.0 | 191.0 | 63.0 | 5281.1 | 229.2 | 2498.0 |
| quality_llama | quality_llama_OLLAMA | 6 | 14.0/69.0 | 2437.0/2987.0 | 128.7 | 61.0 | 3867.1 | 2352.8 | 392.4 |
| quality_mimo | quality_mimo_ENR | 140 | 14.5/65.0 | 8756.6/10792.0 | 103.8 | 41.0 | 30539.8 | 173.4 | 30559.1 |
| quality_mimo | quality_mimo_OLLAMA | 16 | 32.1/94.0 | 7272.9/8880.0 | 223.7 | 43.0 | 10082.1 | 9529.9 | 153.4 |
| stability_llama_ENR | stability_llama_ENR | 1627 | 86.1/95.0 | 2596.6/2660.0 | 294.7 | 73.0 | 4520.8 | 39.5 | 3838.4 |
| stability_llama_OLLAMA | stability_llama_OLLAMA | 1589 | 79.7/89.0 | 2748.5/2752.0 | 259.0 | 69.0 | 3183.4 | 2344.9 | 553.7 |
| stability_mimo_ENR | stability_mimo_ENR | 1660 | 33.7/40.0 | 8634.8/8730.0 | 106.7 | 54.0 | 23857.2 | 36.3 | 20919.5 |
| stability_mimo_OLLAMA | stability_mimo_OLLAMA | 1622 | 76.6/95.0 | 8774.5/8806.0 | 236.3 | 65.0 | 9587.8 | 9530.8 | 266.4 |

## Architecture Verification Matrix

Real-model artifacts were identified from GGUF metadata, not filenames. Actual file SHA-256 values: Llama `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff` (2,019,377,376 bytes); MIMO/Qwen35 `c97c89c47c99b41bada8544236693deb8f40e2bc4979daf14a9acd9b153c787b` (9,527,497,632 bytes; ENR file and Ollama blob byte-identical); Qwen4 `daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5` (36,078,191,648 bytes; ENR file and Ollama blob both same SHA); DeepSeek `50ec78036433265965ed1afd0667c00c71c12aa70bcf383be462cb8e159db6c0` (10,364,416,480 bytes, Ollama blob, family `deepseek2`); additional qwen35 artifact qwen3.8 blob `f5f1dd8920d417aac2718b0bda3403da274301efdd6760b4f0f4b864ff2ad57d` (16,810,714,464 bytes, 27.3B Q4_K_M, not used as MIMO substitute).

| Architecture | Model available | ENR real generation | GPU execution | Ollama supported | Status |
|---|---|---|---|---|---|
| Llama | YES — llama3.2:3b Q4_K_M (same blob ENR/Ollama) | YES — real API generation 5 reps across 32–32K + 20 quality prompts | YES — backend=ENR_NATIVE, fused_cuda, GPU util up to 100%, ~2.5 GiB VRAM | YES — llama3.2:3b | REAL-MODEL VERIFIED (performance below Ollama targets) |
| MIMO/Qwen35 | YES — MiMo-V2.6-Distill-Qwen-9B Q8_0 (byte-identical ENR/Ollama) | YES short prompts (e.g. warm 0.21–0.25 s); API prefill 512 tokens: 1 success 23.96 s then OOM; 1024 not completed; long-context quality OOM; concurrency level 2 SIGSEGV in libcuda | YES — backend=ENR_NATIVE, cuda, ~8.7 GiB VRAM; Java real-forward profiler confirms hybrid kernels and empty fallback counter map | YES — mimo-oracle:latest same blob; real generation and long-context quality pass | PARTIAL / UNSTABLE — real short generation works, but ENR heap OOM and native SIGSEGV on concurrent requests |
| Qwen4 | YES — qwen4.gguf qwen4exp 36 GB; Ollama qwen4-oracle same blob | YES — ENR API start cuda 1.76 s; prompt 13 tokens; first content 30.13 s; 8 tokens `The capital of France is **`; backend ENR_NATIVE | YES — ENR CUDA path, GPU usage rose to ~6.2 GiB; execution_path=cuda | NO — Ollama 0.40.16 HTTP 500: unknown pre-tokenizer type 'qwen4' | ENR real generation works; Ollama unsupported; ENR prefill slow ~30 s |
| DeepSeek | YES — deepseek-coder-v2:16b-lite-instruct-q4_K_M legacy deepseek2 layout 10.36 GB | BLOCKED — ENR HTTP 422 START_FAILED: missing MLA_LEGACY_KV_B: not implemented | N/A for ENR (model rejected; no native execution) | YES — real Ollama generation: `4`, 16.13 s total (load included), prompt 20 tokens | ENR BLOCKED; Ollama supported |

### Real vs synthetic separation

- Every matrix real-model entry above is based on actual local GGUF inference through ENR/Ollama, with raw results in `ENR_OLLAMA_MIMO_BENCHMARK.json` and `arch_extra.json`.
- Synthetic/unit tests were not used to claim real-model verification. The Java profiler runs (`EnrPrefillBreakdown`, `MiMoVerify`) load real GGUF weights and execute real forwards, but are used only for kernel-family decomposition/fallback observability, not as substitutes for end-to-end API generation.
- Ollama qwen4-oracle failure was a real load failure (`unknown pre-tokenizer type: 'qwen4'`); no substitution was made. DeepSeek ENR rejection is explicit (`MLA_LEGACY_KV_B`); no silent fallback or claim of support.

### GGUF metadata observations

- `FILE	/usr/share/ollama/.ollama/models/blobs/sha256-dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff	size=2019377376	parse_ms=241`
- `ARCH	Architecture[vocab=128256, d_model=3072, heads=24, kv_heads=8, blocks=28, dff=8192, max_seq_len=131072, norm=rms_norm, act=swiglu, pe=rope]`
- `FAMILY	llama`
- `DIMS	vocab=128256 d_model=3072 heads=24 kv_heads=8 blocks=28 dff=8192 max_seq=131072 norm=rms_norm act=swiglu pe=rope rope_theta=500000.0 rope_dim=128 tied=true`
- `HYBRID	full_interval=0 ssm_inner=0 ssm_state=0 ssm_groups=0 dt_rank=0 ssm_conv=0`
- `TOKENIZER_PRE	llama-bpe`
- `TENSORS	255`
- `FILE	/home/petr/.enr/models/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf	size=9527497632	parse_ms=207`
- `ARCH	Architecture[vocab=248320, d_model=4096, heads=16, kv_heads=4, blocks=32, dff=12288, max_seq_len=262144, norm=rms_norm, act=swiglu, pe=rope, hybrid[full_interval=4, ssm_inner=4096, ssm_state=128, ssm_groups=16, dt_rank=32]]`
- `FAMILY	qwen35`
- `DIMS	vocab=248320 d_model=4096 heads=16 kv_heads=4 blocks=32 dff=12288 max_seq=262144 norm=rms_norm act=swiglu pe=rope rope_theta=1.0E7 rope_dim=64 tied=false`
- `HYBRID	full_interval=4 ssm_inner=4096 ssm_state=128 ssm_groups=16 dt_rank=32 ssm_conv=4`
- `TOKENIZER_PRE	qwen35`
- `TENSORS	427`
- `FILE	/home/petr/.enr/models/qwen4/qwen4.gguf	size=36078191648	parse_ms=230`
- `ARCH	Architecture[vocab=248320, d_model=2048, heads=16, kv_heads=2, blocks=41, dff=512, max_seq_len=1048576, norm=rms_norm, act=swiglu, pe=rope, hybrid[full_interval=4, ssm_inner=4096, ssm_state=128, ssm_groups=16, dt_rank=32]]`
- `FAMILY	qwen4exp`
- `DIMS	vocab=248320 d_model=2048 heads=16 kv_heads=2 blocks=41 dff=512 max_seq=1048576 norm=rms_norm act=swiglu pe=rope rope_theta=1.0E7 rope_dim=64 tied=false`
- `HYBRID	full_interval=4 ssm_inner=4096 ssm_state=128 ssm_groups=16 dt_rank=32 ssm_conv=4`
- `TOKENIZER_PRE	qwen4`
- `TENSORS	912`
- `FILE	/usr/share/ollama/.ollama/models/blobs/sha256-50ec78036433265965ed1afd0667c00c71c12aa70bcf383be462cb8e159db6c0	size=10364416480	parse_ms=83`
- `ARCH	Architecture[vocab=102400, d_model=2048, heads=16, kv_heads=16, blocks=27, dff=10944, max_seq_len=163840, norm=rms_norm, act=swiglu, pe=rope]`
- `FAMILY	deepseek2`
- `DIMS	vocab=102400 d_model=2048 heads=16 kv_heads=16 blocks=27 dff=10944 max_seq=163840 norm=rms_norm act=swiglu pe=rope rope_theta=10000.0 rope_dim=64 tied=false`
- `HYBRID	full_interval=0 ssm_inner=0 ssm_state=0 ssm_groups=0 dt_rank=0 ssm_conv=0`
- `TOKENIZER_PRE	deepseek-llm`
- `TENSORS	377`
- `ERROR	/usr/share/ollama/.ollama/models/blobs/sha256-f5f1dd8920d417aac2718b0bda3403da274301efdd6760b4f0f4b864ff2ad57d	ai.enr.loader.api.LoadException: d_model (5120) not divisible by num_heads (24)`

### Native error evidence (MIMO)

- API prefill 512-token ENR failed with `java.lang.OutOfMemoryError: Java heap space` / `Float download failed: Java heap space`; requests then timed out at 900 s while the HTTP dispatcher thread was OOM-dead. Evidence: `/tmp/opencode/mimo_enr_oom_evidence.txt`, `/tmp/opencode/enr-live12.log`, raw `B_prefill_ttft.mimo` rows.
- API concurrency level 2 ENR MIMO requests hung ~638 s then process died with `SIGSEGV (0xb) at libcuda.so.1+0x220b00`; hs_err `hs_err_pid3579178.log` and log preserved in `/tmp/opencode/`; subsequent level 2–8 rows are connection-refused failures (`D_concurrency.mimo`).
- MIMO long-context quality prompts (1,027/1,026 prompt tokens) failed with `java.lang.OutOfMemoryError: Java heap space` for ENR; Ollama answered `COBALT-2749` and `ZEBRA-8317` exactly.
- ENR service was restarted after crash/OOM to complete remaining independent tests; PIDs: original 3006106 -> 3579178 (after prefill OOM) -> 3631135 (after concurrency SIGSEGV) -> 3642674 (clean baseline for stability). Production source/config were not modified.

## Acceptance Criteria

| Metric | Target | Measured | Verdict |
|---|---|---|---|
| Generation throughput | ≥90% of Ollama | 32:72.9%; 128:74.2%; 512:74.2%; 1024:70.5% | FAIL |
| Warm TTFT | ≤110% of Ollama | 32:315.3%; 128:211.4%; 512:145.4%; 1024:151.5%; 4096:228.2%; 8192:335.1%; 16384:515.5%; 32768:694.0% | FAIL |
| Prompt processing | ≥90% of Ollama | 32:18.4%; 128:24.5%; 512:32.7%; 1024:31.5%; 4096:19.8%; 8192:14.5%; 16384:10.5%; 32768:8.9% | FAIL |
| 8K prefill | ≤125% of Ollama | 335.1% of Ollama TTFT | FAIL |
| Concurrency 4 aggregate | ≥90% of Ollama | 68.7% of Ollama | FAIL |
| Quality Llama | No unexplained correctness regression | ENR 17/20, Ollama 17/20; divergences=3 | PASS (same failures; formatting-only diffs explained) |
| Quality MIMO | No unexplained correctness regression | ENR 17/20, Ollama 19/20; divergences=2; ENR failures=['extract_csv', 'longcontext_retrieval', 'longcontext_extraction'] | FAIL (ENR OOM on both long-context prompts; matches Ollama on 18/18 executed short prompts) |
| 30-minute stability | 0 errors / CUDA OOM | llama-ENR:2537req/0err/ok; llama-OLLAMA:3502req/0err/ok; mimo-ENR:298req/0err/ok; mimo-OLLAMA:2021req/0err/ok | PASS (single-stream; MIMO ENR heap growth and crash/OOM caveats) |
| GPU lifecycle | No per-request memory growth; return to baseline | Load/unload cycles returned: llama-ENR:3/3; llama-OLLAMA:3/3; mimo-ENR:3/3; mimo-OLLAMA:3/3 | PASS (cycles); MIMO ENR heap OOM at 512 prompt flagged separately |

## Performance Calculations and Data Integrity

- Relative values are `ENR / Ollama × 100` computed from medians of successful equivalent rows; absolute medians/p95, repetition counts, failures and exclusion reasons are recorded in the JSON/CSV and tables above.
- Cold and warm measurements are separated (loading cycles vs warm prefill/generation). Prefill and decode throughput are separated: decode uses server `eval_count/eval_duration` and client post-first-content intervals; prompt processing uses `prompt_eval_count/prompt_eval_duration`.
- Early EOS rows are recorded separately and excluded from equivalent-length decode statistics; early EOS rows are not treated as full-length equivalents.
- Failed rows (MIMO ENR 512/1024 prefill JVM heap OOM/timeouts; any other recorded errors) are retained in JSON/CSV with exact error text and repetition IDs.
- Previous ENR benchmark (`ENR_FINAL_BENCHMARK_RESULTS.json` / `ENR_FINAL_BENCHMARK_REPORT.md`) is preserved and only compared where the same Llama model/measurement is genuinely comparable.


## Exact Commands and Raw Evidence

```bash
# Environment and mapping
python3 /tmp/opencode/run_independent_benchmark.py env
# Llama ENR vs Ollama
python3 /tmp/opencode/run_independent_benchmark.py loading llama
python3 /tmp/opencode/run_independent_benchmark.py prefill llama 32,128,512,1024,4096,8192,16384,32768 5
python3 /tmp/opencode/run_independent_benchmark.py generation llama 32,128,512,1024 5
python3 /tmp/opencode/run_independent_benchmark.py concurrency llama 5
python3 /tmp/opencode/run_independent_benchmark.py quality llama
python3 /tmp/opencode/run_independent_benchmark.py api llama
# MIMO ENR vs Ollama
python3 /tmp/opencode/run_independent_benchmark.py loading mimo
python3 /tmp/opencode/run_independent_benchmark.py prefill mimo 32,128,512,1024 5
python3 /tmp/opencode/run_independent_benchmark.py generation mimo 32,128,512,1024 5
python3 /tmp/opencode/run_independent_benchmark.py concurrency mimo 5
python3 /tmp/opencode/run_independent_benchmark.py quality mimo
python3 /tmp/opencode/run_independent_benchmark.py api mimo
# Stability (30 min per engine/model)
python3 /tmp/opencode/run_independent_benchmark.py stability llama ENR 1800
python3 /tmp/opencode/run_independent_benchmark.py stability llama OLLAMA 1800
python3 /tmp/opencode/run_independent_benchmark.py stability mimo ENR 1800
python3 /tmp/opencode/run_independent_benchmark.py stability mimo OLLAMA 1800
# Real-model profiler / architecture probes
javac -cp "$CP" -d /tmp/opencode /tmp/opencode/EnrPrefillBreakdown.java /tmp/opencode/MiMoVerify.java
java --enable-native-access=ALL-UNNAMED -cp "$CP:/tmp/opencode" EnrPrefillBreakdown /usr/share/ollama/.ollama/models/blobs/sha256-dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff
java --enable-native-access=ALL-UNNAMED -cp "$CP:/tmp/opencode" MiMoVerify /home/petr/.enr/models/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf
python3 /tmp/opencode/run_arch_extra.py
python3 /tmp/opencode/collect_inventory.py
java -cp "$CP:/tmp/opencode" GgufInfo <model files...>
```

Raw evidence: `/tmp/opencode/bench_independent.json` (exported as `ENR_OLLAMA_MIMO_BENCHMARK.json`), `/tmp/opencode/bench_independent.csv` (exported as CSV), `/tmp/opencode/ind_*.log`, `/tmp/opencode/prefill_breakdown_llama.log`, `/tmp/opencode/mimo_verify.log`, `/tmp/opencode/arch_extra.json`, `/tmp/opencode/inventory_extra.json`, `/tmp/opencode/mimo_enr_oom_evidence.txt`.


## Final Conclusions

1. **Is current ENR faster than the previous ENR build?** NO substantive speedup. Compared with the preserved previous ENR final benchmark on the same Llama artifact: TTFT changed from 0.0576/0.0736/0.1397 s at 32/128/512 to 0.0559/0.0699/0.1367 s (about 2–5% lower), 1K/4K/8K/16K/32K changed from 0.263/1.485/4.393/14.839/54.060 s to 0.247/1.459/4.398/14.796/54.050 s (within ~6% or identical); full-length client decode changed 32 184.0→175.9 tok/s, 128 176.6→179.3, 512 184.5→192.5, 1024 173.7→182.2 tok/s (current 1024 had only 1 full-length repetition; other 4 hit early EOS). The implementation/binary is effectively the same; observed differences are run-to-run variance, not a new performance gain.

2. **How close is ENR to Ollama on Llama 3.2 3B?** Decode throughput is **72.9%, 74.2%, 74.2%, 70.5%** of Ollama at 32/128/512/1024 (all below the 90% target). Warm TTFT ratios are **3.15x/2.11x/1.45x/1.51x/2.28x/3.35x/5.15x/6.94x** at 32/128/512/1024/4K/8K/16K/32K (all above 110%). Prompt processing is 8.9–32.7% of Ollama. Concurrent level-4 aggregate throughput is 68.7% of Ollama. Loading is the only area where ENR is faster: load 1.48 s vs 3.43 s and cold-first-token 2.58 s vs 3.52 s; warm short TTFT 0.055 s vs 0.016 s.

3. **Can ENR execute MIMO natively on GPU?** YES for short prompts — backend `ENR_NATIVE`, `cuda`, ~8.7 GiB VRAM, real API generation 5/5 at 32/128/512/1024 output tokens, Java real-forward profile shows hybrid GPU kernels (`delta_rule_batch`, `conv1d_batch_causal_silu`, `rmsnorm_gated_silu`, `rope_half_batch`, `gemv_q8_0_batch_exact`, etc.) and empty `cpuFallbackCounts()`. NO for robust/long workloads — 512-token prefill OOM after one success, 1,024-token prefill could not complete, long-context quality OOM, and concurrent level-2 requests crash the JVM in `libcuda.so.1` with SIGSEGV.

4. **Can Ollama execute the same MIMO artifact?** YES. `mimo-oracle:latest` uses the bit-identical blob `c97c89...`; Ollama completed all prefill 32–1024 (5/5 each), all generation sizes 32/512/1024/128 (5/5 each), all concurrency levels 1/2/4/8 with 0 failures, all 20 quality prompts (19/20 checks; both engines failed only the ambiguous extract_csv prompt), and 2,021 requests / 129,344 tokens / 0 errors in 30-minute stability.

5. **Which engine provides better MIMO performance?** Ollama by a wide margin on every comparable metric: cold first token 5.48 s vs ENR ~16.15 s (lazy 9.5 GB upload); prefill 32/128/512 0.135/0.153/0.247 s vs ENR 0.679/2.388/23.96 s (2.5–~97× slower; ENR 512 fails afterward); decode 32/128/512/1024 85.46/85.08/84.58/84.25 tok/s vs ENR 11.04/10.21/7.43/5.32 tok/s (ENR = 12.9%/12.0%/8.8%/6.3% of Ollama); concurrency ENR fails all level ≥2 while Ollama completes all. MIMO cannot be claimed as an ENR advantage on this host.

6. **Which operations remain the main bottlenecks?** Llama ENR decode is bounded by Q4_K dequant/FMA instruction throughput and host launch/dispatch overhead; real-model prefill profiler at 1024 tokens shows projection/GEMM 144.1 ms, attention 51.4 ms, norm/activation 5.7 ms, KV write 0.28 ms, rope 1.08 ms, host launch 3.6 ms (non-kernel wall 6.6 ms) out of 209.1 ms; attention grows sharply at 4K–32K. MIMO ENR is bound by host/JVM memory allocation and orchestration (heap grew to ~21 GB during stability; OOM on long prompts), slow token-by-token Q8 decode with poor GPU utilization (~26% mean generation, 34% stability), and lack of concurrency-safe execution (native SIGSEGV).

7. **Does ENR preserve output correctness?** YES for Llama: 17/20 objective checks equal Ollama 17/20, with identical model errors on three prompts and only formatting/whitespace differences on the two JSON/Java divergences; JSON parsing, Java compilation, exact long-context retrieval (`COBALT-2749`, `ZEBRA-8317`), EOS/stop behavior all pass. ENR also preserves short-prompt MIMO output equality with Ollama (all 18 executed short prompts same normalized answers), but fails long-context MIMO OOM while Ollama returns exact answers. Qwen4 ENR produced real output but its API output repeated the prompt (`The capital of France is **`); DeepSeek ENR rejected.

8. **Which architectures have real-model end-to-end verification?** Llama: YES both ENR and Ollama. MIMO/Qwen35: YES short prompts on both; ENR FAIL/LIMITED on prefill/longcontext/concurrency; Ollama fully verified. Qwen4: ENR real generation YES (slow), Ollama NOT SUPPORTED (`unknown pre-tokenizer type: 'qwen4'`). DeepSeek: ENR BLOCKED (`MLA_LEGACY_KV_B`), Ollama real generation YES (`4`). Additional qwen35 `qwen3.8` artifact was discovered but not substituted; ENR metadata probe rejects `d_model 5120 not divisible by num_heads 24`.

9. **Is GPU execution genuinely being used?** YES. Llama ENR reports `ENR_NATIVE`/`fused_cuda`, GPU utilization up to 100%, power up to ~295 W, ~2.5–2.7 GiB loaded VRAM; MIMO ENR `ENR_NATIVE`/`cuda` with ~8.7 GiB VRAM and profiler-confirmed GPU kernel calls (474 kernels/warm 12-token forward, 54.9 ms kernel time); Qwen4 ENR CUDA ~6.2 GiB; Ollama uses GPU (`llama-server` ~8.5 GiB MIMO, ~2.7 GiB Llama). No inference is silently CPU-fallback for the counted hybrid ops (`fallbacks={}`); host orchestration and OOM failures remain real limitations.

10. **Is ENR stable under sustained load?** The four 30-minute single-stream stability runs completed with 0 errors/0 CUDA OOM and successful recovery: Llama ENR 2537 req/0 err/324736 tokens, Llama Ollama 3502 req/0 err/448256 tokens, MIMO ENR 298 req/0 err/19072 tokens, MIMO Ollama 2021 req/0 err/129344 tokens. However, MIMO ENR is **not robust**: heap/RSS grew steadily during its 30-min run (to ~20.9 GB heap/~23.9 GB RSS), and it OOMs on 512/1000-token prompts and crashes in native libcuda on level-2 concurrency. Llama ENR 30-min VRAM stayed bounded (~2.6 GiB) with modest RSS ~4.5 GB.

11. **Can ENR replace Ollama for the tested workload?** **NO.** For Llama 3.2 3B, ENR is correct but misses every performance target (decode ~71–74% of Ollama, TTFT 1.45–6.94×, prompt processing 8.9–32.7%, concurrency 4 ~69%). For MIMO it is dramatically slower, OOMs on realistic long prompts, and crashes under concurrent requests while Ollama handles the byte-identical artifact correctly and faster. DeepSeek native generation is blocked and Qwen4 ENR is slow while Ollama cannot load it. ENR is useful as a correctness-capable native fallback for short Llama/MIMO prompts, but not a replacement for Ollama for this workload.


**Final verdict: NO — ENR is not ready to replace Ollama for the tested workload.**