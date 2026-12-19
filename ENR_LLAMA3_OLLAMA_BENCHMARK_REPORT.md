# ENR Native Llama3Adapter vs Ollama — Comprehensive Read-Only Benchmark Report

**Benchmark date:** 2026-12-18T20:41:37+0100  
**Model:** `Llama-3.2-3B-Instruct-Q4_K_M.gguf` (2,019,377,376 bytes, SHA-256 `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`)  
**Hardware:** NVIDIA GeForce RTX 5070 Ti 16,303 MiB, driver 595.112.07 (CUDA driver API 13020), 2× AMD EPYC 7302, 121 GiB RAM  
**Runtime:** ENR current built jars (uncommitted working tree revision `c7904bc0e4c18c5a515b6eef7a373021c34173c4`), Java 25; Ollama 0.40.16; NVIDIA CUDA toolkit/nvcc not installed (driver-only runtime).  
**Mode:** Strict READ-ONLY benchmark. No ENR source, PTX, kernel, Java, Maven, model, configuration, driver or service was modified. No Git mutation was performed.

---

## 1. Executive Summary and Final Decision

## FINAL DECISION: **FAIL** — NOT PRODUCTION-READY UNDER THE ACCEPTANCE CRITERIA

ENR's native Llama3Adapter executes the model on the GPU through the expected fused CUDA path and delivers **strong decode throughput** (ENR is faster than Ollama at every tested output length, 1.10×–1.31× on decode tok/s) and **functionally equivalent quality** on the objective 8-category suite. The model artifacts are byte-identical and prepared Mode 2 prompts tokenize to the same token counts on both engines.

However, the benchmark found **critical correctness/reliability and acceptance failures** that prevent a PASS or CONDITIONAL PASS:

1. **Prompt-processing throughput fails the ≥90% Ollama target at every tested length**: ENR/Ollama server-prefill tok/s ratio is 0.475× (32 tokens), 0.637× (128), 0.690× (512), 0.793× (2048), and 0.871×/0.810×/0.745×/0.696×/0.679× at 1K/4K/8K/16K/32K.
2. **TTFT strict threshold fails at 32 tokens**: client-observed streaming TTFT median is 17.02 ms (ENR) vs 15.09 ms (Ollama), ratio 1.128× (>1.10×); 128/512/2048 pass at 0.84×/0.64×/0.60×.
3. **Intermittent CUDA context failures (HTTP 500) on first inference after load/reload**: ENR load cycle 0 returned `CUDA backend initialization failed: cuModuleLoadData failed: 201`; primary API warmup and chat blocking also returned 500 with the same error; root cause visible in source: `CudaBackend.ensureReady()` calls `initModule()` before `bindContext()`, and `initModule()` uses the shared CUDA context without making it current on the request thread.
4. **Concurrency 8 produces uncontrolled HTTP 500 failures**: main suite concurrency-8 round 0 had **7/8 failures** with `CUDA synchronize failed: cuCtxSynchronize failed: 201`; supplemental stress rounds had 1/3 rounds with 7/8 failures. Levels 1/2/4 were clean; Ollama was clean at all levels.
5. **Cancellation API is a no-op for request_id-only callers**: `/api/v1/inference/cancel` returned `{"cancelled":true}` but all 512/512 token events continued and the stream ended normally; source confirms `cancelStream()` only cancels when `sessionId != null`.
6. **Mode 1 chat template is not input-equivalent**: ENR injects `Today Date: 18 Dec 2026` into the Llama 3 system header; on every quality prompt ENR reported **+10 prompt tokens** versus Ollama (e.g., 49 vs 39; long context 2914 vs 2904). Mode 2 token counts were equal for prepared prompts, but free-form greedy outputs still diverged on some prompts (exact text match 3/5 for 32-token generation, 0/5 for 128/512/1024) despite matched effective sampling.
7. **Long-context memory overhead**: at 32K prompt ENR GPU telemetry peak reached **11,993 MiB** vs Ollama **8,650 MiB** (+3.34 GiB), explained by ENR's dynamic float32 KV cache (~7.5 GiB KV) plus 2.01 GiB weights; after request/unload ENR releases model allocation to 0 bytes and retains ~314 MiB for the process-wide shared CUDA context.

**30-minute stability:** Ollama **PASS** — 1830.4 s continuous, 2830 requests, 0 failures, reload OK. **ENR primary stability FAILED/BLOCKED** — setup warmup returned HTTP 500 `cuModuleLoadData failed: 201` on 6/6 attempts; the 1830 s loop then recorded **2427189 failed requests / 0 successes** with GPU idle (telemetry ~1581 MiB, no weights uploaded). An explicit unload/reload recovered (reload warmup 200, prefill ~789 ms). A separate ENR stability retry after explicit reload completed 1830.4 s, 3435 requests, failures=0, reload=True. The primary ENR stability failure, concurrency failures and lifecycle/API defects remain blocking; detailed results are in Section 15.

**Recommended disposition:** Do not declare production readiness from this build. The findings require source fixes (CUDA context binding before module load under per-request threads, proper thread/context serialization for concurrency, cancel-by-request-id implementation, raw API sampling option parity, template decision/date policy, prompt-processing optimization, and KV memory optimization) followed by a fresh benchmark. No optimization was performed during this READ-ONLY phase.

---

## 2. Benchmark Metadata, Scope and Read-Only Compliance

- **Scope:** Llama 3 architecture only (`Llama3Adapter`, `AbstractStandardTransformerAdapter`, `ArchitectureRegistry`, `ArchitectureDescriptor`, `ExecutionPlanner`, `GpuTransformer`, `CudaBackend`, GGUF loader/model source, tokenizer/chat template, prefill/decode kernels, KV cache, lifecycle, HTTP API). No non-Llama architecture was benchmarked or attributed to Llama 3.
- **Model artifact:** ENR `~/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf` vs Ollama blob `sha256-dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`.
- **Read-only controls:** No source/config/PTX/Java/Maven build/model/driver/Ollama service changes; no Git add/commit/push/reset/clean/checkout/restore/stash. Existing uncommitted changes and all pre-existing processes were preserved. The pre-existing ENR service pid 3242766 (API 28780) was stale/CPU-configured and deliberately not restarted or reconfigured; it was not used for CUDA measurements.
- **Ephemeral benchmark server:** `EnrBenchServer.java` on `127.0.0.1:28790` launched from existing built JARs with temp config under `/tmp/opencode/enrbench/` (`preferred_backend: cuda`, `allow_cuda_fallback: false`, `provider_mode: ENR_NATIVE`, `max_concurrent_sessions: 16`). Harness sources and raw outputs were kept under `/tmp/opencode/enrbench/`.
- **Ollama:** Existing `/usr/local/bin/ollama serve` pid 6861 (127.0.0.1:11434, version 0.40.16) was used as-is; only model load/unload via API and request benchmarking were performed. Ollama was not restarted or reconfigured.
- **No optimization during benchmark:** All performance and quality measurements are of the current unmodified working-tree build; no optimization or rebenchmark was attempted.
- **Result labels used:** `MEASURED` (direct timing/telemetry/output), `DERIVED` (medians, ratios, percentiles, deltas), `ESTIMATED` (explicit theoretical calculations), `NOT VERIFIED` (not executed or not measurable through available APIs). Equivalence labels: `EQUIVALENT`, `PARTIALLY EQUIVALENT`, `NON-EQUIVALENT`, `NOT MEASURED`.

## 3. Environment and Runtime Identity

| Item | Value |
| --- | --- |
| OS | Ubuntu 24.04.5 LTS |
| Kernel | Linux petr-rome2-epyc 7.0.0-44-generic #44~24.04.1-Ubuntu SMP PREEMPT_DYNAMIC Tue Nov 10 20:33:11 UTC 2 x86_64 x86_64 x86_64 GNU/Linux |
| CPU | CPU(s):                                  64<br>Model name:                              AMD EPYC 7302 16-Core Processor<br>Thread(s) per core:                      2<br>Core(s) per socket:                      16<br>Socket(s):                               2<br>CPU(s) scaling MHz:                      52% |
| Memory | total        used        free      shared  buff/cache   available<br>Mem:           121Gi        34Gi        35Gi       167Mi        51Gi        87Gi |
| GPU / driver | name, driver_version, memory.total [MiB], memory.used [MiB], power.limit [W], clocks.max.sm [MHz], clocks.max.memory [MHz]<br>NVIDIA GeForce RTX 5070 Ti, 595.112.07, 16303 MiB, 1579 MiB, 300.00 W, 3090 MHz, 14001 MHz |
| CUDA toolkit (`nvcc`) | NOT_INSTALLED |
| Java | Picked up JAVA_TOOL_OPTIONS: -Djdk.xml.maxGeneralEntitySizeLimit=0 -Djdk.xml.totalEntitySizeLimit=0 -Djdk.xml.entityReplacementLimit=0<br>openjdk version "25.0.5.1" 2026-11-17<br>OpenJDK Runtime Environment (build 25.0.5.1+2-1-24.04.1-Ubuntu)<br>OpenJDK 64-Bit Server VM (build 25.0.5.1+2-1-24.04.1-Ubuntu, mixed mode, sharing) |
| Ollama version | {"version":"0.40.16"} |
| Git revision | c7904bc0e4c18c5a515b6eef7a373021c34173c4 |
| Git branch | master |
| Git status porcelain SHA-256 (preserved uncommitted changes) | bfcc3a53b1b2d5cd6fc35db047ac4c4a616961d25c1f018da542fff155223602 |
| ENR pre-existing service pid 3242766 status | {"running":true,"version":"2.6.12","uptime_ms":53174035,"models_loaded":10,"sessions_active":0,"total_requests":3,"total_generated_tokens":12,"tokens_per_second":0.19} |

### 3.1 Built JAR and PTX Identity (current working-tree artifacts, not rebuilt in this phase)

| JAR | mtime | bytes | SHA-256 |
| --- | --- | --- | --- |
| enr-server-2.6.12-SNAPSHOT.jar | 2026-12-17T19:43:28 | 105714 | a4d151eec2f1cedf9acc6706b2ea287aa915260d140d9d8da55269493141ea7a |
| enr-cli-2.6.12-SNAPSHOT.jar | 2026-12-18T05:55:11 | 925433 | 3a1fd55be5298838dca9d097ea8d0b2cc17efb05e82c589ada1b7ebd2276879d |
| enr-runtime-2.6.12-SNAPSHOT.jar | 2026-12-18T19:47:53 | 53727 | d1265ddd489aacbd7ec8bc22cba20700c6b3927a4ae95bc9a8c30b36961a347e |
| enr-java-api-2.6.12-SNAPSHOT.jar | 2026-12-17T19:43:28 | 18287 | ec761f72c30ff41416cc8eb38920757b37b70929d74c6a22e465749082c57b35 |
| enr-tokenizer-2.6.12-SNAPSHOT.jar | 2026-12-18T18:35:27 | 13901 | d797b28d072c750b4b49ff242748e18f2346f7d5ff2f7e29fff78f084de0acb8 |
| enr-compute-cpu-2.6.12-SNAPSHOT.jar | 2026-12-18T18:35:27 | 8276 | c32fa23293ec0c895b028524c3531eadab22cb98f2673db8352ae99e7986ca91 |
| enr-core-2.6.12-SNAPSHOT.jar | 2026-12-18T18:35:26 | 42449 | e00d3833533d566a33709203986538533e2009e6140f500e533c4989ef7b07de |
| enr-tests-2.6.12-SNAPSHOT.jar | 2026-12-17T19:43:29 | 1502 | 1481cfb753153545fda26078bc6d8a28afee1bdf8d61724a086887f9d5940759 |
| enr-compute-2.6.12-SNAPSHOT.jar | 2026-12-18T18:35:27 | 8191 | b8469945ac7bf6d3ecb90f376008d046b4d48fb2ec254ca9fe61e8a4339d67a2 |
| enr-manager-2.6.12-SNAPSHOT.jar | 2026-12-17T21:47:57 | 222324 | 91daae58f0a6ebc0617c67104b7137b72e28be80714d39fe475346138faad510 |
| enr-inference-2.6.12-SNAPSHOT.jar | 2026-12-18T18:35:28 | 129598 | d43506f318997e84d03fc424ea5b59b893ee38218e0f340f40cb20cbc8e3e3db |
| enr-model-loader-2.6.12-SNAPSHOT.jar | 2026-12-18T18:35:27 | 71630 | 677fd8ec9c709055be18ebfb00cf3ccdfb8810fa397868070840ceb8f5210bd3 |
| enr-compute-cuda-2.6.12-SNAPSHOT.jar | 2026-12-18T19:44:19 | 356685 | 977b79a40c66c34f449db0d59847fd8c38000e2fa85069e2aba0a0fb11c5261a |

| PTX resource | SHA-256 |
| --- | --- |
| enr_prefill_kernels.ptx | fa3aad60472cbc263c090127a7e74e11ff7102a65d5603b51a0b3fdb2c0c5c3a |
| enr_hybrid_kernels.ptx | 5657a9231f726da9fa93850c93e3000be8fe21e2b77cdbe294f81ccdbb09f8cf |
| enr_quant_kernels.ptx | 0851160720223c61fedcc639bdc0d199084a54ec4c28f7bed5156db0abe91c84 |
| fused_kernels.ptx | d0d69e28613205d5cb079083d54af4f49365a4833fc700cd4ca1341406aa07ea |

- **Runtime adapter:** `ai.enr.inference.arch.Llama3Adapter`, id `llama3`, executor kind `STANDARD`, recognizes `llama` = `True` (MEASURED).
- **Runtime execution path:** `fused_cuda`, fused=`True`, fallback=`None`, transformer=`ai.enr.runtime.GpuTransformer`, backend=`cuda` (MEASURED).
- **Runtime flags:** `{"attentionKeyTile": 32, "attentionWarps": 8, "useDp4aAdd": false, "useDp4aGate": false, "useMmaAttention": true, "useMmq": false, "useMmqMma": true}` (MEASURED via reflection).
- **Model metadata:** architecture=`llama`, blocks=28, d_model=3072, heads=24, kv_heads=8, head_dim=128, dff=8192, max_seq_len=131072, vocab=128256, parameters=3212749888, tensors=255, quant payload=2010839040 bytes (MEASURED).
- **Tensor types:** `{"F32/F32": {"bytes": -1, "count": 58}, "ggml_12": {"bytes": 1362493440, "count": 168}, "ggml_14": {"bytes": 648345600, "count": 29}}` (MEASURED).
- **Tokenizer:** bos=128000, eos=128009, pre=`llama-bpe`, merges=280147, chat template len=3827, template SHA-256=`5816fce10444e03c2e9ee1ef8a4a1ea61ae7e69e438613f3b17b69d0426223a4` (MEASURED).
- **Load phases (direct fresh-JVM runtime probe):** metadata/model load `2342` ms, `vram_after_load_bytes=0` (lazy upload); first warmup inference `924.56` ms uploads weights and module to `vram_after_warmup_bytes=2011772928`, `peak_vram_bytes=2071541760` (MEASURED).

## 4. Model Artifact Equivalence and Fairness Verification

| Artifact | Path | Bytes | SHA-256 |
| --- | --- | --- | --- |
| ENR model | /home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf | 2019377376 | dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff |
| Ollama blob | /usr/share/ollama/.ollama/models/blobs/sha256-dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff | 2019377376 | dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff |

- **Artifact equivalence: EQUIVALENT (MEASURED).** Both files are byte-identical (same size and SHA-256).
- **Mode 1 standard chat API (ENR `/api/v1/chat` vs Ollama `/api/chat`): PARTIALLY EQUIVALENT.** Both use the required deterministic settings `temperature=0, top_p=1.0, top_k=0, repeat_penalty=1.0, seed=42`. ENR `ChatTemplates.renderLlama3Template` injects `Cutting Knowledge Date: December 2023` **and `Today Date: 18 Dec 2026`**; Ollama's Modelfile template injects only the cutting knowledge date. Observed ENR prompt_tokens are exactly **+10** vs Ollama for every quality prompt (49 vs 39, 71 vs 61, 79 vs 69, 75 vs 65, 124 vs 114, 87 vs 77, 66 vs 56, 2914 vs 2904).
- **Mode 2 raw prompt API (ENR `/api/v1/inference` vs Ollama `/api/generate` raw=true): PARTIALLY EQUIVALENT for API contract; EQUIVALENT for prepared-prompt token counts.** ENR raw API parses only `max_tokens`, `temperature`, and `seed`; `top_p`, `top_k`, and `repeat_penalty` sent by callers are ignored and `SamplingConfig.defaults()` applies (`top_p=0.9, top_k=40, repeat_penalty=1.1`). To keep the comparison fair, Ollama raw requests were configured with the matching effective values (`temperature=0, top_p=0.9, top_k=40, repeat_penalty=1.1, seed=42`, `cache_prompt:false`).
- **Prepared prompt token-count parity (MEASURED):** TTFT blocking pairs 20/20 equal; long-context pairs 15/15 equal; generation prompt pairs 20/20 equal. ENR prepended explicit `<|begin_of_text|>` (BOS token 128000) while Ollama raw adds BOS; reported prompt tokens equal prepared token count + 1 in all checked prepared prompts.
- **Raw output textual equivalence: PARTIALLY EQUIVALENT / NON-IDENTICAL on free-form long generation (MEASURED).** Exact text matches between engines under matched effective sampling: 32-token generation 3/5; 128/512/1024 0/5. First divergence for gen_128 rep0 occurred at character 88; both remain coherent and deterministic per engine. Prepared prompt text and token counts are equivalent; numerical quantization/sampling-penalty path differences can change greedy trajectories.
- **Fairness controls:** same model bytes, same prompt text/token counts (Mode 2), same deterministic sampling settings/effective values, unique first tokens per variant to avoid Ollama prefix cache reuse (observed `prompt_eval_cached_count=1` = BOS), both engines separately resident (only one model on GPU during each main engine suite), telemetry sampled at 1 s, test order Ollama → ENR → reverse-order spot check ENR → Ollama.

## 5. Execution Path Verification (GGUF → Adapter → Tensor Mapping → Kernels)

- Adapter selection: `ArchitectureRegistry.withBuiltins().find("llama")` → `ai.enr.inference.arch.Llama3Adapter` id `llama3` (MEASURED; no other architecture adapter selected).
- Tensor mapping/quantization compatibility: 255 tensors mapped, including 168 `ggml_12` (Q4_K, 1,362,493,440 bytes), 29 `ggml_14` (Q6_K, 648,345,600 bytes), 58 F32 norms (MEASURED). `token_embd.weight` is Q6_K quantized (`ggml_14`, 323,205,120 bytes); `output` tied embedding path used; per-block Q4_K/Q6_K mix confirmed (e.g., `blk.0.ffn_gate`/`ffn_up`/`attn_q`/`attn_k`/`attn_output` Q4_K; `attn_v`/`ffn_down` Q6_K; norms F32).
- `GpuTransformer` fused path active: `fused=true`, `fallbackReason=null`, `executionPath=fused_cuda`, backend `cuda`, no CPU fallback. ModelInstance warmup allocated `2,011,772,928` B weights and peak `2,071,541,760` B; after unload `CudaBackend.allocatedVramBytes()=0` and model list size 0 (MEASURED).
- **Prefill kernel dispatch profile (24-token prompt, 4 generated tokens; MEASURED):**
| Kernel | Calls | Kernel ms | Host ms |
| --- | --- | --- | --- |
| gemm_q4_k_mmq_mma | 168 | 10.069 | 1.701 |
| gemm_q6_k_mmq_mma | 28 | 4.364 | 0.269 |
| gate_up_silu_q4_k | 84 | 3.860 | 0.501 |
| gemv_q4_k_add | 126 | 2.314 | 0.767 |
| quantize_x_mmq_q8_1 | 196 | 1.997 | 2.084 |
| qkv_rope_fused | 84 | 1.718 | 0.767 |
| gemv_q6_k_warp | 4 | 1.541 | 0.022 |
| rmsnorm | 228 | 1.362 | 1.696 |
| gemv_q6_k_add | 42 | 1.236 | 0.230 |
| attention_prefill_mma_mw | 28 | 0.486 | 0.357 |
| attention_decode_warps | 84 | 0.427 | 0.596 |
| kv_append_batch | 28 | 0.293 | 0.386 |
| rope_llama_batch | 56 | 0.250 | 0.716 |
| add_inplace | 56 | 0.155 | 0.468 |
| embedding_batch_q6_k | 1 | 0.140 | 0.120 |
| silu_mul | 28 | 0.087 | 0.240 |
| embedding | 3 | 0.060 | 0.030 |

  Prefill uses `gemm_q4_k_mmq_mma` (168 calls), `gemm_q6_k_mmq_mma` (28 calls), `quantize_x_mmq_q8_1` (196 calls), and `attention_prefill_mma_mw` (28 calls) — the INT8 Tensor-Core MMQ path and multi-warp attention kernel. No FP16-MMA GEMM (`gemm_q4_k_mma`, `gemm_q6_k_mma`, `gemm_f16_mma`), no DP4A MMQ (`gemm_q4_k_mmq`, `gemv_q4_k_dp4a`), no CPU kernel appears in the profile.
- **Decode kernel dispatch profile (1-token prompt, 8 generated tokens; MEASURED):**
| Kernel | Calls | Kernel ms | Host ms |
| --- | --- | --- | --- |
| gate_up_silu_q4_k | 224 | 9.997 | 1.287 |
| gemv_q4_k_add | 336 | 6.066 | 1.736 |
| qkv_rope_fused | 224 | 4.462 | 1.891 |
| gemv_q6_k_add | 112 | 3.304 | 0.595 |
| gemv_q6_k_warp | 8 | 3.063 | 0.041 |
| rmsnorm | 456 | 2.253 | 2.427 |
| attention_decode_warps | 224 | 1.134 | 1.569 |
| embedding | 8 | 0.196 | 0.142 |

  Decode uses `gate_up_silu_q4_k`, `gemv_q4_k_add`, `qkv_rope_fused`, `gemv_q6_k_add`, `gemv_q6_k_warp`, `rmsnorm`, `attention_decode_warps`, `embedding`; no CPU/FP16/DP4A fallback. Default flags confirm `useMmqMma=true`, `useMmq=false`, `useMmaAttention=true`, `attentionWarps=8`, `attentionKeyTile=32`, `useDp4aGate=false`, `useDp4aAdd=false` (MEASURED).

## 6. Sampling Configuration, Prompt/Token Fairness and Template Differences

| Mode | Engine | Effective sampling | Notes |
| --- | --- | --- | --- |
| Mode 1 standard chat | ENR /api/v1/chat | temperature 0.0, top_p 1.0, top_k 0, repeat_penalty 1.0, seed 42, max_tokens 512, num_ctx 8192 requested | Template adds system `Today Date: 18 Dec 2026` (+10 prompt tokens vs Ollama) |
| Mode 1 standard chat | Ollama /api/chat | temperature 0.0, top_p 1.0, top_k 0, repeat_penalty 1.0, seed 42, num_predict 512, num_ctx 8192 | Modelfile template includes Cutting Knowledge Date only |
| Mode 2 raw API | ENR /api/v1/inference | temperature 0.0, seed 42; top_p 0.9, top_k 40, repeat_penalty 1.1 effective defaults (top_p/top_k/repeat_penalty ignored by API parser) | Prepared prompt prepended with explicit BOS text; deterministic greedy argmax after penalty |
| Mode 2 raw API | Ollama /api/generate raw | temperature 0.0, top_p 0.9, top_k 40, repeat_penalty 1.1, seed 42, cache_prompt false | Auto BOS; matching effective sampling; unique first token per variant avoids prefix cache |

- **Deterministic observations:** ENR raw prompt executed with default repeat_penalty=1.1 is not pure argmax without penalty; with temperature=0 it applies repeat penalty before argmax. Quality Mode 1 outputs were exactly reproducible across two runs for all 8 categories on both engines (MEASURED).
- **Output counting:** Threaded/generated token counts from each response were recorded; requested token counts are never treated as generated. All generation targets 32/128/512/1024 produced exactly the requested token count (the chosen prompt reaches max length without early EOS); per-rep actual counts are in raw JSON/CSV.
- **Ollama prompt cache control:** Unique first token per prompt variant; all blocking TTFT/long-context records report `prompt_eval_cached_count=1` (BOS only). Ollama raw prompt token count (`prompt_eval_count`) still reports total prompt tokens including cached BOS; both full and uncached throughput definitions are recorded (raw JSON).
- **Ollama token-ID API limitation:** Ollama 0.40.16 exposes no raw token-ID input endpoint; identical token feeding was achieved by identical prompt text plus independently verified equal token counts (not by sending token ID arrays). This is a documented limitation: true token-ID injection is NOT VERIFIED.

## 7. Test Methodology and Measurement Definitions

- **Test order:** Main suite Ollama → ENR; reverse-order spot check ENR → Ollama (Section 19). Test A load cycles, B TTFT/prefill, C generation, D long context, G concurrency/lifecycle were run per engine; quality and API/streaming suites run Ollama then ENR; 30-min stability run Ollama then ENR sequentially with no concurrent GPU workload.
- **Test A:** 3 unload→load cycles per engine (cycle 0 initial unloaded reload; cycles 1–2 page-cache-warm reloads), first inference and warm already-loaded inference. Ollama unloaded with `keep_alive=0`; ENR unloaded via `/api/v1/models/unload`; GPU memory sampled by `nvidia-smi`.
- **Test B:** 32/128/512/2048 token exact prompts; 5 blocking reps for server prefill (`max_tokens=1`) + 5 distinct streaming reps for client TTFT (first token event time). Server time definitions: ENR `prefill_ms` (excludes tokenization, includes prompt pass); Ollama `prompt_eval_duration` (ns→ms). Client TTFT measured from request start to first content token event/line.
- **Test C:** 32/128/512/1024 requested generated tokens; 5 unique prompt variants each; blocking raw API; actual generated tokens/EOS verified; decode throughput definitions: ENR `(generated_tokens-1)/decode_ms` (server `decode_ms` excludes first token; matches server field `decode_tokens_per_second`), Ollama `eval_count/eval_duration`; wall throughput `actual_generated/wall_ms`; both reported.
- **Test D:** 1024/4096/8192/16384/32768 exact prompt tokens; 3 variants each; Ollama `num_ctx=40960` fixed (requires context reload, warmup recorded; no truncation; prompt tokens reported 32769 including BOS); ENR dynamic context; max_tokens=1; GPU memory snapshots around requests + 1 s telemetry; 1 s telemetry phase peak reported.
- **Test E/F:** 1 s telemetry (`nvidia-smi` GPU utilization/memory/power/temp/SM+mem clocks; `/proc/stat` CPU; `/proc/<pid>` RSS/HWM; `jstat -gc` JVM heap/G C 5 s; Ollama runner/serve RSS; ENR runtime metrics). Peak GPU memory and process/JVM memory reported per phase; unload memory checked by `allocatedVramBytes`/`nvidia-smi` and model list.
- **Test G:** Concurrency 1/2/4/8; 2 rounds each (30 unique 32-token prompts, 64 generated tokens each); barrier-synchronized starts; success/error counts, total wall, aggregate generated tok/s, per-request latency; plus 3 supplemental 8-way stress rounds.
- **Test H:** 30.5 min (1830 s) continuous sequential generation per engine (64-token prompt, 128 generated tokens, 128 cycling unique prompts) with 1 s telemetry, per-request JSON/CSV, snapshots at 0/1/5/10/20/30 min, followed by unload/reload verification. No concurrent GPU workload. Detailed results in Section 15.
- **Test I:** 8 categories × 2 repetitions per engine with standard chat APIs; objective checks: contains Paris; logic yes/Lazzi; math contains 270; Java class compile/run with `javac`/`java` tests; debug max method compile/run including negative/MIN_VALUE tests; strict JSON parse/keys/values/no fences; exactly 3 bullet lines; long-context needle `ORION-7421`; exact text reproducibility; full prompts/outputs in `ENR_LLAMA3_OLLAMA_QUALITY.json`.
- **Labels:** every table below states MEASURED/DERIVED; theoretical or unexecuted items are labeled ESTIMATED/NOT VERIFIED in Sections 17/22/23.

## 8. Test A — Cold/Warm Model Load and First Inference

| Engine | Cycle | Label | ENR load API ms | First infer wall ms | Ollama load_ms | Warm wall ms | ENR first prefill ms | GPU before MiB | GPU after first MiB | GPU after unload MiB | HTTP | Error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enr | 0 | initial_unloaded_reload_first | 1656.1 | 8.7 | n/a | 4.37 | 0.0 | 1511.0 | 1511.0 | 1511.0 | 500 | CUDA backend initialization failed: cuModuleLoadData failed: 201 |
| enr | 1 | subsequent_unloaded_reload_warm_pagecache | 2166.2 | 834.3 | n/a | 17.43 | 830.7 | 1511.0 | 3537.0 | 1517.0 | 200 |  |
| enr | 2 | subsequent_unloaded_reload_warm_pagecache | 1827.7 | 967.9 | n/a | 17.81 | 964.1 | 1517.0 | 3537.0 | 1523.0 | 200 |  |
| ollama | 0 | initial_unloaded_reload_first | n/a | 2909.9 | 2849.8 | 13.82 | 1.183 | 1511.0 | 4216.0 | 1534.0 | 200 |  |
| ollama | 1 | subsequent_unloaded_reload_warm_pagecache | n/a | 2833.1 | 2778.0 | 26.19 | 1.718 | 1511.0 | 4216.0 | 1738.0 | 200 |  |
| ollama | 2 | subsequent_unloaded_reload_warm_pagecache | n/a | 2773.9 | 2720.1 | 17.04 | 1.499 | 1511.0 | 4216.0 | 1738.0 | 200 |  |

- **Ollama (MEASURED, clean isolated rerun):** cold load wall 2773.9–2909.9 ms, server `load_duration` 2720.1–2849.8 ms; warm already-loaded inference 13.8–26.2 ms with `load_duration` 1.18–1.72 ms; GPU before/after first infer 1511.0/4216.0 MiB (Ollama model VRAM 2,561,000,078 B = 2,442 MiB); after unload GPU 1534.0–1738.0 MiB with `/api/ps` empty (driver reclaim lag observed in 0.8 s snapshot).
- **ENR (MEASURED, including failure):** `loadModel` API wall 1656.1–2166.2 ms returns metadata/ready state with `vram_after_load_bytes=0` (lazy upload). On successful reload cycles 1–2, first inference wall 834.3 / 967.9 ms (prefill 830.7 / 964.1 ms) uploads weights and initializes CUDA modules (GPU memory rises to ≈3537 MiB), then warm loaded inference 17.43 / 17.81 ms.
- **CRITICAL DEFECT (MEASURED):** ENR cycle 0 first infer and warm infer both returned **HTTP 500**: `CUDA backend initialization failed: cuModuleLoadData failed: 201`. The server remained healthy; subsequent requests after module initialization succeeded. This matches the separate first-request failures in API warmup/chat blocking and is analyzed in Section 21.
- **Unload:** ENR unload returns HTTP 200, model list empty, weights freed (`allocatedVramBytes=0` in direct probe); residual SM/VRAM reported in Section 13.

## 9. Test B — TTFT and Prefill Performance (32, 128, 512, 2048 tokens)

| Prompt tokens | Reported prompt tokens (both) | ENR prefill ms (med) | ENR tok/s | Ollama prompt_eval ms (med) | Ollama tok/s | Prefill ratio ENR/OLL | ENR stream TTFT ms (med) | Ollama stream TTFT ms (med) | TTFT ratio ENR/OLL | ENR stream wall ms | Ollama stream wall ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 33.0 | 15.62 | 2113.2 | 7.42 | 4445.0 | 0.475 | 17.02 | 15.10 | 1.128 | 17.45 | 15.19 |
| 128 | 129.0 | 23.08 | 5588.2 | 14.70 | 8774.9 | 0.637 | 24.52 | 29.19 | 0.840 | 24.91 | 29.31 |
| 512 | 513.0 | 52.82 | 9711.6 | 36.47 | 14066.0 | 0.690 | 53.65 | 83.73 | 0.641 | 54.28 | 83.87 |
| 2048 | 2049.0 | 172.25 | 11895.3 | 136.66 | 14993.3 | 0.793 | 185.03 | 309.02 | 0.599 | 186.68 | 309.22 |

All rows above are **MEASURED** per-rep and **DERIVED** medians/ratios (5 reps each for blocking and streaming; raw per-rep values in `ENR_LLAMA3_OLLAMA_RAW.json`/CSV).

- **Prompt compression/prefill throughput:** ENR server prefill throughput is **below the 90% acceptance target at every length**: 0.475× (32), 0.637× (128), 0.690× (512), 0.793× (2048). This is a clear FAIL for prompt processing.
- **Client streaming TTFT:** ENR is faster than Ollama at 128/512/2048 (0.84×/0.64×/0.60×) because Ollama's client-observed first-token latency includes larger per-request/NDJSON overhead; at 32 tokens ENR is 17.02 ms vs 15.09 ms = **1.128×**, exceeding the strict ≤1.10× TTFT target (absolute difference ≈1.9 ms).
- **Server vs client metric distinction:** Ollama `prompt_eval_duration` excludes client/tokenization overhead; ENR streaming SSE also has client overhead. Both server-prefill and client-TTFT measurements are reported to avoid conflating definitions. ENR `ttft_ms` in blocking responses (not shown above) equals tokenization+prefill+first-token; Ollama has no equivalent server TTFT field.
- **Anomaly recorded:** Ollama first blocking 32-token rep had `prompt_eval_ms=57.5 ms` (cold after context reload/warm state), later reps 7.25–10.44 ms; all 5 reps are retained in raw data, median used.

## 10. Test C — Generation Performance (32, 128, 512, 1024 tokens)

| Target tokens | Actual generated (both) | ENR wall ms | Ollama wall ms | ENR decode ms (med) | Ollama eval ms (med) | ENR decode tok/s | Ollama decode tok/s | Decode ratio ENR/OLL | ENR wall tok/s | Ollama wall tok/s | Wall ratio ENR/OLL | Exact text match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 32 | 146.1 | 181.5 | 121.2 | 153.4 | 255.76 | 208.62 | 1.226 | 219.03 | 176.33 | 1.242 | 3/5 |
| 128 | 128 | 512.2 | 654.5 | 474.3 | 626.2 | 267.78 | 204.41 | 1.310 | 249.90 | 195.57 | 1.278 | 0/5 |
| 512 | 512 | 2235.4 | 2586.0 | 2136.6 | 2527.9 | 239.16 | 202.54 | 1.181 | 229.04 | 197.99 | 1.157 | 0/5 |
| 1024 | 1024 | 4697.0 | 5069.1 | 4522.6 | 4973.8 | 226.20 | 205.88 | 1.099 | 218.01 | 202.01 | 1.079 | 0/5 |

All values **MEASURED**; medians/ratios **DERIVED** (5 unique prompt variants per target per engine; actual generated tokens observed equal to targets in all cases; no EOS truncation).

- **Generation acceptance:** ENR decode throughput ratio vs Ollama is **1.226× (32), 1.310× (128), 1.181× (512), 1.099× (1024)** — **PASS ≥90% target** on every target. Wall throughput ratios are similar (1.242×/1.278×/1.157×/1.079×).
- **Definition note:** ENR `decode_ms` covers decoded tokens after the first token (`decode_tokens_per_second` server formula uses `generated_tokens-1`); Ollama `eval_count/eval_duration` is used. At 1024 tokens the definition difference is <0.1%; wall throughput is provided as an independent cross-check.
- **Output equality:** matched effective sampling yields exact text matches at 32 tokens on 3/5 reps, but 0/5 at 128/512/1024; outputs are deterministic per engine (quality repeats exact), and performance measurement is unaffected by textual divergence. Raw full texts/token IDs/SHA-256 are preserved.

## 11. Test D — Long Context Performance (1K, 4K, 8K, 16K, 32K)

| Context tokens requested | Reported prompt tokens (both) | ENR prefill ms (med) | Ollama prompt_eval ms (med) | ENR tok/s | Ollama tok/s | Prefill ratio ENR/OLL | ENR wall ms (med) | Ollama wall ms (med) | Wall ratio ENR/OLL | ENR GPU after 1st test MiB | Ollama GPU after 1st test MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | 1025 | 84.4 | 73.5 | 12141.4 | 13938.2 | 0.871 | 96.3 | 159.5 | 0.604 | 3537 | 8630 |
| 4096 | 4097 | 368.7 | 298.6 | 11111.6 | 13721.6 | 0.810 | 383.5 | 610.0 | 0.629 | 3537 | 8640 |
| 8192 | 8193 | 866.0 | 645.2 | 9461.2 | 12699.1 | 0.745 | 905.1 | 1297.3 | 0.698 | 3537 | 8642 |
| 16384 | 16385 | 2274.6 | 1584.0 | 7203.5 | 10343.9 | 0.696 | 2304.2 | 2892.8 | 0.796 | 3537 | 8642 |
| 32768 | 32769 | 7032.1 | 4771.8 | 4659.9 | 6867.2 | 0.679 | 7119.5 | 7819.8 | 0.910 | 3537 | 8642 |

All values **MEASURED** (3 reps each; medians/ratios DERIVED). Prompt token counts exactly matched prepared target + 1 BOS (1025, 4097, 8193, 16385, 32769); no truncation or request errors.

- **Prompt-processing acceptance:** ENR is slower than Ollama at every long-context size: server prefill throughput ratio **0.871× (1K), 0.810× (4K), 0.745× (8K), 0.696× (16K), 0.679× (32K)** — **FAIL ≥90% target**.
- **Wall-clock nuance:** Ollama end-to-end wall time is much larger than its reported `prompt_eval_ms` at long context (e.g., 32K: 7819.8 ms wall vs 4771.8 ms prompt_eval), so ENR wall time (7119.5 ms) is comparable/slightly faster end-to-end despite slower server prefill. Both views are reported; acceptance prompt-processing metric uses server prefill throughput.
- **Long-context memory:** ENR 1 s telemetry peak GPU memory during phase = **11,993 MiB** at 32K (weights 2.01 GiB + float32 KV/scratch ≈7.5 GiB + shared context/other apps). Ollama with `num_ctx=40960` fixed allocation peaked at **8,650 MiB** (8,642 MiB after requests). ENR releases session KV after each request (post-request GPU returns to ~3,537 MiB); Ollama keeps its configured context allocation resident. Label: MEASURED peak; explanation DERIVED from `GpuTransformer` float32 KV layout (K/V floats × 28 blocks × 8 kv heads × 128 head_dim).

## 12. Test E — GPU Telemetry (1 s sampling)

All telemetry is **MEASURED** with `nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu,clocks.current.sm,clocks.current.memory --format=csv,noheader,nounits` at ~1 s; CPU `/proc/stat`, process `/proc/<pid>` RSS/HWM, JVM heap via `jstat -gc` every 5 s. Full 1 s records are in `ENR_LLAMA3_OLLAMA_GPU_TELEMETRY.csv` (with `source` column identifying raw run file).

| Telemetry file | Phase | Engine | Samples | GPU mem min MiB | GPU mem max MiB | GPU util max % | Power max W | Temp max C | ENR RSS max MiB | ENR heap max MiB | Ollama runner RSS max MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| telemetry_ollama.csv | A_load | ollama | 29 | 1511.0 | 6248.0 | 63.0 | 63.71 | 42.0 | 3420.3 | 2495.9 | 2314.6 |
| telemetry_ollama.csv | B_ttft_prefill | ollama | 5 | 4218.0 | 4226.0 | 89.0 | 168.97 | 54.0 | 2381.5 | 387.3 | 3615.6 |
| telemetry_ollama.csv | C_generation | ollama | 42 | 4226.0 | 4226.0 | 70.0 | 209.44 | 57.0 | 2381.8 | 391.3 | 4740.6 |
| telemetry_ollama.csv | D_long_context | ollama | 42 | 1511.0 | 8650.0 | 100.0 | 301.39 | 67.0 | 2073.7 | 395.3 | 9194.8 |
| telemetry_ollama.csv | G_concurrency | ollama | 14 | 1511.0 | 4218.0 | 66.0 | 193.92 | 55.0 | 2073.9 | 395.3 | 2174.8 |
| telemetry_ollama.csv | lifecycle | ollama | 23 | 1511.0 | 4216.0 | 39.0 | 146.82 | 48.0 | 2073.9 | 395.3 | 2314.5 |
| telemetry_enr.csv | A_load | enr | 16 | 1511.0 | 3157.0 | 22.0 | 48.94 | 37.0 | 3251.5 | 2395.09 | None |
| telemetry_enr.csv | B_ttft_prefill | enr | 3 | 3675.0 | 4439.0 | 100.0 | 278.9 | 58.0 | 3410.5 | None | None |
| telemetry_enr.csv | C_generation | enr | 38 | 3571.0 | 3823.0 | 94.0 | 296.84 | 66.0 | 5013.7 | 3593.61 | None |
| telemetry_enr.csv | D_long_context | enr | 34 | 3537.0 | 11993.0 | 100.0 | 279.02 | 67.0 | 3650.2 | 2659.91 | None |
| telemetry_enr.csv | G_concurrency | enr | 11 | 1539.0 | 3995.0 | 95.0 | 286.16 | 64.0 | 4237.5 | 2628.84 | None |
| telemetry_enr.csv | lifecycle | enr | 49 | 1545.0 | 3383.0 | 82.0 | 190.62 | 58.0 | 4025.8 | 387.46 | None |
| telemetry_reverse.csv | reverse_spot | enr | 9 | 1577.0 | 3753.0 | 88.0 | 287.1 | 57.0 | 4304.2 | 2463.73 | None |
| telemetry_reverse.csv | reverse_spot | ollama | 9 | 1577.0 | 4292.0 | 65.0 | 188.33 | 50.0 | 2909.3 | 387.07 | 2314.5 |
| telemetry_api.csv | api_streaming | ollama | 10 | 1577.0 | 4288.0 | 0.0 | 175.24 | 43.0 | 1984.0 | 399.07 | 876.5 |
| telemetry_api.csv | api_streaming | enr | 8 | 1577.0 | 3721.0 | 88.0 | 284.24 | 56.0 | 3782.1 | 2559.84 | None |
| telemetry_api.csv | api_concurrency8_stress | enr | 5 | 1579.0 | 4005.0 | 96.0 | 298.12 | 59.0 | 3982.1 | 2679.9 | None |

- **Idle baseline:** initial clean baseline ≈1259 MiB used (IDE 959 MiB + gnome remote desktop daemon 225 MiB + system); with ENR server loaded and Ollama unloaded, ENR weights raise GPU usage to ≈3537 MiB; with Ollama loaded alone, runner holds 2561 MB VRAM and total ≈4216–4226 MiB; both loaded was avoided for main measurements.
- **Peak observed:** ENR 32K context phase 11,993 MiB, GPU util up to 100%, power ~279–302 W, temp up to 67 °C, SM clock up to ~2857 MHz; full clock/power series in telemetry CSV.
- **Load test retry note:** telemetry for Ollama contains the initial A_load run (where ENR was still resident) followed by the clean isolated A_load rerun; the report uses the clean rerun results and raw timestamps distinguish the rows. Analysis for performance charts uses clean B/C/D/G/stability phases.

## 13. Test F — CPU, RSS, JVM Heap, Peak RAM and Unload Memory

| Metric | ENR (Measured) | Ollama (Measured) |
| --- | --- | --- |
| RSS max observed during suite (MiB) | 5013.7 | 9194.8 |
| JVM heap used max (MiB, jstat) | 3865.61 | n/a (native) |
| Ollama serve RSS (MiB) | n/a | 41.7 |
| Model VRAM weight allocation after warmup | 2011772928 B (2,011.8 MiB) | 2,561,000,078 B (2,442 MiB per `ollama ps`) |
| Peak model VRAM during long context | 11,993 MiB total GPU (telemetry peak) / 2,011.8 MiB weights baseline | 8,650 MiB total GPU (40960 ctx fixed) |
| After unload: backend model allocation | 0 B (`allocatedVramBytes=0`, `/api/v1/models` empty) | model removed from `/api/ps`; runner process exits |
| Residual ENR process GPU after unload | ~314 MiB (shared CUDA context in Java process; measured by nvidia-smi compute-apps) | n/a |

- **Unload accounting:** ENR unload releases all cached quantized/scratch/KV allocations (`backend_allocated_after_unload_bytes=0`; direct probe recorded `vram_before_unload_bytes=2011772928`); model list empty; 10 lifecycle cycles each load/infer/unload returned GPU after unload to ~1551–1577 MiB (baseline + residual context, drift ~66 MiB over 10 cycles). Shared CUDA context intentionally persists (~314 MiB process GPU) per source comments; this is measured residual overhead, not model weight retention.
- **CPU:** system CPU usage was low outside request bursts (full per-second CPU% in telemetry CSV); ENR process CPU tracked in telemetry; GPU-bound inference dominates wall time.
- **RAM:** 121 GiB host memory; ENR Java max RSS observed ~5.0 GiB during suite/generation; JVM heap committed/used tracked via `jstat` and reported in telemetry; no OOM/swap events observed.

## 14. Test G — Concurrency (1, 2, 4, 8)

| Engine | Concurrency | Round | Requests | Success | Errors | Total wall ms | Generated tokens | Aggregate tok/s | Latency min ms | Latency median ms | Latency max ms | Error(s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ollama | 1 | 0 | 1 | 1 | 0 | 382.5 | 64 | 167.3 | 381.9 | 381.9 | 381.9 |  |
| ollama | 1 | 1 | 1 | 1 | 0 | 340.3 | 64 | 188.1 | 339.9 | 339.9 | 339.9 |  |
| ollama | 2 | 0 | 2 | 2 | 0 | 673.0 | 128 | 190.2 | 332.9 | 501.9 | 670.9 |  |
| ollama | 2 | 1 | 2 | 2 | 0 | 681.4 | 128 | 187.9 | 335.4 | 507.8 | 680.3 |  |
| ollama | 4 | 0 | 4 | 4 | 0 | 1295.6 | 256 | 197.6 | 326.3 | 810.4 | 1294.0 |  |
| ollama | 4 | 1 | 4 | 4 | 0 | 1304.7 | 256 | 196.2 | 336.2 | 822.1 | 1303.2 |  |
| ollama | 8 | 0 | 8 | 8 | 0 | 2627.5 | 512 | 194.9 | 330.3 | 1483.2 | 2623.8 |  |
| ollama | 8 | 1 | 8 | 8 | 0 | 2671.2 | 512 | 191.7 | 332.4 | 1491.9 | 2669.0 |  |
| enr | 1 | 0 | 1 | 1 | 0 | 301.5 | 64 | 212.3 | 300.8 | 300.8 | 300.8 |  |
| enr | 1 | 1 | 1 | 1 | 0 | 264.2 | 64 | 242.2 | 263.8 | 263.8 | 263.8 |  |
| enr | 2 | 0 | 2 | 2 | 0 | 561.2 | 128 | 228.1 | 559.9 | 559.9 | 559.9 |  |
| enr | 2 | 1 | 2 | 2 | 0 | 570.4 | 128 | 224.4 | 569.6 | 569.6 | 569.6 |  |
| enr | 4 | 0 | 4 | 4 | 0 | 1178.7 | 256 | 217.2 | 1100.8 | 1145.9 | 1176.6 |  |
| enr | 4 | 1 | 4 | 4 | 0 | 1088.7 | 256 | 235.1 | 1081.5 | 1085.9 | 1087.6 |  |
| enr | 8 | 0 | 8 | 1 | 7 | 891.7 | 64 | 71.8 | 675.5 | 696.2 | 889.0 | CUDA synchronize failed: cuCtxSynchronize failed: 201 |
| enr | 8 | 1 | 8 | 8 | 0 | 2321.9 | 512 | 220.5 | 2180.9 | 2317.1 | 2318.7 |  |

- **Ollama:** all levels/rounds succeeded (30/30 requests); aggregate throughput stayed ~200–230 tok/s at levels 2/4/8; latency scaled with queuing.
- **ENR:** levels 1/2/4 succeeded all rounds (24/24 requests over 2 rounds); **concurrency 8 round 0 failed 7/8** requests with HTTP 500 `CUDA synchronize failed: cuCtxSynchronize failed: 201`; round 1 succeeded 8/8 (aggregate ~220 tok/s). Supplemental 8-way stress (3 rounds): 8/8, 8/8, then **1/8 success (7 failures)** with same error. Total uncontrolled concurrency-8 failures: **14 failures out of 40 8-way requests** in 2 of 5 observed 8-way batches (main 2 rounds + stress 3 rounds).
- **Acceptance:** **FAIL — concurrency has uncontrolled failures.** Root-cause evidence points to CUDA per-thread context handling (`boundContext` ThreadLocal / shared context current-state) under concurrent virtual-thread requests; see Section 21.

## 15. Test H — 30-Minute Stability per Engine and Reload

| Engine | Run | Duration s | Requests | Success | Failures | Statuses | Mean wall tok/s | Median wall ms | P95 wall ms | GPU mem min MiB | GPU mem max MiB | Temp max C | Power mean W | SM clock max MHz | Reload OK |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ollama | primary | 1830.4 | 2830 | 2830 | 0 | {'200': 2830} | 197.219 | 644.967 | 669.216 | 1581.0 | 4290.0 | 64.0 | 197.964 | 2902.0 | True |
| enr | primary (pre-reload attempt) | 1830.2 | 2427189 | 0 | 2427189 | {'500': 2427189} | 0.0 | None | None | 1581.0 | 4286.0 | 53.0 | 15.365 | 2535.0 | True |
| enr | retry after explicit unload/reload | 1830.4 | 3435 | 3435 | 0 | {'200': 3435} | 240.113 | 527.457 | 552.353 | 1581.0 | 3671.0 | 75.0 | 295.361 | 2872.0 | True |

### 15.1 Stability Snapshots (0/1/5/10/20/30 min)

| Engine/Run | Snapshot | Elapsed s | Requests | Success | Failures | GPU mem MiB | GPU temp C | Power W | ENR RSS MiB | ENR heap MiB | Ollama runner RSS MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ollama | 0_min | 0.0 | 0 | 0 | 0 | 4286.0 | 39.0 | 55.94 | 2514.578125 | 387.33 | 827.07421875 |
| ollama | 0_min | 0.955 | 1 | 1 | 0 | 4290.0 | 47.0 | 142.97 | 2514.859375 | 387.33 | 853.36328125 |
| ollama | 1_min | 60.487 | 92 | 92 | 0 | 4290.0 | 59.0 | 197.9 | 1898.60546875 | 395.33 | 2762.6015625 |
| ollama | 5_min | 300.316 | 460 | 460 | 0 | 4290.0 | 63.0 | 201.18 | 1898.6328125 | 399.33 | 3537.53125 |
| ollama | 10_min | 600.133 | 925 | 925 | 0 | 4290.0 | 64.0 | 206.06 | 1901.87890625 | 403.33 | 3537.92578125 |
| ollama | 20_min | 1200.462 | 1857 | 1857 | 0 | 4290.0 | 64.0 | 197.21 | 1904.359375 | 415.33 | 3539.390625 |
| ollama | 30_min | 1800.071 | 2784 | 2784 | 0 | 4290.0 | 64.0 | 197.28 | 1904.42578125 | 431.33 | 3539.93359375 |
| ollama | 1830.0s | 1830.139 | 2830 | 2830 | 0 | 4290.0 | 64.0 | 202.19 | 1904.5 | 435.33 | 3539.94140625 |
| enr_primary_failed | 0_min | 0.0 | 0 | 0 | 0 | 1581.0 | 49.0 | 22.05 | 3092.39453125 | 2394.59 | None |
| enr_primary_failed | 0_min | 0.228 | 1 | 0 | 1 | 1581.0 | 49.0 | 19.08 | 3092.734375 | 2394.59 | None |
| enr_primary_failed | 1_min | 60.0 | 71211 | 0 | 71211 | 1581.0 | 39.0 | 17.65 | 4617.8984375 | 3130.87 | None |
| enr_primary_failed | 5_min | 300.0 | 388147 | 0 | 388147 | 1581.0 | 39.0 | 15.23 | 4649.98828125 | 3143.75 | None |
| enr_primary_failed | 10_min | 600.0 | 784036 | 0 | 784036 | 1581.0 | 40.0 | 14.72 | 4700.96875 | 2913.37 | None |
| enr_primary_failed | 20_min | 1200.0 | 1584716 | 0 | 1584716 | 1581.0 | 40.0 | 15.06 | 4890.8671875 | 3235.93 | None |
| enr_primary_failed | 30_min | 1800.001 | 2387871 | 0 | 2387871 | 1581.0 | 40.0 | 15.9 | 5034.765625 | 2587.05 | None |
| enr_primary_failed | 1830.0s | 1830.002 | 2427189 | 0 | 2427189 | 1581.0 | 40.0 | 14.78 | 5035.796875 | 3821.87 | None |
| enr_retry | 0_min | 0.0 | 0 | 0 | 0 | 3547.0 | 40.0 | 15.14 | 3320.58203125 | 2593.82 | None |
| enr_retry | 0_min | 0.772 | 1 | 1 | 0 | 3555.0 | 58.0 | 157.32 | 3371.03515625 | 2661.82 | None |
| enr_retry | 1_min | 60.334 | 112 | 112 | 0 | 3555.0 | 68.0 | 286.19 | 4737.5 | 3170.48 | None |
| enr_retry | 5_min | 300.404 | 567 | 567 | 0 | 3555.0 | 70.0 | 300.73 | 4984.87890625 | 3246.15 | None |
| enr_retry | 10_min | 600.152 | 1130 | 1130 | 0 | 3555.0 | 67.0 | 291.92 | 5014.9296875 | 4034.19 | None |
| enr_retry | 20_min | 1200.135 | 2257 | 2257 | 0 | 3555.0 | 74.0 | 285.98 | 5018.87890625 | 3944.43 | None |
| enr_retry | 30_min | 1800.282 | 3380 | 3380 | 0 | 3555.0 | 74.0 | 289.99 | 5019.5234375 | 2589.67 | None |
| enr_retry | 1830.0s | 1830.158 | 3435 | 3435 | 0 | 3555.0 | 75.0 | 291.93 | 5019.5703125 | 3137.87 | None |

- **Ollama stability (PASS):** planned 1830 s; actual 1830.4 s, 2830 requests, 2830 successes, 0 failures, statuses {'200': 2830}; per-request results in `ENR_LLAMA3_OLLAMA_STABILITY.csv`; 1 s telemetry in `telemetry_stability_ollama.csv`; reload after continuous run: {"gpu_before_unload": {"gpu_util_pct": 64.0, "gpu_mem_util_pct": 61.0, "gpu_mem_used_mib": 4290.0, "gpu_mem_total_mib": 16303.0, "gpu_power_w": 139.75, "gpu_temp_c": 59.0, "gpu_sm_clock_mhz": 2872.0, "gpu_mem_clock_mhz": 13801.0}, "ps_after_unload": {"models": []}, "gpu_after_unload": {"gpu_util_pct": 0.0, "gpu_mem_util_pct": 0.0, "gpu_mem_used_mib": 1581.0, "gpu_mem_total_mib": 16303.0, "gpu_power_w": 62.9, "gpu_temp_c": 54.0, "gpu_sm_clock_mhz": 2872.0, "gpu_mem_clock_mhz": 13801.0}, "reload_request": {"status": 200, "wall_ms": 3194.649, "load_ms": 3139.191, "eval_count": 1, "error": null}, 
- **ENR primary stability attempt (FAIL/BLOCKED):** setup warmup attempts: [{"attempt": 0, "status": 500, "wall_ms": 3.139, "error": "CUDA backend initialization failed: cuModuleLoadData failed: 201", "prefill_ms": 0, "generated_tokens": 0}, {"attempt": 1, "status": 500, "wall_ms": 19.419, "error": "CUDA backend initialization failed: cuModuleLoadData failed: 201", "prefill_ms": 0, "generated_tokens": 0}, {"attempt": 2, "status": 500, "wall_ms": 3.581, "error": "CUDA backend initialization failed: cuModuleLoadData failed: 201", "prefill_ms": 0, "generated_tokens": 0}, {"attempt": 3, "status": 500, "wall_ms": 3.824, "error": "CUDA backend initialization failed: cuModuleLoadData failed: 201", "prefill_ms": 0, "generated_tokens": 0}, {"attempt": 4, "status": 500, "wall_ms": 3.637, "error": "CUDA backend initialization failed: cuModuleLoadData failed: 201", "prefill_; failures recorded: 2427189 over 1830.2 s; status histogram {'500': 2427189}. The setup warmup never succeeded; every continuous-loop request failed immediately with `CUDA backend initialization failed: cuModuleLoadData failed: 201` (HTTP 500). The harness did not abort after setup failure (benchmark-harness defect); the full raw request CSV grew to 521 MB / 2,427,189 rows and was reduced to a ~1,400-row head/tail sample plus summary to avoid storing a multi-GB artifact. GPU telemetry stayed idle (~1581 MiB, no weights uploaded, GPU utilization ~0). At the end of the attempt, an explicit unload/reload recovery succeeded (reload load 2368 ms; reload warmup attempt 0 status 200, prefill 788.7 ms), and the server remained healthy. This is a **critical lifecycle/initialization failure**, not a passing stability run.
- **ENR stability retry after explicit unload/reload (secondary run):** {"models_before": {"models": [{"id": "Llama-3.2-3B-Instruct-Q4_K_M", "path": "/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf", "state": "ready", "architecture": "llama", "vocab_size": 128256, "d_model": 3072, "num_heads": 24, "num_kv_heads": 8, "num_blocks": 28, "dff": 8192, "max_seq_len": 131072, "positional_encoding": "rope", "parameters": 3212749888, "weight_bytes": 12850999552, "backend": "cuda", "active_sessions": 0, "total_requests": 1, "loaded_at": 1797626614118}]}, "gpu_before": {"gpu_util_pct": 0.0, "gpu_mem_util_pct": 1.0, "gpu_mem_used_mib": 3547.0, "gpu_mem_total_mib": 16303.0, "gpu_power_w": 14.9, "gpu_temp_c": 40.0, "gpu_sm_clock_mhz": 180.0, "gpu_mem_clock_mhz": 405.0}, "warmup_attempts": [{"attempt": 0, "status": 200, "wall_ms": 33.20053301285952, "error": null, "prefill_ms": 29.210026, "generated_tokens": 1}], "warmup_ok": true}; summary: 1830.4 s, 3435 requests, 3435 successes, 0 failures, statuses {'200': 3435}; reload_ok=True; failures sample: []
- **Stability verdict:** Ollama PASS. ENR primary attempt FAIL (setup warmup failure then 2,427,189 failed requests; explicit reload recovered; retry result above is secondary and does not clear the primary failure). Temperature/power/memory/throughput drift for successful runs is shown in graphs Section 20 and raw stability CSV/telemetry.

## 16. Test I — 8-Category Quality Evaluation

- **Protocol:** standard chat APIs, 2 runs per prompt per engine; deterministic settings; full prompts and outputs are recorded in `ENR_LLAMA3_OLLAMA_QUALITY.json`. `functional` = objective test pass ignoring Markdown-fence format; `strict` = also requires prompt's no-markdown-fence format. Repeat exact = run 1 text equals run 2 text.

| Category | Ollama functional/strict | ENR functional/strict | Ollama repeat exact | ENR repeat exact | Cross-engine exact text | Prompt tokens OLL vs ENR | Completion tokens OLL vs ENR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| general | PASS / PASS | PASS / PASS | YES | YES | YES | 39 vs 49 | 2 vs 2 |
| logic | FAIL / FAIL | FAIL / FAIL | YES | YES | NO | 61 vs 71 | 44 vs 52 |
| math | PASS / PASS | PASS / PASS | YES | YES | YES | 69 vs 79 | 137 vs 137 |
| java | PASS / FAIL | PASS / FAIL | YES | YES | NO | 65 vs 75 | 107 vs 107 |
| debug | PASS / PASS | PASS / FAIL | YES | YES | NO | 114 vs 124 | 112 vs 138 |
| json | PASS / PASS | PASS / PASS | YES | YES | YES | 77 vs 87 | 25 vs 25 |
| instructions | PASS / PASS | PASS / PASS | YES | YES | NO | 56 vs 66 | 94 vs 87 |
| long_context | PASS / PASS | PASS / PASS | YES | YES | YES | 2904 vs 2914 | 6 vs 6 |

- **Detailed findings:**
  - **general:** Both output exactly `Paris`; pass, reproducible, exact cross-engine match.
  - **logic:** Both output `No, not all Bloops are Lazzies...` — logically incorrect given transitive premises (All Bloops are Razzies and all Razzies are Lazzies); both fail; deterministic. This is a shared model-quality limitation, not a runtime regression.
  - **math:** Both output full worked solution ending with 270 km; pass, reproducible, exact cross-engine match.
  - **java:** Both outputs compile and pass runtime tests (`sumEven` on 4 arrays) with class `Solution`; both wrapped in ```java fences despite the prompt's no-fence requirement, so both fail strict format while passing functional. Deterministic.
  - **debug:** Both corrected `max()` compile and pass tests including negative and `Integer.MIN_VALUE` inputs. Ollama output has no fences (strict pass); ENR output has ```java fences (strict fail, functional pass).
  - **json:** Both output exactly `{"name":"Ada Lovelace","age":36,"skills":["Java","CUDA"]}`; valid JSON, exact keys/values, no fences; pass, reproducible, exact match.
  - **instructions:** Both output exactly 3 bullet lines starting `- ` with no heading/blank lines; pass, reproducible; wording differs.
  - **long_context:** Both retrieve `ORION-7421` exactly; prompt tokens 2904 (Ollama) vs 2914 (ENR, +10 date tokens); pass, reproducible, exact match.
- **Quality verdict:** FUNCTIONALLY EQUIVALENT (7/8 functional pass both; same logic failure; all deterministic); strict format 6/8 Ollama vs 5/8 ENR due debug fences. No evidence ENR is better or worse semantically on this suite. Raw prompt templates are PARTIALLY EQUIVALENT due date header.

## 17. Numerical Regression and Correctness

**Harness:** `NumericalRegression.java` against current jars, default runtime flags and a second run with `-Denr.prefill.mmq.mma=false` (FP16-MMA fallback path). All values MEASURED; differences/ratios DERIVED.

| Check | Result |
| --- | --- |
| Fused path | fused=True, fallbackReason=None |
| Runtime flags | {"attentionKeyTile": 32, "attentionWarps": 8, "useDp4aAdd": false, "useDp4aGate": false, "useMmaAttention": true, "useMmq": false, "useMmqMma": true} |
| Prompt A token IDs | [128000, 3923, 374, 279, 6864, 315, 9822, 30] (8 tokens) |
| Prompt A prefill logits finite | 128256/128256 finite, argmax=12366, top5=[12366, 720, 320, 578, 220] |
| Prompt B prefill logits finite | 128256/128256 finite, argmax=578, top5=[578, 1115, 2522, 3277, 720] |
| Prefill repeat determinism | exact_equal=True, max_abs_diff=0.0 |
| Greedy decode 32 tokens (batched prefill) | tokens=[12366, 198, 3923, 374, 279, 6864, 315, 15704, 30, 22463, 198, 3923, 374, 279, 6864, 315, 6457, 30, 27286, 198, 3923, 374, 279, 6864, 315, 5734, 30, 27647, 198, 3923, 374, 279]; text=' Paris\nWhat is the capital of Italy? Rome\nWhat is the capital of Japan? Tokyo\nWhat is the capital of China? Beijing\nWhat is the' |
| Greedy batched vs token-by-token | token_sequences_match=True (32/32) |
| Greedy deterministic repeat | token_sequences_match=True, prefill_logits_exact_equal=True |
| FP16 fallback vs default MMQ prefill A | max_abs_diff=0.331699, rel_rms=0.02484, argmax_match=True, top5_overlap=5 |
| FP16 fallback vs default MMQ prefill B | max_abs_diff=0.300463, rel_rms=0.022585, argmax_match=True, top5_overlap=5 |
| Model VRAM allocated / peak | 2011772928 / 2124773376 bytes |
| Capability checks | supportsMmqMma(Q4_K,512,2)=True, supportsMultiWarpAttention(128,24,8)=True |

| Comparison | Logits length | Finite pairs | Max abs diff | Mean abs diff | Rel RMS | Argmax | Top-5 overlap | Exact equal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Batched prefill vs forwardSequential (Prompt A) | 128256 | 128256 | 0.332941 | 0.0510361 | 0.0248134 | 12366 vs 12366 | 5 | False |
| Batched prefill vs token-by-token decode path (Prompt A) | 128256 | 128256 | 0.332941 | 0.0510361 | 0.0248134 | 12366 vs 12366 | 5 | False |

- **Tolerance assessment (DERIVED):** Public kernel-level tests in the repository use tolerances such as relRMS ≤ 1e-5 vs llama.cpp MMQ reference and ≤ 2e-2 vs exact dequantized math for synthetic GEMM (source inspected: `MmqMmaNumericalTest.java`); the CPU-reference transformer test asserts maxDiff < 5e-2 for a gated model. In this end-to-end benchmark, INT8-MMQ prefill logits vs decode-path logits differ by maxAbs 0.333 and relRMS 0.0248, while argmax, all top-5 tokens, and 32/32 greedy tokens match; prefill repeat is bit-identical. FP16 fallback vs default MMQ shows nearly identical divergence (relRMS 0.0248/0.0226, argmax/top5 match), indicating the dominant difference is prefill Q8_1/MMQ vs decode path rather than a fallback bug. Formal full-model logit tolerance is not documented in the tested repo build; if the CPU-test 5e-2 maxDiff gate is applied to this comparison, the logit difference would be cautionary, although generated greedy tokens and quality checks are consistent. Label: **PASS for determinism/argmax/top-5/greedy tokens; CAUTION on un-documented full-model logit tolerance**.
- **Note:** The full Maven/JUnit reactor was not re-run in this READ-ONLY benchmark phase (no build); existing test sources were inspected but are labeled NOT RE-RUN here. Direct numerical harness result is MEASURED.

## 18. API, Streaming, Cancellation and Error Handling Comparison

- **Primary API run (`results_api.json`; MEASURED):**
  - **ENR cold API sequence:** load succeeded; first raw warmup returned **HTTP 500** `CUDA backend initialization failed: cuModuleLoadData failed: 201`; first chat blocking returned **HTTP 500** with same error (`prompt_tokens=66, completion_tokens=0`); the subsequent chat stream succeeded after module initialization (prefill 750.8 ms, 87 content chunks, done reason `stop`, prompt_tokens 66, completion_tokens 87).
  - **Ollama:** chat blocking 200 (prompt_tokens 56, completion 94, wall 439.1 ms); chat streaming 200, 94 lines, first chunk 53.8 ms, text matches blocking exactly.
  - **Raw blocking vs streaming:** Ollama 64 generated tokens; blocking text == streaming text; raw stream first token 19.75 ms, 64 content events. ENR raw blocking 64 tokens; streaming 64 token events; text matches blocking exactly; first token 17.99 ms; done payload reason `MAX_TOKENS_REACHED`.
- **Supplemental warmed ENR API probe (`results_api_supplement.json`; MEASURED):** after warmup, chat blocking 200 and chat streaming 200 first chunk 23.99 ms, 87 events, text matches blocking exactly; raw blocking/streaming text match exactly; confirms blocking/streaming equivalence once module initialized.
- **ENR chat template token count:** Mode 1 instructions prompt prompt_tokens 66 (ENR) vs 56 (Ollama) = +10 from `Today Date: 18 Dec 2026`; raw Mode 2 prompt tokens 14 both. **Mode 1 input serialization: PARTIALLY EQUIVALENT; Mode 2: EQUIVALENT.**
- **Cancellation:** ENR `/api/v1/inference/cancel` with `request_id` returned HTTP 200 `{"cancelled":true}` after 0.2 s, but stream emitted **512/512 token events** and completed normally (cancel_sent_ms=203.56124098179862; token_events=512); root cause: `cancelStream` looks up active stream but only calls `session.cancel()` when `sessionId != null`. **FAIL.** Ollama 0.40.16 has no documented cancel endpoint; client disconnect after first token returned HTTP 200 stream and server remained healthy; model remained loaded (no cancellation guarantee; NOT VERIFIED whether server generation aborts).
- **Error handling comparison (MEASURED):**
| Case | ENR status/body | Ollama status/body |
| --- | --- | --- |
| missing prompt / generate | 400 INVALID_REQUEST Missing 'model' or 'prompt' | 200 empty response done_reason=load (no validation) |
| missing model / generate | 400 INVALID_REQUEST Missing 'model' or 'prompt' | 404 model '' not found |
| invalid model | 400 INVALID_REQUEST Model not loaded (inference); 404 MODEL_NOT_FOUND (chat) | 404 model 'no-such-model' not found |
| chat missing model | 400 INVALID_REQUEST Missing 'model' field | 400 model is required |
| malformed JSON | 400 INVALID_REQUEST Expected '"' at position 1 | 400 invalid character 'n' looking for beginning of object key string |
| cancel missing id/session | 400 INVALID_REQUEST Provide 'request_id' or 'session_id' | no cancel endpoint |

- **Health after errors/cancel:** ENR `/api/v1/health` healthy, `/api/v1/status` running with 0 models/no crash; Ollama `/api/version` 0.40.16. No process restart/crash occurred.

## 19. Reverse-Order Spot Check (ENR → Ollama)

Main suite order was Ollama then ENR; this spot check reversed order using fresh prepared prompts (`rev_ttft_512`, `rev_gen_128`). Values MEASURED, medians DERIVED.

| Engine (reverse order) | Prefill 512 ms med | Prefill 512 tok/s med | Stream TTFT 512 ms med | Gen 128 decode tok/s med | Gen 128 wall ms med | Gen 128 actual tokens |
| --- | --- | --- | --- | --- | --- | --- |
| ENR (first) | 49.248 | 10416.621 | 53.664 | 250.995 | 544.31 | [128, 128, 128, 128, 128] |
| Ollama (second) | 36.921 | 13894.532 | 82.241 | 205.478 | 659.342 | [128, 128, 128, 128, 128] |

- Reverse order reproduces the main findings: ENR prefill slower than Ollama (512 tokens: 49.248 ms vs 36.921 ms, tps ratio 0.750×), client TTFT lower for ENR at 512 (53.664 ms vs 82.241 ms), ENR decode ~1.22× Ollama. No material order/thermal reversal observed.

## 20. Performance Graphs

### Graph 1 — Client streaming TTFT vs prompt length (32/128/512/2048 tokens). ENR 32-token 1.13× Ollama; ENR lower at 128–2048 in client-observed streaming.

![ENR_LLAMA3_OLLAMA_CHART_TTFT.svg](ENR_LLAMA3_OLLAMA_CHART_TTFT.svg)

_File: `ENR_LLAMA3_OLLAMA_CHART_TTFT.svg` (inline SVG, generated from measured data)._

### Graph 2 — Server prefill throughput vs prompt length. ENR 0.48×–0.79× Ollama (below 90% target).

![ENR_LLAMA3_OLLAMA_CHART_PREFILL.svg](ENR_LLAMA3_OLLAMA_CHART_PREFILL.svg)

_File: `ENR_LLAMA3_OLLAMA_CHART_PREFILL.svg` (inline SVG, generated from measured data)._

### Graph 3 — Decode and wall throughput vs output tokens. ENR decode 1.10×–1.31× Ollama; wall 1.08×–1.28×.

![ENR_LLAMA3_OLLAMA_CHART_GENERATION.svg](ENR_LLAMA3_OLLAMA_CHART_GENERATION.svg)

_File: `ENR_LLAMA3_OLLAMA_CHART_GENERATION.svg` (inline SVG, generated from measured data)._

### Graph 4 — Long-context prefill throughput vs context length 1K–32K. ENR 0.68×–0.87× Ollama.

![ENR_LLAMA3_OLLAMA_CHART_LONG_CONTEXT.svg](ENR_LLAMA3_OLLAMA_CHART_LONG_CONTEXT.svg)

_File: `ENR_LLAMA3_OLLAMA_CHART_LONG_CONTEXT.svg` (inline SVG, generated from measured data)._

### Graph 5 — Load/first-infer timing (ENR load API metadata, first infer after load, warm infer vs Ollama cold load wall/load_duration/warm). ENR cycle 0 failed with HTTP 500 and is excluded from the successful first-infer median.

![ENR_LLAMA3_OLLAMA_CHART_LOAD.svg](ENR_LLAMA3_OLLAMA_CHART_LOAD.svg)

_File: `ENR_LLAMA3_OLLAMA_CHART_LOAD.svg` (inline SVG, generated from measured data)._

### Graph 6 — Memory: ENR weights 2,012 MiB, Ollama model 2,442 MiB, ENR 32K peak 11,993 MiB vs Ollama 8,650 MiB, ENR residual process GPU after unload ~314 MiB.

![ENR_LLAMA3_OLLAMA_CHART_MEMORY.svg](ENR_LLAMA3_OLLAMA_CHART_MEMORY.svg)

_File: `ENR_LLAMA3_OLLAMA_CHART_MEMORY.svg` (inline SVG, generated from measured data)._

### Graph 7 — 30-minute stability per-minute median decode throughput for Ollama and ENR (ENR uses secondary retry data when available; the primary ENR attempt had 0 successful requests due initialization failure).

![ENR_LLAMA3_OLLAMA_CHART_STABILITY_THROUGHPUT.svg](ENR_LLAMA3_OLLAMA_CHART_STABILITY_THROUGHPUT.svg)

_File: `ENR_LLAMA3_OLLAMA_CHART_STABILITY_THROUGHPUT.svg` (inline SVG, generated from measured data)._

### Graph 8 — 30-minute GPU temperature (30 s averages); ENR series uses secondary retry telemetry when available (primary ENR attempt stayed idle/failed).

![ENR_LLAMA3_OLLAMA_CHART_STABILITY_TEMP.svg](ENR_LLAMA3_OLLAMA_CHART_STABILITY_TEMP.svg)

_File: `ENR_LLAMA3_OLLAMA_CHART_STABILITY_TEMP.svg` (inline SVG, generated from measured data)._

### Graph 9 — 30-minute GPU memory and ENR JVM heap (30 s averages); ENR series uses secondary retry telemetry when available.

![ENR_LLAMA3_OLLAMA_CHART_STABILITY_MEMORY.svg](ENR_LLAMA3_OLLAMA_CHART_STABILITY_MEMORY.svg)

_File: `ENR_LLAMA3_OLLAMA_CHART_STABILITY_MEMORY.svg` (inline SVG, generated from measured data)._

## 21. Defects, Root-Cause Findings and Risks

1. **D1 — Intermittent HTTP 500 `cuModuleLoadData failed: 201` on first inference after model load/reload (CRITICAL correctness/lifecycle).** Evidence: Test A ENR cycle 0 first and warm inference HTTP 500; primary API warmup HTTP 500 and chat blocking HTTP 500; logs show `CUDA backend initialization failed: cuModuleLoadData failed: 201`. Source inspection: `CudaBackend.ensureReady()` calls `initModule()` before `bindContext()`; `initModule()` calls `acquireSharedContext()` (which returns the existing process-wide context) and directly executes `cuModuleLoadData()` on the current request thread without first ensuring that shared context is current (`cuCtxSetCurrent`). On the first request after unload/reload (or on a new virtual-thread carrier), the thread has no valid current context → CUDA error 201. This is intermittent because CUDA context binding is host-thread/carrier state and virtual threads can schedule differently. Evidence files: `results_enr.json` load cycle 0, `results_api.json` setup/chat blocking, `/tmp/opencode/enrbench/server_error_excerpt.txt` (the multi-GB failure storm log was truncated to an excerpt after preserving the summary).
2. **D2 — Concurrent requests produce HTTP 500 `cuCtxSynchronize failed: 201` at concurrency 8 (CRITICAL concurrency).** Evidence: main concurrency 8 round 0 7/8 failures; supplemental stress round 2 7/8 failures; levels 1/2/4 clean. Root-cause direction: shared CUDA context is created/bound per request thread with `ThreadLocal boundContext`; `GpuTransformer.gpuLock` serializes model work, but context-current state is per host thread/carrier and is not re-established before all CUDA operations (especially when virtual threads migrate or when the request thread differs from the context creator). This is an uncontrolled failure mode; acceptance FAIL.
3. **D3 — Cancel by `request_id` is ineffective (HIGH API correctness).** Evidence: `/api/v1/inference/cancel` returned `{"cancelled":true}` but 512/512 token events continued. Source: `EnrRuntime.cancelStream(String requestId, String sessionId)` finds `activeStreams.get(requestId)` but only calls `session.cancel()` if `sessionId != null`; request_id-only path does nothing, yet API handler always returns `cancelled:true`. Ollama has no documented cancel endpoint (limitation).
4. **D4 — Raw inference API ignores `top_p`, `top_k`, `repeat_penalty` (MEDIUM API fairness/contract).** Source: `ApiHandlers.parseOptions()` only reads `max_tokens`, `temperature`, `seed`; all other sampling parameters are silently dropped. Benchmark configured Ollama to matching effective defaults for fairness, but API contract is not equivalent. Mode 1 chat API supports all options via `optionsFrom`.
5. **D5 — Chat template adds `Today Date` producing +10 prompt tokens vs Ollama Mode 1 (MEDIUM fairness).** Evidence: every quality prompt is +10 tokens (e.g., 49 vs 39); template SHA-256 recorded. Mode 2 raw prompt token counts equal for prepared prompts. Users comparing standard chat APIs are not running identical inputs.
6. **D6 — Long-context GPU memory peak 11,993 MiB vs Ollama 8,650 MiB (MEDIUM memory/risk).** Explained: ENR dynamic KV uses float32 K/V per layer/token; at 32769 tokens, KV is ~7.5 GiB + weights 2.01 GiB + shared context/baseline. The 16,303 MiB GPU fits 32K but leaves limited headroom for higher concurrency/longer context; session memory is released after request (post-request GPU returns ~3.5 GiB) unlike Ollama's resident 40960-context allocation. No memory leak observed across 10 lifecycle cycles (drift ~66 MiB).
7. **D7 — Long-context prompt processing 0.68×–0.87× Ollama (performance acceptance FAIL).** No optimization performed in read-only phase; candidate areas (for a future optimization task, not implemented here) include attention prefill scaling and Q4_K/Q6_K MMQ throughput.
8. **D8 — Free-form greedy output divergence vs Ollama on matched effective sampling (LOW–MEDIUM equivalence).** Prompt token counts equal; short outputs 3/5 exact at 32 tokens, long outputs diverge early (gen_128 char 88), likely due repeat-penalty implementation/quantization trajectory differences. Both deterministic per engine.
9. **D9 — Shared model quality issues (NOT runtime defect):** both engines fail the transitive logic question and both include Java fences for the `java` prompt; ENR debug output also uses fences vs Ollama clean. Reported as observed quality equivalence with caveat.
10. **D10 — Read-build hygiene:** benchmark used existing current jars (no rebuild); stale pre-existing ENR service pid 3242766 had mixed-jar `NoClassDefFoundError` on hardware/diagnostics and was not used/restarted. Production deployment must fix jar/config drift; NOT VERIFIED on a rebuilt release.

## 22. Acceptance Criteria Scorecard

| Criterion | Target | Evidence | Result |
| --- | --- | --- | --- |
| Model artifact equivalence | Same GGUF file/bytes | SHA-256 identical: dde5aa3f...ccdff; 2,019,377,376 bytes | PASS |
| GPU execution path | Llama3Adapter, fused CUDA, INT8-MMA MMQ + multi-warp attention, no fallback | Adapter ai.enr.inference.arch.Llama3Adapter id llama3; GpuTransformer fused=true fallback=null; prefill kernels gemm_q4_k_mmq_mma/gemm_q6_k_mmq_mma/quantize_x_mmq_q8_1/attention_prefill_mma_mw | PASS |
| Generation tok/s ≥90% Ollama | ENR/Ollama decode throughput ≥0.90 at 32/128/512/1024 | 32: 1.226x, 128: 1.310x, 512: 1.181x, 1024: 1.099x | PASS |
| TTFT ≤110% Ollama | Client streaming TTFT ≤1.10x at 32/128/512/2048 | 32: 1.128x, 128: 0.840x, 512: 0.641x, 2048: 0.599x; 32-token fails 1.10 threshold | FAIL |
| Prompt processing ≥90% Ollama | ENR/Ollama server prefill throughput ≥0.90 | B: 32: 0.475x, 128: 0.637x, 512: 0.690x, 2048: 0.793x; D: 1024 0.871x .. 32768 0.679x | FAIL |
| Long-context support | 1K/4K/8K/16K/32K complete without truncation/error | All 3 reps per length HTTP 200; prompt tokens exact (target+1 BOS); 32K ENR peak 11,993 MiB vs Ollama 8,642 MiB | PASS (with memory overhead) |
| No unexplained memory overhead | Memory accounting explained | ENR weights 2,011.8 MiB; unload returns backend allocation to 0; residual shared CUDA context ~314 MiB; 32K peak +3.35 GiB vs Ollama explained by float32 dynamic KV cache | PASS (explained) |
| Quality equivalent/better | Objective 8-category equivalence | Functional pass sets equal: 7/8 both; both fail logic; strict format 6/8 vs 5/8 (ENR debug fences); repeat deterministic 8/8 both | PASS (with caveats) |
| Streaming correctness | Blocking vs streaming text equivalence, SSE/NDJSON | Supplemental warmed ENR chat 87/87 events text matches blocking; raw 64/64 events text matches blocking; primary cold init chat blocking returned 500 before stream initialized module | PASS (when warmed) / caveat |
| Concurrency no uncontrolled failures | 1/2/4/8 no failures | ENR 8-way main: round0 7/8 failed; stress: 1/3 rounds failed 7/8 with HTTP 500 cuCtxSynchronize 201; levels 1/2/4 clean; Ollama all clean | FAIL |
| Lifecycle correct | Repeated load/infer/unload/reload with failures=0 | ENR initial load cycle0 first/warm 500 (cuModuleLoadData 201); API warmup + chat blocking 500; lifecycle 10-cycle probe requests all 200; unload releases weights and model list; intermittent context bug remains | FAIL |
| Zero process crashes | No engine process crash/restart | ENR server health remained healthy; no segfault/restart; critical request-level 500 errors recorded separately | PASS (no process crash) |
| API cancellation correct | Cancel stops generation and reports truthfully | ENR request_id-only cancel returned cancelled:true but token_events=512/512 and done={'request_id': '8aac9cdb-b8df-443f-b81d-3a001d97d7c9', 'reason': 'MAX_TOKENS_REACHED', 'prompt_tokens': 45, 'generated_tokens': 512, 'elapsed_ms': 2272, 'full_text': ' The Basics of Distributed Consensus Algorithms\n\nDistributed consensus algorithms are used to achieve agreement among a group of nodes in a distributed system. These algorithms are essential for ensuring the reliability and consistency of data across multiple systems.\n\nThe basic idea behind these algorithms is that each node in the network has a copy of the data it needs to agree on. When a new value is proposed, each node calculates its own version of the value based on its current copy and the values from other nodes. This process is repeated until all nodes have agreed on a single value.\n\nThere are several types of distributed consensus algorithms, including:\n\n*   **Leader-based algorithms**: In this type of algorithm, one node is designated as the leader, which is responsible for proposing new values and coordinating the agreement process.\n*   **Byzantine Fault Tolerance (BFT) algorithms**: BFT algorithms are designed to tolerate failures in the network, where some nodes may behave arbitrarily or maliciously.\n*   **Paxos algorithms**: Paxos is a specific type of BFT algorithm that uses a voting mechanism to achieve consensus.\n\nIn this chapter, we will explore the basics of distributed consensus algorithms, including the different types of algorithms and their characteristics.\n\nChapter 2: Byzantine Fault Tolerance (BFT) Algorithms\n\nByzantine Fault Tolerance (BFT) algorithms are designed to tolerate failures in the network, where some nodes may behave arbitrarily or maliciously. These algorithms ensure that even if some nodes fail or behave incorrectly, the majority of nodes can still reach a consensus.\n\nBFT algorithms typically use a combination of techniques to achieve consensus, such as:\n\n*   **Voting**: Each node votes on the proposed value, and the majority vote determines the accepted value.\n*   **Randomized voting**: Nodes randomize their votes to prevent any single node from dominating the outcome.\n*   **Cyclic voting**: Nodes cycle through a set of possible values, allowing them to gradually converge on a single value.\n\nSome popular BFT algorithms include:\n\n*   **PBFT (Practical Byzantine Fault Tolerance)**: PBFT is a widely-used BFT algorithm that uses a voting mechanism to achieve consensus.\n*   **Raft**: Raft is a BFT algorithm that uses a leader-follower architecture to achieve consensus.\n*   **ZooKeeper**: ZooKeeper is a BFT algorithm that uses a centralized authority to manage the consensus process.\n\nIn this chapter, we will delve deeper into the world of BFT algorithms, exploring their strengths and weaknesses, and discussing their'}; root cause cancelStream only cancels when sessionId is supplied | FAIL |
| Numerical consistency | Argmax/top5/greedy deterministic; tolerance documented | Prefill vs decode path maxAbs=0.3329, relRMS=0.02481; argmax/top5 match; greedy 32/32 match; deterministic bit-equal prefill; full-model logit maxAbs exceeds 5e-2 repo CPU-test gate, so logit tolerance is cautionary | PASS (functional/determinism) / CAUTION |
| 30-minute stability per engine | ≥1800 s continuous + reload | Ollama primary: 1830s, 2830 req, failures=0, reload=True; ENR primary: 1830s, 2427189 req, failures=2427189, reload=True; ENR setup warmup failed 6/6 cuModuleLoadData 201; ENR retry after explicit reload: 1830s, 3435 req, failures=0, reload=True | FAIL |
| Reverse-order spot check | ENR→Ollama consistency | ENR first: prefill512 tps 10416.621, streamTTFT 53.664 ms, decode128 250.995 tok/s; Ollama second: 13894.532 tok/s, 82.241 ms, 205.478 tok/s | PASS (consistent) |
| Overall acceptance | All critical criteria pass | Multiple critical criteria FAIL (prompt processing, TTFT 32, concurrency, lifecycle, cancellation) | FAIL |

**Final decision: FAIL.** Generation throughput, artifact equivalence, GPU execution path, long-context completion, quality equivalence, numerical determinism, and reverse-order consistency pass; prompt-processing throughput, strict 32-token TTFT, lifecycle/context failure, concurrency 8, and cancellation fail critical acceptance criteria. This build is **not production-ready**.

## 23. Limitations and Unverified Items

- **Read-only scope:** no ENR rebuild, no source fixes, no service reconfiguration/restart (including the stale existing ENR pid 3242766), no Ollama restart/reconfiguration. Benchmark used our ephemeral ENR server on port 28790 with current built jars and temp config.
- **Ollama token-ID API:** unavailable; Mode 2 equivalence verified by identical prompt text + equal prompt token counts + matching effective sampling, not by injecting identical token-ID arrays. True token-ID equivalence is NOT VERIFIED.
- **Sampling API limitation:** ENR raw API ignores top_p/top_k/repeat_penalty; fairness mitigated by matching Ollama effective settings (rp=1.1 etc.), but the literal requested deterministic options (temp0/top_p1/top_k0/repeat_penalty1/seed42) were applied only in Mode 1 chat, not raw API. Mode 1 template differs by +10 tokens.
- **Numerical:** full-model CPU-reference logits and JUnit kernel tests were NOT re-run in this read-only phase; custom GPU numerical harness measured prefill/decode/FP16-fallback differences and determinism. Full-model MMQ-vs-decode logit relRMS 2.48% and maxAbs 0.333 are reported; no approved full-model tolerance was found in the current source configuration.
- **Stability:** 30.5 min sequential continuous per engine completed without concurrent workload; concurrent stress and reload/API correctness defects were observed separately. Multi-hour stability, power cycling, thermal throttling over hours, concurrent long-context+generation, and max-context 131072 were NOT tested.
- **Telemetry:** 1 s nvidia-smi sampling is not per-kernel timing; kernel-level timing came from CudaBackend profile on a short prompt. Some raw telemetry files contain rerun/retry rows (Ollama A_load retry and ENR API sequential probes) as documented; graphs use clean phases.
- **OpenAI/other API compatibility:** only ENR native `/api/v1/chat`, `/api/v1/inference`, SSE streaming/cancel, and Ollama `/api/chat`, `/api/generate` were compared; other provider/API surfaces not benchmarked.
- **Model artifact equivalence:** proven byte-identical GGUF files; quantization/tensor mapping checked via loader; no full tensor-by-tensor GPU vs CPU weight dump performed.
- **Quality:** 8 categories × 2 deterministic runs per engine; subjective prose quality, longer reasoning, tool calling, multilingual and safety were not evaluated.

## 24. Deliverables Inventory and Reproduction

| Deliverable | Bytes | SHA-256 (computed at build time) |
| --- | --- | --- |
| ENR_LLAMA3_OLLAMA_BENCHMARK_REPORT.md | (this report) | (self; exclude hash) |
| ENR_LLAMA3_OLLAMA_RAW.json | 1322943 | 327b40378de575f84a73644489696e605fe105611b94c6eee2c559e9960163b2 |
| ENR_LLAMA3_OLLAMA_BENCHMARK.csv | 32172 | 3c0e900a5070d10dc6b3b7ab341edf2fa85092cf7359e7c23e6e017d02d5a37c |
| ENR_LLAMA3_OLLAMA_GPU_TELEMETRY.csv | 1290395 | dd89962ebd2df4880e1300c700696472950536740e07c9cf1278ef80f0636634 |
| ENR_LLAMA3_OLLAMA_STABILITY.csv | 1656064 | 4374b1cf17bea5d82515784e559ea30d0fb4b40ba61c0d22edbce5eaf98dd1eb |
| ENR_LLAMA3_OLLAMA_QUALITY.json | 149522 | 5f3ac67a8d7a788c8621ab26a5a5e3ea598de1e4eb21933f110339c0f8abd136 |
| ENR_LLAMA3_OLLAMA_PROMPTS.json | 4995817 | cf8bf2a369336f03e03d8b7d474ba5630307d664b503d853bc908aa4b0e72c4c |
| ENR_LLAMA3_OLLAMA_CHART_GENERATION.svg | 4911 | 830f9c4a2cece2a40709f7a9283edb6a22d77b6640ba92d6701a80d4a22c46cc |
| ENR_LLAMA3_OLLAMA_CHART_LOAD.svg | 3833 | f3b8a6a91d8687398b6caba96490e6729530abc69859ec6c1e0990811989455f |
| ENR_LLAMA3_OLLAMA_CHART_LONG_CONTEXT.svg | 4002 | 608947a48189a9fa8e28c910d04e08ae55d1f3aefb3d8285b0ded3283a354ebb |
| ENR_LLAMA3_OLLAMA_CHART_MEMORY.svg | 3734 | 1d55536d31a7520072dcef06668b6689560507ba9baad6d56026cdfb7f735f25 |
| ENR_LLAMA3_OLLAMA_CHART_PREFILL.svg | 3703 | af8a99ddc6170f2707432fcd6c6cf81faa1d0ef5f3653f353d5400f57332e7e9 |
| ENR_LLAMA3_OLLAMA_CHART_STABILITY_MEMORY.svg | 15788 | 57a8d4042213aade8e653b7ae4633d6a498cbd93306a7d5f66d912e8ccce746d |
| ENR_LLAMA3_OLLAMA_CHART_STABILITY_TEMP.svg | 11472 | 7a9eb65a75e447db075dfc1f61f51a3e73c18d50e420afe0da6e85311ee7bb2d |
| ENR_LLAMA3_OLLAMA_CHART_STABILITY_THROUGHPUT.svg | 7438 | 8ca224993a0b9cc2a99583cffcfcbc2506628f1a5ed84372ac222f8a7983fab3 |
| ENR_LLAMA3_OLLAMA_CHART_TTFT.svg | 3680 | d060c72af0677835f3098cdbb4fb6d28e1214a770503d1cb7362ce13f5bd39e4 |

**Raw harness/source files (temporary, under `/tmp/opencode/`):** `EnrBenchServer.java`, `MakePrompts.java`, `NumericalRegression.java`, `RuntimeEvidence.java`, `PrefillDispatchCheck.java`, `bench_common.py`, `bench_engine.py`, `bench_reverse.py`, `bench_api.py`, `quality.py`, `stability.py`, `stability_enr_retry.py`, `build_deliverables.py`, plus `results_*.json`, `telemetry_*.csv`, `stability_requests_ollama.csv`, `stability_requests_enr_sample.csv`, `stability_requests_enr_retry.csv`, `server_error_excerpt.txt`, `env_evidence.json`, `runtime_evidence.json`, `numerical_regression.json`, `numerical_regression_fallback.json`, `prompts.json`. The primary ENR failure-storm server log (4.1 GB) and request CSV (521 MB, 2,427,189 rows) were reduced to the excerpt/sample and summarized counts after evidence extraction.

**Reproduction summary:** (1) verify model SHA-256; (2) launch ephemeral ENR server with temp config; (3) run prompt generation and exact token parity checks; (4) run Ollama then ENR suites (A/B/C/D/G/lifecycle) with 1 s telemetry; (5) run API/streaming/error tests, quality suite, reverse-order spot check, numerical harness and runtime-evidence harness; (6) run 30.5 min sequential stability per engine with reload checks (ENR primary attempt failed at setup after Ollama completion; explicit unload/reload recovered and a secondary 1830 s retry passed 3435/3435); (7) aggregate raw evidence into CSV/JSON/SVG/report. All commands and exact configs are preserved in `/tmp/opencode/enrbench/`.

**Cleanup:** Only the ephemeral benchmark server launched for this task (pid in `/tmp/opencode/enrbench/server.pid` / Java child) is terminated during cleanup; Ollama serve pid 6861 and pre-existing ENR service pid 3242766 are preserved. Model is unloaded from our server via API before termination.

---
**End of report.**
