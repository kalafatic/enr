# ENR Final Benchmark — Post-Remediation Independent Run

**Date:** 2026-12-16  
**Repository:** `/home/petr/git/enr-221126`  
**Final build:** Java 25, `mvn install -DskipTests` exit 0, installed jars 2026-12-16 21:32; ENR service PID `3901768` (version 2.6.12, `--web`, port 28780)  
**Git HEAD (working tree contains uncommitted remediation changes):** `284ff12c3913fe1bc24ecccfbd44efde9c309665`  
**Raw benchmark artifacts:** `ENR_FINAL_BENCHMARK.json`, `ENR_FINAL_BENCHMARK.csv`  
**Benchmark harness:** `/tmp/opencode/run_final_remediation_benchmark.py`.

## 1. Environment and Model Identity

- CPU: CPU(s):                                  64, Model name:                              AMD EPYC 7302 16-Core Processor  
- GPU: `NVIDIA GeForce RTX 5070 Ti, 16303 MiB, 595.112.07, 300.00 W`  
- Java: `openjdk version "25.0.5.1" 2026-11-17`  
- ENR process: `3901768 4619808 57464200 03:01:55 /usr/lib/jvm/java-25-openjdk-amd64/bin/java --enable-native-access=ALL-UNNAMED -cp enr-cli/target/classes:/home/petr/.m2/repository/ai/enr/enr-server/2.6.12-SNAPSHOT/enr-server-2.6.12-SNAPSHOT.jar:/home/petr/.m2/repository/ai/enr/enr-runtime/2.6.12-SNAPSHOT/enr-runtime-2.6.12-SNAPSHOT.jar:/home/petr/.m2/repository/ai/enr/enr-inference/2.6.12-SNAPSHOT/enr-inference-2.6.12-SNAPSHOT.jar:/home/petr/.m2/repository/ai/enr/enr-manager/2.6.12-SNAPSHOT/enr-manager-2.6.12-SNAPSHOT.jar:/home/petr/.m2/repository/ai/enr/enr-compute/2.6.12-SNAPSHOT/enr-compute-2.6.12-SNAPSHOT.jar:/home/petr/.m2/repository/ai/enr/enr-compute-cuda/2.6.12-SNAPSHOT/enr-compute-cuda-2.6.12-SNAPSHOT.jar:/home/petr/.m2/repository/ai/enr/enr-tokenizer/2.6.12-SNAPSHOT/enr-tokenizer-2.6.12-SNAPSHOT.jar:/home/petr/.m2/repository/ai/enr/enr-java-api/2.6.12-SNAPSHOT/enr-java-api-2.6.12-SNAPSHOT.jar:/home/petr/.m2/repository/ai/enr/enr-core/2.6.12-SNAPSHOT/enr-core-2.6.12-SNAPSHOT.jar:/home/petr/.m2/repository/ai/enr/enr-model-loader/2.6.12-SNAPSHOT/enr-model-loader-2.6.12-SNAPSHOT.jar:/home/petr/.m2/repository/ai/enr/enr-compute-cpu/2.6.12-SNAPSHOT/enr-compute-cpu-2.6.12-SNAPSHOT.jar ai.enr.cli.EnrCli start -c enr.yaml --web`  
- ENR version/health: `{'version': '2.6.12', 'name': 'ENR'}` / `{'status': 'healthy', 'checks': []}`  
- Ollama version: `{'version': '0.40.16'}`  
- Clean GPU baseline before benchmark: `{'vram_used_mib': 271.0, 'vram_free_mib': 15572.0, 'gpu_util_pct': 0.0, 'power_w': 17.26, 'gpu_temp_c': 44.0}`

| Key | Model | SHA-256 (actual) | ENR/Ollama same bytes | Size |
|---|---|---|---|---|
| llama | llama3.2:3b | dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff | yes | 2019377376 bytes |
| mimo | MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0 | c97c89c47c99b41bada8544236693deb8f40e2bc4979daf14a9acd9b153c787b | yes | 9527497632 bytes |

Llama is the Ollama blob `sha256-dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff` (2,019,377,376 bytes), shared by ENR and Ollama; MIMO ENR GGUF and Ollama blob are byte-identical (SHA-256 `c97c89c4...`, 9,527,497,632 bytes). No model was downloaded or substituted.

## 2. Summary of Measured Results

- **Three-way Llama (ENR_NATIVE, ENR→Ollama proxy, direct Ollama):** all paths completed with 0 failed measured requests and deterministic backend/mode labels; `fallback=false` in measured responses; proxy quality matches direct Ollama.
- **Llama loading/unloading:** 3 cycles; load median 1.606 s; cold first token median 2.524 s; warm TTFT 0.0586 s; GPU loaded/after 2546/271 MiB; GPU returned 3/3; 3 cycles; load median n/a s; cold first token median 3.372 s; warm TTFT 0.0262 s; GPU loaded/after 2752/271 MiB; GPU returned 3/3; 3 cycles; load median 3.392 s; cold first token median 3.480 s; warm TTFT 0.0149 s; GPU loaded/after 2752/271 MiB; GPU returned 3/3.
- **Llama prefill/TTFT ENR/Ollama ratios at 32/128/512/1024/8192/32768 tokens:** 248.8%, 226.7%, 142.2%, 143.4%, 345.8%, 720.9%; proxy/Ollama ratios = 130.9%, 118.1%, 98.7%, 102.1%, 102.4%, 99.7%.
- **Llama decode ENR/Ollama full-length server ratios at 32/128/512/1024:** 81.9%, 77.5%, 72.8%, n/a.
- **MIMO prefill TTFT medians:** ENR = 4.154 s, 6.042 s, 11.767 s, 23.930 s; Ollama = 0.265 s, 0.332 s, 0.492 s, 0.821 s. 0 errors/OOM, no CPU fallback. Decode remains ~5 tok/s vs Ollama ~85 tok/s.
- **Quality:** Llama = {'OLLAMA': '17/20', 'PROXY': '17/20', 'ENR': '17/20'}; MIMO = {'OLLAMA': '19/20', 'ENR': '19/20'}; MIMO ENR long-context retrieval/extraction exact (`COBALT-2749`, `ZEBRA-8317`).
- **Stability:** llama/ENR: 2562 req, 0 err, 1800 s, llama/PROXY: 3428 req, 0 err, 1800 s, llama/OLLAMA: 3396 req, 0 err, 1800 s, mimo/ENR: 144 req, 0 err, 1802 s, mimo/OLLAMA: 1970 req, 0 err, 1799 s.
- **Qwen4/DeepSeek:** Qwen4 ENR real generation verified; Ollama HTTP 500 unknown pre-tokenizer `qwen4`. DeepSeek legacy ENR rejected (`MLA_LEGACY_KV_B`); Ollama real generation verified. See `ENR_ARCHITECTURE_VERIFICATION.md`.

## 3. Loading and Unload Cycles (3 cycles per engine/model)

### Llama 3.2 3B
| Engine | Cycles | Load (s) | Cold first token (s) | Warm TTFT (s) | Unload (s) | GPU loaded MiB | GPU after MiB | Returned | RSS loaded MB | Backend | Mode | Fallback |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ENR | 3 | 1.606 | 2.524 | 0.0586 | 0.365 | 2546.0 | 271.0 | 3/3 | 3404.7 | ENR_NATIVE | ENR_NATIVE | False |
| PROXY | 3 | n/a | 3.372 | 0.0262 | 0.149 | 2752.0 | 271.0 | 3/3 | 2475.5 | OLLAMA_PROXY | OLLAMA | False |
| OLLAMA | 3 | 3.392 | 3.480 | 0.0149 | 0.146 | 2752.0 | 271.0 | 3/3 | 866.8 |  |  | None |

### MIMO / Qwen35
| Engine | Cycles | Load (s) | Cold first token (s) | Warm TTFT (s) | Unload (s) | GPU loaded MiB | GPU after MiB | Returned | RSS loaded MB | Backend | Mode | Fallback |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ENR | 3 | 0.333 | 11.991 | 0.2204 | 0.646 | 8734.0 | 271.0 | 3/3 | 12991.0 | ENR_NATIVE | ENR_NATIVE | False |
| OLLAMA | 3 | 5.489 | 5.613 | 0.1054 | 0.199 | 8802.0 | 271.0 | 3/3 | 1688.3 |  |  | None |

All cycles unloaded to the clean GPU baseline (271 MiB) and reported `post_unload_loaded=false`. The 3-cycle requirement is satisfied for ENR native, ENR→Ollama proxy (Llama), direct Ollama, and both models.

## 4. Prefill / TTFT

TTFT is client time to first streamed content; ENR `prefill_ms` is server-reported prefill duration. Target sizes are prompt target tokens; 3 reps per point with one excluded warmup.

### Llama 3.2 3B (three-way)
| Target | O TTFT s | O n/err | P TTFT s | P n/err | E TTFT s | E n/err | P/O TTFT | E/O TTFT | E prefill ms | E prompt tps | O prompt tps | E/O prompt | E prompt tok | O prompt tok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 0.0233 | 0/3 | 0.0304 | 0/3 | 0.0579 | 0/3 | 130.9% | 248.8% | 49.10 | 1466.5 | 8060.3 | 18.2% | 72 | 62 |
| 128 | 0.0328 | 0/3 | 0.0388 | 0/3 | 0.0744 | 0/3 | 118.1% | 226.7% | 63.59 | 2653.4 | 10598.3 | 25.0% | 168 | 158 |
| 512 | 0.0998 | 0/3 | 0.0985 | 0/3 | 0.1419 | 0/3 | 98.7% | 142.2% | 127.60 | 4325.9 | 12190.2 | 35.5% | 552 | 542 |
| 1024 | 0.1734 | 0/3 | 0.1770 | 0/3 | 0.2486 | 0/3 | 102.1% | 143.4% | 232.93 | 4567.9 | 13309.3 | 34.3% | 1064 | 1054 |
| 8192 | 1.2729 | 0/3 | 1.3037 | 0/3 | 4.4013 | 0/3 | 102.4% | 345.8% | 4339.24 | 1897.2 | 13132.8 | 14.4% | 8232 | 8222 |
| 32768 | 7.5031 | 0/3 | 7.4824 | 0/3 | 54.0902 | 0/3 | 99.7% | 720.9% | 53940.29 | 608.2 | 6835.3 | 8.9% | 32808 | 32798 |

### MIMO / Qwen35
| Target | O TTFT s | O n/err | E TTFT s | E n/err | E/O TTFT | E prefill ms | E prompt tps | O prompt tps | E/O prompt | E prompt tok | O prompt tok |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | 0.2652 | 0/3 | 4.1535 | 0/3 | 1566.3% | 4141.28 | 127.0 | 2965.1 | 4.3% | 526 | 525 |
| 1024 | 0.3322 | 0/3 | 6.0415 | 0/3 | 1818.5% | 6024.88 | 172.1 | 4351.4 | 4.0% | 1037 | 1036 |
| 2048 | 0.4917 | 0/3 | 11.7671 | 0/3 | 2393.4% | 11739.73 | 175.6 | 5570.0 | 3.1% | 2061 | 2060 |
| 4096 | 0.8212 | 0/3 | 23.9303 | 0/3 | 2913.9% | 23898.76 | 171.9 | 6395.6 | 2.7% | 4109 | 4108 |

The previous MIMO 512-token prefill OOM and 1024-token unavailability are fixed; MIMO prefill completes through 4,096 tokens in the live service. Ollama remains faster, especially Llama at long context and MIMO.

## 5. Generation / Decode

Server decode tok/s uses server-reported eval duration/count; client decode uses streaming token arrival intervals. For `1024` early-EOS rows are reported separately and equivalent-length ratios use full-length rows.

### Llama 3.2 3B (three-way)
| Target | O tokens | O srv tok/s | O cli tok/s | O early | P tokens | P srv tok/s | P cli tok/s | P early | E tokens | E srv tok/s | E cli tok/s | E early | E/O srv% | E/O cli% | P/O cli% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 32,32,32 | 271.0 | 263.2 | 0 | 32,32,32 | n/a | 277.3 | 0 | 32,32,32 | 221.9 | 181.7 | 0 | 81.9% | 69.0% | 105.3% |
| 128 | 128,128,128 | 276.8 | 274.5 | 0 | 128,128,128 | n/a | 272.5 | 0 | 128,128,128 | 214.5 | 189.3 | 0 | 77.5% | 69.0% | 99.3% |
| 512 | 512,512,512 | 276.1 | 275.4 | 0 | 512,512,512 | n/a | 273.0 | 0 | 512,512,512 | 201.1 | 182.7 | 0 | 72.8% | 66.4% | 99.1% |
| 1024 | 1024,239,222 | 273.8 | 273.4 | 2 | 1024,239,222 | n/a | 272.4 | 2 | 282,287,187 | 214.6 | 202.2 | 3 | n/a | n/a | 99.6% |

### MIMO / Qwen35
| Target | O tokens | O srv tok/s | O cli tok/s | O early | E tokens | E srv tok/s | E cli tok/s | E early | E/O srv% | E/O cli% |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 32,32,32 | 85.5 | 89.7 | 0 | 32,32,32 | 6.0 | 5.8 | 0 | 7.1% | 6.5% |
| 128 | 128,128,128 | 85.0 | 85.8 | 0 | 128,128,128 | 5.8 | 5.8 | 0 | 6.8% | 6.7% |
| 512 | 512,512,512 | 84.8 | 85.0 | 0 | 512,512,512 | 5.0 | 4.9 | 0 | 5.8% | 5.8% |

ENR Llama decode is ~73–82% of Ollama full-length server throughput in this run (32: 81.9%, 128: 77.5%, 512: 72.8%; 1024 early-EOS). MIMO ENR decode is ~5 tok/s vs Ollama ~85 tok/s (~6%).

## 6. Concurrency, Cancellation, API Compatibility

### Llama 3.2 3B
| Level | O agg | O TTFT | O comp | O fail | P agg | P TTFT | P comp | P fail | E agg | E TTFT | E comp | E fail | E/O agg% | P/O agg% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 252.3 | 0.0223 | 0.253 | 0 | 257.3 | 0.0205 | 0.246 | 0 | 156.6 | 0.0556 | 0.407 | 0 | 62.1% | 102.0% |
| 2 | 244.1 | 0.1470 | 0.277 | 0 | 258.1 | 0.1465 | 0.350 | 0 | 179.6 | 0.0806 | 0.711 | 0 | 73.6% | 105.7% |
| 4 | 255.0 | 0.3674 | 0.595 | 0 | 261.2 | 0.3767 | 0.604 | 0 | 180.6 | 0.1298 | 1.409 | 0 | 70.8% | 102.5% |
| 8 | 259.9 | 0.8807 | 1.107 | 0 | 258.7 | 0.8722 | 1.103 | 0 | 179.8 | 0.2290 | 2.842 | 0 | 69.2% | 99.5% |

### MIMO / Qwen35
| Level | O agg | O TTFT | O comp | O fail | E agg | E TTFT | E comp | E fail | E/O agg% |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 61.2 | 0.1652 | 0.522 | 0 | 6.9 | 0.3888 | 4.646 | 0 | 11.3% |
| 2 | 63.9 | 0.3968 | 0.754 | 0 | 5.2 | 0.6035 | 12.340 | 0 | 8.1% |
| 4 | 65.3 | 0.8909 | 1.236 | 0 | 4.6 | 0.9415 | 27.453 | 0 | 7.0% |

MIMO ENR no longer crashes under 2/4 concurrent requests (previous SIGSEGV in `libcuda.so.1` at level 2+). The native execution lock serializes GPU work safely; throughput is correspondingly limited. Cancellation/recovery: Llama OLLAMA/PROXY/ENR closed after first chunk + recovery OK, no errors; MIMO OLLAMA/ENR closed after first chunk + recovery OK, no errors.

### Provider-mode probes

| Probe | Observed |
|---|---|
| enr_native_loaded | {"body": ["ENR_NATIVE", "ENR_NATIVE", false, "enr-native"], "ok": true, "status": 200} |
| enr_forced_ollama_loaded | {"body": ["OLLAMA_PROXY", "OLLAMA", false, "ollama"], "ok": true, "status": 200} |
| auto_unloaded | {"backend": "OLLAMA_PROXY", "fallback": false, "ok": true, "provider": "ollama", "routing_reason": "registered in Ollama ('llama3.2:3b'); not registered as a usable local native ENR model", "selected_provider": "ollama", "status": 200} |

`/api/chat` and `/api/generate` non-streaming returned HTTP 200 for direct Ollama, ENR native and ENR proxy paths; unknown model remained HTTP 404; detailed API metrics are in `ENR_FINAL_BENCHMARK.json` (`G_api`).

## 7. 30-Minute Stability

| Model | Engine | Actual s | Target s | Requests | Errors | Eval tokens | Aborted | Recovery OK | Backends | Fallback values |
|---|---|---|---|---|---|---|---|---|---|---|
| llama | ENR | 1800.4 | 1800 | 2562 | 0 | 327936 | none | True | ENR_NATIVE | False |
| llama | PROXY | 1800.0 | 1800 | 3428 | 0 | 438784 | none | True | OLLAMA_PROXY | False |
| llama | OLLAMA | 1800.3 | 1800 | 3396 | 0 | 434688 | none | True |  | None |
| mimo | ENR | 1802.1 | 1800 | 144 | 0 | 9216 | none | True | ENR_NATIVE | False |
| mimo | OLLAMA | 1799.4 | 1800 | 1970 | 0 | 126080 | none | True |  | None |

Each stability stage ran continuous `GEN_PROMPT` streaming requests for a 1,800 s target, followed by unload and recovery request. The proxy stability stage exercises ENR `provider_mode=OLLAMA` with the same Ollama backend. Detailed per-request samples are in `ENR_FINAL_BENCHMARK.json` (`F_stability`).

## 8. Quality (20 prompts per engine/model)

| Model | Engine | Objective pass | Failed prompts / divergence summary |
|---|---|---|---|
| llama | OLLAMA | 17/20 | extract_csv, math_apples, code_trace |
| llama | PROXY | 17/20 | extract_csv, math_apples, code_trace |
| llama | ENR | 17/20 | extract_csv, math_apples, code_trace |
| llama | (divergences) | - | 3 divergence(s) vs Ollama baseline |
| mimo | OLLAMA | 19/20 | extract_csv |
| mimo | ENR | 19/20 | extract_csv |
| mimo | (divergences) | - | 0 divergences vs Ollama baseline |

Llama failures are identical for Ollama, proxy and ENR (`extract_csv`, `math_apples`, `code_trace`); remaining divergences are formatting-only and all objective checks match. MIMO ENR and Ollama both pass 19/20 and match exactly, including long-context retrieval. See `ENR_FINAL_QUALITY_REPORT.md`.

## 9. Qwen4 and DeepSeek Real-Model Feasibility

| Model | ENR result | Ollama result | Final status |
|---|---|---|---|
| Qwen4 (`qwen4exp`, 36.1 GB) | load OK (0.626 s), state `{'loaded': True, 'backend': 'cuda', 'execution_path': 'cuda', 'architecture': 'qwen4exp', 'load_ms': 612}`, generation `'The user is asking about the capital'` tokens=8, first content 31.43 s, backend=ENR_NATIVE | HTTP 500: HTTP 500: {"error":"llama-server process has terminated: exit status 1: error loading model: error loading model vocabulary: unknown pre-tokenizer type: 'qwen4' | ENR supported (slow); Ollama unsupported |
| DeepSeek legacy (`deepseek2`, 10.36 GB) | HTTP 422: {"error":{"code":"START_FAILED","message":"ENR native model 'deepseek-coder-v2:16b-lite-instruct-q4_K_M' is not executable by the native engine: architecture 'deepseek2' is not exe | HTTP 200, content=' 4', total=7.42 s | ENR BLOCKED (legacy layout); Ollama supported |

No substitute artifact was used for DeepSeek or Qwen4.

## 10. Reproduction

```bash
# final build (Java 25)
env JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 PATH=$JAVA_HOME/bin:$PATH \
  mvn -q install -DskipTests -Dmaven.repo.local=/home/petr/.m2/repository
# restart ENR service (exact command in ENR_COMPLETE_REMEDIATION_REPORT.md)
# stages were run via /tmp/opencode/run_final_remediation_benchmark.py env|loading|prefill|generation|concurrency|quality|api|stability
```

## 11. Final Benchmark Verdict

The final build completed the three-way Llama benchmark and MIMO benchmark with zero failed measured requests, 3 load/unload cycles per combination, 20-prompt quality checks per model/engine, and 30-minute stability per supported engine/model. Correctness, memory safety, concurrency safety, provider duality and long-context MIMO retrieval are verified. Performance is **not** at Ollama parity: Llama decode is ~73–82% of Ollama and long-context TTFT is much worse; MIMO decode is ~6% of Ollama and prefill is substantially slower. Qwen4 Ollama remains unsupported and DeepSeek ENR remains blocked on the absent split-layout artifact.
