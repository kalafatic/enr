# ENR vs Ollama — Architecture Verification Matrix

**Date:** 2026-12-17  
**Mode:** Implementation-free benchmark; no production source modified.  
**Previous matrix preserved as:** `ENR_OLLAMA_MIMO_ARCHITECTURE_MATRIX_PREVIOUS_2026-12-16.md`.

## Architecture Verification Matrix

Real-model artifacts were identified from GGUF metadata, not filenames. Actual SHA-256 values are listed in Section 1 and in the checksum inventory below. Llama shares one blob between ENR and Ollama; MIMO/Qwen35 ENR and Ollama artifacts are byte-identical; Qwen4 ENR file and Ollama blob are byte-identical; DeepSeek blob is an Ollama artifact.

| Architecture | Model available | ENR real generation | GPU execution | Ollama supported | Status |
|---|---|---|---|---|---|
| Llama | YES — llama3.2:3b Q4_K (same blob ENR/Ollama) | YES — real API generation 5 reps across 32–32K prefill + 32/128/512/1024/1024-token generation + 20 quality prompts + concurrency 1–8 | YES — backend=ENR_NATIVE/fused_cuda, GPU util up to 100%, ~2.9 GiB VRAM loaded (Ollama ~3.1 GiB) | YES — llama3.2:3b | REAL-MODEL VERIFIED (correctness equal; performance below Ollama targets) |
| MIMO/Qwen35 | YES — MiMo-V2.6-Distill-Qwen-9B Q8_0 (byte-identical ENR/Ollama) | YES — real API generation 32/128/512/1024 (5/5 each), prefill 32/128/512/1024 (5/5 each), quality 19/20 (long-context retrieval passes), concurrency 1/2/4/8 (0 failures), quality equal to Ollama with 0 divergences | YES — backend=ENR_NATIVE/cuda, ~9.1 GiB VRAM; Java real-forward profiler confirms hybrid GPU kernels (gemv_q8_0_batch_exact, delta_rule_batch, gemv_q8_0_warp, rmsnorm, rmsnorm_gated_silu, silu_mul) and `fallbacks={}` | YES — mimo-oracle:latest byte-identical blob; full matrix and quality pass | REAL-MODEL VERIFIED (performance below Ollama; see ratios) |
| Qwen4 | YES — qwen4.gguf `qwen4exp` 56.4B Q4_K_M 36 GB; Ollama qwen4-oracle same blob | YES — ENR API start cuda 1.253 s; prompt 13 tokens; first content 25.30 s; 8 tokens "The user has written \"The capital"; backend ENR_NATIVE | YES — ENR CUDA path; VRAM rose to 10407 MiB; execution_path=cuda | NO — Ollama 0.40.16 HTTP 500: {"error":"llama-server process has terminated: exit status 1: error loading model: error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'\nerror loading model: error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'"} | ENR real generation works (slow prefill ~25 s), Ollama unsupported (pre-tokenizer 'qwen4') |
| DeepSeek | YES — deepseek-coder-v2:16b-lite-instruct-q4_K_M legacy `deepseek2` layout 10.36 GB | BLOCKED — {"error":{"code":"START_FAILED","message":"ENR native model 'deepseek-coder-v2:16b-lite-instruct-q4_K_M' is not executable by the native engine: architecture 'deepseek2' is not executable: missing MLA_LEGACY_KV_B: not implemented in the shared execution engine"}} | N/A for ENR (model rejected; no native execution) | YES — real Ollama generation: "4", 6.32 s total incl. load, prompt 20 tokens | ENR BLOCKED; Ollama supported |

### Real vs synthetic separation

- Every matrix real-model entry above is based on actual local GGUF inference through ENR/Ollama, with raw results in `ENR_OLLAMA_MIMO_BENCHMARK.json`, `ENR_OLLAMA_MIMO_ARCHITECTURE_MATRIX.md` and the raw `/tmp/opencode/arch_extra.json`.
- Synthetic/unit tests were not used to claim real-model verification. The Java profiler runs (`EnrPrefillBreakdown`, `MiMoVerify`) load real GGUF weights and execute real forwards, but are used only for kernel-family decomposition/fallback observability, not as substitutes for end-to-end API generation.
- Ollama qwen4-oracle failure is a real load failure (`unknown pre-tokenizer type: 'qwen4'`); no substitution was made. DeepSeek ENR rejection is explicit (`MLA_LEGACY_KV_B`); no silent fallback or claim of support.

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

### Native error / failure evidence

- Current run (2026-12-17): no ENR MIMO OOM, timeout or SIGSEGV occurred. MIMO prefill 32/128/512/1024 completed 5/5 each, all 20 quality prompts completed (19/20 pass equal to Ollama), and concurrency levels 1/2/4/8 completed with 0 failed requests.
- Preserved previous run (2026-12-16, pre-fix build): MIMO 512-token prefill failed 4/5 with `java.lang.OutOfMemoryError: Java heap space` / timeout, 1024-token prefill did not complete, long-context quality failed with heap OOM, and concurrency level 2+ crashed in `libcuda.so.1` SIGSEGV. Those failures are preserved in `ENR_OLLAMA_MIMO_BENCHMARK_PREVIOUS_2026-12-16.*`; the current build results above are the fresh measurement on the same host and same artifacts.
- Qwen4 ENR real generation on the current build returned "The user has written \"The capital" (prompt 13 tokens, first content 25.30 s, 8 eval tokens, backend ENR_NATIVE); this is model/template output behaviour, recorded as-is.
- DeepSeek ENR rejection: {"error":{"code":"START_FAILED","message":"ENR native model 'deepseek-coder-v2:16b-lite-instruct-q4_K_M' is not executable by the native engine: architecture 'deepseek2' is not executable: missing MLA_LEGACY_KV_B: not implemented in the shared execution engine"}}

## Artifact checksum inventory

| Artifact | Size (bytes) | Actual SHA-256 | Path |
|---|---|---|---|
| qwen4.gguf | 36078191648 | daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5 | /home/petr/.enr/models/qwen4/qwen4.gguf |
| MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf | 9527497632 | c97c89c47c99b41bada8544236693deb8f40e2bc4979daf14a9acd9b153c787b | /home/petr/.enr/models/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf |
| sha256-c97c89c47c99b41bada8544236693deb8f40e2bc4979daf14a9acd9b153c787b | 9527497632 | c97c89c47c99b41bada8544236693deb8f40e2bc4979daf14a9acd9b153c787b | /usr/share/ollama/.ollama/models/blobs/sha256-c97c89c47c99b41bada8544236693deb8f40e2bc4979daf14a9acd9b153c787b |
| sha256-daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5 | 36078191648 | daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5 | /usr/share/ollama/.ollama/models/blobs/sha256-daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5 |
| sha256-50ec78036433265965ed1afd0667c00c71c12aa70bcf383be462cb8e159db6c0 | 10364416480 | 50ec78036433265965ed1afd0667c00c71c12aa70bcf383be462cb8e159db6c0 | /usr/share/ollama/.ollama/models/blobs/sha256-50ec78036433265965ed1afd0667c00c71c12aa70bcf383be462cb8e159db6c0 |
| sha256-dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff | 2019377376 | dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff | /usr/share/ollama/.ollama/models/blobs/sha256-dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff |
| sha256-f5f1dd8920d417aac2718b0bda3403da274301efdd6760b4f0f4b864ff2ad57d | 16810714464 | f5f1dd8920d417aac2718b0bda3403da274301efdd6760b4f0f4b864ff2ad57d | /usr/share/ollama/.ollama/models/blobs/sha256-f5f1dd8920d417aac2718b0bda3403da274301efdd6760b4f0f4b864ff2ad57d |

## Architecture summary

- **Llama:** real-model end-to-end verified on ENR CUDA and Ollama using the same GGUF blob; ENR quality 17/20 equals Ollama 17/20 with identical model errors and formatting/shared-failure divergences; performance below Ollama targets; 30-minute stability and 3 load/unload cycles completed with recovery.
- **MIMO/Qwen35:** real-model end-to-end verified on both ENR CUDA and Ollama using byte-identical artifacts: prefill 32/128/512/1024 5/5, generation 32/128/512/1024 5/5, quality 19/20 both with 0 divergences (long-context retrieval passes), concurrency 1/2/4/8 with 0 failures, 30-minute stability (see main report), hybrid GPU kernels used with `fallbacks={}`. Performance remains below Ollama (decode ~29–34%, prefill TTFT 2.95–17.0× slower).
- **Qwen4:** ENR real generation verified (1.25 s API load, 25.30 s first content, 8 eval tokens, backend ENR_NATIVE, GPU VRAM 10407 MiB used after generation); Ollama load failed because its tokenizer does not recognize the `qwen4` pre-tokenizer (`unknown pre-tokenizer type: 'qwen4'`).
- **DeepSeek:** ENR rejected the legacy combined KV layout (`MLA_LEGACY_KV_B: not implemented in the shared execution engine`); Ollama loaded the same artifact and answered a real prompt (`4`), confirming the artifact and Ollama support; ENR real-model DeepSeek generation remains BLOCKED.
- **Synthetic tests:** existing unit/synthetic suites are explicitly not used as real-model verification. No synthetic result is presented in place of the failed/blocked real-model entries.

## Post-Benchmark Follow-Up — Qwen4 Chat Template Fidelity (applied after this benchmark snapshot)

- Benchmark snapshot above (2026-12-17, pre-fix build): ENR executed `qwen4.gguf` natively on GPU (backend `ENR_NATIVE`, execution_path `cuda`, first content 25.30 s, 8 eval tokens) but the API `/api/chat` output was incoherent (`The user has written "The capital`), while raw-prompt continuation and the embedded GGUF chat template show the expected continuation (` Paris. The Eiff...`).
- Root cause: `ChatTemplates` routed Qwen4's template (ChatML markers) through generic `renderChatML`, omitting the template's mandatory `"Reasoning effort is set to high."` system turn and its `<think>` generation prompt (`<|im_start|>assistant\n<think>`).
- Follow-up fix (post-benchmark, per user instruction 'fix error using local model (qwen4...)'): `ChatTemplates.isQwen4` / `renderQwen4` added and wired in `EnrManager.buildPromptFor` before the generic ChatML branch; `ChatTemplatesTest` extended to 13 tests (0 failures); full suite 455 tests / 0 failures / 0 errors.
- Live verification with the local `qwen4.gguf` via the ENR API after the fix (`/tmp/opencode/qwen4_chat_fix_verify.log`): prompt `What is the capital of France? Reply with the single word only.` (num_predict 96, temperature 0, seed 42) returned coherent reasoning ending with the final answer `Paris` (`...The answer is \"Paris\". Just output \"Paris\".Paris`), finish_reason `stop`, 39 eval tokens, backend `ENR_NATIVE`; a second raw-style prompt `The capital of France is` returned coherent reasoning (`Okay, the user message is just 'The capital of` - an incomplete prompt). This follow-up was applied after the benchmark matrix was frozen; the measured tables above are the pre-fix benchmark snapshot and are preserved as measured.