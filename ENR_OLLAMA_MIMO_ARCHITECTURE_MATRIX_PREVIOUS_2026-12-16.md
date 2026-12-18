# ENR vs Ollama — Architecture Verification Matrix

**Date:** 2026-12-16  
**Mode:** Implementation-free benchmark; no production source modified.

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

- **Llama:** real-model end-to-end verified on ENR CUDA and Ollama using the same GGUF blob; ENR quality 17/20 equals Ollama 17/20 with same model errors and only formatting differences; performance is below Ollama targets.
- **MIMO/Qwen35:** real-model end-to-end short-prompt generation verified on both ENR CUDA and Ollama using byte-identical artifacts; ENR native hybrid GPU kernels are used (`fallbacks={}`) but 512-token prefill and 1,026+ token long-context quality cause JVM heap OOM and concurrent level-2 requests cause a native `libcuda` SIGSEGV. Ollama completes all tested MIMO prompts including long-context retrieval.
- **Qwen4:** ENR real generation verified (8 tokens, 30.13 s first content, backend ENR_NATIVE); Ollama load failed because its tokenizer does not recognize `qwen4` pre-tokenizer (`unknown pre-tokenizer type: 'qwen4'`).
- **DeepSeek:** ENR rejected legacy combined KV layout (`MLA_LEGACY_KV_B` absent); Ollama loaded the same artifact and answered a real prompt (`4`), confirming the artifact and Ollama support; ENR real-model DeepSeek generation remains BLOCKED.
- **Synthetic tests:** existing unit/synthetic suites are explicitly not used as real-model verification. No synthetic result is presented in place of the failed/blocked real-model entries.