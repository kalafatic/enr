# ENR Architecture Verification

**Date:** 2026-12-16  
**Final build:** service PID `3901768`; full tests and gated real-model tests on Java 25  
**Artifacts:** actual local GGUF hashes; no substitution/download.

## 1. Architecture Matrix

| Architecture / artifact | SHA-256 | ENR native | Ollama | ENR→Ollama proxy | Notes |
|---|---|---|---|---|---|
| Llama `llama3.2:3b` (`llama`, Q4_K_M) | dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff | VERIFIED | VERIFIED | VERIFIED via ENR `provider_mode=OLLAMA` | ENR native fused CUDA; proxy OLLAMA_PROXY; deterministic modes; 3-way benchmark + 20-prompt quality + 30-min stability |
| MIMO/Qwen35 `MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0` (`qwen35`, Q8_0) | c97c89c47c99b41bada8544236693deb8f40e2bc4979daf14a9acd9b153c787b (ENR file = Ollama blob) | VERIFIED (native prefill 512-4096 tokens; no OOM) | VERIFIED | VERIFIED explicit proxy probe | Quality 19/20 = Ollama; long-context exact; no OOM/SIGSEGV; decode ~5 tok/s remains slow |
| Qwen4 `qwen4.gguf` (`qwen4exp`, Q4_K) | daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5 | VERIFIED real generation (8 tokens; first content ~31.4 s; ENR_NATIVE); 6/6 Qwen4 tests pass | UNSUPPORTED by Ollama 0.40.16 (HTTP 500) | n/a (Ollama cannot load) | Ollama HTTP 500 unknown pre-tokenizer 'qwen4'; ENR works but slow |
| DeepSeek legacy `deepseek-coder-v2:16b-lite-instruct-q4_K_M` (`deepseek2`) | 50ec78036433265965ed1afd0667c00c71c12aa70bcf383be462cb8e159db6c0 | BLOCKED explicit 422 missing MLA_LEGACY_KV_B | VERIFIED real generation (' 4') | n/a for ENR (rejected) | No compatible split-layout DeepSeek artifact locally; no substitution |

## 2. Real-Model Verification Details

### Llama `llama3.2:3b` (`llama`, 28 blocks, d_model 3072, 8 KV heads)

- ENR native: fused CUDA path; final benchmark 3-way all stages 0 errors; loading 3/3 cycles returned GPU; prefill up to 32,768 tokens; decode full-length 32–1024; concurrency levels 1–8.
- ENR→Ollama proxy: explicit `provider_mode=OLLAMA`, `OLLAMA_PROXY`, selected provider `ollama`, 0 fallback, quality exactly matches direct Ollama, 30-minute proxy stability included.
- Direct Ollama: reference path; all benchmark and quality stages completed.

### MIMO/Qwen35 `MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0` (`qwen35`, 32 blocks, hybrid full_interval=4, SSM)

- ENR native: 512/1024/2048/4096 prefill in final service (0 errors); direct 8K prefill; 20-prompt quality 19/20 identical to Ollama; long-context retrieval/extraction exact; 30-min stability 0 errors; 4K/8K no OOM; concurrency 1/2/4 0 failures; CPU fallbacks `{}`.
- Numerics: MiMo CUDA prefill vs CPU max |logit diff| 2.19e-5; decode vs fresh prefill 3.03e-5; real Q8 MMA seq=64 maxDiff 0.003675 (bounded).
- ENR→Ollama proxy: explicit MIMO proxy probe via `mimo-oracle:latest` returned backend `OLLAMA_PROXY`, selected `ollama`, fallback false.
- Direct Ollama: real-model quality 19/20 and all prefill/generation/concurrency/stability stages.

### Qwen4 (`qwen4exp`, Q4_K, 36,078,191,648 bytes, 912 tensors)

- Final-service ENR load: HTTP `200` in `0.626` s; state `{'loaded': True, 'backend': 'cuda', 'execution_path': 'cuda', 'architecture': 'qwen4exp', 'load_ms': 612}`; GPU after generation `{'used_mib': 7288.0, 'free_mib': 8554.0}`.
- ENR real generation: HTTP `200`, content `'The user is asking about the capital'`, tokens `8`, prompt tokens `13`, first content `31.43` s, backend `ENR_NATIVE`.
- Ollama: HTTP `500` — `HTTP 500: {"error":"llama-server process has terminated: exit status 1: error loading model: error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'\nerror loading model: error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'"}`.
- Qwen4 tests passed: Load, DeltaLayer (542 ms len=8192), Forward (40 layers 21,654 ms), Generation (CPU tokens `[11751,13,561,6511]`, 35,192 ms), Runtime (max 8 tokens, 30.13 s range), CUDA generation (`[264,3177,303,279]`, fallbacks={}).

### DeepSeek legacy (`deepseek2`, `deepseek-coder-v2:16b-lite-instruct-q4_K_M`, 10.36 GB)

- ENR: HTTP `422` explicit rejection — `{"error":{"code":"START_FAILED","message":"ENR native model 'deepseek-coder-v2:16b-lite-instruct-q4_K_M' is not executable by the native engine: architecture 'deepseek2' is not executable: missing MLA_LEGACY_KV_B: not implemented in the sha`; catalog `{'loaded': False, 'backend': '', 'architecture': 'deepseek2', 'native_ready': False, 'native_executable': False, 'native_missing': ['MLA_LEGACY_KV_B: not implemented in the shared execution engine'], 'native_readiness_reason': "architecture 'deepseek2' is not executable: missing MLA_LEGACY_KV_B: not implemented in the shared execution engine"}`.
- Ollama: HTTP `200`, content `' 4'` on real prompt `What is 2+2?` in `7.42` s, prompt tokens `20`.
- This legacy combined `attn_kv_b` layout is explicitly unsupported by ENR native (`MLA_LEGACY_KV_B` missing). No split-layout DeepSeek artifact exists locally; real-model ENR DeepSeek validation is **BLOCKED**, not silently substituted.

## 3. Automated Architecture Test Evidence

| Test class / batch | Tests | Result | Key evidence |
|---|---|---|---|
| Full default Maven suite | 441 total (53 skipped) | 0 failures / 0 errors | All modules build and test success under Java 25 |
| Llama gated CUDA/numerical/lifecycle/quality/perf | 16 | 0 failures | 23 decode steps argmax match; Q4_K prefill drift 4.42e-4; reload inference 16 tokens |
| MiMo gated oracle/path/hybrid/memory-concurrency | 7 | 0 failures | max logit diff 2.19e-5; decode diff 3.03e-5; 512 prefill 3.77 s; real Q8 MMA bounded |
| Qwen4 gated load/delta/forward/generation/runtime/CUDA | 6 | 0 failures | CPU/CUDA real generations; delta layer 542 ms; 40-layer forward 21.65 s |
| `DeepSeekCudaMlaTest` (full suite) | 1 | 0 failures | MLA kernel/unit verification; real legacy artifact ENR remains blocked |

## 4. Architecture Changes in This Iteration

- Preserved shared architecture/adapters (`HybridKernels`, `ComputeBackend`, `CudaBackend`, shared tokenizer/loader/execution framework); no duplicate engine, scheduler, tokenizer, or lifecycle manager.
- Added concurrency serialization locks in `HybridTransformer`, `Qwen4Transformer`, `DeepSeekTransformer` rather than duplicate engines.
- Q8 production MMA path remains within `CudaBackend.matmulQuantized`; exact path remains for small/untileable shapes. New hybrid attention kernel lives in shared `HybridKernels`/`hybrid_kernels.cu`; PTX is in sync.
- MIMO/Qwen35, Llama, Qwen4, DeepSeek adapters continue through common runtime lifecycle and provider routing; no new parallel provider configuration system.

## 5. Architecture Readiness Verdict

- **Llama:** VERIFIED real-model end-to-end (ENR native + proxy + Ollama).
- **MIMO/Qwen35:** VERIFIED memory-safe/concurrent/long-context end-to-end (ENR native + proxy probe + Ollama); performance remains below Ollama.
- **Qwen4:** VERIFIED ENR native real generation; Ollama unsupported by tokenizer; ENR slow.
- **DeepSeek:** BLOCKED for ENR native real model due to absent compatible split-layout artifact; legacy layout explicitly rejected; Ollama verified.
