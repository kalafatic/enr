# ENR Complete Remediation Report

**Date:** 2026-12-16  
**Repository:** `/home/petr/git/enr-221126`  
**Final build:** Java 25 (`/usr/lib/jvm/java-25-openjdk-amd64`), Maven local repo `/home/petr/.m2/repository`; `mvn -q install -DskipTests` exit 0; service PID `3901768`, version 2.6.12 on port 28780  
**Git HEAD:** `284ff12c3913fe1bc24ecccfbd44efde9c309665` (pre-existing and remediation working-tree changes preserved; no commit/push/reset/clean/stash performed).

## 1. Executive Summary

This iteration completed the critical ENR remediation: repaired the MIMO heap OOM and CUDA concurrency SIGSEGV, implemented a tensor-core Q8 production prefill path, compact hybrid GQA attention with resident KV/state, fused Q8 dense MLP, reusable pinned host staging, weak-key device buffer reclamation, safe native execution locking/chunking, and additive provider duality modes (`AUTO`, `ENR_NATIVE`, `OLLAMA`, opt-in `FALLBACK`) with deterministic observability and no blind post-content streaming fallback. All 10 required deliverables were generated from the final build and fresh final benchmark/quality/stability runs.

**Outcome in one paragraph:** The final build is **correct, memory-safe, concurrency-safe and provider-duality ready**, and the Ollama proxy and fallback policy are verified. It is **not performance-parity ready** against Ollama (Llama decode ~73–82%, MIMO decode ~5–6%, long-context prefill materially slower), Qwen4 Ollama remains unsupported, and DeepSeek native remains blocked on the absent split-layout artifact.

## 2. Root Cause and Remediation Matrix

| Defect / gap | Root cause | Implemented change | Verification |
|---|---|---|---|
| MIMO 512 prefill Java heap OOM; 1024 long-context unavailable | Strongly retained device/float caches, per-op confined host staging, replicated K/V + O(seq²) score buffers and unbounded per-request scratch for long prompts | Weak-key device float cache + stale buffer expunge (`CudaBackend`); reusable pinned host staging via `cuMemHostAlloc`/`cuMemFreeHost`; compact GQA `hybrid_attention`; resident KV/state buffers; fused Q8 `denseMlpQ8` (seq≥16); `HybridTransformer` 512-token prefill chunking preserving KV/state | MIMO 512/1024/2048/4096 live prefill completions; 8K direct completion; heap after GC stable ~12–12.5 GB; fallbacks={}; MIMO quality long-context exact |
| MIMO concurrent CUDA SIGSEGV (`libcuda.so.1`) | Concurrent native forwards on shared transformer/CUDA context without serialization | `ReentrantLock` around full hybrid forward; locks added to Qwen4/DeepSeek forward; existing locks/synchronization preserved | Concurrency levels 1/2/4 MIMO 0 failures; direct 2-thread argmax match; 30-min MIMO ENR stability 0 errors |
| Q8 prefill performance path | Exact batch GEMV used for long prefill | `CudaBackend.matmulQuantized` production MMA path (`dequant_q8_0_to_f16` + `gemm_f16_mma`) for seq≥32, in%64==0, scratch≤512 MiB; exact path retained otherwise | Synthetic Q8 MMA drift ≤0.0288 on maxAbs 98; real MIMO Q8 tensor maxDiff 0.003675 on maxAbs 15.93; all quantized tests pass |
| Host transfer / per-op driver overhead | Per-copy confined Arena zero-fill and repeated CUDA context binding | Pinned reusable host staging; per-thread context binding cache in `CudaDriver`/`CudaBackend` | MIMO 512 prefill 3.77 s direct/4.15 s API; 4K 24 s API; see CUDA report |
| Provider duality/fallback gap and stale fallback policy | Routing only had native-first/Ollama-second; no explicit modes, safe fallback gating or observability fields; stale native implicitly fell back | Additive `runtime.provider_mode` (AUTO/ENR_NATIVE/OLLAMA/FALLBACK) and `runtime.allow_provider_fallback` (default false); request `provider_mode`/`provider` parsing in Ollama/OpenAI/Manager handlers; `RoutingDecision` fallback metadata + response fields; fallback only pre-content streaming | TwoModeRoutingTest 27/27 pass incl. new HTTP/strict/proxy/fallback/streaming tests; live 3-way Llama and MIMO probes; full 441-test suite pass |

## 3. Files and Components Inspected / Modified

### Modified source/configuration/resource files (working tree; pre-existing changes preserved)

```text
enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java
enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaDriver.java
enr-compute-cuda/src/main/cuda/hybrid_kernels.cu
enr-compute-cuda/src/main/resources/ai/enr/compute/cuda/enr_hybrid_kernels.ptx
enr-compute-cuda/src/main/cuda/prefill_kernels.cu
enr-compute-cuda/src/main/resources/ai/enr/compute/cuda/enr_prefill_kernels.ptx
enr-compute/src/main/java/ai/enr/compute/HybridKernels.java
enr-inference/src/main/java/ai/enr/inference/HybridTransformer.java
enr-inference/src/main/java/ai/enr/inference/Qwen4Transformer.java
enr-inference/src/main/java/ai/enr/inference/DeepSeekTransformer.java
enr-manager/src/main/java/ai/enr/manager/EnrConfig.java
enr-manager/src/main/java/ai/enr/manager/EnrConfigLoader.java
enr-manager/src/main/java/ai/enr/manager/EnrManager.java
enr-manager/src/main/java/ai/enr/manager/router/RoutingDecision.java
enr-server/src/main/java/ai/enr/server/OllamaApiHandlers.java
enr-server/src/main/java/ai/enr/server/OpenAiApiHandlers.java
enr-server/src/main/java/ai/enr/server/ManagerApiHandlers.java
```

(Plus pre-existing working-tree modifications in compute CPU, model-loader tokenizer/GGUF, runtime GPU transformer/model instance, and test files preserved untouched in scope, and new tests `MiMoMemoryAndConcurrencyTest`, `CudaBackendTest` additions, `TwoModeRoutingTest` additions, `Qwen4CudaGenerationTest`, `LlamaQualityRegressionTest`, etc.)

### Components reused / inspected

- `HybridTransformer`, `Qwen4Transformer`, `DeepSeekTransformer`, `GpuTransformer`, `ModelInstance`, `TensorStores`, `ComputeBackend`, `CudaBackend`, `CudaDriver`, `HybridKernels`, `EnrManager`, `EnrConfig`, `EnrConfigLoader`, `RoutingDecision`, `OllamaApiHandlers`, `OpenAiApiHandlers`, `ManagerApiHandlers`, `TwoModeRoutingTest`, `DualBackendTest`, `OllamaCompatibilityTest`, `ApiIntegrationTest`.
- Shared architecture and adapters were preserved; no duplicate engine/scheduler/tokenizer/lifecycle/provider-config system was created.

## 4. Implementation Decisions

- **Fix MIMO heap at root cause, not by `-Xmx`:** weak-key device cache and stale device-buffer tracking; pinned host staging reusable instead of per-copy confined Arena; chunked prefill to bound scratch while preserving recurrent/KV state; no proactive unsafe cache clearing while tensors may be in use.
- **Resident KV/state:** compact GQA attention reads resident KV/state buffers and releases them through existing session reset/release paths.
- **Q8 threshold discipline:** production MMA path only for `seq >= 32`, `in % 64 == 0`, scratch ≤512 MiB; small-batch tests (seq=3) remain exact path; fallback to exact path for untileable shapes.
- **Concurrency safety:** native forward serialized with `ReentrantLock` rather than duplicate engines; serialized throughput is an accepted safety tradeoff and documented limitation.
- **Provider duality:** kept `ComputeBackend`/routing/manager architecture; added additive config/request fields; default remains safe native-first/Ollama-second with opt-in fallback only; response observability expanded on existing `RoutingDecision`/handlers; stale-native fallback is no longer implicit.
- **Streaming fallback:** allowed only before any content chunk was emitted; after content emission the original stream error propagates, preventing concatenated provider output.

## 5. Build and Test Results

- **Build/install:** `mvn -q install -DskipTests -Dmaven.repo.local=/home/petr/.m2/repository` — exit 0 (Java 25); installed jars timestamp 2026-12-16 21:32; service restarted with PID `3901768`.
- **Full default Maven suite:** `mvn test` — **441 tests, 0 failures, 0 errors, 53 skipped**, BUILD SUCCESS in 40.1 s. Module breakdown: Model Loader 24, Tokenizer 16, Compute CPU 19, Compute CUDA 17, Inference 38 (8 skipped), Runtime 11, Tests 316 (45 skipped).
- **Key new automated coverage:** Q8 MMA drift (`CudaBackendTest`), hybrid attention/resident state, MiMo oracle/CUDA path/memory+concurrency, Llama quality regression (20 prompts), Qwen4 CUDA generation, provider modes/HTTP/fallback/streaming (`TwoModeRoutingTest` now 27 tests, 0 failures).
- **Gated real-model/CUDA batches (all exit 0, 0 failures):** Llama 16 tests; MiMo 7 tests (+ direct real Q8 MMA and memory harnesses); Qwen4 6 tests; DeepSeek MLA test 1. Logs listed in section 8 and `ENR_FINAL_BENCHMARK.json` (`verification`).

## 6. Final Benchmark and Runtime Verification

- **Final benchmark:** `ENR_FINAL_BENCHMARK.md/.json/.csv` from `/tmp/opencode/bench_final_remediation.json`; service PID `3901768`. Three-way Llama (ENR native, ENR→Ollama proxy, direct Ollama), MIMO native/Ollama, loading 3 cycles, quality 20 prompts per engine/model, 30-min stability per supported engine/model, API/cancellation probes.
- **Key outcomes:** Llama loading all 9 cycles returned GPU to 271 MiB; Llama prefill 32–32768 all 0 errors; Llama generation all 0 errors; Llama concurrency levels 1–8 0 failures; MIMO prefill 512–4096 0 errors/OOM; MIMO concurrency 1/2/4 0 failures; MIMO long-context quality exact. Stability: see `ENR_FINAL_ACCEPTANCE_MATRIX.md` (all loops reached 1,800 s, 0 errors).
- **Quality:** Llama 17/20 for Ollama, proxy and ENR (identical failures; formatting-only ENR divergences); MIMO 19/20 for ENR and Ollama with 0 divergences; MIMO long-context exact. Qwen4 ENR real generation works (~31.4 s first content); Qwen4 Ollama HTTP 500 unknown pre-tokenizer; DeepSeek ENR HTTP 422 `MLA_LEGACY_KV_B`, Ollama works.

## 7. Remaining Issues / Known Limitations

- MIMO ENR real decode remains ~5 tok/s vs Ollama ~85 tok/s in final benchmark; long-context speed is improved but still far below Ollama.
- Qwen4 Ollama remains unsupported (HTTP 500 unknown pre-tokenizer type 'qwen4'); ENR real generation works but prefill/first-content ~31 s.
- DeepSeek legacy combined-layout artifact remains explicitly rejected by ENR (missing MLA_LEGACY_KV_B); Ollama serves it. No split-layout DeepSeek artifact exists locally.
- MIMO weights remain residency-limited by QuantStore Java heap (~9.5 GB live), so low -Xmx cannot load the model; heap does not grow across long prefill/concurrency after remediation.
- Strict ENR_NATIVE error for Ollama-only unloaded model reports requested backend ENR_NATIVE and generic enr_registered=true; no native load or Ollama call occurs (diagnostics nuance).
- 16K/32K MIMO contexts not executed in final service benchmark; 4K live and 8K direct verified. This remains NOT VERIFIED at 16K/32K.
- Fallback was verified through managed-mock automated tests, not by sabotaging the live service.
- Performance comparison does not meet Ollama parity targets: Llama decode ~73–82%, MIMO decode ~5 tok/s vs ~85 tok/s, MIMO prefills 16–29× slower TTFT, Llama TTFT up to 7.2× worse at 32K.

## 8. Exact Manual Verification Instructions

```bash
cd /home/petr/git/enr-221126
export JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64
export PATH=$JAVA_HOME/bin:$PATH
# 1. Build/install final source
mvn -q install -DskipTests -Dmaven.repo.local=/home/petr/.m2/repository
# 2. Full default tests
mvn test -Dmaven.repo.local=/home/petr/.m2/repository | tee /tmp/opencode/mvn_full_manual.log
# 3. Gated real-model tests (example MiMo)
mvn -q -pl enr-tests -am test -Dtest=MiMoMemoryAndConcurrencyTest \
  -Denr.mimo.path=/home/petr/.enr/models/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf \
  -Dmaven.repo.local=/home/petr/.m2/repository
# 4. Restart ENR service with final installed jars (exact classpath below), then:
curl -s http://127.0.0.1:28780/api/v1/health
curl -s -X POST http://127.0.0.1:28780/api/chat -H 'Content-Type: application/json' \
  -d '{"model":"llama3.2:3b","provider_mode":"OLLAMA","stream":false,"messages":[{"role":"user","content":"Say OK"}],"options":{"num_predict":4,"temperature":0}}'
# 5. Inspect final benchmark artifacts
python3 -m json.tool ENR_FINAL_BENCHMARK.json > /dev/null
head -5 ENR_FINAL_BENCHMARK.csv
```

Service restart command used (exact classpath):

```bash
setsid nohup /usr/lib/jvm/java-25-openjdk-amd64/bin/java --enable-native-access=ALL-UNNAMED \
 -cp enr-cli/target/classes:/home/petr/.m2/repository/ai/enr/enr-server/2.6.12-SNAPSHOT/enr-server-2.6.12-SNAPSHOT.jar:/home/petr/.m2/repository/ai/enr/enr-runtime/2.6.12-SNAPSHOT/enr-runtime-2.6.12-SNAPSHOT.jar:/home/petr/.m2/repository/ai/enr/enr-inference/2.6.12-SNAPSHOT/enr-inference-2.6.12-SNAPSHOT.jar:/home/petr/.m2/repository/ai/enr/enr-manager/2.6.12-SNAPSHOT/enr-manager-2.6.12-SNAPSHOT.jar:/home/petr/.m2/repository/ai/enr/enr-compute/2.6.12-SNAPSHOT/enr-compute-2.6.12-SNAPSHOT.jar:/home/petr/.m2/repository/ai/enr/enr-compute-cuda/2.6.12-SNAPSHOT/enr-compute-cuda-2.6.12-SNAPSHOT.jar:/home/petr/.m2/repository/ai/enr/enr-tokenizer/2.6.12-SNAPSHOT/enr-tokenizer-2.6.12-SNAPSHOT.jar:/home/petr/.m2/repository/ai/enr/enr-java-api/2.6.12-SNAPSHOT/enr-java-api-2.6.12-SNAPSHOT.jar:/home/petr/.m2/repository/ai/enr/enr-core/2.6.12-SNAPSHOT/enr-core-2.6.12-SNAPSHOT.jar:/home/petr/.m2/repository/ai/enr/enr-model-loader/2.6.12-SNAPSHOT/enr-model-loader-2.6.12-SNAPSHOT.jar:/home/petr/.m2/repository/ai/enr/enr-compute-cpu/2.6.12-SNAPSHOT/enr-compute-cpu-2.6.12-SNAPSHOT.jar \
 ai.enr.cli.EnrCli start -c enr.yaml --web
```

## 9. Deliverable Index

- `ENR_COMPLETE_REMEDIATION_REPORT.md` (this file)
- `ENR_DUALITY_VERIFICATION.md`
- `ENR_CUDA_PERFORMANCE_REPORT.md` (prior report preserved as `ENR_CUDA_PERFORMANCE_REPORT_PREVIOUS_2026-12-16.md`)
- `ENR_MEMORY_AND_CONCURRENCY_REPORT.md`
- `ENR_ARCHITECTURE_VERIFICATION.md`
- `ENR_FINAL_BENCHMARK.md`
- `ENR_FINAL_BENCHMARK.json`
- `ENR_FINAL_BENCHMARK.csv`
- `ENR_FINAL_QUALITY_REPORT.md`
- `ENR_FINAL_ACCEPTANCE_MATRIX.md`

## 10. Final Verdict (separate readiness statements)

- **Native runtime readiness:** PARTIALLY READY — correctness/numerical/memory/concurrency verified; performance not at parity; DeepSeek legacy native blocked.
- **Ollama proxy readiness:** READY / VERIFIED — three-way Llama benchmark, exact quality parity, 30-min stability, strict isolation and observability.
- **Fallback readiness:** READY — opt-in, bounded, observable, default disabled, no post-content streaming fallback; automated tests pass.
- **Performance readiness:** NOT READY for Ollama parity — Llama decode ~73–82%, MIMO decode ~5–6%, MIMO prefill/long-context substantially slower.
- **Architecture readiness:** READY for Llama, MIMO/Qwen35 and Qwen4 native; BLOCKED for DeepSeek legacy native (no split-layout artifact); Qwen4 Ollama unsupported.
- **Stability readiness:** READY — all supported engine/model 30-min loops 0 errors and 3/3 load/unload cycles returned GPU to baseline.

**Overall implementation status:** IMPLEMENTED and VERIFIED for the stated fixes, provider duality, tests, final benchmark execution and deliverables; **performance parity and DeepSeek native support remain unachieved and are explicitly disclosed**.

