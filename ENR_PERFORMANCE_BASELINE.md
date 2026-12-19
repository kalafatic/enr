# ENR Performance Baseline

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126` · **Java 25** · GPU clean (0% util, 15 W at capture; unrelated Eclipse JVM `1823557` idle).

## Model identity (verified)

| Model | arch | quant | tensors | size (B) | SHA-256 | adapter / executor | executable |
|---|---|---|---|---|---|---|---|
| llama3.2:3b | llama | Q4_K_M | 255 | 2,019,377,376 | dde5aa3f…f7ccdff | llama-layout / STANDARD | true |
| MiMo-V2.6-Distill-Qwen-9B | qwen35 | Q8_0 | 427 | 9,527,497,632 | c97c89c4…153c787b | qwen35 / HYBRID | true |
| qwen4 | qwen4exp | Q4_K_M | 912 | 36,078,191,648 | daea797e…546af1f5 | qwen4exp / QWEN4 | true |
| deepseek-coder-v2:16b-lite | deepseek2 | Q4_K_M | 377 | 10,364,416,480 | 50ec7803…59db6c0 | deepseek2 / DEEPSEEK | true (generation FAIL — see correction report) |

## MIMO/Qwen35 decode — clean baseline (this run)

`MimoDecodeProfileTest`, 64 steps, real Q8_0 model:

- **22.37 tok/s** (2861.6 ms / 64 = 44.7 ms/step).
- Kernel 1553.8 ms (54.3%, 24.3 ms/step); host launch 131.2 ms (4.6%, 2.05 ms/step); other 1176.7 ms (41.1%, 18.4 ms/step); 28,800 kernel launches (450/step).
- Top kernel: `gemv_q8_0_warp` 15,936 calls / 1338.7 ms (86% of kernel, ~88.4 µs/call, ~20.9 ms/step). Then `delta_rule_batch` 80.9 ms, `rmsnorm` 47.2 ms, `hybrid_attention` 33.5 ms, `conv1d_batch_causal_silu` 16.3 ms, `rmsnorm_gated_silu` 15.0 ms, `silu_mul` 7.7 ms.

## Frozen clean reference (2026-12-17, same code)

- Llama decode 70.8–86.8% of Ollama; MIMO decode 29.4–34.1% of Ollama; Llama TTFT 1.48–7.22×; MIMO prefill TTFT 2.95–17.0×. Full tables in `ENR_OLLAMA_MIMO_BENCHMARK.json`/`.md`.

## Bottleneck summary (ranked)

1. `gemv_q8_0_warp` Q8 GEMV (86% of kernel; ~380 GB/s effective vs D2D ceiling 722 GB/s and Ollama ≈660 GB/s).
2. Host-side "other" (41% of step: per-op H2D/D2D + allocation + Java layout).
3. Serialized per-model forward lock (no concurrency scaling).
4. MIMO prefill host-heap peak (~30.6 GB).

## Status

Baseline reproduced on the current build and a clean GPU: **VERIFIED**. Full suite 469 tests / 0 failures.
