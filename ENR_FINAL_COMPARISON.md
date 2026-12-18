# ENR Final Independent Comparison

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126` · **Mode:** verification (no production source changes)

## Regression matrix

| Test | Llama | MIMO/Qwen35 | Qwen4 | DeepSeek |
|---|---|---|---|---|
| Model loading | PASS | PASS | PASS | PASS |
| Adapter selection | PASS | PASS | PASS | PASS |
| CUDA execution | PASS | PASS | PASS | PARTIAL (invalid-context on generation) |
| CPU/CUDA correctness | PASS (5.44e-5) | PASS (2.19e-5 / 3.03e-5) | PARTIAL (no oracle) | FAIL (garbage vs Ollama) |
| Prefill | PASS* | PASS* | PARTIAL (slow) | FAIL |
| Decode | PASS* | PASS* | PARTIAL (slow) | FAIL |
| KV/state lifecycle | PASS | PASS | PASS | NOT TESTED |
| Streaming | PASS | PASS | NOT TESTED | FAIL |
| Cancellation | PASS | PASS | NOT TESTED | NOT TESTED |
| Concurrency | PARTIAL (serialized) | PARTIAL (serialized) | NOT TESTED | NOT TESTED |
| Quality | PASS (17/20 = Ollama) | PASS (19/20 = Ollama) | PARTIAL (concise OK) | FAIL (native broken) |
| Stability | PASS (30-min, 0 err) | PASS (30-min, 0 err) | NOT TESTED | NOT TESTED |
| Memory lifecycle | PASS (bounded plateau) | PARTIAL (~30.6 GB prefill peak) | NOT TESTED | NOT TESTED |
| Ollama comparison | 70.8–86.8% decode | 29.4–34.1% decode | N/A (unsupported) | N/A (native broken) |

\* Correctness/functional PASS; performance marked on the frozen clean reference.

## Mandatory answers

1. **Is ENR genuinely architecturally isolated?** Largely yes. A single adapter registry + capability/planner model selects one adapter per family deterministically; families are recognized by exactly one adapter; unknown families fail explicitly. One remaining family switch was already removed (`HybridTransformer.supports` delegates to the registry). Full-mutation A/B isolation experiments were not executed this session (GPU contention) — flagged NOT TESTED.
2. **Can individual adapters be developed without affecting other architectures?** Yes at the contract level (capability sets are independent; per-family chat templates are gated by distinct markers). Runtime A/B mutation proof is outstanding.
3. **Does ENR execute every claimed architecture natively?** Llama, MIMO/Qwen35, Qwen4: YES (native GPU, `ENR_NATIVE`, `fallbacks={}`). DeepSeek: loads natively but generation is **broken** (defect).
4. **Is GPU execution verified?** YES for Llama/MIMO/Qwen4 (kernel profile, `execution_path=cuda`, GPU util/VRAM). DeepSeek GPU path is exercised but fails.
5. **How close is ENR to Ollama in decode?** Llama 70.8–86.8%; MIMO 29.4–34.1% (frozen clean).
6. **How close is ENR to Ollama in prefill?** Llama prompt processing 8.9–32.3% (TTFT 1.48–7.22×); MIMO prefill TTFT 2.95–17.0×.
7. **Does concurrency scale?** No — serialized by a per-model lock; warm 0 failures, aggregate flat.
8. **Is memory consumption predictable?** Partially — stable plateau over 30 min, but MIMO prefill host-heap peak ~30.6 GB and host weight residency are real and un-reduced.
9. **Does output quality match Ollama?** Yes for Llama (17/20 = 17/20) and MIMO (19/20 = 19/20, 0 divergences); Qwen4 has no Ollama reference; DeepSeek native broken.
10. **Are all APIs compatible?** Yes (schema/status/backend proof/streaming/cancellation/errors; OpenAI/Ollama/native endpoints).
11. **Which limitations remain?** MIMO decode/prefill performance, serialized concurrency + cold-start CUDA 201/709, MIMO heap, Qwen4 slow prefill + no indexer >top-k, DeepSeek generation defect.
12. **Is ENR ready to replace Ollama for the tested workloads?** **No** — not for performance-sensitive workloads. Correctness/quality/stability are Ollama-comparable for Llama/MIMO, but decode/prefill throughput misses every target and DeepSeek native generation is broken.

## Acceptance criteria (individual)

| Target | Result |
|---|---|
| Llama decode ≥90% | FAIL (70.8–86.8%) |
| Llama warm TTFT ≤110% | FAIL (148–722%) |
| Llama prefill ≥90% | FAIL (8.9–32.3%) |
| Llama concurrency-4 ≥90% | FAIL (69.6%) |
| MIMO decode ≥50% (milestone) | FAIL (29.4–34.1%) |
| MIMO prefill ≥50% (milestone) | FAIL (TTFT 2.95–17.0×) |
| MIMO concurrency-4 ≥50% | FAIL (34.2%) |
| No numerical regression | PASS (Llama/MIMO bit-exact) |
| No hidden fallback | PASS (`ENR_NATIVE`, `fallback:false`) |
| No CUDA errors | FAIL (DeepSeek 201; cold-concurrency 201/709) |
| No unexplained memory growth | PARTIAL (bounded plateau; prefill peak un-reduced) |
| No cross-session corruption | PASS |
| No cross-adapter regression | PASS (unit) / NOT TESTED (A/B) |
| 30-min stability, 0 failures | PASS (frozen clean) |
| Quality no regression | PASS (Llama/MIMO) |

## Verdict

ENR is a correctness-capable native runtime for Llama and MIMO/Qwen35 (and partially Qwen4), but **not yet an Ollama-class replacement**: all performance acceptance criteria FAIL and DeepSeek native generation is broken.
