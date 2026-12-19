# Evidence Bundle — ENR vs llama.cpp vs Ollama Three-Way Audit (2026-12-19)

This directory is a repository copy of the raw JSON/CSV/log/script evidence gathered for the
five dated reports in the repository root:

- `ENR_LLAMA_CPP_OLLAMA_SOURCE_AUDIT_REPORT.md`
- `ENR_LLAMA_CPP_OLLAMA_CORRECTNESS_REPORT.md`
- `ENR_LLAMA_CPP_OLLAMA_PERFORMANCE_REPORT.md`
- `ENR_LLAMA_CPP_OLLAMA_DEFECT_REGISTER.md`
- `ENR_LLAMA_CPP_OLLAMA_FINAL_COMPARISON.md`

## Layout

- `raw/` — machine-readable JSON/JSONL/CSV results including `environment.json`, `model_probe.json`,
  `ollama_show_llama32.json`, `prefill_decode_raw.json`, `llama_bench_engine.json`,
  `enr_engine_bench.json`, `concurrency_raw.json`, `lifecycle_memory_raw.json`,
  `correctness_20prompts_raw.json`, `chat_quality_8categories.json`, `tokenization_compare.json`,
  `logits_compare.json`, `logits_prefix_curve.json`, `api_semantics_prefix_raw.json`,
  `api_semantics_raw.json`, `enr_profile.json`, `arch_introspect.json`, `enr_shared_session.json`,
  `sustained_30min_raw.json` + `sustained_30min_requests.csv`, `sustained_5min_raw.json` +
  `sustained_5min_requests.csv`, `summary.json`, `prompts.json`, `tokenization_corpus.json`.
- `logs/` — command/log outputs, including Maven full reactor (`mvn_after_stop_fix.log`), gated
  real-model CUDA suite (`gated_after_stop_fix.log`), stop post-fix semantics (`api_semantics_postfix.log`),
  sustained 30-minute log (`sustained_30min.log`), and server logs.
- `scripts/` — reproducible Python/Java/C++ benchmark and diagnostic helpers.
- `telemetry/` — nvidia-smi telemetry CSVs for prefill/decode, concurrency and sustained runs.
- `enr/enr.yaml` — isolated ENR server configuration (`ENR_NATIVE`, `allow_cuda_fallback: false`,
  `allow_provider_fallback: false`, port 28793).

## Excluded from repository copy

Large raw binary logits (`*.bin`, ~501 KiB each) and compiled binaries/classes remain in
`/tmp/opencode/threeway_2026-12-19/raw/` and `/tmp/opencode/threeway_2026-12-19/scripts/`; their
summary metrics and SHA-verified comparisons are in `raw/logits_compare.json` and
`raw/logits_prefix_curve.json`. Tokenization input blobs remain in `/tmp/opencode/threeway_2026-12-19/raw/`;
the full corpus JSON is copied here.

## Reproducibility notes

Benchmark scripts reference absolute paths under `/tmp/opencode/threeway_2026-12-19/` and the local
model `/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf`. Isolated ports:
ENR 28793, llama-server 28794, Ollama production 11434. Model SHA-256:
`dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`.

No Git mutations were performed during the audit; the evidence bundle is untracked working-tree data.
