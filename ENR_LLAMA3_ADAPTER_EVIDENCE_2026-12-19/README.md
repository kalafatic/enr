# Evidence Bundle — ENR Llama 3.2 Adapter Completion (2026-12-19)

This directory is the repository copy of the raw JSON/CSV/log/script evidence for
`ENR_LLAMA3_ADAPTER_FINAL_REPORT.md`. The full workspace including binary logit blobs
(`*.bin`) and the tokenization input blob (`*.b64`) remains at
`/tmp/opencode/llama_adapter_2026-12-19_v2/`. The prior audit evidence bundle
`ENR_LLAMA_CPP_OLLAMA_EVIDENCE_2026-12-19/` and `/tmp/opencode/threeway_2026-12-19/`
were preserved unchanged.

## Layout

- `raw/` — machine-readable results:
  - `prefill_decode_raw.json`, `concurrency_raw.json`, `correctness_20prompts_raw.json`,
    `chat_quality_8categories.json`, `tokenization_compare.json`, `logits_compare.json`,
    `api_semantics_raw.json`, `lifecycle_memory_raw.json`, `sustained_raw.json`,
    `sustained_requests.csv`
  - Engine/direct profiling: `enr_engine_bench_initial.json` (baseline),
    `enr_engine_bench_final.json` (final code), `llama_bench_engine.json` (llama.cpp reference),
    `prefill_final_profile.json`, `dec_finalprof.json`, `chunk_final_4096/8192/16384.json`
  - Inputs: `prompts.json`, `tokenization_corpus.json`, `enr_tokenize.jsonl`
  - `prompts.json` and `tokenization_corpus.json` are copied; binary logits and the
    base64 tokenization input remain in the `/tmp` workspace.
- `logs/` — per-stage logs, server logs, and Maven logs (`mvn_final.log` full reactor,
  `gated_final.log` real-model gated CUDA suite), plus `summary_final.txt`.
- `scripts/` — reproducible Python and Java benchmark/profile helpers (path-adjusted to the
  `/tmp/opencode/llama_adapter_2026-12-19_v2` workspace and `/tmp/opencode/enr_remediation/server_cp.txt`).
- `telemetry/` — nvidia-smi telemetry CSVs for prefill/decode, concurrency and sustained runs.
- `enr/enr.yaml` — isolated ENR server configuration (`ENR_NATIVE`, `allow_cuda_fallback: false`,
  `allow_provider_fallback: false`, port 28793).

## Provenance and methodology notes

- Model: `/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf`
  SHA-256 `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`.
- Sources were last modified at 14:37 on 2026-12-19 (decode attention load-path and
  conditional prefill scratch); `mvn_final.log` was produced at 14:38 and `gated_final.log`
  at 14:40. The final three-way verification chain (`logs/run_verify3.log`) ran after this
  build from 14:41 to 15:22, followed by fresh `api_semantics`, explicit-F16 `logits_compare`,
  final profiles and `EnrEngineBench` at 15:23–15:25. No source changes occurred after 14:37.
- `logits_compare.py` was updated after the first chain run to pass an explicit
  `-Denr.kv.precision=F16` argument and record the actual ENR KV precision in its metadata;
  the final `raw/logits_compare.json` was regenerated at 15:24 with `enr_kv=F16`. In this
  llama.cpp build the F32 and F16 KV runs produced byte-identical logit binaries, so the
  comparisons are reported once (against `f16` and identical `f32`).
- `bench_lifecycle_memory.py` was patched before the lifecycle phase so the Ollama branch
  sets `load_status` from the HTTP status and explicitly unloads before timing; the final
  `raw/lifecycle_memory_raw.json` therefore reports 100/100 successful Ollama cycles. The
  prior preserved baseline script had omitted `load_status` for Ollama (its old summary
  reported `successful: 0`); baseline load/unload medians cited in the report come from the
  prior audit report/raw records.
- ENR API decode rates are engine `gen-1` tokens/s from the server response. Engine-direct
  ENR decode includes per-token argmax in the timed loop; llama-bench and Ollama engine rates
  are measured by their own harnesses (see prior audit evidence for llama-bench provenance).
- Only Llama 3.2 3B was executed with real weights. Qwen2/Qwen3 reuse is contract/unit
  verified; Qwen4/MiMo/DeepSeek were not real-model verified in this task.
