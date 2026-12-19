import json, os, statistics, datetime, re, hashlib

W = '/tmp/opencode/enr_upstream_analysys_2026-12-19'  # unused
W = '/tmp/opencode/enr_upstream_analysis_2026-12-19'
R = f'{W}/raw'
REPO = '/home/petr/git/enr-221126'
EV = 'ENR_UPSTREAM_FORENSIC_EVIDENCE_2026-12-19'
m = json.load(open(f'{R}/final_metrics.json'))
lifecycle = json.load(open(f'{R}/lifecycle100.json')) if os.path.exists(f'{R}/lifecycle100.json') else None
provenance = open(f'{R}/upstream_provenance_refs.txt').read().strip()

# Collect test outcomes from logs
mvn_log = open(f'{W}/logs/mvn_final.log', errors='replace').read()
gated_log = open(f'{W}/logs/gated_final.log', errors='replace').read()
gated_log_plain = re.sub(r'\x1b\[[0-9;]*m', '', gated_log)
gated_tests = []
for line in gated_log_plain.splitlines():
    mm = re.search(r'Tests run: (\d+), Failures: (\d+), Errors: (\d+), Skipped: (\d+).* -- in ([\w.]+)', line)
    if mm:
        gated_tests.append({'class': mm.group(5), 'tests': int(mm.group(1)), 'failures': int(mm.group(2)), 'errors': int(mm.group(3)), 'skipped': int(mm.group(4))})
gated_total_tests = sum(x['tests'] for x in gated_tests)
gated_total_fail = sum(x['failures'] for x in gated_tests)
gated_total_err = sum(x['errors'] for x in gated_tests)
# module summary totals from full maven log
mvn_plain = re.sub(r'\x1b\[[0-9;]*m', '', mvn_log)
mvn_total = {'tests': 0, 'failures': 0, 'errors': 0, 'skipped': 0}
for line in mvn_plain.splitlines():
    if 'Tests run:' in line and ' -- in ' not in line:
        mm = re.search(r'Tests run: (\d+), Failures: (\d+), Errors: (\d+), Skipped: (\d+)', line)
        if mm:
            mvn_total['tests'] += int(mm.group(1)); mvn_total['failures'] += int(mm.group(2)); mvn_total['errors'] += int(mm.group(3)); mvn_total['skipped'] += int(mm.group(4))

# Extract a few key gated output lines
key_lines = {}
for pat, key in [
    (r'long-context split parity:.*', 'long_context_split_parity'),
    (r'concurrent ok=.*', 'concurrent_ok'),
    (r'post-unload generation.*', 'post_unload_generation'),
    (r'reload inference.*', 'reload_inference'),
    (r'split decode parity:.*', 'split_decode_parity'),
    (r'quality regression answer:.*', 'quality_regression_answer'),
    (r'prefill tokens=.*', 'prefill_lifecycle'),
    (r'vram_after_unload=.*', 'vram_after_unload'),
    (r'MMVQ-only case=0.*', 'mmvq_only_case0'),
    (r'MMVQ-only case=1.*', 'mmvq_only_case1'),
    (r'MMVQ-only case=2.*', 'mmvq_only_case2'),
    (r'graphs\+MMVQ case=0.*', 'graph_mmvq_case0'),
]:
    mm = re.search(pat, gated_log_plain)
    key_lines[key] = mm.group(0).strip() if mm else None
key_lines['gated_classes'] = len(gated_tests)
key_lines['gated_tests'] = gated_total_tests
key_lines['gated_failures'] = gated_total_fail
key_lines['gated_errors'] = gated_total_err
key_lines['gated_per_class'] = gated_tests
key_lines['mvn_total'] = mvn_total

# Lifecycle summary
if lifecycle:
    cyc = lifecycle.get('cycles_raw', [])
    lc = {
        'cycles': lifecycle['cycles'], 'ok': lifecycle['ok'], 'failures': lifecycle['failures'],
        'baseline_vram_mib': lifecycle['baseline_vram_mib'], 'final_vram_mib': lifecycle['final_vram_mib'],
        'vram_min_after_unload_mib': lifecycle['vram_min_after_unload'],
        'vram_max_after_unload_mib': lifecycle['vram_max_after_unload'],
        'vram_drift_mib': lifecycle['vram_drift_mib'],
        'load_ms_median': lifecycle['load_ms_median'], 'infer_ms_median': lifecycle['infer_ms_median'],
        'unload_ms_median': lifecycle['unload_ms_median'],
        'graphs_after_infer_values': sorted(set(c.get('graphs_after_infer') for c in cyc if isinstance(c,dict) and 'graphs_after_infer' in c)),
        'tokens_unique': sorted(set(lifecycle['tokens'])),
        'failure_list': lifecycle['failure_list'],
    }
else:
    lc = {'status': 'missing'}

# Short api compact rows
short_decode_rows = []
for t, row in m['short_api']['decode'].items():
    short_decode_rows.append({
        'target_tokens': int(t),
        'baseline_enr': row['baseline_enr'], 'run1_enr': row['run1_enr'], 'run2_enr': row['run2_enr'],
        'run1_change_pct': row['run1_change_pct'], 'run2_change_pct': row['run2_change_pct'],
        'baseline_ollama': row['baseline_ollama'], 'run1_ollama': row['run1_ollama'], 'run2_ollama': row['run2_ollama'],
        'run1_ratio': row['run1_ratio'], 'run2_ratio': row['run2_ratio'],
    })
short_prefill_rows = []
for t, row in m['short_api']['prefill'].items():
    short_prefill_rows.append({
        'target_tokens': int(t),
        'baseline_enr': row['baseline_enr'], 'run1_enr': row['run1_enr'], 'run2_enr': row['run2_enr'],
        'run1_change_pct': row['run1_change_pct'], 'run2_change_pct': row['run2_change_pct'],
        'baseline_ollama': row['baseline_ollama'], 'run1_ollama': row['run1_ollama'], 'run2_ollama': row['run2_ollama'],
        'run1_ratio': row['run1_ratio'], 'run2_ratio': row['run2_ratio'],
    })

# Long context internal rows
def by_ctx(rows):
    return {str(r['context']): r for r in rows}
lc_base = by_ctx(m['long_context']['baseline_production'])
lc_final = by_ctx(m['long_context']['final_production_forward'])
lc_greedy = by_ctx(m['long_context']['final_greedy'])
lc_rows = []
for ctx in ['4096','8192','16384','32768']:
    b = lc_base[ctx]; f = lc_final[ctx]; g = lc_greedy[ctx]
    lc_rows.append({
        'context': int(ctx),
        'baseline_forward_tps': round(b['decode_tps_aggregate'],2),
        'baseline_forward_token_ms_median': round(b['token_ms_median'],4),
        'final_forward_tps': round(f['decode_tps_aggregate'],2),
        'final_forward_token_ms_median': round(f['token_ms_median'],4),
        'final_greedy_tps': round(g['decode_tps_aggregate'],2),
        'final_greedy_token_ms_median': round(g['token_ms_median'],4),
        'final_greedy_token_ms_p05': round(g['token_ms_p05'],4),
        'final_greedy_token_ms_p95': round(g['token_ms_p95'],4),
        'final_greedy_alloc_bytes': round(g['alloc_bytes_median']),
        'vram_before_mib': g['vram_before_mib'], 'vram_after_mib': g['vram_after_mib'],
        'speedup_greedy_vs_baseline': round(g['decode_tps_aggregate']/b['decode_tps_aggregate'],3),
    })

# Long context API rows
api_lc = m['long_context']['api']
api_lc_summary = api_lc['summary']
api_lc_rows = []
for ctx in ['4096','8192','16384','32768']:
    e = api_lc_summary[ctx]['enr']; o = api_lc_summary[ctx]['ollama']
    api_lc_rows.append({
        'context_target': int(ctx),
        'enr_prompt_tokens': e['prompt_tokens'],
        'ollama_prompt_tokens': o['prompt_tokens'],
        'enr_decode_tps_median': e['decode_tps']['median'],
        'ollama_decode_tps_median': o['decode_tps']['median'],
        'ratio': round(e['decode_tps']['median']/o['decode_tps']['median'],4),
        'enr_ttft_ms_median': e['ttft_ms']['median'],
        'ollama_ttft_ms_median': o['ttft_ms']['median'],
        'enr_wall_ms_median': e['wall_ms']['median'],
        'ollama_wall_ms_median': o['wall_ms']['median'],
        'enr_prefill_ms_median': e['prefill_ms']['median'],
        'ollama_prefill_ms_median': o['prefill_ms']['median'],
        'enr_frontend_prompt_eval_cached': e.get('prompt_cached'),
        'ollama_prompt_eval_cached': o.get('prompt_cached'),
        'enr_gpu_mem_max_mib': max((r.get('gpu_sample') or {}).get('memory_used_mib',{}).get('max',0) for r in api_lc['results'] if str(r.get('target_context'))==ctx and r.get('engine')=='enr'),
        'ollama_gpu_mem_max_mib': max((r.get('gpu_sample') or {}).get('memory_used_mib',{}).get('max',0) for r in api_lc['results'] if str(r.get('target_context'))==ctx and r.get('engine')=='ollama'),
    })

# Concurrency rows
conc_rows = []
for lvl in ['1','2','4','8']:
    e = m['concurrency'][lvl]['enr']; o = m['concurrency'][lvl]['ollama']
    conc_rows.append({
        'simultaneous_requests': int(lvl),
        'enr_aggregate_tps_median': e['aggregate_tps']['median'],
        'ollama_aggregate_tps_median': o['aggregate_tps']['median'],
        'enr_engine_reported_per_req_tps_median': e['engine_reported_decode_tps']['median'],
        'enr_wall_derived_per_req_tps_median': e['wall_derived_request_tps']['median'],
        'ollama_engine_reported_per_req_tps_median': o['engine_reported_decode_tps']['median'],
        'ollama_wall_derived_per_req_tps_median': o['wall_derived_request_tps']['median'],
        'enr_ttft_ms_median': e['per_request_ttft_ms']['median'],
        'enr_ttft_ms_p95': e['per_request_ttft_ms']['p95'],
        'ollama_ttft_ms_median': o['per_request_ttft_ms']['median'],
        'ollama_ttft_ms_p95': o['per_request_ttft_ms']['p95'],
        'enr_wall_ms_median': e['per_request_wall_ms']['median'],
        'enr_wall_ms_p95': e['per_request_wall_ms']['p95'],
        'ollama_wall_ms_median': o['per_request_wall_ms']['median'],
        'ollama_wall_ms_p95': o['per_request_wall_ms']['p95'],
        'enr_errors': e['errors'], 'ollama_errors': o['errors'],
        'enr_gpu_util_median_pct': e.get('gpu_utilization_pct',{}).get('median') if e.get('gpu_utilization_pct') else None,
        'ollama_gpu_util_median_pct': o.get('gpu_utilization_pct',{}).get('median') if o.get('gpu_utilization_pct') else None,
        'enr_gpu_mem_median_mib': e.get('gpu_memory_used_mib',{}).get('median') if e.get('gpu_memory_used_mib') else None,
        'ollama_gpu_mem_median_mib': o.get('gpu_memory_used_mib',{}).get('median') if o.get('gpu_memory_used_mib') else None,
        'enr_generated_tokens_median': e['generated_tokens']['median'],
        'ollama_generated_tokens_median': o['generated_tokens']['median'],
    })

# Internal short compare
is_base = m['internal_short']['baseline_forward']
is_final = m['internal_short']['final_forward_and_greedy']
is_argmax = m['internal_short']['argmax_ab_initial']
fusion = m['internal_short']['fusion_ab_rejected']

report = {
    'report_schema': 'enr.llama_cpp.upstream_optimization.v1',
    'title': 'ENR llama.cpp Upstream Reuse Optimization Results',
    'generated_at': datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
    'status_overall': 'IMPLEMENTED_AND_VERIFIED',
    'verdict': 'PASS',
    'environment': {
        'gpu': 'NVIDIA GeForce RTX 5070 Ti, driver 595.112.07, 16303 MiB, compute capability 12.0 (sm_120), 70 SMs',
        'java': 'openjdk version "25.0.5.1" 2026-11-17',
        'llama_cpp_head': 'eb25b7263e1604b4382295563f5a924002d6f87c',
        'enr_head': 'c7904bc0e4c18c5a515b6eef7a373021c34173c4',
        'ollama_version': '0.40.16',
        'ollama_runner': 'llama-server 0.9.0-dev build 1 commit 6c01da627',
        'model_path': '/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf',
        'model_sha256': 'dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff',
        'model_bytes': 2019377376,
        'ollama_command': '/usr/local/lib/ollama/llama-server --model <blob> --port <port> --host 127.0.0.1 --no-webui --offline -c 40960 -np 1 --log-verbosity 4 --no-log-prefix --no-log-timestamps --no-jinja --chat-template chatml --flash-attn auto -b 2048 -ub 2048 --context-shift --keep 4',
    },
    'sections': {
        'A_upstream_provenance': {
            'llama_cpp_repository': '/home/petr/git/llama.cpp',
            'llama_cpp_head': 'eb25b7263e1604b4382295563f5a924002d6f87c',
            'llama_cpp_worktree_clean': True,
            'ollama_runner_version': '0.9.0-dev (build 1, commit 6c01da627)',
            'ollama_binary_sha256': {
                'llama-server': '234b05b2138264f8fb263c3205e85f4c290e8afe5067e280a4f6f90cdac5696b',
                'libllama.so.0.9.0': '0d380c14df1d5ba0ed3f2c1fed0d6cba8fd2af863e183540e56239fd2bce74c7',
                'libllama-common.so.0.9.0': '9db088432d489b295d8c3f1d5dc7ad5267b38a2f85d884b9a8ae9a675d0905f2',
                'libllama-server-impl.so': '780b5d1604fabcbe7829d17ef20a5b8f46d6b234c5df82c0df1345c87f1f5b64',
                'cuda_v13/libggml-cuda.so': '647e33e0b7f3bb08495b6cf868591692dcd9f0b4faf973d166d3ed8c6d0b391f',
            },
            'ollama_actual_execution_path': {
                'start_command': '/usr/local/lib/ollama/llama-server --model <blob> --port <port> --host 127.0.0.1 --no-webui --offline -c 40960 -np 1 --log-verbosity 4 --no-log-prefix --no-log-timestamps --no-jinja --chat-template chatml --flash-attn auto -b 2048 -ub 2048 --context-shift --keep 4',
                'n_slots': 1, 'n_ctx_slot': 40960,
                'sampler_chain_log': 'logits -> ?penalties -> ?dry -> ?top-n-sigma -> ?top-k -> ?typical -> ?top-p -> ?min-p -> ?xtc -> temp-ext -> greedy',
                'backend_sampling': 'disabled by default; no --backend_sampling flag in runner command; binary contains experimental backend sampling option/symbols',
                'graph_logs': 'graphs reused = 9716; graph reallocs = 0/0',
            },
            'provenance_evidence': f'{EV}/raw/upstream_provenance_refs.txt',
            'provenance_extract': provenance,
        },
        'B_existing_enr_implementation': {
            'execution_path': [
                'GenerationEngine.generateLocked -> Transformer/GpuTransformer.forward(ids, KVCache) -> GpuTransformer.prefill or decodeOne -> CUDA kernels -> final logits in session scratch -> downloadFloats -> Java Sampler.sample -> emit token',
                'GpuTransformer shares fused weights/scratch per FusedSession and serializes per-model GPU work with gpuLock; CUDA graph path captures dynamic-parameter decode kernels keyed by split count.',
                'Before this task decode always downloaded full float[128256] logits per token and sampled on CPU; decode split-KV used fixed 8 splits, 16 warps/block, software f16_to_f32 conversion in attention inner loop.',
            ],
            'files': [
                'enr-runtime/src/main/java/ai/enr/runtime/GpuTransformer.java',
                'enr-inference/src/main/java/ai/enr/inference/GenerationEngine.java',
                'enr-inference/src/main/java/ai/enr/inference/Transformer.java',
                'enr-inference/src/main/java/ai/enr/inference/sample/Sampler.java',
                'enr-inference/src/main/java/ai/enr/inference/sample/SamplingConfig.java',
                'enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java',
                'enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaDriver.java',
                'enr-compute-cuda/src/main/cuda/prefill_kernels.cu',
                'enr-compute-cuda/src/main/resources/ai/enr/compute/cuda/enr_prefill_kernels.ptx',
            ],
            'existing_mechanisms_preserved': ['Stream-K INT8 tensor-core MMQ prefill + tiled fallback', 'decode MMVQ Q8_1 activation + Q4_K/Q6_K dp4a + fused gate/up+SiLU + residual add', 'per-session CUDA graph capture/replay + fixed [token,pos] device block + dynamic kernels', 'F16 KV cache fast path', 'host Sampler semantics for penalties/temperature/top-K/top-P'],
        },
        'C_concrete_differences': [
            {'area': 'Sampling/logits transfer', 'upstream': 'CUDA argmax kernel + backend sampling graph integration can return only sampled token/compact rows; common/llama server default/Ollama actual path disables backend sampling and copies full logits', 'enr_before': 'full float[vocab] D2H per token + host Java argmax/sampling', 'enr_after': 'greedy no-penalty path runs ported GPU argmax inside decode graph and copies 4-byte token; non-greedy/penalty paths unchanged full-logits host sampler'},
            {'area': 'Graph replay parameter update', 'upstream': 'set_inputs copies token/pos into stable graph input tensors before async graph launch; buffer set is synchronous on per-thread stream or async on context stream', 'enr_before': 'single pinned host params buffer + unconditional pre-replay cuStreamSynchronize', 'enr_after': '4-slot pinned host ring + per-slot CUDA completion events; only synchronizes stream if slot event not ready'},
            {'area': 'Long-context decode attention', 'upstream': 'flash_attn_ext_vec with occupancy/wave-based parallel KV blocks and hardware F16 half/half2 ops selected for sm_120 decode', 'enr_before': 'fixed 8 split-KV blocks under-filled 70-SM grid; software branchy f16_to_f32 per F16 K/V value', 'enr_after': 'SM/wave-informed split target (16 splits ≤8K, 35 splits ≥16K on 70 SM) and hardware cvt.f32.f16 inner-loop conversion'},
            {'area': 'Quantization launches', 'upstream': 'one quantize_row_q8_1_cuda per MMVQ MUL_MAT node; fusion shares one call for paired gate/up only; no cross-tensor activation Q8_1 reuse', 'enr_before': '85 quantize launches/token for distinct attention/shared gateup/down/logits activations (plus fused gate/up sharing)', 'enr_after': 'same 85 launches; tested producer RMSNorm+quantize fusion reduced calls to 255/token but regressed real decode ~4%, reverted'},
            {'area': 'Concurrency', 'upstream': 'llama.cpp context batch/ubatch scheduling and Ollama server slot scheduling; actual Ollama runner uses -np 1 (one slot)', 'enr_before': 'per-model gpuLock serializes decode and prefill; one token per decode forward', 'enr_after': 'unchanged; measured flat aggregate throughput and growing per-request latency; removing lock unsafe and insufficient without shared batch-decode scheduler'},
        ],
        'D_reused_code': [
            {'component': 'CUDA greedy argmax kernel', 'upstream': 'ggml/src/ggml-cuda/argmax.cu:8 argmax_f32 / :69 ggml_cuda_argmax; src/llama-sampler.cpp:1076 greedy backend_apply', 'enr': 'prefill_kernels.cu argmax_f32 + CudaBackend fnArgmax/downloadInt + GpuTransformer.greedyToken/lastLogits + GenerationEngine greedy fast path + Transformer API hooks', 'modifications': 'deterministic lower-token-id tie-break matching ENR Sampler; one-row last-token logits output; integrated into decode CUDA graph as an extra kernel only for greedy mode; 4-byte token readback instead of full logits', 'verification': 'ArgmaxKernelTest; DecodeGreedyArgmaxTest; GenerationGreedyFastPathTest; GreedyArgmaxVerify bit-identical tokens/logits; internal 3.374→3.187 ms/token and alloc 513792→496 B/token'},
            {'component': 'Graph params event ring', 'upstream': 'src/llama-graph.cpp set_inputs + ggml-cuda buffer/async tensor copy stream ordering', 'enr': 'CudaDriver cuEventQuery binding + CudaBackend 4-slot pinned param ring/per-slot events + launchDecodeGraph', 'modifications': 'event-based stale host slot protection; device params ordering on graph stream; no blocking pre-replay sync in steady state', 'verification': 'graph parity/lifecycle tests; measured neutral/slightly noisy (~-0.2%); safety requires event completion before slot reuse'},
            {'component': 'Long-context attention tuning', 'upstream': 'fattn.cu:358 selection; fattn-common.cuh:973 launch_fattn occupancy/wave parallel_blocks; fattn-vec.cuh hardware half/half2 ops', 'enr': 'GpuTransformer.decodeSplitCount property max/target/longblocks with cuda.smCount(); prefill_kernels.cu f16_to_f32_hw cvt.f32.f16 in attention decode/split loads', 'modifications': 'ENR keeps its shared GQA split-KV kernels; adapts upstream occupancy/wave idea and hardware conversion; no full flash-attn vec kernel port', 'verification': 'LongContextSplitParityTest maxAbs0.110761/relRms0.008659 tokens equal at 16K; GqaDecodeSplitAttentionTest tokens100; long-context internal 32K 63.0→123.3 tok/s (1.96×), 16K 104.9→173.8 (1.66×)'},
            {'component': 'Previously ported MMVQ/Q8_1/Stream-K', 'upstream': 'quantize.cu, vecdotq.cuh, mmvq.cu, ggml-cuda fusion sites, mmq*, CUDA graph lifecycle', 'enr': 'preserved existing ported code in prefill_kernels.cu/CudaBackend/GpuTransformer', 'modifications': 'none in this task beyond adding argmax kernel and split/heuristic changes; all prior provenance retained', 'verification': 'full reactor + gated suite; short API decode 254.44→305.7 tok/s vs baseline; prefill unchanged run2 (+0.77/+0.63/-0.03/-0.21/-0.26/-0.34%)'},
        ],
        'E_rejected_approaches': [
            {'approach': 'Fusing decode RMSNorm with Q8_1 activation quantization (FFN + final norm; 29 fewer launches)', 'evidence': 'kernel profile showed calls 284→255 and apparent kernel-event time reduction, but controlled production A/B (greedy fast path 64 tokens) regressed: fuse=false 3.2502/3.2463 ms vs fuse=true 3.3832/3.3827 ms; reverted', 'reason': 'single-block RMSNorm must loop over all 12-21 quantization blocks serially, losing the parallel 12-block quantize kernel; fewer launches did not mean faster real path', 'raw_files': ['raw/greedy_ab_r1_false.json','raw/greedy_ab_r1_true.json','raw/greedy_ab_r2_false.json','raw/greedy_ab_r2_true.json','raw/after_fusion_profile.json']},
            {'approach': 'QKV MMVQ with separate q/k/v MMVQ + rope (prior preserved evidence)', 'evidence': 'cold per-op benchmark qkv_fp_ms=0.5259 vs qkv_mmvq_ms=1.0308 ms/token', 'reason': 'separate quantize+3 matvec+rope is ~2× slower than fused FP32 qkv_rope_fused; kept fused path', 'raw_files': ['/tmp/opencode/enr_decode_opt_2026-12-19/raw/opbench_mmvq.json']},
            {'approach': 'Removing gpuLock or adding a new continuous-batching scheduler', 'evidence': 'concurrency 1/2/4/8 API: ENR aggregate 273/280/281/282 tok/s flat, per-request wall P95 239/462/913/1819 ms, errors 0; GPU util rises 13.5→82.5%; Ollama -np1 aggregate ~227-235 flat', 'reason': 'shared CUDA context/graph stream/model scratch require exclusive ownership; removing lock does not create batch decode and risks races; continuous batching would require a shared batch-decode executor/scheduler beyond smallest safe change/architecture preservation', 'raw_files': ['raw/api_concurrency_raw.json']},
            {'approach': 'Full GPU backend top-k/top-p/dist sampler port', 'evidence': 'installed Ollama runner command has no --backend_sampling; sampler chain shows CPU path and default backend_sampling disabled; ENR RNG/sampler semantics differ', 'reason': 'would change sampling semantics/RNG and require unsupported-op/grammar/penalty handling; only exact greedy no-penalty argmax was safe to transfer', 'raw_files': ['raw/ollama_runner_final.log','raw/ollama_backend_sampling_strings.txt']},
        ],
        'F_performance': {
            'short_decode_api': {
                'method': 'same preserved baseline methodology: isolated ENR 28793 vs Ollama 11434, 5 complete reps per target, alternating order, temp0/top_p1/top_k0/repeat1/seed42; baseline raw preserved; final run1/run2 118 records each, 0 errors',
                'decode_medians_tps': short_decode_rows,
                'decode_average': m['short_api']['decode_average'],
                'prefill_medians_tps': short_prefill_rows,
                'prefill_average': m['short_api']['prefill_average'],
                'notes': 'run1 prefill 128/512 dip matched Ollama environment dip; run2 shows no prefill regression (all within -0.34%..+0.77%); decode run1/run2 avg +20.1%/+20.1% over preserved baseline and +16.0%/+15.5% over Ollama average.',
            },
            'short_decode_internal': {
                'baseline_forward': is_base,
                'final_forward_and_greedy': is_final,
                'argmax_ab_initial': is_argmax,
                'final_short_profile': json.loads(open(f'{R}/final_short_profile.json').read().strip().splitlines()[-1]),
                'final_vs_baseline': {
                    'baseline_tps': is_base['decode_tps'], 'final_greedy_tps': is_final['greedy_fast']['decode_tps'],
                    'baseline_ms': is_base['wall_ms_per_token_median'], 'final_greedy_ms': is_final['greedy_fast']['wall_ms_median'],
                    'latency_reduction_pct': round((1-is_final['greedy_fast']['wall_ms_median']/is_base['wall_ms_per_token_median'])*100,2),
                    'alloc_before_bytes': is_base['java_alloc_bytes_per_token_median'], 'alloc_after_bytes': is_final['greedy_fast']['alloc_bytes_median'],
                },
            },
            'long_context_internal': {
                'method': 'LongContextBench/LongContextGreedyBench: exact prompt token arrays 4096/8192/16384/32768 populate KV then 32 decode tokens; P05/P95 from per-token wall times; profile mode uses CUDA event kernel profiler (graphs disabled under profiler; reported separately)',
                'rows': lc_rows,
                'profile_breakdown_ms_per_token': m['long_context']['profiles'],
                'split_heuristic_ab': {
                    s: {str(r['context']): round(r['token_ms_median'],4) for r in rows} for s, rows in m['long_context']['split_ab'].items()
                },
                'notes': 'baseline 32K attention profile 12.496 ms/token; final 4.783 ms/token; hardware cvt.f32.f16 + split35/16 remove most long-context gap. Production greedy includes 4-byte token D2H + argmax graph node.',
            },
            'long_context_api': {
                'method': 'isolated engine runs at each long context with other engine unloaded; same raw prompt text and target 4096/8192/16384/32768 tokens both engines; max_tokens=32; 2 reps alternating order; actual prompt tokens recorded; Ollama prompt_eval_cached_count 1 (BOS only, no prefix reuse); GPU memory sampled during each request',
                'rows': api_lc_rows,
            },
            'concurrency_api': {
                'method': '1/2/4/8 simultaneous HTTP requests against isolated ENR/Ollama, 64 max tokens each, same prompt set per level, 2 runs alternating engine order; GPU sampled every 150ms',
                'rows': conc_rows,
                'notes': 'ENR aggregate throughput flat (273→282 tok/s) confirms per-model gpuLock serialization; per-request latency/TTFT grow; Ollama actual runner uses -np 1 so also aggregate-flat ~227→235 while its reported decode_tps is queue-excluded active time. Errors 0 everywhere; cancellation/unload reload covered by gated suite.',
            },
            'graph_replay_sync': {
                'change': 'unconditional pre-replay cuStreamSynchronize replaced by 4-slot pinned host ring + per-slot cuEventQuery/Record',
                'evidence': 'greedy internal runs after ring: 3.2531/3.2576 ms vs before ring 3.2502/3.2463 ms (neutral within noise); no correctness/lifecycle failures; chosen for safe non-blocking ordering, not performance claim',
            },
            'rejected_fusion': {
                'rounds': {k: {'full_ms': v['full_logits']['wall_ms_median'], 'greedy_ms': v['greedy_fast']['wall_ms_median']} for k,v in fusion.items()},
                'profile_after_fusion_calls_per_token': round(m['internal_short']['fusion_profile_rejected']['calls']/m['internal_short']['fusion_profile_rejected']['gen'],1),
                'conclusion': 'reverted; no numerical/test widening left behind',
            },
        },
        'G_correctness': {
            'full_maven_reactor': mvn_total,
            'gated_real_model_suite': {
                'classes': len(gated_tests), 'tests': gated_total_tests,
                'failures': gated_total_fail, 'errors': gated_total_err,
                'per_class': gated_tests, 'key_outputs': key_lines,
            },
            'argmax_direct': 'ArgmaxKernelTest passed: exact match vs Java first-max semantics on adversarial ties/negatives/-0.0f/lengths 1..128256 (full Llama vocab), in full reactor and gated run',
            'preserved_mmvq_logits_bit_identical': 'Final decode logits compared against preserved pre-task MMVQ logits binary (raw/logits_mmvq.bin from previous task) for 4 cases (44/0,44/100,17/64,200/50): greedy tokens identical and maxAbs=0.0/relRms=0.0 for all cases (raw/logits_final.bin).',
            'greedy_fast_path': 'DecodeGreedyArgmaxTest passed graphs off/on: greedyToken and forward+argmax produce identical token sequences and bit-identical last logits (0.0 max diff) over 44/64,17/48,200/64 incl. split/capacity growth; GenerationGreedyFastPathTest verifies only greedy/no-penalty uses fast path and lastLogits preserved; GreedyArgmaxVerify graphs-on/off all mismatches=0 maxLogitDiff=0',
            'mmvq_graph_parity': {k: key_lines[k] for k in ['mmvq_only_case0','mmvq_only_case1','mmvq_only_case2','graph_mmvq_case0']},
            'graph_cleanup': 'DecodeGraphMmvqTest and DecodeGreedyArgmaxTest assert graphsAfterRelease=0, graphsAfterClose=0, sessionDeviceBytes=0, liveSessionCount=0, no graphFailure; lifecycle100 checks activeGraphCount=0 after each unload',
            'long_context_split': key_lines['long_context_split_parity'],
            'short_context_split_parity': key_lines['split_decode_parity'],
            'quality_regression': key_lines['quality_regression_answer'],
            'prefill_lifecycle': key_lines['prefill_lifecycle'],
            'concurrency_cancel_unload_reload': {k: key_lines[k] for k in ['concurrent_ok','post_unload_generation','reload_inference','vram_after_unload']},
            'lifecycle_100_cycles': lc,
            'sampling_semantics': 'SamplerSemanticsTest and GenerationStopTokenTest/ErrorPropagationTest passed unchanged in full reactor; GenerationGreedyFastPathTest verifies penalized greedy and non-greedy temperature use host sampler path; real-model temperature test in gated suite passed',
            'no_hidden_fallback': 'benchmark raw records show runtime backend cuda, selected_provider enr-native, fallback false on all runs; model equivalence SHA-256 identical to Ollama blob',
        },
        'H_remaining_bottlenecks': [
            'Per-token Q8_1 quantization still costs ~0.49-0.52 ms/token under profiler (85 launches/token) for MMVQ; upstream also quantizes per MUL_MAT; tested RMSNorm+quantize fusion was slower and rejected; attention-output/producer-quantize fusion not implemented (would require custom kernel adaptation beyond upstream).',
            'Non-greedy / penalized sampling still transfers full 513 KB logits per token and samples on CPU (same semantics as Ollama actual path); only exact greedy no-penalty uses 4-byte token readback.',
            'Long-context decode attention still dominates at 16K/32K (profile 2.55/4.78 ms/token attention vs ~2.46 ms MMVQ matvecs); ENR scalar horizontal K/V lane loads remain vs upstream 128-bit vectorized flash-attn vec; prefill long-context remains ~5-13% slower than Ollama (ENR 32K prefill 4867 ms vs Ollama 4656 ms; TTFT heavier).',
            'Concurrency: per-model gpuLock serializes GPU work; aggregate throughput is flat 273→282 tok/s at 1→8 simultaneous requests while per-request tail latency grows; continuous batching/multi-session batch decode would require a shared batch executor/scheduler not present in ENR; no unsafe lock removal done.',
            'CUDA graph replay remains neutral/slightly noisy for steady state and incurs per-session capture overhead (~5.5-6.5 ms on second token); graph replay still synchronizes host per token in GenerationEngine; non-blocking pipelining not possible without changing synchronous decode contract.',
            'No hardware counters (nsys/ncu unavailable); timing from CUDA events/wall/nvidia-smi; profiled kernel times include event overhead; synchronize/wall residual includes driver scheduling.',
            'GPU memory at 32K ENR ~10.1 GB including model/allocator/KV headroom vs Ollama ~8.6 GB; growthCapacity adds ~12.5% KV headroom at large prefill; fits 16 GB isolated but leaves less headroom with concurrent models.',
            'No multi-session continuous batching, no tensor-parallel/multi-GPU, no upstream MoE paths, no GPU top-k/top-p/dist sampling ported; model coverage verified on Llama-3.2-3B-Q4_K_M on sm_120 only.',
        ],
        'I_architecture_impact': {
            'shared_components_improved': [
                'enr-inference/Transformer.java: optional supportsGreedyToken/greedyToken/lastLogits default contract (CPU default unchanged)',
                'enr-inference/GenerationEngine.java: exact greedy no-penalty fast path with preserved lastLogits contract; all other sampling unchanged',
                'enr-inference/sample/SamplingConfig.java: penaltiesActive() helper shared semantics',
                'enr-runtime/GpuTransformer.java: shared GPU argmax decode path, graph key split+argmax, SM/wave split-KV heuristic, hardware-conversion attention path/scratch, event-ring integration; no Llama-specific branch',
                'enr-compute-cuda/CudaDriver.java: cuEventQuery binding; CudaBackend: argmax kernel, downloadInt, 4-slot pinned param event ring/cleanup; prefill_kernels.cu/PTX: argmax_f32 + hardware f16 conversion',
            ],
            'adapters_reusing': 'ArchitectureExecutors routes every ExecutorKind.STANDARD / DenseTransformerLayout adapter supported by GpuTransformer.computeFallbackReason gates (Llama3Adapter, LlamaLayoutAdapter, and bias-free RoPE/tied Q4_K/Q6_K Qwen2/Qwen3 standard-layout models) to the same GpuTransformer implementation. Qwen35/Qwen4Exp/DeepSeek/Hybrid adapters keep their own executors and are unaffected. No adapter, descriptor, registry or planner changes were needed or made.',
            'compatibility_tests': ['AdapterIsolationTest', 'ArchitectureFrameworkTest', 'FamilyApiIntegrationTest', 'full reactor 528 tests', 'gated Llama real-model suite 30 tests', 'GqaDecodeSplitAttentionTest', 'LongContextSplitParityTest'],
            'new_engine_or_manager_created': False,
            'llama_cpp_or_ollama_modified': False,
            'streamk_tiled_preserved': True,
            'no_hidden_fallback': True,
        },
        'J_final_decision': {
            'verdict': 'PASS',
            'status': 'IMPLEMENTED_AND_VERIFIED',
            'pass': [
                'Upstream provenance verified from source and installed Ollama binaries/journal; no llama.cpp/Ollama source or service changes.',
                'Transferred/adapted proven upstream mechanisms: CUDA greedy argmax + graph integration + 4-byte token readback; event-ring graph param ordering; SM/wave split-KV heuristic; hardware F16 conversion in decode attention; preserved prior MMVQ/Q8_1/Stream-K/CUDA graph port.',
                'Measurable repeatable performance improvement: short API decode average 254.44→305.70/305.50 tok/s (+20.1%/+20.1%) across 32-1024 tokens, beating Ollama 263.53/264.58 average; internal 3.6321→3.1874 ms/token (-12.2%, 275.32→313.73 tok/s) and alloc 513,712→496 B/token; long-context decode 4K/8K/16K/32K 191.8/153.8/104.9/63.0→257.6/226.2/173.8/123.3 tok/s (1.34×/1.47×/1.66×/1.96×), beating Ollama API 221.6/200.7/158.5/118.7 at all four contexts.',
                'Numerical correctness: argmax kernel exact; greedy fast path bit-identical tokens and last logits graphs off/on; long-context 16K split35 vs unsplit tokens identical maxAbs0.1108 relRms0.00866; existing MMVQ/FP32 model parity tokens/argmax/top5 preserved; COBALT-2749 quality; prefill argmax same/no regression run2.',
                'Lifecycle/concurrency: full reactor 528 tests 0 failures/errors 68 skipped; gated 30 real-model/kernel tests across 17 classes 0 failures/errors; 100 load/infer/unload cycles with 0 failures, stable VRAM 1489 MiB loop/1259 MiB after shutdown drift0 MiB, graph cleanup 0; concurrent 8/8, cancellation, unload during inference, reload passed.',
                'Architecture preserved: shared Transformer/GenerationEngine/GpuTransformer/CudaBackend/CudaDriver/kernel changes only; no new engine/manager/scheduler; no Llama-specific forks; other adapters untouched; tests added; no destructive Git operations.',
            ],
            'conditional': [
                'Quantization launch reduction (Phase B): no safe new upstream reuse found; RMSNorm+Q8_1 fusion tested and rejected as slower; 85 quantize launches remain (upstream also quantizes per matmul).',
                'Concurrency aggregate scaling (Phase F): remains flat due per-model gpuLock and no batch decode; removing lock without a shared batching scheduler would be unsafe; documented as remaining gap/measured limitation, not implemented.',
                'Long-context prefill/TTFT is still slower than Ollama (about 5-13%) even though decode is faster; attention kernel remains scalar-load based vs upstream full vectorized FlashAttention.',
                'Non-greedy sampling still uses full logits D2H/host sampler (preserving ENR semantics and Ollama actual path); GPU top-k/top-p not ported.',
                'No hardware performance counters available; long-context GPU memory is higher than Ollama due KV headroom/allocator behavior.',
            ],
            'fail': [],
            'manual_verification_commands': [
                'JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn test  # full reactor, 528 tests, no model path needed',
                'JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -pl enr-tests -am test -Dtest=<gated classes> -Denr.model.path=/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf -Dsurefire.failIfNoSpecifiedTests=false',
                'python3 /tmp/opencode/enr_upstream_analysis_2026-12-19/scripts/bench_short_final.py  # isolated ENR 28793 vs Ollama 11434',
                'python3 /tmp/opencode/enr_upstream_analysis_2026-12-19/scripts/bench_api_extended.py --skip-conc  # isolated long-context API benchmark',
                'python3 /tmp/opencode/enr_upstream_analysis_2026-12-19/scripts/bench_api_extended.py --skip-long  # concurrency API benchmark',
                'JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 python3 scripts/compile_prefill_ptx.py  # regenerate PTX after CUDA source edits',
            ],
            'evidence_directory': EV,
        },
    },
}
json_path = os.path.join(REPO, 'ENR_LLAMA_CPP_OPTIMIZATION_RESULTS.json')
json.dump(report, open(json_path,'w'), indent=2)

# ---------------- Markdown ----------------
def row(cells): return '| ' + ' | '.join(str(c) for c in cells) + ' |'
md=[]; a=md.append
a('# ENR — llama.cpp Upstream Reuse Optimization Results')
a('')
a(f"**Generated:** {report['generated_at']}  ")
a(f"**Verdict:** **{report['verdict']}** (`{report['status_overall']}`)  ")
a(f"**ENR:** `{REPO}` HEAD `{report['environment']['enr_head']}` (pre-existing dirty tree preserved; no Git mutations)  ")
a(f"**Upstream:** llama.cpp HEAD `{report['environment']['llama_cpp_head']}`; Ollama 0.40.16 runner `{report['environment']['ollama_runner']}`  ")
a(f"**Model:** `{report['environment']['model_path']}` SHA-256 `{report['environment']['model_sha256']}`  ")
a(f"**Hardware:** {report['environment']['gpu']}; Java {report['environment']['java']}")
a('')
a('Related deliverables: `ENR_LLAMA_CPP_UPSTREAM_FORENSIC_ANALYSIS.md` (full source audit), `ENR_LLAMA_CPP_UPSTREAM_REUSE_MATRIX.md` (all upstream components/decisions), and `ENR_UPSTREAM_FORENSIC_EVIDENCE_2026-12-19/` (raw JSON, logs, scripts, sha256 manifest).')
a('')
a('## A. Upstream Provenance')
a('')
a(f"- llama.cpp: `/home/petr/git/llama.cpp` HEAD `{report['environment']['llama_cpp_head']}`, clean/unchanged.")
a(f"- Installed Ollama: version 0.40.16; runner `/usr/local/lib/ollama/llama-server` reports `0.9.0-dev (build 1, commit 6c01da627)`; binaries hashed in `{EV}/raw/ollama_binary_sha256.txt`.")
a('- Actual runner command observed in journal: `'+report['environment']['ollama_command']+'`.')
a('- Actual sampler chain: `logits -> ?penalties -> ?dry -> ?top-n-sigma -> ?top-k -> ?typical -> ?top-p -> ?min-p -> ?xtc -> temp-ext -> greedy`; no `Backend sampler selected token` log; backend sampling symbols/options exist in binaries but are disabled by default and not passed by the service.')
a('- Graph evidence: `graphs reused = 9716`, `graph reallocs = 0/0`; upstream CUDA graph and FlashAttention/MMVQ/argmax source locations are listed in the forensic analysis and `raw/upstream_provenance_refs.txt`.')
a('')
a('## B. Existing ENR Implementation')
a('')
for s in report['sections']['B_existing_enr_implementation']['execution_path']:
    a(f'- {s}')
a('')
a('Files: ' + ', '.join(f'`{x}`' for x in report['sections']['B_existing_enr_implementation']['files']))
a('')
a('## C. Concrete Differences')
a('')
a('| Area | Upstream | ENR before | ENR after |')
a('| --- | --- | --- | --- |')
for x in report['sections']['C_concrete_differences']:
    a(row([x['area'], x['upstream'], x['enr_before'], x['enr_after']]))
a('')
a('## D. Reused/Adapted Code')
a('')
a('| Component | Upstream provenance | ENR implementation | Modifications | Verification |')
a('| --- | --- | --- | --- | --- |')
for x in report['sections']['D_reused_code']:
    a(row([x['component'], x['upstream'], x['enr'], x['modifications'], x['verification']]))
a('')
a('## E. Rejected Approaches')
a('')
a('| Approach | Evidence | Reason |')
a('| --- | --- | --- |')
for x in report['sections']['E_rejected_approaches']:
    a(row([x['approach'], x['evidence'], x['reason']]))
a('')
a('## F. Performance')
a('')
a('### F.1 Short decode API (tokens/s, median of 5 reps; isolated ENR vs Ollama, same methodology as preserved baseline)')
a('')
a('| Target | Baseline ENR | Run1 ENR | Run2 ENR | Δ run1 | Δ run2 | Baseline Ollama | Run1 Ollama | Run2 Ollama | Run1 ratio | Run2 ratio |')
a('| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
for r in short_decode_rows:
    a(row([r['target_tokens'], r['baseline_enr'], r['run1_enr'], r['run2_enr'], f"{r['run1_change_pct']:+.2f}%", f"{r['run2_change_pct']:+.2f}%", r['baseline_ollama'], r['run1_ollama'], r['run2_ollama'], r['run1_ratio'], r['run2_ratio']]))
da=m['short_api']['decode_average']
a(row(['**Average**', f"**{da['baseline']['enr']}**", f"**{da['run1']['enr']}**", f"**{da['run2']['enr']}**", f"**{(da['run1']['enr']/da['baseline']['enr']-1)*100:+.2f}%**", f"**{(da['run2']['enr']/da['baseline']['enr']-1)*100:+.2f}%**", f"**{da['baseline']['ollama']}**", f"**{da['run1']['ollama']}**", f"**{da['run2']['ollama']}**", '—', '—']))
a('')
a('### F.2 Short prefill API (tokens/s; preservation check)')
a('')
a('| Target | Baseline ENR | Run1 ENR | Run2 ENR | Δ run1 | Δ run2 | Baseline Ollama | Run1 Ollama | Run2 Ollama | Run1 ratio | Run2 ratio |')
a('| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
for r in short_prefill_rows:
    a(row([r['target_tokens'], r['baseline_enr'], r['run1_enr'], r['run2_enr'], f"{r['run1_change_pct']:+.2f}%", f"{r['run2_change_pct']:+.2f}%", r['baseline_ollama'], r['run1_ollama'], r['run2_ollama'], r['run1_ratio'], r['run2_ratio']]))
pa=m['short_api']['prefill_average']
a(row(['**Average**', f"**{pa['baseline']['enr']}**", f"**{pa['run1']['enr']}**", f"**{pa['run2']['enr']}**", f"**{(pa['run1']['enr']/pa['baseline']['enr']-1)*100:+.2f}%**", f"**{(pa['run2']['enr']/pa['baseline']['enr']-1)*100:+.2f}%**", f"**{pa['baseline']['ollama']}**", f"**{pa['run1']['ollama']}**", f"**{pa['run2']['ollama']}**", '—', '—']))
a('')
a('Run2 confirms prefill is preserved (+0.77/+0.63/-0.03/-0.21/-0.26/-0.34%); run1 short-target dip (-6.7% at 128, -1.7% at 512) coincided with an Ollama dip over the same window (-5.5% at 128) and does not indicate a prefill code regression (prefill kernels were not modified).')
a('')
a('### F.3 Internal short decode: baseline vs final greedy fast path')
a('')
a('| Mode | Wall ms/token median | P05 | P95 | tok/s | Java alloc B/token |')
a('| --- | ---: | ---: | ---: | ---: | ---: |')
a(row(['Baseline forward (preserved)', is_base['wall_ms_per_token_median'], '—', '—', is_base['decode_tps'], is_base['java_alloc_bytes_per_token_median']]))
a(row(['Final forward+full logits', is_final['full_logits']['wall_ms_median'], is_final['full_logits']['wall_ms_p05'], is_final['full_logits']['wall_ms_p95'], is_final['full_logits']['decode_tps'], is_final['full_logits']['alloc_bytes_median']]))
a(row(['Final greedy fast path (GPU argmax)', is_final['greedy_fast']['wall_ms_median'], is_final['greedy_fast']['wall_ms_p05'], is_final['greedy_fast']['wall_ms_p95'], is_final['greedy_fast']['decode_tps'], is_final['greedy_fast']['alloc_bytes_median']]))
a('')
a(f"Final greedy vs preserved baseline: **{is_base['wall_ms_per_token_median']} → {is_final['greedy_fast']['wall_ms_median']} ms/token ({report['sections']['F_performance']['short_decode_internal']['final_vs_baseline']['latency_reduction_pct']:.2f}% lower latency)**, **{is_base['decode_tps']} → {is_final['greedy_fast']['decode_tps']} tok/s**; Java allocation **{is_base['java_alloc_bytes_per_token_median']:,} → {is_final['greedy_fast']['alloc_bytes_median']:,} B/token**. Initial controlled argmax A/B (before split/hw attention): full 3.4441 ms / greedy 3.2476 ms (-5.7%).")
prof = report['sections']['F_performance']['short_decode_internal']['final_short_profile']
pop = prof['ops']; pn = prof['gen']
pa = pop.get('attention_decode_warps_f16',{}).get('kms',0)/pn; pq = pop.get('quantize_q8_1_decode',{}).get('kms',0)/pn
a(f"Final short profile mode (CUDA event profiler, graphs disabled): {prof['calls']/pn:.0f} calls/token, kernel {prof['kernel_ms']/pn:.3f} ms/token, host dispatch {prof['host_ms']/pn:.3f} ms/token, attention_decode_warps_f16 {pa:.3f} ms/token, quantize_q8_1_decode {pq:.3f} ms/token. Final decode logits are bit-identical (maxAbs=0.0) to the preserved pre-task MMVQ logits dump for all 4 tested cases.")
a('')
a('### F.4 Long-context decode (exact populated KV, 32 tokens; internal ENR + isolated API ENR/Ollama)')
a('')
a('| Context | Baseline ENR tok/s | Final forward tok/s | Final greedy tok/s | Final greedy ms/token med | P05 | P95 | Speedup vs baseline | Final VRAM MiB |')
a('| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
for r in lc_rows:
    a(row([r['context'], r['baseline_forward_tps'], r['final_forward_tps'], r['final_greedy_tps'], r['final_greedy_token_ms_median'], r['final_greedy_token_ms_p05'], r['final_greedy_token_ms_p95'], f"{r['speedup_greedy_vs_baseline']:.2f}×", r['vram_after_mib']]))
a('')
a('| API Context | ENR prompt tokens | Ollama prompt tokens | ENR decode tok/s | Ollama decode tok/s | Ratio | ENR TTFT ms | Ollama TTFT ms | ENR prefill ms | Ollama prefill ms | ENR mem max MiB | Ollama mem max MiB |')
a('| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
for r in api_lc_rows:
    a(row([r['context_target'], r['enr_prompt_tokens'], r['ollama_prompt_tokens'], r['enr_decode_tps_median'], r['ollama_decode_tps_median'], r['ratio'], r['enr_ttft_ms_median'], r['ollama_ttft_ms_median'], r['enr_prefill_ms_median'], r['ollama_prefill_ms_median'], r['enr_gpu_mem_max_mib'], r['ollama_gpu_mem_max_mib']]))
a('')
a('Attention profile breakdown (ms/token, CUDA event profiler; graphs disabled under profiler):')
a('')
a('| Context | Baseline attention split+combine | Final attention split+combine | Baseline MMVQ total | Final MMVQ total | Baseline quantize | Final quantize | Baseline calls/tok | Final calls/tok | Final host dispatch ms/tok |')
a('| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
for ctx in ['4096','8192','16384','32768']:
    b=m['long_context']['profiles'][ctx]['baseline']; f=m['long_context']['profiles'][ctx]['final']
    bm=round(b['q4_mmvq_add_ms']+b['q6_mmvq_add_ms']+b['gate_up_silu_ms']+b['logits_mmvq_ms'],3)
    fm=round(f['q4_mmvq_add_ms']+f['q6_mmvq_add_ms']+f['gate_up_silu_ms']+f['logits_mmvq_ms'],3)
    a(row([ctx, b['attention_total_ms'], f['attention_total_ms'], bm, fm, b['quantize_ms'], f['quantize_ms'], b['calls_per_token'], f['calls_per_token'], f['host_ms_per_token']]))
a('')
a('Split-KV tuning on the same 32-token internal benchmark (context 4096/8192/16384/32768 ms/token; targetblocks→splits): '+json.dumps(report['sections']['F_performance']['long_context_internal']['split_heuristic_ab']))
a('')
a('### F.5 Concurrency API (1/2/4/8 simultaneous requests)')
a('')
a('| Requests | ENR agg tok/s | Ollama agg tok/s | ENR engine-reported per-req tok/s | ENR wall-derived per-req tok/s | Ollama engine-reported per-req tok/s | ENR TTFT med/P95 ms | Ollama TTFT med/P95 ms | ENR wall med/P95 ms | Ollama wall med/P95 ms | ENR GPU util % | ENR GPU mem MiB | Errors |')
a('| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
for r in conc_rows:
    a(row([r['simultaneous_requests'], r['enr_aggregate_tps_median'], r['ollama_aggregate_tps_median'], r['enr_engine_reported_per_req_tps_median'], r['enr_wall_derived_per_req_tps_median'], r['ollama_engine_reported_per_req_tps_median'], f"{r['enr_ttft_ms_median']}/{r['enr_ttft_ms_p95']}", f"{r['ollama_ttft_ms_median']}/{r['ollama_ttft_ms_p95']}", f"{r['enr_wall_ms_median']}/{r['enr_wall_ms_p95']}", f"{r['ollama_wall_ms_median']}/{r['ollama_wall_ms_p95']}", r['enr_gpu_util_median_pct'], r['enr_gpu_mem_median_mib'], f"{r['enr_errors']}/{r['ollama_errors']}"]))
a('')
a('ENR aggregate throughput is flat (~273–282 tok/s) across 1→8 simultaneous requests while per-request throughput/latency degrades (wall P95 239→1819 ms): measured evidence of per-model `gpuLock` serialization. Ollama runs with `-np 1` and is also aggregate-flat (~227–235 tok/s). No unsafe lock removal or parallel scheduler was added.')
a('')
a('## G. Correctness and Verification')
a('')
a(f"- **Full Maven reactor:** {mvn_total['tests']} tests, {mvn_total['failures']} failures, {mvn_total['errors']} errors, {mvn_total['skipped']} skipped (`logs/mvn_final.log`).")
a(f"- **Gated real-model/kernel suite:** {gated_total_tests} tests across {len(gated_tests)} classes, {gated_total_fail} failures, {gated_total_err} errors (`logs/gated_final.log`).")
a('')
a('| Gated class | Tests | Failures | Errors | Skipped |')
a('| --- | ---: | ---: | ---: | ---: |')
for x in gated_tests:
    a(row([x['class'], x['tests'], x['failures'], x['errors'], x['skipped']]))
a('')
a('Key numerical/lifecycle outputs:')
a('')
for k,v in key_lines.items():
    if k in ('gated_per_class','mvn_total','gated_classes','gated_tests','gated_failures','gated_errors'): continue
    a(f'- **{k}:** {v}')
a('')
if lifecycle:
    a('### Lifecycle (100 load / infer / unload cycles)')
    a('')
    a(f"- **{lc['ok']}/{lc['cycles']} cycles passed, {lc['failures']} failures**.")
    a(f"- VRAM: baseline {lc['baseline_vram_mib']} MiB -> final after shutdown {lc['final_vram_mib']} MiB; after-unload range {lc['vram_min_after_unload_mib']}..{lc['vram_max_after_unload_mib']} MiB; drift {lc['vram_drift_mib']} MiB.")
    a(f"- Median timings: load {lc['load_ms_median']} ms, infer {lc['infer_ms_median']} ms, unload {lc['unload_ms_median']} ms; graphs_after_infer={lc['graphs_after_infer_values']}, tokens={lc['tokens_unique']}, failures={lc['failure_list']}.")
a('')
a('Additional targeted tests added: `ArgmaxKernelTest` (exact tie/negative/full-vocab argmax), `DecodeGreedyArgmaxTest` (gated real model graphs off/on, bit-identical tokens and logits, graph cleanup), `LongContextSplitParityTest` (gated 16K split35 vs unsplit), `GenerationGreedyFastPathTest` (only greedy no-penalty uses fast path; penalized and non-greedy stay host Sampler; lastLogits preserved).')
a('')
a('## H. Remaining Bottlenecks (Measured)')
a('')
for s in report['sections']['H_remaining_bottlenecks']:
    a(f'- {s}')
a('')
a('## I. Architecture Impact')
a('')
for s in report['sections']['I_architecture_impact']['shared_components_improved']:
    a(f'- {s}')
a('')
a(f"- **Adapters reusing:** {report['sections']['I_architecture_impact']['adapters_reusing']}")
a(f"- **No new engine/manager/context/scheduler:** {not report['sections']['I_architecture_impact']['new_engine_or_manager_created']}; llama.cpp/Ollama modified: {report['sections']['I_architecture_impact']['llama_cpp_or_ollama_modified']}; Stream-K/tiled prefill preserved: {report['sections']['I_architecture_impact']['streamk_tiled_preserved']}; hidden fallback: {not report['sections']['I_architecture_impact']['no_hidden_fallback']}.")
a('')
a('## J. Final Decision')
a('')
a('**Verdict: PASS** (`IMPLEMENTED_AND_VERIFIED`)')
a('')
a('### PASS (implemented and verified)')
a('')
for s in report['sections']['J_final_decision']['pass']:
    a(f'- {s}')
a('')
a('### CONDITIONAL / REMAINING GAPS')
a('')
for s in report['sections']['J_final_decision']['conditional']:
    a(f'- {s}')
a('')
a('### FAIL')
a('')
a('None for the implemented scope. Reported sub-goals that were not achieved: reducing quantization launches via a safe upstream transfer (no upstream reuse exists; producer fusion measured slower and was reverted), and aggregate concurrent-throughput scaling (requires a shared batch-decode scheduler; removing the per-model lock alone is unsafe).')
a('')
a('### Manual verification commands')
a('')
a('```bash')
for cmd in report['sections']['J_final_decision']['manual_verification_commands']:
    a(cmd)
a('```')
a('')
a(f"Raw evidence: `{REPO}/{EV}/` with `manifest_sha256.txt`; provenance `raw/upstream_provenance_refs.txt`; benchmark records `raw/benchmark_baseline_preserved_raw.json`, `raw/benchmark_raw_run1.json`, `raw/benchmark_raw_run2.json`, `raw/api_longctx_final_raw.json`, `raw/api_concurrency_raw.json`; profiles and logs as listed in the forensic analysis report.")
md_path=os.path.join(REPO,'ENR_LLAMA_CPP_OPTIMIZATION_RESULTS.md')
open(md_path,'w').write('\n'.join(md))
print('WROTE', json_path)
print('WROTE', md_path)
