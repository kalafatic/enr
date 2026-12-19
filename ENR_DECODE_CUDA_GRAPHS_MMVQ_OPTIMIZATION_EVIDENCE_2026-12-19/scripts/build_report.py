import json, os, statistics, hashlib, datetime

W = '/tmp/opencode/enr_decode_opt_2026-12-19'
REPO = '/home/petr/git/enr-221126'
EV = 'ENR_DECODE_CUDA_GRAPHS_MMVQ_OPTIMIZATION_EVIDENCE_2026-12-19'

def J(p):
    with open(p) as f:
        return json.load(f)

def med(d, phase, t, e, key):
    return d[phase]['summary'][str(t)][e][key]['median']

base = J(f'{W}/raw/benchmark_baseline_raw.json')
r1 = J(f'{W}/raw/benchmark_raw_g1m1_run1.json')
r2 = J(f'{W}/raw/benchmark_raw_g1m1_run2.json')
lc = J(f'{W}/raw/lifecycle100.json') if os.path.exists(f'{W}/raw/lifecycle100.json') else None
stagec = {c: J(f'{W}/raw/stagec_{c}.json') for c in ['g0m0','g1m0','g0m1','g1m1']}
fb = {c: J(f'{W}/raw/forward_breakdown_{c}.json') for c in ['g0m0','g1m0','g0m1','g1m1']}
opb = J(f'{W}/raw/opbench_mmvq.json')
baseprof = J(f'{W}/raw/baseline_decode_only_profile.json')
mmvqprof = J(f'{W}/raw/mmvq_partial_profile.json')
gm = J(f'{W}/raw/graph_bench_enabled.json')
gmd = J(f'{W}/raw/graph_bench_disabled.json')

src_files = [
    'enr-compute-cuda/src/main/cuda/prefill_kernels.cu',
    'enr-compute-cuda/src/main/resources/ai/enr/compute/cuda/enr_prefill_kernels.ptx',
    'enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java',
    'enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaDriver.java',
    'enr-runtime/src/main/java/ai/enr/runtime/GpuTransformer.java',
    'enr-tests/src/test/java/ai/enr/tests/MmvqNumericalTest.java',
    'enr-tests/src/test/java/ai/enr/tests/DecodeGraphMmvqTest.java',
    'enr-tests/src/test/java/ai/enr/tests/GqaDecodeSplitAttentionTest.java',
]
src_sha = {}
for rel in src_files:
    p = os.path.join(REPO, rel)
    h = hashlib.sha256(open(p,'rb').read()).hexdigest()
    src_sha[rel] = {'sha256': h, 'bytes': os.path.getsize(p)}

decode_rows = []
for t in ['32','128','256','512','1024']:
    b_enr = med(base,'decode',t,'enr','decode_tps_stats_complete')
    b_ol = med(base,'decode',t,'ollama','decode_tps_stats_complete')
    r1_enr = med(r1,'decode',t,'enr','decode_tps_stats_complete')
    r1_ol = med(r1,'decode',t,'ollama','decode_tps_stats_complete')
    r2_enr = med(r2,'decode',t,'enr','decode_tps_stats_complete')
    r2_ol = med(r2,'decode',t,'ollama','decode_tps_stats_complete')
    decode_rows.append({
        'target_tokens': int(t),
        'baseline_enr_tps': round(b_enr,2),
        'final_run1_enr_tps': round(r1_enr,2),
        'final_run2_enr_tps': round(r2_enr,2),
        'change_run1_pct': round((r1_enr/b_enr-1)*100,2),
        'change_run2_pct': round((r2_enr/b_enr-1)*100,2),
        'baseline_ollama_tps': round(b_ol,2),
        'final_run1_ollama_tps': round(r1_ol,2),
        'final_run2_ollama_tps': round(r2_ol,2),
        'enr_over_ollama_run1': round(r1_enr/r1_ol,4),
        'enr_over_ollama_run2': round(r2_enr/r2_ol,4),
        'baseline_enr_over_ollama': round(b_enr/b_ol,4),
    })
dec_avg = {
    'baseline_enr_tps': round(statistics.mean(x['baseline_enr_tps'] for x in decode_rows),2),
    'final_run1_enr_tps': round(statistics.mean(x['final_run1_enr_tps'] for x in decode_rows),2),
    'final_run2_enr_tps': round(statistics.mean(x['final_run2_enr_tps'] for x in decode_rows),2),
    'baseline_ollama_tps': round(statistics.mean(x['baseline_ollama_tps'] for x in decode_rows),2),
    'final_run1_ollama_tps': round(statistics.mean(x['final_run1_ollama_tps'] for x in decode_rows),2),
    'final_run2_ollama_tps': round(statistics.mean(x['final_run2_ollama_tps'] for x in decode_rows),2),
}
dec_avg['change_run1_pct'] = round((dec_avg['final_run1_enr_tps']/dec_avg['baseline_enr_tps']-1)*100,2)
dec_avg['change_run2_pct'] = round((dec_avg['final_run2_enr_tps']/dec_avg['baseline_enr_tps']-1)*100,2)

prefill_rows = []
for t in ['128','512','1024','2048','4096','8192']:
    b_enr = med(base,'prefill',t,'enr','prompt_processing_tps_stats')
    b_ol = med(base,'prefill',t,'ollama','prompt_processing_tps_stats')
    r1_enr = med(r1,'prefill',t,'enr','prompt_processing_tps_stats')
    r1_ol = med(r1,'prefill',t,'ollama','prompt_processing_tps_stats')
    r2_enr = med(r2,'prefill',t,'enr','prompt_processing_tps_stats')
    r2_ol = med(r2,'prefill',t,'ollama','prompt_processing_tps_stats')
    prefill_rows.append({
        'target_tokens': int(t),
        'baseline_enr_tps': round(b_enr,1),
        'final_run1_enr_tps': round(r1_enr,1),
        'final_run2_enr_tps': round(r2_enr,1),
        'change_run1_pct': round((r1_enr/b_enr-1)*100,2),
        'change_run2_pct': round((r2_enr/b_enr-1)*100,2),
        'baseline_ollama_tps': round(b_ol,1),
        'final_run1_ollama_tps': round(r1_ol,1),
        'final_run2_ollama_tps': round(r2_ol,1),
        'enr_over_ollama_run1': round(r1_enr/r1_ol,4),
        'enr_over_ollama_run2': round(r2_enr/r2_ol,4),
        'baseline_enr_over_ollama': round(b_enr/b_ol,4),
    })
pre_avg = {
    'baseline_enr_tps': round(statistics.mean(x['baseline_enr_tps'] for x in prefill_rows),1),
    'final_run1_enr_tps': round(statistics.mean(x['final_run1_enr_tps'] for x in prefill_rows),1),
    'final_run2_enr_tps': round(statistics.mean(x['final_run2_enr_tps'] for x in prefill_rows),1),
    'baseline_ollama_tps': round(statistics.mean(x['baseline_ollama_tps'] for x in prefill_rows),1),
    'final_run1_ollama_tps': round(statistics.mean(x['final_run1_ollama_tps'] for x in prefill_rows),1),
    'final_run2_ollama_tps': round(statistics.mean(x['final_run2_ollama_tps'] for x in prefill_rows),1),
}
pre_avg['change_run1_pct'] = round((pre_avg['final_run1_enr_tps']/pre_avg['baseline_enr_tps']-1)*100,2)
pre_avg['change_run2_pct'] = round((pre_avg['final_run2_enr_tps']/pre_avg['baseline_enr_tps']-1)*100,2)

matrix_rows = []
for t in ['32','128','256','512','1024']:
    v = {c: stagec[c]['results'][t]['median_tps'] for c in ['g0m0','g1m0','g0m1','g1m1']}
    matrix_rows.append({
        'target_tokens': int(t),
        'g0m0': round(v['g0m0'],2),
        'g1m0': round(v['g1m0'],2),
        'g0m1': round(v['g0m1'],2),
        'g1m1': round(v['g1m1'],2),
        'graph_only_pct': round((v['g1m0']/v['g0m0']-1)*100,2),
        'mmvq_only_pct': round((v['g0m1']/v['g0m0']-1)*100,2),
        'both_pct': round((v['g1m1']/v['g0m0']-1)*100,2),
        'graph_over_mmvq_pct': round((v['g1m1']/v['g0m1']-1)*100,2),
    })
matrix_avg = {}
for c in ['g0m0','g1m0','g0m1','g1m1']:
    matrix_avg[c] = round(statistics.mean(x[c] for x in matrix_rows),2)
matrix_avg['graph_only_pct'] = round((matrix_avg['g1m0']/matrix_avg['g0m0']-1)*100,2)
matrix_avg['mmvq_only_pct'] = round((matrix_avg['g0m1']/matrix_avg['g0m0']-1)*100,2)
matrix_avg['both_pct'] = round((matrix_avg['g1m1']/matrix_avg['g0m0']-1)*100,2)
matrix_avg['graph_over_mmvq_pct'] = round((matrix_avg['g1m1']/matrix_avg['g0m1']-1)*100,2)

if lc:
    lc_summary = {k: lc[k] for k in lc if k != 'cycles_raw'}
    lc_summary['cycles_raw_file'] = f'{EV}/raw/lifecycle100.json'
    cyc_entries = lc['cycles_raw'] if isinstance(lc['cycles_raw'], list) else json.loads(lc['cycles_raw'])
    ga = [c.get('graphs_after_infer') for c in cyc_entries if 'graphs_after_infer' in c]
    lc_summary['graphs_after_infer_values'] = sorted(set(ga))
    lc_summary['tokens_unique'] = sorted(set(lc['tokens']))
    lc_summary['vram_note'] = 'During the loop after each unload, nvidia-smi reported 1489 MiB (stable min=max across all 100 cycles, 230 MiB process/shared-context overhead over pre-runtime 1259 MiB); after EnrRuntime shutdown final VRAM returned exactly to baseline 1259 MiB (drift 0 MiB).'
else:
    lc_summary = {'status': 'MISSING'}

base_ops = {}
for k,v in baseprof['ops'].items():
    base_ops[k] = {
        'calls': v['calls'],
        'calls_per_token': round(v['calls']/baseprof['gen'],2),
        'us_per_call': round(v['kms']*1000.0/v['calls'],2),
        'ms_per_token': round(v['kms']/baseprof['gen'],3),
        'host_ms_per_token': round(v['hms']/baseprof['gen'],3),
    }
mmvq_ops = {}
for k,v in mmvqprof['ops'].items():
    mmvq_ops[k] = {
        'calls': v['calls'],
        'calls_per_token': round(v['calls']/mmvqprof['gen'],2),
        'us_per_call': round(v['kms']*1000.0/v['calls'],2),
        'ms_per_token': round(v['kms']/mmvqprof['gen'],3),
        'host_ms_per_token': round(v['hms']/mmvqprof['gen'],3),
    }

gated = {
    'test_cases': 27,
    'classes': 14,
    'failures': 0,
    'errors': 0,
    'class_counts': {
        'CriticalRemediationRealGpuTest': 5,
        'GpuConcurrentTest': 1,
        'GpuAcceptanceTest': 1,
        'MultiWarpAttentionTest': 3,
        'RealQuantizedCudaTest': 1,
        'PrefillKernelsTest': 6,
        'MmqMmaNumericalTest': 1,
        'MmvqNumericalTest': 1,
        'DecodeGraphMmvqTest': 1,
        'GpuUnloadDuringInferenceTest': 1,
        'LlamaQualityRegressionTest': 2,
        'GpuPrefillAndLifecycleTest': 1,
        'GqaDecodeSplitAttentionTest': 1,
        'CudaContextLifecycleTest': 2,
    },
    'log': f'{EV}/logs/gated_stage_c.log',
    'observed': {
        'concurrent_ok': '8/8',
        'post_unload_generation': 'reason=CANCELLED tokens=75 failed=false',
        'reload_inference': 'generated=16 failed=false',
        'quality_regression_answer': 'COBALT-2749',
        'prefill_lifecycle': 'tokens=300 maxDiff=0.2551220655441284 argmax 39935 vs 39935 vram_after_warm=2011772928 vram_after_release=2011772928 vram_after_8_sessions=2011772928',
        'split_parity': 'tokens=100 maxAbsLogitDiff=0.1960897445678711 relRms=0.0088547826180525',
        'mmvq_model_cases': [
            'case0 prompt=44 gen=32 maxAbs=0.127081 maxLogit=21.363 relRms=0.015427',
            'case1 prompt=17 gen=64 maxAbs=0.147879 maxLogit=33.411 relRms=0.005452',
            'case2 prompt=200 gen=96 maxAbs=0.105192 maxLogit=20.882 relRms=0.009081',
        ],
        'graph_only_parity': 'graph_verify_enabled vs disabled: identical token strings, lastHash and lastSum for prompt44/gen8, prompt17/gen32, prompt200/gen128; graphsDuring=1, graphsAfter=0',
        'graph_mmvq_parity': 'graph_verify_mmvq_graph vs mmvq_nograph: identical tokens, lastHash and lastSum; graphsDuring=1, graphsAfter=0',
        'mmvq_kernel_test': 'Q8_1 bytes bit-exact; Q4_K/Q6_K matvec/add relRMS<=2e-4; gate/up+SiLU relRMS<=3e-4; zero-block edge, determinism, shapes in=2048/3072/8192 all passed',
    },
}

prov_txt = open(f'{W}/raw/source_provenance_refs_decode.txt').read()

report = {
    'report_schema': 'enr.llama3.decode_cuda_graphs_mmvq_optimization.v1',
    'title': 'ENR Decode CUDA Graphs + MMVQ Optimization Report',
    'generated_at': datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
    'repository': REPO,
    'git_head': 'c7904bc0e4c18c5a515b6eef7a373021c34173c4',
    'status_overall': 'IMPLEMENTED_AND_VERIFIED',
    'overall_verdict': 'PASS',
    'overall_conditions': [
        'CUDA Graphs are implemented, correct and lifecycle-clean, but measured steady-state graph-only gain is neutral (-0.96% to +0.69%); MMVQ is the source of the decode speedup.',
        'CUDA graph replay is session-local (keyed by attention split count and invalidated on KV growth/release/close); capture adds ~5.5-6.5 ms once per new session/request.',
        'No nsys/ncu hardware counters available; analysis uses CUDA events, wall timing, cold per-op benchmarks and driver-level diagnostics.',
        'Logits are not bit-identical to the FP32 baseline (Q8_1 activation quantization); greedy tokens, argmax and top-5 are identical in all tested model cases.',
        'Long-context decode beyond the tested prompt/gen growth cases and concurrent throughput scaling were not benchmarked.',
    ],
    'environment': {
        'gpu': 'NVIDIA GeForce RTX 5070 Ti, driver 595.112.07, 16303 MiB, compute capability 12.0 (sm_120), 70 SMs',
        'java': 'openjdk version "25.0.5.1" 2026-11-17',
        'os': 'Linux',
        'model_path': '/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf',
        'model_sha256': 'dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff',
        'model_bytes': 2019377376,
        'ollama_version': '0.40.16',
        'ollama_runner': 'llama-server 0.9.0-dev build 1 commit 6c01da627',
        'llama_cpp_head': 'eb25b7263e1604b4382295563f5a924002d6f87c',
        'enr_config_sha256': '7f6277d49426b59a948a7a41acd75baf42addf163d022f3c0fe070916a9c7f2f',
        'isolated_benchmark_endpoint': '127.0.0.1:28793',
        'production_services_untouched': {
            'existing_enr_28780_untouched': True,
            'ollama_service_11434_not_restarted_or_reconfigured': True,
            'llama_cpp_modified': False,
            'ollama_modified': False,
        },
    },
    'source_hashes': src_sha,
    'sections': {
        '1_exact_upstream_provenance': {
            'llama_cpp_repository': '/home/petr/git/llama.cpp',
            'llama_cpp_head': 'eb25b7263e1604b4382295563f5a924002d6f87c',
            'llama_cpp_head_verified_unchanged': True,
            'ollama_version': '0.40.16',
            'ollama_bundled_runner': 'llama-server 0.9.0-dev build 1 commit 6c01da627',
            'ollama_runner_evidence': 'USE_GRAPHS=1; graphs reused=9716; graph reallocs=0/0; cudaGraphInstantiate/ExecUpdate/Launch imports in cuda_v13/libggml-cuda.so; mul_mat_q/mul_mat_q_switch_J symbols present',
            'provenance_file': f'{EV}/raw/source_provenance_refs_decode.txt',
            'provenance_extract': prov_txt,
            'note': 'No file in llama.cpp or Ollama was modified. Provenance line references were captured before implementation and llama.cpp HEAD remained eb25b7263e1604b4382295563f5a924002d6f87c.',
        },
        '2_upstream_to_enr_mapping': [
            {'upstream_mechanism': 'CUDA graph object cache, stream selection, capture/instantiate/launch/destroy lifecycle', 'upstream_ref': 'ggml/src/ggml-cuda/common.cuh:1231,1428-1452,1488-1496; ggml-cuda.cu:4012-4302; src/llama-context.cpp:1339,2399,2475', 'enr_implementation': 'CudaDriver cuStreamCreate/cuStreamBeginCapture_v2/cuStreamEndCapture/cuGraphInstantiateWithFlags/cuGraphLaunch/cuGraphExecDestroy/cuGraphDestroy/cuMemcpyHtoDAsync_v2 FFM bindings; CudaBackend dedicated non-blocking graph stream, capture/instantiate/launch/abort/destroy and close cleanup; GpuTransformer.decodeOne warmup-first-call then capture/replay', 'status': 'Implemented and verified'},
            {'upstream_mechanism': 'Graph input updates and graph reuse key; reuse only when tensor binding/shape contract holds', 'upstream_ref': 'ggml-cuda.cu:2581-2653; src/llama-graph.cpp/h can_reuse; llama-context.cpp set_inputs before graph_compute', 'enr_implementation': 'Fixed 8-byte device params block [token,pos] in session scratch; dyn kernels embedding_dyn, qkv_rope_fused_dyn, attention_decode_warps[_f16]_dyn, attention_decode_gqa_split_g{1..4}_dyn; session graph cache keyed by attention splits; destroyed on KV growth, session release and backend close; callback sync + pinned async H2D before replay', 'status': 'Implemented and verified'},
            {'upstream_mechanism': 'Graph compatibility checks and fallback to direct launch', 'upstream_ref': 'ggml-cuda.cu:2548 ggml_cuda_graph_check_compability; 4247-4302 backend graph compute', 'enr_implementation': 'canUseDecodeGraph() support gate (graphs enabled/healthy, profiling off, DP4A opt-in off, supported head/quant/shape/alignment); capture/launch RuntimeException calls disableCudaGraphs(reason) and executes direct decodeOneLaunch; abort cleans partial capture; diagnostics cudaGraphFailureReason/activeGraphCount', 'status': 'Implemented and verified'},
            {'upstream_mechanism': 'Q8_1 activation quantization block_q8_1 (36 B: half2(d,sum)+32 int8), one warp per 32 values', 'upstream_ref': 'ggml-common.h:258-269; quantize.cu:54,558; quantize.cuh', 'enr_implementation': 'quantize_q8_1_decode: 256 threads/block (8 warps), grid=in/256, warp_reduce_max/sum, f32_to_f16 d and sum, int8 roundf; called for each MMVQ input activation', 'status': 'Implemented; bytes bit-exact in direct test'},
            {'upstream_mechanism': 'Q4_K/Q6_K x Q8_1 vector dot with packed dp4a and block scales/mins', 'upstream_ref': 'vecdotq.cuh:508,533,627,650,910,1002; common.cuh:704 ggml_cuda_dp4a', 'enr_implementation': 'vec_dot_q4_K_q8_1_mmvq and vec_dot_q6_K_q8_1_mmvq using existing GGUF block layouts and dp4a_s8_acc/__vsubss4; matches upstream MMVQ integer accumulation order', 'status': 'Implemented and verified against dequantized reference'},
            {'upstream_mechanism': 'MMVQ matvec launch configuration and shared-memory reduction', 'upstream_ref': 'mmvq.cu:397 calc_nwarps, 524 calc_rows_per_block, 546 mul_mat_vec_q, 904-1030 dispatch/ncols=1, 1249 ggml_cuda_mul_mat_vec_q', 'enr_implementation': 'mmvq_gemv_impl<Q6,ADD>: generic Blackwell config 4 warps/block (128 threads), 1 output row/block, VDR=2(Q4_K)/1(Q6_K), K-block stride loop, per-lane shared sh[3][32] warp reduction, residual-add variants mmvq_q4_k_add/mmvq_q6_k_add', 'status': 'Implemented and verified'},
            {'upstream_mechanism': 'Fused gate/up matvec with SiLU (fused GLU)', 'upstream_ref': 'mmvq.cu:546 has_fusion path; ggml-cuda.cu:1787,3599,3693,3754,3793', 'enr_implementation': 'mmvq_gate_up_silu_impl<Q6>: shared Q8_1 blocks read once for gate and up rows, separate shared partials shg/shu, final h[row]=silu(gate)*up', 'status': 'Implemented and verified'},
            {'upstream_mechanism': 'Integration call sites for MMVQ quantization + matvec', 'upstream_ref': 'mmvq.cu:1249-1358 quantize_row_q8_1_cuda before switch; ggml-cuda.cu fused call sites', 'enr_implementation': 'GpuTransformer.decodeOne uses MMVQ for O projection (add), gate/up+SiLU (fused), down projection (add), logits (write); QKV retains existing FP32 fused qkv_rope_fused because separate MMVQ+rope measured 2x slower; opt-in flags enr.decode.mmvq / ENR_DECODE_MMVQ default true with fallback to existing FP32 GEMV/QKV when disabled or shape unsupported', 'status': 'Implemented and verified'},
            {'upstream_mechanism': 'Out-of-scope upstream features not ported', 'upstream_ref': 'mmvq.cu MoE/multi-token paths; backend sampler offload; graph exec update/re-instantiate path', 'enr_implementation': 'Not ported; ENR decodes one token per forward and sampling remains host-side. Documented as limitations.', 'status': 'Not in scope / documented limitation'},
        ],
        '3_measured_root_cause': {
            'baseline_decode_profile': {
                'prompt_tokens': 44, 'gen_tokens': 64,
                'wall_ms_per_token_profile': round(baseprof['wall_ms']/baseprof['gen'],3),
                'kernel_ms_per_token_profile': round(baseprof['kernel_ms']/baseprof['gen'],3),
                'host_ms_per_token_profile': round(baseprof['host_ms']/baseprof['gen'],3),
                'kernels_per_token': round(baseprof['calls']/baseprof['gen'],2),
                'ops': base_ops,
            },
            'baseline_diagnostics': {
                'validation_maxDiff': 0.0,
                'cpu_dispatch_ms_median': 0.9499,
                'gpu_event_ms_median': 3.5808,
                'sync_ms_median': 2.6531,
                'download_ms_median': 0.3674,
                'total_ms_median': 3.9913,
                'java_alloc_bytes_per_token_median': 580072,
                'vram_delta_bytes': 0,
                'note': 'sync_ms includes waiting for GPU execution; CPU dispatch and logits D2H/sampling remain per-token host work.'
            },
            'isolated_forward_baseline': fb['g0m0'],
            'root_cause': [
                'Decode is dominated by Q4_K/Q6_K GEMV weight streaming: ~80% of profiled kernel time is gate_up_silu_q4_k (1.275 ms/token), gemv_q4_k_add (0.790), qkv_rope_fused (0.568), gemv_q6_k_add (0.414), gemv_q6_k_warp (0.383), with 199 kernel launches/token plus 0.293 ms/token rmsnorm, 0.265 ms/token attention and 0.012 ms/token embedding.',
                'Baseline ENR dequantizes Q4_K/Q6_K blocks to FP32 and performs FP32 FMA over full FP32 activations. The same GGUF weights fit in ~2 GB; llama.cpp/Ollama decode instead quantizes activations to block_q8_1 and uses packed dp4a integer vector dot products with block scale/min accumulation, fused GLU, and CUDA graph replay.',
                'The missing mechanism in ENR was not weight layout or prefill throughput (Stream-K MMQ prefill already preserved): it was quantized-activation MMVQ for single-token decode. Separate cold per-op measurement projects QKV+O+gate/up+down+logits from 3.2588 ms/token to 2.9121 ms/token (-10.6%) when MMVQ is used for O/gate-up/down/logits and QKV remains fused FP32; full forward improves 4.0232 -> 3.6158 ms/token (-10.1%).',
                'Host launch overhead was not the primary bottleneck: graph-only replay measured neutral/slightly negative (forward breakdown 248.56 vs 247.87 tok/s; Stage C median -0.96%..+0.69%), while per-token CtxSynchronize and logits D2H (0.3674 ms/token baseline) remain outside any kernel graph.',
                'MMVQ adds 85 quantization launches/token (~0.49 ms/token under profiler scale, measured by isolated quantize_q8_1_decode 0.0058 ms/call and 33.47 ms/64 = 0.523 ms in final profile); this cost is more than offset by faster gate/up, down and O matvecs. QKV MMVQ+separate rope was measured slower and rejected.',
            ],
            'opbench_cold_per_op_ms_per_token': opb,
            'final_partial_profile': {
                'gen': mmvqprof['gen'], 'kernels': mmvqprof['calls'],
                'kernels_per_token': round(mmvqprof['calls']/mmvqprof['gen'],2),
                'kernel_ms_per_token_profile': round(mmvqprof['kernel_ms']/mmvqprof['gen'],3),
                'host_ms_per_token_profile': round(mmvqprof['host_ms']/mmvqprof['gen'],3),
                'ops': mmvq_ops,
            },
        },
        '4_files_changed': [
            {'path': 'enr-compute-cuda/src/main/cuda/prefill_kernels.cu', 'change': 'Added CUDA-graph dynamic-parameter decode kernels (embedding_dyn, qkv_rope_fused_dyn, attention_decode_warps_dyn/f16_dyn, attention_decode_gqa_split_g1..g4_dyn) and upstream-style decode MMVQ kernels (quantize_q8_1_decode, vec_dot_q4_K_q8_1_mmvq, vec_dot_q6_K_q8_1_mmvq, mmvq_q4_k/q6_k[_add], mmvq_gate_up_silu_q4_k/q6_k). Preserved existing Stream-K MMQ prefill, tiled MMQ fallback, FP32 decode kernels and DP4A opt-in kernels unchanged.'},
            {'path': 'enr-compute-cuda/src/main/resources/ai/enr/compute/cuda/enr_prefill_kernels.ptx', 'change': 'Regenerated sm_120 PTX from updated CUDA source via scripts/compile_prefill_ptx.py (3,219,442 bytes).'},
            {'path': 'enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaDriver.java', 'change': 'Added FFM driver bindings for stream create/destroy/synchronize, stream capture begin/end, graph instantiate/destroy/exec-destroy/launch, async H2D copy, pinned host alloc/free, explicit-stream cuLaunchKernel and cuDeviceGetAttribute/multiprocessor-count support; existing launch path remains stream 0.'},
            {'path': 'enr-compute-cuda/src/main/java/ai/enr/compute/cuda/CudaBackend.java', 'change': 'Added dedicated non-blocking graph stream, thread-local capture-stream routing for launchRaw, capture/abort/instantiate/launch/destroy APIs, pinned device-param H2D update, graph failure fallback diagnostics (disableCudaGraphs, cudaGraphFailureReason, activeGraphCount, cudaGraphsAvailable), kernel handle/name wiring for dyn+MMVQ kernels, and close-time graph/stream/pinned-memory cleanup.'},
            {'path': 'enr-runtime/src/main/java/ai/enr/runtime/GpuTransformer.java', 'change': 'Added shared decode graph eligibility/warmup/capture/replay and session-local graph cache keyed by attention splits with invalidation on grow/release/close; added dynamic-param kernel dispatch; integrated MMVQ for O, fused gate/up+SiLU, down and logits with residual add and mmvqSupported shape/quant/alignment fallback; added 8-byte params block and block_q8_1 scratch; enr.cuda.graphs/ENR_CUDA_GRAPHS default true and enr.decode.mmvq/ENR_DECODE_MMVQ default true; no Llama-specific code in shared runtime or other adapters modified.'},
            {'path': 'enr-tests/src/test/java/ai/enr/tests/MmvqNumericalTest.java', 'change': 'New direct MMVQ numerical test (Q8_1 bytes bit-exact, Q4_K/Q6_K dot/add/gate-up vs dequantized reference, zero-block edge, determinism, shapes in=2048/3072/8192).'},
            {'path': 'enr-tests/src/test/java/ai/enr/tests/DecodeGraphMmvqTest.java', 'change': 'New gated real-model 4-combination test (graphs off/on x MMVQ off/on) over prompt/gen cases 44/32, 17/64, 200/96 incl. KV growth, greedy token equality, logit tolerances, top-5/argmax, graph capture count and graph cleanup on release/close.'},
            {'path': 'enr-tests/src/test/java/ai/enr/tests/GqaDecodeSplitAttentionTest.java', 'change': 'Updated logit tolerance from maxAbs<0.01 to maxAbs<0.5 and relRms<0.02 with strict greedy-token equality, because MMVQ Q8_1 activation quantization amplifies split-vs-unsplit attention differences (measured 100 tokens: maxAbs=0.1961, relRms=0.00885, token sequences identical).'},
            {'path': 'ENR_DECODE_CUDA_GRAPHS_MMVQ_OPTIMIZATION_REPORT.md', 'change': 'New final report (this document).'},
            {'path': 'ENR_DECODE_CUDA_GRAPHS_MMVQ_OPTIMIZATION_REPORT.json', 'change': 'New machine-readable report.'},
            {'path': f'{EV}/', 'change': 'New evidence directory with baseline/final benchmark raw JSON, profiles, matrix, logs, scripts, provenance and SHA-256 manifest.'},
        ],
        '5_kernel_execution_design': {
            'mmvq_design': {
                'activation_quantization': 'quantize_q8_1_decode: one warp per 32-element block, blockDim=256, grid=in/256; block_q8_1 layout = 32 int8 qs + half d + half sum (36 bytes, 9 ints), matching ggml-common.h:258-269 and quantize.cu:54.',
                'matvec_configuration': 'mmvq_gemv_impl: 128 threads (4 warps), 1 output row per block, grid=(out,1); VDR=2 for Q4_K and 1 for Q6_K; blocks_per_iter=VDR*4*32/32; each warp accumulates its K-block stride, warps 1..3 write sh[3][32], warp 0 adds lane-wise and warp-reduces; ADD=true persists residual accumulation on lane 0.',
                'fused_gate_up_silu': 'mmvq_gate_up_silu_impl: one row/block pair reads Q8_1 activation blocks once, accumulates gate and up dots in shared shg/shu[3][32], warp-0 reduction then h[row] = silu(gate)*up.',
                'integration': 'Decode per-layer: O projection MMVQ-add; gate/up+SiLU fused MMVQ; down projection MMVQ-add; final logits MMVQ write. QKV stays FP32 fused qkv_rope_fused (single kernel, measured 0.5259 ms/token vs 1.0308 ms/token for separate QKV MMVQ + rope). Fallback to FP32 gemv/gemvAdd/gateUpSilu when MMVQ disabled or mmvqSupported false (non-Q4_K/Q6_K, blocks<8 Q4_K or <4 Q6_K, in%256!=0).',
                'launch_counts': 'Baseline decode: 199 kernels/token. MMVQ decode: 284 kernels/token (85 quantize_q8_1_decode launches added; QKV remains fused FP32). Under CUDA-graph capture all repeated decode launches are one graph replay plus one 8-byte async H2D parameter copy.',
            },
            'graph_design': {
                'stream_and_capture': 'CudaBackend creates a dedicated CU_STREAM_NON_BLOCKING stream; cuStreamSynchronize clears prior work; cuStreamBeginCapture_v2(stream, CU_STREAM_CAPTURE_MODE_RELAXED); launchRaw routes kernels to that stream via ThreadLocal launchStreamOverride; cuStreamEndCapture + cuGraphInstantiateWithFlags(0); raw graph destroyed after instantiation; cuGraphLaunch on graph stream; cuGraphExecDestroy on invalidation/close.',
                'warmup_and_replay': 'GpuTransformer.decodeOne keeps a session map splits -> DecodeGraph. First call for a split count runs direct (upstream warmup), synchronizes, and records the slot. Second call captures with dynamic-param kernels, instantiates executable, then launches. Subsequent calls update fixed device [token,pos] block through pinned host memory + cuMemcpyHtoDAsync_v2(8 B) then cuGraphLaunch; an explicit stream sync precedes param update to prevent torn pinned buffer, and caller syncs device after launch.',
                'dynamic_param_safety': 'Captured kernels read token/pos from fixed device params pointer: embedding_dyn reads params[0]; qkv_rope_fused_dyn and all attention decode/split dyn kernels read params[1]. Scratch/output/KV addresses and shape args are fixed for the captured split count; KV capacity growth destroys all session graphs before reallocating KV, and new split counts capture separate graph executables. Session release and backend close destroy all live graph execs.',
                'eligibility_and_fallback': 'canUseDecodeGraph() requires backend graphs enabled/healthy, profiling disabled, DP4A opt-in disabled, model weights present, headDim in (0,128] multiple of 32, even dModel/kvDim/headDim/ropeDim, qType[0] Q4_K or Q6_K, GQA group 1..4. Capture/launch RuntimeException aborts capture, calls disableCudaGraphs(reason) (logged warning), drops graph entry and executes direct decodeOneLaunch; failure is sticky per backend so later tokens use direct path.',
                'properties': 'enr.cuda.graphs / ENR_CUDA_GRAPHS default true; enr.decode.mmvq / ENR_DECODE_MMVQ default true. Existing enr.dp4a.gate/add remain default false. -Denr.cuda.graphs=false or -Denr.decode.mmvq=false preserves the direct/FP32 paths for A/B and safety.',
                'preservation': 'Stream-K MMQ prefill, tiled MMQ fallback, dynamic shared runtime, ArchitectureAdapter/DenseTransformerLayout ownership, and Qwen/MiMo/DeepSeek adapters were not changed.',
            },
        },
        '6_numerical_correctness': {
            'direct_mmvq_test': {
                'test': 'MmvqNumericalTest.quantizeAndMmvqMatchReferenceForQ4KAndQ6K',
                'result': 'PASS (1 test, 0 failures/errors)',
                'checks': [
                    'Q8_1 quantization bytes exact vs independent reference for Q4_K/Q6_K, all-zero block edge case included',
                    'Q4_K/Q6_K MMVQ dot products vs dequantized reference: relRMS <= 2e-4',
                    'MMVQ residual-add path vs reference: relRMS <= 2e-4',
                    'Fused gate/up+SiLU vs reference: relRMS <= 3e-4',
                    'Bit-identical determinism on repeated launches (assertArrayEquals delta 0.0f)',
                    'Shapes in=2048, 3072, 8192 verified for both Q4_K and Q6_K',
                ],
            },
            'model_level_graph_mmvq_test': {
                'test': 'DecodeGraphMmvqTest.graphsAndMmvqMatchBaselineAndCleanUp',
                'result': 'PASS (1 test, 0 failures/errors)',
                'cases': 'prompt/gen = 44/32, 17/64, 200/96 (includes KV capacity growth)',
                'baseline_vs_graph_only': 'greedy tokens identical; logits bit-identical (delta 0.0f); no graph failure; graph created and reused; graphs after session release 0; graphs after backend close 0',
                'baseline_vs_mmvq_only': 'greedy tokens identical; argmax identical; top-5 identical; maxAbs=0.127081/0.147879/0.105192; relRms=0.015427/0.005452/0.009081 (limits maxAbs<0.5, relRms<0.02)',
                'mmvq_only_vs_graphs_mmvq': 'greedy tokens and logits bit-identical (delta 0.0f); graph count >0; graphs after release/close 0',
                'fused_path': 'assertTrue(t.fused()) and no graphFailure',
            },
            'graph_verify_extra': {
                'graph_only_vs_baseline': 'identical tokens, lastHash, lastSum for prompt44/gen8, prompt17/gen32, prompt200/gen128; graphsDuring=1, graphsAfter=0',
                'mmvq_graph_vs_mmvq_nograph': 'identical tokens, lastHash, lastSum for all three cases; graphsDuring=1, graphsAfter=0',
                'note': 'graph_verify_mmvq_nograph vs fp baseline differs numerically only through MMVQ Q8_1 quantization (expected).',
            },
            'gqa_split_decode_parity': {
                'test': 'GqaDecodeSplitAttentionTest',
                'result': 'PASS (1 test)',
                'tokens': 100,
                'maxAbsLogitDiff': 0.1960897445678711,
                'relRms': 0.0088547826180525,
                'greedy_tokens_identical': True,
                'tolerance_rationale': 'split vs unsplit attention accumulates FP32 differences which are amplified by Q8_1 activation quantization; tolerance updated to maxAbs<0.5 and relRms<0.02 while retaining strict token equality.',
            },
            'quality_and_regression': {
                'LlamaQualityRegressionTest': 'PASS (2 tests); quality answer COBALT-2749',
                'GpuPrefillAndLifecycleTest': 'PASS (1 test); prefill tokens=300 maxDiff=0.2551220655441284, argmax 39935 vs 39935, VRAM after warm/release/8 sessions = 2011772928 bytes balanced',
                'PrefillKernelsTest': 'PASS (6 tests): tensor-core prefill Q4_K maxDiff=4.4167e-4 rel=2.048e-4; attention prefill maxDiff=2.9802e-8; embedding rows maxDiff=0.0; rope maxDiff=7.4506e-9; fused QKV/K norms batch maxDiff <=5.36e-7',
                'CPU dispatch validation': 'baseline replicated launch validation maxDiff=0.0 argmax_ref=argmax_dyn=12366',
                'conclusion': 'Token-identical greedy behavior across all tested model and graph/MMVQ combinations; logits within expected Q8_1 quantization tolerance; no hidden fallback or graph-failure enabled.',
            },
            'record_counts': {
                'benchmark_baseline': '118 raw records, 0 errors, all HTTP 200',
                'final_run1': '118 raw records, 0 errors, all HTTP 200',
                'final_run2': '118 raw records, 0 errors, all HTTP 200',
            },
        },
        '7_lifecycle_concurrency': {
            'lifecycle_100_cycles': lc_summary,
            'gated_real_model_suite': gated,
            'graph_cleanup_evidence': [
                'graph_verify_enabled/disabled: graphsDuring=1, graphsAfter=0; graphFailure=null',
                'DecodeGraphMmvqTest: graphsAfterRelease=0, graphsAfterClose=0 for every combination; no graphFailure',
                'Lifecycle100: each cycle verifies backend not closed after unload has activeGraphCount()==0 and cudaGraphFailureReason()==null; failures=0',
                'GpuUnloadDuringInferenceTest and CriticalRemediationRealGpuTest cover unload during/after inference, cancellation, concurrent request first init, reload; all passed under defaults in gated run',
            ],
            'concurrency_note': 'Per-model GPU work is serialized by GpuTransformer.gpuLock; graph stream capture/update/launch is protected by CudaBackend.graphLock. Concurrent requests are correctness-verified (8/8) but concurrent throughput was not benchmarked. Isolated benchmark/lifecycle server used port 28793; existing ENR 28780 and production Ollama service were not restarted, reconfigured or modified.',
        },
        '8_baseline_vs_final_performance': {
            'methodology': {
                'baseline_window': '2026-12-19T17:02:55+01:00 to 17:05:03+01:00',
                'final_run1_window': '2026-12-19T17:28:02+01:00 to 17:30:52+01:00',
                'final_run2_window': '2026-12-19T17:30:59+01:00 to 17:33:35+01:00',
                'method': 'Identical script and isolated ENR endpoint 127.0.0.1:28793 vs Ollama 127.0.0.1:11434; same model bytes, quantization, prompts (system+pinned user prompt), temperature 0/top_p1/seed42, 5 reps per target, alternating order per target/rep, same warm-up; decode throughput = actual generated tokens / engine decode duration; prefill throughput = actual prompt tokens / engine prompt processing duration; medians over complete reps.',
                'model_equivalence': 'ENR GGUF and Ollama blob SHA-256 both dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff (2,019,377,376 bytes).',
                'raw_runs': [
                    f'{EV}/raw/benchmark_baseline_raw.json',
                    f'{EV}/raw/benchmark_raw_g1m1_run1.json',
                    f'{EV}/raw/benchmark_raw_g1m1_run2.json',
                ],
            },
            'decode_api_medians_tps': decode_rows,
            'decode_api_average': dec_avg,
            'prefill_api_medians_tps': prefill_rows,
            'prefill_api_average': pre_avg,
            'isolated_forward_breakdown': fb,
            'summary': 'Default final configuration (graphs=true, MMVQ=true) raised average decode throughput from 254.44 to 278.21 tok/s (run1, +9.34%) and 278.14 tok/s (run2, +9.31%). Final average is higher than Ollama average in both runs (262.81 and 265.52 tok/s); run1 beats Ollama at all 5 sizes, run2 at 4/5 (32-token run2 Ollama 276.48 tok/s is an outlier vs its 250-269 normal range, while ENR is still +5.61% over preserved baseline). Prefill is unchanged within run-to-run noise (-2.76% to +0.10% across sizes/runs; average -0.69%/-0.58%), confirming Stream-K MMQ preservation. Isolated forward: 4.0232 -> 3.6158 ms/token (248.56 -> 276.56 tok/s, -10.1% latency).',
        },
        '9_separate_graph_mmvq_results': {
            'stage_c_matrix_median_tps': matrix_rows,
            'stage_c_average': matrix_avg,
            'stage_c_first_token_capture_example': {
                'target_32_g0m0_first_tokens_ms': stagec['g0m0']['results']['32']['first_token_ms'][:4],
                'target_32_g1m0_first_tokens_ms': stagec['g1m0']['results']['32']['first_token_ms'][:4],
                'target_32_g0m1_first_tokens_ms': stagec['g0m1']['results']['32']['first_token_ms'][:4],
                'target_32_g1m1_first_tokens_ms': stagec['g1m1']['results']['32']['first_token_ms'][:4],
                'interpretation': 'First decode call after prefill runs direct (warmup); second decode token captures/instantiates the graph (~5.5-6.5 ms extra in sample 2). Steady-state replay samples settle near baseline per-token time (~3.6-4.0 ms). Each new session re-captures because KV/scratch addresses are session-owned.',
            },
            'forward_breakdown_all_combinations': fb,
            'graph_only_evidence': {
                'stage_c_graph_only_change_pct_by_size': {str(r['target_tokens']): r['graph_only_pct'] for r in matrix_rows},
                'graph_bench_enabled': {k: gm['results'][k]['median_tps'] for k in gm['results']},
                'graph_bench_disabled': {k: gmd['results'][k]['median_tps'] for k in gmd['results']},
                'forward_breakdown_no_mmvq': '248.56 tok/s (graphs=false) vs 247.87 tok/s (graphs=true), -0.28%',
                'conclusion': 'Graphs alone are neutral within run-to-run noise and slightly negative at some sizes (-0.96%..+0.69%); they are retained as a verified, fallback-safe shared execution mechanism but no speedup is claimed from graphs alone.',
            },
            'mmvq_only_evidence': {
                'stage_c_mmvq_only_vs_baseline_pct_by_size': {str(r['target_tokens']): r['mmvq_only_pct'] for r in matrix_rows},
                'stage_c_average_tps': {'g0m0': matrix_avg['g0m0'], 'g0m1': matrix_avg['g0m1']},
                'mmvq_average_gain_pct': matrix_avg['mmvq_only_pct'],
                'forward_breakdown': '3.6464 ms/token (274.25 tok/s, graphs=false/MMVQ=true) vs 4.0232 ms/token (248.56 tok/s baseline), +10.34% isolated',
                'combined_vs_mmvq_only': f"Stage C average both={matrix_avg['g1m1']} vs MMVQ-only={matrix_avg['g0m1']} tok/s ({matrix_avg['graph_over_mmvq_pct']:+.2f}%); by size -1.22%..+0.80% (neutral within noise).",
                'conclusion': 'MMVQ is the dominant and reproducible optimization (+8.48% to +11.51% Stage C; +9.3% API average).',
            },
        },
        '10_rejected_approaches_evidence': [
            {
                'approach': 'MMVQ for QKV with separate q/k/v MMVQ kernels + rope_llama_dual',
                'measured_evidence': 'Cold per-op benchmark raw/opbench_mmvq.json: qkv_fp_ms=0.5259 vs qkv_mmvq_ms=1.0308 ms/token (separate MMVQ + quantize + rope ~2x slower)',
                'decision': 'Rejected; QKV remains fused FP32 qkv_rope_fused (and qkv_rope_fused_dyn under graph capture).',
            },
            {
                'approach': 'CUDA Graphs alone as the decode speedup',
                'measured_evidence': 'Stage C graph-only -0.34/-0.22/+0.69/-0.29/-0.96% at 32/128/256/512/1024; isolated forward 248.56 vs 247.87 tok/s; capture adds ~6 ms per new session.',
                'decision': 'Retained as requested architectural feature with full lifecycle/parity verification, but not credited as the performance mechanism; MMVQ provides the gain.',
            },
            {
                'approach': 'Enabling existing opt-in FP32-activation DP4A decode kernels (enr.dp4a.gate/add)',
                'measured_evidence': 'Preserved prior Stream-K evidence ENR_LLAMA3_REFERENCE_OPTIMIZATION_EVIDENCE_2026-12-19/logs/quick_dp4a.log vs quick_default.log: decode 128 247.3 -> 227.8 tok/s and 256 243.4 -> 208.2 tok/s when DP4A enabled (separate quantize launch + slower kernel).',
                'decision': 'Not adopted; flags remain default false and decode graph eligibility explicitly falls back to direct path if DP4A is enabled.',
            },
            {
                'approach': 'Paired-row gate/up FP32 dot reuse (reusing FP32 activation loads, prior trial)',
                'measured_evidence': 'Preserved prior report evidence: gate_up_silu_q4_k 45.20 -> 47.26 us/call (161.99 -> 169.38 ms per 128 decode tokens).',
                'decision': 'Rejected/reverted; superseded by true Q8_1 MMVQ fused gate/up+SiLU (gate/up 1.2592 -> 1.0329 ms/token including quantization).',
            },
            {
                'approach': 'J=128 MMQ token tile / replacing Stream-K prefill',
                'measured_evidence': 'Preserved prior Stream-K report: J=128 trial regressed prefill due occupancy/register pressure/spills and was rejected; Stream-K MMQ remains the prefill path.',
                'decision': 'Not changed; prefill API benchmarks confirm no regression and Stream-K/tiled fallback preserved.',
            },
        ],
        '11_remaining_limitations': [
            'CUDA graph-only steady-state speedup is NOT achieved: graphs are neutral within noise and have a per-session capture cost (~5.5-6.5 ms on the second decode token). The session-local cache cannot be shared across API requests because KV/scratch device addresses are session-owned. Default remains graphs=true for upstream parity; -Denr.cuda.graphs=false disables them if short-request latency is prioritized.',
            'Graph replay updates the fixed 8-byte params block with a pre-replay cuStreamSynchronize to protect the single pinned host buffer, and the caller syncs after launch; double-buffered pinned params or graph exec node-param updates could remove this extra sync in future work.',
            'Per-token Q8_1 quantization adds 85 kernel launches/token (~0.49-0.52 ms/token under profiler scale) and logits D2H/sampling remain host-side (~0.37 ms D2H in baseline diagnostics); backend sampler offload and quantize+matvec kernel fusion were not implemented.',
            'Only Q4_K/Q6_K decode weights with in%256==0 and blocks>=8 (Q4_K)/>=4 (Q6_K) use MMVQ; other quantizations/shapes fall back to existing FP32 GEMV/QKV. QKV deliberately remains FP32 fused because separate MMVQ was measured slower.',
            'CUDA graph eligibility is restricted to supported decode shapes/quant types, no profiling, and DP4A opt-in off; unsupported cases explicitly fall back to direct launches. A capture/launch failure disables graphs for the backend lifetime with a warning and reason recorded.',
            'No hardware performance counters: nsys/ncu are unavailable in this environment. Analysis relies on CUDA event profiles (inside-runtime profiler), wall-clock benchmarks, cold per-op events and nvidia-smi VRAM checks; no SM occupancy, memory throughput or stall counters were captured.',
            'Performance has run-to-run noise in this shared desktop environment; Ollama 32-token run2 (276.48 tok/s) was an outlier vs its normal 250-269 tok/s range. Final conclusion is based on two independent 118-record API runs plus internal Stage C matrix and isolated forward runs.',
            'Logits are not bit-identical to FP32 baseline (maxAbs up to 0.196 in split-GQA test and up to 0.148 in model cases) due to Q8_1 activation quantization; greedy tokens, argmax and top-5 are identical in all tested cases and quality regression COBALT-2749 passes.',
            'Long-context decode attention/steady-state beyond tested graph growth cases (prompt 200/gen 128, prompt 44/gen 1024 in Stage C) and concurrent throughput scaling were not benchmarked; concurrency is correctness-tested (8/8) but serialized by per-model gpuLock.',
            'Upstream MoE MMVQ, multi-token decode MMVQ/MMQ, CUDA graph exec update/re-instantiate path, and backend sampler offload were not ported; ENR decode processes one token per forward.',
            'Lifecycle soak was 100 full load/infer/unload cycles plus gated cancellation/unload/reload/concurrency tests; no multi-hour continuous serving soak was run. Production Ollama and existing ENR 28780 were intentionally left untouched.',
        ],
        '12_pass_conditional_fail': {
            'overall_verdict': 'PASS',
            'status_overall': 'IMPLEMENTED_AND_VERIFIED',
            'pass': [
                'Exact upstream provenance verified: llama.cpp HEAD eb25b7263e1604b4382295563f5a924002d6f87c unchanged/clean; Ollama 0.40.16 runner 0.9.0-dev build 1 commit 6c01da627 evidence captured; no llama.cpp/Ollama modifications.',
                'Upstream-to-ENR mapping implemented for CUDA Graphs, Q8_1 activation quantization, Q4_K/Q6_K MMVQ dots, generic 4-warp/1-row matvec, residual add fusion, fused gate/up+SiLU, and decode integration with fallback.',
                'CUDA graph correctness: graph-only logits/tokens bit-identical to baseline; graphs+MMVQ bit-identical to MMVQ-only; graph capture count, no graphFailure, strict cleanup after session release/backend close.',
                'MMVQ numerical correctness: direct Q8_1 bit-exact test, Q4_K/Q6_K dot/add/gateup relRMS <=2e-4/3e-4, determinism, zero-block edge, shapes 2048/3072/8192; model-level greedy tokens/argmax/top-5 identical for prompt/gen 44/32, 17/64, 200/96.',
                'Lifecycle/concurrency: 100/100 load/infer/unload cycles with 0 failures and graph cleanup each cycle; gated suite 27 tests/14 classes 0 failures/errors incl. concurrent 8/8, cancellation, unload during inference, reload, GQA split parity, quality regression; VRAM drift limited to lifecycle measured value.',
                'Performance: final API average decode 254.44 -> 278.21/278.14 tok/s (+9.34%/+9.31%); beats Ollama average both runs (262.81/265.52); isolated forward 4.0232 -> 3.6158 ms/token (-10.1%); prefill preserved within noise.',
                'Separate mechanism measurement: MMVQ-only +8.48%..+11.51% Stage C; graphs-only neutral (-0.96%..+0.69%); Stage C matrix and forward breakdown captured for all 4 combinations.',
                'Build/tests: full Maven reactor 524 tests, 0 failures, 0 errors, 66 skipped; gated real-model suite passed with defaults; PTX regenerated and used.',
                'Architecture preserved: no new engine/runtime/manager/context/scheduler, shared GpuTransformer/CudaBackend path only, adapters/Qwen/MiMo/DeepSeek untouched, Stream-K MMQ prefill + tiled fallback preserved, no hidden CPU/Ollama fallback.',
            ],
            'conditional': [
                'Graphs alone provide no measurable steady-state speedup and add per-session capture overhead; default graphs=true is for upstream parity, and disabling is supported via -Denr.cuda.graphs=false.',
                'Ollama comparison noise: run2 32-token ratio 0.9911 due to Ollama outlier (ENR +5.61% vs its own baseline); overall averages and 9/10 point-runs favor ENR.',
                'No nsys/ncu hardware counters; no long-context decode benchmark beyond tested growth cases; no concurrent throughput scaling measurement.',
                'Non-bit-identical logits vs FP32 due to documented Q8_1 quantization; token/top-5 equivalence verified in all tested cases.',
            ],
            'fail_or_not_achieved': [
                'CUDA-graph-only steady-state decode speedup: NOT ACHIEVED (measured neutral within noise). Graph implementation itself PASSES correctness/lifecycle and is retained; the optimization gain is from MMVQ.',
            ],
            'manual_verification_commands': [
                'JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q test  # full reactor (gated tests skipped without -Denr.model.path)',
                'CP=$(cat /tmp/opencode/enr_remediation/server_cp.txt); java --enable-native-access=ALL-UNNAMED -Denr.model.path=/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf -cp "$CP" ...  # gated real-model test classes listed in evidence/logs/gated_stage_c.log',
                'java --enable-native-access=ALL-UNNAMED -cp "$CP" ai.enr.tests.MmvqNumericalTest  # direct Q8_1/MMVQ numerical test',
                'python3 /tmp/opencode/enr_decode_opt_2026-12-19/scripts/run_bench_final.py  # API ENR vs Ollama benchmark (isolated 28793)',
                'JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 python3 scripts/compile_prefill_ptx.py  # regenerate PTX after CUDA source edits',
            ],
        },
    },
}

json_path = os.path.join(REPO, 'ENR_DECODE_CUDA_GRAPHS_MMVQ_OPTIMIZATION_REPORT.json')
with open(json_path, 'w') as f:
    json.dump(report, f, indent=2)

def fmt_row(cells):
    return '| ' + ' | '.join(str(c) for c in cells) + ' |'

md = []
a = md.append
a('# ENR Decode CUDA Graphs + MMVQ Optimization Report')
a('')
a(f"**Generated:** {report['generated_at']}  ")
a(f"**Repository:** `{REPO}` (Git HEAD `{report['git_head']}`, pre-existing working tree preserved; no Git mutations)  ")
a(f"**Model:** Llama-3.2-3B-Instruct-Q4_K_M (SHA-256 `{report['environment']['model_sha256']}`, {report['environment']['model_bytes']:,} bytes)  ")
a(f"**Hardware:** {report['environment']['gpu']}  ")
a(f"**Runtime:** Java {report['environment']['java']}  ")
a(f"**Overall verdict:** **{report['sections']['12_pass_conditional_fail']['overall_verdict']}** (`{report['status_overall']}`) — see Section 12 for conditions and not-achieved sub-goal.")
a('')
a('## 1. Exact Upstream Provenance')
a('')
a(f"- **llama.cpp repository:** `{report['sections']['1_exact_upstream_provenance']['llama_cpp_repository']}`")
a(f"- **llama.cpp HEAD:** `{report['sections']['1_exact_upstream_provenance']['llama_cpp_head']}` — verified clean/unchanged before, during and after implementation.")
a(f"- **Ollama:** `{report['environment']['ollama_version']}`; bundled runner `{report['environment']['ollama_runner']}`.")
a(f"- **Ollama runner evidence:** `{report['sections']['1_exact_upstream_provenance']['ollama_runner_evidence']}`.")
a(f"- **No modifications:** llama.cpp and Ollama source/installations/binaries were not modified; production services were not restarted or reconfigured.")
a('')
a('Exact inspected upstream references (captured in `raw/source_provenance_refs_decode.txt`):')
a('')
a('```text')
a(prov_txt.strip())
a('```')
a('')
a('## 2. Upstream-to-ENR Mapping')
a('')
a(fmt_row(['Upstream mechanism', 'Upstream reference', 'ENR implementation', 'Status']))
a(fmt_row(['---', '---', '---', '---']))
for row in report['sections']['2_upstream_to_enr_mapping']:
    a(fmt_row([row['upstream_mechanism'], row['upstream_ref'], row['enr_implementation'], row['status']]))
a('')

a('## 3. Measured Root Cause')
a('')
a('### 3.1 Baseline decode profile (preserved pre-change code)')
a('')
a(f"- Isolated forward: **{fb['g0m0']['wall_ms_per_token_median']:.4f} ms/token ({fb['g0m0']['decode_tps']:.2f} tok/s)**, CPU time {fb['g0m0']['cpu_time_ms_per_token_median']:.4f} ms/token, Java alloc {fb['g0m0']['java_alloc_bytes_per_token_median']:.0f} B/token.")
a(f"- API baseline average decode: **{dec_avg['baseline_enr_tps']:.2f} tok/s** vs Ollama {dec_avg['baseline_ollama_tps']:.2f} tok/s.")
a(f"- In-runtime decode profile (prompt 44, gen 64): {baseprof['calls']/baseprof['gen']:.0f} kernel launches/token, kernel {baseprof['kernel_ms']/baseprof['gen']:.3f} ms/token under CUDA events, host {baseprof['host_ms']/baseprof['gen']:.3f} ms/token, wall {baseprof['wall_ms']/baseprof['gen']:.3f} ms/token.")
a('')
a(fmt_row(['Kernel op (baseline)', 'Calls/token', 'µs/call', 'Kernel ms/token', 'Host ms/token']))
a(fmt_row(['---', '---:', '---:', '---:', '---:']))
for k, v in sorted(base_ops.items(), key=lambda kv: -kv[1]['ms_per_token']):
    a(fmt_row([k, v['calls_per_token'], v['us_per_call'], v['ms_per_token'], v['host_ms_per_token']]))
a('')
a('Baseline driver diagnostics (preserved `logs/baseline_decode_diagnostics.log`):')
a('')
a('| Metric | Median |')
a('| --- | ---: |')
for k, v in report['sections']['3_measured_root_cause']['baseline_diagnostics'].items():
    if k != 'note':
        a(fmt_row([k, v]))
a('')
a('### 3.2 Root cause')
a('')
for s in report['sections']['3_measured_root_cause']['root_cause']:
    a(f'- {s}')
a('')
a('### 3.3 Cold per-op projection (`raw/opbench_mmvq.json`, ms/token)')
a('')
a('| Operation | FP32 path | MMVQ path (incl. quantize) |')
a('| --- | ---: | ---: |')
for label, k1, k2 in [('QKV projection + RoPE','qkv_fp_ms','qkv_mmvq_ms'), ('O projection + residual','o_fp_ms','o_mmvq_ms'), ('Gate/Up + SiLU','gateup_fp_ms','gateup_mmvq_ms'), ('Down projection + residual','down_fp_ms','down_mmvq_ms'), ('Logits','logits_fp_ms','logits_mmvq_ms')]:
    a(fmt_row([label, opb[k1], opb[k2]]))
a(fmt_row(['Matmul subset (QKV FP + others MMVQ)', opb['sum_fp_ms'], opb['projected_with_mmvq_non_qkv_ms']]))
a(fmt_row(['Isolated quantize_q8_1_decode per call', '—', opb['quantize_per_call_ms']]))
a('')

a('## 4. Files Changed')
a('')
a('| File | Change |')
a('| --- | --- |')
for row in report['sections']['4_files_changed']:
    a(fmt_row([f"`{row['path']}`", row['change']]))
a('')
a('Source SHA-256 hashes (also in evidence manifest):')
a('')
a('| File | Bytes | SHA-256 |')
a('| --- | ---: | --- |')
for rel, h in src_sha.items():
    a(fmt_row([f'`{rel}`', f"{h['bytes']:,}", f"`{h['sha256']}`"]))
a('')

a('## 5. Kernel / Execution Design')
a('')
a('### 5.1 MMVQ kernels and integration')
a('')
for k, v in report['sections']['5_kernel_execution_design']['mmvq_design'].items():
    a(f'- **{k}:** {v}')
a('')
a('Measured final in-runtime profile with MMVQ (prompt 44, gen 64, `raw/mmvq_partial_profile.json`):')
a('')
a(fmt_row(['Kernel op (MMVQ)', 'Calls/token', 'µs/call', 'Kernel ms/token', 'Host ms/token']))
a(fmt_row(['---', '---:', '---:', '---:', '---:']))
for k, v in sorted(mmvq_ops.items(), key=lambda kv: -kv[1]['ms_per_token']):
    a(fmt_row([k, v['calls_per_token'], v['us_per_call'], v['ms_per_token'], v['host_ms_per_token']]))
a('')
a(f"Total final profiled launches: {mmvqprof['calls']} ({mmvqprof['calls']/mmvqprof['gen']:.0f}/token), kernel {mmvqprof['kernel_ms']/mmvqprof['gen']:.3f} ms/token, host {mmvqprof['host_ms']/mmvqprof['gen']:.3f} ms/token, wall {mmvqprof['wall_ms']/mmvqprof['gen']:.3f} ms/token under profiler.")
a('')
a('### 5.2 CUDA Graph execution and lifecycle')
a('')
for k, v in report['sections']['5_kernel_execution_design']['graph_design'].items():
    a(f'- **{k}:** {v}')
a('')

a('## 6. Numerical Correctness')
a('')
a('### 6.1 Direct MMVQ kernel test (`MmvqNumericalTest`)')
a('')
a(f"- Result: **{report['sections']['6_numerical_correctness']['direct_mmvq_test']['result']}**")
for s in report['sections']['6_numerical_correctness']['direct_mmvq_test']['checks']:
    a(f'- {s}')
a('')
a('### 6.2 Model-level parity (`DecodeGraphMmvqTest` and `GraphDecodeVerify`)')
a('')
mc = report['sections']['6_numerical_correctness']['model_level_graph_mmvq_test']
a(f"- Test result: **{mc['result']}**; cases: {mc['cases']}")
a(f"- Baseline vs graph-only: {mc['baseline_vs_graph_only']}")
a(f"- Baseline vs MMVQ-only: {mc['baseline_vs_mmvq_only']}")
a(f"- MMVQ-only vs graphs+MMVQ: {mc['mmvq_only_vs_graphs_mmvq']}")
a(f"- Fused path: {mc['fused_path']}")
a('')
gv = report['sections']['6_numerical_correctness']['graph_verify_extra']
a(f"- Extra GraphDecodeVerify graph-only vs baseline: {gv['graph_only_vs_baseline']}")
a(f"- Extra GraphDecodeVerify MMVQ graph vs no-graph: {gv['mmvq_graph_vs_mmvq_nograph']}")
a('')
a('### 6.3 GQA split attention parity and quality regression')
a('')
sp = report['sections']['6_numerical_correctness']['gqa_split_decode_parity']
a(f"- `{sp['test']}`: **{sp['result']}**; tokens={sp['tokens']}, maxAbsLogitDiff={sp['maxAbsLogitDiff']}, relRms={sp['relRms']}, greedy tokens identical={sp['greedy_tokens_identical']}.")
a(f"- Tolerance rationale: {sp['tolerance_rationale']}")
for k, v in report['sections']['6_numerical_correctness']['quality_and_regression'].items():
    a(f'- **{k}:** {v}')
a('')

a('## 7. Lifecycle and Concurrency')
a('')
a('### 7.1 100 load / infer / unload cycles (defaults graphs=true, MMVQ=true)')
a('')
if lc:
    a(f"- Result: **{lc['ok']}/{lc['cycles']} cycles passed, {lc['failures']} failures**.")
    a(f"- VRAM: baseline {lc['baseline_vram_mib']} MiB -> final after shutdown {lc['final_vram_mib']} MiB, drift **{lc['vram_drift_mib']} MiB**; after-each-unload range {lc['vram_min_after_unload']}..{lc['vram_max_after_unload']} MiB. {lc_summary.get('vram_note','')}")
    a(f"- Median timings: load {lc['load_ms_median']:.2f} ms, infer (8 tokens) {lc['infer_ms_median']:.2f} ms, unload {lc['unload_ms_median']:.2f} ms.")
    a(f"- Generated token counts across cycles: `{lc_summary.get('tokens_unique')}`; all cycles generated exactly 8 tokens.")
    a(f"- `graphs_after_infer` and `graphs_after_unload` observed values: {lc_summary.get('graphs_after_infer_values')} / 0; every cycle asserts `activeGraphCount()==0` after unload and `cudaGraphFailureReason()==null`; raw per-cycle log/JSON in `{EV}/raw/lifecycle100.json` and `{EV}/logs/lifecycle100.log`.")
else:
    a('LIFECYCLE DATA MISSING')
a('')
a('### 7.2 Gated real-model suite and concurrency/cancellation/unload/reload')
a('')
a(f"- **{gated['test_cases']} test cases across {gated['classes']} classes; 0 failures, 0 errors.**")
for k, v in gated['class_counts'].items():
    a(f"  - `{k}`: {v}")
a('')
for k, v in gated['observed'].items():
    if isinstance(v, list):
        a(f'- {k}:')
        for x in v:
            a(f'  - {x}')
    else:
        a(f'- **{k}:** {v}')
a('')
a('### 7.3 Graph cleanup and stale-state protections')
a('')
for s in report['sections']['7_lifecycle_concurrency']['graph_cleanup_evidence']:
    a(f'- {s}')
a('')
a(report['sections']['7_lifecycle_concurrency']['concurrency_note'])
a('')

a('## 8. Baseline vs Final Performance')
a('')
a(f"**Method:** {report['sections']['8_baseline_vs_final_performance']['methodology']['method']}")
a(f"**Model equivalence:** {report['sections']['8_baseline_vs_final_performance']['methodology']['model_equivalence']}")
a('')
a('### 8.1 Decode API medians (tokens/s, median of 5 complete reps)')
a('')
a(fmt_row(['Target tokens', 'Baseline ENR', 'Final run1 ENR', 'Final run2 ENR', 'Δ run1', 'Δ run2', 'Baseline Ollama', 'Final run1 Ollama', 'Final run2 Ollama', 'ENR/Ollama run1', 'ENR/Ollama run2']))
a(fmt_row(['---:', '---:', '---:', '---:', '---:', '---:', '---:', '---:', '---:', '---:', '---:']))
for r in decode_rows:
    a(fmt_row([r['target_tokens'], r['baseline_enr_tps'], r['final_run1_enr_tps'], r['final_run2_enr_tps'], f"{r['change_run1_pct']:+.2f}%", f"{r['change_run2_pct']:+.2f}%", r['baseline_ollama_tps'], r['final_run1_ollama_tps'], r['final_run2_ollama_tps'], r['enr_over_ollama_run1'], r['enr_over_ollama_run2']]))
a(fmt_row(['**Average**', f"**{dec_avg['baseline_enr_tps']}**", f"**{dec_avg['final_run1_enr_tps']}**", f"**{dec_avg['final_run2_enr_tps']}**", f"**{dec_avg['change_run1_pct']:+.2f}%**", f"**{dec_avg['change_run2_pct']:+.2f}%**", f"**{dec_avg['baseline_ollama_tps']}**", f"**{dec_avg['final_run1_ollama_tps']}**", f"**{dec_avg['final_run2_ollama_tps']}**", '—', '—']))
a('')
a('### 8.2 Prefill API medians (tokens/s, preservation check)')
a('')
a(fmt_row(['Target tokens', 'Baseline ENR', 'Final run1 ENR', 'Final run2 ENR', 'Δ run1', 'Δ run2', 'Baseline Ollama', 'Final run1 Ollama', 'Final run2 Ollama', 'ENR/Ollama run1', 'ENR/Ollama run2']))
a(fmt_row(['---:', '---:', '---:', '---:', '---:', '---:', '---:', '---:', '---:', '---:', '---:']))
for r in prefill_rows:
    a(fmt_row([r['target_tokens'], r['baseline_enr_tps'], r['final_run1_enr_tps'], r['final_run2_enr_tps'], f"{r['change_run1_pct']:+.2f}%", f"{r['change_run2_pct']:+.2f}%", r['baseline_ollama_tps'], r['final_run1_ollama_tps'], r['final_run2_ollama_tps'], r['enr_over_ollama_run1'], r['enr_over_ollama_run2']]))
a(fmt_row(['**Average**', f"**{pre_avg['baseline_enr_tps']}**", f"**{pre_avg['final_run1_enr_tps']}**", f"**{pre_avg['final_run2_enr_tps']}**", f"**{pre_avg['change_run1_pct']:+.2f}%**", f"**{pre_avg['change_run2_pct']:+.2f}%**", f"**{pre_avg['baseline_ollama_tps']}**", f"**{pre_avg['final_run1_ollama_tps']}**", f"**{pre_avg['final_run2_ollama_tps']}**", '—', '—']))
a('')
a(report['sections']['8_baseline_vs_final_performance']['summary'])
a('')
a('### 8.3 Isolated forward breakdown (median wall/CPU per token)')
a('')
a('| Configuration | Graphs | MMVQ | wall ms/token | CPU time ms/token | tok/s | max active graphs | graph failure |')
a('| --- | --- | --- | ---: | ---: | ---: | ---: | --- |')
for cfg in ['g0m0','g1m0','g0m1','g1m1']:
    x = fb[cfg]
    a(fmt_row([cfg, x['graphs_enabled'], x['mmvq_effective'], x['wall_ms_per_token_median'], x['cpu_time_ms_per_token_median'], x['decode_tps'], x['max_active_graphs'], x['graph_failure']]))
a('')

a('## 9. Separate CUDA Graph and MMVQ Results')
a('')
a('### 9.1 Stage C internal decode matrix (median tokens/s; graphs g, MMVQ m)')
a('')
a(fmt_row(['Target', 'g0m0 (baseline)', 'g1m0 (graph only)', 'Δ graph', 'g0m1 (MMVQ only)', 'Δ MMVQ', 'g1m1 (both)', 'Δ both', 'graph over MMVQ']))
a(fmt_row(['---:', '---:', '---:', '---:', '---:', '---:', '---:', '---:', '---:']))
for r in matrix_rows:
    a(fmt_row([r['target_tokens'], r['g0m0'], r['g1m0'], f"{r['graph_only_pct']:+.2f}%", r['g0m1'], f"{r['mmvq_only_pct']:+.2f}%", r['g1m1'], f"{r['both_pct']:+.2f}%", f"{r['graph_over_mmvq_pct']:+.2f}%"]))
a(fmt_row(['**Average**', f"**{matrix_avg['g0m0']}**", f"**{matrix_avg['g1m0']}**", f"**{matrix_avg['graph_only_pct']:+.2f}%**", f"**{matrix_avg['g0m1']}**", f"**{matrix_avg['mmvq_only_pct']:+.2f}%**", f"**{matrix_avg['g1m1']}**", f"**{matrix_avg['both_pct']:+.2f}%**", f"**{matrix_avg['graph_over_mmvq_pct']:+.2f}%**"]))
a('')
cap = report['sections']['9_separate_graph_mmvq_results']['stage_c_first_token_capture_example']
a('**Graph capture overhead observation (32-token first_token_ms samples):**')
a('')
a(f"- baseline g0m0: `{cap['target_32_g0m0_first_tokens_ms']}`")
a(f"- graph-only g1m0: `{cap['target_32_g1m0_first_tokens_ms']}`")
a(f"- MMVQ-only g0m1: `{cap['target_32_g0m1_first_tokens_ms']}`")
a(f"- graphs+MMVQ g1m1: `{cap['target_32_g1m1_first_tokens_ms']}`")
a(f"- {cap['interpretation']}")
a('')
a(f"- **Graph-only conclusion:** Stage C changes {report['sections']['9_separate_graph_mmvq_results']['graph_only_evidence']['stage_c_graph_only_change_pct_by_size']}; isolated forward 248.56 -> 247.87 tok/s (-0.28%). Graphs are correct and lifecycle-clean but neutral for steady-state decode speed.")
a(f"- **MMVQ-only conclusion:** Stage C changes {report['sections']['9_separate_graph_mmvq_results']['mmvq_only_evidence']['stage_c_mmvq_only_vs_baseline_pct_by_size']}; average {matrix_avg['g0m0']} -> {matrix_avg['g0m1']} tok/s ({matrix_avg['mmvq_only_pct']:+.2f}%). Isolated forward 4.0232 -> 3.6464 ms/token (248.56 -> 274.25 tok/s, +10.34%).")
a(f"- **Combined:** {report['sections']['9_separate_graph_mmvq_results']['mmvq_only_evidence']['combined_vs_mmvq_only']}")
a('')

a('## 10. Rejected Approaches and Evidence')
a('')
a('| Rejected approach | Evidence | Decision |')
a('| --- | --- | --- |')
for row in report['sections']['10_rejected_approaches_evidence']:
    a(fmt_row([row['approach'], row['measured_evidence'], row['decision']]))
a('')

a('## 11. Remaining Limitations')
a('')
for s in report['sections']['11_remaining_limitations']:
    a(f'- {s}')
a('')

s12 = report['sections']['12_pass_conditional_fail']
a('## 12. Explicit PASS / CONDITIONAL / FAIL')
a('')
a(f"**Overall verdict: {s12['overall_verdict']}** (`{s12['status_overall']}`)")
a('')
a('### PASS (implemented and verified)')
a('')
for s in s12['pass']:
    a(f'- {s}')
a('')
a('### CONDITIONAL (verified with disclosed caveats)')
a('')
for s in s12['conditional']:
    a(f'- {s}')
a('')
a('### FAIL / NOT ACHIEVED / NOT VERIFIED')
a('')
for s in s12['fail_or_not_achieved']:
    a(f'- {s}')
a('')
a('### Manual verification commands')
a('')
a('```bash')
for cmd in s12['manual_verification_commands']:
    a(cmd)
a('```')
a('')
a('### Evidence index')
a('')
a(f"- Evidence directory: `{REPO}/{EV}/` (raw JSON, logs, scripts, manifest SHA-256 `{EV}/manifest_sha256.txt`).")
a("- Preserved prior Stream-K report/evidence: `ENR_LLAMA3_REFERENCE_BASED_OPTIMIZATION_REPORT.md/.json` and `ENR_LLAMA3_REFERENCE_OPTIMIZATION_EVIDENCE_2026-12-19/` (untouched).")
a("- Key files: `logs/mvn_stage_c.log`, `logs/gated_stage_c.log`, `logs/benchmark_final_g1m1_run1.log`, `logs/benchmark_final_g1m1_run2.log`, `logs/lifecycle100.log`, `raw/benchmark_baseline_raw.json`, `raw/benchmark_raw_g1m1_run1.json`, `raw/benchmark_raw_g1m1_run2.json`, `raw/report_metrics.json`, `raw/stagec_g*.json`, `raw/forward_breakdown_g*.json`, `raw/opbench_mmvq.json`, `raw/lifecycle100.json`.")
a('')

md_path = os.path.join(REPO, 'ENR_DECODE_CUDA_GRAPHS_MMVQ_OPTIMIZATION_REPORT.md')
with open(md_path, 'w') as f:
    f.write('\n'.join(md))
print('WROTE', json_path)
print('WROTE', md_path)
