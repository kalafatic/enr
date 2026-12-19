import json, os, statistics, glob, re

W = '/tmp/opencode/enr_upstream_analysis_2026-12-19'
R = f'{W}/raw'

def J(p):
    with open(p) as f: return json.load(f)

def Jmap(p):
    s = open(p).read()
    def repl(m):
        k, v = m.group(1), m.group(2)
        if v in ('true','false','null'):
            return f'"{k}":{v}'
        if re.fullmatch(r'-?[0-9]+(\.[0-9]+)?', v):
            return f'"{k}":{v}'
        return f'"{k}":"{v}"'
    s = re.sub(r'(\w+)=([^,{}]+)', repl, s)
    return json.loads(s)

def med_api(d, phase, t, engine, key):
    return d[phase]['summary'][str(t)][engine][key]['median']

base = J(f'{R}/benchmark_baseline_preserved_raw.json')
runs = [J(f'{R}/benchmark_raw_run1.json'), J(f'{R}/benchmark_raw_run2.json')]

short = {'decode': {}, 'prefill': {}, 'decode_average': {}, 'prefill_average': {}}
for t in [32,128,256,512,1024]:
    row = {'baseline_enr': round(med_api(base,'decode',t,'enr','decode_tps_stats_complete'),2),
           'baseline_ollama': round(med_api(base,'decode',t,'ollama','decode_tps_stats_complete'),2)}
    for idx, d in enumerate(runs,1):
        row[f'run{idx}_enr'] = round(med_api(d,'decode',t,'enr','decode_tps_stats_complete'),2)
        row[f'run{idx}_ollama'] = round(med_api(d,'decode',t,'ollama','decode_tps_stats_complete'),2)
        row[f'run{idx}_change_pct'] = round((row[f'run{idx}_enr']/row['baseline_enr']-1)*100,2)
        row[f'run{idx}_ratio'] = round(row[f'run{idx}_enr']/row[f'run{idx}_ollama'],4)
    short['decode'][str(t)] = row
for idx, d in enumerate(runs,1):
    short['decode_average'][f'run{idx}'] = {
        'enr': round(statistics.mean(med_api(d,'decode',t,'enr','decode_tps_stats_complete') for t in [32,128,256,512,1024]),2),
        'ollama': round(statistics.mean(med_api(d,'decode',t,'ollama','decode_tps_stats_complete') for t in [32,128,256,512,1024]),2),
    }
short['decode_average']['baseline'] = {
    'enr': round(statistics.mean(med_api(base,'decode',t,'enr','decode_tps_stats_complete') for t in [32,128,256,512,1024]),2),
    'ollama': round(statistics.mean(med_api(base,'decode',t,'ollama','decode_tps_stats_complete') for t in [32,128,256,512,1024]),2),
}
for t in [128,512,1024,2048,4096,8192]:
    row = {'baseline_enr': round(med_api(base,'prefill',t,'enr','prompt_processing_tps_stats'),1),
           'baseline_ollama': round(med_api(base,'prefill',t,'ollama','prompt_processing_tps_stats'),1)}
    for idx, d in enumerate(runs,1):
        row[f'run{idx}_enr'] = round(med_api(d,'prefill',t,'enr','prompt_processing_tps_stats'),1)
        row[f'run{idx}_ollama'] = round(med_api(d,'prefill',t,'ollama','prompt_processing_tps_stats'),1)
        row[f'run{idx}_change_pct'] = round((row[f'run{idx}_enr']/row['baseline_enr']-1)*100,2)
        row[f'run{idx}_ratio'] = round(row[f'run{idx}_enr']/row[f'run{idx}_ollama'],4)
    short['prefill'][str(t)] = row
for idx, d in enumerate(runs,1):
    short['prefill_average'][f'run{idx}'] = {
        'enr': round(statistics.mean(med_api(d,'prefill',t,'enr','prompt_processing_tps_stats') for t in [128,512,1024,2048,4096,8192]),1),
        'ollama': round(statistics.mean(med_api(d,'prefill',t,'ollama','prompt_processing_tps_stats') for t in [128,512,1024,2048,4096,8192]),1),
    }
short['prefill_average']['baseline'] = {
    'enr': round(statistics.mean(med_api(base,'prefill',t,'enr','prompt_processing_tps_stats') for t in [128,512,1024,2048,4096,8192]),1),
    'ollama': round(statistics.mean(med_api(base,'prefill',t,'ollama','prompt_processing_tps_stats') for t in [128,512,1024,2048,4096,8192]),1),
}

# Internal short
internal = {
    'baseline_forward': J(f'{R}/baseline_forward_breakdown.json'),
    'argmax_ab_initial': Jmap(f'{R}/greedy_decode_bench.json'),
    'final_forward_and_greedy': Jmap(f'{R}/greedy_final_internal.json'),
    'fusion_ab_rejected': {
        'round1_false': Jmap(f'{R}/greedy_ab_r1_false.json'),
        'round1_true': Jmap(f'{R}/greedy_ab_r1_true.json'),
        'round2_false': Jmap(f'{R}/greedy_ab_r2_false.json'),
        'round2_true': Jmap(f'{R}/greedy_ab_r2_true.json'),
    },
    'fusion_profile_rejected': J(f'{R}/after_fusion_profile.json'),
    'greedy_verify_graphs_on': J(f'{R}/greedy_verify_g_true.json'),
    'greedy_verify_graphs_off': J(f'{R}/greedy_verify_g_false.json'),
    'final_verify_graphs_on': J(f'{R}/greedy_verify_hw.json'),
}

# Long context internal
def longctx_rows(p):
    d = J(p)
    return d['contexts']

profiles = {
    'baseline': J(f'{R}/baseline_longctx_profile.json')['contexts'],
    'final': J(f'{R}/final_longctx_profile.json')['contexts'],
}
longctx = {
    'baseline_production': longctx_rows(f'{R}/baseline_longctx_production.json'),
    'final_production_forward': longctx_rows(f'{R}/after_hw_longctx_production.json'),
    'final_greedy': longctx_rows(f'{R}/final_longctx_greedy.json'),
    'split_ab': {s: longctx_rows(f'{R}/split_s{s}_all.json') for s in ['12','16','24','35','20','8'] if os.path.exists(f'{R}/split_s{s}_all.json')},
    'profiles': {},
}
for ctx in [4096,8192,16384,32768]:
    longctx['profiles'][str(ctx)] = {}
    for label in ['baseline','final']:
        rows = profiles[label]
        d = next((x for x in rows if x['context']==ctx and 'kernel_ms' in x), None)
        if not d: continue
        ops = d['ops']; n = d['decode_tokens']
        get = lambda k: round(ops.get(k,{}).get('kms',0.0)/n, 3)
        longctx['profiles'][str(ctx)][label] = {
            'token_ms_median_profile': round(d['token_ms_median'],3),
            'kernel_ms_per_token': round(d['kernel_ms']/n,3),
            'host_ms_per_token': round(d['host_ms']/n,3),
            'calls_per_token': round(d['calls']/n,1),
            'attention_split_g3_ms': get('attention_decode_gqa_split_g3'),
            'attention_combine_ms': get('attention_decode_combine'),
            'attention_total_ms': round(get('attention_decode_gqa_split_g3')+get('attention_decode_combine'),3),
            'q4_mmvq_add_ms': get('mmvq_q4_k_add'),
            'q6_mmvq_add_ms': get('mmvq_q6_k_add'),
            'gate_up_silu_ms': get('mmvq_gate_up_silu_q4_k'),
            'logits_mmvq_ms': get('mmvq_q6_k') or get('mmvq_q4_k'),
            'quantize_ms': get('quantize_q8_1_decode'),
            'rmsnorm_ms': get('rmsnorm'),
            'qkv_ms': get('qkv_rope_fused'),
            'embedding_ms': get('embedding'),
        }

longapi = J(f'{R}/api_longctx_final_raw.json')['long_context']
longctx['api'] = {'summary': longapi['summary'], 'results': longapi['results']}

conc = J(f'{R}/api_concurrency_raw.json')['concurrency']
conc_rows = {}
for lvl, v in conc['summary'].items():
    conc_rows[lvl] = {}
    for engine in ['enr','ollama']:
        x = v[engine]
        # wall-derived per-request tps from raw records
        raw_rows = [r for r in conc['results'] if str(r['level'])==lvl and r['engine']==engine]
        reqs = [rec for r in raw_rows for rec in r['records'] if rec]
        wall_tps = []
        for rec in reqs:
            gen = rec.get('generated_tokens') or 0
            w = rec.get('wall_client_ms') or rec.get('wall_ms')
            if w and w>0 and gen: wall_tps.append(gen/(w/1000.0))
        conc_rows[lvl][engine] = {
            'runs': x['runs'], 'requests': x['requests'], 'errors': x['errors'],
            'aggregate_tps': x['aggregate_tps'],
            'engine_reported_decode_tps': x['per_request_decode_tps'],
            'wall_derived_request_tps': {'n':len(wall_tps),'median':round(statistics.median(wall_tps),2)} if wall_tps else {'n':0},
            'per_request_ttft_ms': x['per_request_ttft_ms'],
            'per_request_wall_ms': x['per_request_wall_ms'],
            'per_request_client_wall_ms': x['per_request_client_wall_ms'],
            'generated_tokens': x['generated_tokens'],
            'gpu_utilization_pct': x.get('gpu_utilization_pct'),
            'gpu_memory_used_mib': x.get('gpu_memory_used_mib'),
        }

out = {
    'short_api': short,
    'internal_short': internal,
    'long_context': longctx,
    'concurrency': conc_rows,
}
json.dump(out, open(f'{R}/final_metrics.json','w'), indent=2)
print('wrote', f'{R}/final_metrics.json')
