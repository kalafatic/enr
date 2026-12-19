import json, statistics, os, sys
W='/tmp/opencode/enr_decode_opt_2026-12-19'
def J(p):
    try: return json.load(open(p))
    except Exception: return None
def med(d,phase,t,e,key): return d[phase]['summary'][t][e][key]['median']
def stats(vals):
    vals=[float(v) for v in vals if v is not None]
    if not vals: return {'n':0,'median':None}
    return {'n':len(vals),'median':round(statistics.median(vals),3),'min':round(min(vals),3),'max':round(max(vals),3),'mean':round(statistics.mean(vals),3)}
base=J(f'{W}/raw/benchmark_baseline_raw.json')
r1=J(f'{W}/raw/benchmark_raw_g1m1_run1.json')
r2=J(f'{W}/raw/benchmark_raw.json')
out={'baseline_api':{},'final_run1_api':{},'final_run2_api':{},'stagec_internal':{},'opbench':J(f'{W}/raw/opbench_mmvq.json'),'profiles':{},'forward_breakdown':{},'lifecycle100':J(f'{W}/raw/lifecycle100.json')}
for name,d in [('baseline_api',base),('final_run1_api',r1),('final_run2_api',r2)]:
    if not d: continue
    out[name]={'decode':{},'prefill':{},'lifecycle':d.get('lifecycle',{}).get('enr'),'primary_loaded':d.get('primary_loaded_state')}
    for t in ['32','128','256','512','1024']:
        rec={'enr_tps':med(d,'decode',t,'enr','decode_tps_stats_complete'),'ollama_tps':med(d,'decode',t,'ollama','decode_tps_stats_complete')}
        rec['ratio']=round(rec['enr_tps']/rec['ollama_tps'],4)
        rows=[r for r in d['decode']['results'] if r.get('target_generated_tokens')==int(t) and r.get('engine')=='enr' and r.get('http_status')==200]
        rec['enr_wall_ms_median']=stats([r.get('wall_ms') for r in rows])['median']
        rec['enr_ttft_ms_median']=stats([r.get('ttft_ms') for r in rows])['median']
        rec['enr_decode_ms_median']=stats([r.get('decode_ms') for r in rows])['median']
        rows_o=[r for r in d['decode']['results'] if r.get('target_generated_tokens')==int(t) and r.get('engine')=='ollama' and r.get('http_status')==200]
        rec['ollama_wall_ms_median']=stats([r.get('wall_ms') for r in rows_o])['median']
        out[name]['decode'][t]=rec
    for t in ['128','512','1024','2048','4096','8192']:
        rec={'enr_tps':med(d,'prefill',t,'enr','prompt_processing_tps_stats'),'ollama_tps':med(d,'prefill',t,'ollama','prompt_processing_tps_stats')}
        rec['ratio']=round(rec['enr_tps']/rec['ollama_tps'],4)
        rows=[r for r in d['prefill']['results'] if r.get('target_input_tokens')==int(t) and r.get('engine')=='enr' and r.get('http_status')==200]
        rec['enr_wall_ms_median']=stats([r.get('wall_ms') for r in rows])['median']
        rec['enr_ttft_ms_median']=stats([r.get('ttft_ms') for r in rows])['median']
        rows_o=[r for r in d['prefill']['results'] if r.get('target_input_tokens')==int(t) and r.get('engine')=='ollama' and r.get('http_status')==200]
        rec['ollama_wall_ms_median']=stats([r.get('wall_ms') for r in rows_o])['median']
        out[name]['prefill'][t]=rec
# stage C internal matrix
for cfg in ['g0m0','g1m0','g0m1','g1m1']:
    d=J(f'{W}/raw/stagec_{cfg}.json')
    if not d: continue
    out['stagec_internal'][cfg]={t: d['results'][t]['median_tps'] for t in d['results']}
# profiles
for name,p in [('baseline_decode_only',f'{W}/raw/baseline_decode_only_profile.json'),('final_decode_direct_mmvq',f'{W}/raw/final_decode_profile.json'),('mmvq_partial',f'{W}/raw/mmvq_partial_profile.json')]:
    d=J(p)
    if d:
        ops={k:{'calls':v['calls'],'kms':round(v['kms'],3),'hms':round(v['hms'],3)} for k,v in d['ops'].items()}
        gen=d.get('gen',64) or 64
        out['profiles'][name]={'gen':gen,'wall_ms':d['wall_ms'],'calls':d['calls'],'kernel_ms':d['kernel_ms'],'host_ms':d['host_ms'],'ops':ops,'calls_per_token':round(d['calls']/gen,2),'kernel_ms_per_token':round(d['kernel_ms']/gen,3),'host_ms_per_token':round(d['host_ms']/gen,3)}
# forward breakdown configs
for cfg in ['g0m0','g1m0','g0m1','g1m1']:
    d=J(f'{W}/raw/forward_breakdown_{cfg}.json')
    if d: out['forward_breakdown'][cfg]=d
json.dump(out,open(f'{W}/raw/report_metrics.json','w'),indent=2)
print('wrote report_metrics.json')
