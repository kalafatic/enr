#!/usr/bin/env python3
import json, statistics, sys, math
from pathlib import Path
RAW=Path('/tmp/opencode/llama_adapter_2026-12-19_v2/raw')
def L(name): return json.loads((RAW/name).read_text())
def stats(vals):
    vals=sorted(float(v) for v in vals if v is not None)
    if not vals: return {'n':0}
    def p(q): return vals[min(len(vals)-1,max(0,int(round(q*(len(vals)-1)))))]
    return {'n':len(vals),'min':round(vals[0],4),'median':round(statistics.median(vals),4),'p05':round(p(0.05),4),'p95':round(p(0.95),4),'max':round(vals[-1],4),'mean':round(sum(vals)/len(vals),4)}
S={}
# prefill/decode
pd=L('prefill_decode_raw.json')
S['prefill_api']={}; S['decode_api']={}
for eng in ['enr','llama','ollama']:
    S['prefill_api'][eng]={};
    for size,rows in pd['engines'][eng]['prefill'].items():
        ok=[r for r in rows if r.get('http_status')==200 and not r.get('error')]
        tps=[r.get('prefill_tps_full_prompt') or r.get('prefill_tps_engine') for r in ok]
        pre=[r.get('prefill_ms') for r in ok]
        wall=[r.get('wall_ms') for r in ok]
        S['prefill_api'][eng][size]={'prefill_tps':stats(tps),'prefill_ms':stats(pre),'wall_ms':stats(wall),
            'prompt_tokens':sorted(set(r.get('prompt_tokens_reported') for r in ok)),'errors':len(rows)-len(ok)}
    S['decode_api'][eng]={}
    for size,rows in pd['engines'][eng]['decode'].items():
        ok=[r for r in rows if r.get('http_status')==200 and not r.get('error')]
        dec_tps=[r.get('decode_tps_gen_minus_1') for r in ok]
        dec_ms=[r.get('decode_ms') for r in ok]
        wall_tps=[r.get('wall_tps') for r in ok]
        wall=[r.get('wall_ms') for r in ok]
        S['decode_api'][eng][size]={'decode_tps_gen_minus_1':stats(dec_tps),'decode_tps_engine':stats([r.get('decode_tps_engine') for r in ok]),
            'decode_ms':stats(dec_ms),'wall_tps':stats(wall_tps),'wall_ms':stats(wall),
            'generated_tokens':sorted(set(r.get('generated_tokens_reported') for r in ok)),'errors':len(rows)-len(ok)}
# llama-bench engine
lb=L('llama_bench_engine.json')
S['llama_bench_engine']={'prefill':{},'decode':{}}
for r in lb:
    key=str(r['n_prompt']) if r['n_gen']==0 else None
    if key:
        S['llama_bench_engine']['prefill'][key]={'avg_ts':r['avg_ts'],'stddev_ts':r['stddev_ts'],'samples_ts':r['samples_ts'],'median_samples_ts':round(statistics.median(r['samples_ts']),3),'n_batch':r['n_batch'],'n_ubatch':r['n_ubatch'],'type_k':r['type_k'],'type_v':r['type_v'],'n_gpu_layers':r['n_gpu_layers']}
    else:
        S['llama_bench_engine']['decode'][str(r['n_gen'])]={'avg_ts':r['avg_ts'],'stddev_ts':r['stddev_ts'],'samples_ts':r['samples_ts'],'median_samples_ts':round(statistics.median(r['samples_ts']),3)}
# enr direct engine
eb=L('enr_engine_bench.json')
S['enr_engine_direct']={'load_ms':eb['load_ms'],'prefill':{},'decode':{}}
for k,rows in eb['prefill'].items(): S['enr_engine_direct']['prefill'][k]={'tps':stats(r['tps'] for r in rows),'ms':stats(r['ms'] for r in rows)}
for k,rows in eb['decode'].items(): S['enr_engine_direct']['decode'][k]={'tps':stats(r['tps'] for r in rows),'ms':stats(r['ms'] for r in rows)}
# concurrency
cc=L('concurrency_raw.json')
S['concurrency']={}
for eng in ['enr','llama','ollama']:
    S['concurrency'][eng]={}
    for lvl,rec in cc['engines'][eng]['levels'].items():
        S['concurrency'][eng][lvl]={'requests':rec['requests'],'success':rec['success'],'failures':rec['failures'],'wall_s':rec['wall_s'],'aggregate_generated_tps':rec['aggregate_generated_tps'],'per_request_decode_tps_median':rec['per_request_decode_tps_median'],'latency_ms':rec['latency_ms'],'ttft_ms':rec['ttft_ms'],'errors':rec['errors'][:5]}
    if cc['engines'][eng].get('shared_session') is not None: S['concurrency'][eng]['shared_session']=cc['engines'][eng]['shared_session']
# lifecycle/memory
lm=L('lifecycle_memory_raw.json')
S['memory']={}; S['lifecycle']={}
for eng in ['enr','ollama','llama']:
    m=lm['memory'][eng]
    S['memory'][eng]={'baseline_idle_mib':m.get('baseline_idle',{}).get('gpu_mem_used_mib'),'loaded_mib':m.get('loaded',{}).get('gpu_mem_used_mib'),
        'after_unload_mib':m.get('after_unload',{}).get('gpu_mem_used_mib'),'loaded_rss':m.get('loaded_rss'),
        'ctx':{k:{'peak_mib':v.get('peak_gpu_mib'),'delta_mib':v.get('delta_peak_mib'),'nominal_f16_mib':v.get('nominal_kv_f16_mib'),'nominal_f32_mib':v.get('nominal_kv_f32_mib'),'prefill_ms':v.get('prefill_ms'),'pt':v.get('prompt_tokens_reported'),'status':v.get('http_status')} for k,v in m.get('ctx',{}).items()},
        'decode':{k:m.get('decode',{}).get(k) for k in ['peak_gpu_mib','delta_peak_mib','loaded_gpu_mib','generated_tokens_reported','decode_ms','status']},
        'ps':m.get('ps')}
    cyc=lm['lifecycle'][eng]['cycles']
    good=[x for x in cyc if (x.get('first_infer') or {}).get('http_status')==200 and ((x.get('first_infer') or {}).get('generated_tokens_reported') or 0)>0 and x.get('unload_status')==200]
    gpus=[x['gpu_after_cycle']['gpu_mem_used_mib'] for x in cyc if x.get('gpu_after_cycle',{}).get('gpu_mem_used_mib') is not None]
    cps=[c['gpu_after_unload'].get('gpu_mem_used_mib') for c in lm['lifecycle'][eng]['checkpoints'] if c['gpu_after_unload'].get('gpu_mem_used_mib') is not None]
    S['lifecycle'][eng]={'cycles':len(cyc),'successful':len(good),'failed':len(cyc)-len(good),
        'load_ms_median':stats([x.get('load_ms') for x in good]),'unload_ms_median':stats([x.get('unload_ms') for x in good]),
        'first_cycle_load_ms':cyc[0].get('load_ms'),'first_cycle_first_infer_wall_ms':(cyc[0].get('first_infer') or {}).get('wall_ms'),
        'gpu_after_cycle_min':min(gpus) if gpus else None,'gpu_after_cycle_max':max(gpus) if gpus else None,'gpu_drift_mib':round(max(gpus)-min(gpus),2) if gpus else None,
        'checkpoint_min':min(cps) if cps else None,'checkpoint_max':max(cps) if cps else None,'checkpoint_drift_mib':round(max(cps)-min(cps),2) if cps else None,
        'first_infer_median_wall_ms':stats([(x.get('first_infer') or {}).get('wall_ms') for x in good]),
        'rss_after_cycle':cyc[-1].get('rss_after_cycle')}
# correctness raw 20
cr=L('correctness_20prompts_raw.json')
S['correctness_raw']={'summary':cr['summary'],'comparisons':cr['comparisons']}
# chat quality
cq=L('chat_quality_8categories.json')
S['chat_quality']={'summary':cq['summary'],'comparisons':cq['comparisons']}
# tokenization
tc=L('tokenization_compare.json')
S['tokenization']={'entries':tc['meta']['entries'],'matches':tc['matches'],'mismatches':tc['mismatches']}
# logits
lc=L('logits_compare.json')
S['logits']=[]
for row in lc['rows']:
    ent={'case':row['case'],'n_tokens':row['n_tokens'],'enr_ms':row['enr_meta']['decode_ms']}
    for kv in ['f32','f16']:
        m=row['comparisons'][kv]['metrics']; ent[kv]={'max_abs_diff':round(m['max_abs_diff'],4),'rel_rms':round(m['rel_rms'],4),'argmax_match':m['argmax_match'],'top5_overlap':m['top5_overlap'],'llama_ms':row['comparisons'][kv]['llama_meta']['decode_ms']}
    S['logits'].append(ent)
# api semantics postfix
ap=L('api_semantics_raw.json'); app=L('api_semantics_prefix_raw.json')
S['api_semantics']={eng:{'stop':ap['engines'][eng]['stop'],'stream':{k:ap['engines'][eng]['streaming'].get(k) for k in ['status','first_content_ms','content_events','done_ms','reason','text_sha256']},'cancel':ap['engines'][eng]['cancel'],'error_cases':ap['engines'][eng]['error_cases']} for eng in ['enr','llama','ollama']}
S['api_semantics']['prefix_enr_stop_paris']=app['engines']['enr']['stop'].get('Paris')
# profile
S['enr_profile']=L('enr_profile.json')
# shared session
S['enr_shared_session']=L('enr_shared_session.json')
# sustained optional
if (RAW/'sustained_raw.json').exists():
    su=L('sustained_raw.json'); S['sustained']={}
    for eng in ['enr','llama','ollama']:
        if eng in su.get('engines',{}):
            e=su['engines'][eng]
            S['sustained'][eng]={'summary':{k:v for k,v in e.get('summary',{}).items() if k!='gpu_mem_samples'},'reload':e.get('reload')}
# save
(RAW/'summary.json').write_text(json.dumps(S,indent=2,default=str))
print('WROTE summary.json')
# print key compact
print('PREFILL API tps medians:')
for size in ['32','128','512','1024','2048','4096','8192','16384','32768']:
    print(size,{e:S['prefill_api'][e][size]['prefill_tps'].get('median') for e in ['enr','llama','ollama']})
print('DECODE API gen-1 tps medians:')
for size in ['32','128','256','512','1024']:
    print(size,{e:S['decode_api'][e][size]['decode_tps_gen_minus_1'].get('median') for e in ['enr','llama','ollama']},'wall_tps',{e:S['decode_api'][e][size]['wall_tps'].get('median') for e in ['enr','llama','ollama']})
print('LLAMA BENCH prefill avg_ts:',{k:v['avg_ts'] for k,v in S['llama_bench_engine']['prefill'].items()})
print('LLAMA BENCH decode avg_ts:',{k:v['avg_ts'] for k,v in S['llama_bench_engine']['decode'].items()})
print('ENR DIRECT prefill:',{k:v['tps']['median'] for k,v in S['enr_engine_direct']['prefill'].items()})
print('ENR DIRECT decode:',{k:v['tps']['median'] for k,v in S['enr_engine_direct']['decode'].items()})
print('CONCURRENCY:',{e:{l:(v['success'],v['failures'],v['aggregate_generated_tps'],v['latency_ms']['p95']) for l,v in S['concurrency'][e].items() if l!='shared_session'} for e in ['enr','llama','ollama']})
print('LIFECYCLE:',{e:{k:S['lifecycle'][e][k] for k in ['successful','failed','gpu_drift_mib','checkpoint_drift_mib','load_ms_median','unload_ms_median']} for e in ['enr','llama','ollama']})
print('MEMORY:',{e:{k:S['memory'][e][k] for k in ['baseline_idle_mib','loaded_mib','after_unload_mib']} for e in ['enr','llama','ollama']})
print('LOGITS:',S['logits'])
print('CORRECTNESS:',S['correctness_raw']['summary'])
print('CHAT:',S['chat_quality']['summary'])
