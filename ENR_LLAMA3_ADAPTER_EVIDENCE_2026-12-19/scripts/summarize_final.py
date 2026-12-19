#!/usr/bin/env python3
import json, statistics
from pathlib import Path
N=Path('/tmp/opencode/llama_adapter_2026-12-19_v2/raw')
O=Path('/tmp/opencode/threeway_2026-12-19/raw')

def med(vals):
    v=[float(x) for x in vals if x is not None]
    return round(statistics.median(v),1) if v else None
def pct(a,b):
    return round((b/a-1)*100,1) if a else None

def load(p):
    try: return json.loads(Path(p).read_text())
    except Exception as e: return None

out=[]
def w(s=''): out.append(s)

pd=load(N/'prefill_decode_raw.json')
old_pd=load(O/'prefill_decode_raw.json')
if pd:
    w('## API PREFILL')
    w('|Tokens|ENR tok/s|Ollama tok/s|llama tok/s|ENR/Ollama|ENR/llama|ENR prefill ms|ENR wall ms|Baseline ENR|Delta %|')
    w('|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for sz in ['32','128','512','1024','2048','4096','8192','16384','32768']:
        rows={}
        for e in ['enr','llama','ollama']:
            rr=[r for r in pd['engines'][e]['prefill'].get(sz,[]) if r.get('http_status')==200 and not r.get('error')]
            rows[e]=rr
        er=rows['enr']; erows={e:med([r.get('prefill_tps_full_prompt') for r in rows[e]]) for e in rows}
        opm=med([r.get('prefill_ms') for r in er]); owm=med([r.get('wall_ms') for r in er])
        oldrows=[r for r in old_pd['engines']['enr']['prefill'].get(sz,[]) if r.get('http_status')==200] if old_pd else []
        oldv=med([r.get('prefill_tps_full_prompt') for r in oldrows])
        w(f"|{sz}|{erows['enr']}|{erows['ollama']}|{erows['llama']}|{round(erows['enr']/erows['ollama'],3)}|{round(erows['enr']/erows['llama'],3)}|{opm}|{owm}|{oldv}|{pct(oldv,erows['enr'])}|")
    w('')
    w('## API DECODE')
    w('|Tokens|ENR tok/s|Ollama tok/s|llama tok/s|ENR/Ollama|ENR/llama|ENR wall ms|ENR wall tok/s|Baseline ENR|Delta %|')
    w('|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for sz in ['32','128','256','512','1024']:
        rows={e:[r for r in pd['engines'][e]['decode'].get(sz,[]) if r.get('http_status')==200 and not r.get('error')] for e in ['enr','llama','ollama']}
        erows={e:med([r.get('decode_tps_gen_minus_1') for r in rows[e]]) for e in rows}
        er=rows['enr']; wm=med([r.get('wall_ms') for r in er]); wt=med([r.get('wall_tps') for r in er])
        oldrows=[r for r in old_pd['engines']['enr']['decode'].get(sz,[]) if r.get('http_status')==200] if old_pd else []
        oldv=med([r.get('decode_tps_gen_minus_1') for r in oldrows])
        w(f"|{sz}|{erows['enr']}|{erows['ollama']}|{erows['llama']}|{round(erows['enr']/erows['ollama'],3)}|{round(erows['enr']/erows['llama'],3)}|{wm}|{wt}|{oldv}|{pct(oldv,erows['enr'])}|")
    w('')

eb=load(N/'enr_engine_bench_final.json') or load(N/'enr_engine_bench_final_1419.json')
eb0=load(N/'enr_engine_bench_initial.json')
lb=load(N/'llama_bench_engine.json')
if eb and eb0:
    w('## ENGINE DIRECT')
    w('|Phase|Size|ENR baseline|ENR final|Delta %|llama-bench|')
    w('|---|---:|---:|---:|---:|---:|')
    lmap={}
    for r in lb or []:
        if r.get('n_prompt'): lmap[('prefill',str(r['n_prompt']))]=round(r['avg_ts'],1)
        if r.get('n_gen'): lmap[('decode',str(r['n_gen']))]=round(r['avg_ts'],1)
    for phase in ['prefill','decode']:
        for sz in eb[phase]:
            b=med([r['tps'] for r in eb0[phase][sz]]); f=med([r['tps'] for r in eb[phase][sz]])
            w(f"|{phase}|{sz}|{b}|{f}|{pct(b,f)}|{lmap.get((phase,sz),'')}|")
    w('')

conc=load(N/'concurrency_raw.json'); oldc=load(O/'concurrency_raw.json')
if conc:
    w('## CONCURRENCY')
    w('|Engine|Level|OK|Fail|Agg tok/s|Old agg|Per-req tok/s|p95 ms|TTFT med ms|')
    w('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for e in ['enr','llama','ollama']:
        for lvl in ['1','2','4','8']:
            r=conc['engines'][e]['levels'][lvl]
            old=oldc['engines'][e]['levels'][lvl]['aggregate_generated_tps'] if oldc else None
            w(f"|{e}|{lvl}|{r['success']}|{r['failures']}|{round(r['aggregate_generated_tps'],1)}|{round(old,1) if old else ''}|{round(r['per_request_decode_tps_median'],1)}|{round(r['latency_ms']['p95'],1)}|{round(r['ttft_ms']['median'],1)}|")
    w('')

lm=load(N/'lifecycle_memory_raw.json'); olm=load(O/'lifecycle_memory_raw.json')
if lm:
    w('## MEMORY')
    w('|Engine|Metric|Baseline MiB|Final MiB|Delta MiB|')
    w('|---|---|---:|---:|---:|')
    for e in ['enr','ollama','llama']:
        m=lm['memory'][e]; mo=olm['memory'][e] if olm else None
        for key,label in [('loaded','loaded'),('after_unload','after_unload')]:
            v=m.get(key,{}).get('gpu_mem_used_mib'); o=mo.get(key,{}).get('gpu_mem_used_mib') if mo else None
            w(f"|{e}|{label}|{o if o is not None else ''}|{v if v is not None else ''}|{round(v-o,1) if (v is not None and o is not None) else ''}|")
        for k in ['4096','8192','16384','32768']:
            v=m['ctx'][k].get('peak_gpu_mib'); o=mo['ctx'][k].get('peak_gpu_mib') if mo else None
            w(f"|{e}|ctx {k} peak|{o if o is not None else ''}|{v if v is not None else ''}|{round(v-o,1) if (v is not None and o is not None) else ''}|")
        v=m['decode'].get('peak_gpu_mib'); o=mo['decode'].get('peak_gpu_mib') if mo else None
        w(f"|{e}|decode512 peak|{o if o is not None else ''}|{v if v is not None else ''}|{round(v-o,1) if (v is not None and o is not None) else ''}|")
    w('')
    w('## LIFECYCLE 100 CYCLES')
    w('|Engine|Success|Load med ms|Unload med ms|GPU min|GPU max|Drift MiB|Baseline load|Baseline unload|')
    w('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for e in ['enr','ollama','llama']:
        s=lm['lifecycle'][e]['summary']; so=olm['lifecycle'][e]['summary'] if olm else {}
        w(f"|{e}|{s.get('successful')}/{s.get('cycles')}|{s.get('load_ms_median')}|{s.get('unload_ms_median')}|{s.get('gpu_checkpoint_min')}|{s.get('gpu_checkpoint_max')}|{s.get('gpu_drift_mib')}|{so.get('load_ms_median','')}|{so.get('unload_ms_median','')}|")
    w('')

su=load(N/'sustained_raw.json')
if su and su.get('engines'):
    w('## SUSTAINED 5 MIN')
    w('|Engine|Duration s|Requests|Success|Fail|Mean wall ms|Median wall ms|P95 wall ms|Median decode tok/s|Median prefill ms|GPU mem min|GPU mem max|Reload OK|')
    w('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|')
    for e in ['enr','llama','ollama']:
        if e not in su['engines']: continue
        s=su['engines'][e].get('summary',{}); r=su['engines'][e].get('reload',{})
        w(f"|{e}|{s.get('actual_duration_s')}|{s.get('requests')}|{s.get('success')}|{s.get('failures')}|{s.get('mean_wall_ms')}|{s.get('median_wall_ms')}|{s.get('p95_wall_ms')}|{s.get('median_decode_tps')}|{s.get('median_prefill_ms')}|{s.get('gpu_mem_min')}|{s.get('gpu_mem_max')}|{r.get('reload_ok')}|")
    w('')

co=load(N/'correctness_20prompts_raw.json')
if co:
    w('## CORRECTNESS SUMMARY'); w(json.dumps(co['summary'])); w('')
ch=load(N/'chat_quality_8categories.json')
if ch:
    w('## CHAT QUALITY SUMMARY'); w(json.dumps(ch['summary'])); w('')
tk=load(N/'tokenization_compare.json')
if tk:
    w('## TOKENIZATION'); w(f"matches={tk['matches']} mismatches={tk['mismatches']} entries={tk['meta'].get('entries')}"); w('')
lg=load(N/'logits_compare.json')
if lg:
    w('## LOGITS'); w(f"meta enr_kv={lg['meta'].get('enr_kv')} llama_kv={lg['meta'].get('llama_kv_types')}")
    w('|Case|Tokens|max abs diff|rel RMS|argmax match|top-5 overlap|ENR ms|llama ms|')
    w('|---|---:|---:|---:|---|---:|---:|---:|')
    for row in lg['rows']:
        c=row['comparisons']['f16']; m=c['metrics']; em=row.get('enr_meta',{}); lmta=c.get('llama_meta',{})
        w(f"|{row['case']}|{row['n_tokens']}|{m['max_abs_diff']:.4f}|{m['rel_rms']:.4f}|{m['argmax_match']}|{m['top5_overlap']}|{em.get('decode_ms',0):.1f}|{lmta.get('decode_ms',0):.1f}|")
    w('')
for pf in ['prefill_final_profile.json']:
    p=load(N/pf)
    if p:
        w('## PREFILL PROFILE FINAL')
        w('|Prompt|Wall ms|Attention ms|Q4 MMQ ms|Q6 MMQ ms|Other top|')
        w('|---:|---:|---:|---:|---:|---|')
        for r in p:
            ops=r['ops']
            attn=sum(v['kms'] for k,v in ops.items() if k.startswith('attention_prefill'))
            q4=sum(v['kms'] for k,v in ops.items() if k.startswith('gemm_q4_k'))
            q6=sum(v['kms'] for k,v in ops.items() if k.startswith('gemm_q6_k'))
            top=sorted(((k,v['kms']) for k,v in ops.items() if not k.startswith('attention_prefill') and not k.startswith('gemm_q4') and not k.startswith('gemm_q6')), key=lambda kv:-kv[1])[:4]
            w(f"|{r['prompt']}|{r['wall_ms']:.1f}|{attn:.1f}|{q4:.1f}|{q6:.1f}|"+', '.join(f'{k}={v:.1f}' for k,v in top)+'|')
        w('')
dp=load(N/'dec_finalprof.json')
if dp:
    w('## DECODE PROFILE FINAL')
    w('|Case|Prefill ms|Decode wall ms|Kernel ms|Host ms|Attn total ms|gate_up_silu ms|Others top|')
    w('|---|---:|---:|---:|---:|---:|---:|---|')
    for r in dp:
        ops=r['ops']
        attn=sum(v['kms'] for k,v in ops.items() if k.startswith('attention_decode'))
        gu=sum(v['kms'] for k,v in ops.items() if k.startswith('gate_up_silu'))
        top=sorted(((k,v['kms']) for k,v in ops.items() if not k.startswith('attention_decode') and not k.startswith('gate_up_silu')), key=lambda kv:-kv[1])[:5]
        w(f"|{r['name']}|{r.get('prefill_ms',0):.1f}|{r['decode_ms']:.1f}|{r['kernel_ms']:.1f}|{r['host_ms']:.1f}|{attn:.1f}|{gu:.1f}|"+', '.join(f'{k}={v:.1f}' for k,v in top)+'|')
    w('')
print('\n'.join(out))
