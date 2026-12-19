#!/usr/bin/env python3
import json, sys, time, hashlib
from pathlib import Path
sys.path.insert(0,'/tmp/opencode/llama_adapter_2026-12-19_v2/scripts')
sys.path.insert(0,'/tmp/opencode/enrbench')
import bench_lib as B
import quality as Q
OUT=B.RAW/'chat_quality_8categories.json'
PROMPTS=B.PROMPTS['quality_prompts']

def prep(engine):
    B.stop_enr_server(); B.unload_ollama(); B.stop_llama(); time.sleep(.3)
    if engine=='enr':
        B.start_enr_server('enr_chat_quality_server.log'); lr=B.load_enr(); assert lr.get('status')==200,lr
        w=B.raw_request('enr','ChatQuality warmup',1); assert w.get('status')==200,w; return {'load':lr.get('json')}
    if engine=='ollama':
        w=B.raw_request('ollama','ChatQuality warmup',1); assert w.get('status')==200,w; return {}
    if engine=='llama':
        info=B.start_llama('llama_chat_quality_server.log'); w=B.raw_request('llama','ChatQuality warmup',1); assert w.get('status')==200,w; return {'start':info}
def cleanup(engine):
    if engine=='enr': B.unload_enr(); B.stop_enr_server()
    elif engine=='ollama': B.unload_ollama()
    elif engine=='llama': B.stop_llama()
    time.sleep(.3)

def chat(engine,prompt,max_tokens=384):
    if engine=='enr':
        return B.post(B.ENR_PORT,'/api/v1/chat',{'model':B.ENR_MODEL,'messages':[{'role':'user','content':prompt}],'max_tokens':max_tokens,'temperature':0,'top_p':1.0,'top_k':0,'repeat_penalty':1.0,'seed':42},timeout=600)
    if engine=='ollama':
        return B.post(B.OLLAMA_PORT,'/api/chat',{'model':B.OLLAMA_MODEL,'messages':[{'role':'user','content':prompt}],'stream':False,'keep_alive':'60m','options':{'temperature':0,'top_p':1.0,'top_k':0,'repeat_penalty':1.0,'seed':42,'num_predict':max_tokens,'num_ctx':8192}},timeout=600)
    if engine=='llama':
        return B.post(B.LLAMA_PORT,'/v1/chat/completions',{'model':'llama3.2-3b','messages':[{'role':'user','content':prompt}],'max_tokens':max_tokens,'temperature':0,'top_p':1.0,'top_k':0,'repeat_penalty':1.0,'seed':42},timeout=600)

def extract(engine,j):
    if engine=='enr':
        return {'text':j.get('content','') or '', 'prompt_tokens':j.get('prompt_tokens'), 'completion_tokens':j.get('completion_tokens'), 'finish_reason':j.get('finish_reason'), 'raw':{k:j.get(k) for k in ('error','backend','prefill_ms','decode_ms','ttft_ms')}}
    if engine=='ollama':
        msg=j.get('message') or {}; return {'text':msg.get('content','') or '', 'prompt_tokens':j.get('prompt_eval_count'), 'completion_tokens':j.get('eval_count'), 'finish_reason':j.get('done_reason'), 'raw':{k:j.get(k) for k in ('error','total_duration','load_duration','prompt_eval_duration','eval_duration')}}
    if engine=='llama':
        ch=(j.get('choices') or [{}])[0]; msg=ch.get('message') or {}; return {'text':msg.get('content','') or '', 'prompt_tokens':(j.get('usage') or {}).get('prompt_tokens'), 'completion_tokens':(j.get('usage') or {}).get('completion_tokens'), 'finish_reason':ch.get('finish_reason'), 'raw':{k:j.get(k) for k in ('error','usage')}}

data={'meta':{'started_at':B.now(),'model_sha256':B.MODEL_SHA,'categories':list(PROMPTS.keys()),'max_tokens':384,'sampling':{'temperature':0,'top_p':1.0,'top_k':0,'repeat_penalty':1.0,'seed':42},
              'template_note':'ENR/Ollama chat templates omit Today Date; llama-server uses GGUF chat_template which injects current Today Date via strftime_now.'},'engines':{},'comparisons':{}}
B.save_json(OUT,data)
for engine in ['enr','llama','ollama']:
    print('=== chat quality',engine,flush=True)
    setup=prep(engine); ed={'setup':setup,'categories':{}}; data['engines'][engine]=ed; B.save_json(OUT,data)
    for cat,prompt in PROMPTS.items():
        t0=time.time(); r=chat(engine,prompt,384); ex=extract(engine,r.get('json') or {})
        ex.update({'http_status':r.get('status'),'http_error':r.get('error'),'wall_ms':r.get('wall_ms')})
        ev=Q.eval_quality(cat,ex['text'],f'threeway_{engine}_{cat}_{int(time.time())}')
        ex['evaluation']=ev; ex['request_wall']=round((time.time()-t0)*1000,2)
        ed['categories'][cat]={'prompt':prompt,'prompt_chars':len(prompt),'result':ex}
        print(f'chatquality {engine} {cat} status={ex["http_status"]} pt={ex["prompt_tokens"]} ct={ex["completion_tokens"]} finish={ex["finish_reason"]} pass={ev.get("pass")} len={len(ex["text"])} wall={round(ex["request_wall"],1)} err={ex.get("raw",{}).get("error")}',flush=True)
        B.save_json(OUT,data)
    cleanup(engine)
comps={}
for cat in PROMPTS:
    e=data['engines']['enr']['categories'][cat]['result']; l=data['engines']['llama']['categories'][cat]['result']; o=data['engines']['ollama']['categories'][cat]['result']
    comps[cat]={'pass':{'enr':e['evaluation'].get('pass'),'llama':l['evaluation'].get('pass'),'ollama':o['evaluation'].get('pass')},
                'prompt_tokens':{'enr':e.get('prompt_tokens'),'llama':l.get('prompt_tokens'),'ollama':o.get('prompt_tokens')},
                'completion_tokens':{'enr':e.get('completion_tokens'),'llama':l.get('completion_tokens'),'ollama':o.get('completion_tokens')},
                'text_equal_enr_llama':e['text']==l['text'],'text_equal_enr_ollama':e['text']==o['text'],'text_equal_llama_ollama':l['text']==o['text'],
                'finish':{'enr':e.get('finish_reason'),'llama':l.get('finish_reason'),'ollama':o.get('finish_reason')}}
data['comparisons']=comps
data['summary']={'categories':len(PROMPTS),
                 'pass_enr':sum(1 for c in comps.values() if c['pass']['enr']),
                 'pass_llama':sum(1 for c in comps.values() if c['pass']['llama']),
                 'pass_ollama':sum(1 for c in comps.values() if c['pass']['ollama']),
                 'text_equal_enr_llama':sum(1 for c in comps.values() if c['text_equal_enr_llama']),
                 'text_equal_enr_ollama':sum(1 for c in comps.values() if c['text_equal_enr_ollama'])}
data['meta']['finished_at']=B.now(); B.save_json(OUT,data)
print('SUMMARY',data['summary'],flush=True); print('DONE',OUT,flush=True)
