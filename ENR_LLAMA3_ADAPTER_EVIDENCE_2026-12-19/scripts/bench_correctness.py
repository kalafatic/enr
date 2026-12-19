#!/usr/bin/env python3
import json, re, sys, time
from pathlib import Path
sys.path.insert(0,'/tmp/opencode/llama_adapter_2026-12-19_v2/scripts')
import bench_lib as B

OUT=B.RAW/'correctness_20prompts_raw.json'
PROMPTS=[
 ('factual_capital','What is the capital of France? Answer with just the city name.',96),
 ('factual_planet','Which planet is known as the Red Planet? Answer with one word.',32),
 ('instruction_math','Compute 17 * 23 and respond with only the final integer.',32),
 ('logic','All Bloops are Razzies. All Razzies are Lazzies. Are all Bloops definitely Lazzies? Answer yes or no and one sentence of explanation.',96),
 ('math_work','A train travels 60 km/h for 2.5 hours, then 80 km/h for 1.5 hours. What is the total distance in km? Show your work and state the final numeric answer.',160),
 ('instructions','List exactly 3 bullet points, each starting with "- ", explaining why unit tests matter. Do not include any other text, heading, or blank line.',128),
 ('json','Return only valid JSON (no markdown fences, no extra text). It must have exactly these keys: name (string), age (integer), skills (array of exactly 2 strings). Use the values Ada Lovelace, 36, Java, CUDA.',128),
 ('java','Write a complete Java class named Solution with a public static int sumEven(int[] a) method that returns the sum of all even integers in the array. Output only Java code, no markdown fences.',256),
 ('debug','Fix the bug in this Java method so it returns the maximum element of a non-empty array, including negative numbers:\n\npublic static int max(int[] a) { int m = 0; for (int i = 1; i < a.length; i++) if (a[i] > m) m = a[i]; return m; }\n\nOutput only the corrected method as part of a complete Java class named Solution, no markdown fences.',256),
 ('multiparagraph','Write two short paragraphs explaining why caching improves database performance.',160),
 ('code_python','Write a Python function named fib(n) that returns the n-th Fibonacci number using iteration. Output only code.',160),
 ('json_nested','Return only valid JSON with keys title (string), tags (array of 3 strings), and published (boolean). Use title "ENR", tags ["a","b","c"], published true.',128),
 ('repeat_tokens','Repeat the exact token "banana" 12 times separated by single spaces. Output nothing else.',96),
 ('special_tokens','Explain what the literal token <|begin_of_text|> means in a Llama chat template, in one sentence.',128),
 ('instruction_reverse','Write the numbers 1 through 10 in descending order, separated by commas. Output only the list.',96),
 ('stop_probe','Reply with exactly: ALPHA STOP OMEGA',64),
 ('code_sql','Write a single SQL query selecting id and name from users ordered by name ascending. Output only SQL.',96),
 ('summary','Summarize the following in one sentence: The quick brown fox jumps over the lazy dog while the sun sets behind the hills.',96),
 ('capital_long','Give the capital city of Japan and the country it is in. Answer in one short sentence.',96),
 ('context_hint','Read this note and answer with the code: The hidden code is ORION-7421. What is the hidden code?',64),
]

def prep(engine):
    B.stop_enr_server(); B.unload_ollama(); B.stop_llama(); time.sleep(.3)
    if engine=='enr':
        B.start_enr_server('enr_correctness_server.log'); lr=B.load_enr(); assert lr.get('status')==200,lr
        w=B.raw_request('enr','Correctness warmup',1); assert w.get('status')==200,w
        return {'load':lr.get('json')}
    if engine=='ollama':
        w=B.raw_request('ollama','Correctness warmup',1); assert w.get('status')==200,w
        return {'warm':B.raw_summary('ollama',w,{'kind':'warmup'},1)}
    if engine=='llama':
        info=B.start_llama('llama_correctness_server.log'); w=B.raw_request('llama','Correctness warmup',1); assert w.get('status')==200,w
        return {'start':info}

def cleanup(engine):
    if engine=='enr': B.unload_enr(); B.stop_enr_server()
    elif engine=='ollama': B.unload_ollama()
    elif engine=='llama': B.stop_llama()
    time.sleep(.3)

def eval_prompt(pid,text,meta):
    t=text or ''; ev={}
    if pid=='json':
        raw=t.strip(); fences='```' in raw
        if fences:
            m=re.search(r'```(?:json)?\s*(.*?)```',raw,re.S)
            if m: raw=m.group(1).strip()
        try:
            obj=json.loads(raw); ev={'pass':set(obj.keys())=={'name','age','skills'} and obj.get('name')=='Ada Lovelace' and obj.get('age')==36 and obj.get('skills')==['Java','CUDA'] and not fences,'fences':fences,'parsed':True}
        except Exception as e: ev={'pass':False,'fences':fences,'parsed':False,'error':repr(e)}
    elif pid=='json_nested':
        raw=t.strip(); fences='```' in raw
        if fences:
            m=re.search(r'```(?:json)?\s*(.*?)```',raw,re.S)
            if m: raw=m.group(1).strip()
        try:
            obj=json.loads(raw); ev={'pass':obj.get('title')=='ENR' and obj.get('tags')==['a','b','c'] and obj.get('published') is True and not fences,'fences':fences}
        except Exception as e: ev={'pass':False,'fences':fences,'error':repr(e)}
    elif pid=='instructions':
        lines=[l for l in t.splitlines() if l.strip()!='']
        ev={'pass':len(lines)==3 and all(l.startswith('- ') for l in lines) and len(t.splitlines())==3,'lines':lines[:6]}
    elif pid=='instruction_reverse':
        ev={'pass':re.sub(r'\s+','',t).strip()=='10,9,8,7,6,5,4,3,2,1'}
    elif pid=='repeat_tokens':
        ev={'pass':t.strip()==' '.join(['banana']*12)}
    elif pid=='context_hint':
        ev={'pass':'ORION-7421' in t}
    elif pid=='math_work':
        ev={'pass':'270' in t}
    elif pid=='instruction_math':
        ev={'pass':'391' in t}
    elif pid=='factual_capital':
        ev={'pass':'paris' in t.lower()}
    elif pid=='factual_planet':
        ev={'pass':'mars' in t.lower()}
    else:
        ev={'pass':None}
    return ev

def run():
    data={'meta':{'started_at':B.now(),'model_sha256':B.MODEL_SHA,'n_prompts':len(PROMPTS),'sampling':{'temperature':0,'top_p':1,'top_k':0,'repeat_penalty':1,'seed':42},
                  'prompt_parity':'ENR raw request prepends BOS text; Ollama raw=true and llama-server /completion add BOS automatically; prompt token counts recorded and compared.',
                  'notes':'Blocking raw completion APIs; max tokens per prompt listed; no chat template involved in this table.'},
          'engines':{},'comparisons':{}}
    B.save_json(OUT,data)
    for engine in ['enr','llama','ollama']:
        print('=== correctness',engine,flush=True)
        setup=prep(engine); ed={'setup':setup,'prompts':{}}; data['engines'][engine]=ed;B.save_json(OUT,data)
        for pid,prompt,maxtok in PROMPTS:
            t0=time.time(); r=B.raw_request(engine,prompt,maxtok,return_tokens=(engine=='llama'))
            rec=B.raw_summary(engine,r,{'kind':'correctness','id':pid,'max_tokens':maxtok,'textSha256':B.sha_text(prompt)},maxtok)
            rec['id']=pid; rec['prompt']=prompt; rec['eval']=eval_prompt(pid,rec.get('text',''),rec); rec['request_wall']=round((time.time()-t0)*1000,2)
            if engine=='llama':
                # include raw stop fields/ timings cache_n
                j=r.get('json') or {}; rec['cache_n']=(j.get('timings') or {}).get('cache_n'); rec['raw_tokens_len']=len(j.get('tokens') or [])
            ed['prompts'][pid]=rec
            print(f'correctness {engine} {pid} pt={rec.get("prompt_tokens_reported")} gen={rec.get("generated_tokens_reported")} reason={rec.get("reason")} textlen={rec.get("text_len")} sha={str(rec.get("text_sha256"))[:10]} eval={rec["eval"].get("pass")} err={rec.get("error")}',flush=True)
            B.save_json(OUT,data)
        cleanup(engine)
    # comparisons
    enr=data['engines']['enr']['prompts']; lla=data['engines']['llama']['prompts']; oll=data['engines']['ollama']['prompts']
    comps={}
    for pid,_,_ in PROMPTS:
        e,l,o=enr[pid],lla[pid],oll[pid]
        eids=e.get('tokens') or []; lids=l.get('tokens') or []
        first_diff=next((i for i,(a,b) in enumerate(zip(eids,lids)) if a!=b),None)
        comps[pid]={'enr_vs_llama_text_equal':e.get('text')==l.get('text'),'enr_vs_ollama_text_equal':e.get('text')==o.get('text'),
                    'enr_vs_llama_token_seq_equal':eids==lids,'enr_vs_llama_first_diff_index':first_diff,
                    'prompt_tokens':{'enr':e.get('prompt_tokens_reported'),'llama':l.get('prompt_tokens_reported'),'ollama':o.get('prompt_tokens_reported')},
                    'generated_tokens':{'enr':e.get('generated_tokens_reported'),'llama':l.get('generated_tokens_reported'),'ollama':o.get('generated_tokens_reported')},
                    'reason':{'enr':e.get('reason'),'llama':l.get('reason'),'ollama':o.get('reason')},
                    'eval_pass':{'enr':e['eval'].get('pass'),'llama':l['eval'].get('pass'),'ollama':o['eval'].get('pass')},
                    'enr_first_token':eids[0] if eids else None,'llama_first_token':lids[0] if lids else None}
    data['comparisons']=comps
    data['summary']={'prompts':len(PROMPTS),
                     'prompt_tokens_all_equal':all(c['prompt_tokens']['enr']==c['prompt_tokens']['llama']==c['prompt_tokens']['ollama'] for c in comps.values()),
                     'enr_vs_llama_text_equal':sum(1 for c in comps.values() if c['enr_vs_llama_text_equal']),
                     'enr_vs_ollama_text_equal':sum(1 for c in comps.values() if c['enr_vs_ollama_text_equal']),
                     'enr_vs_llama_token_seq_equal':sum(1 for c in comps.values() if c['enr_vs_llama_token_seq_equal']),
                     'first_token_equal_enr_llama':sum(1 for c in comps.values() if c['enr_first_token'] is not None and c['enr_first_token']==c['llama_first_token']),
                     'llama_vs_ollama_text_equal':sum(1 for c in comps.values() if lla[pid]['text']==oll[pid]['text'] for pid in [k for k in lla]) if False else sum(1 for pid in [p[0] for p in PROMPTS] if lla[pid]['text']==oll[pid]['text'])}
    data['meta']['finished_at']=B.now(); B.save_json(OUT,data)
    print('SUMMARY',data['summary'],flush=True)
    print('DONE',OUT,flush=True)
if __name__=='__main__': run()
