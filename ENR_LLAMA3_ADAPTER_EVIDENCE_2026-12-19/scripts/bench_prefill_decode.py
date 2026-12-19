#!/usr/bin/env python3
import json, statistics, sys, time
from pathlib import Path
sys.path.insert(0,'/tmp/opencode/llama_adapter_2026-12-19_v2/scripts')
import bench_lib as B

OUT=B.RAW/'prefill_decode_raw.json'
PROMPT_SETS=B.PROMPTS['sets']
PREFILL=[(32,'ttft_32'),(128,'ttft_128'),(512,'ttft_512'),(1024,'ctx_1024'),(2048,'ttft_2048'),(4096,'ctx_4096'),(8192,'ctx_8192'),(16384,'ctx_16384'),(32768,'ctx_32768')]
PREFILL_REPS={32:5,128:5,512:5,1024:3,2048:3,4096:2,8192:2,16384:2,32768:2}
DECODE=[32,128,256,512,1024]
DECODE_REPS={32:5,128:5,256:5,512:3,1024:3}

def prep_engine(engine):
    B.unload_enr(); B.unload_ollama(); B.stop_llama()
    time.sleep(0.5)
    if engine=='enr':
        lr=B.load_enr(); assert lr.get('status')==200, lr
        r=B.raw_request('enr','Benchmark warmup',1,opts_override={'top_p':0.9,'top_k':40,'repeat_penalty':1.1})
        assert r.get('status')==200, r
        return {'load':lr.get('json'),'load_wall_ms':lr.get('wall_ms'),'warm':B.raw_summary('enr',r,{'kind':'warmup'},1)}
    if engine=='ollama':
        r=B.raw_request('ollama','Benchmark warmup',1)
        assert r.get('status')==200, r
        time.sleep(0.2)
        return {'warm':B.raw_summary('ollama',r,{'kind':'warmup'},1),'ps':B.get(B.OLLAMA_PORT,'/api/ps').get('json')}
    if engine=='llama':
        info=B.start_llama('llama_prefill_decode_server.log')
        r=B.raw_request('llama','Benchmark warmup',1)
        assert r.get('status')==200, r
        return {'start':info,'warm':B.raw_summary('llama',r,{'kind':'warmup'},1),'props':B.get(B.LLAMA_PORT,'/props').get('json')}

def cleanup_engine(engine):
    if engine=='enr':
        try: B.unload_enr()
        except Exception: pass
    elif engine=='ollama':
        try: B.unload_ollama()
        except Exception: pass
    elif engine=='llama':
        try: B.stop_llama()
        except Exception: pass
    time.sleep(0.4)

def run():
    data={'meta':{'started_at':B.now(),'model_sha256':B.MODEL_SHA,'prompts_file':str(B.PROMPTS_PATH),'engines':['enr','llama','ollama'],
                  'prefill_sizes':[x[0] for x in PREFILL],'prefill_reps':PREFILL_REPS,'decode_sizes':DECODE,'decode_reps':DECODE_REPS,
                  'sampling':{'temperature':0,'top_p':1.0,'top_k':0,'repeat_penalty':1.0,'seed':42},
                  'notes':['ENR raw request prepends literal BOS text; llama-server /completion and Ollama raw=true add BOS themselves (verified by prompt token counts).',
                           'Llama.cpp server cache_prompt=false; ENR creates own session per request; Ollama model unloaded before each prefill request to avoid prompt cache reuse.']},
          'engines':{}}
    B.save_json(OUT,data)
    tel=B.Telemetry(B.TEL/'prefill_decode_telemetry.csv',interval=0.5); tel.start()
    try:
        for engine in ['enr','llama','ollama']:
            print('=== engine',engine,flush=True)
            tel.set('prefill_setup',engine)
            setup=prep_engine(engine)
            ed={'setup':setup,'prefill':{},'decode':{}}
            data['engines'][engine]=ed
            # prefill
            for target,setname in PREFILL:
                tel.set(f'prefill_{target}',engine)
                prompts=PROMPT_SETS[setname]
                rows=[]
                reps=PREFILL_REPS[target]
                for i in range(reps):
                    p=prompts[i % len(prompts)]
                    if engine=='ollama':
                        # clear residual prompt cache deterministically
                        try: B.unload_ollama()
                        except Exception: pass
                    t0=time.time(); r=B.raw_request(engine,p['text'],1)
                    rec=B.raw_summary(engine,r,B.prompt_meta(p),1)
                    rec['rep']=i; rec['target_tokens']=target; rec['phase']='prefill'
                    rows.append(rec)
                    print(f'prefill {engine} target={target} rep={i} pt={rec.get("prompt_tokens_reported")} prefill_ms={rec.get("prefill_ms")} tps={rec.get("prefill_tps_full_prompt") or rec.get("prefill_tps_engine")} status={rec.get("http_status")} err={rec.get("error") or rec.get("http_error")}',flush=True)
                    if r.get('status')!=200 or rec.get('error'):
                        print('  raw:',str(r.get('json') or r.get('raw_text'))[:500],flush=True)
                ed['prefill'][str(target)]=rows
                B.save_json(OUT,data)
            # decode
            base=PROMPT_SETS['gen_128']
            for target in DECODE:
                tel.set(f'decode_{target}',engine)
                rows=[]
                reps=DECODE_REPS[target]
                for i in range(reps):
                    p=base[i % len(base)]
                    # unique suffix keeps prompt out of prefix cache while preserving semantics; report actual prompt tokens
                    text=f'DecodeCase{target}_{i}: '+p['text']
                    r=B.raw_request(engine,text,target)
                    rec=B.raw_summary(engine,r,{'kind':'decode','targetTokens':target,'variant':i,'basePrompt':B.prompt_meta(p),'textSha256':B.sha_text(text),'textChars':len(text)},target)
                    rec['rep']=i; rec['target_generated_tokens']=target; rec['phase']='decode'
                    rows.append(rec)
                    print(f'decode {engine} target={target} rep={i} pt={rec.get("prompt_tokens_reported")} gen={rec.get("generated_tokens_reported")} prefill_ms={rec.get("prefill_ms")} decode_ms={rec.get("decode_ms")} dec_tps={rec.get("decode_tps_engine") or rec.get("decode_tps_gen_minus_1")} wall_ms={rec.get("wall_ms")} status={rec.get("http_status")} err={rec.get("error") or rec.get("http_error")}',flush=True)
                    if r.get('status')!=200 or rec.get('error'):
                        print('  raw:',str(r.get('json') or r.get('raw_text'))[:500],flush=True)
                ed['decode'][str(target)]=rows
                B.save_json(OUT,data)
            B.save_json(OUT,data)
            cleanup_engine(engine)
        tel.set('done','')
    finally:
        tel.stop(); tel.join(timeout=3)
        data['meta']['finished_at']=B.now()
        B.save_json(OUT,data)
    print('DONE',OUT,flush=True)

if __name__=='__main__': run()
