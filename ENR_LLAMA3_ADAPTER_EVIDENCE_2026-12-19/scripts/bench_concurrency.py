#!/usr/bin/env python3
import concurrent.futures as cf, json, statistics, sys, threading, time
from pathlib import Path
sys.path.insert(0,'/tmp/opencode/llama_adapter_2026-12-19_v2/scripts')
import bench_lib as B

OUT=B.RAW/'concurrency_raw.json'
LEVELS=[1,2,4,8]
REQUESTS_PER_LEVEL=20
MAX_TOKENS=32

def prep(engine):
    B.unload_enr(); B.unload_ollama(); B.stop_llama(); time.sleep(.4)
    if engine=='enr':
        lr=B.load_enr(); assert lr.get('status')==200,lr
        r=B.raw_request('enr','Conc warmup',4); assert r.get('status')==200,r
        return {'load':lr.get('json'),'load_wall_ms':lr.get('wall_ms')}
    if engine=='ollama':
        r=B.raw_request('ollama','Conc warmup',4); assert r.get('status')==200,r
        time.sleep(.2)
        return {'warm':B.raw_summary('ollama',r,{'kind':'warmup'},4)}
    if engine=='llama':
        info=B.start_llama('llama_concurrency_server.log')
        r=B.raw_request('llama','Conc warmup',4); assert r.get('status')==200,r
        return {'start':info}

def cleanup(engine):
    if engine=='enr': B.unload_enr()
    elif engine=='ollama': B.unload_ollama()
    elif engine=='llama': B.stop_llama()
    time.sleep(.3)

def run():
    data={'meta':{'started_at':B.now(),'model_sha256':B.MODEL_SHA,'levels':LEVELS,'requests_per_level':REQUESTS_PER_LEVEL,
                  'max_tokens':MAX_TOKENS,'sampling':{'temperature':0,'top_p':1,'top_k':0,'repeat_penalty':1,'seed':42},
                  'note':'Each request uses a unique Case prefix to defeat prompt prefix cache; requests launched via barrier.'},'engines':{}}
    B.save_json(OUT,data)
    tel=B.Telemetry(B.TEL/'concurrency_telemetry.csv',interval=0.5); tel.start()
    try:
        for engine in ['enr','llama','ollama']:
            print('=== concurrency',engine,flush=True); tel.set('concurrency_setup',engine)
            setup=prep(engine); ed={'setup':setup,'levels':{}}; data['engines'][engine]=ed
            baseprompt=B.PROMPTS['sets']['conc_32']
            for level in LEVELS:
                tel.set(f'concurrency_{level}',engine)
                start_evt=threading.Event()
                t_global=[None]
                def one(i):
                    p=baseprompt[i % len(baseprompt)]
                    text=f'Concurrency{level}_{i}: '+p['text']
                    meta={'kind':'concurrency','targetTokens':32,'level':level,'index':i,'basePrompt':B.prompt_meta(p),'textSha256':B.sha_text(text),'textChars':len(text)}
                    start_evt.wait()
                    t0=time.perf_counter()
                    r=B.raw_request(engine,text,MAX_TOKENS)
                    cw=(time.perf_counter()-t0)*1000.0
                    rec=B.raw_summary(engine,r,meta,MAX_TOKENS)
                    rec['client_wall_ms']=round(cw,4); rec['level']=level; rec['index']=i
                    return rec
                rows=[None]*REQUESTS_PER_LEVEL
                with cf.ThreadPoolExecutor(max_workers=level) as pool:
                    futs=[pool.submit(one,i) for i in range(REQUESTS_PER_LEVEL)]
                    time.sleep(0.05)
                    t_global[0]=time.perf_counter()
                    start_evt.set()
                    for f in cf.as_completed(futs):
                        rec=f.result(); rows[rec['index']]=rec
                wall_s=time.perf_counter()-t_global[0]
                ok=[r for r in rows if r.get('http_status')==200 and not r.get('error') and (r.get('generated_tokens_reported') or 0)>0]
                total_gen=sum((r.get('generated_tokens_reported') or 0) for r in ok)
                lat=sorted((r.get('client_wall_ms') or 0) for r in rows)
                dec=[r.get('decode_tps_gen_minus_1') or r.get('decode_tps_engine') for r in ok]
                ttft=[r.get('ttft_ms') or r.get('prefill_ms') for r in ok]
                level_rec={'level':level,'requests':len(rows),'success':len(ok),'failures':len(rows)-len(ok),'wall_s':round(wall_s,4),
                           'aggregate_generated_tps':round(total_gen/wall_s,3) if wall_s>0 else None,
                           'total_generated_tokens':total_gen,
                           'per_request_decode_tps_median':round(statistics.median([x for x in dec if x is not None]),3) if dec else None,
                           'latency_ms':{'min':lat[0] if lat else None,'median':round(statistics.median(lat),3) if lat else None,
                                         'p95':lat[int(0.95*(len(lat)-1))] if lat else None,'max':lat[-1] if lat else None},
                           'ttft_ms':{'min':min(ttft) if ttft else None,'median':round(statistics.median(ttft),3) if ttft else None,'p95':sorted(ttft)[int(0.95*(len(ttft)-1))] if ttft else None,'max':max(ttft) if ttft else None},
                           'errors':[{'index':r['index'],'status':r.get('http_status'),'error':r.get('error') or r.get('http_error')} for r in rows if r not in ok][:20],
                           'rows':rows}
                ed['levels'][str(level)]=level_rec
                print(f'conc {engine} level={level} ok={len(ok)}/{len(rows)} wall={wall_s:.3f}s agg_tps={level_rec["aggregate_generated_tps"]} p95_ms={level_rec["latency_ms"]["p95"]} dec_tps={level_rec["per_request_decode_tps_median"]}',flush=True)
                B.save_json(OUT,data)
            # ENR shared-session concurrency check
            if engine=='enr':
                tel.set('shared_session',engine)
                # create explicit session by first request with session_id then two concurrent requests sharing it
                sid='audit-shared-session'
                preq={'model':B.ENR_MODEL,'prompt':B.BOS+'Shared session seed','max_tokens':1,'temperature':0,'top_p':1,'top_k':0,'repeat_penalty':1,'seed':42,'session_id':sid}
                pr=B.post(B.ENR_PORT,'/api/v1/inference',preq,timeout=120)
                bar=threading.Barrier(3); res=[]
                def shared(i):
                    body={'model':B.ENR_MODEL,'prompt':B.BOS+f'Shared {i}: hello','max_tokens':4,'temperature':0,'top_p':1,'top_k':0,'repeat_penalty':1,'seed':42,'session_id':sid}
                    bar.wait(); t0=time.perf_counter(); r=B.post(B.ENR_PORT,'/api/v1/inference',body,timeout=120); cw=(time.perf_counter()-t0)*1000
                    return {'index':i,'status':r.get('status'),'wall_ms':round(cw,3),'json':r.get('json'),'error':r.get('error')}
                with cf.ThreadPoolExecutor(max_workers=2) as pool:
                    fs=[pool.submit(shared,i) for i in range(2)]; bar.wait()
                    for f in fs: res.append(f.result())
                ed['shared_session']={'seed_status':pr.get('status'),'results':res}
                B.save_json(OUT,data)
                print('shared session ENR',[(x['status'],x['wall_ms'],(x.get('json') or {}).get('reason'),(x.get('json') or {}).get('error')) for x in res],flush=True)
            cleanup(engine)
        tel.set('done','')
    finally:
        tel.stop(); tel.join(timeout=3); data['meta']['finished_at']=B.now(); B.save_json(OUT,data)
    print('DONE',OUT,flush=True)
if __name__=='__main__': run()
