#!/usr/bin/env python3
import csv, json, statistics, sys, time
from pathlib import Path
sys.path.insert(0,'/tmp/opencode/llama_adapter_2026-12-19_v2/scripts')
import bench_lib as B
OUT=B.RAW/'sustained_raw.json'; REQCSV=B.RAW/'sustained_requests.csv'
DURATION=float(sys.argv[1]) if len(sys.argv)>1 else 300.0
PROMPTS=B.PROMPTS['sets']['stability']
MAXTOK=128

def prep(engine):
    B.stop_enr_server(); B.unload_ollama(); B.stop_llama(); time.sleep(.3)
    if engine=='enr':
        B.start_enr_server('enr_sustained_server.log'); lr=B.load_enr(); assert lr.get('status')==200,lr
        w=B.raw_request('enr','Sustained warmup: hello',4); assert w.get('status')==200,w; return {'load':lr.get('json'),'load_wall_ms':lr.get('wall_ms')}
    if engine=='ollama':
        w=B.raw_request('ollama','Sustained warmup: hello',4); assert w.get('status')==200,w; return {}
    if engine=='llama':
        info=B.start_llama('llama_sustained_server.log'); w=B.raw_request('llama','Sustained warmup: hello',4); assert w.get('status')==200,w; return {'start':info}
def cleanup(engine):
    if engine=='enr': B.unload_enr(); B.stop_enr_server()
    elif engine=='ollama': B.unload_ollama()
    elif engine=='llama': B.stop_llama()
    time.sleep(.3)
def reload_check(engine):
    if engine=='enr':
        ur=B.unload_enr(); g1=B.gpu_snapshot(); lr=B.load_enr(); w=B.raw_request('enr','SustainedReload: hello',4)
        return {'unload_status':ur.get('status'),'gpu_after_unload':g1,'load_status':lr.get('status'),'load_wall_ms':lr.get('wall_ms'),'first_infer_status':w.get('status'),'first_infer':B.raw_summary('enr',w,{'kind':'reload'},4),'reload_ok':lr.get('status')==200 and w.get('status')==200}
    if engine=='ollama':
        B.unload_ollama(); g1=B.gpu_snapshot(); w=B.raw_request('ollama','SustainedReload: hello',4)
        return {'gpu_after_unload':g1,'first_infer_status':w.get('status'),'first_infer':B.raw_summary('ollama',w,{'kind':'reload'},4),'reload_ok':w.get('status')==200}
    if engine=='llama':
        t0=time.perf_counter(); B.stop_llama(); g1=B.gpu_snapshot(); info=B.start_llama('llama_sustained_reload.log'); w=B.raw_request('llama','SustainedReload: hello',4)
        return {'gpu_after_unload':g1,'load_ms':info['start_ms'],'first_infer_status':w.get('status'),'first_infer':B.raw_summary('llama',w,{'kind':'reload'},4),'reload_ok':w.get('status')==200}
def run():
    data={'meta':{'started_at':B.now(),'model_sha256':B.MODEL_SHA,'duration_per_engine_s':DURATION,'max_tokens':MAXTOK,'prompt_set':'stability (128 unique)','sampling':{'temperature':0,'top_p':1,'top_k':0,'repeat_penalty':1,'seed':42}},
          'engines':{}}
    B.save_json(OUT,data)
    tel=B.Telemetry(B.TEL/'sustained_telemetry.csv',interval=1.0); tel.start()
    fields=['engine','request_index','timestamp','elapsed_s','http_status','error','wall_ms','prompt_tokens','generated_tokens','prefill_ms','decode_ms','decode_tps','text_len','text_sha256']
    reqf=open(REQCSV,'w',newline='',encoding='utf-8'); reqw=csv.DictWriter(reqf,fieldnames=fields); reqw.writeheader()
    try:
        for engine in ['enr','llama','ollama']:
            print('=== sustained',engine,'duration',DURATION,flush=True); tel.set('sustained_setup',engine)
            setup=prep(engine); ed={'setup':setup,'requests':[],'sampling_gpu':[]}; data['engines'][engine]=ed; B.save_json(OUT,data)
            tel.set('sustained_run',engine)
            start=time.perf_counter(); idx=0; ok=0; fail=0; lat=[]; dec=[]; pre=[]; status_hist={}; failures=[]; gpu_mem=[]
            while True:
                elapsed=time.perf_counter()-start
                if elapsed>=DURATION: break
                p=PROMPTS[idx % len(PROMPTS)]
                text=f'Sustained{int(elapsed)}: '+p['text'] if False else p['text']
                # vary first word per cycle to avoid prompt prefix cache while keeping stability prompt shape
                text=f'Sustained{idx}: '+p['text']
                r=B.raw_request(engine,text,MAXTOK)
                rec=B.raw_summary(engine,r,{'kind':'sustained','index':idx,'basePrompt':B.prompt_meta(p),'textSha256':B.sha_text(text)},MAXTOK)
                rec.update({'request_index':idx,'elapsed_s':round(time.perf_counter()-start,3),'text_len':rec.get('text_len'),'text_sha256':rec.get('text_sha256')})
                rec.pop('text',None); rec.pop('tokens',None)
                ed['requests'].append(rec)
                row={'engine':engine,'request_index':idx,'timestamp':rec.get('timestamp'),'elapsed_s':rec['elapsed_s'],'http_status':rec.get('http_status'),'error':rec.get('error') or rec.get('http_error'),'wall_ms':rec.get('wall_ms'),'prompt_tokens':rec.get('prompt_tokens_reported'),'generated_tokens':rec.get('generated_tokens_reported'),'prefill_ms':rec.get('prefill_ms'),'decode_ms':rec.get('decode_ms'),'decode_tps':rec.get('decode_tps_gen_minus_1'),'text_len':rec.get('text_len'),'text_sha256':rec.get('text_sha256')}
                reqw.writerow(row); reqf.flush()
                st=str(rec.get('http_status')); status_hist[st]=status_hist.get(st,0)+1
                good=rec.get('http_status')==200 and not rec.get('error') and (rec.get('generated_tokens_reported') or 0)>0
                if good:
                    ok+=1; lat.append(rec.get('wall_ms') or 0); 
                    if rec.get('decode_tps_gen_minus_1') is not None: dec.append(rec['decode_tps_gen_minus_1'])
                    if rec.get('prefill_ms') is not None: pre.append(rec['prefill_ms'])
                else:
                    fail+=1
                    if len(failures)<50: failures.append({'index':idx,'elapsed_s':round(elapsed,2),'status':rec.get('http_status'),'error':rec.get('error') or rec.get('http_error'),'wall_ms':rec.get('wall_ms')})
                if idx%10==0:
                    g=B.gpu_snapshot(); gpu_mem.append({'elapsed_s':round(elapsed,2),'mem':g.get('gpu_mem_used_mib'),'util':g.get('gpu_util_pct')})
                idx+=1
                if idx%50==0:
                    print(f'sustained {engine} elapsed={elapsed:.1f}s req={idx} ok={ok} fail={fail} last_wall={rec.get("wall_ms")}',flush=True)
                    B.save_json(OUT,data)
            actual=time.perf_counter()-start
            ed['summary']={'actual_duration_s':round(actual,3),'requests':idx,'success':ok,'failures':fail,'status_hist':status_hist,
                           'mean_wall_ms':round(statistics.mean(lat),3) if lat else None,'median_wall_ms':round(statistics.median(lat),3) if lat else None,
                           'p95_wall_ms':round(sorted(lat)[int(0.95*(len(lat)-1))],3) if lat else None,
                           'median_decode_tps':round(statistics.median(dec),3) if dec else None,'median_prefill_ms':round(statistics.median(pre),3) if pre else None,
                           'gpu_mem_min':min([x['mem'] for x in gpu_mem if x['mem'] is not None],default=None),'gpu_mem_max':max([x['mem'] for x in gpu_mem if x['mem'] is not None],default=None),
                           'gpu_mem_samples':gpu_mem,'failures_sample':failures}
            tel.set('sustained_reload',engine); ed['reload']=reload_check(engine)
            B.save_json(OUT,data); print('sustained summary',engine,{k:v for k,v in ed['summary'].items() if k!='gpu_mem_samples'},'reload_ok',ed['reload'].get('reload_ok'),flush=True)
            cleanup(engine)
        tel.set('done','')
    finally:
        reqf.close(); tel.stop(); tel.join(timeout=3); data['meta']['finished_at']=B.now(); B.save_json(OUT,data)
    print('DONE',OUT,flush=True)
if __name__=='__main__': run()
