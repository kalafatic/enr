#!/usr/bin/env python3
import json, statistics, sys, threading, time
from pathlib import Path
sys.path.insert(0,'/tmp/opencode/llama_adapter_2026-12-19_v2/scripts')
import bench_lib as B

OUT=B.RAW/'lifecycle_memory_raw.json'
CYCLES=100
CTX_LENGTHS=[4096,8192,16384,32768]
# nominal KV formula: layers*2(K,V)*kv_heads*head_dim*ctx*bytes
NOMINAL={'f16_mib':lambda n: 28*2*8*128*n*2/1024/1024,'f32_mib':lambda n: 28*2*8*128*n*4/1024/1024}

def gpu_used():
    try:
        return float(B.gpu_snapshot().get('gpu_mem_used_mib') or 0)
    except Exception: return 0.0

class PeakPoller(threading.Thread):
    def __init__(self,interval=0.08):
        super().__init__(daemon=True); self.interval=interval; self.stop_ev=threading.Event(); self.peak=0.0; self.samples=[]
    def run(self):
        while not self.stop_ev.is_set():
            v=gpu_used(); self.samples.append(v); self.peak=max(self.peak,v); self.stop_ev.wait(self.interval)
    def stop(self): self.stop_ev.set(); self.join(timeout=2)

def clean_all(keep_enr=False):
    try: B.unload_enr()
    except Exception: pass
    try: B.unload_ollama()
    except Exception: pass
    try: B.stop_llama()
    except Exception: pass
    if not keep_enr:
        B.stop_enr_server()
    time.sleep(.4)

def measure_ctx_peaks(engine, loaded_used):
    out={}
    for n in CTX_LENGTHS:
        p=B.PROMPTS['sets'][f'ctx_{n}'][0]
        poll=PeakPoller(); poll.start()
        t0=time.perf_counter(); r=B.raw_request(engine,p['text'],1); wall=(time.perf_counter()-t0)*1000
        poll.stop()
        rec=B.raw_summary(engine,r,B.prompt_meta(p),1)
        rec.update({'peak_gpu_mib':poll.peak,'loaded_gpu_mib':loaded_used,'delta_peak_mib':round(poll.peak-loaded_used,2),
                    'nominal_kv_f16_mib':round(NOMINAL['f16_mib'](n),2),'nominal_kv_f32_mib':round(NOMINAL['f32_mib'](n),2),
                    'wall_ms':round(wall,3),'rss':B.rss_snapshot()})
        out[str(n)]=rec
        print(f'mem {engine} ctx={n} pt={rec.get("prompt_tokens_reported")} peak={poll.peak} loaded={loaded_used} delta={rec["delta_peak_mib"]} prefill_ms={rec.get("prefill_ms")} status={rec.get("http_status")} err={rec.get("error")}',flush=True)
    return out

def decode_memory(engine, loaded_used):
    p=B.PROMPTS['sets']['gen_128'][0]
    poll=PeakPoller(); poll.start()
    r=B.raw_request(engine,'DecodeMemoryCase: '+p['text'],512)
    poll.stop()
    rec=B.raw_summary(engine,r,{'kind':'decode_memory','targetTokens':512},512)
    rec.update({'peak_gpu_mib':poll.peak,'loaded_gpu_mib':loaded_used,'delta_peak_mib':round(poll.peak-loaded_used,2),'rss':B.rss_snapshot()})
    print(f'mem-decode {engine} peak={poll.peak} loaded={loaded_used} delta={rec["delta_peak_mib"]} gen={rec.get("generated_tokens_reported")} dec_ms={rec.get("decode_ms")} status={rec.get("http_status")}',flush=True)
    return rec

def memory_phase(engine,data):
    clean_all()
    baseline=B.gpu_snapshot(); rss0=B.rss_snapshot()
    print(f'=== memory {engine} baseline_gpu={baseline.get("gpu_mem_used_mib")}',flush=True)
    res={'baseline_idle':baseline,'baseline_rss':rss0,'ctx':{},'decode':{}}
    if engine=='enr':
        srv=B.start_enr_server('enr_memory_server.log')
        res['server_start']=srv
        lr=B.load_enr(); res['load_api']={'status':lr.get('status'),'wall_ms':lr.get('wall_ms'),'error':lr.get('error'),'json':lr.get('json')}
        assert lr.get('status')==200, lr
        w=B.raw_request('enr','Memory warmup: hello',4); assert w.get('status')==200,w
        loaded=B.gpu_snapshot(); loaded_used=loaded.get('gpu_mem_used_mib')
        res['loaded']=loaded; res['loaded_rss']=B.rss_snapshot(); res['loaded_models']=B.get(B.ENR_PORT,'/api/v1/models').get('json')
        res['ctx']=measure_ctx_peaks('enr',loaded_used)
        res['decode']=decode_memory('enr',loaded_used)
        ur=B.unload_enr(); res['unload_api']=ur.get('status'); time.sleep(.5)
        res['after_unload']=B.gpu_snapshot(); res['after_unload_rss']=B.rss_snapshot()
        B.stop_enr_server(); time.sleep(.5); res['after_server_stop']=B.gpu_snapshot()
    elif engine=='ollama':
        w=B.raw_request('ollama','Memory warmup: hello',4); assert w.get('status')==200,w
        res['warmup']=B.raw_summary('ollama',w,{'kind':'warmup'},4)
        loaded=B.gpu_snapshot(); loaded_used=loaded.get('gpu_mem_used_mib')
        res['loaded']=loaded; res['loaded_rss']=B.rss_snapshot(); res['ps']=B.get(B.OLLAMA_PORT,'/api/ps').get('json')
        res['ctx']=measure_ctx_peaks('ollama',loaded_used)
        res['decode']=decode_memory('ollama',loaded_used)
        res['ps_after_decode']=B.get(B.OLLAMA_PORT,'/api/ps').get('json')
        B.unload_ollama(); res['after_unload']=B.gpu_snapshot(); res['after_unload_ps']=B.get(B.OLLAMA_PORT,'/api/ps').get('json')
    elif engine=='llama':
        srv=B.start_llama('llama_memory_server.log'); res['server_start']=srv
        w=B.raw_request('llama','Memory warmup: hello',4); assert w.get('status')==200,w
        res['warmup']=B.raw_summary('llama',w,{'kind':'warmup'},4)
        loaded=B.gpu_snapshot(); loaded_used=loaded.get('gpu_mem_used_mib')
        res['loaded']=loaded; res['loaded_rss']=B.rss_snapshot()
        res['ctx']=measure_ctx_peaks('llama',loaded_used)
        res['decode']=decode_memory('llama',loaded_used)
        t0=time.perf_counter(); B.stop_llama(); res['unload_ms']=round((time.perf_counter()-t0)*1000,3)
        time.sleep(.5); res['after_unload']=B.gpu_snapshot()
    data['memory'][engine]=res; B.save_json(OUT,data)

def lifecycle_phase(engine,data,cycles):
    clean_all()
    base=B.gpu_snapshot(); print(f'=== lifecycle {engine} cycles={cycles} base_gpu={base.get("gpu_mem_used_mib")}',flush=True)
    out={'baseline_idle':base,'cycles':[],'checkpoints':[]}
    if engine=='enr': B.start_enr_server('enr_lifecycle_server.log')
    elif engine=='ollama': pass
    elif engine=='llama': pass
    try:
        for c in range(cycles):
            rec={'cycle':c}
            try:
                t0=time.perf_counter()
                if engine=='enr':
                    B.unload_enr()
                    t1=time.perf_counter(); lr=B.load_enr(timeout=300); load_ms=(time.perf_counter()-t1)*1000
                    rec['load_status']=lr.get('status'); rec['load_error']=lr.get('error') or (lr.get('json') or {}).get('error'); rec['load_ms']=round(load_ms,3)
                    if lr.get('status')!=200: raise RuntimeError('load failed '+str(lr))
                    st=B.rss_snapshot()
                    ir=B.raw_request('enr',f'LifecycleCycle{c}: hello',1); rec['first_infer']=B.raw_summary('enr',ir,{'kind':'lifecycle','cycle':c},1)
                    t2=time.perf_counter(); ur=B.unload_enr(); rec['unload_ms']=round((time.perf_counter()-t2)*1000,3); rec['unload_status']=ur.get('status')
                elif engine=='ollama':
                    # ensure unloaded before timing
                    B.unload_ollama()
                    t1=time.perf_counter(); ir=B.raw_request('ollama',f'LifecycleCycle{c}: hello',1)
                    rec['load_ms']=round((time.perf_counter()-t1)*1000,3); rec['load_status']=200 if ir.get('status')==200 else ir.get('status')
                    rec['load_error']=ir.get('error') or (ir.get('json') or {}).get('error')
                    rec['first_infer']=B.raw_summary('ollama',ir,{'kind':'lifecycle','cycle':c},1)
                    t2=time.perf_counter(); ps=B.unload_ollama(); rec['unload_ms']=round((time.perf_counter()-t2)*1000,3); rec['unload_status']=200 if not (ps or {}).get('models') else 500
                elif engine=='llama':
                    srv=B.start_llama('llama_lifecycle_server.log',timeout=120); rec['load_ms']=srv['start_ms']; rec['load_status']=200
                    t2=time.perf_counter(); ir=B.raw_request('llama',f'LifecycleCycle{c}: hello',1); rec['first_infer']=B.raw_summary('llama',ir,{'kind':'lifecycle','cycle':c},1)
                    rec['infer_wall_ms']=round((time.perf_counter()-t2)*1000,3)
                    t3=time.perf_counter(); B.stop_llama(); rec['unload_ms']=round((time.perf_counter()-t3)*1000,3); rec['unload_status']=200
                rec['gpu_after_cycle']=B.gpu_snapshot(); rec['rss_after_cycle']=B.rss_snapshot()
                ok=(rec.get('load_status')==200 and (rec.get('first_infer') or {}).get('http_status')==200 and ((rec.get('first_infer') or {}).get('generated_tokens_reported') or 0)>0 and rec.get('unload_status')==200)
                rec['ok']=bool(ok)
            except Exception as e:
                rec['ok']=False; rec['exception']=repr(e); rec['gpu_after_cycle']=B.gpu_snapshot()
            out['cycles'].append(rec)
            if c==0 or (c+1)%10==0:
                cp={'cycle':c+1,'gpu_after_unload':B.gpu_snapshot(),'rss':B.rss_snapshot()}
                out['checkpoints'].append(cp)
                print(f'lifecycle {engine} cycle={c+1} ok={rec.get("ok")} load_ms={rec.get("load_ms")} unload_ms={rec.get("unload_ms")} gpu={cp["gpu_after_unload"].get("gpu_mem_used_mib")} first_infer_ms={(rec.get("first_infer") or {}).get("wall_ms")}',flush=True)
            if c%20==0: B.save_json(OUT,data)
    finally:
        if engine=='enr': B.stop_enr_server()
        elif engine=='llama': B.stop_llama()
        elif engine=='ollama':
            try: B.unload_ollama()
            except Exception: pass
    okc=sum(1 for r in out['cycles'] if r.get('ok'))
    loads=[r.get('load_ms') for r in out['cycles'] if r.get('ok') and r.get('load_ms') is not None]
    unloads=[r.get('unload_ms') for r in out['cycles'] if r.get('ok') and r.get('unload_ms') is not None]
    gpus=[c['gpu_after_unload'].get('gpu_mem_used_mib') for c in out['checkpoints'] if c['gpu_after_unload'].get('gpu_mem_used_mib') is not None]
    out['summary']={'cycles':cycles,'successful':okc,'failed':cycles-okc,'load_ms_median':round(statistics.median(loads),3) if loads else None,
                    'unload_ms_median':round(statistics.median(unloads),3) if unloads else None,
                    'gpu_checkpoint_min':min(gpus) if gpus else None,'gpu_checkpoint_max':max(gpus) if gpus else None,
                    'gpu_drift_mib':round(max(gpus)-min(gpus),2) if gpus else None}
    data['lifecycle'][engine]=out; B.save_json(OUT,data)
    print('lifecycle summary',engine,out['summary'],flush=True)

def run():
    data={'meta':{'started_at':B.now(),'model_sha256':B.MODEL_SHA,'lifecycle_cycles':CYCLES,'ctx_lengths':CTX_LENGTHS,
                  'nominal_kv_per_token_f16_mib':NOMINAL['f16_mib'](1),'nominal_kv_per_token_f32_mib':NOMINAL['f32_mib'](1),
                  'notes':['Individual engines isolated; ENR server process, llama-server process, and Ollama model are unloaded/stopped between engines.',
                           'OS page cache is not dropped (no root); llama-server and ENR lifecycle cycles are process/model restarts with warm filesystem cache unless first cycle.',
                           'GPU baseline includes desktop/other fixed processes (~1259 MiB); measured deltas are relative to explicit loaded baseline.']},'memory':{},'lifecycle':{}}
    B.save_json(OUT,data)
    for engine in ['enr','ollama','llama']:
        memory_phase(engine,data)
    for engine in ['enr','ollama','llama']:
        lifecycle_phase(engine,data,CYCLES)
    data['meta']['finished_at']=B.now(); B.save_json(OUT,data)
    print('DONE',OUT,flush=True)
if __name__=='__main__': run()
