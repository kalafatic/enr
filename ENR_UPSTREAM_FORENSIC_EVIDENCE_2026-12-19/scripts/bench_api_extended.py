#!/usr/bin/env python3
"""Long-context and concurrency ENR vs Ollama benchmark (isolated server)."""
import hashlib, http.client, json, os, re, signal, statistics, subprocess, sys, threading, time
from datetime import datetime
from pathlib import Path

BASE = Path('/tmp/opencode/enr_upstream_analysis_2026-12-19')
RAW = BASE / 'raw'; LOGS = BASE / 'logs'
RAW.mkdir(parents=True, exist_ok=True); LOGS.mkdir(parents=True, exist_ok=True)
ENR_PORT = 28793
ENR_CONFIG = '/tmp/opencode/llama_adapter_2026-12-19_v2/enr/enr.yaml'
ENR_CP = Path('/tmp/opencode/enr_remediation/server_cp.txt').read_text().strip() + ':/tmp/opencode/enr_comprehensive'
ENR_JAVA = '/usr/lib/jvm/java-25-openjdk-amd64/bin/java'
ENR_MODEL_PATH = '/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf'
ENR_MODEL_ID = 'Llama-3.2-3B-Instruct-Q4_K_M'
OLLAMA_PORT = 11434
OLLAMA_MODEL = 'llama3.2:3b'
SYSTEM_PROMPT = 'You are a helpful assistant. Follow the user instructions exactly.'
BASE_SENT = ('The quick brown fox jumps over the lazy dog near the quiet river bank '
             'while the morning sun rises over distant hills. ')
LONG_FILLER = (
    'Distributed consensus algorithms coordinate replicated state machines across unreliable networks. '
    'A leader proposes an ordered log of commands, followers acknowledge entries, and commit rules '
    'guarantee that every healthy replica applies the same sequence. Terms, epochs, quorum intersection, '
    'and durable write-ahead logs prevent split-brain outcomes during partitions and restarts. '
    'Consistent hashing distributes keys across shards while rebalancing moves only a fraction of data. '
    'Database storage engines combine buffered I/O, write-ahead logging, checkpointing, and compaction '
    'to balance durability with throughput. Compilers translate intermediate representations through '
    'analysis, optimization, register allocation, and instruction selection before emitting machine code. '
    'Network protocols layer framing, retransmission, congestion control, and multiplexing over packet '
    'transport. Operating systems schedule threads, isolate address spaces, manage virtual memory, and '
    'mediate device access. These engineering topics appear repeatedly with varied phrasing so the '
    'long context contains realistic technical text rather than a single repeated sentence. '
)
LONG_TARGETS = [4096, 8192, 16384, 32768]
LONG_REPS = 2
CONC_LEVELS = [1, 2, 4, 8]
CONC_MAX_TOKENS = 64
CONC_REPS = 2
COMMON_REQ = {'temperature': 0, 'top_p': 1.0, 'top_k': 0, 'repeat_penalty': 1.0, 'seed': 42}
OLLAMA_NUM_CTX = 40960
RAW_RECORDS = []

def now_iso(): return datetime.now().astimezone().isoformat(timespec='milliseconds')
def sha256_text(s): return hashlib.sha256((s or '').encode()).hexdigest()

def http_req(port, method, path, payload=None, timeout=900):
    body = payload if isinstance(payload, bytes) else (json.dumps(payload).encode() if payload is not None else None)
    headers = {'Content-Type':'application/json','Accept':'application/json'} if body is not None else {}
    t0=time.perf_counter(); status=None; raw=b''; err=None
    conn=http.client.HTTPConnection('127.0.0.1',port,timeout=timeout)
    try:
        conn.request(method,path,body,headers); r=conn.getresponse(); status=r.status; raw=r.read()
    except Exception as e:
        err=repr(e)
    finally:
        try: conn.close()
        except Exception: pass
    wall_ms=(time.perf_counter()-t0)*1000.0
    try: j=json.loads(raw.decode('utf-8')) if raw else None
    except Exception: j=None
    return {'status':status,'wall_ms':round(wall_ms,4),'json':j,'raw_text':raw.decode('utf-8','replace')[:2000] if raw else '','error':err,'timestamp':now_iso()}

def post_json(port,path,payload,timeout=900): return http_req(port,'POST',path,payload,timeout)
def get_json(port,path,timeout=30): return http_req(port,'GET',path,None,timeout)

def gpu_mem():
    try:
        out=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free,utilization.gpu,power.draw,temperature.gpu','--format=csv,noheader,nounits'],text=True,timeout=5).strip().splitlines()[0]
        p=[x.strip() for x in out.split(',')]
        return {'memory_used_mib':float(p[0]),'memory_free_mib':float(p[1]),'utilization_gpu_pct':float(p[2]),'power_draw_w':float(p[3]),'temperature_c':float(p[4]),'captured_at':now_iso()}
    except Exception as e:
        return {'error':repr(e)}

class GpuSampler:
    def __init__(self): self.samples=[]; self.stop=False; self.t=None
    def start(self):
        self.samples=[]; self.stop=False
        def run():
            while not self.stop:
                self.samples.append(gpu_mem()); time.sleep(0.15)
        self.t=threading.Thread(target=run,daemon=True); self.t.start(); return self
    def finish(self):
        self.stop=True
        if self.t: self.t.join(timeout=1)
        vals=lambda k:[s[k] for s in self.samples if isinstance(s.get(k),(int,float))]
        def st(k):
            v=vals(k)
            return {'min':round(min(v),2),'max':round(max(v),2),'median':round(statistics.median(v),2)} if v else None
        return {'samples':len(self.samples),'memory_used_mib':st('memory_used_mib'),'utilization_gpu_pct':st('utilization_gpu_pct'),'power_draw_w':st('power_draw_w'),'temperature_c':st('temperature_c')}

def cleanup_ollama():
    t0=time.perf_counter(); r=post_json(OLLAMA_PORT,'/api/generate',{'model':OLLAMA_MODEL,'keep_alive':0},timeout=120)
    return {'status':r.get('status'),'wall_ms':r.get('wall_ms'),'error':r.get('error'),'api_wall_ms':round((time.perf_counter()-t0)*1000,3)}
def cleanup_enr():
    r=post_json(ENR_PORT,'/api/v1/models/unload',{'id':ENR_MODEL_ID},timeout=120)
    return {'status':r.get('status'),'wall_ms':r.get('wall_ms'),'error':r.get('error')}

def raw_prompt_with_target(target_tokens, label, long_form=False):
    nonce=hashlib.sha256(f'{label}-{target_tokens}'.encode()).hexdigest()[:8]
    extra = ('\n\nUsing the background above, write an extremely long, detailed technical manual '
             'about distributed consensus algorithms. Important: write all chapters continuously '
             'in one response; never ask for permission or say you will continue later; do not '
             'stop until you have written at least 1500 words. Begin now:\n\nChapter 1:') if long_form else ''
    content_target=max(16,target_tokens-36-(40 if long_form else 0))
    n=max(1,int(round(content_target*5.1/len(BASE_SENT))))
    if long_form:
        # Calibrated for LONG_FILLER tokenization (~6.12 chars/token on Llama BPE)
        # so the full raw prompt lands at/above the requested context size.
        chars=max(64, int(round((target_tokens - 20) * 6.12)))
        user_text=(LONG_FILLER * (chars // len(LONG_FILLER) + 1))[:chars] + extra
    else:
        user_text=BASE_SENT*n + extra
    raw=('<|start_header_id|>system<|end_header_id|>\n\n'+SYSTEM_PROMPT+
         '<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n'+user_text+
         '<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n')
    return nonce+': '+raw, nonce

def enr_infer(prompt_text, max_tokens, timeout=900):
    body={'model':ENR_MODEL_ID,'prompt':'<|begin_of_text|>'+prompt_text,'max_tokens':max_tokens,**COMMON_REQ}
    r=post_json(ENR_PORT,'/api/v1/inference',body,timeout=timeout)
    j=r.get('json') or {}
    rec={'engine':'enr','http_status':r.get('status'),'error':r.get('error') or j.get('error'),'wall_ms':r.get('wall_ms'),
         'prompt_tokens':j.get('prompt_tokens'),'generated_tokens':j.get('generated_tokens'),
         'prefill_ms':j.get('prefill_ms'),'decode_ms':j.get('decode_ms'),'ttft_ms':j.get('ttft_ms'),
         'prefill_tps':j.get('prefill_tokens_per_second'),'decode_tps':j.get('decode_tokens_per_second'),
         'elapsed_ms':j.get('elapsed_ms'),'reason':j.get('reason'),'backend':j.get('backend'),
         'fallback':j.get('fallback'),'request_body':body,'timestamp':r.get('timestamp')}
    RAW_RECORDS.append({'kind':'enr_infer','request':body,'response':rec})
    return rec

def ollama_generate(prompt_text, max_tokens, timeout=900):
    opts=dict(COMMON_REQ); opts['num_predict']=max_tokens; opts['num_ctx']=OLLAMA_NUM_CTX
    body={'model':OLLAMA_MODEL,'prompt':prompt_text,'raw':True,'stream':False,'keep_alive':'60m','options':opts}
    r=post_json(OLLAMA_PORT,'/api/generate',body,timeout=timeout)
    j=r.get('json') or {}
    eval_ns=j.get('eval_duration') or 0; prompt_ns=j.get('prompt_eval_duration') or 0; load_ns=j.get('load_duration') or 0
    rec={'engine':'ollama','http_status':r.get('status'),'error':r.get('error') or j.get('error'),'wall_ms':r.get('wall_ms'),
         'prompt_tokens':j.get('prompt_eval_count'),'prompt_cached':j.get('prompt_eval_cached_count'),
         'generated_tokens':j.get('eval_count'),'prompt_ms':prompt_ns/1e6 if prompt_ns else None,
         'decode_ms':eval_ns/1e6 if eval_ns else None,
         'ttft_ms':((prompt_ns+load_ns)/1e6 if (prompt_ns or load_ns) else None),
         'prefill_tps':(j.get('prompt_eval_count')/(prompt_ns/1e9) if j.get('prompt_eval_count') and prompt_ns else None),
         'decode_tps':(j.get('eval_count')/(eval_ns/1e9) if j.get('eval_count') and eval_ns else None),
         'total_duration_ms':(j.get('total_duration')/1e6 if j.get('total_duration') else None),
         'reason':j.get('done_reason'),'request_body':body,'timestamp':r.get('timestamp')}
    RAW_RECORDS.append({'kind':'ollama_generate','request':body,'response':rec})
    return rec

def stats(vals):
    v=[float(x) for x in vals if x is not None]
    if not v: return {'n':0}
    s=sorted(v)
    def pct(p):
        return s[min(len(s)-1,max(0,int(round(p*(len(s)-1)))))]
    return {'n':len(v),'median':round(statistics.median(v),3),'mean':round(statistics.mean(v),3),'min':round(min(v),3),'max':round(max(v),3),'p05':round(pct(0.05),3),'p95':round(pct(0.95),3)}

def main():
    started=now_iso(); print('EXT_BENCH_START',started,flush=True)
    subprocess.run("pgrep -f 'EnrBenchServer /tmp/opencode/llama_adapter_2026-12-19_v2/enr/enr.yaml' | xargs -r kill 2>/dev/null || true",shell=True)
    time.sleep(0.5)
    pre_unload=cleanup_ollama()
    time.sleep(0.5)
    env=os.environ.copy(); env['JAVA_HOME']='/usr/lib/jvm/java-25-openjdk-amd64'; env['PATH']=env['JAVA_HOME']+'/bin:'+env.get('PATH','')
    server_log=LOGS/'enr_ext_benchmark_server.log'; logf=open(server_log,'w')
    proc=subprocess.Popen([ENR_JAVA,'--enable-native-access=ALL-UNNAMED','-Xmx4g','-cp',ENR_CP,'EnrBenchServer',ENR_CONFIG],stdout=logf,stderr=subprocess.STDOUT,env=env,start_new_session=True)
    try:
        ready=False; deadline=time.time()+60
        while time.time()<deadline:
            if proc.poll() is not None: raise RuntimeError('ENR server exited rc='+str(proc.returncode))
            if get_json(ENR_PORT,'/api/v1/status',timeout=3).get('status')==200: ready=True; break
            time.sleep(0.1)
        if not ready: raise RuntimeError('ENR server not ready')
        print('ENR server ready',flush=True)
        load=post_json(ENR_PORT,'/api/v1/models/load',{'path':ENR_MODEL_PATH,'backend':'cuda'},timeout=300)
        if load.get('status')!=200: raise RuntimeError('ENR model load failed '+str(load))
        # warmup both engines
        warm_enr=enr_infer(raw_prompt_with_target(64,'warm')[0],8)
        warm_ol=ollama_generate(raw_prompt_with_target(64,'warm')[0],8)
        print('Warmup done',warm_enr.get('decode_tps'),warm_ol.get('decode_tps'),flush=True)

        skip_long = '--skip-long' in sys.argv
        skip_conc = '--skip-conc' in sys.argv
        long_records=[]
        enr_loaded = True
        ollama_loaded = True
        def set_engine_loaded(engine):
            nonlocal enr_loaded, ollama_loaded
            if engine == 'enr':
                if ollama_loaded:
                    cleanup_ollama(); time.sleep(0.5); ollama_loaded = False
                if not enr_loaded:
                    r = post_json(ENR_PORT, '/api/v1/models/load', {'path': ENR_MODEL_PATH, 'backend': 'cuda'}, timeout=300)
                    if r.get('status') != 200: raise RuntimeError('ENR reload failed ' + str(r))
                    enr_loaded = True
                time.sleep(0.3)
            else:
                if enr_loaded:
                    cleanup_enr(); time.sleep(0.5); enr_loaded = False
                if not ollama_loaded:
                    # Preload Ollama with a tiny excluded request so timed TTFT/wall
                    # excludes model load; keep_alive=60m keeps it resident.
                    ollama_generate(raw_prompt_with_target(32, 'ollama-preload')[0], 1)
                    ollama_loaded = True
                time.sleep(0.3)
        for target in ([] if skip_long else LONG_TARGETS):
            for rep in range(LONG_REPS):
                prompt_text,nonce=raw_prompt_with_target(target,f'long-{target}-{rep}',long_form=True)
                order=['enr','ollama'] if rep%2==0 else ['ollama','enr']
                for engine in order:
                    set_engine_loaded(engine)
                    sampler=GpuSampler().start()
                    rec=enr_infer(prompt_text,32) if engine=='enr' else ollama_generate(prompt_text,32)
                    rec['gpu_sample']=sampler.finish()
                    rec.update({'phase':'long_context','target_context':target,'rep':rep,'order_index':order.index(engine),'nonce':nonce,'prompt_sha256':sha256_text(prompt_text),'isolated_engine_load':True})
                    long_records.append(rec)
                    print(f"long {engine} target={target} rep={rep} prompt={rec.get('prompt_tokens')} cached={rec.get('prompt_cached')} ttft={rec.get('ttft_ms')} prefill={rec.get('prefill_ms') or rec.get('prompt_ms')} decode_tps={rec.get('decode_tps')} status={rec.get('http_status')} err={rec.get('error')}",flush=True)
        long_summary={}
        for target in LONG_TARGETS:
            long_summary[str(target)]={}
            for engine in ['enr','ollama']:
                rows=[r for r in long_records if r['target_context']==target and r['engine']==engine and r.get('http_status')==200 and not r.get('error')]
                long_summary[str(target)][engine]={
                    'n':len(rows),
                    'prompt_tokens':[r.get('prompt_tokens') for r in rows],
                    'prompt_cached':[r.get('prompt_cached') for r in rows if r.get('prompt_cached') is not None],
                    'decode_tps':stats([r.get('decode_tps') for r in rows]),
                    'ttft_ms':stats([r.get('ttft_ms') for r in rows]),
                    'wall_ms':stats([r.get('wall_ms') for r in rows]),
                    'prefill_ms':stats([r.get('prefill_ms') or r.get('prompt_ms') for r in rows]),
                    'decode_ms':stats([r.get('decode_ms') for r in rows]),
                    'generated_tokens':[r.get('generated_tokens') for r in rows],
                    'gpu_samples':[r.get('gpu_sample') for r in rows],
                }
        # Concurrency benchmark with a short fixed prompt; unique nonce per (level, rep, index).
        # Both engines can remain loaded for short contexts (little KV memory).
        if not enr_loaded:
            r = post_json(ENR_PORT, '/api/v1/models/load', {'path': ENR_MODEL_PATH, 'backend': 'cuda'}, timeout=300)
            if r.get('status') != 200: raise RuntimeError('ENR load before concurrency failed ' + str(r))
            enr_loaded = True
        if not ollama_loaded:
            ollama_generate(raw_prompt_with_target(32, 'ollama-preload-conc')[0], 1)
            ollama_loaded = True
        time.sleep(0.5)
        conc_records=[]
        for level in ([] if skip_conc else CONC_LEVELS):
            for rep in range(CONC_REPS):
                prompts=[]
                for idx in range(level):
                    prompts.append(raw_prompt_with_target(96,f'conc-{level}-{rep}-{idx}',long_form=True)[0])
                def worker(i,engine,prompt,barrier,results):
                    barrier.wait()
                    t0=time.perf_counter()
                    rec=enr_infer(prompt,CONC_MAX_TOKENS) if engine=='enr' else ollama_generate(prompt,CONC_MAX_TOKENS)
                    rec['worker_index']=i; rec['wall_client_ms']=round((time.perf_counter()-t0)*1000,3)
                    results[i]=rec
                for engine in (['enr','ollama'] if rep%2==0 else ['ollama','enr']):
                    barrier=threading.Barrier(level); results=[None]*level; threads=[]
                    sampler=GpuSampler().start()
                    tstart=time.perf_counter()
                    for i,p in enumerate(prompts):
                        t=threading.Thread(target=worker,args=(i,engine,p,barrier,results)); t.start(); threads.append(t)
                    for t in threads: t.join()
                    elapsed=time.perf_counter()-tstart
                    gpu=sampler.finish()
                    ok=[r for r in results if r and r.get('http_status')==200 and not r.get('error')]
                    total_gen=sum((r.get('generated_tokens') or 0) for r in ok)
                    row={'phase':'concurrency','level':level,'rep':rep,'engine':engine,'batch_wall_ms':round(elapsed*1000,3),
                         'aggregate_tps':round(total_gen/elapsed,3) if elapsed>0 else None,
                         'errors':sum(1 for r in results if not r or r.get('http_status')!=200 or r.get('error')),
                         'gpu_sample':gpu,
                         'records':results}
                    conc_records.append(row)
                    print(f"conc {engine} level={level} rep={rep} agg_tps={row['aggregate_tps']} errors={row['errors']} walls={[r.get('wall_client_ms') if r else None for r in results]}",flush=True)
        conc_summary={}
        for level in CONC_LEVELS:
            conc_summary[str(level)]={}
            for engine in ['enr','ollama']:
                rows=[r for r in conc_records if r['level']==level and r['engine']==engine]
                reqs=[x for r in rows for x in r['records'] if x]
                ok=[x for x in reqs if x.get('http_status')==200 and not x.get('error')]
                conc_summary[str(level)][engine]={
                    'runs':len(rows),'requests':len(reqs),'errors':sum(r['errors'] for r in rows),
                    'aggregate_tps':stats([r['aggregate_tps'] for r in rows]),
                    'per_request_decode_tps':stats([x.get('decode_tps') for x in ok]),
                    'per_request_wall_ms':stats([x.get('wall_ms') or x.get('wall_client_ms') for x in ok]),
                    'per_request_client_wall_ms':stats([x.get('wall_client_ms') for x in ok]),
                    'per_request_ttft_ms':stats([x.get('ttft_ms') for x in ok]),
                    'generated_tokens':stats([x.get('generated_tokens') for x in ok]),
                    'gpu_memory_used_mib':stats([(r.get('gpu_sample') or {}).get('memory_used_mib',{}).get('median') for r in rows]),
                    'gpu_utilization_pct':stats([(r.get('gpu_sample') or {}).get('utilization_gpu_pct',{}).get('median') for r in rows]),
                    'gpu_samples':[r.get('gpu_sample') for r in rows],
                }
        result={'meta':{'started_at':started,'finished_at':now_iso(),'purpose':'Long-context and concurrency baseline/after optimization benchmark','isolated_enr_endpoint':f'127.0.0.1:{ENR_PORT}','ollama_endpoint':f'127.0.0.1:{OLLAMA_PORT}','model_sha256':'dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff','sampling':COMMON_REQ,'ollama_num_ctx':OLLAMA_NUM_CTX},
                'configuration':{'long_targets':LONG_TARGETS,'long_reps':LONG_REPS,'conc_levels':CONC_LEVELS,'conc_max_tokens':CONC_MAX_TOKENS,'conc_reps':CONC_REPS},
                'warmup':{'enr':warm_enr,'ollama':warm_ol},'long_context':{'results':long_records,'summary':long_summary},
                'concurrency':{'results':[dict((k,v) for k,v in r.items() if k!='records') | {'records':r['records']} for r in conc_records],'summary':conc_summary},
                'raw_records':RAW_RECORDS}
        outname = 'api_concurrency_raw.json' if skip_long else ('api_longctx_final_raw.json' if skip_conc else 'api_extended_raw.json')
        (RAW/outname).write_text(json.dumps(result,indent=2))
        print('EXT_BENCH_DONE',RAW/outname,flush=True)
    finally:
        try: cleanup_enr()
        except Exception: pass
        try: cleanup_ollama()
        except Exception: pass
        try: os.killpg(os.getpgid(proc.pid),signal.SIGTERM)
        except Exception:
            try: proc.terminate()
            except Exception: pass
        try: proc.wait(timeout=10)
        except Exception:
            try: os.killpg(os.getpgid(proc.pid),signal.SIGKILL)
            except Exception: pass
        logf.close()

if __name__=='__main__': main()
