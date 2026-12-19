#!/usr/bin/env python3
import csv, hashlib, http.client, json, os, signal, statistics, subprocess, sys, threading, time
from datetime import datetime
from pathlib import Path

ROOT=Path('/tmp/opencode/llama_adapter_2026-12-19_v2')
RAW=ROOT/'raw'; LOGS=ROOT/'logs'; TEL=ROOT/'telemetry'
for d in (RAW,LOGS,TEL): d.mkdir(parents=True,exist_ok=True)
MODEL_PATH='/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf'
MODEL_SHA='dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff'
ENR_PORT=28793
ENR_MODEL='Llama-3.2-3B-Instruct-Q4_K_M'
OLLAMA_PORT=11434
OLLAMA_MODEL='llama3.2:3b'
LLAMA_PORT=28794
BOS='<|begin_of_text|>'
LLAMA_BIN='/tmp/opencode/llama-cuda-build/bin/llama-server'
LLAMA_BENCH='/tmp/opencode/llama-cuda-build/bin/llama-bench'
LLAMA_TOKENIZE='/tmp/opencode/llama-cuda-build/bin/llama-tokenize'
PROMPTS_PATH=Path('/tmp/opencode/enrbench/prompts.json')
PROMPTS=json.loads(PROMPTS_PATH.read_text())
CUDA_LIB='/tmp/opencode/cuda13/nvidia/cu13/lib'
LLAMA_ARGS=['-m',MODEL_PATH,'-ngl','99','-c','40960','-b','2048','-ub','512','-np','8','-kvu','-fa','auto','--metrics','--no-webui','--fit','off','--alias','llama3.2-3b']
GPU_QUERY='utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu,clocks.current.sm,clocks.current.memory'

def now():
    return datetime.now().astimezone().isoformat(timespec='milliseconds')

def sha_text(s):
    return hashlib.sha256((s or '').encode('utf-8')).hexdigest()

def sha_ids(ids):
    return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()

def post(port,path,payload,timeout=1800):
    body=payload if isinstance(payload,bytes) else json.dumps(payload).encode()
    t0=time.perf_counter(); conn=http.client.HTTPConnection('127.0.0.1',port,timeout=timeout)
    status=None; raw=b''; err=None
    try:
        conn.request('POST',path,body,{'Content-Type':'application/json','Accept':'application/json'})
        r=conn.getresponse(); status=r.status; raw=r.read()
    except Exception as e:
        err=repr(e)
    finally:
        try: conn.close()
        except Exception: pass
    wall_ms=(time.perf_counter()-t0)*1000.0
    try: j=json.loads(raw.decode('utf-8')) if raw else None
    except Exception: j=None
    return {'status':status,'wall_ms':round(wall_ms,4),'json':j,'raw_text':raw.decode('utf-8','replace')[:4000] if raw else '','raw_len':len(raw),'error':err}

def get(port,path,timeout=60):
    t0=time.perf_counter(); conn=http.client.HTTPConnection('127.0.0.1',port,timeout=timeout)
    status=None; raw=b''; err=None
    try:
        conn.request('GET',path); r=conn.getresponse(); status=r.status; raw=r.read()
    except Exception as e: err=repr(e)
    finally:
        try: conn.close()
        except Exception: pass
    try: j=json.loads(raw.decode('utf-8')) if raw else None
    except Exception: j=None
    return {'status':status,'wall_ms':round((time.perf_counter()-t0)*1000.0,4),'json':j,'raw_text':raw.decode('utf-8','replace')[:2000],'error':err}

def gpu_snapshot():
    try:
        out=subprocess.check_output(['nvidia-smi','--query-gpu='+GPU_QUERY,'--format=csv,noheader,nounits'],text=True,timeout=5,stderr=subprocess.DEVNULL).strip().splitlines()[0]
        parts=[p.strip() for p in out.split(',')]
        keys=['gpu_util_pct','gpu_mem_util_pct','gpu_mem_used_mib','gpu_mem_total_mib','gpu_power_w','gpu_temp_c','gpu_sm_clock_mhz','gpu_mem_clock_mhz']
        vals=[]
        for p in parts:
            try: vals.append(float(p))
            except: vals.append(None)
        return dict(zip(keys,vals))
    except Exception as e:
        return {'error':repr(e)}

class Telemetry(threading.Thread):
    def __init__(self,path,interval=0.5):
        super().__init__(daemon=True); self.path=Path(path); self.interval=interval
        self.stop_ev=threading.Event(); self.phase='init'; self.engine=''; self.lock=threading.Lock(); self.row_count=0
    def set(self,phase,engine=''):
        with self.lock: self.phase=phase; self.engine=engine
    def run(self):
        f=open(self.path,'w',newline='',encoding='utf-8')
        w=csv.writer(f); w.writerow(['timestamp','epoch_ms','phase','engine']+['gpu_util_pct','gpu_mem_util_pct','gpu_mem_used_mib','gpu_mem_total_mib','gpu_power_w','gpu_temp_c','gpu_sm_clock_mhz','gpu_mem_clock_mhz']+['enr_rss_mib','ollama_runner_rss_mib','llama_rss_mib'])
        while not self.stop_ev.is_set():
            with self.lock: phase=self.phase; eng=self.engine
            g=gpu_snapshot()
            rss={'enr':None,'ollama':None,'llama':None}
            try:
                out=subprocess.check_output("ps -eo rss,args | grep -E 'EnrBenchServer|llama-server' | grep -v grep",shell=True,text=True,timeout=3)
                for line in out.splitlines():
                    parts=line.strip().split(None,1)
                    if len(parts)<2: continue
                    kb=int(parts[0]); args=parts[1]
                    if 'EnrBenchServer /tmp/opencode/threeway' in args: rss['enr']=round(kb/1024.0,1)
                    elif 'ollama' in args and 'llama-server' in args: rss['ollama']=round(kb/1024.0,1)
                    elif '/tmp/opencode/llama-cuda-build/bin/llama-server' in args: rss['llama']=round(kb/1024.0,1)
            except Exception: pass
            row=[now(),int(time.time()*1000),phase,eng]+[g.get(k) for k in ['gpu_util_pct','gpu_mem_util_pct','gpu_mem_used_mib','gpu_mem_total_mib','gpu_power_w','gpu_temp_c','gpu_sm_clock_mhz','gpu_mem_clock_mhz']]+[rss['enr'],rss['ollama'],rss['llama']]
            w.writerow(row); f.flush(); self.row_count+=1
            self.stop_ev.wait(self.interval)
        f.close()
    def stop(self): self.stop_ev.set()

# ---- service control ----
_llama_proc=None
def unload_enr():
    return post(ENR_PORT,'/api/v1/models/unload',{'id':ENR_MODEL},timeout=120)
def load_enr(timeout=300):
    return post(ENR_PORT,'/api/v1/models/load',{'path':MODEL_PATH,'backend':'cuda'},timeout=timeout)
def unload_ollama():
    post(OLLAMA_PORT,'/api/generate',{'model':OLLAMA_MODEL,'keep_alive':0},timeout=60)
    for _ in range(60):
        ps=get(OLLAMA_PORT,'/api/ps').get('json') or {}
        if not ps.get('models'): break
        time.sleep(0.25)
    time.sleep(0.4)
    return get(OLLAMA_PORT,'/api/ps').get('json')
def start_llama(log_name='llama_server.log',timeout=120):
    global _llama_proc
    stop_llama()
    env=os.environ.copy(); env['LD_LIBRARY_PATH']=CUDA_LIB+':'+env.get('LD_LIBRARY_PATH','')
    log=open(LOGS/log_name,'w',encoding='utf-8')
    t0=time.perf_counter()
    _llama_proc=subprocess.Popen([LLAMA_BIN,'--host','127.0.0.1','--port',str(LLAMA_PORT)]+LLAMA_ARGS,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
    deadline=time.time()+timeout
    while time.time()<deadline:
        if _llama_proc.poll() is not None:
            raise RuntimeError('llama-server exited early rc='+str(_llama_proc.returncode)+' log='+str(LOGS/log_name))
        try:
            h=get(LLAMA_PORT,'/health',timeout=3)
            if h.get('status')==200 and (h.get('json') or {}).get('status')=='ok':
                return {'pid':_llama_proc.pid,'start_ms':round((time.perf_counter()-t0)*1000.0,3),'log':str(LOGS/log_name),'log_handle':log}
        except Exception: pass
        time.sleep(0.1)
    stop_llama()
    raise RuntimeError('llama-server did not become healthy within timeout')
def stop_llama():
    global _llama_proc
    p=_llama_proc; _llama_proc=None
    if p is None:
        # fallback kill any leftover our binary
        try:
            out=subprocess.check_output("pgrep -f '/tmp/opencode/llama-cuda-build/bin/llama-server' || true",shell=True,text=True).split()
            for pid in out:
                try: os.kill(int(pid),signal.SIGTERM)
                except Exception: pass
            time.sleep(0.5)
            out=subprocess.check_output("pgrep -f '/tmp/opencode/llama-cuda-build/bin/llama-server' || true",shell=True,text=True).split()
            for pid in out:
                try: os.kill(int(pid),signal.SIGKILL)
                except Exception: pass
        except Exception: pass
        return
    try:
        os.killpg(os.getpgid(p.pid),signal.SIGTERM)
    except Exception:
        try: p.terminate()
        except Exception: pass
    try: p.wait(timeout=10)
    except Exception:
        try: os.killpg(os.getpgid(p.pid),signal.SIGKILL)
        except Exception: pass
        try: p.wait(timeout=5)
        except Exception: pass
def llama_loaded():
    return _llama_proc is not None and _llama_proc.poll() is None

def ids_tokens_for(text,engine):
    if engine=='enr': return BOS+text
    return text

def raw_request(engine,prompt_text,max_tokens=32,opts_override=None,return_tokens=False):
    opts={'temperature':0.0,'top_p':1.0,'top_k':0,'repeat_penalty':1.0,'seed':42}
    if opts_override: opts.update(opts_override)
    if engine=='enr':
        body={'model':ENR_MODEL,'prompt':BOS+prompt_text,'max_tokens':max_tokens,'temperature':opts['temperature'],'top_p':opts['top_p'],'top_k':opts['top_k'],'repeat_penalty':opts['repeat_penalty'],'seed':opts['seed']}
        return post(ENR_PORT,'/api/v1/inference',body)
    if engine=='ollama':
        options={'temperature':opts['temperature'],'top_p':opts['top_p'],'top_k':opts['top_k'],'repeat_penalty':opts['repeat_penalty'],'seed':opts['seed'],'num_predict':max_tokens,'num_ctx':40960,'cache_prompt':False}
        body={'model':OLLAMA_MODEL,'prompt':prompt_text,'raw':True,'stream':False,'keep_alive':'60m','options':options}
        return post(OLLAMA_PORT,'/api/generate',body)
    if engine=='llama':
        body={'prompt':prompt_text,'n_predict':max_tokens,'temperature':opts['temperature'],'top_p':opts['top_p'],'top_k':opts['top_k'],'repeat_penalty':opts['repeat_penalty'],'seed':opts['seed'],'min_p':0.0,'cache_prompt':False,'n_probs':0}
        if return_tokens: body['return_tokens']=True
        return post(LLAMA_PORT,'/completion',body)

def raw_summary(engine,r,prompt_meta,max_tokens):
    j=r.get('json') or {}
    rec={'engine':engine,'endpoint':{'enr':'/api/v1/inference','ollama':'/api/generate','llama':'/completion'}[engine],
         'timestamp':now(),'http_status':r.get('status'),'http_error':r.get('error'),'wall_ms':r.get('wall_ms'),
         'requested_max_tokens':max_tokens,'prompt':prompt_meta,'model_sha256':MODEL_SHA}
    if engine=='enr':
        gen=j.get('generated_tokens'); pre=j.get('prefill_ms'); dec=j.get('decode_ms'); pt=j.get('prompt_tokens')
        rec.update({'text':j.get('text'),'tokens':j.get('tokens'),'token_ids_sha256':sha_ids(j.get('tokens') or []),
                    'prompt_tokens_reported':pt,'generated_tokens_reported':gen,'reason':j.get('reason'),
                    'tokenization_ms':j.get('tokenization_ms'),'prefill_ms':pre,'decode_ms':dec,'ttft_ms':j.get('ttft_ms'),
                    'prefill_tps_engine':j.get('prefill_tokens_per_second'),'decode_tps_engine':j.get('decode_tokens_per_second'),
                    'elapsed_ms_server':j.get('elapsed_ms'),'error':j.get('error'),'text_len':len(j.get('text') or ''),'text_sha256':sha_text(j.get('text') or '')})
    elif engine=='ollama':
        gen=j.get('eval_count'); pe_ns=j.get('prompt_eval_duration') or 0; ev_ns=j.get('eval_duration') or 0; pt=j.get('prompt_eval_count')
        rec.update({'text':j.get('response'),'prompt_tokens_reported':pt,'prompt_eval_cached_count':j.get('prompt_eval_cached_count'),
                    'generated_tokens_reported':gen,'reason':j.get('done_reason'),
                    'load_duration_ms':round((j.get('load_duration') or 0)/1e6,4),
                    'prefill_ms':round(pe_ns/1e6,4),'decode_ms':round(ev_ns/1e6,4),
                    'prefill_tps_engine':round(pt*1000.0/(pe_ns/1e6),4) if pt and pe_ns else None,
                    'decode_tps_engine':round(gen*1000.0/(ev_ns/1e6),4) if gen and ev_ns else None,
                    'elapsed_ms_server':round((j.get('total_duration') or 0)/1e6,4),'error':j.get('error'),
                    'text_len':len(j.get('response') or ''),'text_sha256':sha_text(j.get('response') or '')})
    else:
        t=j.get('timings') or {}; pt=t.get('prompt_n'); gen=t.get('predicted_n')
        rec.update({'text':j.get('content'),'tokens':j.get('tokens'),'prompt_tokens_reported':pt,'generated_tokens_reported':gen,
                    'reason':j.get('stop_type'),'stop':j.get('stop'),'stop_type':j.get('stop_type'),'stopping_word':j.get('stopping_word'),
                    'prefill_ms':t.get('prompt_ms'),'decode_ms':t.get('predicted_ms'),
                    'prefill_tps_engine':t.get('prompt_per_second'),'decode_tps_engine':t.get('predicted_per_second'),
                    'elapsed_ms_server':j.get('timings',{}).get('predicted_ms'),'error':j.get('error'),
                    'text_len':len(j.get('content') or ''),'text_sha256':sha_text(j.get('content') or '')})
    if rec.get('generated_tokens_reported') and rec.get('decode_ms') and rec['decode_ms']>0:
        rec['decode_tps_gen_minus_1']=round(max(0,rec['generated_tokens_reported']-1)*1000.0/rec['decode_ms'],4)
        rec['decode_tps_gen']=round(rec['generated_tokens_reported']*1000.0/rec['decode_ms'],4)
    if rec.get('prompt_tokens_reported') and rec.get('prefill_ms') and rec['prefill_ms']>0:
        rec['prefill_tps_full_prompt']=round(rec['prompt_tokens_reported']*1000.0/rec['prefill_ms'],4)
    if rec.get('generated_tokens_reported') and r.get('wall_ms',0)>0:
        rec['wall_tps']=round(rec['generated_tokens_reported']/(r['wall_ms']/1000.0),4)
    if prompt_meta and isinstance(prompt_meta.get('tokenCount'),int) and isinstance(rec.get('prompt_tokens_reported'),int):
        rec['prompt_token_delta_vs_meta']=rec['prompt_tokens_reported']-prompt_meta['tokenCount']
    return rec

def prompt_meta(p):
    return {k:p.get(k) for k in ('kind','targetTokens','variant','uniqueWord','firstTokenId','textChars','textSha256','tokenCount','tokenIdsSha256')}

def median_p05_p95(vals):
    vals=sorted(float(v) for v in vals if v is not None)
    if not vals: return {'n':0,'min':None,'median':None,'p05':None,'p95':None,'max':None,'mean':None}
    def pct(q):
        idx=min(len(vals)-1,max(0,int(round(q*(len(vals)-1)))))
        return vals[idx]
    return {'n':len(vals),'min':vals[0],'median':statistics.median(vals),'p05':pct(0.05),'p95':pct(0.95),'max':vals[-1],'mean':round(sum(vals)/len(vals),4)}

def save_json(path,data):
    Path(path).write_text(json.dumps(data,indent=2,default=str))

def load_json(path):
    return json.loads(Path(path).read_text())

# ---- ENR server process control ----
_enr_proc=None
ENR_JAVA='/usr/lib/jvm/java-25-openjdk-amd64/bin/java'
ENR_CONFIG='/tmp/opencode/llama_adapter_2026-12-19_v2/enr/enr.yaml'
ENR_CP=Path('/tmp/opencode/enr_remediation/server_cp.txt').read_text().strip()+':/tmp/opencode/enr_comprehensive'
def start_enr_server(log_name='enr_server.log',timeout=60):
    global _enr_proc
    stop_enr_server()
    env=os.environ.copy(); env['JAVA_HOME']='/usr/lib/jvm/java-25-openjdk-amd64'; env['PATH']=env['JAVA_HOME']+'/bin:'+env.get('PATH','')
    log=open(LOGS/log_name,'w',encoding='utf-8')
    t0=time.perf_counter()
    _enr_proc=subprocess.Popen([ENR_JAVA,'--enable-native-access=ALL-UNNAMED','-Xmx4g','-cp',ENR_CP,'EnrBenchServer',ENR_CONFIG],stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
    deadline=time.time()+timeout
    while time.time()<deadline:
        if _enr_proc.poll() is not None: raise RuntimeError('ENR server exited rc='+str(_enr_proc.returncode))
        try:
            r=get(ENR_PORT,'/api/v1/status',timeout=2)
            if r.get('status')==200:
                return {'pid':_enr_proc.pid,'start_ms':round((time.perf_counter()-t0)*1000.0,3),'log':str(LOGS/log_name)}
        except Exception: pass
        time.sleep(0.1)
    stop_enr_server(); raise RuntimeError('ENR server not ready')
def stop_enr_server():
    global _enr_proc
    p=_enr_proc; _enr_proc=None
    if p is None:
        try:
            out=subprocess.check_output("pgrep -f 'EnrBenchServer /tmp/opencode/llama_adapter_2026-12-19_v2/enr/enr.yaml' || true",shell=True,text=True).split()
            for pid in out:
                try: os.kill(int(pid),signal.SIGTERM)
                except Exception: pass
            time.sleep(.4)
            out=subprocess.check_output("pgrep -f 'EnrBenchServer /tmp/opencode/llama_adapter_2026-12-19_v2/enr/enr.yaml' || true",shell=True,text=True).split()
            for pid in out:
                try: os.kill(int(pid),signal.SIGKILL)
                except Exception: pass
        except Exception: pass
        return
    try: os.killpg(os.getpgid(p.pid),signal.SIGTERM)
    except Exception:
        try: p.terminate()
        except Exception: pass
    try: p.wait(timeout=10)
    except Exception:
        try: os.killpg(os.getpgid(p.pid),signal.SIGKILL)
        except Exception: pass
        try: p.wait(timeout=5)
        except Exception: pass
def rss_snapshot():
    out={}
    try:
        txt=subprocess.check_output("ps -eo pid,rss,args | grep -E 'EnrBenchServer /tmp/opencode/threeway|/tmp/opencode/llama-cuda-build/bin/llama-server|ollama runner' | grep -v grep",shell=True,text=True,timeout=5)
        for line in txt.splitlines():
            parts=line.strip().split(None,2)
            if len(parts)<3: continue
            pid,rss,args=parts
            if 'EnrBenchServer /tmp/opencode/threeway' in args: out['enr']={'pid':int(pid),'rss_mib':round(int(rss)/1024.0,1)}
            elif 'llama-cuda-build/bin/llama-server' in args: out['llama']={'pid':int(pid),'rss_mib':round(int(rss)/1024.0,1)}
            elif 'ollama runner' in args or 'ollama' in args and 'llama-server' in args: out['ollama_runner']={'pid':int(pid),'rss_mib':round(int(rss)/1024.0,1)}
    except Exception as e: out['error']=repr(e)
    return out
