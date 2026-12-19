#!/usr/bin/env python3
import http.client, json, sys, threading, time
from pathlib import Path
sys.path.insert(0,'/tmp/opencode/llama_adapter_2026-12-19_v2/scripts')
import bench_lib as B
OUT=B.RAW/'api_semantics_raw.json'

def prep(engine):
    B.stop_enr_server(); B.unload_ollama(); B.stop_llama(); time.sleep(.3)
    if engine=='enr':
        B.start_enr_server('enr_api_semantics_server.log'); lr=B.load_enr(); assert lr.get('status')==200,lr
        w=B.raw_request('enr','ApiSemantics warmup',1); assert w.get('status')==200,w; return {'load':lr.get('json')}
    if engine=='ollama':
        w=B.raw_request('ollama','ApiSemantics warmup',1); assert w.get('status')==200,w; return {}
    if engine=='llama':
        info=B.start_llama('llama_api_semantics_server.log'); w=B.raw_request('llama','ApiSemantics warmup',1); assert w.get('status')==200,w; return {'start':info}

def cleanup(engine):
    if engine=='enr': B.unload_enr(); B.stop_enr_server()
    elif engine=='ollama': B.unload_ollama()
    elif engine=='llama': B.stop_llama()
    time.sleep(.3)

def chat_stop(engine,stop_str):
    if engine=='enr':
        r=B.post(B.ENR_PORT,'/api/v1/chat',{'model':B.ENR_MODEL,'messages':[{'role':'user','content':'The capital of France is'}],'max_tokens':16,'temperature':0,'top_p':1.0,'top_k':0,'repeat_penalty':1.0,'seed':42,'stop':[stop_str]},timeout=120)
        j=r.get('json') or {}; return {'status':r.get('status'),'content':j.get('content'),'finish_reason':j.get('finish_reason'),'completion_tokens':j.get('completion_tokens'),'error':j.get('error') or r.get('error')}
    if engine=='ollama':
        r=B.post(B.OLLAMA_PORT,'/api/chat',{'model':B.OLLAMA_MODEL,'messages':[{'role':'user','content':'The capital of France is'}],'stream':False,'keep_alive':'60m','options':{'temperature':0,'top_p':1.0,'top_k':0,'repeat_penalty':1.0,'seed':42,'num_predict':16,'num_ctx':4096,'stop':[stop_str]}},timeout=120)
        j=r.get('json') or {}; return {'status':r.get('status'),'content':(j.get('message') or {}).get('content'),'finish_reason':j.get('done_reason'),'completion_tokens':j.get('eval_count'),'error':j.get('error') or r.get('error')}
    if engine=='llama':
        r=B.post(B.LLAMA_PORT,'/v1/chat/completions',{'model':'llama3.2-3b','messages':[{'role':'user','content':'The capital of France is'}],'max_tokens':16,'temperature':0,'top_p':1.0,'top_k':0,'repeat_penalty':1.0,'seed':42,'stop':[stop_str]},timeout=120)
        j=r.get('json') or {}; ch=(j.get('choices') or [{}])[0]; return {'status':r.get('status'),'content':(ch.get('message') or {}).get('content'),'finish_reason':ch.get('finish_reason'),'completion_tokens':(j.get('usage') or {}).get('completion_tokens'),'error':j.get('error') or r.get('error')}

def stream_block(engine,prompt,max_tokens=96):
    t0=time.perf_counter(); out={'events':0,'content_events':0,'first_content_ms':None,'done_ms':None,'wall_ms':None,'text':'','done':None,'status':None,'error':None,'token_times_ms':[],'request_id':None}
    if engine=='enr':
        body=json.dumps({'model':B.ENR_MODEL,'prompt':B.BOS+prompt,'max_tokens':max_tokens,'temperature':0,'top_p':1.0,'top_k':0,'repeat_penalty':1.0,'seed':42}).encode()
        conn=http.client.HTTPConnection('127.0.0.1',B.ENR_PORT,timeout=120); conn.request('POST','/api/v1/inference/stream',body,{'Content-Type':'application/json','Accept':'text/event-stream'})
        resp=conn.getresponse(); out['status']=resp.status; ev=None
        while True:
            line=resp.readline()
            if not line: break
            s=line.decode('utf-8','replace').rstrip('\r\n')
            if s.startswith('event:'): ev=s[6:].strip(); continue
            if not s.startswith('data:'): continue
            try: d=json.loads(s[5:].strip())
            except: continue
            ts=(time.perf_counter()-t0)*1000.0; out['events']+=1
            if ev=='start': out['request_id']=d.get('request_id')
            elif ev=='token':
                piece=d.get('text','')
                if piece:
                    out['content_events']+=1; out['text']+=piece; out['token_times_ms'].append(round(ts,3))
                    if out['first_content_ms'] is None: out['first_content_ms']=round(ts,3)
            elif ev=='done': out['done']=d; out['done_ms']=round(ts,3)
        conn.close()
    elif engine=='ollama':
        body=json.dumps({'model':B.OLLAMA_MODEL,'prompt':prompt,'raw':True,'stream':True,'keep_alive':'60m','options':{'temperature':0,'top_p':1.0,'top_k':0,'repeat_penalty':1.0,'seed':42,'num_predict':max_tokens,'num_ctx':4096,'cache_prompt':False}}).encode()
        conn=http.client.HTTPConnection('127.0.0.1',B.OLLAMA_PORT,timeout=120); conn.request('POST','/api/generate',body,{'Content-Type':'application/json'})
        resp=conn.getresponse(); out['status']=resp.status
        while True:
            line=resp.readline()
            if not line: break
            s=line.decode('utf-8','replace').strip()
            if not s: continue
            try: d=json.loads(s)
            except: continue
            ts=(time.perf_counter()-t0)*1000.0; out['events']+=1
            piece=d.get('response','')
            if piece:
                out['content_events']+=1; out['text']+=piece; out['token_times_ms'].append(round(ts,3))
                if out['first_content_ms'] is None: out['first_content_ms']=round(ts,3)
            if d.get('done'): out['done']=d; out['done_ms']=round(ts,3)
        conn.close()
    elif engine=='llama':
        body=json.dumps({'prompt':prompt,'n_predict':max_tokens,'temperature':0,'top_p':1.0,'top_k':0,'repeat_penalty':1.0,'seed':42,'min_p':0.0,'stream':True,'cache_prompt':False}).encode()
        conn=http.client.HTTPConnection('127.0.0.1',B.LLAMA_PORT,timeout=120); conn.request('POST','/completion',body,{'Content-Type':'application/json'})
        resp=conn.getresponse(); out['status']=resp.status
        while True:
            line=resp.readline()
            if not line: break
            s=line.decode('utf-8','replace').rstrip('\r\n')
            if not s.startswith('data:'): continue
            try: d=json.loads(s[5:].strip())
            except: continue
            ts=(time.perf_counter()-t0)*1000.0; out['events']+=1
            piece=d.get('content','')
            if piece:
                out['content_events']+=1; out['text']+=piece; out['token_times_ms'].append(round(ts,3))
                if out['first_content_ms'] is None: out['first_content_ms']=round(ts,3)
            if d.get('stop') is True or d.get('stop_type') is not None:
                out['done']=d; out['done_ms']=round(ts,3); break
        conn.close()
    out['wall_ms']=round((time.perf_counter()-t0)*1000.0,3)
    if out['done'] and out['done'].get('error'): out['error']=out['done'].get('error')
    out['text_sha256']=B.sha_text(out['text'])
    return out

def cancel_test(engine):
    if engine=='enr':
        body=json.dumps({'model':B.ENR_MODEL,'prompt':B.BOS+'Write a long detailed numbered list of all US states. Start: 1.','max_tokens':512,'temperature':0,'top_p':1.0,'top_k':0,'repeat_penalty':1.0,'seed':42}).encode()
        t0=time.perf_counter(); conn=http.client.HTTPConnection('127.0.0.1',B.ENR_PORT,timeout=120); conn.request('POST','/api/v1/inference/stream',body,{'Content-Type':'application/json','Accept':'text/event-stream'})
        resp=conn.getresponse(); out={'status':resp.status,'events':0,'token_events':0,'request_id':None,'cancel_sent_ms':None,'cancel_response':None,'events_after_cancel':0,'done':None,'done_ms':None,'wall_ms':None,'error':None,'text_len_after_cancel':0}
        ev=None; cancelled=False; cancel_ts=None; text=''
        while True:
            line=resp.readline()
            if not line: break
            s=line.decode('utf-8','replace').rstrip('\r\n')
            if s.startswith('event:'): ev=s[6:].strip(); continue
            if not s.startswith('data:'): continue
            try: d=json.loads(s[5:].strip())
            except: continue
            ts=(time.perf_counter()-t0)*1000.0; out['events']+=1
            if ev=='start': out['request_id']=d.get('request_id')
            elif ev=='token':
                out['token_events']+=1; text+=d.get('text','')
                if cancelled: out['events_after_cancel']+=1
                if not cancelled and out['token_events']>=1 and out['request_id']:
                    cancelled=True; cancel_ts=ts; out['cancel_sent_ms']=round(ts,3)
                    cr=B.post(B.ENR_PORT,'/api/v1/inference/cancel',{'request_id':out['request_id']},timeout=30)
                    out['cancel_response']={'status':cr.get('status'),'json':cr.get('json')}
            elif ev=='done':
                out['done']=d; out['done_ms']=round(ts,3)
        conn.close(); out['wall_ms']=round((time.perf_counter()-t0)*1000.0,3); out['generated_text_len']=len(text)
        return out
    else:
        # client disconnect after first streamed content token
        port=B.OLLAMA_PORT if engine=='ollama' else B.LLAMA_PORT
        if engine=='ollama':
            body=json.dumps({'model':B.OLLAMA_MODEL,'prompt':'Write a long detailed numbered list of all US states. Start: 1.','raw':True,'stream':True,'keep_alive':'60m','options':{'temperature':0,'top_p':1.0,'top_k':0,'repeat_penalty':1.0,'seed':42,'num_predict':512,'num_ctx':4096,'cache_prompt':False}}).encode()
            path='/api/generate'; start_marker='response'
        else:
            body=json.dumps({'prompt':'Write a long detailed numbered list of all US states. Start: 1.','n_predict':512,'temperature':0,'top_p':1.0,'top_k':0,'repeat_penalty':1.0,'seed':42,'min_p':0.0,'stream':True,'cache_prompt':False}).encode()
            path='/completion'; start_marker='content'
        t0=time.perf_counter(); conn=http.client.HTTPConnection('127.0.0.1',port,timeout=120); conn.request('POST',path,body,{'Content-Type':'application/json'}); resp=conn.getresponse()
        out={'status':resp.status,'first_content_ms':None,'closed_after_ms':None,'events_before_close':0,'note':'No explicit cancel endpoint used; client closes stream after first content token.'}
        while True:
            line=resp.readline()
            if not line: break
            s=line.decode('utf-8','replace').strip()
            if not s: continue
            payload=s[5:].strip() if s.startswith('data:') else s
            try: d=json.loads(payload)
            except: continue
            if d.get(start_marker):
                out['events_before_close']+=1; out['first_content_ms']=round((time.perf_counter()-t0)*1000.0,3); break
        conn.close(); out['closed_after_ms']=round((time.perf_counter()-t0)*1000.0,3)
        time.sleep(1.0)
        if engine=='ollama':
            out['ps_after_close']=B.get(B.OLLAMA_PORT,'/api/ps').get('json')
        else:
            sl=B.get(B.LLAMA_PORT,'/slots').get('json')
            out['slots_after_close']=sl
        return out

def run():
    data={'meta':{'started_at':B.now(),'model_sha256':B.MODEL_SHA},'engines':{}}
    B.save_json(OUT,data)
    for engine in ['enr','llama','ollama']:
        print('=== api semantics',engine,flush=True); tel=None
        setup=prep(engine); ed={'setup':setup,'stop':{},'streaming':{},'cancel':None,'error_cases':{}}; data['engines'][engine]=ed; B.save_json(OUT,data)
        for stop in [' Paris','Paris']:
            rec=chat_stop(engine,stop); ed['stop'][stop]=rec
            print('stop',engine,repr(stop),rec,flush=True)
        prompt='List the numbers from 1 to 20 separated by commas. Output only the list.'
        st=stream_block(engine,prompt,96); ed['streaming']=st
        print('stream',engine,'first_ms',st.get('first_content_ms'),'content_events',st.get('content_events'),'done_ms',st.get('done_ms'),'reason',(st.get('done') or {}).get('done_reason') or (st.get('done') or {}).get('reason') or (st.get('done') or {}).get('stop_type'),'len',len(st.get('text','')),flush=True)
        ed['cancel']=cancel_test(engine); print('cancel',engine,json.dumps(ed['cancel'])[:500],flush=True)
        # simple error cases
        if engine=='enr':
            cases={'malformed_json':B.post(B.ENR_PORT,'/api/v1/inference',b'{bad',timeout=30),'missing_model':B.post(B.ENR_PORT,'/api/v1/inference',{'prompt':'hi'},timeout=30),'unknown_model':B.post(B.ENR_PORT,'/api/v1/inference',{'model':'nope','prompt':'hi'},timeout=30)}
        elif engine=='ollama':
            cases={'malformed_json':B.post(B.OLLAMA_PORT,'/api/generate',b'{bad',timeout=30),'missing_model':B.post(B.OLLAMA_PORT,'/api/generate',{'prompt':'hi'},timeout=30),'unknown_model':B.post(B.OLLAMA_PORT,'/api/generate',{'model':'nope','prompt':'hi'},timeout=30)}
        else:
            cases={'malformed_json':B.post(B.LLAMA_PORT,'/completion',b'{bad',timeout=30),'missing_prompt':B.post(B.LLAMA_PORT,'/completion',{},timeout=30),'unknown_model':B.post(B.LLAMA_PORT,'/completion',{'prompt':'hi'},timeout=30)}
        ed['error_cases']={k:{'status':v.get('status'),'error':v.get('error'),'body':str(v.get('json') or v.get('raw_text') or '')[:500]} for k,v in cases.items()}
        B.save_json(OUT,data); cleanup(engine)
    data['meta']['finished_at']=B.now(); B.save_json(OUT,data); print('DONE',OUT,flush=True)
if __name__=='__main__': run()
