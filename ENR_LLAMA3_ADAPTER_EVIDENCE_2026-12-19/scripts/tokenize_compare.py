#!/usr/bin/env python3
import base64, hashlib, json, sys, time
from pathlib import Path
sys.path.insert(0,'/tmp/opencode/llama_adapter_2026-12-19_v2/scripts')
import bench_lib as B
corpus=json.loads((B.RAW/'tokenization_corpus.json').read_text())
enr=[json.loads(l) for l in (B.RAW/'enr_tokenize.jsonl').read_text().splitlines() if l.strip()]
B.unload_enr(); B.unload_ollama(); B.stop_llama(); time.sleep(.3)
info=B.start_llama('llama_tokenize_server.log')
rows=[]; mism=[]
try:
    for i,e in enumerate(corpus):
        r=B.post(B.LLAMA_PORT,'/tokenize',{'content':e['text'],'add_special':True},timeout=120)
        j=r.get('json') or {}
        ids=j.get('tokens') or []
        s=','.join(str(x) for x in ids)
        h=hashlib.sha256(s.encode()).hexdigest()
        rec={'index':i,'id':e['id'],'enr_count':enr[i]['count'],'enr_sha256':enr[i]['sha256'],'llama_count':len(ids),'llama_sha256':h,'match':(len(ids)==enr[i]['count'] and h==enr[i]['sha256'])}
        rows.append(rec)
        if not rec['match']:
            mism.append(rec)
            if len(mism)<=10:
                print('MISMATCH',e['id'],'enr',enr[i]['count'],enr[i]['sha256'][:12],'llama',len(ids),h[:12], 'first tokens llama',ids[:8],'text prefix',repr(e['text'][:80]))
        if (i+1)%25==0 or i==len(corpus)-1:
            print('progress',i+1,'/',len(corpus),'mismatches',len(mism),flush=True)
finally:
    B.stop_llama()
out={'meta':{'timestamp':B.now(),'model_sha256':B.MODEL_SHA,'entries':len(corpus),'llama_tokenize_endpoint':'/tokenize add_special=true','enr_prepended_bos':True},
     'matches':len(corpus)-len(mism),'mismatches':len(mism),'rows':rows,'mismatch_details':mism}
B.save_json(B.RAW/'tokenization_compare.json',out)
print('DONE matches',out['matches'],'mismatches',out['mismatches'])
