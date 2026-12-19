#!/usr/bin/env python3
import json, math, struct, subprocess, sys, time
from pathlib import Path
sys.path.insert(0,'/tmp/opencode/llama_adapter_2026-12-19_v2/scripts')
import bench_lib as B
P=B.PROMPTS['sets']
cases=[('capital',[128000,3923,374,279,6864,315,9822,30,22559,449,1120,279,3363,836,13]),
       ('gen',[128000]+P['gen_128'][0]['tokenIds']),
       ('ttft512',[128000]+P['ttft_512'][0]['tokenIds']),
       ('ttft2048',[128000]+P['ttft_2048'][0]['tokenIds'])]
B.stop_enr_server(); B.unload_ollama(); B.stop_llama(); time.sleep(.3)
JAVA='/usr/lib/jvm/java-25-openjdk-amd64/bin/java'
CP=Path('/tmp/opencode/enr_remediation/server_cp.txt').read_text().strip()
SCRIPTS='/tmp/opencode/llama_adapter_2026-12-19_v2/scripts'
env=B.os.environ.copy(); env['LD_LIBRARY_PATH']=B.CUDA_LIB+':'+env.get('LD_LIBRARY_PATH','')
ENR_KV = (sys.argv[1] if len(sys.argv)>1 else 'F16').upper()
out={'meta':{'timestamp':B.now(),'model_sha256':B.MODEL_SHA,'cases':[c[0] for c in cases],'llama_kv_types':['f32','f16'],'enr_kv':ENR_KV,'tolerance_note':'full-model logit comparison; exact tolerance reported per case'},'rows':[]}
def read_f32(path):
    return struct.unpack('<%df'%(Path(path).stat().st_size//4), Path(path).read_bytes())
def metrics(a,b):
    n=min(len(a),len(b)); ma=0.0; sdiff=0.0; sref=0.0
    for i in range(n):
        d=a[i]-b[i]; ma=max(ma,abs(d)); sdiff+=d*d; sref+=a[i]*a[i]
    argA=max(range(len(a)),key=lambda i:a[i]); argB=max(range(len(b)),key=lambda i:b[i])
    topA=sorted(range(len(a)),key=lambda i:a[i],reverse=True)[:5]; topB=sorted(range(len(b)),key=lambda i:b[i],reverse=True)[:5]
    return {'max_abs_diff':ma,'rel_rms':math.sqrt(sdiff/sref) if sref else None,'argmax_enr':argA,'argmax_other':argB,'argmax_match':argA==argB,'top5_enr':topA,'top5_other':topB,'top5_overlap':len(set(topA)&set(topB))}
for name,tokens in cases:
    csv=','.join(map(str,tokens))
    enr_bin=B.RAW/f'logits_enr_{name}.bin'; enr_log=B.LOGS/f'logits_enr_{name}.log'
    r=subprocess.run([JAVA,'--enable-native-access=ALL-UNNAMED','-Xmx4g','-Denr.kv.precision='+ENR_KV,'-cp',CP+':'+SCRIPTS,'EnrLogits',B.MODEL_PATH,csv,str(enr_bin)],capture_output=True,text=True,timeout=600)
    Path(enr_log).write_text(r.stdout+r.stderr)
    assert r.returncode==0, r.stderr
    enr_meta=json.loads([l for l in r.stdout.splitlines() if l.strip().startswith('{')][-1])
    enr=read_f32(enr_bin)
    row={'case':name,'n_tokens':len(tokens),'enr_meta':enr_meta,'comparisons':{}}
    for kv in ['f32','f16']:
        lb=B.RAW/f'logits_llama_{name}_{kv}.bin'; ll=B.LOGS/f'logits_llama_{name}_{kv}.log'
        args=[f'{SCRIPTS}/llama_logits',B.MODEL_PATH,csv,str(lb),kv,'4096']
        rr=subprocess.run(args,capture_output=True,text=True,timeout=600,env=env)
        Path(ll).write_text(rr.stdout+rr.stderr)
        assert rr.returncode==0, rr.stderr
        lmeta=json.loads([l for l in rr.stdout.splitlines() if l.strip().startswith('{')][-1])
        lvals=read_f32(lb)
        m=metrics(enr,lvals)
        row['comparisons'][kv]={'llama_meta':lmeta,'metrics':m}
        print(name,kv,'max_abs',m['max_abs_diff'],'relRMS',m['rel_rms'],'argmax',m['argmax_match'],m['argmax_enr'],m['argmax_other'],'top5',m['top5_overlap'],'enr_ms',enr_meta['decode_ms'],'llama_ms',lmeta['decode_ms'],flush=True)
    out['rows'].append(row); B.save_json(B.RAW/'logits_compare.json',out)
print('DONE')
