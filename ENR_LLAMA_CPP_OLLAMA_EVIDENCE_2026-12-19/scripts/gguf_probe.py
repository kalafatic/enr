#!/usr/bin/env python3
"""Minimal GGUF v2/v3 metadata/tensor probe (independent of ENR/llama.cpp parsers)."""
import json, struct, sys, hashlib
from pathlib import Path
from collections import Counter

TYPES={0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',30:'BF16'}
ST={0:'u8',1:'i8',2:'u16',3:'i16',4:'u32',5:'i32',6:'f32',7:'bool',8:'str',9:'array',10:'u64',11:'i64',12:'f64'}
SIZES={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}

class R:
    def __init__(self,f): self.f=f
    def read(self,n):
        b=self.f.read(n)
        if len(b)!=n: raise EOFError(f'need {n} got {len(b)}')
        return b
    def u32(self): return struct.unpack('<I',self.read(4))[0]
    def i32(self): return struct.unpack('<i',self.read(4))[0]
    def u64(self): return struct.unpack('<Q',self.read(8))[0]
    def f32(self): return struct.unpack('<f',self.read(4))[0]
    def f64(self): return struct.unpack('<d',self.read(8))[0]
    def string(self):
        n=self.u64(); return self.read(n).decode('utf-8','replace')
    def value(self,t,deep=True):
        if t==0: return self.read(1)[0]
        if t==1: return struct.unpack('<b',self.read(1))[0]
        if t==2: return struct.unpack('<H',self.read(2))[0]
        if t==3: return struct.unpack('<h',self.read(2))[0]
        if t==4: return self.u32()
        if t==5: return self.i32()
        if t==6: return self.f32()
        if t==7: return self.read(1)[0]!=0
        if t==8: return self.string()
        if t==10: return self.u64()
        if t==11: return struct.unpack('<q',self.read(8))[0]
        if t==12: return self.f64()
        if t==9:
            et=self.u32(); n=self.u64()
            if et in (0,1,2,3,4,5,6,7,10,11,12):
                # fast batch read if primitive
                if et==8:
                    vals=[self.string() for _ in range(n)]
                else:
                    sz=SIZES[et]
                    raw=self.read(sz*n)
                    vals=[raw[i*sz:(i+1)*sz] for i in range(min(n,0))] # not needed
                    # decode only small arrays fully; for big token/score arrays decode when asked
                    vals=[None]*n
                return {'__array_type__':ST.get(et,str(et)),'length':n,'values':vals}
            if et==8:
                vals=[self.string() for _ in range(n)]
                return {'__array_type__':'str','length':n,'values':vals}
            vals=[self.value(et) for _ in range(n)]
            return {'__array_type__':ST.get(et,str(et)),'length':n,'values':vals}
        raise ValueError(f'unknown type {t}')

def parse_array_better(r,et,deep_names=()):
    n=r.u64()
    if et==8:
        vals=[r.string() for _ in range(n)]
    elif et in SIZES:
        sz=SIZES[et]; raw=r.read(sz*n)
        if et in (4,):
            vals=list(struct.unpack('<%dI'%n, raw)) if n else []
        elif et in (5,):
            vals=list(struct.unpack('<%di'%n, raw)) if n else []
        elif et==6:
            vals=list(struct.unpack('<%df'%n, raw)) if n else []
        elif et in (0,1,2,3,7,10,11,12):
            fmt={0:'B',1:'b',2:'H',3:'h',7:'B',10:'Q',11:'q',12:'d'}[et]
            vals=list(struct.unpack('<%d%s'%(n,fmt), raw)) if n else []
    else:
        vals=[read_value(r,et) for _ in range(n)]
    return vals

def read_value(r,t):
    if t==9:
        et=r.u32(); n=r.u64()
        if et==8:
            vals=[r.string() for _ in range(n)]
        elif et in SIZES:
            sz=SIZES[et]; raw=r.read(sz*n)
            fmt={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'B',10:'Q',11:'q',12:'d'}[et]
            vals=list(struct.unpack('<%d%s'%(n,fmt),raw)) if n else []
        else:
            vals=[read_value(r,et) for _ in range(n)]
        return {'array_type':ST.get(et,str(et)),'length':n,'values':vals}
    if t==8: return r.string()
    if t==0: return r.read(1)[0]
    if t==1: return struct.unpack('<b',r.read(1))[0]
    if t==2: return struct.unpack('<H',r.read(2))[0]
    if t==3: return struct.unpack('<h',r.read(2))[0]
    if t==4: return r.u32()
    if t==5: return r.i32()
    if t==6: return r.f32()
    if t==7: return r.read(1)[0]!=0
    if t==10: return r.u64()
    if t==11: return struct.unpack('<q',r.read(8))[0]
    if t==12: return r.f64()
    raise ValueError(f'unknown type {t}')

def probe(path, sha=None):
    p=Path(path)
    with open(p,'rb') as f:
        r=R(f)
        magic=f.read(4)
        if magic!=b'GGUF': raise ValueError('bad magic')
        version=r.u32(); n_tensors=r.u64(); n_kv=r.u64()
        meta={}; skipped={}
        for _ in range(n_kv):
            key=r.string(); t=r.u32()
            if key in ('tokenizer.ggml.tokens','tokenizer.ggml.merges','tokenizer.ggml.scores','tokenizer.ggml.token_type'):
                # parse but retain summary only
                v=read_value(r,t)
                if isinstance(v,dict):
                    vals=v['values']
                    if key=='tokenizer.ggml.tokens':
                        meta[key+'.count']=len(vals)
                        meta[key+'.first']=vals[:8]
                        meta[key+'.special_ids_present']={tok: vals.index(tok) if tok in vals else None for tok in ['<s>','</s>','<unk>','<pad>','<|begin_of_text|>','<|eot_id|>','<|start_header_id|>','<|end_header_id|>','<think>','</think>']}
                    elif key=='tokenizer.ggml.merges':
                        meta[key+'.count']=len(vals)
                    elif key=='tokenizer.ggml.scores':
                        meta[key+'.count']=len(vals)
                    elif key=='tokenizer.ggml.token_type':
                        meta[key+'.count']=len(vals); meta[key+'.histogram']=dict(Counter(vals))
                else:
                    skipped[key]=type(v).__name__
            else:
                v=read_value(r,t)
                if key=='tokenizer.chat_template' and isinstance(v,str):
                    meta[key]=v
                    meta[key+'.sha256']=hashlib.sha256(v.encode()).hexdigest()
                    meta[key+'.length']=len(v)
                else:
                    meta[key]=v
        tensors=[]; type_counts=Counter(); elem_total=0; max_off=0
        for i in range(n_tensors):
            name=r.string(); nd=r.u32(); dims=[r.u64() for _ in range(nd)]; gt=r.u32(); off=r.u64()
            elems=1
            for d in dims: elems*=d
            elem_total+=elems
            tname=TYPES.get(gt, f'type_{gt}')
            type_counts[tname]+=1
            max_off=max(max_off, off)
            tensors.append({'name':name,'dims':dims,'type':gt,'type_name':tname,'offset':off,'elements':elems})
        align=meta.get('general.alignment',32)
        header_end=f.tell(); data_start=(header_end+align-1)//align*align
    return {
        'path':str(p),'sha256':sha,
        'size_bytes':p.stat().st_size,'magic':magic.decode('latin1'),'version':version,
        'tensor_count':n_tensors,'kv_count':n_kv,'metadata':meta,
        'tensors':tensors,'tensor_type_counts':dict(type_counts),'total_elements':elem_total,
        'header_end_offset':header_end,'data_section_start':data_start,'max_tensor_offset':max_off,
    }

if __name__=='__main__':
    out=probe(sys.argv[1], sys.argv[2] if len(sys.argv)>2 else None)
    print(json.dumps(out,indent=2,default=str))
