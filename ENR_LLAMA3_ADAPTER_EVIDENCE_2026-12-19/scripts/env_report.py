#!/usr/bin/env python3
import hashlib, json, os, platform, subprocess, datetime, pathlib, re
OUT=pathlib.Path('/tmp/opencode/llama_adapter_2026-12-19_v2/raw/environment.json')
def run(cmd, timeout=30, env=None, check=False):
    try:
        r=subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        return {'cmd':cmd,'rc':r.returncode,'stdout':r.stdout.strip(),'stderr':r.stderr.strip()}
    except Exception as e:
        return {'cmd':cmd,'error':repr(e)}
def sh(cmd):
    return subprocess.check_output(['bash','-lc',cmd],text=True,stderr=subprocess.STDOUT,timeout=60).strip()
def file_hash(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def file_info(p):
    p=pathlib.Path(p)
    if not p.exists(): return {'path':str(p),'exists':False}
    return {'path':str(p),'exists':True,'size':p.stat().st_size,'mtime':datetime.datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat()}

env={}
env['captured_at']=datetime.datetime.now().astimezone().isoformat(timespec='seconds')
env['hostname']=platform.node()
env['os']={ 'platform':platform.platform(), 'kernel':platform.release(), 'distro': open('/etc/os-release').read().replace('\n','; ') if pathlib.Path('/etc/os-release').exists() else None }
env['cpu']={'arch':platform.machine(), 'logical_cpus':os.cpu_count(), 'lscpu':sh("lscpu | grep -E 'Model name|CPU\\(s\\):|Thread|Core|Socket|NUMA node' | head -20")}
env['ram']={'free_h':sh('free -h'), 'meminfo':sh("grep -E 'MemTotal|MemAvailable|SwapTotal' /proc/meminfo")}
env['gpu']=run(['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.used,memory.free,utilization.gpu,power.draw,temperature.gpu,compute_cap,uuid','--format=csv,noheader']).get('stdout')
env['nvidia_smi_version']=run(['nvidia-smi','--query-gpu=driver_version,vbios_version','--format=csv,noheader']).get('stdout')
env['cuda_libraries']=run(['bash','-lc',"ldconfig -p | grep -E 'libcuda\\.so|libcudart|libcublas' | head -20"]).get('stdout')
env['java']=run(['/usr/lib/jvm/java-25-openjdk-amd64/bin/java','-version'])
env['maven']=run(['bash','-lc','JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 PATH=/usr/lib/jvm/java-25-openjdk-amd64/bin:$PATH mvn -version | head -4'])
env['git_enr']={'head':sh('git -C /home/petr/git/enr-221126 rev-parse HEAD'), 'branch':sh('git -C /home/petr/git/enr-221126 branch --show-current'), 'status_short':sh('git -C /home/petr/git/enr-221126 status --short'), 'diff_stat':sh('git -C /home/petr/git/enr-221126 diff --stat | tail -5')}
env['git_enr']['status_sha256']=hashlib.sha256(env['git_enr']['status_short'].encode()).hexdigest()
env['enr_service']={
 'version':run(['curl','-sS','http://127.0.0.1:28793/']).get('stdout'),
 'status':run(['curl','-sS','http://127.0.0.1:28793/api/v1/status']).get('stdout'),
 'server_pid':sh("pgrep -f 'EnrBenchServer /tmp/opencode/llama_adapter_2026-12-19_v2/enr/enr.yaml' | head -1"),
 'classpath':pathlib.Path('/tmp/opencode/enr_remediation/server_cp.txt').read_text().strip(),
}
for mod in ['enr-core','enr-model-loader','enr-tokenizer','enr-compute','enr-compute-cpu','enr-compute-cuda','enr-inference','enr-runtime','enr-manager','enr-server','enr-cli']:
    for f in [pathlib.Path('/home/petr/git/enr-221126')/mod/'target/classes']:
        if f.exists():
            env['enr_service'].setdefault('class_dirs',[]).append(str(f))
env['model']=json.load(open('/tmp/opencode/llama_adapter_2026-12-19_v2/raw/model_probe.json'))
env['llama_cpp']={
 'source_repo':'/home/petr/git/llama.cpp',
 'source_commit':sh('git -C /home/petr/git/llama.cpp rev-parse HEAD'),
 'source_commit_subject':sh('git -C /home/petr/git/llama.cpp log -1 --oneline'),
 'build_dir':'/tmp/opencode/llama-cuda-build',
 'binaries':{n:file_info('/tmp/opencode/llama-cuda-build/bin/'+n) for n in ['llama-bench','llama-server','llama-cli','llama-tokenize','libggml-cuda.so']},
 'versions':{
   'llama-server':run(['/tmp/opencode/llama-cuda-build/bin/llama-server','--version'],env={**os.environ,'LD_LIBRARY_PATH':'/tmp/opencode/cuda13/nvidia/cu13/lib:'+os.environ.get('LD_LIBRARY_PATH','')}),
   'llama-bench':run(['/tmp/opencode/llama-cuda-build/bin/llama-bench','--help'],env={**os.environ,'LD_LIBRARY_PATH':'/tmp/opencode/cuda13/nvidia/cu13/lib:'+os.environ.get('LD_LIBRARY_PATH','')}),
   'nvcc':run(['/tmp/opencode/cuda13/nvidia/cu13/bin/nvcc','--version']),
   'devices':run(['/tmp/opencode/llama-cuda-build/bin/llama-bench','--list-devices'],env={**os.environ,'LD_LIBRARY_PATH':'/tmp/opencode/cuda13/nvidia/cu13/lib:'+os.environ.get('LD_LIBRARY_PATH','')}),
 },
 'cmake_cache':{},
 'server_pid':sh("pgrep -f '/tmp/opencode/llama-cuda-build/bin/llama-server' | head -1"),
 'prebuilt_cpu_repo_build':{'path':'/home/petr/git/llama.cpp/build/bin','ggml_cuda':False,'version_output':run(['/home/petr/git/llama.cpp/build/bin/llama-bench','-h']).get('rc')},
}
for line in open('/tmp/opencode/llama-cuda-build/CMakeCache.txt',errors='replace'):
    if line.startswith('#') or '=' not in line: continue
    k,v=line.strip().split('=',1)
    if k in ('GGML_CUDA','CMAKE_BUILD_TYPE','CMAKE_CUDA_ARCHITECTURES','GGML_CUDA_FA','GGML_CUDA_GRAPHS','GGML_NATIVE','CMAKE_CUDA_COMPILER','CMAKE_CXX_COMPILER','CMAKE_C_COMPILER','LLAMA_BUILD_SERVER','LLAMA_BUILD_TOOLS','GGML_BACKEND_DL','GGML_CUDA_FORCE_MMQ','GGML_CUDA_FORCE_CUBLAS','CMAKE_CUDA_COMPILER_VERSION','CUDAToolkit_VERSION'):
        env['llama_cpp']['cmake_cache'][k]=v
# source file line references for audit
env['llama_cpp']['key_files']={f:file_info('/home/petr/git/llama.cpp/'+f) for f in ['ggml/src/gguf.cpp','ggml/src/ggml-quants.c','ggml/src/ggml-common.h','ggml/src/ggml-cuda/ggml-cuda.cu','ggml/src/ggml-cuda/common.cuh']}
env['ollama']={
 'version':run(['ollama','--version']),
 'api_version':run(['curl','-sS','http://127.0.0.1:11434/api/version']),
 'service_pid':sh("pgrep -f '/usr/local/bin/ollama serve' | head -1"),
 'binary':file_info('/usr/local/bin/ollama'),
 'binary_sha256':file_hash('/usr/local/bin/ollama'),
 'runner_binary':file_info('/usr/local/lib/ollama/llama-server'),
 'runner_version':run(['/usr/local/lib/ollama/llama-server','--version']),
 'bundled_cuda':{
   'libcudart':file_info('/usr/local/lib/ollama/cuda_v13/libcudart.so.13.0.96'),
   'libcublas':file_info('/usr/local/lib/ollama/cuda_v13/libcublas.so.13.1.1.3'),
   'libggml_cuda':file_info('/usr/local/lib/ollama/cuda_v13/libggml-cuda.so'),
 },
 'model_tag':'llama3.2:3b',
 'model_show':json.load(open('/tmp/opencode/ollama_show_llama32.json')),
 'model_blob':'/usr/share/ollama/.ollama/models/blobs/sha256-dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff',
 'model_blob_sha256':'dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff',
 'model_blob_size':pathlib.Path('/usr/share/ollama/.ollama/models/blobs/sha256-dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff').stat().st_size,
}
env['comparison_configuration']={
 'enr_native':{
   'server_port':28793,'runtime_version':'2.6.12','model_path':env['model']['path'],'model_id':'Llama-3.2-3B-Instruct-Q4_K_M',
   'execution_path':'fused_cuda (llama3 adapter)','gpu_offload':'all layers fused on device','kv_cache':'F32 dynamic host-plan/device allocation',
   'context_config':'model max_seq_len 131072; benchmark requests up to 32768 prompt + 1 output; lazy KV growth',
   'prefill_batch':'chunks capped at 2048 tokens (GpuTransformer.prefillBatched chunkCap)','decode':'single-token fused path',
   'sampling':'temperature 0, top_p 0.9, top_k 40, repeat_penalty 1.1, seed 42 (ENR defaults; raw API explicit)',
   'chat_template':'Llama 3 template, llama3_chat_date=off (Cutting Knowledge Date only, no Today Date)'
 },
 'llama_cpp':{
   'server_port':28794,'binary':'/tmp/opencode/llama-cuda-build/bin/llama-server','source_commit':env['llama_cpp']['source_commit'],
   'args':'-ngl 99 -c 40960 -b 2048 -ub 512 -np 8 -kvu -fa auto --fit off --no-webui --metrics',
   'kv_cache':'F16 (llama.cpp defaults ctk=f16 ctv=f16)','context_config':'40960 context, unified KV, 8 slots',
   'batch_size':2048,'ubatch_size':512,'gpu_layers':99,'flash_attn':'auto','sampling':'temperature 0, top_p 0.9, top_k 40, repeat_penalty 1.1, seed 42',
   'engine_bench_tool':'llama-bench (build commit eb25b7263) defaults: -b 2048 -ub 512 -fa auto -ngl -1/all, ctk/ctv f16'
 },
 'ollama':{
   'server_port':11434,'service':'production ollama serve (pid 6861, version 0.40.16)','model_tag':'llama3.2:3b',
   'model_blob_sha256':env['ollama']['model_blob_sha256'],'model_blob_size':env['ollama']['model_blob_size'],
   'model_representation':'byte-identical GGUF blob to ENR/llama.cpp model (SHA-256 verified)',
   'context_config':'num_ctx=40960 requested per API call','kv_cache_type':'NOT_DISCOVERABLE via API (Ollama 0.40.16 production service not restarted/modified)',
   'batch_size':'NOT_DISCOVERABLE via API','ubatch_size':'NOT_DISCOVERABLE via API','gpu_offload':'production Ollama GPU runner (llama.cpp 0.9.0-dev commit 6c01da627 per bundled llama-server --version)',
   'sampling':'temperature 0, top_p 0.9, top_k 40, repeat_penalty 1.1, seed 42 (raw=true for raw prompt tests; chat API for quality tests)'
 }
}
OUT.write_text(json.dumps(env,indent=2,default=str))
print(json.dumps({k:env[k] for k in ['captured_at','hostname','gpu','java','maven','git_enr']},indent=2))
print('wrote',OUT,OUT.stat().st_size)
