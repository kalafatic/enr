#!/usr/bin/env python3
"""Simple ENR Llama3Adapter vs Ollama benchmark (measurement only)."""
import hashlib, http.client, json, math, os, re, signal, statistics, subprocess, sys, time
from datetime import datetime
from pathlib import Path

BASE = Path('/tmp/opencode/enr_upstream_analysis_2026-12-19')
RAW = BASE / 'raw'
LOGS = BASE / 'logs'
RAW.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

ENR_PORT = 28793
ENR_CONFIG = '/tmp/opencode/llama_adapter_2026-12-19_v2/enr/enr.yaml'
ENR_CP = Path('/tmp/opencode/enr_remediation/server_cp.txt').read_text().strip() + ':/tmp/opencode/enr_comprehensive'
ENR_JAVA = '/usr/lib/jvm/java-25-openjdk-amd64/bin/java'
ENR_MODEL_PATH = '/home/petr/.enr/models/llama3.2-3b/Llama-3.2-3B-Instruct-Q4_K_M.gguf'
ENR_MODEL_ID = 'Llama-3.2-3B-Instruct-Q4_K_M'
OLLAMA_PORT = 11434
OLLAMA_MODEL = 'llama3.2:3b'
REPO = Path('/home/petr/git/enr-221126')

SYSTEM_PROMPT = 'You are a helpful assistant. Follow the user instructions exactly.'
WARMUP_USER = 'Warm-up request: reply with the single word READY.'
LIFECYCLE_USER = 'Lifecycle check: reply with the single word READY.'
DECODE_USER = ('Canyon: Write an extremely long, detailed technical manual about distributed consensus '
               'algorithms with at least 20 chapters. Important: write all chapters continuously in one '
               'response; never ask for permission or say you will continue later; do not stop until you '
               'have written at least 1500 words. Begin now:\n\nChapter 1:')
BASE_SENT = ('The quick brown fox jumps over the lazy dog near the quiet river bank '
             'while the morning sun rises over distant hills. ')
DECODE_TARGETS = [32, 128, 256, 512, 1024]
PREFILL_TARGETS = [128, 512, 1024, 2048, 4096, 8192]
REPS = 5
COMMON_REQ = {
    'temperature': 0,
    'top_p': 1.0,
    'top_k': 0,
    'repeat_penalty': 1.0,
    'seed': 42,
}
OLLAMA_NUM_CTX = 40960

RAW_RECORDS = []

def now_iso():
    return datetime.now().astimezone().isoformat(timespec='milliseconds')

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def sha256_text(s):
    return hashlib.sha256((s or '').encode('utf-8')).hexdigest()

def http_req(port, method, path, payload=None, timeout=900):
    body = payload if isinstance(payload, bytes) else (json.dumps(payload).encode() if payload is not None else None)
    headers = {'Content-Type': 'application/json', 'Accept': 'application/json'} if body is not None else {}
    t0 = time.perf_counter()
    status = None; raw = b''; err = None
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        conn.request(method, path, body, headers)
        r = conn.getresponse()
        status = r.status
        raw = r.read()
    except Exception as e:
        err = repr(e)
    finally:
        try: conn.close()
        except Exception: pass
    wall_ms = (time.perf_counter() - t0) * 1000.0
    try:
        j = json.loads(raw.decode('utf-8')) if raw else None
    except Exception:
        j = None
    return {
        'status': status,
        'wall_ms': round(wall_ms, 4),
        'json': j,
        'raw_text': raw.decode('utf-8', 'replace')[:4000] if raw else '',
        'error': err,
        'timestamp': now_iso(),
    }

def post_json(port, path, payload, timeout=900):
    return http_req(port, 'POST', path, payload, timeout=timeout)

def get_json(port, path, timeout=30):
    return http_req(port, 'GET', path, None, timeout=timeout)

def gpu_snapshot():
    keys = ['name', 'driver_version', 'memory_total_mib', 'memory_used_mib', 'memory_free_mib',
            'utilization_gpu_pct', 'power_draw_w', 'temperature_c', 'sm_clock_mhz', 'mem_clock_mhz']
    q = 'name,driver_version,memory.total,memory.used,memory.free,utilization.gpu,power.draw,temperature.gpu,clocks.current.sm,clocks.current.memory'
    try:
        out = subprocess.check_output(['nvidia-smi', '--query-gpu=' + q, '--format=csv,noheader,nounits'],
                                      text=True, timeout=10, stderr=subprocess.DEVNULL).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(',')]
        d = {}
        for k, v in zip(keys, parts):
            if k in ('name', 'driver_version'):
                d[k] = v
            else:
                try: d[k] = float(v)
                except Exception: d[k] = v
        return d
    except Exception as e:
        return {'error': repr(e)}

def gpu_apps():
    try:
        out = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory',
                                       '--format=csv,noheader,nounits'],
                                      text=True, timeout=10, stderr=subprocess.DEVNULL).strip()
        rows = []
        for line in out.splitlines():
            if not line.strip(): continue
            parts = [p.strip() for p in line.split(',', 2)]
            if len(parts) == 3:
                rows.append({'pid': int(parts[0]), 'process_name': parts[1], 'used_memory_mib': parts[2]})
        return rows
    except Exception as e:
        return [{'error': repr(e)}]

def gpu_mem():
    g = gpu_snapshot()
    return {'memory_used_mib': g.get('memory_used_mib'), 'memory_free_mib': g.get('memory_free_mib'),
            'utilization_gpu_pct': g.get('utilization_gpu_pct'), 'captured_at': now_iso()}

def compact_enr_chat_response(r):
    j = r.get('json') or {}
    return {
        'http_status': r.get('status'), 'error': r.get('error') or j.get('error'), 'wall_ms': r.get('wall_ms'),
        'content': j.get('content'), 'finish_reason': j.get('finish_reason'),
        'prompt_tokens': j.get('prompt_tokens'), 'completion_tokens': j.get('completion_tokens'),
        'tokenization_ms': j.get('tokenization_ms'), 'prefill_ms': j.get('prefill_ms'),
        'decode_ms': j.get('decode_ms'), 'ttft_ms': j.get('ttft_ms'), 'elapsed_ms': j.get('elapsed_ms'),
        'prefill_tokens_per_second': j.get('prefill_tokens_per_second'),
        'decode_tokens_per_second': j.get('decode_tokens_per_second'),
        'backend': j.get('backend'), 'selected_provider': j.get('selected_provider'),
        'fallback': j.get('fallback'), 'routing': {k: (j.get('routing') or {}).get(k) for k in
            ('architecture', 'native_executable', 'fallback', 'fallback_occurred', 'enr_id', 'missing_capabilities')},
        'raw_keys': sorted(j.keys()),
    }

def compact_ollama_chat_response(r):
    j = r.get('json') or {}
    msg = j.get('message') or {}
    return {
        'http_status': r.get('status'), 'error': r.get('error') or j.get('error'), 'wall_ms': r.get('wall_ms'),
        'content': msg.get('content'), 'finish_reason': j.get('done_reason'), 'done': j.get('done'),
        'prompt_eval_count': j.get('prompt_eval_count'),
        'prompt_eval_cached_count': j.get('prompt_eval_cached_count'),
        'prompt_eval_duration_ns': j.get('prompt_eval_duration'),
        'eval_count': j.get('eval_count'), 'eval_duration_ns': j.get('eval_duration'),
        'load_duration_ns': j.get('load_duration'), 'total_duration_ns': j.get('total_duration'),
        'model': j.get('model'), 'created_at': j.get('created_at'),
    }

def enr_chat(messages, max_tokens, timeout=900):
    body = {'model': ENR_MODEL_ID, 'messages': messages, 'max_tokens': max_tokens, **COMMON_REQ}
    r = post_json(ENR_PORT, '/api/v1/chat', body, timeout=timeout)
    rec = compact_enr_chat_response(r)
    rec.update({'engine': 'enr', 'request_body': body, 'wall_ms_http': r.get('wall_ms'), 'timestamp': r.get('timestamp')})
    RAW_RECORDS.append({'kind': 'enr_chat', 'request': body, 'response': rec})
    return rec

def ollama_chat(messages, max_tokens, timeout=900):
    options = dict(COMMON_REQ)
    options['num_predict'] = max_tokens
    options['num_ctx'] = OLLAMA_NUM_CTX
    body = {'model': OLLAMA_MODEL, 'messages': messages, 'stream': False, 'keep_alive': '60m', 'options': options}
    r = post_json(OLLAMA_PORT, '/api/chat', body, timeout=timeout)
    rec = compact_ollama_chat_response(r)
    rec.update({'engine': 'ollama', 'request_body': body, 'wall_ms_http': r.get('wall_ms'), 'timestamp': r.get('timestamp')})
    RAW_RECORDS.append({'kind': 'ollama_chat', 'request': body, 'response': rec})
    return rec

def raw_llama_prompt(user_text):
    """Explicit Llama-3.2 chat template for raw completion APIs (no date injection)."""
    return ('<|start_header_id|>system<|end_header_id|>\n\n' + SYSTEM_PROMPT +
            '<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n' + user_text +
            '<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n')

def compact_enr_raw_response(r):
    j = r.get('json') or {}
    return {
        'http_status': r.get('status'), 'error': r.get('error') or j.get('error'), 'wall_ms': r.get('wall_ms'),
        'text': j.get('text'), 'tokens': j.get('tokens'), 'reason': j.get('reason'),
        'prompt_tokens': j.get('prompt_tokens'), 'generated_tokens': j.get('generated_tokens'),
        'tokenization_ms': j.get('tokenization_ms'), 'prefill_ms': j.get('prefill_ms'),
        'decode_ms': j.get('decode_ms'), 'ttft_ms': j.get('ttft_ms'), 'elapsed_ms': j.get('elapsed_ms'),
        'prefill_tokens_per_second': j.get('prefill_tokens_per_second'),
        'decode_tokens_per_second': j.get('decode_tokens_per_second'),
        'backend': j.get('backend'), 'routing': {k: (j.get('routing') or {}).get(k) for k in
            ('architecture', 'native_executable', 'fallback', 'fallback_occurred', 'enr_id')},
    }

def compact_ollama_raw_response(r):
    j = r.get('json') or {}
    return {
        'http_status': r.get('status'), 'error': r.get('error') or j.get('error'), 'wall_ms': r.get('wall_ms'),
        'text': j.get('response'), 'done': j.get('done'), 'finish_reason': j.get('done_reason'),
        'prompt_eval_count': j.get('prompt_eval_count'),
        'prompt_eval_cached_count': j.get('prompt_eval_cached_count'),
        'prompt_eval_duration_ns': j.get('prompt_eval_duration'),
        'eval_count': j.get('eval_count'), 'eval_duration_ns': j.get('eval_duration'),
        'load_duration_ns': j.get('load_duration'), 'total_duration_ns': j.get('total_duration'),
        'model': j.get('model'), 'created_at': j.get('created_at'),
    }

def enr_raw_chat_template(prompt_text, max_tokens, timeout=900):
    body = {'model': ENR_MODEL_ID, 'prompt': '<|begin_of_text|>' + prompt_text,
            'max_tokens': max_tokens, **COMMON_REQ}
    r = post_json(ENR_PORT, '/api/v1/inference', body, timeout=timeout)
    rec = compact_enr_raw_response(r)
    rec.update({'engine': 'enr', 'request_body': body, 'wall_ms_http': r.get('wall_ms'), 'timestamp': r.get('timestamp')})
    RAW_RECORDS.append({'kind': 'enr_raw', 'request': body, 'response': rec})
    return rec

def ollama_raw_chat_template(prompt_text, max_tokens, timeout=900):
    options = dict(COMMON_REQ)
    options['num_predict'] = max_tokens
    options['num_ctx'] = OLLAMA_NUM_CTX
    body = {'model': OLLAMA_MODEL, 'prompt': prompt_text, 'raw': True, 'stream': False,
            'keep_alive': '60m', 'options': options}
    r = post_json(OLLAMA_PORT, '/api/generate', body, timeout=timeout)
    rec = compact_ollama_raw_response(r)
    rec.update({'engine': 'ollama', 'request_body': body, 'wall_ms_http': r.get('wall_ms'), 'timestamp': r.get('timestamp')})
    RAW_RECORDS.append({'kind': 'ollama_raw', 'request': body, 'response': rec})
    return rec

def cleanup_ollama(wait_s=60):
    t0 = time.perf_counter()
    api = post_json(OLLAMA_PORT, '/api/generate', {'model': OLLAMA_MODEL, 'keep_alive': 0}, timeout=120)
    api_wall = (time.perf_counter() - t0) * 1000.0
    empty = False
    deadline = time.time() + wait_s
    last_ps = None
    while time.time() < deadline:
        ps = get_json(OLLAMA_PORT, '/api/ps', timeout=10)
        last_ps = ps.get('json')
        if not ((last_ps or {}).get('models')):
            empty = True
            break
        time.sleep(0.2)
    until_ms = (time.perf_counter() - t0) * 1000.0
    time.sleep(0.5)
    return {'api_wall_ms': round(api_wall, 3), 'until_unloaded_ms': round(until_ms, 3),
            'api_status': api.get('status'), 'empty': empty, 'ps': last_ps, 'error': api.get('error')}

def cleanup_enr():
    r = post_json(ENR_PORT, '/api/v1/models/unload', {'id': ENR_MODEL_ID}, timeout=120)
    time.sleep(0.5)
    models = get_json(ENR_PORT, '/api/v1/models', timeout=10)
    return {'status': r.get('status'), 'wall_ms': r.get('wall_ms'), 'error': r.get('error'),
            'models_after': [m.get('id') for m in ((models.get('json') or {}).get('models') or [])]}

def chat_messages(user_text):
    return [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': user_text}]

def decode_metrics_common(rec, requested):
    actual = rec.get('completion_tokens') if rec.get('engine') == 'enr' else rec.get('eval_count')
    if rec.get('engine') == 'enr':
        dur = rec.get('decode_ms')
        reported = rec.get('decode_tokens_per_second')
    else:
        dur = (rec.get('eval_duration_ns') / 1e6) if rec.get('eval_duration_ns') is not None else None
        reported = (actual * 1000.0 / dur) if (actual is not None and dur and dur > 0) else None
    out = dict(rec)
    out['requested_generated_tokens'] = requested
    out['actual_generated_tokens'] = actual
    out['decode_duration_ms'] = dur
    out['completed_full_length'] = (actual == requested) if actual is not None else False
    out['early_stop_or_incomplete'] = (actual != requested) if actual is not None else True
    if actual is not None and dur is not None and dur > 0:
        out['decode_tps'] = actual * 1000.0 / dur
        out['time_per_generated_token_ms'] = dur / actual
    else:
        out['decode_tps'] = None
        out['time_per_generated_token_ms'] = None
    out['engine_reported_decode_tps'] = reported
    if actual is not None and dur is not None and dur > 0:
        out['decode_tps_gen_minus_1'] = max(0, actual - 1) * 1000.0 / dur
    else:
        out['decode_tps_gen_minus_1'] = None
    return out

def prefill_metrics_common(rec, target):
    if rec.get('engine') == 'enr':
        pt = rec.get('prompt_tokens')
        dur = rec.get('prefill_ms')
        ttft = rec.get('ttft_ms')
        cached = 0
    else:
        pt = rec.get('prompt_eval_count')
        dur = (rec.get('prompt_eval_duration_ns') / 1e6) if rec.get('prompt_eval_duration_ns') is not None else None
        ttft = None
        cached = rec.get('prompt_eval_cached_count')
    out = dict(rec)
    out['target_input_tokens'] = target
    out['actual_prompt_tokens'] = pt
    out['prompt_processing_duration_ms'] = dur
    out['ttft_ms'] = ttft
    out['prompt_tokens_cached_by_engine'] = cached
    out['prompt_tokens_uncached_estimate'] = (pt - cached) if (pt is not None and cached is not None) else pt
    if pt is not None and dur is not None and dur > 0:
        out['prompt_processing_tps'] = pt * 1000.0 / dur
    else:
        out['prompt_processing_tps'] = None
    out['truncated_or_error'] = bool(rec.get('error')) or rec.get('http_status') != 200
    return out

def stats(values):
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {'n': 0, 'median': None, 'mean': None, 'min': None, 'max': None, 'stdev': None}
    return {
        'n': len(vals),
        'median': round(statistics.median(vals), 4),
        'mean': round(statistics.mean(vals), 4),
        'min': round(min(vals), 4),
        'max': round(max(vals), 4),
        'stdev': round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
    }

def make_prefill_prompt(target_tokens, rep):
    # Unique cache-busting prefix per (target, rep) so Ollama's persistent
    # prompt-prefix cache cannot reuse tokens from prior prefill requests.
    # The identical full prompt text (prefix + explicit Llama system/user
    # template + repeated sentence) is sent to both engines; ENR gets it via
    # /api/v1/inference with BOS, Ollama via raw /api/generate (which adds BOS).
    nonce = hashlib.sha256(f'prefix-{target_tokens}-{rep}'.encode()).hexdigest()[:8]
    content_target = max(16, target_tokens - 36)
    n = max(1, int(round(content_target * 5.1 / len(BASE_SENT))))
    user_text = BASE_SENT * n
    prompt_text = nonce + ': ' + raw_llama_prompt(user_text)
    return prompt_text, user_text, nonce

def main():
    started_at = now_iso()
    print('BENCH_START', started_at, flush=True)
    # Stop any stale EnrBenchServer on our isolated config only, not existing 28780.
    subprocess.run("pgrep -f 'EnrBenchServer /tmp/opencode/llama_adapter_2026-12-19_v2/enr/enr.yaml' | xargs -r kill 2>/dev/null || true",
                   shell=True)
    time.sleep(0.5)
    if get_json(OLLAMA_PORT, '/api/ps', timeout=5).get('status') is not None:
        pre_ollama_unload = cleanup_ollama()
    else:
        pre_ollama_unload = None
    time.sleep(0.5)
    gpu_baseline = gpu_mem()
    gpu_apps_baseline = gpu_apps()

    # Start isolated ENR server from already-built classes and existing isolated config.
    server_log = LOGS / 'enr_benchmark_server.log'
    env = os.environ.copy()
    env['JAVA_HOME'] = '/usr/lib/jvm/java-25-openjdk-amd64'
    env['PATH'] = env['JAVA_HOME'] + '/bin:' + env.get('PATH', '')
    logf = open(server_log, 'w', encoding='utf-8')
    t_start = time.perf_counter()
    proc = subprocess.Popen([ENR_JAVA, '--enable-native-access=ALL-UNNAMED', '-Xmx4g', '-cp', ENR_CP,
                             'EnrBenchServer', ENR_CONFIG],
                            stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    server_ready = False
    status_start = None
    deadline = time.time() + 60
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError('ENR server exited early rc=' + str(proc.returncode))
        st = get_json(ENR_PORT, '/api/v1/status', timeout=3)
        if st.get('status') == 200:
            status_start = st.get('json'); server_ready = True; break
        time.sleep(0.1)
    if not server_ready:
        raise RuntimeError('ENR server not ready')
    server_start_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    print('ENR server ready', server_start_ms, 'ms', status_start, flush=True)

    # Environment / runtime identity.
    env_data = {
        'captured_at': now_iso(),
        'repo': str(REPO),
        'git_head': subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(),
        'git_dirty': bool(subprocess.check_output(['git', '-C', str(REPO), 'status', '--porcelain'], text=True).strip()),
        'git_dirty_file_count': len([l for l in subprocess.check_output(['git', '-C', str(REPO), 'status', '--porcelain'], text=True).splitlines() if l.strip()]),
        'enr_endpoint': f'127.0.0.1:{ENR_PORT}',
        'enr_config': ENR_CONFIG,
        'enr_config_sha256': sha256_file(ENR_CONFIG),
        'enr_status_start': status_start,
        'enr_server_start_ms': server_start_ms,
        'enr_server_pid': proc.pid,
        'enr_server_log': str(server_log),
        'enr_java': ENR_JAVA,
        'enr_class_mtimes': {
            'CudaBackend.class': datetime.fromtimestamp((REPO / 'enr-compute-cuda/target/classes/ai/enr/compute/cuda/CudaBackend.class').stat().st_mtime).astimezone().isoformat(),
            'GpuTransformer.class': datetime.fromtimestamp((REPO / 'enr-runtime/target/classes/ai/enr/runtime/GpuTransformer.class').stat().st_mtime).astimezone().isoformat(),
            'Llama3Adapter.class': datetime.fromtimestamp((REPO / 'enr-inference/target/classes/ai/enr/inference/arch/Llama3Adapter.class').stat().st_mtime).astimezone().isoformat(),
        },
        'ollama_endpoint': f'127.0.0.1:{OLLAMA_PORT}',
        'ollama_version': get_json(OLLAMA_PORT, '/api/version', timeout=10).get('json'),
        'ollama_ps_initial': get_json(OLLAMA_PORT, '/api/ps', timeout=10).get('json'),
        'ollama_tags_llama32': None,
        'gpu_baseline_before_load': gpu_baseline,
        'gpu_compute_apps_baseline': gpu_apps_baseline,
        'existing_enr_28780_untouched': get_json(28780, '/api/v1/status', timeout=5).get('json'),
        'java_version': next((l.strip() for l in subprocess.run([ENR_JAVA, '-version'], capture_output=True, text=True).stderr.splitlines() if l.strip() and not l.startswith('Picked up')), None),
        'cuda_driver_library': subprocess.run("ldconfig -p 2>/dev/null | grep -m2 libcuda || true", shell=True, capture_output=True, text=True).stdout.strip(),
    }
    tags = get_json(OLLAMA_PORT, '/api/tags', timeout=10).get('json') or {}
    for m in tags.get('models', []):
        if m.get('name') == OLLAMA_MODEL or m.get('model') == OLLAMA_MODEL:
            env_data['ollama_tags_llama32'] = m
            break
    show = post_json(OLLAMA_PORT, '/api/show', {'model': OLLAMA_MODEL}, timeout=30)
    show_json = show.get('json') or {}
    env_data['ollama_show'] = {
        'http_status': show.get('status'),
        'details': show_json.get('details'),
        'capabilities': show_json.get('capabilities'),
        'parameters': show_json.get('parameters'),
        'model_info_selected': {k: v for k, v in (show_json.get('model_info') or {}).items()
                                if k in ('general.architecture', 'general.parameter_count',
                                         'llama.context_length', 'llama.embedding_length',
                                         'llama.block_count', 'llama.attention.head_count',
                                         'llama.attention.head_count_kv', 'llama.feed_forward_length',
                                         'llama.vocab_size', 'general.file_type')},
        'template_has_cutting_knowledge_date': 'Cutting Knowledge Date' in (show_json.get('template') or ''),
        'template_contains_today_date': 'Today Date' in (show_json.get('template') or '{}'),
    }
    env_data['ollama_modelfile_from'] = None
    try:
        mf = subprocess.check_output(['ollama', 'show', OLLAMA_MODEL, '--modelfile'], text=True, timeout=30)
        m = re.search(r'^FROM\s+(\S+)', mf, re.M)
        if m: env_data['ollama_modelfile_from'] = m.group(1)
    except Exception as e:
        env_data['ollama_modelfile_error'] = repr(e)
    # Adapter probe file from runtime registry probe.
    probe_txt = (RAW / 'adapter_probe.txt').read_text() if (RAW / 'adapter_probe.txt').exists() else ''
    env_data['adapter_probe_raw'] = probe_txt.strip()

    # Model artifact identity / equivalence.
    enr_sha = sha256_file(ENR_MODEL_PATH)
    enr_size = os.path.getsize(ENR_MODEL_PATH)
    ollama_blob = env_data.get('ollama_modelfile_from')
    ollama_sha = None; ollama_size = None
    if ollama_blob and os.path.isfile(ollama_blob):
        ollama_sha = sha256_file(ollama_blob)
        ollama_size = os.path.getsize(ollama_blob)
    model_data = {
        'enr_model_path': ENR_MODEL_PATH,
        'enr_model_sha256': enr_sha,
        'enr_model_size_bytes': enr_size,
        'ollama_model': OLLAMA_MODEL,
        'ollama_manifest_blob_path': ollama_blob,
        'ollama_blob_sha256': ollama_sha,
        'ollama_blob_size_bytes': ollama_size,
        'exact_same_artifact_bytes': (enr_sha is not None and enr_sha == ollama_sha and enr_size == ollama_size),
        'ollama_tag_details': (env_data.get('ollama_tags_llama32') or {}).get('details'),
        'ollama_tag_digest': (env_data.get('ollama_tags_llama32') or {}).get('digest'),
        'enr_model_name_quant_in_name': os.path.basename(ENR_MODEL_PATH),
    }
    print('Environment/model check done', flush=True)

    lifecycle = {'baseline': {'gpu': gpu_mem(), 'apps': gpu_apps()}, 'enr': {}, 'ollama': {}}
    # Test C lifecycle — clean state, engines isolated for memory readings.
    gpu_before_enr = gpu_mem()
    lr1 = post_json(ENR_PORT, '/api/v1/models/load', {'path': ENR_MODEL_PATH, 'backend': 'cuda'}, timeout=300)
    time.sleep(0.5)
    gpu_after_enr_load = gpu_mem()
    enr_load_model = ((lr1.get('json') or {}).get('model') or {})
    enr_infer1 = enr_chat(chat_messages(LIFECYCLE_USER), 8)
    gpu_after_enr_infer = gpu_mem()
    tu0 = time.perf_counter()
    ur1 = post_json(ENR_PORT, '/api/v1/models/unload', {'id': ENR_MODEL_ID}, timeout=120)
    enr_unload_ms = (time.perf_counter() - tu0) * 1000.0
    time.sleep(0.5)
    gpu_after_enr_unload = gpu_mem()
    lr2 = post_json(ENR_PORT, '/api/v1/models/load', {'path': ENR_MODEL_PATH, 'backend': 'cuda'}, timeout=300)
    time.sleep(0.5)
    gpu_after_enr_reload = gpu_mem()
    enr_infer2 = enr_chat(chat_messages(LIFECYCLE_USER), 8)
    gpu_after_enr_reload_infer = gpu_mem()
    lifecycle['enr'] = {
        'gpu_before_load': gpu_before_enr,
        'load': {'status': lr1.get('status'), 'wall_ms': lr1.get('wall_ms'), 'error': lr1.get('error'),
                 'model': enr_load_model},
        'gpu_after_load': gpu_after_enr_load,
        'inference_1': enr_infer1,
        'gpu_after_inference_1': gpu_after_enr_infer,
        'unload': {'status': ur1.get('status'), 'wall_ms': round(enr_unload_ms, 3), 'error': ur1.get('error'),
                   'api_wall_ms': ur1.get('wall_ms')},
        'gpu_after_unload': gpu_after_enr_unload,
        'reload': {'status': lr2.get('status'), 'wall_ms': lr2.get('wall_ms'), 'error': lr2.get('error')},
        'gpu_after_reload': gpu_after_enr_reload,
        'inference_2': enr_infer2,
        'gpu_after_inference_2': gpu_after_enr_reload_infer,
    }
    # Unload ENR to isolate Ollama lifecycle GPU baseline.
    enr_pre_ollama_unload = cleanup_enr()
    lifecycle['enr']['cleanup_before_ollama'] = enr_pre_ollama_unload
    gpu_before_ollama = gpu_mem()
    # Ollama first request loads the model implicitly.
    ollama_load_infer = ollama_chat(chat_messages(LIFECYCLE_USER), 8)
    time.sleep(0.5)
    gpu_after_ollama_load = gpu_mem()
    ollama_ps_loaded = get_json(OLLAMA_PORT, '/api/ps', timeout=10).get('json')
    ollama_infer1 = ollama_chat(chat_messages(LIFECYCLE_USER), 8)
    gpu_after_ollama_infer = gpu_mem()
    ollama_unload = cleanup_ollama()
    gpu_after_ollama_unload = gpu_mem()
    ollama_ps_unloaded = get_json(OLLAMA_PORT, '/api/ps', timeout=10).get('json')
    ollama_reload_infer = ollama_chat(chat_messages(LIFECYCLE_USER), 8)
    time.sleep(0.5)
    gpu_after_ollama_reload = gpu_mem()
    ollama_infer2 = ollama_chat(chat_messages(LIFECYCLE_USER), 8)
    gpu_after_ollama_reload_infer = gpu_mem()
    lifecycle['ollama'] = {
        'gpu_before_load': gpu_before_ollama,
        'load_via_first_inference': ollama_load_infer,
        'gpu_after_load': gpu_after_ollama_load,
        'ps_after_load': ollama_ps_loaded,
        'inference_1_after_load': ollama_infer1,
        'gpu_after_inference_1': gpu_after_ollama_infer,
        'unload': ollama_unload,
        'gpu_after_unload': gpu_after_ollama_unload,
        'ps_after_unload': ollama_ps_unloaded,
        'reload_via_first_inference': ollama_reload_infer,
        'gpu_after_reload': gpu_after_ollama_reload,
        'inference_2_after_reload': ollama_infer2,
        'gpu_after_inference_2': gpu_after_ollama_reload_infer,
    }
    # Load ENR for primary measurements; Ollama remains loaded.
    lr_primary = post_json(ENR_PORT, '/api/v1/models/load', {'path': ENR_MODEL_PATH, 'backend': 'cuda'}, timeout=300)
    time.sleep(0.5)
    gpu_combined_loaded = gpu_mem()
    apps_combined_loaded = gpu_apps()
    primary_loaded = {
        'enr_setup_load_status': lr_primary.get('status'),
        'enr_setup_load_wall_ms': lr_primary.get('wall_ms'),
        'enr_setup_load_error': lr_primary.get('error'),
        'gpu_combined_loaded': gpu_combined_loaded,
        'apps_combined_loaded': apps_combined_loaded,
        'ollama_ps': get_json(OLLAMA_PORT, '/api/ps', timeout=10).get('json'),
        'enr_models': get_json(ENR_PORT, '/api/v1/models', timeout=10).get('json'),
    }
    print('Lifecycle done; primary loaded', gpu_combined_loaded, flush=True)

    # One warm-up request per engine, excluded from measured results.
    warmup = {}
    warmup['enr'] = enr_chat(chat_messages(WARMUP_USER), 8)
    warmup['ollama'] = ollama_chat(chat_messages(WARMUP_USER), 8)
    print('Warm-up done', flush=True)

    # Test A — decode throughput: fixed input prompt, 5 repetitions, alternating order.
    decode_results = []
    for target in DECODE_TARGETS:
        for rep in range(REPS):
            order = ['enr', 'ollama'] if rep % 2 == 0 else ['ollama', 'enr']
            for engine in order:
                msgs = chat_messages(DECODE_USER)
                rec = enr_chat(msgs, target) if engine == 'enr' else ollama_chat(msgs, target)
                rec = decode_metrics_common(rec, target)
                rec.update({'phase': 'decode', 'target_generated_tokens': target, 'rep': rep,
                            'order_this_pair': order, 'execution_position': order.index(engine),
                            'prompt_user_sha256': sha256_text(DECODE_USER), 'prompt_user_chars': len(DECODE_USER),
                            'system_prompt_sha256': sha256_text(SYSTEM_PROMPT)})
                decode_results.append(rec)
                print(f"decode {engine} req={target} rep={rep} status={rec.get('http_status')} wall={rec.get('wall_ms')} "
                      f"actual={rec.get('actual_generated_tokens')} dur_ms={rec.get('decode_duration_ms')} "
                      f"tps={rec.get('decode_tps')} early={rec.get('early_stop_or_incomplete')} err={rec.get('error')}", flush=True)
    # Save incremental raw after decode.
    (RAW / 'decode_raw_records.json').write_text(json.dumps(decode_results, indent=2))
    print('Decode done', flush=True)

    # Test B — prefill throughput: same prompt text per (target, rep) for both engines, alternating order.
    prefill_results = []
    prefill_prompt_info = {}
    for target in PREFILL_TARGETS:
        prefill_prompt_info[str(target)] = []
        for rep in range(REPS):
            prompt_text, user_text, nonce = make_prefill_prompt(target, rep)
            pinfo = {'rep': rep, 'cache_bust_prefix': nonce,
                     'prompt_chars': len(prompt_text), 'prompt_sha256': sha256_text(prompt_text),
                     'user_text_chars': len(user_text), 'user_text_sha256': sha256_text(user_text),
                     'prompt_text': prompt_text}
            prefill_prompt_info[str(target)].append(pinfo)
            order = ['enr', 'ollama'] if rep % 2 == 0 else ['ollama', 'enr']
            for engine in order:
                rec = enr_raw_chat_template(prompt_text, 1) if engine == 'enr' else ollama_raw_chat_template(prompt_text, 1)
                rec = prefill_metrics_common(rec, target)
                rec.update({'phase': 'prefill', 'target_input_tokens': target, 'rep': rep,
                            'order_this_pair': order, 'execution_position': order.index(engine),
                            'cache_bust_prefix': nonce, 'prompt_chars': len(prompt_text),
                            'prompt_sha256': pinfo['prompt_sha256'],
                            'prompt_user_chars': len(user_text), 'prompt_user_sha256': pinfo['user_text_sha256'],
                            'system_prompt_sha256': sha256_text(SYSTEM_PROMPT),
                            'generation_max_tokens': 1})
                prefill_results.append(rec)
                print(f"prefill {engine} target={target} rep={rep} status={rec.get('http_status')} "
                      f"prompt_tokens={rec.get('actual_prompt_tokens')} dur_ms={rec.get('prompt_processing_duration_ms')} "
                      f"tps={rec.get('prompt_processing_tps')} ttft={rec.get('ttft_ms')} err={rec.get('error')}", flush=True)
    (RAW / 'prefill_raw_records.json').write_text(json.dumps(prefill_results, indent=2))
    print('Prefill done', flush=True)

    # Cleanup and final state.
    enr_cleanup = cleanup_enr()
    ollama_cleanup = cleanup_ollama()
    time.sleep(0.5)
    gpu_final = gpu_mem()
    apps_final = gpu_apps()
    # Stop our isolated ENR benchmark server only.
    stop_info = {'pid': proc.pid}
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        try: proc.terminate()
        except Exception: pass
    try:
        proc.wait(timeout=10)
    except Exception:
        try: os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception: pass
        try: proc.wait(timeout=5)
        except Exception: pass
    logf.close()
    time.sleep(0.5)
    gpu_after_server_stop = gpu_mem()
    status_end_ollama = get_json(OLLAMA_PORT, '/api/version', timeout=5).get('json')
    existing_28780_end = get_json(28780, '/api/v1/status', timeout=5).get('json')

    # Statistics.
    decode_summary = {}
    for target in DECODE_TARGETS:
        decode_summary[str(target)] = {}
        for engine in ['enr', 'ollama']:
            rows = [r for r in decode_results if r['target_generated_tokens'] == target and r['engine'] == engine]
            complete = [r for r in rows if r.get('completed_full_length')]
            incomplete = [r for r in rows if not r.get('completed_full_length')]
            decode_summary[str(target)][engine] = {
                'repetitions_total': len(rows),
                'complete_measurements': len(complete),
                'incomplete_measurements': len(incomplete),
                'actual_generated_tokens': sorted(set(r.get('actual_generated_tokens') for r in rows)),
                'decode_tps_stats_complete': stats([r.get('decode_tps') for r in complete]),
                'decode_tps_stats_all_measured': stats([r.get('decode_tps') for r in rows]),
                'decode_duration_ms_stats_complete': stats([r.get('decode_duration_ms') for r in complete]),
                'time_per_generated_token_ms_stats_complete': stats([r.get('time_per_generated_token_ms') for r in complete]),
                'decode_tps_gen_minus_1_stats_complete': stats([r.get('decode_tps_gen_minus_1') for r in complete]),
                'finish_reasons': sorted(set(str(r.get('finish_reason')) for r in rows)),
            }
        e_med = decode_summary[str(target)]['enr']['decode_tps_stats_complete']['median']
        o_med = decode_summary[str(target)]['ollama']['decode_tps_stats_complete']['median']
        decode_summary[str(target)]['enr_over_ollama_median_ratio'] = round(e_med / o_med, 4) if (e_med and o_med) else None
    prefill_summary = {}
    for target in PREFILL_TARGETS:
        prefill_summary[str(target)] = {}
        for engine in ['enr', 'ollama']:
            rows = [r for r in prefill_results if r['target_input_tokens'] == target and r['engine'] == engine]
            ok = [r for r in rows if r.get('http_status') == 200 and not r.get('error')]
            prefill_summary[str(target)][engine] = {
                'repetitions_total': len(rows),
                'successful_measurements': len(ok),
                'actual_prompt_tokens': sorted(set(r.get('actual_prompt_tokens') for r in rows)),
                'prompt_tokens_median': statistics.median([r.get('actual_prompt_tokens') for r in ok if r.get('actual_prompt_tokens') is not None]) if ok else None,
                'prompt_processing_ms_stats': stats([r.get('prompt_processing_duration_ms') for r in ok]),
                'prompt_processing_tps_stats': stats([r.get('prompt_processing_tps') for r in ok]),
                'ttft_ms_values': [r.get('ttft_ms') for r in ok],
                'errors': [r.get('error') for r in rows if r.get('error')],
            }
        e_med = prefill_summary[str(target)]['enr']['prompt_processing_tps_stats']['median']
        o_med = prefill_summary[str(target)]['ollama']['prompt_processing_tps_stats']['median']
        prefill_summary[str(target)]['enr_over_ollama_median_ratio'] = round(e_med / o_med, 4) if (e_med and o_med) else None

    result = {
        'meta': {
            'started_at': started_at,
            'finished_at': now_iso(),
            'purpose': 'After upstream-derived decode optimization (GPU greedy argmax fast path + split-KV/heuristic + hardware fp16 attention loads): ENR native Llama3Adapter vs Ollama llama3.2:3b (same methodology as preserved baseline)',
            'measurement_only': True,
            'source_modified': True,
            'engine_rebuilt': True,
            'optimization': 'Preserved MMVQ/CUDA graphs plus llama.cpp CUDA argmax greedy fast path (4-byte token D2H), occupancy/wave split-KV heuristic, and hardware fp16->fp32 decode attention loads; baseline preserved at /tmp/opencode/enr_decode_opt_2026-12-19/raw/benchmark_baseline_raw.json and /tmp/opencode/enr_upstream_analysis_2026-12-19/raw/baseline_forward_breakdown.json',
            'services_restarted_or_reconfigured': False,
            'model_modified': False,
            'git_mutations': False,
            'raw_evidence_dir': str(BASE),
        },
        'environment': env_data,
        'model_equivalence': model_data,
        'configuration': {
            'system_prompt': SYSTEM_PROMPT,
            'system_prompt_sha256': sha256_text(SYSTEM_PROMPT),
            'decode_user_prompt': DECODE_USER,
            'decode_user_prompt_sha256': sha256_text(DECODE_USER),
            'decode_user_prompt_chars': len(DECODE_USER),
            'decode_targets': DECODE_TARGETS,
            'prefill_targets': PREFILL_TARGETS,
            'prefill_user_prompt_generation': {
                'base_sentence': BASE_SENT,
                'base_sentence_chars': len(BASE_SENT),
                'formula': 'nonce + ": " + raw_llama_prompt(base_sentence repeated round((target-36)*5.1/len(base_sentence)) times); nonce = sha256(f"prefix-{target}-{rep}")[:8]',
                'raw_template': '<|start_header_id|>system<|end_header_id|>\\n\\n{SYSTEM_PROMPT}<|eot_id|><|start_header_id|>user<|end_header_id|>\\n\\n{user_text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\\n\\n',
                'prompts': prefill_prompt_info,
            },
            'common_generation_parameters': COMMON_REQ,
            'reps': REPS,
            'alternating_order': 'Even rep: ENR then Ollama; odd rep: Ollama then ENR, per target',
            'warmup': {'requests_per_engine': 1, 'user_prompt': WARMUP_USER, 'max_tokens': 8, 'excluded_from_results': True},
            'enr_decode_endpoint': '/api/v1/chat',
            'ollama_decode_endpoint': '/api/chat',
            'enr_prefill_endpoint': '/api/v1/inference',
            'ollama_prefill_endpoint': '/api/generate (raw=true)',
            'prefill_prompt_note': 'Test B uses both endpoints as raw completion with identical explicit Llama-3.2 system/user prompt text and a unique per-(target,rep) cache-busting prefix; ENR request prepends BOS and Ollama raw adds BOS. This avoids Ollama chat template/date differences and Ollama persistent prompt-prefix cache reuse (observed in prefill test development).',
            'decode_prompt_note': 'Test A uses chat endpoints with identical system and user message text; no current date injection (ENR llama3_chat_date off; Ollama template contains only static Cutting Knowledge Date Dec 2023).',
            'ollama_num_ctx': OLLAMA_NUM_CTX,
            'ollama_keep_alive': '60m',
            'enr_config_note': 'Existing isolated benchmark config used unchanged: ENR_NATIVE, preferred_backend cuda, allow_cuda_fallback false, allow_provider_fallback false, llama3_chat_date off.',
            'decode_throughput_formula': 'actual_generated_tokens / (engine-reported generation duration ms / 1000); ENR uses decode_ms, Ollama uses eval_duration ns / 1e6',
            'prefill_throughput_formula': 'actual_prompt_tokens / (engine-reported prompt processing duration ms / 1000); ENR uses prefill_ms, Ollama uses prompt_eval_duration ns / 1e6',
            'statistics': 'median, mean, min, max, sample standard deviation (n-1); primary stats over complete full-length decode measurements/valid prefill runs',
        },
        'adapter_identity': {
            'probe_raw': probe_txt.strip(),
            'registry_selected_adapter': 'ai.enr.inference.arch.Llama3Adapter',
            'adapter_id': 'llama3',
            'executor_kind': 'STANDARD',
            'dense_layout_equals_llama': True,
            'runtime_model_architecture_llama': (enr_load_model.get('architecture') == 'llama'),
            'runtime_backend': enr_load_model.get('backend'),
            'runtime_native_executable': ((enr_infer1.get('routing') or {}).get('native_executable')),
            'runtime_fallback': enr_infer1.get('fallback'),
            'runtime_selected_provider': enr_infer1.get('selected_provider'),
        },
        'lifecycle': lifecycle,
        'primary_loaded_state': primary_loaded,
        'warmup': warmup,
        'decode': {'results': decode_results, 'summary': decode_summary},
        'prefill': {'results': prefill_results, 'summary': prefill_summary},
        'cleanup': {
            'enr_cleanup': enr_cleanup,
            'ollama_cleanup': ollama_cleanup,
            'gpu_final_after_unload': gpu_final,
            'apps_final_after_unload': apps_final,
            'enr_server_stop': stop_info,
            'gpu_after_benchmark_server_stop': gpu_after_server_stop,
            'ollama_service_version_after': status_end_ollama,
            'existing_enr_28780_status_after': existing_28780_end,
        },
        'raw_records': RAW_RECORDS,
    }
    out = RAW / 'benchmark_raw.json'
    out.write_text(json.dumps(result, indent=2))
    print('BENCH_DONE', out, 'size', out.stat().st_size, flush=True)

if __name__ == '__main__':
    main()
