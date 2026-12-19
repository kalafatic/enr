#!/usr/bin/env bash
NEW=/tmp/opencode/llama_adapter_2026-12-19_v2
export JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64
export PATH="$JAVA_HOME/bin:$PATH"
run() {
  name="$1"; shift
  echo "=== START $name $(date -Is) ==="
  "$@" > "$NEW/logs/${name}.log" 2>&1
  rc=$?
  echo "=== END $name rc=$rc $(date -Is) ==="
  if [ $rc -ne 0 ]; then tail -60 "$NEW/logs/${name}.log"; fi
}
run tokenize_compare python3 "$NEW/scripts/tokenize_compare.py"
python3 - <<'PY' > "$NEW/logs/start_enr_server.log" 2>&1
import sys
sys.path.insert(0,'/tmp/opencode/llama_adapter_2026-12-19_v2/scripts')
import bench_lib as B
print(B.start_enr_server('enr_server_final.log'))
PY
rc=$?; echo "=== START_ENR rc=$rc $(date -Is) ===" $([ $rc -ne 0 ] && cat "$NEW/logs/start_enr_server.log")
run prefill_decode python3 "$NEW/scripts/bench_prefill_decode.py"
run concurrency python3 "$NEW/scripts/bench_concurrency.py"
run correctness python3 "$NEW/scripts/bench_correctness.py"
run chat_quality python3 "$NEW/scripts/bench_chat_quality.py"
run logits_compare python3 "$NEW/scripts/logits_compare.py"
run lifecycle_memory python3 "$NEW/scripts/bench_lifecycle_memory.py"
run sustained_5min python3 "$NEW/scripts/bench_sustained.py" 300
echo "ALL_VERIFY_DONE $(date -Is)"
