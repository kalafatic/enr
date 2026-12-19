import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
import bench_common as bc

PROMPTS = json.loads(Path("/tmp/opencode/enrbench/prompts.json").read_text())
QUALITY = PROMPTS["quality_prompts"]
JAVAC = "/usr/lib/jvm/java-25-openjdk-amd64/bin/javac"
JAVA = "/usr/lib/jvm/java-25-openjdk-amd64/bin/java"
WORK = Path("/tmp/opencode/enrbench/javac_verify")

def extract_java(text):
    raw = text or ""
    has_fences = "```" in raw
    code = raw
    m = re.search(r"```(?:java)?\s*(.*?)```", raw, re.S)
    if m:
        code = m.group(1)
    code = code.strip()
    wrapped = False
    if "class Solution" not in code:
        # Try wrapping for functional check while recording format failure
        body = code
        # strip any stray leading "public static int" etc is already in body; wrap class
        code = "public class Solution {\n" + body + "\n}\n"
        wrapped = True
    return code, has_fences, wrapped

def compile_and_run(code, runner_code, tag):
    d = WORK / tag
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    try:
        (d / "Solution.java").write_text(code, encoding="utf-8")
        (d / "Runner.java").write_text(runner_code, encoding="utf-8")
        cp = subprocess.run([JAVAC, "Solution.java", "Runner.java"], cwd=d, capture_output=True, text=True, timeout=30)
        if cp.returncode != 0:
            return {"compile_ok": False, "compile_error": (cp.stderr or cp.stdout)[:1500], "run_ok": False}
        rp = subprocess.run([JAVA, "-cp", str(d), "Runner"], cwd=d, capture_output=True, text=True, timeout=30)
        return {"compile_ok": True, "compile_error": None, "run_ok": rp.returncode == 0,
                "run_stdout": (rp.stdout or "")[:500], "run_stderr": (rp.stderr or "")[:1000]}
    except Exception as e:
        return {"compile_ok": False, "compile_error": repr(e), "run_ok": False}

JAVA_RUNNER = """public class Runner {
  public static void main(String[] args) {
    int[][] tests = {{1,2,3,4}, {-2,-4,5}, {0}, {}};
    int[] exp = {6, -6, 0, 0};
    for (int i=0;i<tests.length;i++) {
      int got = Solution.sumEven(tests[i]);
      if (got != exp[i]) { System.out.println("FAIL case "+i+" got="+got+" exp="+exp[i]); System.exit(1); }
    }
    System.out.println("PASS");
  }
}"""

DEBUG_RUNNER = """public class Runner {
  public static void main(String[] args) {
    int[][] tests = {{-5,-2,-9}, {3}, {1,5,2}, {Integer.MIN_VALUE,0}, {0}};
    int[] exp = {-2, 3, 5, 0, 0};
    for (int i=0;i<tests.length;i++) {
      int got = Solution.max(tests[i]);
      if (got != exp[i]) { System.out.println("FAIL case "+i+" got="+got+" exp="+exp[i]); System.exit(1); }
    }
    System.out.println("PASS");
  }
}"""

def eval_quality(category, text, tag):
    t = text or ""
    low = t.lower()
    out = {"category": category, "text_len": len(t)}
    if category == "general":
        out["pass"] = "paris" in low
        out["detail"] = "contains Paris (case-insensitive)"
    elif category == "logic":
        out["pass"] = ("yes" in low) and ("lazzi" in low)
        out["detail"] = "contains yes and Lazzi"
    elif category == "math":
        out["pass"] = "270" in t
        out["detail"] = "contains 270"
    elif category == "json":
        raw = t.strip()
        fences = "```" in raw
        if fences:
            m = re.search(r"```(?:json)?\s*(.*?)```", raw, re.S)
            if m: raw = m.group(1).strip()
        try:
            obj = json.loads(raw)
            keys_ok = set(obj.keys()) == {"name", "age", "skills"}
            vals_ok = (obj.get("name") == "Ada Lovelace" and obj.get("age") == 36 and
                       isinstance(obj.get("skills"), list) and obj.get("skills") == ["Java", "CUDA"])
            out["json_parse_ok"] = True
            out["json_keys_ok"] = keys_ok
            out["json_values_ok"] = vals_ok
            out["json_obj"] = obj
            out["pass"] = keys_ok and vals_ok and not fences
            out["detail"] = "valid JSON, exact keys/values, no fences"
        except Exception as e:
            out["json_parse_ok"] = False; out["pass"] = False; out["detail"] = repr(e)
            out["json_error"] = repr(e)
        out["raw_has_fences"] = fences
    elif category == "instructions":
        lines = [l for l in t.splitlines() if l.strip() != ""]
        exactly3 = len(lines) == 3
        bullets = len(lines) == 3 and all(l.startswith("- ") for l in lines)
        no_blank = all(l.strip() != "" for l in t.splitlines()) if t.splitlines() else False
        out["lines"] = lines
        out["pass"] = exactly3 and bullets and no_blank
        out["detail"] = "exactly 3 non-empty lines each starting '- ', no blank lines"
    elif category == "long_context":
        out["pass"] = "ORION-7421" in t
        out["detail"] = "contains ORION-7421"
    elif category in ("java", "debug"):
        code, fences, wrapped = extract_java(t)
        out["raw_has_fences"] = fences
        out["wrapped_by_evaluator"] = wrapped
        out["format_pass"] = (not fences) and (not wrapped)
        runner = JAVA_RUNNER if category == "java" else DEBUG_RUNNER
        cr = compile_and_run(code, runner, tag)
        out.update(cr)
        out["pass"] = bool(cr.get("compile_ok") and cr.get("run_ok") and out["format_pass"])
        out["detail"] = "raw Java class compiled and passed runtime tests without markdown fences"
    else:
        out["pass"] = None
    return out

def call_engine(engine, prompt, max_tokens=512, num_ctx=8192, timeout=900, retries=1):
    attempts = []
    for attempt in range(retries + 1):
        if engine == "enr":
            r = bc.enr_chat_block(prompt, max_tokens, timeout=timeout, num_ctx=num_ctx)
            j = r.get("json") or {}
            text = j.get("content", "") or ""
            status = r.get("status")
            rec = {
                "engine": "enr", "endpoint": "/api/v1/chat", "status": status,
                "wall_ms": round(r.get("wall_ms", 0), 3),
                "prompt_tokens": j.get("prompt_tokens"),
                "completion_tokens": j.get("completion_tokens"),
                "finish_reason": j.get("finish_reason"),
                "tokenization_ms": j.get("tokenization_ms"),
                "prefill_ms": j.get("prefill_ms"),
                "decode_ms": j.get("decode_ms"),
                "ttft_ms": j.get("ttft_ms"),
                "text": text, "text_sha256": bc.sha256_text(text),
                "error": j.get("error") or r.get("error"),
                "http_error": r.get("error"),
                "backend": j.get("backend"), "selected_provider": j.get("selected_provider"),
                "fallback": j.get("fallback"),
            }
        else:
            r = bc.ollama_chat_block(prompt, max_tokens, timeout=timeout, num_ctx=num_ctx)
            j = r.get("json") or {}
            text = ((j.get("message") or {}).get("content", "") or "")
            status = r.get("status")
            rec = {
                "engine": "ollama", "endpoint": "/api/chat", "status": status,
                "wall_ms": round(r.get("wall_ms", 0), 3),
                "prompt_tokens": j.get("prompt_eval_count"),
                "completion_tokens": j.get("eval_count"),
                "prompt_eval_cached_count": j.get("prompt_eval_cached_count"),
                "finish_reason": j.get("done_reason"),
                "load_duration_ns": j.get("load_duration"),
                "prompt_eval_ms": round((j.get("prompt_eval_duration") or 0)/1e6, 4),
                "eval_ms": round((j.get("eval_duration") or 0)/1e6, 4),
                "text": text, "text_sha256": bc.sha256_text(text),
                "error": j.get("error") or r.get("error"),
                "http_error": r.get("error"),
            }
        ok = status == 200 and not rec.get("error") and rec.get("completion_tokens") is not None
        rec["attempt"] = attempt
        rec["ok"] = ok
        attempts.append({k: rec.get(k) for k in ("attempt","status","wall_ms","completion_tokens",
                                                  "text_sha256","error","http_error","ok")})
        if ok:
            rec["attempts"] = attempts
            rec["retries_used"] = attempt
            return rec
        time.sleep(0.5)
    attempts[-1]["attempts"] = attempts
    attempts[-1]["retries_used"] = retries
    return rec

def warm_engine(engine, tel):
    tel.set_phase("quality_setup", engine)
    if engine == "enr":
        bc.unload_ollama(); bc.unload_enr()
        lr = bc.load_enr()
        attempts = []
        for i in range(4):
            r = bc.enr_raw_block("QualityWarmup: hello", 1, timeout=300)
            j = r.get("json") or {}
            attempts.append({"attempt": i, "status": r.get("status"), "wall_ms": r.get("wall_ms"),
                             "error": j.get("error") or r.get("error"), "prefill_ms": j.get("prefill_ms")})
            if r.get("status") == 200 and j.get("generated_tokens", 0) >= 1:
                break
            time.sleep(0.5)
        return {"load": {"status": lr.get("status"), "wall_ms": lr.get("wall_ms"), "error": lr.get("error")},
                "warmup_attempts": attempts}
    else:
        bc.unload_enr(); bc.unload_ollama(); bc.unload_ollama()
        attempts = []
        for i in range(2):
            r = bc.ollama_raw_block("QualityWarmup: hello", 1, timeout=300, num_ctx=8192)
            j = r.get("json") or {}
            attempts.append({"attempt": i, "status": r.get("status"), "wall_ms": r.get("wall_ms"),
                             "load_ms": (j.get("load_duration") or 0)/1e6,
                             "error": j.get("error") or r.get("error"), "eval_count": j.get("eval_count")})
            if r.get("status") == 200 and j.get("eval_count", 0) >= 1:
                break
        return {"warmup_attempts": attempts}

def main():
    out_path = "/tmp/opencode/enrbench/results_quality.json"
    data = {"meta": {
        "description": "8-category quality evaluation; standard chat APIs; temperature 0, top_p 1.0, top_k 0, repeat_penalty 1.0, seed 42; two repetitions each",
        "started_at": bc.now_iso(),
        "quality_prompts": QUALITY,
        "template_difference_note": "ENR ChatTemplates.renderLlama3Template injects system header with Cutting Knowledge Date + Today Date (18 Dec 2026); Ollama Modelfile template injects only Cutting Knowledge Date (no Today Date). Prompt tokens differ accordingly on Mode 1 standard chat API."
    }, "engine_order": ["ollama", "enr"], "results": {}}
    tel = bc.Telemetry("/tmp/opencode/enrbench/telemetry_quality.csv", interval=1.0)
    tel.start()
    try:
        for engine in ["ollama", "enr"]:
            tel.set_phase("quality_eval", engine)
            setup = warm_engine(engine, tel)
            eng_res = {"setup": setup, "categories": {}}
            data["results"][engine] = eng_res
            bc.save_json(out_path, data)
            for category, prompt in QUALITY.items():
                max_tokens = 512
                num_ctx = 8192
                runs = []
                for rep in range(2):
                    rec = call_engine(engine, prompt, max_tokens=max_tokens, num_ctx=num_ctx, retries=1)
                    ev = eval_quality(category, rec.get("text", ""), f"{engine}_{category}_{rep}")
                    rec["evaluation"] = ev
                    runs.append(rec)
                    time.sleep(0.05)
                determ = (runs[0].get("text") == runs[1].get("text") and
                          runs[0].get("status") == 200 and runs[1].get("status") == 200)
                eng_res["categories"][category] = {
                    "prompt": prompt, "prompt_chars": len(prompt),
                    "runs": runs,
                    "reproducible_exact_text": determ,
                    "pass_count_reps": sum(1 for r in runs if r.get("evaluation", {}).get("pass")),
                    "pass_both_reps": all(r.get("evaluation", {}).get("pass") for r in runs),
                    "max_tokens": max_tokens, "num_ctx_requested": num_ctx,
                }
                bc.save_json(out_path, data)
            if engine == "enr":
                bc.unload_enr()
            else:
                bc.unload_ollama()
    finally:
        tel.stop(); data["meta"]["finished_at"] = bc.now_iso(); data["meta"]["gpu_at_end"] = bc.gpu_snapshot()
        bc.save_json(out_path, data)
    print("DONE quality", out_path)

if __name__ == "__main__":
    main()
