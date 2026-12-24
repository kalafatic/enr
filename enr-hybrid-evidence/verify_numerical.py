#!/usr/bin/env python3
"""Compare ENR final logits with an independent llama.cpp reference.

Pre-defined acceptance tolerances (fixed before evaluating):
  - identical input token ids
  - top-1 argmax exact match
  - top-5 token id set exact match
  - cosine similarity >= 0.999
  - relative L2 error <= 0.03
  - mean absolute error <= 0.10
"""
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(ROOT, "numerical_llama3_reference.bin")
REF_TOKENS = "128000,791,6864,315,9822,374"
TOL = {
    "top1_match": True,
    "top5_set_match": True,
    "cosine_min": 0.999,
    "relative_l2_max": 0.03,
    "mae_max": 0.10,
}
CASES = [
    ("enr_cpu", os.path.join(ROOT, "numerical_llama3_enr_cpu.bin"),
     os.path.join(ROOT, "numerical_llama3_enr_cpu_tokens.txt")),
    ("enr_hybrid", os.path.join(ROOT, "numerical_llama3_enr_hybrid.bin"),
     os.path.join(ROOT, "numerical_llama3_enr_hybrid_tokens.txt")),
]

def main():
    ref = np.fromfile(REF, dtype="<f4")
    report = {"reference": "llama.cpp llama-debug CPU", "artifact_sha256":
              "dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff",
              "prompt": "The capital of France is", "reference_tokens": REF_TOKENS,
              "tolerances": TOL, "cases": [], "overall_pass": True}
    ref_top1 = int(np.argmax(ref))
    ref_top5 = np.argsort(-ref)[:5]
    for name, path, tok_path in CASES:
        enr = np.fromfile(path, dtype="<f4")
        tokens = open(tok_path).read().strip()
        assert enr.shape == ref.shape, (enr.shape, ref.shape)
        diff = enr - ref
        max_abs = float(np.max(np.abs(diff)))
        mae = float(np.mean(np.abs(diff)))
        rel_l2 = float(np.linalg.norm(diff) / np.linalg.norm(ref))
        cosine = float(np.dot(enr, ref) / (np.linalg.norm(enr) * np.linalg.norm(ref)))
        top1 = int(np.argmax(enr))
        top5 = np.argsort(-enr)[:5]
        checks = {
            "tokens_match": tokens == REF_TOKENS,
            "top1_match": top1 == ref_top1 and TOL["top1_match"],
            "top5_set_match": set(top5.tolist()) == set(ref_top5.tolist()) and TOL["top5_set_match"],
            "cosine_pass": cosine >= TOL["cosine_min"],
            "relative_l2_pass": rel_l2 <= TOL["relative_l2_max"],
            "mae_pass": mae <= TOL["mae_max"],
        }
        passed = all(checks.values())
        report["overall_pass"] = report["overall_pass"] and passed
        report["cases"].append({
            "case": name,
            "shape": list(enr.shape),
            "tokens": tokens,
            "max_abs_error": max_abs,
            "mean_abs_error": mae,
            "relative_l2_error": rel_l2,
            "cosine_similarity": cosine,
            "reference_top1": ref_top1,
            "enr_top1": top1,
            "reference_top5": ref_top5.tolist(),
            "enr_top5": top5.tolist(),
            "checks": checks,
            "passed": passed,
        })
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "numerical_llama3_comparison.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return 0 if report["overall_pass"] else 1

if __name__ == "__main__":
    sys.exit(main())
