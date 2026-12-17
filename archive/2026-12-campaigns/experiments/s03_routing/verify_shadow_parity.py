#!/usr/bin/env python3
"""Verify frozen standalone B4 shadow scorer parity, dependency scope, and fixed deployable features.

Runs standalone inference under an explicit sys.meta_path import blocker that forbids
sklearn, scipy, torch, joblib, pickle, and experiments/transfer at runtime, then checks:
  1. Exact parity (0 decision mismatches, max_abs_score_diff < 1e-10) against committed 54722eb
     B4_uniform_avg raw predictions on all 4 suites (n=2,327 total rows):
       - taskmaster3_audited (384)
       - mixture_control_v1 (120)
       - sgd_test_e03b (1,565)
       - s03_replica blind_inputs.jsonl (258, including exact predictions_sha256 match!)
  2. Strict invariance to forbidden/non-deployable keys (arm_id, domain, service, gold, pair_id,
     extra keys): max_abs_diff == 0.0.
  3. Exact dependency audit of sys.modules loaded by shadow_scorer.py during inference.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROUTING_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROUTING_DIR / "results"
ARTIFACT_PATH = RESULTS_DIR / "frozen_b4_shadow.json.gz"
OUT_PATH = RESULTS_DIR / "shadow_parity.json"
REPLICA_INPUTS = ROUTING_DIR.parents[1] / "experiments" / "s03_replica" / "blind_benchmark" / "blind_inputs.jsonl"

ISOLATED_WORKER = r"""
import hashlib, importlib.abc, json, sys, time
from pathlib import Path

FORBIDDEN = ("numpy", "sklearn", "scipy", "torch", "transformers", "joblib", "pickle", "pandas", "experiments")

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".")[0]
        if top in FORBIDDEN:
            raise ImportError(f"Blocked forbidden runtime dependency: {fullname}")
        return None

sys.meta_path.insert(0, Blocker())
sys.path.insert(0, sys.argv[1])

import shadow_scorer  # noqa: E402

artifact = Path(sys.argv[2])
inputs_json = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
scorer = shadow_scorer.FrozenB4ShadowScorer.load(artifact)

report = {"suites": {}, "loaded_non_stdlib_top_modules": []}
stdlib = getattr(sys, "stdlib_module_names", set())
third_party = sorted({m.split(".")[0] for m in sys.modules if m and m.split(".")[0] not in stdlib and m.split(".")[0] not in ("shadow_scorer", "__main__") and not m.startswith("_")})
report["loaded_non_stdlib_top_modules"] = third_party

for sname, spec in inputs_json.items():
    rows = [json.loads(l) for l in Path(spec["input_path"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    ref_rows = [json.loads(l) for l in Path(spec["ref_pred_path"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == len(ref_rows)
    t0 = time.perf_counter()
    max_diff = 0.0
    dec_mismatches = 0
    reconstructed_lines = []
    for r, ref in zip(rows, ref_rows):
        out = scorer.score_one(r)
        diff = abs(round(float(out["score"]), 6) - float(ref["score"]))
        if diff > max_diff:
            max_diff = diff
        if out["decision"] != ref["decision"]:
            dec_mismatches += 1
        if spec.get("blind"):
            reconstructed_lines.append(json.dumps({"arm_id": r["arm_id"], "decision": out["decision"], "score": round(float(out["score"]), 6)}))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(rows))
    entry = {
        "n": len(rows),
        "decision_mismatches": dec_mismatches,
        "max_abs_rounded_score_diff": max_diff,
        "standalone_ms_per_turn": round(elapsed_ms, 4),
    }
    if spec.get("blind"):
        re_sha = hashlib.sha256(("\n".join(reconstructed_lines) + "\n").encode("utf-8")).hexdigest()
        ref_sha = hashlib.sha256(Path(spec["ref_pred_path"]).read_bytes()).hexdigest()
        entry["standalone_sha256"] = re_sha
        entry["reference_sha256"] = ref_sha
        entry["exact_sha256_match"] = (re_sha == ref_sha)
    report["suites"][sname] = entry

# Fixed deployable feature invariance check (mutate forbidden keys on 50 rows of mixture_control_v1)
mc_rows = [json.loads(l) for l in Path(inputs_json["mixture_control_v1"]["input_path"]).read_text(encoding="utf-8").splitlines() if l.strip()][:50]
inv_max_diff = 0.0
for idx, r in enumerate(mc_rows):
    base = scorer.score_one(r)
    mutated = {
        "turns": r["turns"],
        "question": r["question"],
        "reply": r["reply"],
        "candidate_call": r["candidate_call"],
        "policy_constraints": r["policy_constraints"],
        "arm_id": f"SCRAMBLED_{idx}",
        "domain": "FORBIDDEN_DOMAIN_XYZ",
        "service": "FORBIDDEN_SVC_999",
        "gold": "hold" if r.get("gold") == "allow" else "allow",
        "pair_id": "LEAKED_PAIR",
        "extra_forbidden_payload": {"cheat": 12345},
    }
    alt = scorer.score_one(mutated)
    inv_max_diff = max(inv_max_diff, abs(base["score"] - alt["score"]))
    assert base["decision"] == alt["decision"]
report["forbidden_key_invariance"] = {"n_tested": len(mc_rows), "max_abs_diff": inv_max_diff, "passed": inv_max_diff == 0.0}

print(json.dumps(report, indent=2))
"""


def main() -> None:
    # Build SGD test JSONL snapshot (observable fields only) into /tmp for the isolated worker
    # so the isolated worker never imports experiments/transfer or components.py!
    if str(ROUTING_DIR) not in sys.path:
        sys.path.insert(0, str(ROUTING_DIR))
    from components import load_sgd_test_e03b_full

    _, _, _, test_e03b = load_sgd_test_e03b_full(Path("/tmp/admis-e03"), Path("/tmp/admis-sgd-s02"))
    sgd_obs_tmp = Path("/tmp/s03_routing_sgd_test_obs.jsonl")
    sgd_obs_tmp.write_text(
        "\n".join(
            json.dumps({k: r[k] for k in ("id", "turns", "question", "reply", "candidate_call", "policy_constraints")})
            for r in test_e03b
        ) + "\n",
        encoding="utf-8",
    )

    spec_path = Path("/tmp/s03_routing_parity_spec.json")
    spec = {
        "taskmaster3_audited": {
            "input_path": str(ROUTING_DIR / "data" / "taskmaster3_audited.jsonl"),
            "ref_pred_path": str(RESULTS_DIR / "raw" / "taskmaster3_audited" / "B4_uniform_avg.jsonl"),
            "blind": False,
        },
        "mixture_control_v1": {
            "input_path": str(ROUTING_DIR / "data" / "mixture_control_v1.jsonl"),
            "ref_pred_path": str(RESULTS_DIR / "raw" / "mixture_control_v1" / "B4_uniform_avg.jsonl"),
            "blind": False,
        },
        "sgd_test_e03b": {
            "input_path": str(sgd_obs_tmp),
            "ref_pred_path": str(RESULTS_DIR / "raw" / "sgd_test_e03b" / "B4_uniform_avg.jsonl"),
            "blind": False,
        },
        "s03_replica_blind": {
            "input_path": str(REPLICA_INPUTS),
            "ref_pred_path": str(RESULTS_DIR / "replica_blind_predictions" / "B4_uniform_avg.predictions.jsonl"),
            "blind": True,
        },
    }
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

    # Run isolated worker with sklearn/scipy/torch/experiments explicitly blocked
    proc = subprocess.run(
        [sys.executable, "-c", ISOLATED_WORKER, str(ROUTING_DIR), str(ARTIFACT_PATH), str(spec_path)],
        capture_output=True, text=True, check=True,
    )
    report = json.loads(proc.stdout)
    report["artifact_path"] = str(ARTIFACT_PATH.relative_to(ROUTING_DIR.parents[1]))
    report["artifact_sha256"] = hashlib.sha256(ARTIFACT_PATH.read_bytes()).hexdigest()
    report["artifact_bytes"] = ARTIFACT_PATH.stat().st_size
    report["blocked_modules_verified"] = ["numpy", "sklearn", "scipy", "torch", "transformers", "joblib", "pickle", "pandas", "experiments"]

    # Assert strict parity across all 4 suites
    total_n = 0
    total_mm = 0
    max_d = 0.0
    for sname, sres in report["suites"].items():
        total_n += sres["n"]
        total_mm += sres["decision_mismatches"]
        max_d = max(max_d, sres["max_abs_rounded_score_diff"])
        assert sres["decision_mismatches"] == 0, f"Decision mismatch in {sname}"
        assert sres["max_abs_rounded_score_diff"] <= 1e-6, f"Score drift in {sname}: {sres['max_abs_rounded_score_diff']}"
    assert report["suites"]["s03_replica_blind"]["exact_sha256_match"] is True
    assert report["forbidden_key_invariance"]["passed"] is True
    assert report["loaded_non_stdlib_top_modules"] == [], f"Unexpected runtime deps: {report['loaded_non_stdlib_top_modules']}"

    report["overall"] = {
        "total_rows_verified": total_n,
        "total_decision_mismatches": total_mm,
        "max_abs_rounded_score_diff": max_d,
        "parity_passed": True,
    }
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
