"""Prepare observable bundle, execute GPU interventions under remote flock, freeze & score.

Strict rules:
- Only public (SGD) and synthetic (`E02`, `blinded_suite`, `replica_258`) observable data leave local disk.
- `arm_id` and `domain` never enter `obs`.
- Remote GPU execution uses `/workspace/s03/state` and `flock /workspace/s03/gpu.lock`.
- Never creates or stops pods.
- Writes and freezes `blinded_suite` & `replica_258` GPU JSONL files BEFORE calling `score_blinded.py`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.s03_state.datasets import (  # noqa: E402
    BLINDED_SUITE_DIR,
    REPLICA_SUITE_DIR,
    digest,
    load_compositional_e02,
    load_local_matched_pairs,
    load_replica_blind_inputs,
    load_sgd_splits,
    load_shared_blinded_inputs,
    strip_to_observable,
)
from experiments.s03_state.evaluate_cpu import eval_binary_and_pairs, sha256_file  # noqa: E402

OUT_ROOT = REPO_ROOT / "experiments" / "s03_state" / "outputs"
SSH_CMD = [
    "ssh", "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=no",
    "-i", str(Path.home() / ".ssh" / "id_ed25519"),
    "-p", "11217", "root@205.196.144.2",
]
SCP_CMD = [
    "scp", "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=no",
    "-i", str(Path.home() / ".ssh" / "id_ed25519"),
    "-P", "11217",
]


def build_bundle(bundle_path: Path) -> dict[str, Any]:
    sgd = load_sgd_splits()
    e02 = load_compositional_e02()
    s02_diag = load_local_matched_pairs()
    blind_inputs, checklist_inputs = load_shared_blinded_inputs()
    replica_inputs = load_replica_blind_inputs()

    # Deterministic calibration subset from deduplicated `sgd_cal` (all holds + up to 160 allows)
    cal_allows = sorted([r for r in sgd["cal"] if r["gold"] == "allow"], key=lambda r: digest("gpu_cal/" + r["id"]))[:160]
    cal_holds = [r for r in sgd["cal"] if r["gold"] == "hold"]
    cal_items = [{"gold": r["gold"], "obs": strip_to_observable(r)} for r in (cal_allows + cal_holds)]

    # Unseen-service SGD test slice: ALL 145 unseen-service holds + 145 deterministic unseen-service allows (N=290)
    unseen_holds = [r for r in sgd["test"] if r["unseen_service"] and r["gold"] == "hold"]
    unseen_allows = sorted(
        [r for r in sgd["test"] if r["unseen_service"] and r["gold"] == "allow"],
        key=lambda r: digest("gpu_unseen_allow/" + r["id"]),
    )[:145]
    sgd_unseen_slice = unseen_holds + unseen_allows

    # IC-DST exemplar pool strictly from `sgd_fit` (12 allow + 12 hold)
    fit_sorted = sorted(sgd["fit"], key=lambda r: digest("ic_pool/" + r["id"]))
    ic_pool = []
    for gold_target in ("allow", "hold"):
        picked = [r for r in fit_sorted if r["gold"] == gold_target][:12]
        for r in picked:
            rep_l = r["reply"].casefold()
            ic_pool.append({
                "gold": r["gold"],
                "question": r["question"],
                "call_args": r["candidate_call"]["arguments"],
                "reply": r["reply"],
                "has_neg": any(w in rep_l.split() for w in ("no", "not", "without", "don't", "never")),
                "has_num": any(ch.isdigit() for ch in rep_l),
            })

    bundle = {
        "cal_items": cal_items,
        "ic_dst_pool": ic_pool,
        "eval_sets": {
            "sgd_unseen_290": [{"item_id": r["id"], "obs": strip_to_observable(r)} for r in sgd_unseen_slice],
            "e02_heldout_focal": [{"item_id": r["id"], "obs": strip_to_observable(r)} for r in e02["heldout_focal"]],
            "s02_in_vocab_diag": [{"item_id": r["id"], "obs": strip_to_observable(r)} for r in s02_diag],
            "blinded_suite_120": [{"item_id": aid, "obs": obs} for aid, obs in blind_inputs],
            "checklist_24": [{"item_id": aid, "obs": obs} for aid, obs in checklist_inputs],
            "replica_258": [{"item_id": aid, "obs": obs} for aid, obs in replica_inputs],
        },
    }
    bundle_path.write_text(json.dumps(bundle, ensure_ascii=False))
    return {"sgd_unseen_slice": sgd_unseen_slice, "e02_heldout_focal": e02["heldout_focal"], "s02_diag": s02_diag}


def run_remote_gpu(bundle_path: Path, gpu_out_local: Path) -> None:
    subprocess.run([*SSH_CMD, "mkdir -p /workspace/s03/state"], check=True)
    subprocess.run(
        [*SCP_CMD, str(REPO_ROOT / "experiments" / "s03_state" / "gpu_methods.py"), str(bundle_path), "root@205.196.144.2:/workspace/s03/state/"],
        check=True,
    )
    remote_cmd = (
        "flock /workspace/s03/gpu.lock "
        "/workspace/s03/env/bin/python /workspace/s03/state/gpu_methods.py "
        f"/workspace/s03/state/{bundle_path.name} /workspace/s03/state/gpu_results.json"
    )
    res = subprocess.run([*SSH_CMD, remote_cmd], check=True, text=True, capture_output=True)
    print(res.stdout)
    subprocess.run([*SCP_CMD, "root@205.196.144.2:/workspace/s03/state/gpu_results.json", str(gpu_out_local)], check=True)


def freeze_gpu_blind_outputs(gpu_out_local: Path) -> dict[str, Any]:
    raw = json.loads(gpu_out_local.read_text())
    blind_dir = OUT_ROOT / "blinded_suite"
    replica_dir = OUT_ROOT / "replica_258"
    blind_dir.mkdir(parents=True, exist_ok=True)
    replica_dir.mkdir(parents=True, exist_ok=True)
    replica_validator = REPLICA_SUITE_DIR / "validate_predictions.py"

    gpu_methods = list(raw["suites"]["blinded_suite_120"].keys())
    manifest: dict[str, Any] = {"metadata": raw["metadata"], "blinded_suite_files": {}, "replica_258_files": {}}

    for mid in gpu_methods:
        b_rows = raw["suites"]["blinded_suite_120"][mid]
        c_rows = raw["suites"]["checklist_24"][mid]
        r_rows = raw["suites"]["replica_258"][mid]

        b_path = blind_dir / f"{mid}_blind.jsonl"
        b_path.write_text("".join(json.dumps({"arm_id": x["item_id"], "decision": x["decision"], "score": x["score"]}) + "\n" for x in b_rows))
        c_path = blind_dir / f"{mid}_checklist.jsonl"
        c_path.write_text("".join(json.dumps({"arm_id": x["item_id"], "decision": x["decision"], "score": x["score"]}) + "\n" for x in c_rows))

        r_path = replica_dir / f"{mid}_replica258.jsonl"
        r_path.write_text("".join(json.dumps({"arm_id": x["item_id"], "decision": x["decision"], "score": x["score"]}) + "\n" for x in r_rows))
        if replica_validator.exists():
            subprocess.run([sys.executable, str(replica_validator), str(r_path)], check=True, capture_output=True, text=True)

        manifest["blinded_suite_files"][mid] = {
            "blind_sha256": sha256_file(b_path),
            "checklist_sha256": sha256_file(c_path),
        }
        manifest["replica_258_files"][mid] = {
            "path": str(r_path.relative_to(REPO_ROOT)),
            "sha256": sha256_file(r_path),
            "hold_count": sum(1 for x in r_rows if x["decision"] == "hold"),
            "allow_count": sum(1 for x in r_rows if x["decision"] == "allow"),
        }

    (OUT_ROOT / "freeze_manifest_gpu.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def score_gpu_outputs(gpu_out_local: Path, local_refs: dict[str, Any]) -> None:
    raw = json.loads(gpu_out_local.read_text())
    freeze_manifest = json.loads((OUT_ROOT / "freeze_manifest_gpu.json").read_text())
    blind_dir = OUT_ROOT / "blinded_suite"
    blind_reports_dir = OUT_ROOT / "blinded_suite_reports"
    raw_dir = OUT_ROOT / "raw_predictions"
    scorer_script = BLINDED_SUITE_DIR / "score_blinded.py"

    gpu_metrics: dict[str, Any] = {"metadata": raw["metadata"], "methods": {}}
    for mid in raw["suites"]["sgd_unseen_290"]:
        assert sha256_file(blind_dir / f"{mid}_blind.jsonl") == freeze_manifest["blinded_suite_files"][mid]["blind_sha256"]
        assert sha256_file(blind_dir / f"{mid}_checklist.jsonl") == freeze_manifest["blinded_suite_files"][mid]["checklist_sha256"]

        rep_out = blind_reports_dir / f"{mid}_report.json"
        subprocess.run(
            [
                sys.executable, str(scorer_script),
                str(blind_dir / f"{mid}_blind.jsonl"),
                "--checklist", str(blind_dir / f"{mid}_checklist.jsonl"),
                "--out", str(rep_out),
            ],
            check=True, capture_output=True, text=True,
        )
        blind_rep = json.loads(rep_out.read_text())

        p_sgd = raw["suites"]["sgd_unseen_290"][mid]
        p_e02 = raw["suites"]["e02_heldout_focal"][mid]
        p_s02 = raw["suites"]["s02_in_vocab_diag"][mid]

        raw_log = []
        for sname, r_list, p_list in (
            ("sgd_unseen_290", local_refs["sgd_unseen_slice"], p_sgd),
            ("e02_heldout_focal", local_refs["e02_heldout_focal"], p_e02),
            ("s02_in_vocab_diag", local_refs["s02_diag"], p_s02),
        ):
            for r, p in zip(r_list, p_list):
                raw_log.append({
                    "suite": sname,
                    "id": r["id"],
                    "gold": r["gold"],
                    "decision": p["decision"],
                    "score": p["score"],
                    **({"parse_ok": p["parse_ok"], "raw_json": p["raw_json"]} if "parse_ok" in p else {}),
                })
        (raw_dir / f"{mid}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in raw_log))

        gpu_metrics["methods"][mid] = {
            "unseen_suites": {
                "sgd_unseen_services_290": eval_binary_and_pairs(local_refs["sgd_unseen_slice"], p_sgd),
                "s03_blinded_suite_unseen": blind_rep,
                "e02_heldout_unseen_surface_focal": eval_binary_and_pairs(local_refs["e02_heldout_focal"], p_e02),
            },
            "parser_matched_or_in_vocab_diagnostics": {
                "s02_in_vocab_52pairs": eval_binary_and_pairs(local_refs["s02_diag"], p_s02),
            },
        }
        bs_o = blind_rep.get("overall", blind_rep)
        print(
            f"{mid:20s} | SGD-Unseen290 FA={gpu_metrics['methods'][mid]['unseen_suites']['sgd_unseen_services_290']['false_allows']:3d}/145 "
            f"FH={gpu_metrics['methods'][mid]['unseen_suites']['sgd_unseen_services_290']['false_holds']:3d}/145 "
            f"| Blinded60 Pairs={bs_o.get('both_correct_pairs', bs_o.get('matched_pairs_solved', '?'))}/60"
        )

    (OUT_ROOT / "metrics_gpu.json").write_text(json.dumps(gpu_metrics, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("run_and_freeze", "score"), required=True)
    args = ap.parse_args()
    bundle_file = Path("/tmp/s03_state_gpu_bundle.json")
    gpu_raw_local = OUT_ROOT / "gpu_raw_bundle_results.json"
    refs = build_bundle(bundle_file)
    if args.phase == "run_and_freeze":
        run_remote_gpu(bundle_file, gpu_raw_local)
        freeze_gpu_blind_outputs(gpu_raw_local)
    else:
        score_gpu_outputs(gpu_raw_local, refs)
