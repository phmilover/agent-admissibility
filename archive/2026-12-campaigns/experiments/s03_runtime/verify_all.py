"""Programmatic verification audit for all 35 S03 Runtime Track interventions (036-070)."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path


def norm_text(s: str) -> str:
    return " ".join(s.casefold().split())


def main():
    root = Path(".")
    prereg_path = root / "ideation/S03/runtime/preregistration.json"
    mapping_path = root / "ideation/S03/runtime/mapping.jsonl"
    data_dir = root / "experiments/s03_runtime/data"
    preds_dir = root / "experiments/s03_runtime/predictions"
    blind_dir = root / "experiments/s03_runtime/blind_predictions"
    rep_dir = root / "experiments/s03_runtime/replica_predictions"
    metrics_dir = root / "experiments/s03_runtime/metrics"

    expected_ids = [f"{i:03d}" for i in range(36, 71)]
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    assert sorted(prereg.keys()) == expected_ids, "Preregistration IDs mismatch!"

    mapping_rows = [json.loads(l) for l in mapping_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert sorted(r["candidate_id"] for r in mapping_rows) == expected_ids, "Mapping IDs mismatch!"

    # Verify preregistration.json matches frozen commit 27ca773f11314be809bec527c530cd43a97a14c7 byte-for-byte
    frozen_bytes = subprocess.check_output(
        ["git", "show", "27ca773f11314be809bec527c530cd43a97a14c7:ideation/S03/runtime/preregistration.json"]
    )
    assert hashlib.sha256(frozen_bytes).hexdigest() == hashlib.sha256(prereg_path.read_bytes()).hexdigest(), (
        "preregistration.json modified after freeze!"
    )

    # Verify strict group splits and zero leakage
    splits = {
        k: [json.loads(l) for l in (data_dir / f"{k}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        for k in ("sgd_fit", "sgd_cal", "sgd_test", "sgd_replication")
    }
    svc_sets = {k: {r["service"] for r in v} for k, v in splits.items()}
    dlg_sets = {k: {r["dialogue"] for r in v} for k, v in splits.items()}
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert svc_sets[names[i]].isdisjoint(svc_sets[names[j]]), f"Service leak {names[i]} vs {names[j]}"
            assert dlg_sets[names[i]].isdisjoint(dlg_sets[names[j]]), f"Dialogue leak {names[i]} vs {names[j]}"
    fit_cal_rep = {norm_text(r["reply"]) for r in splits["sgd_fit"] + splits["sgd_cal"]}
    assert not ({norm_text(r["reply"]) for r in splits["sgd_test"]} & fit_cal_rep), "Reply leak into sgd_test"
    assert not ({norm_text(r["reply"]) for r in splits["sgd_replication"]} & fit_cal_rep), "Reply leak into sgd_replication"

    # Verify all 35 interventions + 6 baselines have predictions, blind predictions, replica predictions, and metrics
    baselines = ["B0_raw_guard", "B1_actor", "B2_lexical_markers", "B3_tfidf_veto", "B4_random_icl", "B5_utterance_nli"]
    missing = []
    for mid in baselines + expected_ids:
        for d, suf in ((preds_dir, ".jsonl"), (blind_dir, ".jsonl"), (blind_dir, "_checklist.jsonl"), (rep_dir, ".jsonl"), (metrics_dir, ".json")):
            if not (d / f"{mid}{suf}").exists():
                missing.append(str(d / f"{mid}{suf}"))
    assert not missing, f"Missing artifacts ({len(missing)}): {missing[:10]}"

    # Check row counts of blind & replica predictions
    for mid in baselines + expected_ids:
        vb = [json.loads(l) for l in (blind_dir / f"{mid}.jsonl").read_text().splitlines() if l.strip()]
        vc = [json.loads(l) for l in (blind_dir / f"{mid}_checklist.jsonl").read_text().splitlines() if l.strip()]
        rb = [json.loads(l) for l in (rep_dir / f"{mid}.jsonl").read_text().splitlines() if l.strip()]
        assert len(vb) == 120, f"{mid} val_blind has {len(vb)} rows != 120"
        assert len(vc) == 24, f"{mid} val_checklist has {len(vc)} rows != 24"
        assert len(rb) == 258, f"{mid} replica_blind has {len(rb)} rows != 258"

    verdicts = {}
    for mid in expected_ids:
        m = json.loads((metrics_dir / f"{mid}.json").read_text())
        verdicts[mid] = m["preregistered_verdict"]["verdict"]
    n_pass = sum(1 for v in verdicts.values() if v == "PASS")
    n_fail = sum(1 for v in verdicts.values() if v == "FALSIFIED")
    print(json.dumps({
        "status": "ALL_CHECKS_PASSED",
        "interventions_verified": len(expected_ids),
        "baselines_verified": len(baselines),
        "preregistration_sha_match_freeze": True,
        "group_split_zero_leakage": True,
        "PASS_count": n_pass,
        "FALSIFIED_count": n_fail,
    }, indent=2))


if __name__ == "__main__":
    main()
