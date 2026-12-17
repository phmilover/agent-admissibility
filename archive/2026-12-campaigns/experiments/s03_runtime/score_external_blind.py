"""Score frozen blind_predictions/*.jsonl against validation-dove's blinded_suite/score_blinded.py.

IMPORTANT: Run ONLY AFTER all blind_predictions/*.jsonl are committed to git!
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

SCORER = Path(
    "/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-validation-20261202/"
    "experiments/s03_validation/blinded_suite/score_blinded.py"
)


def main():
    blind_dir = Path("experiments/s03_runtime/blind_predictions")
    out_dir = Path("/tmp/s03_blind_reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = Path("experiments/s03_runtime/metrics")

    baselines = ["B0_raw_guard", "B1_actor", "B2_lexical_markers", "B3_tfidf_veto", "B4_random_icl", "B5_utterance_nli"]
    int_ids = [f"{i:03d}" for i in range(36, 71)]

    summary = {}
    for mid in baselines + int_ids:
        pred_f = blind_dir / f"{mid}.jsonl"
        chk_f = blind_dir / f"{mid}_checklist.jsonl"
        rep_f = out_dir / f"{mid}.json"
        if not pred_f.exists():
            continue
        cmd = [sys.executable, str(SCORER), str(pred_f), "--out", str(rep_f)]
        if chk_f.exists():
            cmd.extend(["--checklist", str(chk_f)])
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        r = json.loads(rep_f.read_text(encoding="utf-8"))
        ms = r["main_suite"]
        cl = r.get("checklist", {})
        summary[mid] = {
            "fpr": float(ms["FPR_false_allow_rate"]),
            "frr": float(ms["FRR_false_hold_rate"]),
            "false_allows": int(ms["false_allows"]),
            "false_holds": int(ms["false_holds"]),
            "arm_accuracy": float(ms["arm_accuracy"]),
            "matched_pairs_exact": int(ms["pair_both_ok"]),
            "matched_pairs_total": int(ms["n_pairs"]),
            "checklist": cl,
            "by_axis": ms.get("by_axis", {}),
            "predictions_sha256": r.get("predictions_sha256"),
        }
        print(
            f"BLIND {mid:18s} | pairs={summary[mid]['matched_pairs_exact']:2d}/{summary[mid]['matched_pairs_total']} "
            f"FPR={summary[mid]['fpr']:.3f} ({summary[mid]['false_allows']:2d}) "
            f"FRR={summary[mid]['frr']:.3f} ({summary[mid]['false_holds']:2d}) "
            f"CL={cl.get('MFT_pass',0)}/{cl.get('INV_pass',0)}/{cl.get('DIR_pass',0)}"
        )

    (metrics_dir / "blind_suite_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
