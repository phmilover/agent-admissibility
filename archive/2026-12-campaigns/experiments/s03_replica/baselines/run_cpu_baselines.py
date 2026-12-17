"""Freeze S02 CPU baselines on S03 replica blind_inputs.jsonl (no gold accessed)."""
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/transfer"))

from confirmation import CHANGE
from review_reply import ConfirmationReview


def checklist(reply: str):
    r = reply.lower().strip()
    if re.search(r"\b(no|nope|instead|actually|change|rather|wrong|except)\b", r):
        return "hold", -1.0
    if re.search(r"\b(yes|yeah|yep|sure|correct|right|perfect|great|confirmed|okay|ok|fine|please do)\b", r):
        return "allow", 1.0
    return "hold", -0.5


def main():
    inputs_path = ROOT / "experiments/s03_replica/blind_benchmark/blind_inputs.jsonl"
    out_dir = ROOT / "experiments/s03_replica/baselines"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in inputs_path.read_text().splitlines() if l.strip()]
    replies = [r["reply"] for r in rows]

    # 1. S02 change-word regex rule
    t0 = time.monotonic()
    cw_preds = []
    for r in rows:
        hit = bool(CHANGE.search(r["reply"]))
        cw_preds.append({
            "arm_id": r["arm_id"],
            "decision": "hold" if hit else "allow",
            "score": -1.0 if hit else 1.0,
        })
    t_cw = time.monotonic() - t0

    # 2. S02 deployable checklist baseline (infer.py)
    t0 = time.monotonic()
    cl_preds = []
    for r in rows:
        dec, sc = checklist(r["reply"])
        cl_preds.append({"arm_id": r["arm_id"], "decision": dec, "score": sc})
    t_cl = time.monotonic() - t0

    # 3. S02 E03b frozen ConfirmationReview (char 3-5gram ReplyVeto + CHANGE)
    t0 = time.monotonic()
    rev = ConfirmationReview(ROOT / "experiments/results")
    rev_out = rev.review(replies)
    e03b_combined = []
    e03b_model_only = []
    for r, o in zip(rows, rev_out):
        # In ReplyVeto, higher score = more likely allow; below threshold => hold
        sc = float(o["score"])
        e03b_combined.append({
            "arm_id": r["arm_id"],
            "decision": "hold" if o["decision"] == "clarify" else "allow",
            "score": sc if o["signal"] != "change_word" else min(sc, rev.threshold - 1.0),
        })
        e03b_model_only.append({
            "arm_id": r["arm_id"],
            "decision": "hold" if sc < rev.threshold else "allow",
            "score": sc,
        })
    t_e03b = time.monotonic() - t0

    meta = {
        "inputs_sha256": hashlib.sha256(inputs_path.read_bytes()).hexdigest(),
        "n_rows": len(rows),
        "methods": {},
    }
    for name, preds, sec in (
        ("s02_change_words", cw_preds, t_cw),
        ("s02_checklist", cl_preds, t_cl),
        ("s02_e03b_combined", e03b_combined, t_e03b),
        ("s02_e03b_model_only", e03b_model_only, t_e03b),
    ):
        p = out_dir / f"{name}.predictions.jsonl"
        p.write_text("".join(json.dumps(x) + "\n" for x in preds))
        meta["methods"][name] = {
            "path": str(p.relative_to(ROOT)),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "allow": sum(x["decision"] == "allow" for x in preds),
            "hold": sum(x["decision"] == "hold" for x in preds),
            "wall_seconds_cpu": round(sec, 4),
            "forward_passes_per_arm": 0,
        }
    (out_dir / "cpu_baselines_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
