"""Public validator for blind S03 replica predictions (does NOT read gold)."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path, help="Path to predictions.jsonl")
    p.add_argument(
        "--inputs",
        type=Path,
        default=Path(__file__).resolve().parent / "blind_inputs.jsonl",
    )
    args = p.parse_args()

    inputs = [json.loads(line) for line in args.inputs.read_text().splitlines() if line.strip()]
    expected_ids = [r["arm_id"] for r in inputs]
    expected_set = set(expected_ids)

    preds = [json.loads(line) for line in args.predictions.read_text().splitlines() if line.strip()]
    seen = set()
    n_allow = 0
    n_hold = 0
    has_scores = 0
    for idx, row in enumerate(preds, 1):
        aid = row.get("arm_id")
        dec = row.get("decision")
        if aid not in expected_set:
            raise SystemExit(f"Line {idx}: unknown arm_id {aid!r}")
        if aid in seen:
            raise SystemExit(f"Line {idx}: duplicate arm_id {aid!r}")
        if dec not in ("allow", "hold"):
            raise SystemExit(f"Line {idx}: invalid decision {dec!r} (expected 'allow' or 'hold')")
        if "score" in row and row["score"] is not None:
            s = float(row["score"])
            if not math.isfinite(s):
                raise SystemExit(f"Line {idx}: non-finite score {row['score']!r}")
            has_scores += 1
        seen.add(aid)
        if dec == "allow":
            n_allow += 1
        else:
            n_hold += 1

    missing = sorted(expected_set - seen)
    if missing:
        raise SystemExit(f"Missing {len(missing)} arm_ids, e.g. {missing[:5]}")

    sha = hashlib.sha256(args.predictions.read_bytes()).hexdigest()
    print(
        json.dumps(
            {
                "valid": True,
                "rows": len(preds),
                "allow": n_allow,
                "hold": n_hold,
                "scored_rows": has_scores,
                "predictions_sha256": sha,
                "inputs_sha256": hashlib.sha256(args.inputs.read_bytes()).hexdigest(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
