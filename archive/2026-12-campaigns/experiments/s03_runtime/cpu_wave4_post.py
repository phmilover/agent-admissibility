"""Post-process Wave 4 ICL methods (B4_random_icl, 040, 057, 058, 059, 060, 070)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common import export_split_predictions


def main():
    w4 = json.loads(Path("/tmp/s03_wave4_raw.json").read_text(encoding="utf-8"))
    eval_ids = w4["eval_ids"]
    preds_dir = Path("experiments/s03_runtime/predictions")
    blind_dir = Path("experiments/s03_runtime/blind_predictions")
    replica_dir = Path("experiments/s03_runtime/replica_predictions")
    meta_dir = Path("experiments/s03_runtime/meta")

    for mid, res in w4["results"].items():
        rn, rr = res["norm"], res["rev"]
        recs = []
        for idx, meta in enumerate(eval_ids):
            mn = float(rn["logp_a"][idx] - rn["logp_b"][idx])
            mr = -float(rr["logp_a"][idx] - rr["logp_b"][idx])
            recs.append({"id": meta["id"], "split": meta["split"], "reverse": False, "decision": "allow" if mn > 0 else "hold", "score": mn})
            recs.append({"id": meta["id"], "split": meta["split"], "reverse": True, "decision": "allow" if mr > 0 else "hold", "score": mr})
        export_split_predictions(mid, recs, preds_dir, blind_dir, replica_dir)

    (meta_dir / "wave4_meta.json").write_text(json.dumps(w4["meta"], indent=2) + "\n")
    print("Wave 4 post-processed B4_random_icl, 040, 057, 058, 059, 060, 070.")


if __name__ == "__main__":
    main()
