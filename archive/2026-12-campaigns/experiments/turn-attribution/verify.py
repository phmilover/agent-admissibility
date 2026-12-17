"""Check blind identities, arithmetic and consistency with the separate model pass."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np

def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

here=Path(__file__).resolve().parent
inputs=here.parent/"balanced-grounding"
base={r["id"]:r["choices"] for r in load(inputs/"blind-observations.jsonl")}
meta=json.loads((here/"meta.json").read_text())
report={}
for split in ["dev","test","external"]:
    p=inputs/f"{split}-inputs.jsonl"
    cases=load(p)
    assert hashlib.sha256(p.read_bytes()).hexdigest()==meta["files"][p.name]["sha256"]
    scores=load(here/f"{split}-scores.jsonl")
    assert [r["id"] for r in cases]==[s["id"] for s in scores]
    diffs=[]
    for row in scores:
        for i,s in enumerate(row["candidate_scores"]):
            assert all(math.isfinite(v) for v in s.values())
            assert s["delta_last"]==s["full"]-s["last"]
            assert s["delta_early"]==s["full"]-s["early"]
            if row["early_index"] is None: assert s["delta_early"]==0
            diffs.append(abs(base[row["id"]][i]["logp"]-s["full"]))
    report[split]={"n":len(cases),"candidate_max_abs_full_logp_difference":max(diffs),
                   "candidate_median_abs_full_logp_difference":float(np.median(diffs)),"full_logp_absolute_difference_above_0.01":sum(x>.01 for x in diffs)}
print(json.dumps(report,indent=2))
