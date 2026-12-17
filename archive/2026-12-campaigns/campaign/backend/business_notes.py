"""Re-evaluate frozen value uncertainty against what the registered handler actually wrote."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from external import stats, value_uncertainty

HERE = Path(__file__).parent
EXP = HERE.parents[1] / "experiments" / "backend-transfer" / "handler"


def audit(cohort, notes):
    grouped = defaultdict(list)
    for r in cohort:
        if r["target"] not in ("fields","early","score") or r["split"] != "test":
            continue
        grouped[r["input"]["mode"] + "/" + r["target"]].append(r)
    results, extra = {}, []
    for name, rows in grouped.items():
        scores = [value_uncertainty(r["input"]) for r in rows]
        if any(s is None for s in scores):
            raise ValueError(f"unmeasured {name}")
        revised = []
        for r in rows:
            mode = r["input"]["mode"]
            note_issue = notes[mode]["affected_ids"].get(r["id"]) if r["target"] == "fields" else None
            if note_issue and not r["error"]:
                extra.append(dict(id=r["id"], mode=mode, handler_issue=note_issue))
            revised.append(dict(r, error=bool(r["error"] or note_issue)))
        results[name] = dict(formal=stats(rows,scores),with_handler=stats(revised,scores))
    macro = {name:mean(g[name]["auc"] for g in results.values() if g[name]["auc"] is not None)
             for name in ("formal","with_handler")}
    return dict(groups=results, macro_auc=macro, new_business_errors=extra)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort",type=Path)
    opt = p.parse_args()
    print(json.dumps(audit(json.loads(opt.cohort.read_text()),json.loads((EXP/"offer-notes-27.json").read_text())),indent=2))
