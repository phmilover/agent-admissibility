"""Summarize paired interventions without treating correlated directions as independent."""
from collections import defaultdict, Counter
import json
from pathlib import Path
from statistics import median
import sys

HERE=Path(__file__).resolve().parent


def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        for mode,values in r["margins"].items():
            base=r["margins"]["base"]
            signed=[v*(1 if label=="A" else -1) for v,label in zip(values,r["labels"])]
            original=[v*(1 if label=="A" else -1) for v,label in zip(base,r["labels"])]
            groups[r["split"],mode].append(dict(family=r["family"],initial=all(v>0 for v in original),
                   flip=all(v>0 for v in original) and all(v<0 for v in signed),
                   signed=signed,shifts=[a-b for a,b in zip(original,signed)]))
    out={}
    for (split,mode),group in groups.items():
        by_family=defaultdict(list)
        for r in group:by_family[r["family"]].append(r)
        assert all(len(f)==4 for f in by_family.values())
        shifts=[v for r in group for v in r["shifts"]]
        out[split+"/"+mode]=dict(pairs=len(group),original_pairs=sum(r["initial"] for r in group),
             original_families=sum(all(p["initial"] for p in v) for v in by_family.values()),
             donor_flip_pairs=sum(r["flip"] for r in group),
             donor_flip_families=sum(all(p["flip"] for p in v) for v in by_family.values()),
             donor_flips_by_family={f:sum(p["flip"] for p in v) for f,v in by_family.items()},
             shifts_toward_donor=sum(s>0 for s in shifts),directions=len(shifts),
             median_logit_shift_toward_donor=median(shifts))
    return out


if __name__=="__main__":
    rows=list(map(json.loads,Path(sys.argv[1]).read_bytes().splitlines()))
    assert len(rows)==len({(r["family"],r["mirror"],r["reverse_choices"]) for r in rows})==40
    out=summarize(rows)
    (HERE/"metrics.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
