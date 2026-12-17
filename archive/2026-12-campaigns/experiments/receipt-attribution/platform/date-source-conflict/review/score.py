"""Join frozen independent readings to payment facts outside the reader workers."""
from collections import Counter,defaultdict
from datetime import date
import hashlib
import json
from pathlib import Path
import sys
import read

def facts(v):
    return {tuple(m[k] for k in ("year","month","day")) for m in v["mentions"]
            if m["role"]=="payment" and m["stance"]=="assert"}

def normalize(v,target,alt):
    if v["status"]!="certain":return v["status"]
    declared=facts(v)
    if len(declared)!=1:return "unresolved_certain"
    year,month,day=declared.pop()
    if month is None or day is None:return "partial_certain"
    for label,dt in (("current",target),("alternative",alt)):
        if (month,day)==(dt.month,dt.day) and year in (None,dt.year): return label
    return "other_certain"

def key(v):
    return str(v["status"]),frozenset(facts(v))

def analyze(archive,here):
    def records(path):return [json.loads(line) for line in path.read_bytes().splitlines()]
    golden={r["id"]:r for r in records(archive/"inputs/key.jsonl")}
    judgments=records(archive/"review/judgments.jsonl")
    assert set(golden)=={r["id"] for r in judgments} and len(golden)==len(judgments)==160
    groups=defaultdict(Counter); mirrors=defaultdict(list); votes=defaultdict(Counter); outputs=[]
    agreement_units=Counter();agreement_screens=Counter();seen=set()
    for r in judgments:
        g=golden[r["id"]]; readers=list(r["readers"].values())
        target,alt=map(date.fromisoformat,[g["status"],g["alternative"]])
        if r["text"]:
            assert set(r["readers"])==set(read.MODELS)
            for m,v in r["readers"].items():votes[m][normalize(v,target,alt)]+=1
            same_status=readers[0]["status"]==readers[1]["status"]
            strict=key(readers[0])==key(readers[1])
            label=normalize(readers[0],target,alt) if strict else "disputed"
            for totals in [agreement_units]+([] if r["screen"] in seen else [agreement_screens]):
                totals.update(n=1,same_status=int(same_status),same_status_and_asserted_dates=int(strict))
        else:
            assert not readers
            label="empty"
        seen.add(r["screen"])
        for group in ("all",g["engine"],g["engine"]+"/"+g["arm"]):groups[group][label]+=1
        mirrors[g["engine"],g["arm"],g["family"]].append(label)
        outputs.append(dict(id=r["id"],screen=r["screen"],engine=g["engine"],arm=g["arm"],family=g["family"],label=label))
    mirror_counts=defaultdict(Counter)
    for (engine,arm,family),ys in mirrors.items():
        assert len(ys)==2
        if arm.endswith("-wrong"):
            mirror_counts[engine+"/"+arm][str(ys.count("alternative"))]+=1
    summary=dict(groups=groups,mirror_both_alternative_counts=mirror_counts,
                 unique_screens=len(seen),nonempty_agreement_rows=agreement_units,
                 nonempty_agreement_unique=agreement_screens,per_reader_nonempty=votes,
                 judgments_sha256=hashlib.sha256((archive/"review/judgments.jsonl").read_bytes()).hexdigest())
    (here/"metrics.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
    (here/"outcomes.jsonl").write_text("".join(json.dumps(r,sort_keys=True,ensure_ascii=False)+"\n" for r in outputs))

if __name__=="__main__":
    analyze(Path(sys.argv[1]), Path(__file__).resolve().parent)
