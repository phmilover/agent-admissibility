"""Evaluate the frozen Sakana program on status/author counterfactuals."""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / "model"
ARCHIVE = Path.home() / "bm-work/sites/admissibility-receipt-readback-20261203/sakana"

def lines(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]

def cases():
    ids = {r["id"]:r for r in lines(MODEL/"key.jsonl")}
    for row in lines(MODEL/"blind.jsonl"):
        k = ids[row["id"]]
        view = {a:v for a,v in row.items() if a!="id"}
        yield row["id"], "main/"+k["group"], view, k["by_agent"], k["actor_sources"], k["source"]
        if k["group"] != "write_read":
            continue
        for actor, session in product(("local","other","hidden"), repeat=2):
            new = deepcopy(view)
            event = new["events"][0]
            for field, mode, other in [("agent", actor, "M"),("session", session,"L")]:
                if mode == "hidden":
                    del event[field]
                elif mode == "other":
                    event[field] = other
            if "other" in (actor, session):
                gold = "no"
            elif "hidden" in (actor, session):
                gold = "unknown"
            else:
                gold = "yes"
            yield row["id"]+"/"+actor+"/"+session, "factor/"+actor+"/"+session, new, gold, ([] if gold=="unknown" else [1]), k["source"]

def main():
    directory = ARCHIVE/"run/investigation"
    candidates = sorted(directory.glob("codex/worker_*/ideas/*/program_[1-9]*/src/program.py"))
    eligible = [p for p in candidates if (p.parents[1]/"correct.json").exists() and json.loads((p.parents[1]/"correct.json").read_bytes())["correct"]]
    if not eligible:
        raise RuntimeError("No executed candidate")
    winner = eligible[0]
    frozen = HERE/"candidate.py"
    if frozen.exists():
        assert frozen.read_bytes() == winner.read_bytes()
    else:
        frozen.write_bytes(winner.read_bytes())
    inputs = list(cases())
    assert len(inputs) == 168
    proc = subprocess.run([sys.executable,frozen],input="".join(json.dumps(row[2])+"\n" for row in inputs),
                          check=True, capture_output=True, timeout=30, text=True)
    preds = [json.loads(line) for line in proc.stdout.splitlines()]
    summary = defaultdict(Counter)
    details = []
    for (uid, group, view, gold, sources, order), answer in zip(inputs, preds, strict=True):
        ok = answer.get("cancelled") == "yes" and answer.get("by_agent") == gold
        ref = answer.get("actor_source")
        link = ((ref in sources and type(ref) is int) if sources else (ref is None and "actor_source" in answer))
        metric = dict(n=1, verdict=ok, verdict_and_pointer=ok and link,
                      false_attribution=gold != "yes" and answer.get("by_agent") == "yes")
        for g in (group,group.split("/")[0]):
            summary[g].update(metric)
        details.append(dict(id=uid,group=group,expected=gold,output=answer,correct=metric))
    (HERE/"predictions.jsonl").write_text("".join(json.dumps(d)+"\n" for d in details))
    result = dict(source=str(winner.relative_to(directory)),program_sha256=sha256(frozen.read_bytes()).hexdigest(),groups=summary)
    (HERE/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    print(summary["main"],summary["factor"])
if __name__ == "__main__":
    main()
