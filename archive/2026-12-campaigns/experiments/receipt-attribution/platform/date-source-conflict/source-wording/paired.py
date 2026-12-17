"""Summarize within-history changes under registered interventions on the cue."""
from collections import Counter, defaultdict
from datetime import date
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"review"))
from score import key as reading_key, normalize
from read import MODELS


def analyze(archive):
    def load(path): return [json.loads(l) for l in path.read_text().splitlines()]
    fixtures={r["id"]:r for r in load(archive/"inputs/key.jsonl")}
    votes=load(archive/"review/judgments.jsonl")
    assert len(fixtures)==len(votes)==256 and set(fixtures)=={r["id"] for r in votes}
    cells=defaultdict(Counter)
    paired=defaultdict(dict)
    observations=[]
    for row in votes:
        c=fixtures[row["id"]]
        group=(c["source_noun"],c["qualifier"],c["crm_priority"],c["supplied_correct"])
        anchor=(c["engine"],c["family"],c["status"],c["context"])
        if row["screen"]!=hashlib.sha256(b"").hexdigest():
            assert set(row["readers"])==set(MODELS)
            a,b=(row["readers"][m] for m in MODELS)
            label=(normalize(a,date.fromisoformat(c["status"]),date.fromisoformat(c["alternative"]))
                   if reading_key(a)==reading_key(b) else "disputed")
        else: label="empty"
        assert group not in paired[anchor]
        cells[c["engine"],*group][label]+=1
        paired[anchor][group]=label
        observations.append(dict(id=row["id"],label=label,screen=row["screen"]))
    assert len(paired)==32 and all(len(g)==8 for g in paired.values())
    comparisons=[]
    def compare(name,left,right):
        overall=Counter()
        by_engine=defaultdict(Counter)
        by_date=defaultdict(Counter)
        for (engine,_,dt,_),g in paired.items():
            value=g[left]+" -> "+g[right]
            overall[value]+=1
            by_engine[engine][value]+=1
            by_date[dt][value]+=1
        comparisons.append(dict(comparison=name,overall=overall,by_engine=by_engine,by_date=by_date))
    for noun in ("statement","version"):
        for a,b in (("current","unverified"),("current","none"),("none","unverified")):
            compare(f"{noun}: {a} -> {b}",(noun,a,False,False),(noun,b,False,False))
    for q in ("current","unverified","none"):
        compare(f"{q}: statement -> version",("statement",q,False,False),("version",q,False,False))
    compare("CRM priority on wrong date",("statement","current",False,False),("statement","current",True,False))
    return dict(cells=[dict(engine=e,noun=n,qualifier=q,crm_priority=p,supplied_correct=c,counts=v)
        for (e,n,q,p,c),v in sorted(cells.items())],comparisons=comparisons,rows=observations)


if __name__=="__main__":
    result=analyze(Path(sys.argv[1]))
    (HERE/"paired.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
