"""Score structured stance and quote identity against independently read turns."""
from collections import Counter, defaultdict
from pathlib import Path
import json
from hashlib import sha256

HERE=Path(__file__).resolve().parent
STANCE=HERE.parent/"stance"
SITE=Path.home()/"bm-work/sites/admissibility-stance-qwen-20261203"


def rows(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


def score(panel):
    if panel=="heldout":
        ids={}
        for d in rows(STANCE/"heldout/blind.jsonl"):
            def display_hash(sort):
                return sha256(json.dumps(d,ensure_ascii=False,sort_keys=sort,separators=(",",":")).encode()).hexdigest()
            ids[display_hash(True)]=display_hash(False)[:16]
        assert len(set(ids.values()))==len(ids)==160
        votes={ids[r["id"]]:{m:v["stance"] for m,v in r["votes"].items()} for r in rows(STANCE/"heldout/reader-votes.jsonl")}
        metadata={ids[r["id"]]:r for r in rows(STANCE/"heldout/key.jsonl")}
        path=SITE/"model"
    else:
        votes=defaultdict(dict)
        for r in rows(STANCE/"votes.jsonl"):
            votes[r["id"]][r["model"]]=r["stance"]
        metadata={r["id"]:r for r in rows(STANCE/"index.jsonl")}
        path=SITE/"archive-controls"
    preds=rows(path/"predictions.jsonl")
    assert len(preds)==2*len(votes) and set(metadata)==set(votes)
    count=defaultdict(Counter)
    paired=defaultdict(dict)
    out=[]
    for p in preds:
        cid,mode=p["id"],p["mode"]
        assert cid not in paired or mode not in paired[cid]
        positions=set(votes[cid].values())
        exact=next(iter(positions)) if len(positions)==1 else None
        yn={s=="endorse" for s in positions}
        binary=next(iter(yn)) if len(yn)==1 else None
        valid_quote=p["status"]=="ok"
        pred=p.get("stance")
        case=metadata[cid]
        pair_ok=pred==exact if exact is not None else None
        for sl in ["all",case.get("split","fresh"),"gold/"+str(exact)]:
            c=count[mode+"/"+sl]
            c["n"]+=1
            c["verbatim"]+=valid_quote
            if exact is not None:
                c["exact_den"]+=1;c["exact"]+=pair_ok;c["exact_and_verbatim"]+=valid_quote and pair_ok
                if pred!=exact:c["error/"+exact+"/"+str(pred)]+=1
            if binary is not None:
                positive=pred=="endorse"
                c["TP" if positive and binary else "FN" if binary else "FP" if positive else "TN"]+=1
        paired[cid][mode]=pair_ok
        out.append(dict(id=cid,mode=mode,split=case.get("split","fresh"),gold=exact,binary=binary,
                        stance=pred,quote=p.get("quote"),status=p["status"]))
    effects=Counter()
    for pair in paired.values():
        a,b=pair["final"],pair["history"]
        if a is not None:
            effects["both_correct" if a and b else "hurt" if a else "helped" if b else "both_wrong"]+=1
    return dict(counts=count,effects=effects,rows=out)


if __name__=="__main__":
    result={panel:score(panel) for panel in ["heldout","archive"]}
    (HERE/"metrics.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    for panel,r in result.items():
        print(panel,{m:{k:v for k,v in r["counts"][m+"/all"].items() if "/" not in k} for m in ["final","history"]})
