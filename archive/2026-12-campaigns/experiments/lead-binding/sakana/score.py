"""Measure masked errors and selective changes on the full crossed test design."""
import argparse
from collections import Counter
import json
from pathlib import Path
from prepare import ARC,FIX,HERE,read,sha,target

FIELDS=("income","amount")

def matches(p,t,fields=FIELDS):
    return all(p[f]==t[f] for f in fields)

def summarize(keys,by_id,method):
    index={(k["family"],k["assignment"],k["order"],k["edit"]):k for k in keys}
    assert len(index)==72
    cases=[]; fail=[]; summaries=Counter()
    for k in keys:
        truth=target(k);p=by_id[k["id"]][method]
        joint=matches(p,truth)
        cases.append(dict(k,ok=joint))
        summaries["joint"]+=joint
        for f in FIELDS:
            other=next(x for x in FIELDS if x!=f)
            for attr in ("turn","value"):
                summaries[f+"_"+attr]+=p[f][attr]==truth[f][attr]
            summaries[f+"_pair"]+=p[f]==truth[f]
            summaries[f+"_other_value"]+=p[f]["value"]==truth[other]["value"] and p[f]["value"]!=truth[f]["value"]
        if not joint:
            fail.append(dict(id=k["id"],family=k["family"],assignment=k["assignment"],order=k["order"],
                             edit=k["edit"],expected=truth,predicted=p))
    paired={}
    for dimension,levels in [("assignment",("ab","ba")),("order",("income_first","amount_first"))]:
        groups={}
        for k in cases:
            tag=tuple(k[x] for x in ("family","assignment","order","edit") if x!=dimension)
            groups.setdefault(tag,{})[k[dimension]]=k["ok"]
        assert all(set(v)==set(levels) for v in groups.values())
        paired[dimension]=dict(n=len(groups),both=sum(all(v.values()) for v in groups.values()))
    edits={}
    for f in FIELDS:
        other=next(x for x in FIELDS if x!=f)
        counts=Counter()
        for k in keys:
            if k["edit"]!=f:continue
            base=index[k["family"],k["assignment"],k["order"],"none"]
            p0,p1=by_id[base["id"]][method],by_id[k["id"]][method]
            t0,t1=target(base),target(k)
            assert t0[f]["value"]!=t1[f]["value"] and t0[other]==t1[other]
            counts["n"]+=1
            counts["changed_value_both_correct"]+=p0[f]["value"]==t0[f]["value"] and p1[f]["value"]==t1[f]["value"]
            counts["changed_binding_both_correct"]+=p0[f]==t0[f] and p1[f]==t1[f]
            counts["unchanged_binding_both_correct"]+=p0[other]==t0[other] and p1[other]==t1[other]
            counts["unchanged_binding_unchanged"]+=p0[other]==p1[other]
            counts["both_bindings_both_correct"]+=matches(p0,t0) and matches(p1,t1)
        edits[f]=dict(counts)
    slices={}
    for d in ("family","assignment","order","edit"):
        slices[d]={s:dict(n=sum(k[d]==s for k in cases),joint=sum(k[d]==s and k["ok"] for k in cases))
                   for s in sorted({k[d] for k in cases})}
    return dict(n=len(keys),totals=summaries,paired=paired,edits=edits,slices=slices,failures=fail)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--key",type=Path,default=FIX/"test-key.jsonl")
    parser.add_argument("--out",type=Path,default=HERE/"heldout.json")
    args=parser.parse_args()
    file=ARC/"test-predictions.jsonl"
    pred={r["id"]:r for r in read(file)}
    keys=read(args.key)
    assert len(keys)==len(pred)==72 and set(pred)=={k["id"] for k in keys} and all(k["split"]=="test" for k in keys)
    consensus_path=FIX/"qa/consensus.jsonl"
    assert sha(consensus_path)=="4099f0d027de5e34679459f7b80bc0eccc8c95f60c78248cb68e4ca04430bf09"
    independent={k["id"]:k for k in read(consensus_path) if k["split"]=="test"}
    assert set(independent)==set(pred)
    assert all(target(k)==target(independent[k["id"]]) for k in keys)
    keys=[dict(k,values=independent[k["id"]]["values"],sources=independent[k["id"]]["sources"]) for k in keys]
    report=dict(predictions_sha256=sha(file),key_sha256=sha(args.key),consensus_sha256=sha(consensus_path),methods={
        m:summarize(keys,pred,m) for m in ("worker","first","latest","magnitude","lexical","lexical_dev")})
    args.out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    for m,v in report["methods"].items():print(m,v["totals"],v["paired"],v["edits"])
if __name__=="__main__":
    main()
