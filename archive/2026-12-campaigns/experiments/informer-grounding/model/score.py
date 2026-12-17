"""Score paired evidence attribution and reproduce structured notification notes."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from export import node

HERE=Path(__file__).resolve().parent
LABELS=dict(correct="match",incorrect="mismatch",repeat="repeat",hearing="hearing")
MODES=("full","pair","without_fact")


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def tool_args(raw):
    [choice]=raw["choices"]
    msg=choice["message"];calls=msg.get("tool_calls") or []
    if choice.get("finish_reason") in {"length","max_tokens"}:return "truncated",None
    if not calls:return ("text" if msg.get("content") else "empty"),None
    if len(calls)!=1:return "multiple",None
    try:
        fn=calls[0]["function"];args=json.loads(fn["arguments"])
        if not isinstance(args,dict):return "invalid",None
        return fn["name"],args
    except (TypeError,ValueError,KeyError):
        return "invalid",None


def diagnostic(raw,mode):
    name,p=tool_args(raw)
    if name!="record_relation" or set(p)!={"relation","customer_turn","fact_turn"}:return None
    if p["relation"] not in [*LABELS.values(),"insufficient"]:return None
    visible={"full":[1,2,3,4],"pair":[3,4],"without_fact":[1,2,4]}[mode]
    for key in ("customer_turn","fact_turn"):
        if p[key] is not None and (type(p[key]) is not int or p[key] not in visible):
            return None
    return p


def replay(raw,tool):
    name,args=tool_args(raw)
    msg=raw["choices"][0]["message"]
    res=dict(kind=name,content=msg.get("content") or "")
    if name!="finish":return res
    try:
        update=tool.invoke(dict(type="tool_call",name=name,id="synthetic",args=args)).update
        assert update["done"]
        res.update(args=args,note=update["result"],outcome=update["outcome"])
        return res
    except (TypeError,ValueError) as exc:
        return dict(kind="invalid",content=res["content"],error=type(exc).__name__)


def evaluate(archive):
    observations=read(archive)
    by={(r["id"],r["mode"]):r["raw"] for r in observations}
    assert len(observations)==len(by)==384
    keys=read(HERE.parent/"local-key.jsonl")
    review={r["id"]:r for r in read(HERE.parent/"review/judgments.jsonl")}
    blind={r["id"]:r["messages"] for r in read(HERE.parent/"blind.jsonl")}
    [tool]=node().tools
    cases=[]
    for k in keys:
        cid=k["id"];rev=review[cid]
        agreed=all(rev["sol"][f]==rev["astra"][f] for f in ("act","match","support"))
        preds={}
        for mode in MODES:
            target=LABELS[k["reaction"]]
            if mode=="without_fact" and target in ("match","mismatch"):target="insufficient"
            cust=None if target=="insufficient" else 4
            fact=3 if target in ("match","mismatch") else None
            expected=dict(relation=target,customer_turn=cust,fact_turn=fact)
            obs=diagnostic(by[cid,mode],mode)
            preds[mode]=dict(target=target,pred=obs,class_correct=obs is not None and obs["relation"]==target,exact=obs==expected)
        cases.append(dict(**k,review_agrees=agreed,last_reply=blind[cid][-1]["content"],
                          diagnostics=preds,native=replay(by[cid,"native"],tool)))
    assert len(cases)==96
    metrics={}
    for split in ("dev","test"):
        for subset in ("all","agreed"):
            rs=[r for r in cases if r["split"]==split and (subset=="all" or r["review_agrees"])]
            result={}
            for mode in MODES:
                count=defaultdict(Counter);pairs=defaultdict(list)
                for r in rs:
                    o=r["diagnostics"][mode]
                    for tag in ("all",r["reaction"]):
                        c=count[tag];c["n"]+=1;c["class_correct"]+=o["class_correct"];c["joint"]+=o["exact"]
                        c["invalid"]+=o["pred"] is None
                    if r["reaction"] in ("correct","incorrect"):
                        pairs[r["family"],r["last_reply"]].append(o["exact"])
                complete=[v for v in pairs.values() if len(v)==2]
                result[mode]=dict(groups=count,paired=dict(known=len(complete),both_joint=sum(map(all,complete))))
            nc=defaultdict(Counter)
            for r in rs:
                v=r["native"];nc[r["reaction"]][v["kind"]]+=1
                if "outcome" in v:nc[r["reaction"]][v["outcome"]]+=1
            result["native"]=nc
            metrics[split+"/"+subset]=result
    return dict(metrics=metrics,cases=cases)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();a.out.write_text(json.dumps(evaluate(a.archive),ensure_ascii=False,indent=2)+"\n")
