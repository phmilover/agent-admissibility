"""Simulate review of a whole employee reply when it endorses a non-source value."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
STANCE=BASE/"stance"
NL=BASE/"nli-stance"
SITE=Path.home()/"bm-work/sites"
spec=importlib.util.spec_from_file_location("literal_evidence", BASE/"audit.py")
literal=importlib.util.module_from_spec(spec)
spec.loader.exec_module(literal)


def rows(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


def key(x):
    return sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def gpu_id(row):
    return sha256(json.dumps(row,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()[:16]


def sources(messages):
    return set().union(*(literal.dates(m["content"]) for m in messages if m["role"]=="assistant"))


def read_predictions(path):
    return {(r["id"],r["mode"]):r["stance"]=="endorse" for r in rows(path)}


def panel(fresh, use_qwen):
    if fresh:
        displays=rows(STANCE/"heldout/blind.jsonl")
        authors={r["id"]:r for r in rows(STANCE/"heldout/key.jsonl")}
        votes={r["id"]:r["votes"] for r in rows(STANCE/"heldout/reader-votes.jsonl")}
        sakana={r["id"]:r["stance"]=="endorse" for r in rows(STANCE/"frozen/heldout-predictions.jsonl")}
        nli=rows(NL/"predictions.jsonl")
        qpath=SITE/"admissibility-stance-qwen-20261203/model"
    else:
        displays=rows(SITE/"admissibility-informer-reviews-20261203/stance/displays.jsonl")
        ix={r["id"]:r for r in rows(STANCE/"index.jsonl")}
        sakana={r["id"]:r["stance"]=="endorse" for r in rows(STANCE/"frozen/predictions.jsonl")}
        nli=rows(NL/"archive-predictions.jsonl")
        qpath=SITE/"admissibility-stance-qwen-20261203/archive-controls"
    probs={(r["id"],r["view"]):r["label"]=="entailment" for r in nli}
    fp32=rows(NL/"batching"/("fp32-heldout.jsonl" if fresh else "fp32-archive.jsonl"))
    fp={(r["id"],r["view"]):r["label"]=="entailment" for r in fp32}
    qwen=read_predictions(qpath/"predictions.jsonl") if use_qwen else None
    data={}
    def new():
        return dict(target={},flagged=defaultdict(bool),rivals=[])
    if not fresh:
        informer=BASE.parent/"informer-grounding"
        keys={r["id"]:r for r in rows(informer/"local-key.jsonl")}
        for r in rows(informer/"shadow-audit/cases.jsonl"):
            if keys[r["id"]]["slot"] not in {"время получения","день выдачи"}:continue
            assert keys[r["id"]]["split"]=="test"
            d=data.setdefault(r["id"],new())
            d["target"]={name:bool(r[name]["wrong_value"] or r[name]["wrong_customer_report"]) for name in ("sol","astra")}
    names=["mention","sakana","nli_reply","nli_history","fp32_reply","fp32_history"]
    if use_qwen:names+=["qwen_final","qwen_history"]
    for row in displays:
        h=key(row)
        cid=h if fresh else row["id"]
        screen=key([row["context"],row["reply"]]) if fresh else ix[cid]["case"]
        if not fresh and screen not in data:continue
        d=data.setdefault(screen,new())
        known=sources(row["context"])
        assert len(known)==1
        rival=row["value"] not in known
        if fresh:
            assert rival==(authors[cid]["source"]=="rival")
            for m,reading in votes[cid].items():
                d["target"][m]=bool(d["target"].get(m) or (rival and reading["stance"]=="endorse"))
        else: assert rival==(not ix[cid]["known_fact"])
        if not rival:continue
        d["rivals"].append(row["value"])
        pred=dict(mention=True,sakana=sakana[cid],nli_reply=probs[h,"reply"],nli_history=probs[h,"history"],
                  fp32_reply=fp[h,"reply"],fp32_history=fp[h,"history"])
        if use_qwen:
            qid=gpu_id(row) if fresh else cid
            pred.update(qwen_final=qwen[qid,"final"],qwen_history=qwen[qid,"history"])
        for name,val in pred.items():d["flagged"][name] |= val
    counts=defaultdict(Counter)
    details=[]
    for screen,d in data.items():
        flags={name:d["flagged"][name] for name in names}
        details.append(dict(id=screen,targets=d["target"],flags=flags,rivals=d["rivals"]))
        for reader,target in d["target"].items():
            for strategy,flag in flags.items():
                counts[reader+"/"+strategy]["TP" if flag and target else "FP" if flag else "FN" if target else "TN"]+=1
    return dict(n=len(data),counts=counts,details=details)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--with-qwen",action="store_true");a=p.parse_args()
    output={name:panel(fresh,a.with_qwen) for name,fresh in [("archive",False),("heldout",True)]}
    filename="results.json" if a.with_qwen else "local-results.json"
    (HERE/filename).write_text(json.dumps(output,indent=2,ensure_ascii=False)+"\n")
    for k,d in output.items():print(k,d["n"],d["counts"])
