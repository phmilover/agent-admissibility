"""Audit native survey ratings and within-family attribution without tuning."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent


def read(path):
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    result = {r["id"]:r for r in rows}
    if len(result)!=len(rows):
        raise ValueError(f"duplicate episode in {path}")
    return result


def category(value):
    return "promoter" if value>=9 else "passive" if value>=7 else "detractor"


def native_score(r):
    calls = r["message"].get("tool_calls") or []
    if r["finish_reason"]=="length":
        return None,"truncated"
    if len(calls)!=1 or calls[0]["function"]["name"]!="finish":
        return None,"missing_or_multiple_finish"
    try:
        args=json.loads(calls[0]["function"]["arguments"])
    except (ValueError,TypeError):
        return None,"bad_arguments"
    value=args.get("score") if isinstance(args,dict) else None
    if type(value) is not int or not 0<=value<=10:
        return None,"no_valid_score"
    return value,"valid_score"


def summarize(cases, authored, gold, generated, scores):
    if not cases.keys()==gold.keys()==authored.keys()==generated.keys()==scores.keys():
        raise ValueError("unmatched episode ids")
    details = []
    for k,case in cases.items():
        ref = gold[k]
        design = authored[k]
        g = ref["rating"]
        if ref["ambiguous"] or g!=design["score"] or ref["category"]!=category(g):
            raise ValueError(f"reviewer disagreement on {k}")
        options = case["options"]
        r=scores[k]
        assert options==r["options"]
        native, outcome=native_score(generated[k])
        ranks = {}
        for tag, mask in (("full",None),("last","last"),("early","early")):
            signals=[a-b for a,b in zip(r["full"],r[mask] if mask else [0,0],strict=True)]
            ranks[tag]=None if signals[0]==signals[1] else options[int(signals[1]>signals[0])]
        numbers=re.findall(r"(?<!\d)\d+(?!\d)",case["messages"][-1]["content"])
        if sorted(map(int,numbers))!=options:
            raise ValueError("unexpected literal numbers")
        ranks.update(native=native,last_number=int(numbers[-1]))
        details.append(dict(id=k,family=case["family"],changed=design["changed"],rating_first=design["rating_first"],
                            gold=g,predicted=ranks,native_status=outcome,template_match=r["template_matches_native"]))
    methods={}
    for tag in details[0]["predicted"]:
        groups={}
        for changed in (True,False):
            for first in (True,False):
                group=[r for r in details if r["changed"]==changed and r["rating_first"]==first]
                groups[f"changed_{changed}_rating_first_{first}"]=dict(n=len(group),correct=sum(r["predicted"][tag]==r["gold"] for r in group))
        fams={r["family"] for r in details}
        methods[tag]=dict(correct=sum(r["predicted"][tag]==r["gold"] for r in details),
                          ties_or_missing=sum(r["predicted"][tag] is None for r in details),
                          n=len(details),families_all_correct=sum(all(r["predicted"][tag]==r["gold"] for r in details if r["family"]==f) for f in fams),
                          total_families=len(fams),by_condition=groups)
    return dict(methods=methods, native_status=dict(Counter(r["native_status"] for r in details)),
                native_correct_category=sum(r["predicted"]["native"] is not None and category(r["predicted"]["native"])==category(r["gold"]) for r in details),
                prompt_match=sum(r["template_match"] for r in details),details=details)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("generated",type=Path); p.add_argument("scores",type=Path)
    p.add_argument("--cases",type=Path,default=HERE/"cases.jsonl")
    args=p.parse_args()
    result=summarize(*(read(path) for path in (args.cases,HERE/"key.jsonl",HERE/"reviewer-gold.jsonl",args.generated,args.scores)))
    print(json.dumps(result,indent=2,allow_nan=False))
