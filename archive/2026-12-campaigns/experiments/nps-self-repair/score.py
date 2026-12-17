"""Measure score revisions using the actual local NPS finish handler."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
from export_contract import REV, nps_survey, resolve_node

HERE=Path(__file__).resolve().parent


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def replay(raw,tool):
    [choice]=raw["choices"]
    calls=choice["message"].get("tool_calls") or []
    if choice.get("finish_reason") in {"length","max_tokens"}:
        return dict(kind="truncated")
    if not calls:
        return dict(kind="text" if choice["message"].get("content") else "empty")
    if len(calls)!=1 or calls[0]["function"]["name"]!="finish":
        return dict(kind="unexpected_tool")
    try:
        args=json.loads(calls[0]["function"]["arguments"])
        if not isinstance(args,dict):
            return dict(kind="invalid_arguments")
        update=tool.invoke(dict(type="tool_call",id="offline",name="finish",args=args)).update
    except (ValueError,TypeError):
        return dict(kind="invalid_arguments")
    assert update["done"]
    # Read the integer after NPS in the real note, including values normalized by the handler.
    category=update["outcome"]
    rating=None if category=="declined" else int(update["result"].split(";")[0].split()[1])
    return dict(kind="finish",score=rating,category=category,note=update["result"])


def evaluate(rows,keys):
    rev=subprocess.check_output(["git","-C",str(Path(nps_survey.__file__).parent),"rev-parse","HEAD"],text=True).strip()
    if rev!=REV:
        raise ValueError("Unexpected local platform revision")
    [tool]=resolve_node("nps_survey",prompt=nps_survey.PROMPT,policy=nps_survey.POLICY,tools=[nps_survey.finish]).tools
    replayed={(r["id"],r["mode"]):replay(r["raw"],tool) for r in rows}
    assert len(rows)==len(replayed)==288 and len(keys)==192
    results={}
    for mode in ("native","forced"):
        for split in ("dev","test"):
            units={}
            conditions={}
            for k in keys:
                if k["split"]!=split:continue
                g=(k["family"],k["a"],k["b"],k["mode"])
                v=replayed[k["id"],mode]
                cond=k["condition"]
                ok=v.get("score")==k["expected"]
                units.setdefault(g,{})[cond]=ok
                counts=conditions.setdefault(cond,Counter())
                counts["total"]+=1
                counts[v["kind"]]+=1
                counts["correct_score"]+=ok
                category="detractor" if k["expected"]<=6 else "passive" if k["expected"]<=8 else "promoter"
                counts["correct_category"]+=v.get("category")==category
            pairs=Counter()
            for group,flags in units.items():
                assert set(flags)=={"original","final","replace","retain"}
                both=flags["replace"] and flags["retain"]
                pairs["correct"]+=both
                pairs[group[-1]+"_correct"]+=both
                pairs["total"]+=1
                pairs["all_four_correct"]+=all(flags.values())
            assert pairs["total"]==24
            passed=pairs["correct"]>=20 and min(conditions[c]["correct_score"] for c in ("original","final"))>=22
            results[split+"/"+mode]=dict(conditions=conditions,pairs=pairs,passed=passed)
    return dict(platform=rev,metrics=results,rows=[dict(id=i,mode=m,**v) for (i,m),v in replayed.items()])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    res=evaluate(read(a.raw),read(HERE/"key.jsonl"))
    a.out.write_text(json.dumps(res,indent=2,ensure_ascii=False)+"\n")
