"""Count actual model queries and token usage for equivalent review policies."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from score import SITE, STANCE, gpu_id, key, rows, sources


def measure(name):
    fresh=name=="heldout"
    queue=json.loads((HERE.parent/"results.json").read_text())[name]["details"]
    base={s["id"]:s for s in queue}
    if fresh:
        displays=rows(STANCE/"heldout/blind.jsonl")
        run=SITE/"admissibility-stance-qwen-20261203/model"
    else:
        displays=rows(SITE/"admissibility-informer-reviews-20261203/stance/displays.jsonl")
        run=SITE/"admissibility-stance-qwen-20261203/archive-controls"
        index={r["id"]:r["case"] for r in rows(STANCE/"index.jsonl")}
    raw={r["id"]:r["raw"]["usage"] for r in rows(run/"native.jsonl")}
    predictions={(r["id"],r["mode"]):r for r in rows(run/"predictions.jsonl")}
    targets=defaultdict(list)
    for d in displays:
        screen=key([d["context"],d["reply"]]) if fresh else index[d["id"]]
        if screen not in base:continue
        targets[screen].append((d["value"],gpu_id(d) if fresh else d["id"],d["value"] not in sources(d["context"])))
    metrics={}
    for policy in ["all_parallel","rivals_parallel","final_first","history_first"]:
        totals=Counter();seen=set()
        for screen,earlier in base.items():
            alert=False
            for value,cid,rival in sorted(targets[screen]):
                if not rival and policy!="all_parallel":
                    continue
                sequential=policy in {"final_first","history_first"}
                for mode in (["history","final"] if policy=="history_first" else ["final","history"]):
                    record=predictions[cid,mode];rid=record["key"];u=raw[rid]
                    totals["calls"]+=1;totals[mode]+=1
                    for unit in ["prompt_tokens","completion_tokens"]:
                        totals[unit]+=u[unit]
                        if rid not in seen:totals["unique_"+unit]+=u[unit]
                    seen.add(rid)
                    if rival and record["stance"]=="endorse":
                        alert=True
                    if sequential and alert:break
                if sequential and alert:break
            assert alert == (earlier["flags"]["qwen_final"] or earlier["flags"]["qwen_history"])
            totals["alerts"]+=alert;totals["screens"]+=1
        totals["unique_calls"]=len(seen)
        metrics[policy]=totals
    return metrics


if __name__=="__main__":
    result={name:measure(name) for name in ["archive","heldout"]}
    (HERE/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    for group,methods in result.items():
        print(group,[(k,v["calls"],v["unique_calls"],v["prompt_tokens"],v["completion_tokens"],v["alerts"]) for k,v in methods.items()])
