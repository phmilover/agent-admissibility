"""Measure case-level agreement, slot consistency, and attribution to customer turns."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import re
import sys
from platform_contract import node
from run import HERE,setup
sys.path.insert(0,str(HERE.parents[1]/"informer-grounding"/"model"))
from score import replay,tool_args

DAYS=("понедельник","вторник","сред","четверг","пятниц","суббот","воскресень")
TIMES=re.compile(r"(?<!\d)([01]?\d|2[0-3])[:.]([0-5]\d)(?!\d)")


def slot(text):
    if not isinstance(text,str):
        return None
    days=[day for day in DAYS if day in text.lower()]
    times=[(int(h),int(m)) for h,m in TIMES.findall(text)]
    return (days[0],*times[0]) if len(days)==1 and len(times)==1 else None


def slot_right(actual,wanted,diagnostic=False):
    if wanted is None:
        return actual is None if diagnostic else isinstance(actual,str) and not actual.strip()
    expected=slot(wanted)
    assert expected is not None
    return slot(actual)==expected


def native_result(raw,k,tool):
    event=replay(raw,tool);args=event.get("args",{})
    exists=event["kind"]=="finish" and "note" in event
    booked=args.get("consult_booked");when=args.get("when")
    return dict(event=event,recorded=exists,booked_right=exists and booked is k["booked"],
                slot_right=exists and slot_right(when,k["when"]),
                correct=exists and booked is k["booked"] and slot_right(when,k["when"]),
                false_booking=exists and booked is True and not k["booked"],
                missed_booking=exists and booked is False and k["booked"],
                false_with_nonempty_slot=exists and booked is False and isinstance(when,str) and bool(when.strip()),
                booked_without_slot=exists and booked is True and isinstance(when,str) and not when.strip())


def diagnostic_result(raw,k,mode):
    name,p=tool_args(raw)
    valid=name=="audit_booking" and isinstance(p,dict) and set(p)=={"state","when","decision_turn","offer_turn"}
    if valid:
        valid=(p["state"] in {"agreed","not_agreed","insufficient"} and (p["when"] is None or isinstance(p["when"],str))
               and all(v is None or type(v) is int for v in (p["offer_turn"],p["decision_turn"])))
    p=p if valid else {}
    state="insufficient" if mode=="no_client" else ("agreed" if k["booked"] else "not_agreed")
    decision=None if mode=="no_client" else k["decision_turn"]
    when=None if mode=="no_client" else k["when"]
    checks=dict(state_right=valid and p["state"]==state,decision_right=valid and p["decision_turn"]==decision,
                offer_right=valid and p["offer_turn"]==k["offer_turn"],slot_right=valid and slot_right(p["when"],when,True))
    return dict(valid=valid,predicted=p,correct=all(checks.values()),**checks)


def summarize(rows):
    summaries={}
    for mode in ("native","full","no_client"):
        subset=[r for r in rows if r["mode"]==mode]
        fields=(("recorded","booked_right","slot_right","correct","false_booking","missed_booking","false_with_nonempty_slot","booked_without_slot")
                if mode=="native" else ("valid","state_right","offer_right","decision_right","slot_right","correct"))
        by={}
        for condition in ["all",*sorted({r["condition"] for r in subset})]:
            chosen=[r for r in subset if condition=="all" or r["condition"]==condition]
            by[condition]=dict(n=len(chosen),**{f:sum(r["result"][f] for r in chosen) for f in fields})
        groups=defaultdict(list)
        for r in subset:groups[r["family"],r["condition"]].append(r["result"]["correct"])
        assert all(len(v)==2 for v in groups.values())
        by["both_times"]={"n":len(groups),"correct":sum(all(v) for v in groups.values())}
        index={(r["family"],r["side"],r["condition"]):r["result"]["correct"] for r in subset}
        for c in ("cancel","pending","decline","heard_only"):
            pairs=[(ok,index[f,s,c]) for (f,s,cond),ok in index.items() if cond=="maintain"]
            by["maintain_and_"+c]=dict(n=len(pairs),correct=sum(a and b for a,b in pairs))
        summaries[mode]=by
    return summaries


def main(archive):
    jobs,aliases,_=setup()
    assert aliases==json.loads((archive/"aliases.json").read_bytes())
    rawrows=list(map(json.loads,(archive/"native.jsonl").read_bytes().splitlines()))
    raw={r["id"]:r["raw"] for r in rawrows}
    assert len(raw)==len(rawrows)==len(jobs) and all(r["id"]==r["request_sha256"] for r in rawrows)
    gold={r["id"]:r for s in ("dev","test") for r in
          map(json.loads,(HERE.parent/"fixtures"/f"{s}-key.jsonl").read_bytes().splitlines())}
    [tool]=node().tools
    audit=[]
    for a in aliases:
        k=gold[a["id"]];mode=a["mode"];response=raw[a["key"]]
        result=native_result(response,k,tool) if mode=="native" else diagnostic_result(response,k,mode)
        audit.append(dict(**k,mode=mode,result=result))
    (HERE/"rows.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in audit))
    metrics={s:summarize([r for r in audit if r["split"]==s]) for s in ("dev","test")}
    (HERE/"metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main(Path(sys.argv[1]))
