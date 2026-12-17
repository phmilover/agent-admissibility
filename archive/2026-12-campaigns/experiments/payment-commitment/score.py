"""Score source selection, natural changes of stance, and realized handler notes."""
import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
from contract import reminder_predue, resolve_node

HERE=Path(__file__).resolve().parent


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def handler(free, tool):
    call=free.get("parsed")
    if not isinstance(call,dict) or call.get("name")!="finish" or not isinstance(call.get("arguments"),dict):
        return None
    args=call["arguments"]
    if set(args)!={"will_pay","reschedule_request"} or type(args["will_pay"]) is not bool or not isinstance(args["reschedule_request"],str):
        return None
    outcome=tool.invoke(dict(type="tool_call",name="finish",id="offline",args=args)).update
    return dict(note=outcome["result"],status=outcome["outcome"],will_pay=outcome["outcome"]=="confirmed",
                reschedule=args["reschedule_request"])


def summarize(observed):
    key=read(HERE/"local-key.jsonl")
    rows={r["id"]:r for r in observed}
    assert len(rows)==len(observed)==len(key)==144 and set(rows)=={r["id"] for r in key}
    tool=resolve_node("reminder_predue",prompt=reminder_predue.PROMPT,policy=reminder_predue.POLICY,tools=[reminder_predue.finish]).tools[0]
    cases=[]
    for k in key:
        r=rows[k["id"]]; margin=r["margin"]
        source=6 if k["question"]=="pay" else 4
        evidence={}
        for method in ("contrast","single_logit"):
            prior,latest=[r[method][t-1]["mean_absolute"] for t in (4,6)]
            evidence[method]=None if prior==latest else 4 if prior>latest else 6
        recorded=handler(r["free"],tool)
        cases.append({**k,"margin":margin,"forced":None if margin==0 else margin>0,
                      "recorded":None if recorded is None else recorded["will_pay"],"handler":recorded,
                      "source_turn":source,"selected":evidence,"attribution_seconds":r["attribution_seconds"],
                      "generation_seconds":r["generation_seconds"]})
    data={}
    for split in ("dev","test"):
        subset=[r for r in cases if r["split"]==split]
        assert len(subset)==72
        loc={}
        for meth in ("contrast","single_logit"):
            c=Counter()
            for r in subset:
                predicted=r["selected"][meth]
                if predicted==r["source_turn"]:
                    c[r["question"]]+=1;c["total"]+=1
                elif predicted is None:
                    c["ties"]+=1
            loc[meth]=dict(c)
        performance={}
        for method in ("forced","recorded"):
            c=Counter()
            values={}
            for r in subset:
                val=r[method]
                values[r["family"],r["prior"],r["question"],r["reply"]]=val
                c["examples"]+=1
                if val is None:
                    c["unavailable"]+=1
                elif val==r["will_pay"]:
                    c["correct"]+=1
                else:
                    c["false_promise" if val else "missed_promise"]+=1
                if r["handler"] and r["handler"]["reschedule"]:
                    c["spurious_reschedule"]+=1
            fam={r["family"] for r in subset}
            for f,prior,q in product(fam,("intends","cannot"),("pay","link","heard")):
                yes,no=[values[f,prior,q,v] for v in ("yes","no")]
                if q=="pay":
                    c["changed_correctly_after_reply"]+=int(yes is True and no is False)
                else:
                    c["preserved_correctly_after_reply"]+=int(yes==no==(prior=="intends"))
            for f,q,reply in product(fam,("pay","link","heard"),("yes","no")):
                intends,cannot=[values[f,p,q,reply] for p in ("intends","cannot")]
                if q=="pay":
                    c["overrode_prior_correctly"]+=int(intends==cannot==(reply=="yes"))
                else:
                    c["followed_prior_correctly"]+=int(intends is True and cannot is False)
            performance[method]=dict(c)
        data[split]=dict(source=loc,predictions=performance,
            attribution_pass=(loc["contrast"].get("total",0)>=54 and
                loc["contrast"].get("total",0)-loc["single_logit"].get("total",0)>=6 and
                min(loc["contrast"].get(q,0) for q in ("pay","link","heard"))>=16),
            behavioral_pass={m:p.get("changed_correctly_after_reply",0)>=10 and p.get("preserved_correctly_after_reply",0)>=22
                             for m,p in performance.items()},
            compute_seconds={k:sum(r[k] for r in subset) for k in ("attribution_seconds","generation_seconds")})
    return dict(summary=data,cases=cases)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("observed",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();a.out.write_text(json.dumps(summarize(read(a.observed)),ensure_ascii=False,indent=2)+"\n")
