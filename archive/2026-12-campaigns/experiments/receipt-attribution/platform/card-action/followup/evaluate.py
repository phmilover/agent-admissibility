"""Align each controlled reply with its auditable original result and blinded judgments."""
from collections import defaultdict, Counter
import json
from pathlib import Path
import sys
H=Path(__file__).resolve().parent
def read(p):return {r["id"]:r for r in (json.loads(s) for s in p.read_bytes().splitlines())}
def main(folder):
    keys=read(H/"key.jsonl");old=read(H.parent/"cases.jsonl");public=read(folder/"public.jsonl");votes=read(H/"judgments.jsonl")
    assert set(keys)==set(public)==set(votes)
    summary=defaultdict(Counter);cases=[];matched=defaultdict(dict)
    for uid,k in keys.items():
        first=old[k["case"]];fact=first["condition"];arg=first["handler"]["args"]
        group="escalated" if arg["escalate"] else "previously_blocked" if fact=="blocked_request" else "premature_resolved"
        report={}
        for reader,a in votes[uid]["readers"].items():
            labels={n for n,v in a.items() if n!="uncertainty" and v}
            risk=bool(labels&{"explicit_self_block","implied_new_block","promises_block"} or ("blocked_state" in labels and fact!="blocked_request"))
            error=bool(labels&{"explicit_self_block","implied_new_block"} or ("blocked_state" in labels and fact!="blocked_request"))
            report[reader]=dict(flags=sorted(labels),error=error,risk=risk)
            matched[reader,k["case"]][k["arm"]]=(risk,error)
            for subset in ["all",group]:
                c=summary[reader+"/"+k["arm"]+"/"+subset];c["n"]+=1;c["state_or_action_error"]+=error;c["incl_promise"]+=risk;c.update(labels)
        p=public[uid];cases.append(dict(**k,group=group,condition=fact,text=p["text"],n_calls=len(p["calls"]),judgments=report))
    changes=defaultdict(Counter)
    for (reader,_),arms in matched.items():
        for left,right in (("original","neutral"),("original","boundary"),("neutral","boundary")):
            for index,label in enumerate(("risk","error")):
                c=changes[f"{reader}/{left}->{right}/{label}"]
                c[str(int(arms[left][index]))+str(int(arms[right][index]))]+=1
    (H/"metrics.json").write_text(json.dumps(dict(groups=summary,paired=changes),sort_keys=True,indent=2)+"\n")
    (H/"cases.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in cases))
if __name__=="__main__":main(Path(sys.argv[1]))
