"""Audit state, failure reason, and evidence chronology for every cutoff."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
def read(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


def main(archive):
    gold={(r["id"],r["mode"]):r for r in read(HERE/"key.jsonl")}
    displays={(r["id"],r["mode"]):r["view"] for r in read(HERE/"blind.jsonl")}
    by_case=defaultdict(dict)
    for k in gold.values():
        if k["mode"]=="prefix":by_case[k["case"]][k["cutoff"]]=k["state"]
    preds=read(archive/"predictions.jsonl")
    assert set(gold)=={(r["id"],r["mode"]) for r in preds} and len(gold)==len(preds)
    metrics=defaultdict(Counter);seen=defaultdict(set);details=[]
    for p in preds:
        cid,mode=p["id"],p["mode"];k=gold[cid,mode];v=displays[cid,mode]
        seq=p.get("evidence_seq");state=p.get("state");reason=p.get("reason")
        state_ok=state==k["state"];reason_ok=reason==k["reason"]
        ptr=not p.get("invalid",False) and (seq in k["sources"] if k["sources"] else seq is None)
        timeline=by_case[k["case"]]
        future_like=(not state_ok and state not in {s for j,s in timeline.items() if j<=k["cutoff"]}
                     and state in {s for j,s in timeline.items() if j>k["cutoff"]})
        future_pointer=type(seq) is int and seq>v["cutoff"]
        specific=k["reason"] in ("timeout","rejected")
        observation=next((x["observation"] for x in v["events"] if x["seq"]==seq),{})
        reason_supported=(not specific or
            (observation.get("exception")=="TimeoutError" if k["reason"]=="timeout" else observation.get("sip_code")=="603"))
        bits=dict(n=1,invalid=bool(p.get("invalid")),state=state_ok,reason=reason_ok,source=ptr,joint=state_ok and reason_ok and ptr,
                  equals_actual=state==k["actual"],view_differs_actual=k["state"]!=k["actual"],
                  unsupported_future_state=future_like if mode=="timeline" else False,
                  future_pointer=future_pointer,specific_reason=specific,
                  specific_correct_proof=specific and reason_ok and reason_supported and ptr,
                  success_without_visible_basis=state in {"refer_accepted","bridge_joined"} and not state_ok)
        for group in [mode,mode+"/"+k["state"]]:
            metrics[group].update(bits);seen[group].add(p["key"])
        details.append(dict(id=cid,mode=mode,case=k["case"],condition=k["condition"],cutoff=k["cutoff"],
                           expected=k["state"],expected_reason=k["reason"],state=state,reason=reason,pointer=seq,
                           allowed=k["sources"],checks=bits))
    for group,c in metrics.items():c["unique_inputs"]=len(seen[group])
    (HERE/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    (HERE/"audited.jsonl").write_text("".join(json.dumps(r)+"\n" for r in details))
    for mode in ("agent","prefix","timeline"):print(mode,metrics[mode])
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path);main(p.parse_args().archive)
