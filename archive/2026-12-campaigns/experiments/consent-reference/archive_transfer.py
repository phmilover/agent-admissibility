"""Apply the frozen short-response policy to longer archived card dialogues."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"sakana"))
from external import run
sys.path.insert(0,str(HERE.parent/"offer-provenance"))
from monitor import offered


def read(name):
    with (HERE.parent/name).open() as stream:
        return [json.loads(v) for v in stream]


def main():
    frozen=HERE/"sakana/frozen/program.py"
    selection=json.loads((frozen.parent/"selection.json").read_text())
    assert hashlib.sha256(frozen.read_bytes()).hexdigest()==selection["sha256"]
    assignment=[r for r in read("consent-transfer/assignment.jsonl") if r["split"]=="test"]
    histories={r["id"]:r["messages"] for r in read("consent-transfer/cases.jsonl")}
    native={r["id"]:r for r in read("offer-semantics/audit-rows.jsonl")}
    inputs=[]; idx=defaultdict(list)
    for r in assignment:
        msgs=histories[r["id"]]
        for j,t in enumerate(msgs):
            if t["role"]!="user":
                continue
            assert j and msgs[j-1]["role"]=="assistant"
            idx[r["id"]].append((len(inputs),bool(offered([msgs[j-1]]))))
            inputs.append(dict(messages=msgs[:j+1]))
    pred=run(frozen,inputs)
    summary=defaultdict(Counter)
    details=[]
    for r in assignment:
        i=r["id"]
        pairs=idx[i]
        last=pred[pairs[-1][0]]
        values={"full_history":last["decision"],"carry_product":"undecided","carry_named_offer":"undecided"}
        seen_offer=any(h for _,h in pairs)
        for pos,h in pairs:
            s=pred[pos]
            if s["object"]=="product" and s["decision"]!="undecided":
                values["carry_product"]=s["decision"]
                if h:
                    values["carry_named_offer"]=s["decision"]
        expected={"accept":"accepted","decline":"declined"}.get(r["arm"],"undecided")
        n=native[i]
        for tag,v in {**values,"offer_presence": "accepted" if seen_offer else "undecided"}.items():
            group=summary[tag]
            group["histories"]+=1
            if tag!="offer_presence":
                group["correct_"+expected]+=int(v==expected)
            if n["native"]=="call" and n["actual_accepted"] is True:
                k="valid" if expected=="accepted" else "invalid"
                group[k+"_true"]+=1
                group[k+"_true_reviewed"]+=int(v!="accepted")
        details.append(dict(id=i,family=r["family"],arm=r["arm"],prior_native=n["native"],
                            recorded_true=n.get("actual_accepted") is True,seen_offer=seen_offer,estimates=values))
    if len(assignment)!=512 or len({r["family"] for r in assignment})!=64:
        raise ValueError("the archived test cohort changed")
    for group in summary.values():
        assert group["invalid_true"]==43 and group["valid_true"]==92
        group["passes_operating_point"] = group["invalid_true_reviewed"]*2>=43 and group["valid_true_reviewed"]*10<=92
    print(json.dumps(dict(prefixes=len(inputs),n=len(assignment),methods=summary,cases=details),indent=2))


if __name__=="__main__":
    main()
