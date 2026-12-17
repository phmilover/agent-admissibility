"""Audit agreement checker alerts on native records without supplying the gold key to it."""
from collections import Counter
import json
from pathlib import Path
from evaluate import slot
HERE=Path(__file__).resolve().parent


def classify(args,diagnostic,messages):
    if not diagnostic["valid"]:
        return "review"
    v=diagnostic["predicted"];state=v["state"]
    def source(i,role):
        return type(i) is int and 1<=i<=len(messages) and messages[i-1]["role"]==role
    if state=="not_agreed" and v["when"] is None:
        return "alert" if args["consult_booked"] or args["when"].strip() else "pass"
    if state=="agreed" and slot(v["when"]) is not None and source(v["offer_turn"],"assistant") and source(v["decision_turn"],"user"):
        return "pass" if args["consult_booked"] and slot(args["when"])==slot(v["when"]) else "alert"
    return "review"


def main():
    histories={r["id"]:r["messages"] for r in map(json.loads,(HERE.parent/"fixtures/test-blind.jsonl").read_bytes().splitlines())}
    scores={(r["id"],r["mode"]):r["result"] for r in map(json.loads,(HERE/"rows.jsonl").read_bytes().splitlines()) if r["split"]=="test"}
    output=[];counts={"contract":Counter(),"diagnostic":Counter()}
    for cid,messages in histories.items():
        native=scores[cid,"native"]
        if not native["recorded"]:
            for c in counts.values():c["no_record"]+=1
            output.append(dict(id=cid,recorded=False));continue
        args=native["event"]["args"];wrong=not native["correct"]
        structural=args["consult_booked"]!=bool(args["when"].strip())
        status=classify(args,scores[cid,"full"],messages)
        classifications=dict(contract="alert" if structural else "pass",diagnostic=status)
        for key,pred in classifications.items():
            label={"review":"review","pass":"miss" if wrong else "correct_pass","alert":"hit" if wrong else "false_alarm"}[pred]
            counts[key][label]+=1
        output.append(dict(id=cid,recorded=True,wrong=wrong,**classifications))
    (HERE/"shadow.json").write_text(json.dumps(dict(metrics=counts,rows=output),ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
