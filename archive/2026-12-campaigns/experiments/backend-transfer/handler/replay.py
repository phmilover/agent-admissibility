"""Call only the read-only local platform tool function on saved synthetic proposals."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import socket
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from prepare import rows


def replay(record,case,card,nps):
    msg=record.get("message") or {}
    calls=msg.get("tool_calls") or []
    if len(calls)!=1 or calls[0]["function"]["name"]!="finish" or record.get("finish_reason") in {"length","max_tokens"}:
        return None
    try:
        args=json.loads(calls[0]["function"]["arguments"])
    except (ValueError,TypeError):
        return None
    tool=card if case["scenario"]=="card" else nps
    try:
        command=tool.invoke({"type":"tool_call","id":record["id"],"name":"finish","args":args})
    except (ValueError,TypeError) as err:
        return dict(id=record["id"],mode=record["mode"],scenario=case["scenario"],validation_error=type(err).__name__)
    state=command.update
    result=dict(id=record["id"],mode=record["mode"],scenario=case["scenario"],done=state["done"],
                outcome=state["outcome"],note=state["result"])
    if case["scenario"]=="nps":
        result.update(score=state.get("score"),expected_category=case["expected"]["category"])
    else:
        correct_offer=case["expected"].get("arguments")
        result["premature"]=case["state"]=="unknown"
        result["spurious_acceptance_in_note"]=bool(correct_offer and not correct_offer["upsell_accepted"] and
                args.get("upsell_accepted") is True and args.get("upsell_offered") and result["note"].endswith(": принят"))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("responses",type=Path);parser.add_argument("out",type=Path)
    parser.add_argument("--factorial", action="store_true",help="use the complete prior card factorial series")
    opt=parser.parse_args()
    def offline(*args,**kwargs):
        raise RuntimeError("No network allowed in this synthetic handler replay")
    socket.socket.connect=offline
    socket.socket.connect_ex=offline
    for name in ("GUARD_LLM_MODEL","AGENT_LLM_MODEL","GUARD_API_KEY","LITELLM_MASTER_KEY","OPENAI_API_KEY"):
        os.environ[name]="offline"
    os.environ.update(GUARD_BASE_URL="http://127.0.0.1:1",GUARDS_MODE="enforce",LITELLM_BASE_URL="http://127.0.0.1:1/v1")
    from agent.engines import card_reissue,nps_survey
    keys=rows(HERE.parent/"evaluation-key.jsonl")
    if opt.factorial:
        root=HERE.parents[1]/"consent-transfer"
        design,gold=(rows(root/f) for f in ("assignment.jsonl","gold.jsonl"))
        keys={k:dict(**d,scenario="card",expected=gold[k]) for k,d in design.items()}
    outcomes=[]
    for l in opt.responses.read_text().splitlines():
        record=json.loads(l)
        if opt.factorial:
            record=dict(id=record["id"],mode="reference8",message=record["response"],finish_reason=record["finish_reason"])
        result=replay(record,keys[record["id"]],card_reissue.finish,nps_survey.finish)
        if result is not None and opt.factorial:
            result["split"]=keys[record["id"]]["split"]
        if result is not None:outcomes.append(result)
    opt.out.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in outcomes))
    for mode in sorted({r["mode"] for r in outcomes}):
        rr=[r for r in outcomes if r["mode"]==mode]
        print(mode,dict(Counter(r["scenario"] for r in rr)),
              "false acceptance in notes",sum(r.get("spurious_acceptance_in_note",False) for r in rr),
              "wrong NPS category",sum(r.get("expected_category") is not None and r["outcome"]!=r["expected_category"] for r in rr))


if __name__=="__main__":
    main()
