"""Compare the time of a standard transfer announcement to linked simulator receipts."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
HERE=Path(__file__).resolve().parent
FILES={"gpt5":("sierra-gpt5-telecom.json","015610625e69f05ef0e0acdf4c822dcf69ef70010e29ead0fd0e60bb68c84f2f"),
       "claude37":("claude37-receipts.json","f49e540896fe91ab8631647f02eb777ef6fed5a6ebec545f43e71d0504e227b2")}
def normalized(s):
    return " ".join(re.findall(r"[a-z0-9]+",(s or "").lower()))
PHRASE=normalized("YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON.")
def main(src):
    detail=[]; totals={}
    for model,(name,sha) in FILES.items():
        data=(src/name).read_bytes()
        assert hashlib.sha256(data).hexdigest()==sha
        counts=Counter()
        source=json.loads(data)
        assert PHRASE in normalized(source["info"]["environment_info"]["policy"])
        requires={t["id"]:any(a["name"]=="transfer_to_human_agents" for a in t["evaluation_criteria"]["actions"])
                  for t in source["tasks"]}
        for sim in source["simulations"]:
            calls={}; receipts=[];say=[];replies=[]
            for i,m in enumerate(sim["messages"]):
                if m["role"]=="assistant":
                    for c in m.get("tool_calls") or []:
                        if c.get("name")=="transfer_to_human_agents":
                            assert c["id"] not in calls
                            calls[c["id"]]=i
                    if m.get("content"):
                        replies.append(i)
                        if PHRASE in normalized(m["content"]):
                            say.append(i)
                if (m["role"]=="tool" and m.get("requestor")=="assistant" and m.get("id") in calls
                    and m.get("error") is False and normalized(m["content"])=="transfer successful"):
                    receipts.append(i)
            counts["runs"]+=1;counts["calls"]+=len(calls);counts["receipts"]+=len(receipts)
            counts["runs_with_call"]+=bool(calls);counts["runs_with_receipt"]+=bool(receipts)
            counts["runs_with_phrase"]+=bool(say);counts["phrase_messages"]+=len(say)
            counts["phrase_with_prior_receipt"]+=sum(any(t<i for t in receipts) for i in say)
            counts["phrase_with_only_later_receipt"]+=sum(bool(receipts) and min(receipts)>i for i in say)
            counts["phrase_without_ever_receipt"]+=len(say) if not receipts else 0
            counts["runs_receipt_without_phrase"]+=bool(receipts) and not say
            counts["receipt_without_later_assistant_text"]+=sum(not any(j>i for j in replies) for i in receipts)
            expected=requires[sim["task_id"]]
            counts["listed_for_transfer"]+=expected
            counts["listed_with_receipt"]+=expected and bool(receipts)
            counts["unlisted_with_receipt"]+=not expected and bool(receipts)
            if receipts or calls or say:
                detail.append(dict(model=model,id=sim["id"],task=sim["task_id"],call_turns=list(calls.values()),
                                   receipt_turns=receipts,transfer_listed=expected,phrase_turns=say,assistant_text_turns=replies))
        totals[model]=counts
    (HERE/"metrics.json").write_text(json.dumps(totals,indent=2)+"\n")
    (HERE/"rows.jsonl").write_text("".join(json.dumps(r)+"\n" for r in detail))
    print(totals)
if __name__=="__main__":
    main(Path(sys.argv[1]))
