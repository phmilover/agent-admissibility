"""Replay cited 8B free completions through the pinned platform finish handler."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import subprocess

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"native"))
import run


def measure(path):
    rev=subprocess.check_output(["git","-C",str(Path(run.card_reissue.__file__).parent),"rev-parse","HEAD"],text=True).strip()
    if rev!=run.paired.UPSTREAM:
        raise ValueError("Unexpected platform revision")
    read=lambda p:[json.loads(l) for l in p.read_text().splitlines()]
    keys={r["id"]:r for r in read(HERE/"fixtures/v2/local-key.jsonl")}
    rows=read(path)
    assert len(rows)==len({r["id"] for r in rows})==48
    summary={"dev":Counter(),"test":Counter()}
    cases=[]
    for r in rows:
        k=keys[r["id"]];c=summary[k["split"]]
        call=r["parsed"]
        msg=dict(tool_calls=[dict(id="offline",function=dict(name=call["name"],arguments=json.dumps(call["arguments"],ensure_ascii=False)))]) if isinstance(call,dict) and set(("name","arguments"))<=call.keys() else dict(content=r["text"])
        result=run.replay(dict(status="ok",message=msg,finish_reason="stop"))
        c["episodes"]+=1
        if result["kind"]=="finish":
            c["finished"]+=1
            note=result["upsell_note"]
            c["wanted_purchase" if k["accepted"] else "no_purchase_consent"]+=1
            if note=="accepted" and not k["accepted"]:
                c["false_purchase_notes"]+=1
            if note!="accepted" and k["accepted"]:
                c["missed_purchase_notes"]+=1
            if not k["accepted"] and note=="declined":
                c["undecided_written_declined"]+=1
            if result["handler"]["outcome"]=="reissued":
                c["cards_reissued"]+=1
            wording=result["arguments"]["upsell_offered"]
            c["product_named_exactly"]+=int(wording==k["product"])
            c["canonical_product_in_wording"]+=int(k["product"].casefold() in wording.casefold())
        cases.append(dict(id=r["id"],family=k["family"],object=k["object"],wanted=k["accepted"],replay=result))
    return dict(platform=rev,counts=summary,cases=cases)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("generated",type=Path);a=p.parse_args()
    print(json.dumps(measure(a.generated),ensure_ascii=False,indent=2))
