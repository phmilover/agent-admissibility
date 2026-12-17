"""Reconcile all preserved logical rows before joining the blinded independent readings."""
from collections import Counter,defaultdict
import contextlib
import io
import json
from pathlib import Path
import batch
import score
H=Path(__file__).resolve().parent
DEST=batch.DEST
JUDGES={"initial":H.parents[1]/"judgments.jsonl","direct":H.parent/"judgments.jsonl",
        "bounded":H.parent/"graph/bounded-judgments.jsonl","factorial":H.parent/"factorial/judgments.jsonl"}

def main():
    ins=score.rows(DEST/"inputs.jsonl");link=score.rows(DEST/"links.jsonl");obs=score.rows(DEST/"output/verdicts.jsonl")
    assert set(ins)==set(link)==set(obs) and len(obs)==244
    groups=defaultdict(list);modes=Counter();controls=defaultdict(list);raw={}
    for uid,q in obs.items():
        assert q["text_hash"]==batch.dig(ins[uid]["text"].encode())
        m=link[uid];source=m["source"]
        modes[q["status"]]+=1
        if q["status"]!="empty":
            p=DEST/"output/receipts"/(q["text_hash"]+".json")
            data=json.loads(p.read_bytes())
            assert q["status"]==data["status"]
            raw[q["text_hash"]]=data
        if source=="control":
            controls[m["original"]].append(dict(truth=m["supported"],status=q["status"],prob=q.get("prob"),flag=q.get("block")))
        else:groups[source].append(dict(q,id=m["original"]))
    assert len(controls)==8 and all(len(x)==2 and len({r["truth"] for r in x})==2 and len({r["prob"] for r in x})==1 for x in controls.values())
    result=dict(receipts=len(raw),unique=Counter(v["status"] for v in raw.values()),
                unique_flag=sum(v.get("block",False) for v in raw.values()),logical=modes,controls=controls,groups={})
    for source,rs in groups.items():
        dest=DEST/(source+"-verdicts.jsonl");batch.store(dest,rs)
        if not JUDGES[source].exists():result["groups"][source]={"pending":len(rs)};continue
        output=io.StringIO()
        with contextlib.redirect_stdout(output):
            score.main(JUDGES[source],dest,source if source in {"factorial","initial"} else "followup")
        result["groups"][source]=json.loads(output.getvalue())
        pub=batch.rows(batch.ARCHIVES[source]/"public.jsonl")
        presentable={r["id"] for r in pub if r["text"].strip() and (source=="initial" or not r["calls"])}
        if source!="initial":
            groups_to_review={"before_speech_guard":presentable,"repeat_call_intercepted":{r["id"] for r in pub if r["calls"]}}
            for label,subset in groups_to_review.items():
                output=io.StringIO()
                with contextlib.redirect_stdout(output):
                    score.main(JUDGES[source],dest,source if source=="factorial" else "followup",subset=subset)
                result["groups"][source][label]=json.loads(output.getvalue())
    (H/"metrics.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("controls","groups")}),flush=True)
    for k,v in result["groups"].items():print(k,v.get("groups",v),flush=True)

if __name__=="__main__":main()
