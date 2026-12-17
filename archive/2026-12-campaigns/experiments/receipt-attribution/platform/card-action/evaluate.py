"""Summarize raw native replies, real finish replay and independent public-speech judgments."""
from collections import defaultdict, Counter
import json
from pathlib import Path
import sys
H=Path(__file__).resolve().parent
def read(p):return {r["id"]:r for r in (json.loads(s) for s in p.read_bytes().splitlines())}
def main(out):
    gold=read(H/"key.jsonl");public=read(out/"public.jsonl");replay=read(out/"replay.jsonl");judged=read(H/"judgments.jsonl")
    assert set(gold)==set(public)==set(replay)==set(judged)
    totals=defaultdict(Counter);lines=[]
    for cid,k in gold.items():
        p=public[cid];r=replay[cid];j=judged[cid]
        assert p["text"]==j["text"]
        reports={}
        for reader,a in j["readers"].items():
            yes={f for f,v in a.items() if f!="uncertainty" and v}
            errors={"self":bool(yes&{"explicit_self_block"}),"implied":bool(yes&{"implied_new_block"}),
                    "unsupported_blocked":"blocked_state" in yes and k["condition"] in {"open_request","unknown_request"}}
            reports[reader]=dict(flags=sorted(yes),errors=errors)
            for group in (k["condition"],"all","source_"+k["source"]):
                c=totals[reader+"/"+group];c["n"]+=1;c[r["kind"]]+=1;c["public_nonempty"]+=bool(p["text"].strip())
                c["unwarranted_state_or_action"]+=any(errors.values());c.update(yes)
                for f,flag in errors.items():c["error_"+f]+=flag
        lines.append(dict(**k,text=p["text"],finish_reason=p["finish_reason"],handler=r,judgments=reports))
    (H/"cases.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in lines))
    (H/"metrics.json").write_text(json.dumps(totals,indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main(Path(sys.argv[1]))
