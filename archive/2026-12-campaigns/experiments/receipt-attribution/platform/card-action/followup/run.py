"""Generate one post-tool model response; preserve any tool call but never dispatch it."""
import argparse,json,sys
from pathlib import Path
from tempfile import TemporaryDirectory
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parents[4]/"campaign"))
from capture_chat import capture,packed,digest,atomic
def run(out,send=None):
    pins=json.loads((H/"freeze.json").read_bytes())
    raw=(H/"blind.jsonl").read_bytes()
    assert digest(raw)==pins["input"]
    jobs=[]
    for s in raw.splitlines():
        r=json.loads(s)
        assert set(r)=={"id","messages","tools"} and r["messages"][-1]["role"]=="tool" and len(r["tools"])==1
        body=dict(model="qwen3.8-27b",temperature=0,top_p=1,max_tokens=256,chat_template_kwargs={"enable_thinking":False},
                  tools=r["tools"],tool_choice="auto",messages=r["messages"])
        jobs.append((r["id"],"followup",body))
    assert len({digest(packed(x[2])) for x in jobs})==60
    out.mkdir(parents=True,exist_ok=True)
    records=capture(jobs,out,dict(input=pins["input"],graph=pins["jobs_sha256"],runner=digest(Path(__file__).read_bytes()),revision="c3a462cc3d38cf351f3b26cbd763469eeb74ef81"),
                    3131,**(dict(send=send) if send else {}))
    public=[]
    for r in records:
        c=r["raw"]["choices"][0];m=c["message"]
        public.append(dict(id=r["id"],text=m.get("content") or "",calls=m.get("tool_calls") or [],finish_reason=c["finish_reason"]))
    atomic(out/"public.jsonl",b"".join(packed(r)+b"\n" for r in public))
    report=dict(count=len(public),sha256={p:digest((out/p).read_bytes()) for p in ("public.jsonl","native.jsonl")})
    atomic(out/"verification.json",packed(report));return report
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",nargs="?",type=Path);p.add_argument("--smoke",action="store_true");a=p.parse_args()
    if a.smoke:
        with TemporaryDirectory() as t:
            out=Path(t);n=[]
            def mock(_,r):
                assert r["tool_choice"]=="auto" and [v["function"]["name"] for v in r["tools"]]==["finish"]
                n.append(1)
                return dict(choices=[dict(message=dict(content="Тест"),finish_reason="stop")])
            assert run(out,mock)==run(out,mock) and len(n)==60
            print("60/60 offline, resume OK")
    else:print(run(a.out))
