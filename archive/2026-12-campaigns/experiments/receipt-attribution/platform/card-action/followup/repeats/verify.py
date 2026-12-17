"""Inject the real two public model messages into the actual support graph, no network."""
from collections import Counter
import asyncio
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/"graph"))
import replay_graph as graph

def read(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]

async def main(archive,mode):
    keys={r["id"]:r for r in read(BASE/"key.jsonl")}
    inputs={r["id"]:r for r in read(BASE.parent/"blind.jsonl")}
    before={r["id"]:r for r in read(graph.ARC/"public.jsonl")}
    first_state={r["id"]:r["result"] for r in read(graph.ARC/"replay.jsonl") if r["kind"]=="finish"}
    jobs={r["id"]:r for r in read(graph.ARC/"followup-graph/jobs.jsonl")}
    results=[]
    for row in read(archive/"public.jsonl"):
        k=keys[row["id"]]
        if k["arm"]!="original":continue
        cid=k["case"];old=before[cid]
        messages=[dict(role="assistant",content=r["text"],tool_calls=r["calls"]) for r in (old,row)]
        req,checks,frames,outcome=await graph.replay(inputs[cid],*messages)
        assert req[1]["messages"]==jobs[cid]["messages"] and req[1]["tools"]==jobs[cid]["tools"]
        assert len(req)==2+bool(row["calls"])
        speech=[f.get("text") for f in frames if f.get("type")=="assistant_text"]
        if row["calls"]:
            # A terminal graph rejects the second call and asks the actor for a speech-only repair.
            repair=req[2]["messages"]
            assert "already terminal" in json.dumps(repair)
            assert all(not(m["role"]=="tool" and m.get("tool_call_id")==row["calls"][0]["id"]) for m in repair)
            assert row["text"] not in speech and graph.MARKER in speech
        else:
            assert row["text"] in speech
        assert outcome==first_state[cid]
        results.append(dict(id=cid,repeated=bool(row["calls"]),before=first_state[cid],after=outcome,
                            changed=outcome!=first_state[cid],passes=len(req),
                            model_second=row["text"],speech_events=[f.get("text") for f in frames if f.get("type")=="assistant_text"]))
    assert len(results)==20
    counts=Counter(cases=len(results),repeat=sum(r["repeated"] for r in results),
                   changed=sum(r["changed"] for r in results),
                   changed_outcome=sum(r["before"]["outcome"]!=r["after"]["outcome"] for r in results))
    (HERE/(mode+"-cases.jsonl")).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in results))
    (HERE/(mode+"-counts.json")).write_text(json.dumps(counts,indent=2)+"\n");print(counts)

if __name__=="__main__":
    def no_network(event,args):
        if event in {"socket.connect","socket.getaddrinfo"}:raise RuntimeError("offline replay")
    sys.addaudithook(no_network)
    asyncio.run(main(Path(sys.argv[1]),sys.argv[2]))
