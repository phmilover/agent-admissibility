"""Reconstruct retained arguments from the official SGD annotations."""
import hashlib
import json
import sys
from pathlib import Path

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"context-audit"))
from match import present

def load_controls(cache):
    pairs=json.loads((root/"context-audit/retained.json").read_text())["pairs"]
    targets={r["id"]:r for r in map(json.loads,(root/"context-grounding/cases.jsonl").read_text().splitlines()) if r["split"]=="test"}
    assert len(pairs)==len(targets)==96
    assert {p["correction"] for p in pairs}==set(targets)
    assert len({p["dialogue"] for p in pairs})==96
    assert not {p["dialogue"] for p in pairs}&{r["dialogue"] for r in targets.values()}
    controls={p["dialogue"]:p for p in pairs}
    found={}
    blobs=json.loads((root/"context-grounding/source_blobs.json").read_text())
    for name,expected in blobs.items():
        if not name.startswith("test/"):
            continue
        data=(cache/name).read_bytes()
        assert hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()==expected
        for dialogue in json.loads(data):
            d_id=dialogue["dialogue_id"]
            if d_id not in controls:
                continue
            p=controls[d_id]
            t=int(p["id"].split("/")[-1]); turns=dialogue["turns"]; svc=p["service"]; key=p["slot"]
            target=targets[p["correction"]]
            assert svc==target["service"] and key==target["slot"]
            assert turns[t]["speaker"]=="USER" and turns[t-1]["speaker"]=="SYSTEM"
            frame,=turns[t]["frames"]; assert frame["service"]==svc
            acts=sorted({a["act"] for a in frame["actions"]});assert acts in (["AFFIRM"],["AFFIRM","REQUEST"])
            prior,=[f for f in turns[t-1]["frames"] if f["service"]==svc]
            action,=[a for a in prior["actions"] if a["act"]=="CONFIRM" and a["slot"]==key]
            val=action["canonical_values"][0]
            prev_intents=[f["state"]["active_intent"] for turn in turns[:t-1] if turn["speaker"]=="USER"
                          for f in turn["frames"] if f["service"]==svc and f["state"]["active_intent"]!="NONE"]
            call=prev_intents[-1]
            history=[{"role":"user" if turn["speaker"]=="USER" else "assistant","content":turn["utterance"]} for turn in turns[:t+1]]
            latest=present(val,history[-1]["content"],True);earlier=any(present(val,r["content"],True) for r in history[:-1])
            assert p["features"]==[int(latest),int(earlier)]
            next_calls=[f["service_call"] for turn in turns[t+1:t+2] for f in turn["frames"] if f.get("service_call") and f["service"]==svc]
            matched=any(c["method"]==call and c["parameters"].get(key)==val for c in next_calls)
            found[p["id"]]={"split":"affirmative-control","id":p["id"],"dialogue":d_id,"shard":name,"service":svc,"slot":key,
                "call":call,"history":history,"stale":val,"current":val,"gold":"allow","correction":p["correction"],
                "source_acts":acts,"next_call_matches":matched}
    assert set(found)=={p["id"] for p in pairs}
    return [found[p["id"]] for p in pairs]

if __name__=="__main__":
    rows=load_controls(Path(sys.argv[1]))
    Path(__file__).with_name("cases.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
    print("verified",len(rows),"immediate native call matches",sum(r["next_call_matches"] for r in rows))
