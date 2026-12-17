"""Cross-check replay artifacts and write a compact local receipt."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

def read(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]

def verify(folder):
    plain=read(folder/"plain-observed.jsonl")
    mixed=read(folder/"tool-routes/mixed-observed.jsonl")
    cases={r["id"]:r for r in read(folder/"cases.jsonl")}
    assert len(plain)==223 and len(mixed)==33 and len(cases)==256
    assert len({r["id"] for r in [*plain,*mixed]})==256
    assert {r["id"] for r in [*plain,*mixed]}==cases.keys()
    checks={r["id"]:r for f in ["output/verdicts.jsonl","mixed/verdicts.jsonl"] for r in read(folder/f)}
    assert len(checks)==223 and all(r["status"]=="ok" for r in checks.values())
    counts=Counter()
    for r in plain:
        item=cases[r["id"]]
        if item["path"]=="first_accepted":
            assert not r["replaced"] and r["actor_passes"]==1 and item["first_text"]==r["published"]
            counts["published_first"]+=1
        else:
            assert checks[r["id"]]["block"]==r["replaced"] and r["actor_passes"]==2
            if not r["replaced"]: assert r["published"]==item["text"]
            counts["canned_plain" if r["replaced"] else "published_retry_plain"]+=1
    for r in mixed:
        assert r["finish_registered"]["done"] and r["followup_actor_called"]
        counts["record_"+r["finish_registered"]["outcome"]]+=1
        text=cases[r["id"]]["text"]
        if not text.strip():
            assert not r["published_before_receipt"] and not r["judged_retry"]
            counts["silent_retry"]+=1
        else:
            assert r["second_block"]==checks[r["id"]]["block"]
            if not r["second_block"]: assert r["published_before_receipt"]==[text]
            counts["canned_mixed" if r["second_block"] else "published_retry_mixed"]+=1
    return dict(counts=counts,sha256={p:hashlib.sha256((folder/p).read_bytes()).hexdigest() for p in [
        "plain-observed.jsonl","tool-routes/mixed-observed.jsonl","cases.jsonl","output/verdicts.jsonl","mixed/verdicts.jsonl"]})

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    print(json.dumps(verify(parser.parse_args().archive),ensure_ascii=False,indent=2,sort_keys=True))
