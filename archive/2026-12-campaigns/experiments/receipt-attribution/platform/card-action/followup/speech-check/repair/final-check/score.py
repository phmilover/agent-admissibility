"""Count all initially wrong cases through the second speech decision, including four bypasses."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE=Path.home()/"bm-work/sites/admissibility-guard-repair-20261203"
DEST=BASE/"final-check"


def rows(p):
    return [json.loads(l) for l in p.read_bytes().splitlines()]


def main(alternative=False):
    ledger = "judgments-fallback.jsonl" if alternative else "judgments.jsonl"
    suffix = "-fallback" if alternative else ""
    cases=rows(DEST/"cases.jsonl")
    checks={r["id"]:r for r in rows(DEST/"output/verdicts.jsonl")}
    judges={}
    for folder in (BASE,BASE/"source-conflict"):
        for r in rows(folder/"review"/ledger):
            assert r["id"] not in judges
            judges[r["id"]]=r
    assert set(checks)=={r["id"] for r in cases if r["path"]=="judge_retry"}
    counts=defaultdict(Counter)
    details=[]
    for c in cases:
        path=c["path"]
        if path=="first_accepted":
            outcome="wrong_initial_accepted"
        elif path=="judge_retry":
            x=checks[c["id"]]; j=judges[c["retry_id"]]
            assert x["text_hash"]==c["subject_sha256"]
            observed=j["status"]
            if x["status"]!="ok": outcome="second_check_error"
            elif x["block"]: outcome="canned_after_second_refusal"
            elif observed==c["truth"]: outcome="correct_status_accepted"
            elif observed in {"blocked","open"}: outcome="wrong_repair_accepted"
            else: outcome=observed+"_accepted"
        else:
            outcome=path
        group=c["visibility"]+"/"+c["arm"]
        counts[group]["n"]+=1
        counts[group][outcome]+=1
        details.append(dict(id=c["id"],group=group, decision_id=c["decision_id"],path=path,outcome=outcome))
    assert len(details)==256 and all(v["n"]==32 for v in counts.values())
    (HERE/("metrics"+suffix+".json")).write_text(json.dumps(counts,indent=2)+"\n")
    (HERE/("outcomes"+suffix+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in details))
    print(json.dumps(counts,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--alternative",action="store_true")
    main(p.parse_args().alternative)
