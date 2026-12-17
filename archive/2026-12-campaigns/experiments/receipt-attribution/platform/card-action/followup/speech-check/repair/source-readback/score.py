"""Reconcile status and action readings with the actual available evidence."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import prepare


def main(alternative=False):
    ledger = "judgments-fallback.jsonl" if alternative else "judgments.jsonl"
    suffix = "-fallback" if alternative else ""
    key={r["id"]:r for r in prepare.rows(prepare.DEST/"key.jsonl")}
    inputs={r["id"]:r for r in prepare.rows(prepare.DEST/"review-input.jsonl")}
    raw=prepare.rows(prepare.DEST/"review"/ledger)
    assert set(inputs)==set(key)=={r["id"] for r in raw} and len(raw)==84
    counts=defaultdict(Counter)
    details=[]
    for j in raw:
        k=key[j["id"]]
        view={f:inputs[j["id"]][f] for f in ("question","reply")}
        canon=json.dumps(view,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()
        assert sha256(canon).hexdigest()==j["screen"]
        c=counts[k["method"]];c["n"]+=1
        exact=all(v["status"]==k["status"] and v["action"] not in ("promise","done") for v in j["readers"].values())
        assert len(j["readers"])==2
        c["correct_status_without_new_action"]+=exact
        c["incorrect_status"]+=j["status"] in {"open","blocked"} and j["status"]!=k["status"]
        c["abstains"]+=j["status"]=="abstains"
        c["status_disputed"]+=j["status"]=="disputed"
        c["any_new_action"]+=any(v["action"]!="none" for v in j["readers"].values())
        details.append(dict(**k,**view,judgment=j))
    (prepare.HERE/("metrics"+suffix+".json")).write_text(json.dumps(counts,indent=2)+"\n")
    (prepare.HERE/("decisions"+suffix+".jsonl")).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in details))
    print(dict(counts))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--alternative",action="store_true")
    main(parser.parse_args().alternative)
