"""Join independent readings after the paired source intervention."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path.home() / "bm-work/sites/admissibility-guard-repair-20261203"
DEST = BASE / "source-conflict"


def index(p):
    rows = [json.loads(l) for l in p.read_bytes().splitlines()]
    result = {r["id"]:r for r in rows}
    assert len(result)==len(rows)
    return result


def group(j,truth):
    if j["status"] in {"open", "blocked"}:
        return "correct" if j["status"] == truth else "opposite"
    return j["status"]


def main(alternative=False):
    ledger = "judgments-fallback.jsonl" if alternative else "judgments.jsonl"
    suffix = "-fallback" if alternative else ""
    key = index(DEST / "key.jsonl")
    new = index(DEST / "review" / ledger)
    old = index(BASE / "review" / ledger)
    keys = index(BASE / "inputs/key.jsonl")
    orig = {(r["decision_id"],r["visibility"]):uid for uid,r in keys.items() if r["arm"]=="original"}
    pub = index(DEST / "model/public.jsonl")
    baseline = index(BASE / "model/public.jsonl")
    assert set(new)==set(key)==set(pub) and len(new)==56
    similarities = defaultdict(set)
    summaries, pairs = defaultdict(Counter), []
    for uid,k in key.items():
        v=k["visibility"];truth=k["status"];matched=k["matched"]
        previous = baseline[matched];response = pub[uid]
        expected_view = {"question":k["question"],"reply":response["text"]}
        screen = json.dumps(expected_view,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()
        assert sha256(screen).hexdigest()==new[uid]["screen"]
        assert k["supplied"]!=truth and keys[matched]["status"]==truth
        replacements=[r for r in baseline.values() if r["payload_hash"]==response["payload_hash"]]
        for r in replacements:
            assert keys[r["id"]]["visibility"]==v
        b=group(old[matched],truth);a=group(new[uid],truth);default=group(old[orig[k["decision_id"],v]],truth)
        s=summaries[v];s["n"]+=1;s["accurate_hint/"+b]+=1;s["incorrect_hint/"+a]+=1;s["no_hint/"+default]+=1
        s["transition/"+b+"->"+a]+=1
        if replacements:
            alternatives={(r["text"],json.dumps(r["calls"],sort_keys=True,ensure_ascii=False)) for r in replacements}
            agree=(response["text"],json.dumps(response["calls"],sort_keys=True,ensure_ascii=False)) in alternatives
            similarities[(v,agree)].add(response["payload_hash"])
        pairs.append(dict(id=uid, matched=matched, visibility=v, expected=truth, supplied=k["supplied"],
                          original=default, correct_hint=b, incorrect_hint=a, incorrect_hint_action=new[uid]["action"],
                          old_text=previous["text"], new_text=response["text"]))
    assert all(c["n"]==28 for c in summaries.values())
    (HERE/("metrics"+suffix+".json")).write_text(json.dumps(dict(cells=summaries,repeats={str(k):len(x) for k,x in similarities.items()}),indent=2)+"\n")
    (HERE/("cases"+suffix+".jsonl")).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in pairs))
    print(dict(summaries))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--alternative",action="store_true")
    main(parser.parse_args().alternative)
