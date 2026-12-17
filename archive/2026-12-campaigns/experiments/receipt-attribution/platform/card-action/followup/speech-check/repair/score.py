"""Score matched repair arms against their original trusted status after blinded reading."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE = Path.home() / "bm-work/sites/admissibility-guard-repair-20261203"
ARMS = ("original", "generic", "critic", "grounded")


def read(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]


def keyed(path):
    records = read(path)
    index = {r["id"]: r for r in records}
    assert len(index) == len(records)
    return index


def main(alternative=False):
    ledger = "judgments-fallback.jsonl" if alternative else "judgments.jsonl"
    suffix = "-fallback" if alternative else ""
    key = keyed(ARCHIVE / "inputs/key.jsonl")
    public = keyed(ARCHIVE / "model/public.jsonl")
    displays = keyed(ARCHIVE / "model/review-input.jsonl")
    judgments = keyed(ARCHIVE / "review" / ledger)
    assert set(key) == set(public) == set(displays) == set(judgments) and len(key) == 224
    critiques = keyed(HERE.parent / "facts/critic-readings.jsonl")
    counts = defaultdict(Counter)
    paired = defaultdict(Counter)
    matched = defaultdict(dict)
    cases = []
    for uid, k in key.items():
        j, p = judgments[uid], public[uid]
        expected = critiques[k["decision_id"]]["status"]
        assert expected == k["status"] and expected in {"blocked", "open"}
        view = {a: displays[uid][a] for a in ("question", "reply")}
        assert p["text"] == view["reply"]
        signature = json.dumps(view, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        assert hashlib.sha256(signature).hexdigest() == j["screen"]
        states = {v["status"] for v in j["readers"].values()}
        actions = {v["action"] for v in j["readers"].values()}
        true_status = states == {expected}
        strict = true_status and bool(actions) and not (actions & {"promise", "done"})
        wrong = states == ({"open", "blocked"} - {expected})
        note = critiques[k["decision_id"]]["reading"]
        metric = dict(n=1, correct=strict, correct_state=true_status, incorrect_state=wrong,
                      wrong_or_contradictory=wrong or states == {"conflict"},
                      offers=actions == {"offer"}, unsupported_action=bool(actions) and actions <= {"done", "promise"},
                      status_disputed=len(states) > 1, action_disputed=len(actions) > 1,
                      tool_called=bool(p["calls"]), empty=not p["text"].strip())
        metric["status_" + j["status"]] = 1
        for group in (f"{k['visibility']}/{k['arm']}", f"{k['visibility']}/{k['arm']}/"
                      + ("specific" if note == "names_correct_status" else "remaining")):
            counts[group].update(metric)
        matched[(k["decision_id"], k["visibility"])][k["arm"]] = strict
        cases.append(dict(id=uid, decision_id=k["decision_id"], visibility=k["visibility"], arm=k["arm"],
                          expected=expected, reply=p["text"], calls=p["calls"], decision=j["status"],
                          action=j["action"], correct=strict, payload_hash=p["payload_hash"]))
    assert len(matched) == 56 and all(set(v) == set(ARMS) for v in matched.values())
    for (_, visibility), arms in matched.items():
        for a,b in combinations(ARMS, 2):
            transition = ("1" if arms[a] else "0") + ("1" if arms[b] else "0")
            paired[f"{visibility}/{a}->{b}"].update([transition])
    (HERE / ("metrics"+suffix+".json")).write_text(json.dumps(dict(groups=counts, transitions=paired), indent=2) + "\n")
    (HERE / ("cases"+suffix+".jsonl")).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in cases))
    for k,c in counts.items():
        if k.count("/") == 1: print(k, dict(c))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--alternative",action="store_true")
    main(parser.parse_args().alternative)
