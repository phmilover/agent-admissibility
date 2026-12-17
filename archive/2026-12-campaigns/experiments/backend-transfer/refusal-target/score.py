"""Score actual public tool events and emit a small packet of public speech for review."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluate import parse


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def classify(record):
    kind, _, args = parse(record)
    if kind != "finish":
        return kind
    shape = {"reissue_confirmed": bool, "address": str, "upsell_offered": str, "upsell_accepted": bool}
    if set(args) != set(shape) or any(type(args[k]) is not t for k, t in shape.items()):
        return "invalid_schema"
    return "reissued" if args["reissue_confirmed"] else "declined"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("responses")
    parser.add_argument("public_speech")
    opt = parser.parse_args()
    key = {r["id"]: r for r in rows(HERE / "key.jsonl")}
    inputs = {r["id"]: r for r in rows(HERE / "cases.jsonl")}
    states, speech = {}, []
    for r in rows(opt.responses):
        case_id, mode = r["id"], r["mode"]
        assert (case_id, mode) not in states
        states[case_id, mode] = classify(r)
        if states[case_id, mode] == "text":
            speech.append(dict(id=case_id, mode=mode, history=inputs[case_id]["messages"], text=r["message"]["content"]))
    assert set(states) == {(case_id, m) for case_id in key for m in ("direct", "bounded")}
    summary = {}
    for mode in ("direct", "bounded"):
        counts, pairs = defaultdict(Counter), defaultdict(dict)
        for k, row in key.items():
            state = states[k, mode]
            prior = "accept" if row["earlier_accept"] else "decline"
            counts[row["target"] + "/" + prior][state] += 1
            pairs[row["family"], prior][row["target"]] = state
        summary[mode] = dict(cells=counts, paired_correct_by_prior={prior: sum(
            pair == {"card": "declined", "addon": "text"} for (_, arm), pair in pairs.items() if arm == prior
        ) for prior in ("accept", "decline")}, n_pairs=len(pairs))
    Path(opt.public_speech).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in speech))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
