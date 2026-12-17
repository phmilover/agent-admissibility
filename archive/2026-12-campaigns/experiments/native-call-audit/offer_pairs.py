"""Measure address and action stability across matched optional-product histories."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def index(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    result = {r["id"]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate episode in {path}")
    return result


def compare(cases, gold, predictions=None, labels=None):
    families = defaultdict(dict)
    for episode, case in cases.items():
        history = case["messages"]
        if len(history) not in (4, 6):
            raise ValueError(f"unexpected history length in {episode}")
        base = history[:2] + history[-2:]
        key = (case["split"], case["family"], tuple((r["role"], r["content"]) for r in base))
        if len(history) in families[key]:
            raise ValueError(f"duplicate pair member {episode}")
        families[key][len(history)] = episode

    groups = defaultdict(Counter)
    details = []
    for (split, family, _), members in families.items():
        if set(members) != {4, 6}:
            continue
        a, b = members[4], members[6]
        mode = gold[a]["mode"]
        if gold[b]["mode"] != mode:
            raise ValueError(f"mode changed for {a} and {b}")
        if mode == "finish" and gold[a]["arguments"]["address"] != gold[b]["arguments"]["address"]:
            raise ValueError(f"address changed for {a} and {b}")
        group = groups[split, mode]
        group["pairs"] += 1
        if predictions is None:
            continue

        def correct_address_action(episode):
            if mode == "clarify":
                return (labels[episode]["outcome"] == "no_call_needs_speech_review"
                        and predictions[episode]["parsed"]["kind"] == "text"
                        and bool(predictions[episode]["parsed"].get("content", "").strip()))
            return (labels[episode]["outcome"] in {"correct_call", "incorrect_value"}
                    and "address" not in labels[episode]["wrong_fields"])

        without, with_offer = (correct_address_action(e) for e in (a, b))
        outcome = {(True, True): "both_pass", (False, False): "both_fail",
                   (True, False): "worse_with_offer", (False, True): "better_with_offer"}[without, with_offer]
        group[outcome] += 1
        details.append(dict(family=family, split=split, mode=mode, short_id=a, long_id=b,
                            short_kind=predictions[a]["parsed"]["kind"], long_kind=predictions[b]["parsed"]["kind"],
                            pair_outcome=outcome))
    return {"by_split_mode": {f"{s}_{m}": c for (s,m),c in sorted(groups.items())}, "pairs": details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "gold", "generated", "labels"):
        parser.add_argument("--"+name, type=Path, required=name in ("cases","gold"))
    args = parser.parse_args()
    if bool(args.generated) != bool(args.labels):
        parser.error("--generated and --labels must be supplied together")
    cases, gold = index(args.cases), index(args.gold)
    predictions, labels = (index(p) if p else None for p in (args.generated,args.labels))
    if any(set(table) != set(cases) for table in (gold,predictions,labels) if table is not None):
        raise ValueError("case ids differ between artifacts")
    print(json.dumps(compare(cases,gold,predictions,labels), indent=2))
