"""Join sealed blind reviews with prior single-reader labels and report denominators."""

import argparse, collections, hashlib, json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("folder", type=Path)
p.add_argument("out", type=Path)
args = p.parse_args()


def rows(path):
    return {r["id"]: r for r in map(json.loads, path.open())}


base = args.folder
reviews = rows(base / "review/review.jsonl")
keys = rows(base / "selection-key.jsonl")
assert set(reviews) == set(keys)
counts = collections.Counter()
by = {}
differences = []
positions = collections.Counter()
for ident, k in keys.items():
    r = reviews[ident]
    g = k["selection"]
    item = by.setdefault(
        g, {"histories": 0, "requests": collections.Counter(), "state_pairs": 0}
    )
    item["histories"] += 1
    item["requests"][r["request"]] += 1
    item["state_pairs"] += r["state_pair"]
    source = k["spoken_to_source_turn"]
    if g == "prior_request_screen":
        orig = k["prior"]["request_reading"]
        old = orig == "explicit_request"
        new = r["request"] == "direct"
        counts[f"prior_{int(old)}_blind_{int(new)}"] += 1
        if old and new:
            positions["direct_consensus"] += 1
            if int(k["prior"]["source_turn"]) == source[r["request_turn"] - 1]:
                positions["direct_same_turn"] += 1
        if old != new:
            differences.append(
                dict(
                    id=ident,
                    split=k["split"],
                    source_id=k["source_id"],
                    prior=orig,
                    blind=r["request"],
                )
            )
    if g == "prior_state_pair":
        positions["prior_state_pairs"] += 1
        if r["state_pair"]:
            positions["state_pair_consensus"] += 1
            for field, of in [
                ("failed", "not_working_turn"),
                ("working", "working_turn"),
            ]:
                if source[r[field + "_turn"] - 1] == int(k["prior"][of]):
                    positions[field + "_same_turn"] += 1
        else:
            differences.append(
                dict(
                    id=ident,
                    split=k["split"],
                    source_id=k["source_id"],
                    prior="state_pair",
                    blind="no_pair",
                )
            )
pairs = [k for k in keys.values() if k["matched_to"]]
match = {
    g: {
        "n": len(tmp),
        "same_subflow": sum(
            v["subflow"] == keys[v["matched_to"]]["subflow"] for v in tmp
        ),
        "same_flow": sum(v["flow"] == keys[v["matched_to"]]["flow"] for v in tmp),
    }
    for g in sorted({v["selection"] for v in pairs})
    if (tmp := [v for v in pairs if v["selection"] == g])
}
receipts = [json.loads(f.read_text()) for f in (base / "review").glob("*.receipt")]
report = {
    "blind_sha256": hashlib.sha256((base / "blind.jsonl").read_bytes()).hexdigest(),
    "review_sha256": hashlib.sha256(
        (base / "review/review.jsonl").read_bytes()
    ).hexdigest(),
    "count": len(keys),
    "models": sorted({m for b in receipts for m in b["modelUsage"]}),
    "calls_including_schema_retries": len(receipts),
    "by_selection": by,
    "request_agreement": counts,
    "turn_agreement": positions,
    "controls_matched": match,
    "disagreement_ids": differences,
}
args.out.write_text(json.dumps(report, indent=2) + "\n")
