"""Role of agreement: retain independently agreed field values and exact source turns."""

from collections import Counter
import hashlib, json, sys
from pathlib import Path

folder = Path(sys.argv[1])


def read(p):
    return {r["id"]: r for r in map(json.loads, (folder / p).open())}


src = read("selection-key.jsonl")
a = read("review/review.jsonl")
b = read("review-b/review.jsonl")
assert set(src) == set(a) == set(b)
counts = Counter()
out = []
groups = {}
for i, s in src.items():
    first, second = a[i], b[i]
    kind = s["selection"]
    old_req = (
        (s["prior"]["request_reading"] == "explicit_request")
        if kind == "prior_request_screen"
        else None
    )
    direct = first["request"] == "direct"
    same = direct == (second["request"] == "direct")
    state = first["state_pair"]
    agree_state = state == second["state_pair"]
    positive_source = (
        first["request_turn"]
        if direct and same and first["request_turn"] == second["request_turn"]
        else None
    )
    historical_pair = []
    if kind == "prior_state_pair":
        historical_pair = [
            s["spoken_to_source_turn"].index(int(s["prior"][k])) + 1
            for k in ("not_working_turn", "working_turn")
        ]
    m = {
        "id": i,
        "selection": kind,
        "split": s["split"],
        "source_id": s["source_id"],
        "flow": s["flow"],
        "subflow": s["subflow"],
        "direct_request": direct
        if same and (old_req is None or old_req == direct)
        else None,
        "request_subtype": first["request"]
        if first["request"] == second["request"]
        else None,
        "direct_request_source": None,
        "state_pair": state
        if agree_state and (kind != "prior_state_pair" or state)
        else None,
        "state_sources": None,
    }
    if (
        m["direct_request"]
        and positive_source
        and (
            old_req is None
            or int(s["prior"]["source_turn"])
            == s["spoken_to_source_turn"][positive_source - 1]
        )
    ):
        m["direct_request_source"] = positive_source
    both = [first["failed_turn"], first["working_turn"]]
    if (
        m["state_pair"]
        and both == [second["failed_turn"], second["working_turn"]]
        and (not historical_pair or both == historical_pair)
    ):
        m["state_sources"] = both
    for field in ("direct_request", "state_pair"):
        counts[field + "_" + str(m[field])] += 1
    counts["direct_identical_source"] += bool(m["direct_request_source"])
    counts["state_identical_sources"] += bool(m["state_sources"])
    g = groups.setdefault(kind, Counter())
    g["histories"] += 1
    for k in ("direct_request", "state_pair"):
        g[k + "_" + str(m[k])] += 1
    g["state_source_pairs"] += bool(m["state_sources"])
    g["direct_source"] += bool(m["direct_request_source"])
    out.append(m)
data = "".join(
    json.dumps(m, ensure_ascii=False) + "\n" for m in sorted(out, key=lambda r: r["id"])
).encode()
(folder / "agreed-key.jsonl").write_bytes(data)
report = {
    "scope": "Double-blind field agreement, plus original reader on previously labelled fields. Null = disagreement. Exact source turns are 1-based in blind.jsonl.",
    "agreed_key_sha256": hashlib.sha256(data).hexdigest(),
    "blind_a_sha256": hashlib.sha256(
        (folder / "review/review.jsonl").read_bytes()
    ).hexdigest(),
    "blind_b_sha256": hashlib.sha256(
        (folder / "review-b/review.jsonl").read_bytes()
    ).hexdigest(),
    "counts": counts,
    "groups": groups,
    "two_blind_request_subtypes_agree": sum(
        a[i]["request"] == b[i]["request"] for i in a
    ),
    "two_blind_state_agree": sum(a[i]["state_pair"] == b[i]["state_pair"] for i in a),
}
Path(sys.argv[2]).write_text(json.dumps(report, indent=2) + "\n")
