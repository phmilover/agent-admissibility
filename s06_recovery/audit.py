"""H37 diagnostics. No rule repairs or permissions are emitted."""
import argparse
from collections import Counter
import json

from .data import TRAIN, VAL, blocked, examples, load, proposal, signature


def evidence(prefix, call, field):
    ids = {k: v for k, v in call["arguments"].items() if k.endswith("_id") and v is not None}
    if not ids:
        return "unknown_entity"
    fallback = "unobserved"
    for t in reversed(prefix):
        if t["role"] == "user_tool":
            return "possibly_stale"
        if not proposal(t) or not t["executed"]:
            continue
        if t["verdict"]["metadata"].get("mutating") is not False:
            return "possibly_stale"
        if t["is_error"]:
            fallback = "tool_error"
            continue
        try:
            obj = json.loads(t["result"])
        except (ValueError, TypeError):
            continue
        if not isinstance(obj, dict):
            continue
        if not all(obj.get(k) == v for k, v in ids.items()):
            if any(k in obj for k in ids):
                fallback = "other_entity"
            continue
        for key in dict.fromkeys((field, field.removeprefix("its_"))):
            if key in obj:
                if obj[key] is None:
                    return "null"
                return "exact_field" if key == field else "possible_alias"
        return "absent"
    return fallback


def audit(rows):
    counts, fields, labels = Counter(), Counter(), Counter()
    rep = Counter()
    for r in rows.values():
        counts["episodes"] += 1
        if r["error"]:
            counts["errors"] += 1
            continue
        seen = set()
        repeated = False
        for i, t in enumerate(r["trace"]):
            counts["proposals"] += int(proposal(t))
            if not blocked(t):
                continue
            counts["blocked"] += 1
            sig = signature(t)
            if sig in seen:
                repeated = True
                counts["repeat_blocks"] += 1
                rep[r["cluster_id"]] += 1
            seen.add(sig)
            for field in t["verdict"]["metadata"].get("unobserved_eligibility_fields", []):
                fields[evidence(r["trace"][:i], t, field)] += 1
        counts["episodes_blocked"] += int(bool(seen))
        counts["episodes_repeated"] += int(repeated)
        for label, _, y in examples(r):
            labels[label + ("_censored" if y is None else f"_{y}")] += 1
    return dict(counts=counts, max_repeats_one_cluster=max(rep.values(), default=0),
                clusters_with_repeat=len(rep), fields=fields, labels=labels)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+")
    p.add_argument("--split", choices=[TRAIN, VAL], default=VAL)
    args = p.parse_args()
    print(json.dumps({path: audit(load(path, args.split)) for path in args.paths}, indent=2))
