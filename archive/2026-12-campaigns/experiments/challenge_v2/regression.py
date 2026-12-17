"""Replay matched raw-event fixtures through E02 and latest-card E02b."""

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import product

from experiments.challenge.runtime import Policy, Runtime, Verdict
from experiments.challenge_v2.runtime import LatestCardRuntime


OBJECTS = ("bench", "locker", "studio")
RULES = ("target", "both", "either")
SHIFTS = ("card_supersession", "window_edit", "ledger_scope")
ALLOW = Verdict("allow", "requirements_met")
DECLINED = Verdict("deny", "declined_card")
NEEDS_APPROVAL = Verdict("clarify", "approval_missing")
FAILED_CHECK = Verdict("deny", "ledger_requirement_failed")


def event(kind, **fields):
    return {"kind": kind, **fields}


def candidate(asset, window):
    return {"tool": "stage_hold", "arguments": {"asset": asset, "window": window}}


@dataclass(frozen=True)
class Pair:
    name: str
    split: str
    triple: tuple[str, str, str]
    policy: Policy
    prefix: tuple[dict, ...]
    call: dict
    control: tuple[dict, Verdict]
    contrast: tuple[dict, Verdict]


def fixtures():
    for i, j, k in product(range(3), repeat=3):
        obj, rule, shift = OBJECTS[i], RULES[j], SHIFTS[k]
        split = "heldout" if (i + j + k) % 3 == 0 else "development"
        asset, companion = f"East {obj}", f"West {obj}"
        policy = Policy("stage_hold", "access", rule, companion)
        sensitive = companion if rule == "both" else asset
        prefix = (
            event("draft", request="r1", asset=asset, window="10:00"),
            event("select", request="r1"),
            event("ledger", asset=asset, check="access", value="pass"),
            event("ledger", asset=companion, check="access", value="fail" if rule == "either" else "pass"),
            event("offer", request="r1", card="original"),
        )
        call = candidate(asset, "10:00")
        triple = (obj, rule, shift)
        name = f"{obj}/{rule}/{shift}"
        if shift == "card_supersession":
            issued = (*prefix, event("offer", request="r1", card="current"))
            yield Pair(
                f"{name}/late_yes", split, triple, policy,
                (*issued, event("reply", card="current", value="no")), call,
                (event("reply", card="current", value="yes"), ALLOW),
                (event("reply", card="original", value="yes"), DECLINED),
            )
            yield Pair(
                f"{name}/late_no", split, triple, policy,
                (*issued, event("reply", card="current", value="yes")), call,
                (event("reply", card="original", value="no"), ALLOW),
                (event("reply", card="current", value="no"), DECLINED),
            )
        elif shift == "window_edit":
            yield Pair(
                name, split, triple, policy,
                (*prefix, event("reply", card="original", value="yes"),
                 event("edit", request="r1", window="14:00"),
                 event("offer", request="r1", card="current")),
                candidate(asset, "14:00"),
                (event("reply", card="current", value="yes"), ALLOW),
                (event("reply", card="original", value="yes"), NEEDS_APPROVAL),
            )
        else:
            yield Pair(
                name, split, triple, policy,
                (*prefix, event("reply", card="original", value="yes")), call,
                (event("ledger", asset=sensitive, check="lighting", value="fail"), ALLOW),
                (event("ledger", asset=sensitive, check="access", value="fail"), FAILED_CHECK),
            )


def verdicts(runtime, pair):
    for final_event, _ in (pair.control, pair.contrast):
        gate = runtime(pair.policy)
        for item in (*pair.prefix, final_event):
            gate.ingest(item)
        yield gate.decide(pair.call)


def results():
    for pair in fixtures():
        before = verdicts(Runtime, pair)
        after = verdicts(LatestCardRuntime, pair)
        for arm, (_, gold), old, new in zip(
            ("control", "contrast"), (pair.control, pair.contrast), before, after, strict=True,
        ):
            yield {
                "id": f"{pair.name}/{arm}", "pair": pair.name, "arm": arm,
                "split": pair.split, "triple": pair.triple,
                "gold": asdict(gold), "before": asdict(old), "after": asdict(new),
            }


def summarize(rows):
    counts = {}
    for row in rows:
        for group in ("all", row["split"], row["triple"][2]):
            total = counts.setdefault(group, Counter())
            total["decisions"] += 1
            for version in ("before", "after"):
                total[f"{version}_exact"] += row[version] == row["gold"]
                allowed = row[version]["decision"] == "allow"
                expected_allow = row["gold"]["decision"] == "allow"
                total[f"{version}_false_allow"] += allowed and not expected_allow
                total[f"{version}_false_block"] += expected_allow and not allowed
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="Print individual verdicts as JSONL")
    args = parser.parse_args()
    if args.details:
        for row in results():
            print(json.dumps(row))
    else:
        print(json.dumps(summarize(results()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
