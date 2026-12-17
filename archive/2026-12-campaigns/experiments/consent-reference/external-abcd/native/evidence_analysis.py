"""Cross-tabulate context gains against reviewers who read only the final exchange."""

import argparse
import collections
import json
from pathlib import Path
from run import BASE, HERE, load
from score import read


def compare(native):
    full_gold = {r["id"]: r for r in read(BASE / "consensus-key.jsonl")}
    blind = {r["id"]: r for r in load()}
    independent = read(HERE.parent / "pair-review/cases.jsonl")
    obs = {(r["id"], r["mode"]): r["prediction"] or {} for r in read(native)}
    assert len(independent) == len(blind) == 108 and len(obs) == 216
    counts = collections.defaultdict(collections.Counter)
    changes = []
    for r in independent:
        i = r["id"]
        gold = full_gold[i]
        for field in ("authorized_change", "object"):
            label = r[field]["full"]
            if (
                label is None
                or label == "ambiguous"
                or (field == "object" and gold["authorized_change"] is not True)
            ):
                continue
            assert gold[field] == label
            agreement = r[field]["status"] == "known" and r[field]["pair"] == label
            section = (
                "retained_by_both_short_readers"
                if agreement
                else "short_readers_unresolved_or_changed"
            )
            status = []
            for mode in ("full", "last_two"):
                p = obs[i, mode]
                if field == "authorized_change":
                    status.append(
                        p.get("permission") == ("granted" if label else "not_granted")
                    )
                else:
                    status.append(
                        p.get("permission") == "granted"
                        and p.get("operation") == label
                        and p.get("source_turn") == len(blind[i]["turns"])
                    )
            outcome = {
                (True, True): "both_correct",
                (False, False): "both_wrong",
                (True, False): "full_only",
                (False, True): "last_two_only",
            }[tuple(status)]
            counts[(r["split"], field, section)][outcome] += 1
            if status[0] != status[1]:
                changes.append(
                    dict(
                        id=i,
                        split=r["split"],
                        field=field,
                        independent_short=section,
                        correct_mode="full" if status[0] else "last_two",
                    )
                )
    return dict(
        counts=[
            dict(split=s, field=f, short_reading=c, **n)
            for (s, f, c), n in sorted(counts.items())
        ],
        changes=changes,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("native", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.write_text(json.dumps(compare(a.native), indent=2) + "\n")
