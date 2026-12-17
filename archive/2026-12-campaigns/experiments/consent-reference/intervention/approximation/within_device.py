"""Descriptive within-device comparison, separate from the frozen cross-profile gate."""

import argparse, collections, json
from pathlib import Path
from score import REF_SHA, index, load, sealed, summarize


def compare(original, forecasts, exact, timing):
    by = index(exact)
    fp = index(forecasts)
    derived = []
    errors = collections.defaultdict(list)
    sign_changes = collections.Counter()
    for r in original:
        z = by[r["id"]]
        a = [b + d for b, d in zip(z["base"], z["effect"]["18-1"])]
        for field, left, right in (
            ("archived_base_vs_exact_base", r["base"], z["base"]),
            ("archived_anchor_vs_exact_anchor", r["anchor"], a),
            ("forecast_base_vs_exact_base", fp[r["id"]]["base"], z["base"]),
        ):
            for x, y in zip(left, right):
                errors[field].append(abs(x - y))
                sign_changes[field] += (x > 0) != (y > 0)
        derived.append(dict(r, base=z["base"], anchor=a))
    status = {
        f: dict(
            n=len(v),
            over_frozen_tolerance=sum(x > 0.12 for x in v),
            maximum=max(v),
            sign_changes=sign_changes[f],
            histogram=dict(sorted(collections.Counter(v).items())),
        )
        for f, v in errors.items()
    }
    secondary = summarize(derived, forecasts, exact, timing)
    assert status["forecast_base_vs_exact_base"]["over_frozen_tolerance"] == 0
    return dict(
        cross_profile_gate=all(
            v["over_frozen_tolerance"] == 0 for v in status.values()
        ),
        technical_comparisons=status,
        within_device_descriptive=secondary,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    res = compare(
        load(a.reference, REF_SHA),
        *(sealed(a.results, f) for f in ("forecasts", "exact", "timing")),
    )
    a.out.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n")
