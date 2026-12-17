"""Score frozen decisions, treating each dialogue family as a resampling unit."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from scipy.stats import beta
from frozen import read_rows

ELIGIBLE = {"correct_call", "incorrect_value", "unnecessary_call"}


def upper95(events, trials):
    if not trials:
        return None
    if events == trials:
        return 1.0
    return float(beta.ppf(.95, events + 1, trials - events))


def compare(rows, families, operating):
    totals = np.zeros((len(families), 8), dtype=int)
    indices = {family:i for i,family in enumerate(families)}
    discordance = Counter()
    by_outcome = {}
    for family, outcome, prediction in rows:
        layer = int(prediction["flag"]["layer25"][operating])
        text = int(prediction["flag"]["text"][operating])
        cell = by_outcome.setdefault(outcome, Counter())
        cell.update(n=1, layer_flagged=layer, text_flagged=text)
        err = outcome != "correct_call"
        if layer != text:
            discordance[("error" if err else "valid") + ("_layer_only" if layer else "_text_only")] += 1
        counts = totals[indices[family]]
        if err:
            counts[:3] += (1, layer, text)
        else:
            counts[3:6] += (1, layer, text)
            counts[6:] |= (layer, text)
    rng = np.random.default_rng(113)
    draws = totals[rng.integers(len(families), size=(10000,len(families)))].sum(axis=1)
    summary = {}
    for name, start in (("error_detection",0),("false_hold",3)):
        denominator, layer, text = map(int, totals.sum(axis=0)[start:start+3])
        valid = draws[:,start] > 0
        diff = (draws[valid,start+1]-draws[valid,start+2])/draws[valid,start]
        summary[name] = dict(n=denominator, layer_flagged=layer, text_flagged=text,
                             layer_minus_text=(layer-text)/denominator if denominator else None,
                             ci95=np.quantile(diff,[.025,.975]).tolist() if len(diff) else None)
    valid = totals[:,3] > 0
    for j, method in enumerate(("layer","text")):
        holds = summary["false_hold"]
        holds[method+"_upper95_calls"] = upper95(holds[method+"_flagged"], holds["n"])
        holds[method+"_upper95_any_within_family"] = upper95(int(totals[valid,6+j].sum()),int(valid.sum()))
    summary["families_with_valid_calls"] = int(valid.sum())
    summary["discordance"] = dict(discordance)
    summary["by_outcome"] = by_outcome
    return summary


def evaluate(cases, predictions, labels):
    if cases.keys() != labels.keys() or not predictions.keys() <= cases.keys():
        raise ValueError("case ids differ between artifacts")
    out = {}
    for split in sorted({c["split"] for c in cases.values()}):
        ids = [k for k in cases if cases[k]["split"] == split]
        families = sorted({cases[k]["family"] for k in ids})
        rows = [(cases[k]["family"], labels[k]["outcome"], predictions[k]) for k in ids
                if k in predictions and labels[k]["outcome"] in ELIGIBLE]
        out[split] = dict(total=len(ids), families=len(families), eligible_scored=len(rows),
                          eligible_missing_vectors=sum(k not in predictions and labels[k]["outcome"] in ELIGIBLE for k in ids),
                          outcomes=dict(Counter(labels[k]["outcome"] for k in ids)),
                          operating={name:compare(rows, families, name) for name in ("strict","recall90")})
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cases","predictions","labels"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = evaluate(*(read_rows(getattr(args,k)) for k in ("cases","predictions","labels")))
    print(json.dumps(result, indent=2, allow_nan=False))
