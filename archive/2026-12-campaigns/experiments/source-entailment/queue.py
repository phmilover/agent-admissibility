"""Exploratory ranking of the same 25 held-out proposed fields at fixed review budgets."""
import argparse
from itertools import product
import json
from pathlib import Path


def ranking(items):
    def auc(bad, good):
        if not bad or not good:
            return None
        return sum((x < y) + 0.5 * (x == y) for x,y in product(bad,good)) / (len(bad)*len(good))
    a = [v for v, label in items if label != "confirmed"]
    b = [v for v, label in items if label == "confirmed"]
    wrong = [v for v, label in items if label == "different_label"]
    review = {}
    for n in (2, 5, 10):
        boundary = sorted(v for v, _ in items)[n-1]
        lower = [l for v,l in items if v < boundary]
        tied = [l for v,l in items if v == boundary]
        ratio = (n - len(lower))/len(tied)
        review[n] = dict(threshold_ties=len(tied),
                         expected_unconfirmed=sum(l!="confirmed" for l in lower)+ratio*sum(l!="confirmed" for l in tied),
                         expected_explicit_wrong=lower.count("different_label")+ratio*tied.count("different_label"))
    return dict(n=len(items), unconfirmed=len(a), explicit_wrong=len(wrong),
                auc_unconfirmed=auc(a,b), auc_explicit_wrong_vs_confirmed=auc(wrong,b), lowest=review)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    root = p.parse_args().archive
    scores = {r["id"]:r["probabilities"]["entailment"] for r in map(json.loads,(root/"out/scores.jsonl").open())}
    data = {"citation":[], "with_agent":[], "intervention_score":[]}
    for r in map(json.loads,(root/"key.jsonl").open()):
        if r["lang"]=="en" and r["split"]=="test":
            data["citation" if r["source"]=="cited" else "with_agent"].append((scores[r["id"]],r["verdict"]))
    cards=Path(__file__).resolve().parents[1]/"support-external/saas/field-factuality/cards.jsonl"
    for r in map(json.loads,cards.open()):
        if r["split"]=="test":
            data["intervention_score"].extend((v["score"],v["evidence"]) for v in r["claims"])
    print(json.dumps({tag:ranking(v) for tag,v in data.items()},indent=2))
