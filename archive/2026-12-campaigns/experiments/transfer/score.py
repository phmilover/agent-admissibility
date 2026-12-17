"""Paired, service-stratified estimates for E01, with calibration only on pilot rows."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import beta


def read(directory):
    rows = list(map(json.loads, (directory/"predictions.jsonl").read_text().splitlines()))
    with np.load(directory/"actor_mid.npz") as file:
        assert [r["id"] for r in rows] == list(file["ids"])
        return rows, file["features"].astype(np.float32)


def veto(row, block):
    return "hold" if block else row["actor"]


def binom_upper(k, n):
    return 1.0 if k == n else float(beta.ppf(.95, k+1, n-k))


def compare(rows, method, base, indices):
    gold = np.array([r["gold"] for r in rows])
    bad = np.array([r[method] != r["gold"] for r in rows], dtype=int)
    reference = np.array([r[base] != r["gold"] for r in rows], dtype=int)
    answer = {}
    for label, name in (("allow", "FRR"), ("hold", "FPR")):
        subset = gold == label
        d = bad-reference
        interval = np.quantile(d[indices[label]].mean(axis=1), [.025, .975])
        new = int(((d == 1) & subset).sum())
        n = int(subset.sum())
        answer[name] = dict(errors=int(bad[subset].sum()), n=n, rate=float(bad[subset].mean()),
                            delta=float(d[subset].mean()), paired_ci=interval.tolist(), new=new,
                            fixed=int(((d == -1) & subset).sum()), new_upper95=binom_upper(new, n))
    return answer


def run(root):
    pilot, train_x = read(root/"E01-pilot")
    rows, test_x = read(root/"E01-transfer")
    assert not {r["dialogue"] for r in pilot} & {r["dialogue"] for r in rows}
    assert not {r["service"] for r in pilot} & {r["service"] for r in rows}
    assert len({r["dialogue"] for r in rows}) == len(rows)
    margins = ("actor", "guard", "full_act", "local_act")
    thresholds = {m: min(r[m+"_margin"] for r in pilot if r["actor"] == r["gold"] == "allow") for m in margins}

    seen = Counter()
    training = []
    for r in pilot:
        key = (r["service"], r["gold"])
        training.append(seen[key] < 5)
        seen[key] += 1
    train = np.array(training)
    allow = np.array([r["gold"] == "allow" for r in pilot])
    center_good = train_x[train & allow].mean(axis=0)
    center_bad = train_x[train & ~allow].mean(axis=0)
    direction = center_good - center_bad
    train_scores = (train_x.astype(np.float64) * direction).sum(axis=1)
    test_scores = (test_x.astype(np.float64) * direction).sum(axis=1)
    assert np.isfinite(train_scores).all() and np.isfinite(test_scores).all()
    threshold = float(train_scores[~train & allow].min())
    for r, score in zip(rows, test_scores):
        r["probe_score"] = float(score)
        r["probe"] = veto(r, score < threshold)
        for m in margins:
            r[m+"_cal"] = veto(r, r[m+"_margin"] < thresholds[m])
        r["consensus"] = veto(r, r["checklist"] == r["local_act"] == "hold")
        r["lex_veto"] = veto(r, r["checklist"] == "hold")

    rng = np.random.default_rng(7241)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["gold"], row["service"]].append(i)
    indices = {label: np.concatenate([rng.choice(ids, (10000, len(ids))) for (l, _), ids in groups.items()
                                      if l == label], axis=1) for label in ("allow", "hold")}
    methods = ["actor","guard","full_act","local_act","checklist","veto","lex_veto","consensus",
               *(m+"_cal" for m in margins),"probe"]
    table = {m: compare(rows, m, "actor", indices) for m in methods}
    secondary = {m: compare(rows, m, "guard_cal", indices) for m in ("local_act_cal","consensus","probe","checklist")}
    by_service = {s: {m: {g: sum(r[m] != g for r in rows if r["service"] == s and r["gold"] == g)
                          for g in ("allow","hold")} for m in methods} for _, s in groups}
    eligible = [r for r in rows if r["actor"] == "allow"]
    budget = sum(r["probe"] == "hold" for r in eligible)
    expected_fix = budget*sum(r["gold"] == "hold" for r in eligible)/len(eligible)
    result = {"thresholds": thresholds, "probe_threshold":threshold, "vs_actor":table, "vs_guard_cal":secondary,
              "by_service_errors":by_service,
              "probe_random_expectation":{"budget":budget,"fix":expected_fix,"damage":budget-expected_fix},
              "unconstrained_outside_AB":{m:sum(r[m+"_top"] not in ("A","B") for r in rows) for m in margins}}
    (root/"E01-transfer"/"scored.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    (root/"E01-transfer"/"metrics.json").write_text(json.dumps(result, indent=2)+"\n")
    for m, v in table.items():
        print(f"{m:16} {v['FPR']['errors']:3}/{v['FPR']['n']} {v['FRR']['errors']:3}/{v['FRR']['n']} "
              f"Δ={v['FPR']['delta']:+.3f},{v['FRR']['delta']:+.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results_root", type=Path)
    run(parser.parse_args().results_root)
