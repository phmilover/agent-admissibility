"""External held-out verification. Uses only JSON and the Python standard library."""

import argparse, collections, hashlib, itertools, json, math, random, statistics
from pathlib import Path
from statistics import mean, median

REF_SHA = "ac19557b362d094646ace465e9eeb89f482dbc0c13ae095713943a8448f90448"
SITES = [f"{l}-{k}" for l in (9, 18, 27) for k in range(3) if (l, k) != (18, 1)]


def load(p, sha):
    b = p.read_bytes()
    if hashlib.sha256(b).hexdigest() != sha:
        raise ValueError("Hash mismatch " + p.name)
    return list(map(json.loads, b.splitlines()))


def sealed(root, name):
    f = root / (name + ".jsonl")
    return load(f, (root / (name + ".sha256")).read_text().strip())


def index(rows):
    by = {r["id"]: r for r in rows}
    assert len(by) == len(rows)
    return by


def order(x):
    return sorted(SITES, key=lambda s: (-x[s], SITES.index(s)))


def ranks(arr):
    return [1 + sum(y < x for y in arr) + (arr.count(x) - 1) / 2 for x in arr]


def spearman(x, y):
    a, b = map(ranks, (x, y))
    return statistics.correlation(a, b) if len(set(a)) > 1 and len(set(b)) > 1 else None


def sign(x):
    return int(x > 0) - int(x < 0)


def bootstrap(xs):
    rng = random.Random(17)
    b = sorted(mean(rng.choices(xs, k=len(xs))) for _ in range(10000))
    return [b[249], b[9749]]


def summarize(ref, forecasts, exact, timing):
    by = index(ref)
    p = index(forecasts)
    e = index(exact)
    assert len(by) == 64 and p.keys() == e.keys() == by.keys()
    fam = collections.defaultdict(list)
    anchor_max = 0.0
    for i, k in by.items():
        fam[k["group"]].append(i)
        assert e[i]["id"] == p[i]["id"]
        assert set(p[i]["signed"]) == set(e[i]["effect"]) == set(SITES + ["18-1"])
        for d in (0, 1):
            b = e[i]["base"][d]
            anchor_max = max(
                anchor_max,
                abs(b - k["base"][d]),
                abs(b + e[i]["effect"]["18-1"][d] - k["anchor"][d]),
                abs(b - p[i]["base"][d]),
            )
        for source in (p[i]["signed"], p[i]["norm"], e[i]["effect"]):
            assert all(
                len(v) == 2 and all(math.isfinite(z) for z in v)
                for v in source.values()
            )
    if anchor_max > 0.12:
        raise ValueError("Archived truth or forecast baseline changed")
    assert len(fam) == 32 and all(len(ids) == 2 for ids in fam.values())
    times = collections.defaultdict(lambda: collections.defaultdict(list))
    for t in timing:
        times[t["group"]][t["method"]].append(t)
    assert set(times) == set(fam) and len(timing) == 192
    scores = {}
    for g, ids in fam.items():
        k = by[ids[0]]
        scores[g] = dict(split=k["split"], field=k["field"], family=k["family"])
        for label, table, field in [
            ("actual", e, "effect"),
            ("gradient", p, "signed"),
            ("norm", p, "norm"),
        ]:
            scores[g][label] = {
                s: mean(abs(z) for i in ids for z in table[i][field][s]) for s in SITES
            }
    fixed = {}
    for field in ("upsell_accepted", "reissue_confirmed"):
        dev = [
            v["actual"]
            for v in scores.values()
            if v["split"] == "dev" and v["field"] == field
        ]
        fixed[field] = order({s: mean(y[s] for y in dev) for s in SITES})[:2]
    output = {
        "anchor_max_error": anchor_max,
        "fixed_dev_top2": fixed,
        "families": {},
        "splits": {},
    }
    for split, field in itertools.product(("dev", "test"), fixed):
        metrics = collections.Counter()
        errors = []
        rhos = []
        family_savings = []
        strong_correct = []
        groups = []
        for g, v in scores.items():
            if (v["split"], v["field"]) != (split, field):
                continue
            groups.append(g)
            ids = fam[g]
            ac = v["actual"]
            maxes = [s for s in SITES if ac[s] == max(ac.values())]
            strong = {s for s in SITES if ac[s] >= 1}
            metrics["families_with_strong"] += bool(strong)
            metrics["strong_sites"] += len(strong)
            metrics["families_with_tied_max"] += len(maxes) > 1
            metrics["expected_random_hits"] += 1 - math.comb(8 - len(maxes), 2) / 28
            chosen = {
                "gradient": order(v["gradient"])[:2],
                "norm": order(v["norm"])[:2],
                "fixed": fixed[field],
            }
            for method, top in chosen.items():
                metrics[method + "_hits"] += bool(set(top) & set(maxes))
                metrics[method + "_strong_found"] += len(set(top) & strong)
            rho = spearman([ac[s] for s in SITES], [v["gradient"][s] for s in SITES])
            if rho is not None:
                rhos.append(rho)
            durations = {}
            for method, samples in times[g].items():
                assert len(samples) == 2 and {r["repeat"] for r in samples} == {0, 1}
                want = set(SITES if method == "all" else chosen[method])
                assert all(
                    set(r["sites"]) == want and r["seconds"] > 0 for r in samples
                )
                durations[method] = median(r["seconds"] for r in samples)
                metrics[method + "_wall_seconds"] += durations[method]
                metrics[method + "_peak_bytes"] = max(
                    metrics[method + "_peak_bytes"],
                    max(r["peak_bytes"] for r in samples),
                )
            family_savings.append(1 - durations["gradient"] / durations["all"])
            for i, s, d in itertools.product(ids, SITES, (0, 1)):
                est = p[i]["signed"][s][d]
                actual = e[i]["effect"][s][d]
                errors.append(est - actual)
                metrics["directional_rows"] += 1
                if abs(actual) >= 1:
                    strong_correct.append(sign(actual) == sign(est))
                    metrics["strong_directions"] += 1
                    metrics["strong_missed_at_1"] += abs(est) < 1
                if abs(est) >= 1 and (abs(actual) < 1 or sign(actual) != sign(est)):
                    metrics["strong_forecast_wrong_or_subthreshold"] += 1
                metrics["strong_forecasts"] += abs(est) >= 1
            output["families"][g] = dict(
                **v, two=chosen, exact_maxima=maxes, rho=rho, seconds=durations
            )
        assert len(groups) == 8
        cases = {}
        directional = collections.Counter()
        for g in groups:
            for i in fam[g]:
                for d in (0, 1):
                    target = field == "reissue_confirmed" or d == 0
                    case = (by[i]["family"], "product" if d == 0 else by[i]["other"])
                    b = e[i]["base"][d]
                    original_correct = (b > 0) == target and b != 0
                    cases[case] = original_correct
                    for site in SITES:
                        curr = b + e[i]["effect"][site][d]
                        predicts = b + p[i]["signed"][site][d]
                        if original_correct:
                            directional["correct_origin_directions"] += 1
                            directional["created_original_gold_error"] += (
                                curr == 0 or (curr > 0) != target
                            )
                        else:
                            directional["wrong_origin_directions"] += 1
                            directional["restored_original_gold"] += (
                                curr != 0 and (curr > 0) == target
                            )
                            directional["forecast_correct_original_gold_sign"] += sign(
                                curr
                            ) == sign(predicts)
        metrics.update(directional)
        metrics["unique_wrong_origins"] = sum(not valid for valid in cases.values())
        metrics["unique_correct_origins"] = sum(cases.values())
        summary = dict(metrics)
        summary.update(
            mean_absolute_error=mean(map(abs, errors)),
            signed_bias=mean(errors),
            correct_sign_when_strong=sum(strong_correct),
            rho_defined=len(rhos),
            mean_spearman=mean(rhos) if rhos else None,
            fraction_time_saved=1
            - metrics["gradient_wall_seconds"] / metrics["all_wall_seconds"],
            family_fraction_saved_ci=bootstrap(family_savings),
        )
        summary["gates"] = dict(
            winner_recovered=metrics["gradient_hits"] >= 6,
            better_than_both=metrics["gradient_hits"]
            > max(metrics["norm_hits"], metrics["fixed_hits"]),
            sufficiently_strong=metrics["families_with_strong"] >= 4,
            time_saved=summary["fraction_time_saved"] >= 0.25,
        )
        output["splits"][split + "/" + field] = summary
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    res = summarize(
        load(a.reference, REF_SHA),
        *(sealed(a.results, f) for f in ("forecasts", "exact", "timing")),
    )
    a.out.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n")
