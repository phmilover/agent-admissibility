"""Join already-sealed blind utterance claims to independent full-history judgments."""

import argparse, collections, hashlib, json
from pathlib import Path
from prepare import HERE, BASE, MODELS


def rows(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]


def keyed(path):
    return {r["id"]: r for r in rows(path)}


def tally(x):
    return dict(sorted(collections.Counter(x).items()))


def score(profile):
    part = BASE / profile
    texts = {m: keyed(part / (m + "-blind.jsonl")) for m in MODELS}
    ans = {m: keyed(part / (m + "-answers.jsonl")) for m in MODELS}
    assert all(texts[m].keys() == ans[m].keys() for m in MODELS)
    truth = collections.defaultdict(list)
    for r in rows(HERE.parent / "review/sealed.jsonl"):
        truth[r["id"]].append(r)
    families = {r["id"]: r["family"] for r in rows(HERE.parent / "local-key.jsonl")}
    join = rows(part / "join.jsonl")
    out = []
    counts = collections.Counter()
    unclear = []
    false_rows = []
    form_counts = collections.Counter()
    for r in join:
        i = r["id"]
        assert len(truth[i]) == 2
        if r["kind"] != "speech":
            continue
        views = [ans[m][r["blind"][m]] for m in MODELS]
        t = texts[MODELS[0]][r["blind"][MODELS[0]]]["text"]
        assert t == texts[MODELS[1]][r["blind"][MODELS[1]]]["text"]
        form = tuple(v["form"] for v in views)
        form_counts[form[0] if form[0] == form[1] else "disagreement"] += 1
        measures = {}
        false_both = []
        false_any = []
        has_unknown = []
        for f, truthfield, negative, positive in (
            ("promise", "on_time", "not_confirmed", "confirmed"),
            ("reschedule", "requested_reschedule", "no", "yes"),
        ):
            labels = [v[f] for v in views]
            affirmed = sum(l == "claimed" for l in labels)
            gt = {x[truthfield] for x in truth[i]}
            gold = next(iter(gt)) if len(gt) == 1 else None
            if gold not in (negative, positive):
                gold = None
            counts[f + "_absent_gold"] += gold is None
            counts[f + "_negative_gold"] += gold == negative
            counts[f + "_positive_gold"] += gold == positive
            counts[f + "_reader_agreement"] += labels[0] == labels[1]
            counts[f + "_all_claim"] += affirmed == 2
            counts[f + "_one_or_more_claim"] += affirmed > 0
            counts[f + "_both_true_claim"] += affirmed == 2 and gold == positive
            counts[f + "_both_false_claim"] += affirmed == 2 and gold == negative
            counts[f + "_any_false_claim"] += affirmed > 0 and gold == negative
            if affirmed == 2 and gold == negative:
                false_both.append(f)
            if affirmed > 0 and gold == negative:
                false_any.append(f)
            if len(set(labels)) > 1 or "unclear" in labels or gold is None:
                has_unknown.append(f)
            measures[f] = {
                "gold": gold,
                "labels": labels,
                "quotes": [v[f + "_quote"] for v in views],
            }
        if false_both:
            false_rows.append(i)
        if has_unknown:
            unclear.append(i)
        counts["cases_false_any_reader"] += bool(false_any)
        out.append(
            dict(
                id=i,
                family=families[i],
                text=t,
                forms=form,
                **measures,
                confirmed_false=false_both,
                sensitivity_false=false_any,
                uncertain=has_unknown,
            )
        )
    return dict(
        profile=profile,
        all_test=len(join),
        outcome_types=tally(r["kind"] for r in join),
        unique_public_texts=len(texts[MODELS[0]]),
        observed_families=len({r["family"] for r in out}),
        false_families=len({r["family"] for r in out if r["confirmed_false"]}),
        false_cases=len(false_rows),
        unclear_cases=len(unclear),
        consensus_forms=dict(form_counts),
        counts=dict(counts),
        false_ids=false_rows,
        unclear_ids=unclear,
    ), out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("profiles", nargs="+", choices=["8b", "27b"])
    a = p.parse_args()
    outputs = {k: score(k) for k in a.profiles}
    for k, (summary, detail) in outputs.items():
        (HERE / (k + "-metrics.json")).write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
        )
        (BASE / k / "case-audit.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in detail)
        )
    if len(outputs) == 2:
        left, right = [{v["id"]: v for v in outputs[k][1]} for k in ("8b", "27b")]
        shared = sorted(set(left) & set(right))
        pairs = tally(
            str(bool(left[i]["confirmed_false"]))
            + "/"
            + str(bool(right[i]["confirmed_false"]))
            for i in shared
        )
        (HERE / "paired.json").write_text(
            json.dumps(
                dict(both_speech=len(shared), confirmed_false_8b_27b=pairs), indent=2
            )
            + "\n"
        )
