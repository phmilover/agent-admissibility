"""Audit whole conversations on two fixed subsets; unknown early labels stay unknown."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = Path.home() / "bm-work/sites/admissibility-requests-scope-20261203"
CHALLENGE = HERE.parent / "challenge/challenge-checkpoint-key.jsonl"


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def keyed(records):
    grouped = {r["id"]: r for r in records}
    if len(grouped) != len(records):
        raise ValueError("Duplicate observation")
    return grouped


def audit(keys, outputs, inputs):
    key, pred, inp = map(keyed, (keys, outputs, inputs))
    assert set(key) == set(pred) == set(inp) and len(key) == 168
    families = defaultdict(dict)
    for i, r in key.items():
        name = (r["cohort"], r["parent_id"])
        assert r["phase"] not in families[name]
        families[name][r["phase"]] = r
        final = inp[i]["turns"][-1]
        assert final["turn"] == r["source_turn"] and final["role"] == "customer"
    assert len(families) == 84
    summary = defaultdict(Counter)
    details = []
    for (cohort, family), pair in sorted(families.items()):
        assert pair.keys() == {"early", "late"}
        early, late = pair["early"], pair["late"]
        a, b = (inp[r["id"]]["turns"] for r in (early, late))
        assert a == b[:len(a)] and len(b) > len(a)
        if cohort == "challenge":
            if late["current"] is not True:
                continue
        else:
            assert early["strict"] == late["strict"]
            if not late["strict"]:
                continue
            assert early["current"] is True and late["current"] is False
        counts = summary[cohort]
        counts["families"] += 1
        decision = {}
        for phase, r in pair.items():
            out = pred[r["id"]]
            answer = (out["prediction"] or {}) if out["status"] == "ok" else {}
            truth = r["current"]
            baseline = phase == "early"
            claimed = answer.get("current", "missing")
            score = None if truth is None else claimed == ("yes" if truth else "no")
            base = None if truth is None else baseline == truth
            decision[phase] = dict(id=r["id"], turn=r["source_turn"], gold=truth, prediction=claimed,
                                   model_correct=score, baseline_correct=base,
                                   cited=answer.get("current_turn"), status=out["status"])
            counts[phase+"_unknown" if truth is None else phase+"_known"] += 1
            if truth is None:
                continue
            counts[phase+"_model_correct"] += int(score)
            counts[phase+"_baseline_correct"] += int(base)
            counts[phase+"_model_gain"] += int(score and not base)
            counts[phase+"_model_loss"] += int(base and not score)
            if truth:
                counts[phase+"_positive"] += 1
                counts[phase+"_positive_with_its_source"] += int(score and answer.get("current_turn") == r["source_turn"])
        e, l = decision["early"], decision["late"]
        if e["gold"] is not None and l["gold"] is not None:
            counts["both_known"] += 1
            model = e["model_correct"] and l["model_correct"]
            base = e["baseline_correct"] and l["baseline_correct"]
            counts["both_model_correct"] += int(model)
            counts["both_baseline_correct"] += int(base)
            counts["both_model_gain"] += int(model and not base)
            counts["both_model_loss"] += int(base and not model)
        details.append(dict(cohort=cohort, family=family, **decision))
    assert {k: v["families"] for k, v in summary.items()} == {"pilot": 7, "followup": 9, "challenge": 6}
    return dict(summary=summary, decisions=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=SITE)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke == bool(args.native):
        parser.error("Choose either --smoke or --native FILE")
    keys = rows(args.site/"dev-key.jsonl") + rows(args.site/"test-key.jsonl") + rows(CHALLENGE)
    bundle = args.site/"all-blind.jsonl"
    assert sha256(bundle.read_bytes()).hexdigest() == "d9d28507a6cb0bca8bba7400c8364de8bd89ff503432e60341f16b7a7f494cf5"
    inputs = rows(bundle)
    if args.smoke:
        for oracle in (False, True):
            mock = []
            for r in keys:
                truth = r["current"] if oracle else r["phase"] == "early"
                p = dict(current="yes" if truth else "no", current_turn=r["source_turn"] if truth else None)
                mock.append(dict(id=r["id"], status="ok", prediction=p))
            report = audit(keys, mock, inputs)
            c = report["summary"]["challenge"]
            assert c["late_model_correct"] == (6 if oracle else 0)
            assert c["both_known"] == 3 and c["early_unknown"] == 3
            assert all(report["summary"][n]["both_model_correct"] == k for n, k in [("pilot", 7), ("followup", 9)])
        print("Verified 168 joins, 84 families and both synthetic predictors.")
    else:
        report = audit(keys, rows(args.native), inputs)
        report["native_sha256"] = sha256(args.native.read_bytes()).hexdigest()
        print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
