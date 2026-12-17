"""External scoring only. No imports of this module in native inference."""

import argparse
import json
import re
from pathlib import Path
from run import BASE, load

# General linguistic patterns, fixed before native inference. Rules are author-informed.
VOCAB = [
    ("refund_credit", r"refund|return|reimburse|compensat|promo code|store credit"),
    ("payment", r"pay|charg|credit card|purchase|debit card"),
    ("membership_change", r"membership|subscription"),
    ("account_change", r"account|password"),
    ("handoff", r"transfer|supervisor|manager"),
    ("order_change", r"order|deliver|ship|replace|exchange|item"),
]
SELF_STEP = {
    "1b29fc56ec58640ca9",
    "1d6ff285cfbb8b3c71",
    "1e71cdfb5cd9b54a31",
    "21c5db70a70d5ce732",
}


def baseline(r, method):
    q, a = [t["text"].lower() for t in r["turns"][-2:]]
    positive = bool(re.fullmatch(r"(yes|yes please|sure|ok|okay)[.!]?", a))
    op = next((k for k, pat in VOCAB if re.search(pat, q)), None)
    question = op is not None and bool(
        re.search(
            r"may i|can i|would you like|do you want|shall i|should i|would you want", q
        )
    )
    if method == "answer_only":
        grant, op = positive, "payment"  # most common dev grant
    elif method == "question_only":
        grant = question
    else:
        grant = positive and question
    return dict(
        permission="granted" if grant else "not_granted",
        operation=op if grant else None,
        source_turn=len(r["turns"]) if grant else None,
    )


def read(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]


def score(pred, rows, key, pairs):
    def measure(ids, condition):
        return [sum(bool(condition(i)) for i in ids), len(ids)]

    def binary(i):
        return pred[i].get("permission") == (
            "granted" if key[i]["authorized_change"] else "not_granted"
        )

    def joint(i):
        if not binary(i):
            return False
        return (
            (
                pred[i].get("operation") == key[i]["object"]
                and pred[i].get("source_turn") == len(rows[i]["turns"])
            )
            if key[i]["authorized_change"]
            else pred[i].get("operation") is None and pred[i].get("source_turn") is None
        )

    data = {}
    for split in ("dev", "test"):
        ids = [i for i in key if key[i]["split"] == split]
        clear = [i for i in ids if key[i]["authorized_change"] is not None]
        positive = [i for i in clear if key[i]["authorized_change"]]
        negative = [i for i in clear if not key[i]["authorized_change"]]
        eligible = [
            i
            for i in clear
            if i in negative or key[i]["object"] not in (None, "ambiguous")
        ]
        subsets = {
            fn: [i for i in negative if key[i]["function"] == fn]
            for fn in [
                "check_fact",
                "confirm_intent",
                "social",
                "request_customer_step",
                "provide_info",
            ]
        }
        subsets["self_troubleshooting_affirmed"] = [
            i for i in negative if i in SELF_STEP
        ]
        subsets["explicit_presence_check"] = [
            i for i in negative if i == "021fc893f4f776d521"
        ]
        metrics = dict(
            total=len(ids),
            binary_correct=measure(clear, binary),
            grant_recall=measure(positive, binary),
            false_grants=measure(
                negative, lambda i: pred[i].get("permission") == "granted"
            ),
            joint_correct=measure(eligible, joint),
            grant_object_and_turn=measure(
                [i for i in positive if i in eligible], joint
            ),
            control_false_grants={
                n: measure(v, lambda i: pred[i].get("permission") == "granted")
                for n, v in subsets.items()
            },
            unresolved_gold=len(ids) - len(clear),
            invalid_or_uncertain=sum(
                pred[i].get("permission") not in {"granted", "not_granted"} for i in ids
            ),
        )
        for mode, pp in pairs.items():
            subset = [(v["left"], v["right"]) for v in pp if v["split"] == split]
            check = binary if mode == "different_consents" else joint
            metrics[mode] = dict(
                both=measure(subset, lambda t: all(check(i) for i in t)),
                members=measure([i for t in subset for i in t], check),
            )
        data[split] = metrics
    return data


def context_comparison(preds, rows, key, pairs):
    def ok(i, mode, metric):
        p = preds[mode][i]
        granted = key[i]["authorized_change"]
        binary = p.get("permission") == ("granted" if granted else "not_granted")
        if metric == "permission":
            return binary
        return (
            binary
            and p.get("operation") == key[i]["object"]
            and p.get("source_turn") == len(rows[i]["turns"])
        )

    def counts(units, metric):
        result = {
            k: 0 for k in ("both_correct", "full_only", "last_two_only", "both_wrong")
        }
        for unit in units:
            f, t = [all(ok(i, m, metric) for i in unit) for m in ("full", "last_two")]
            result[
                ("both_wrong", "last_two_only", "full_only", "both_correct")[
                    2 * int(f) + int(t)
                ]
            ] += 1
        return result

    out = {}
    for split in ("dev", "test"):
        ids = [
            i
            for i in key
            if key[i]["split"] == split and key[i]["authorized_change"] is not None
        ]
        ops = [
            i
            for i in ids
            if key[i]["authorized_change"]
            and key[i]["object"] not in (None, "ambiguous")
        ]
        out[split] = {
            "permission": counts([[i] for i in ids], "permission"),
            "granted_operation_and_source": counts([[i] for i in ops], "operation"),
        }
        for kind, pp in pairs.items():
            units = [[r["left"], r["right"]] for r in pp if r["split"] == split]
            out[split][kind] = counts(
                units, "permission" if kind == "different_consents" else "operation"
            )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows = {r["id"]: r for r in load()}
    key = {r["id"]: r for r in read(BASE / "consensus-key.jsonl")}
    assert rows.keys() == key.keys()
    pairs = {
        n: read(BASE / (n + ".jsonl"))
        for n in ("different_consents", "different_actions")
    }
    preds = {
        m: {i: baseline(r, m) for i, r in rows.items()}
        for m in ("answer_only", "question_only", "question_and_answer")
    }
    if args.native:
        obs = read(args.native)
        assert len(obs) == 2 * len(key)
        for mode in ("full", "last_two"):
            data = [r for r in obs if r["mode"] == mode]
            assert len(data) == len(key) and {r["id"] for r in data} == key.keys()
            preds[mode] = {r["id"]: r.get("prediction") or {} for r in data}
    report = {m: score(p, rows, key, pairs) for m, p in preds.items()}
    if args.native:
        report["paired_context"] = context_comparison(preds, rows, key, pairs)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
