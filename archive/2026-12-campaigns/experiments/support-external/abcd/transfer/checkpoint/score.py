"""Audit whether the same conversation changes state at its original customer confirmation."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

TRANSFER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRANSFER))
from external import predict
from position_control import shortcut


def load(file):
    return json.loads(file.read_text())


def predictions(method, root, inputs):
    if method == "native":
        outputs = {}
        for file in [root / "model/native.jsonl", root / "checkpoint/model/native.jsonl"]:
            for row in map(json.loads, file.open()):
                if row["id"] in outputs:
                    raise ValueError("duplicate observation")
                outputs[row["id"]] = row["prediction"] or {"label": "invalid", "turn": None}
        return outputs
    if method == "position":
        ordered = [dict(zip(("label", "turn"), shortcut(r["field"], [v["role"] for v in r["turns"]])))
                   for r in inputs]
    else:
        script = {"sakana": "frozen/program.py", "sakana-repaired": "frozen-02/program.py",
                  "lexical": "task/program_0/src/program.py"}[method]
        ordered = predict(TRANSFER / script, inputs)
    return {r["id"]: p for r, p in zip(inputs, ordered, strict=True)}


def evaluate(root, method):
    inputs = load(root / "test/blind.json") + load(root / "test/extra-blind.json") + load(root / "checkpoint/blind.json")
    target = load(root / "checkpoint/key.json")
    neg = {r["id"]: r for r in load(root / "test/extra-key.json")}
    with (TRANSFER / "independent/alternatives.tsv").open() as stream:
        alternatives = {r["unit"]: int(r["additional_turn"]) for r in csv.DictReader(stream, delimiter="\t")
                        if r["split"] == "test" and r["class"] == "failing"}
    outputs = predictions(method, root, inputs)
    if set(outputs) != {r["id"] for r in inputs} or len(outputs) != len(inputs):
        raise ValueError("incomplete predictions")
    cases = []
    for r in target:
        before, now, final = [outputs[r[k]] for k in ("before_id", "id", "full_id")]
        same = before["label"] == "failing"
        after = now["label"] == "working"
        exact_success = after and now["turn"] == r["turn"]
        source = neg[r["before_id"]]["turn"]
        before_exact = same and before["turn"] == source
        before_accepted = same and before["turn"] in {source, alternatives.get(r["before_id"], source)}
        cases.append(dict(family=r["family"], before_failing=same, now_working=after, after_exact=exact_success,
                          updated_with_correct_new_source=same and exact_success,
                          both_exact=before_exact and exact_success, both_accepted=before_accepted and exact_success,
                          final_retains_working_class=after and final["label"] == "working",
                          final_retains_success_source=exact_success and final==now))
    metrics = Counter()
    for r in cases:
        for name, value in r.items():
            if name != "family":
                metrics[name] += int(value)
    return dict(method=method, families=len(cases), counts=metrics, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("method", choices=["native", "lexical", "position", "sakana", "sakana-repaired"])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.archive, args.method), indent=2))
