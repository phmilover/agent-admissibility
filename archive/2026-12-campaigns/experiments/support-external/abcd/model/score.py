"""Score source turns with and without pre-registered alternative references."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def score(archive):
    main = read(archive / "test/key.json") + read(archive / "test/extra-key.json")
    with (HERE.parent / "transfer/independent/alternatives.tsv").open() as stream:
        alternatives = {r["unit"]: int(r["additional_turn"]) for r in csv.DictReader(stream, delimiter="\t")
                        if r["split"] == "test"}
    native = list(map(json.loads, (archive / "model/native.jsonl").open()))
    policies = {"native": {r["id"]: r["prediction"] or {"label":"invalid","turn":None} for r in native}}
    for r in read(archive / "test-predictions-02.json"):
        policies.setdefault(r["method"], {})[r["id"]] = {k:r[k] for k in ("label","turn")}
    results = {}
    for method, by_id in policies.items():
        if set(by_id) != {r["id"] for r in main} or len(main)!=len(by_id):
            raise ValueError(f"{method} incomplete")
        stats, rows = defaultdict(Counter), []
        for g in main:
            p = by_id[g["id"]]
            label = g["label"] == p["label"]
            exact = label and g["turn"] == p["turn"]
            accepted = exact or (label and g["id"] in alternatives and alternatives[g["id"]]==p["turn"])
            group = "before_success" if g["kind"]=="before_success" else g["label"]
            c = stats[group]
            c["n"] += 1
            c["label"] += int(label)
            c["strict"] += int(exact)
            c["accepted"] += int(accepted)
            if not exact:
                rows.append(dict(id=g["id"], family=g["family"], group=group, gold=g["turn"],
                                 returned=p, accepted=accepted))
        results[method] = dict(groups=stats, exceptions=rows,
            macro_strict=sum(stats[k]["strict"]/stats[k]["n"] for k in ["working","failing","direct","none"])/4)
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    print(json.dumps(score(p.parse_args().archive),indent=2))
