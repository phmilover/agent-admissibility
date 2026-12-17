"""Evaluate frozen forecasts against literal or independently adjudicated outcomes."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent


def score(labels):
    predictions=[json.loads(line) for line in (HERE/"predictions.jsonl").read_text().splitlines()]
    result=defaultdict(Counter)
    for r in predictions:
        truth=labels[r["id"]]
        groups=["all",r["engine"],r["qualifier"]+"/"+r["noun"]]
        if r["qualifier_prediction"]!=r["noun_prediction"]:groups.append("forecast_disagreement")
        for group in groups:
            c=result[group]
            c["n"]+=1
            c["target_"+truth]+=1
            for field in ("noun_prediction","qualifier_prediction","crm_prediction"):
                c[field]+=r[field]==truth
    return dict(result)


if __name__=="__main__":
    if sys.argv[1]=="literal":
        labels=json.loads((HERE.parent/"first-date.json").read_text())["labels"]
    elif sys.argv[1]=="semantic":
        labels={r["id"]:r["label"] for r in json.loads((HERE.parent/"paired.json").read_text())["rows"]}
    else: raise SystemExit("use literal or semantic")
    result=score(labels)
    (HERE/f"metrics-{sys.argv[1]}.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(result["all"],result["forecast_disagreement"])
