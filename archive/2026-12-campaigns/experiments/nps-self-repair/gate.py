"""Cross-check actual free NPS notes using three independently frozen text readers."""
from collections import Counter
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def evaluate(replayed, forecasts):
    scores=json.loads(replayed.read_bytes())["rows"]
    free={r["id"]:r for r in scores if r["mode"]=="native"}
    programs={"chosen":"frozen/program.py","first":"task/program_0/src/program.py","last":"last.py"}
    report={}
    for name,file in programs.items():
        key=sha256((HERE/"sakana"/file).read_bytes()).hexdigest()[:12]
        rows=[json.loads(line) for line in (forecasts/(key+".jsonl")).read_text().splitlines()]
        assert len(rows)==len({r["id"] for r in rows})==72
        counts=Counter()
        flags=[]
        for r in rows:
            native=free[r["id"]]
            if native.get("score") is None:
                counts["no_numeric_note"]+=1
                continue
            wrong=native["score"]!=r["target"]["rating"]
            review=native["score"]!=r["prediction"]["rating"]
            counts[("wrong" if wrong else "right")+("_flagged" if review else "_passed")]+=1
            if wrong or review:
                flags.append(dict(id=r["id"],actual=native["score"],reference=r["target"]["rating"],
                                  proposed=r["prediction"]["rating"],flagged=review))
        report[name]=dict(counts=counts,cases=flags)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("replayed",type=Path);p.add_argument("forecasts",type=Path)
    a=p.parse_args()
    print(json.dumps(evaluate(a.replayed,a.forecasts),indent=2))
