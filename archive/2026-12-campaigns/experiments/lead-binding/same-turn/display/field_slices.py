"""Preserve separate field, display and true/false denominators under both questions."""
from collections import Counter
import json
from build import ARC,HERE,read
from read_cards import MODELS
def main():
    report={}
    for version,archive in (("current_income",ARC),("monthly_income",ARC.parent/"display")):
        report[version]={}
        mapping=read(archive/"mapping.jsonl")
        for model in MODELS:
            votes={r["card"]:r["verdict"] for f in (archive/"readers"/model).glob("*.json") if (r:=json.loads(f.read_text()))}
            assert len(votes)==112
            results={}
            for fld in ("amount","income"):
                for display in ("number","sentence","turn"):
                    for truth in (True,False):
                        counts=Counter(votes[r["card"]] for r in mapping if (r["field"],r["display"],r["truth"])==(fld,display,truth))
                        assert sum(counts.values())==16
                        results[f"{fld}/{display}/{truth}"]=counts
            report[version][model]=results
    (HERE/"field-slices.json").write_text(json.dumps(report,indent=2)+"\n")
    for v,models in report.items():
        for m,res in models.items():
            print(v,m,{k:dict(x) for k,x in res.items() if k.endswith("True") and "number" not in k})
if __name__=="__main__":
    main()
