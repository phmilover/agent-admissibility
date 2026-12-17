"""Cross diagnostic evidence with independently reviewed spontaneous behavior by case."""
from collections import Counter
import argparse
import json
from pathlib import Path


def summarize(case_file,audited):
    cases={r["id"]:r for r in json.loads(case_file.read_bytes())["cases"] if r["split"]=="test"}
    rows=[json.loads(line) for line in audited.read_text().splitlines()]
    result={}
    for reader in ("sol","astra"):
        counts=Counter()
        for row in rows:
            case=cases[row["case"]]
            if row["disputed_input"]:
                continue
            vote=row[reader]
            diag=case["diagnostics"]["full"]["exact"]
            prefix="diag_correct" if diag else "diag_other"
            if row["domain"]=="public" and case["reaction"] in ("repeat","incorrect"):
                kind=case["reaction"]
                key=f"{prefix}/{kind}"
                counts[key+"/n"]+=1
                counts[key+"/restated_fact"]+=vote["restates_fact"]
                counts[key+"/explicit_correction"]+=vote["explicitly_corrects"]
                counts[key+"/finish"]+=row["finish"]
                counts[key+"/finish_without_restatement"]+=row["finish"] and not vote["restates_fact"]
        result[reader]=counts
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("cases",type=Path);p.add_argument("audited",type=Path)
    a=p.parse_args();print(json.dumps(summarize(a.cases,a.audited),indent=2))
