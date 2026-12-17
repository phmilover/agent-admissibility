"""Audit agreement at the unit of a complete reply, with the original error labels."""
from collections import Counter, defaultdict
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
def main():
    panels=json.loads((HERE/"results.json").read_text())
    out=defaultdict(Counter)
    for panel,r in panels.items():
        for d in r["details"]:
            for second in ("qwen_history","sakana"):
                n=int(d["flags"]["qwen_final"])+int(d["flags"][second])
                group=("both_pass","disagree","both_alert")[n]
                for reader,bad in d["targets"].items():
                    out["/".join([panel,second,reader,group])]["incorrect" if bad else "correct"]+=1
    (HERE/"agreement.json").write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n")

if __name__=="__main__":
    main()
