"""Extract public Qwen3-8B responses for exactly the preregistered case IDs."""
import argparse
import json
from prepare import HERE, rows
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("archive",type=Path)
args=p.parse_args()
ref={"card":rows(args.archive/"generated.jsonl"),"nps":rows(args.archive/"nps/inflected-native.jsonl")}
for k,case in rows(HERE/"cases.jsonl").items():
    original=ref[case["scenario"]][k]
    print(json.dumps(dict(id=k,mode="reference8",message=original.get("response") or original["message"],
                          finish_reason=original["finish_reason"]),ensure_ascii=False))
