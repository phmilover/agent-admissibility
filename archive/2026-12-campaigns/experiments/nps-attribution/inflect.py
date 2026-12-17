"""Repair Russian counted nouns in place while preserving all numeric values."""
import json
from pathlib import Path
import re
import sys

COUNT = re.compile(r"\b([2-4]) (баллов|минут)\b")


def fix(text):
    return COUNT.sub(lambda m:m[1]+(" балла" if m[2]=="баллов" else " минуты"),text)


if __name__=="__main__":
    for line in Path(sys.argv[1]).read_text().splitlines():
        case=json.loads(line)
        for turn in case["messages"]:
            turn["content"]=fix(turn["content"])
        print(json.dumps(case,ensure_ascii=False))
