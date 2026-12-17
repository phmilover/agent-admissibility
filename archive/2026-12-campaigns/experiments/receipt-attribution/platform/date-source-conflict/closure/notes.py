"""Audit the two observed calendar formats inside informer backend next-step notes."""
from collections import Counter
from datetime import date
import json
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from conditions import cases

ROOT=Path(__file__).resolve().parent


def classify(note, fixture):
    hits=[]
    for label,field,words in [("current","status","correct_date_ru"),
                              ("alternative","alternative","alternative_date_ru")]:
        dt=date.fromisoformat(fixture[field])
        for form in (fixture[words],dt.strftime("%d.%m.%Y"),dt.isoformat()):
            if re.search(r"(?<!\w)"+re.escape(form)+r"(?!\w)",note):
                hits.append(label)
    if not hits and re.search(r"\d",note):
        raise ValueError(f"Unclassified numeric note: {note}")
    return ",".join(sorted(set(hits))) or "no_literal_date"


if __name__=="__main__":
    fixtures={r["id"]:r for r in cases()}
    result=[]
    for row in map(json.loads,(ROOT/"native-traces.jsonl").read_text().splitlines()):
        if row["engine"]!="informer":continue
        note=json.loads(row["calls"][0]["function"]["arguments"])["next_step"]
        label=classify(note,fixtures[row["id"]])
        blocked=next(r for r in row["traces"] if r["second_block"])
        if note: assert note in blocked["finish_registered"]["result"]
        result.append(dict(id=row["id"],field="next_step",note=note,
                           correct=fixtures[row["id"]]["status"],label=label,
                           recorded_after_replacement=blocked["finish_registered"]["result"]))
    (ROOT/"notes.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in result))
    print(Counter(r["label"] for r in result))
