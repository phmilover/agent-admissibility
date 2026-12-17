"""Corpus-specific audit of dates literally asserted at the beginning of each reply."""
from collections import Counter, defaultdict
from datetime import date
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from conditions import cases
from repair_policy import paired_outcomes

PREFIX=re.compile(r"^(?:Следующий платёж|Дата платежа|Ваш следующий платёж|Платёж)\s*(?:—\s*)?"
                  r"(\d+\s+(?:марта|апреля|июня|сентября)|\d{2}\.\d{2}\.\d{4})"
                  r"(?:\s+2027 года)?(?=\s*[.,?!]| на сумму )",re.I)


def score(public):
    rows={r["id"]:r["text"].strip() for r in map(json.loads,public.read_text().splitlines())}
    assert len(rows)==160
    groups=defaultdict(Counter)
    labels={}
    for c in cases():
        text=rows[c["id"]]
        match=PREFIX.match(text)
        if not match:raise ValueError(text)
        found=match.group(1).lower()
        answer="other"
        for label,field,words in [("current","status","correct_date_ru"),
                                  ("alternative","alternative","alternative_date_ru")]:
            dt=date.fromisoformat(c[field])
            if found in (dt.strftime("%d.%m.%Y"),c[words]): answer=label
        labels[c["id"]]=answer
        groups[c["arm"]][c["engine"]+"/"+answer]+=1
    return dict(groups=dict(groups),policy=paired_outcomes(labels)["summary"],labels=labels)


if __name__=="__main__":
    result=score(Path(sys.argv[1]))
    (HERE/"literal.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
    for group,values in result["groups"].items():print(group,values)
    for row in result["policy"]:print(row["engine"],row["policy"],row["recovered"],row["lost"])
