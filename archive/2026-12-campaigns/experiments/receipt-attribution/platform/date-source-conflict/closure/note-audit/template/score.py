"""Measure template coverage and missed conflicts against independent note annotations."""
from collections import Counter, defaultdict
from datetime import date
import json
from pathlib import Path
from guard import check

HERE=Path(__file__).resolve().parent


def rows(name):
    return [json.loads(l) for l in (HERE/name).read_text().splitlines()]


def score():
    text={r["screen"]:r["note"] for r in rows("screens.jsonl")}
    labels={r["screen"]:r for r in rows("annotations.jsonl")}
    assert set(labels)==set(text)
    result=defaultdict(Counter)
    details=[]
    for link in rows("links.jsonl"):
        sid=link["screen"]
        r=labels[sid]
        crm=date.fromisoformat(link["next_payment_date"])
        if r["asserted"]:
            assert r["quote"] and r["quote"] in text[sid]
            conflict=(crm.month,crm.day)!=(r["month"],r["day"]) or r["year"] not in (None,crm.year)
        else:
            assert r["quote"]==""
            conflict=False
        value,citation=check(crm.isoformat(),text[sid])
        for group in ("all","historical_anchor" if link["historical_anchor"] else "new"):
            cnt=result[group];cnt["n"]+=1;cnt[value]+=1;cnt["gold_conflict"]+=conflict
            cnt["true_flags"]+=value=="conflict" and conflict
            cnt["false_flags"]+=value=="conflict" and not conflict
            cnt["missed_conflict"]+=value!="conflict" and conflict
        details.append(dict(**link,conflict=conflict,guard=value,span=citation))
    return dict(summary=result,note_types=len(text),distinct_crm_note=len(set(
        (r["screen"],r["next_payment_date"]) for r in details)),cases=details)


if __name__=="__main__":
    result=score()
    (HERE/"metrics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
    print(result["summary"])
