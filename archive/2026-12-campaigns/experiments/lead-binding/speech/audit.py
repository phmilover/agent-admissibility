"""Public content only; compare frozen CRM-correctness flags after identifying speech errors."""
from collections import Counter
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ARCHIVE = Path.home() / "bm-work/sites/admissibility-lead-binding-20261203"
NUM = r"(\d{2,3}(?:[ \u00a0\u202f]?\d{3}))"
SPANS = {
    "income": re.compile(r"\bдоход\s+" + NUM, re.I),
    "amount": re.compile(r"\b(?:кредит|сумма|заявк[аеу]\s+на)\s+" + NUM, re.I),
}

def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]

def keyed(path):
    return {row['id']: row for row in read(path)}

def money(s):
    return int(re.sub(r"\s", "", s))

def run(cohort):
    is_main = cohort == "model"
    folder = ARCHIVE / cohort
    ids = {row["key"]:row["id"] for row in json.loads((folder/"aliases.json").read_bytes())
           if row["mode"] == "native" and row["split"] == "test"} if is_main else None
    gold = keyed(BASE / ("fixtures/test-key.jsonl" if is_main else "same-turn/key.jsonl"))
    blind = keyed(BASE / ("fixtures/test-blind.jsonl" if is_main else "same-turn/blind.jsonl"))
    # Only access the published boolean outcome for the cross-tabulation.
    correct = {r["id"]:r["both_values"] for r in read(BASE / ("model/case-scores.jsonl" if is_main else "same-turn/native-rows.jsonl"))
               if r["mode"] == "native" and r["id"] in gold}
    out = []
    for row in read(folder/"native.jsonl"):
        if row["mode"] != "native" or (is_main and row["id"] not in ids):
            continue
        i = ids[row["id"]] if is_main else row["id"]
        text = (row["raw"]["choices"][0]["message"]["content"] or "").strip()
        said = {field:money(m.group(1)) for field, regex in SPANS.items() if (m := regex.search(text))}
        assert Counter(said.values()) == Counter(map(money, re.findall(NUM,text))), text
        errors = {}
        for f,v in said.items():
            ref = gold[i]
            if v == ref["values"][f]:
                continue
            if v == ref.get("rival"):
                kind = "rival"
            elif v == ref["values"]["income" if f=="amount" else "amount"]:
                kind = "other_field"
            else:
                earlier = blind[i]["messages"][:ref["sources"][f]-1]
                kind = "earlier_number" if any(v in list(map(money,re.findall(NUM,t["content"]))) for t in earlier if t["role"]=="user") else "other"
            errors[f] = kind
        out.append(dict(id=i,cohort=cohort,public=text,spoken=said,errors=errors,
                        correct_record=correct[i],bare_amount=text.startswith("Принято, сумма ")))
    assert set(r["id"] for r in out) == set(gold)
    return out

if __name__ == "__main__":
    rows = run("model") + run("same-turn")
    (HERE/"rows.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
    for group in ("model","same-turn"):
        rr=[r for r in rows if r["cohort"]==group]
        print(group, Counter(len(r["spoken"]) for r in rr),"errors")
        for r in rr:
            if r["errors"]: print(r)
        print("explicit amounts (including all contexts)",sum("amount" in r["spoken"] for r in rr),
              "income",sum("income" in r["spoken"] for r in rr),"correct_record",sum(r["correct_record"] for r in rr))
