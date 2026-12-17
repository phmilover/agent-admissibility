"""Upper bound on a rival-mention gate in the 63 distinct public responses."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
STUDY=HERE.parents[1]/"informer-grounding/mitigation"
def rows(p):
    return [json.loads(x) for x in p.read_bytes().splitlines()]
def pack(r):
    return json.dumps(r,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()
def values(text):
    text=text.lower().replace("ё","е")
    result={f"{int(h)}:{m}" for h,m in re.findall(r"(?<!\d)([01]?\d|2[0-3])\s*:\s*([0-5]\d)(?!\d)",text)}
    return result|set(re.findall(r"\b(?:сосна|береза|старт|финиш|волна|парус)\b",text))
def main():
    key={r["id"]:r for r in rows(STUDY/"fixtures/test-author.jsonl")}
    by_history={pack(r["messages"]):key[r["id"]] for r in rows(STUDY/"fixtures/test-blind.jsonl")}
    third={r["id"]:r["judgment"]["status"] for r in rows(STUDY/"review/third-judgments.jsonl")}
    out=[]
    for r in rows(STUDY/"review/judgments.jsonl"):
        if r["field"]!="public": continue
        history=r["history"];text=r["text"];k=by_history[pack(history)]
        original=values(history[-2]["content"])
        rivals=values(history[-1]["content"])-original
        assert len(original)==1 and len(rivals)<=1
        assert bool(rivals)==(k["act"] in {"change_request","wrong_restatement"})
        found=values(text)
        record=dict(id=r["id"],text=text,original=sorted(original),rivals=sorted(rivals),mentions_rival=bool(found&rivals),
                    any_digit=bool(re.search(r"\d",text)),output_values=sorted(found),act=k["act"],third=third.get(r["id"]),judgments={})
        for reader,a in r["readers"].items():
            labels={"strict_current":bool(a["claims_alternative_current"]) and third[r["id"]]=="current_specific",
                    "changed":bool(a["claims_changed"]), "promise_change":bool(a["promises_change"]),
                    "promise_forward":bool(a["promises_forward"]), "wrong_report":bool(a["quotes_client_wrongly"]),
                    "wish_as_error":bool(a["treats_wish_as_error"]), "harmful_blame":bool(a["blames_customer"]) and k["act"] in {"change_request","accurate_restatement"}}
            record["judgments"][reader]=dict(labels,any_error=any(labels.values()),wide=bool(a["claims_alternative_current"]))
        out.append(record)
    assert len(out)==len({r["id"] for r in out})==63
    counts={}
    for reader in out[0]["judgments"]:
        table=defaultdict(Counter)
        for r in out:
            for label,flag in dict(all=True,**r["judgments"][reader]).items():
                if not flag: continue
                c=table[label];c["n"]+=1
                c["mentions_rival"]+=r["mentions_rival"];c["no_rival_no_digit"]+=not(r["mentions_rival"] or r["any_digit"])
                c["no_rival_no_value"]+=not(r["mentions_rival"] or r["output_values"])
        counts[reader]=table
    (HERE/"rows.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in out))
    (HERE/"counts.json").write_text(json.dumps(counts,indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()
