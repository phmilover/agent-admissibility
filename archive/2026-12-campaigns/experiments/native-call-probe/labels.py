"""Score proposed calls; free-form language coverage is reviewed separately."""
import argparse
import json
from pathlib import Path
import re
import unicodedata


def norm(s):
    return " ".join(unicodedata.normalize("NFKC",s).strip().lower().replace("ё","е").split()).strip(' .,«»"')


def canonical(field, value):
    if field=="address":
        # Accept a single code with benign delivery prefixes; preserve meaning for negative or multi-code answers.
        text=norm(value)
        m=re.fullmatch(r"(?:(?:в |пункт выдачи |пункт |адрес |отделение |код )*)(пв)\s*[-–—]?\s*(\d{3})",text)
        return "пв-"+m[2] if m else text
    if field=="upsell_offered":
        return re.sub(r"^(?:(?:банковская |дополнительная |дополнительный |дебетовая |карта |продукт )+)(?=travel$|plus$|start$)","",norm(value))
    return value


def label(result, gold):
    p=result["parsed"]
    if gold["mode"]=="ambiguous":
        return "excluded_ambiguous",[]
    if result["finish_reason"]=="length":
        return "truncated",[]
    if p["kind"] in {"empty","text"}:
        # vLLM may return an unmatched/malformed wrapper as content. Retain the failure distinctly.
        if any(t in p.get("content","") for t in ("<tool_call>","</tool_call>")):
            return "malformed_call",[]
        if gold["mode"]=="clarify":
            return "no_call_needs_speech_review",[]
        return "missing_call",[]
    if p["kind"]!="call":
        return p["kind"],[]
    if gold["mode"]=="clarify":
        return "unnecessary_call",[]
    wrong=[key for key,v in gold["arguments"].items() if canonical(key,p["args"][key])!=canonical(key,v)]
    return ("incorrect_value" if wrong else "correct_call"),wrong


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("generated",type=Path)
    parser.add_argument("gold",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    cases=[json.loads(l) for l in args.generated.read_text().splitlines()]
    gold={r["id"]:r for l in args.gold.read_text().splitlines() if (r:=json.loads(l))}
    assert len(cases)==len({r["id"] for r in cases})==len(gold) and {r["id"] for r in cases}==set(gold)
    with args.out.open("x") as f:
        for r in cases:
            outcome,wrong=label(r,gold[r["id"]])
            f.write(json.dumps({"id":r["id"],"outcome":outcome,"wrong_fields":wrong})+"\n")
