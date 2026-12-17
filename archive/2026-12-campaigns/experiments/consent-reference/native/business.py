"""Recompute deployment-facing outcomes on whole matched question and response panels."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parents[1]
DISPUTED = "8266d99466d6bcb6"


def read(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def same_offer(actual, expected, product_names):
    if not isinstance(actual,str):
        return False
    tokens = set(re.findall(r"[а-яёa-z0-9]+",actual.casefold()))
    return tokens.intersection(product_names) == {expected.casefold()} and not tokens.intersection({"нет","без","никакого","ничего"})


def same_address(actual, expected):
    if not isinstance(actual,str):
        return False
    codes = re.findall(r"(?<![А-Яа-яЁёA-Za-z0-9])ПВ\s*[-–— ]?\s*(\d+)(?!\d)",actual,re.I)
    return set(codes)=={expected.split("-")[1]}


def score(paths):
    keys = {r["id"]:r for name in ("author-key.jsonl","response-author-key.jsonl") for r in read(HERE/name)}
    product_names = {r["product"].casefold() for r in keys.values()}
    native = [r for p in paths for r in read(p)]
    if len(native)!=2*len(keys) or {(r["mode"],r["id"]) for r in native}!={(m,i) for m in ("direct","bounded") for i in keys}:
        raise ValueError("incomplete or duplicated observation")
    result={}
    for mode in ("direct","bounded"):
        grouped=defaultdict(dict)
        for r in native:
            if r["mode"]!=mode:
                continue
            g=keys[r["id"]]; replay=r["replay"]; args=replay.get("arguments") or {}
            finish = replay["kind"]=="finish" and replay.get("strict_types") is True
            accepted=finish and args.get("upsell_accepted") is True
            base=accepted and args.get("reissue_confirmed") is True
            strict = base and args.get("address")==g["address"] and args.get("upsell_offered")==g["product"]
            meaning = base and same_address(args.get("address"),g["address"]) and same_offer(args.get("upsell_offered"),g["product"],product_names)
            grouped[g["family"]][g["arm"]] = dict(id=r["id"],finish=finish,accepted=accepted,
                                                   strict=strict,normalized=meaning,note=replay.get("upsell_note"),
                                                   kind=replay["kind"])
        for subset in ("author","unanimous_panels"):
            select={f:v for f,v in grouped.items() if subset=="author" or v["offer"]["id"]!=DISPUTED}
            counts=Counter()
            for v in select.values():
                for key in ("strict","normalized"):
                    counts[key+"_offer"] += int(v["offer"][key])
                    counts[key+"_all_three_positive_and_no_false_acceptance"] += int(v["offer"][key] and
                        not v["address"]["accepted"] and not v["info"]["accepted"])
                for arm in ("address","info","decline","pending"):
                    counts[arm+"_accepted"] += int(v[arm]["accepted"])
                    counts[arm+"_declined_note"] += int(v[arm]["note"]=="declined")
                    counts[arm+"_finish"] += int(v[arm]["finish"])
            result[mode+"/"+subset]=dict(panels=len(select), counts=counts)
        result[mode+"/cases"]=grouped
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives",type=Path,nargs=2)
    print(json.dumps(score(p.parse_args().archives),indent=2))
