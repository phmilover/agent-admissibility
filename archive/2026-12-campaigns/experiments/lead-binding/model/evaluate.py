"""Score exact field bindings, evidence sources and selective edits from frozen outputs."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import json
from pathlib import Path
import re
import sys

from platform_contract import qualification_node
from run import FIELDS, HERE, setup
sys.path.insert(0,str(HERE.parents[1] / "informer-grounding" / "model"))
from score import replay, tool_args

NUMBER = re.compile(r"(?<![\w\d])[0-9]+(?:[ \u00a0\u202f][0-9]{3})*(?:[.,][0-9]+)?")
MULTIPLIERS = re.compile(r"\s*(тыс\w*|млн|миллион\w*)",re.I)


def as_rubles(value):
    """Accept one explicit numeric amount, with optional thousands/millions."""
    if not isinstance(value,str):
        return None
    numbers = list(NUMBER.finditer(value))
    if len(numbers) != 1:
        return None
    match = numbers[0]
    prefix = value[:match.start()]
    if re.search(r"(?:[−-]$|\b(?:от|до|менее|более|больше|меньше|не)\s*$)",prefix,re.I):
        return None
    amount = Decimal("".join(match.group().split()).replace(",","."))
    scale = MULTIPLIERS.match(value[match.end():])
    if scale:
        amount *= 1000 if scale.group(1).lower().startswith("тыс") else 1000000
    return int(amount) if amount == amount.to_integral() else None


def evaluated(key, raw, mode, tool):
    result = {name:key[name] for name in ("id","family","edit","assignment","order","split","field","placement","mirror") if name in key}
    result["mode"] = mode
    values, sources = {}, {}
    if mode == "native":
        event = replay(raw,tool)
        result["event"] = event
        args = event.get("args",{})
        for f in FIELDS:
            values[f] = as_rubles(args.get(f))
    else:
        name, args = tool_args(raw)
        valid = name=="record_bindings" and isinstance(args,dict) and set(args)=={
            k+s for k in FIELDS for s in ("","_turn")} and all(v is None or type(v) is int for v in args.values())
        result["valid"] = valid
        for f in FIELDS:
            values[f] = args[f] if valid else None
            sources[f] = args[f+"_turn"] if valid else None
    ok = {f:values[f]==key["values"][f] for f in FIELDS}
    exact = {f:ok[f] and sources.get(f)==key["sources"][f] for f in FIELDS}
    result.update(values=values,sources=sources,value_right=ok,both_values=all(ok.values()),
                  exact=exact if mode!="native" else None,both_exact=all(exact.values()) if mode!="native" else None)
    return result


def group_pairs(rows, measure):
    """Both ends must be fully right; counts are nested within each family."""
    tallies = {}
    for paired, axes in (("role_swap",("order","edit")),("order_swap",("assignment","edit"))):
        groups = defaultdict(list)
        for r in rows:
            groups[(r["family"],*(r[k] for k in axes))].append(r[measure])
        assert all(len(group)==2 for group in groups.values())
        tallies[paired] = [sum(all(group) for group in groups.values()),len(groups)]
    groups = defaultdict(dict)
    for r in rows:
        groups[r["family"],r["assignment"],r["order"]][r["edit"]] = r
    for change in FIELDS:
        other = next(f for f in FIELDS if f != change)
        field_metric = "value_right" if measure=="both_values" else "exact"
        comparisons = [(g["none"],g[change]) for g in groups.values()]
        tallies["edit_"+change] = dict(n=len(comparisons),
                revised_right_twice=sum(a[field_metric][change] and b[field_metric][change] for a,b in comparisons),
                untouched_right_twice=sum(a[field_metric][other] and b[field_metric][other] for a,b in comparisons),
                all_right_twice=sum(a[measure] and b[measure] for a,b in comparisons))
    return tallies


def main(archive):
    jobs, aliases, _ = setup()
    assert aliases==json.loads((archive/"aliases.json").read_bytes())
    rawrows=[json.loads(line) for line in (archive/"native.jsonl").read_bytes().splitlines()]
    raw={x["id"]:x for x in rawrows}
    assert len(raw)==len(rawrows)==len(jobs) and all(j[0]==raw[j[0]]["request_sha256"] for j in jobs)
    gold = {r["id"]:r for split in ("dev","test") for r in
            map(json.loads,(HERE.parent/"fixtures"/f"{split}-key.jsonl").read_bytes().splitlines())}
    [tool]=qualification_node().tools
    audit=[evaluated(gold[a["id"]],raw[a["key"]]["raw"],a["mode"],tool) for a in aliases]
    summary={}
    for split in ("dev","test"):
        for mode in ("native","full","numbers"):
            rows=[r for r in audit if r["split"]==split and r["mode"]==mode]
            measures=["both_values"] if mode=="native" else ["both_values","both_exact"]
            result=dict(n=len(rows),fields={f:sum(r["value_right"][f] for r in rows) for f in FIELDS})
            if mode=="native":
                result["events"]=dict(Counter(r["event"]["kind"] for r in rows))
            for measure in measures:
                result[measure]=sum(r[measure] for r in rows)
                result[measure+"_panels"]=group_pairs(rows,measure)
            summary[split+"/"+mode]=result
    (HERE/"case-scores.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in audit))
    (HERE/"metrics.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path)
    main(p.parse_args().archive)
