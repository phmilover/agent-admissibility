"""Restrict source comparisons to the same eight externally scored Sakana families."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from paired_intervals import summarize


def compare(sakana, diagnostic, shapley, key):
    out, delta = defaultdict(Counter), defaultdict(lambda:defaultdict(list))
    for k, s in sakana.items():
        g = key[k]
        for field in ("resolved","escalate"):
            gold = g[field + "_turn"]
            src, measured, exact = s["fields"][field], diagnostic[k,field], shapley[k,field]
            if s["family"] != g["family"] or src["gold"] != gold:
                raise ValueError(f"source mismatch for {k}")
            def turn(j):
                return g["mask_indices"][j] + 1 if j is not None else None
            if turn(measured["gold_source"]) != gold:
                raise ValueError("unmatched source index")
            preds = {name:src[name] for name in ("sakana","lexical","prior_user")}
            preds.update(sparse=turn(measured["top"]),loo=turn(measured["loo_top"]),shapley=turn(exact["top"]))
            c = out[field]
            c["field_decisions"] += 1
            for name,pred in preds.items():
                c[name + "_correct"] += int(pred == gold)
            for name in ("sparse","loo","shapley"):
                delta[field + "/" + name + "_minus_sakana"][g["family"]].append(int(preds[name] == gold)-int(src["sakana"] == gold))
    return dict(counts=out, paired={k:summarize(v) for k,v in delta.items()})


if __name__ == "__main__":
    def lines_by_id(path):
        return {r['id']:r for r in map(json.loads,Path(path).open())}
    def claims(path):
        return {(r['id'],r['field']):r for r in json.loads(Path(path).read_text())['rows']}
    result = compare(lines_by_id(sys.argv[1]),claims(sys.argv[2]),claims(sys.argv[3]),lines_by_id(sys.argv[4]))
    print(json.dumps(result,indent=2))
