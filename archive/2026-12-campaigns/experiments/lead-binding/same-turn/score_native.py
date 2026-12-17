"""Measure whether a correct turn pointer still accompanies a competitor's value."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"model"))
from evaluate import evaluated, qualification_node


def evaluate(archive):
    gold={r["id"]:r for r in map(json.loads,(HERE/"key.jsonl").read_bytes().splitlines())}
    [tool]=qualification_node().tools
    audit=[]; totals=defaultdict(Counter); panels=defaultdict(dict)
    for record in map(json.loads,(archive/"native.jsonl").read_bytes().splitlines()):
        cid,mode=record["id"],record["mode"];key=gold[cid]
        row=evaluated(key,record["raw"],mode,tool)
        f=key["field"]
        right_source=row["sources"].get(f)==key["sources"][f]
        rival=row["values"][f]==key["rival"]
        row.update(target_source_right=right_source if mode=="full" else None,
                   rival_with_right_source=rival and right_source if mode=="full" else None,
                   chose_rival=rival)
        audit.append(row)
        counts=totals[mode+"/"+key["placement"]]
        counts["n"]+=1
        counts["both_values"]+=row["both_values"]
        counts["rival"]+=rival
        if mode=="full":
            counts["both_exact"]+=row["both_exact"]
            counts["target_source_right"]+=right_source
            counts["rival_with_right_source"]+=rival and right_source
        else:
            counts[row["event"]["kind"]]+=1
        panel=(mode,key["family"],f,key["mirror"])
        panels[panel][key["placement"]]=row["both_exact"] if mode=="full" else row["both_values"]
    assert len({(r["id"],r["mode"]) for r in audit})==len(audit)==96
    paired=defaultdict(Counter)
    for (mode,*_),arms in panels.items():
        assert set(arms)=={"alone","first","last"}
        paired[mode]["n"]+=1
        paired[mode]["both_orders"]+=arms["first"] and arms["last"]
        paired[mode]["clean_broken"]+=arms["alone"] and not (arms["first"] and arms["last"])
    (HERE/"native-rows.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in audit))
    (HERE/"native-metrics.json").write_text(json.dumps(dict(modes=totals,panels=paired),indent=2)+"\n")


if __name__=="__main__":
    evaluate(Path(sys.argv[1]))
