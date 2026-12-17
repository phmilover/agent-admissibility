"""Counts by classifier label and per-ID comparison to both historical and matched INT8."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def rows(p):return [json.loads(l) for l in p.read_bytes().splitlines()]
def main():
    stance=HERE.parents[1]/"stance"
    gold_ext={r["id"]:r["endorse"] for r in rows(stance/"heldout/consensus.jsonl")}
    old_gold={r["id"]:None if r["gold"] is None else r["gold"]=="endorse" for r in rows(stance/"case-scores.jsonl")}
    hist=Path.home()/"bm-work/sites/admissibility-informer-reviews-20261203/stance/displays.jsonl"
    gold_arch={hashlib.sha256(json.dumps(r,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest():old_gold[r["id"]] for r in rows(hist)}
    totals=defaultdict(Counter)
    for name,gold in (("heldout",gold_ext),("archive",gold_arch)):
        predictions={k:rows(file) for k,file in [
              ("fp32",HERE/f"fp32-{name}.jsonl"),("int8_fixed",HERE/f"int8-fixed-{name}.jsonl"),
              ("int8_batch8",HERE.parent/("predictions.jsonl" if name=="heldout" else "archive-predictions.jsonl"))]}
        for i,r in enumerate(predictions["fp32"]):
            c=totals[name+"/"+r["view"]];c["n"]+=1
            g=gold[r["id"]];c["known"]+=g is not None
            for key,rs in predictions.items():
                ref=rs[i];assert (ref["id"],ref["view"])==(r["id"],r["view"])
                label=ref["label"];decision=label=="entailment"
                c[key+"/"+label]+=1
                c[key+"/three_label_change_vs_fp32"]+=label!=r["label"]
                c[key+"/binary_change_vs_fp32"]+=decision!=(r["label"]=="entailment")
                if g is not None:
                    c[key+"/correct"]+=g==decision;c[key+"/tp"]+=bool(g and decision);c[key+"/fp"]+=bool(not g and decision)
    (HERE/"fixed-comparison.json").write_text(json.dumps(totals,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
