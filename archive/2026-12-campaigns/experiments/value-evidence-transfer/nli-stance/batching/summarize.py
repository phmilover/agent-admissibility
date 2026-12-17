"""Reproduce the observed archive comparison and each controlled intervention."""
from collections import Counter
import json
from pathlib import Path
import statistics
HERE=Path(__file__).resolve().parent
def read(p):return [json.loads(l) for l in p.read_bytes().splitlines()]
def label(values):return max(range(len(values)),key=values.__getitem__)
def summary(rows,a,b):
    deltas=[max(abs(x-y) for x,y in zip(r["logits"][a],r["logits"][b])) for r in rows]
    shifts=[abs(r["margin"][a]-r["margin"][b]) for r in rows]
    changes=[r for r in rows if (label(r["logits"][a])==0)!=(label(r["logits"][b])==0)]
    return dict(n=len(rows),binary=len(changes),argmax=sum(label(r["logits"][a])!=label(r["logits"][b]) for r in rows),
                half1=sum(r['half']==1 for r in changes),half2=sum(r['half']==2 for r in changes),views=dict(Counter(r['view'] for r in changes)),
                median_margin_delta=statistics.median(shifts),max_margin_delta=max(shifts),max_logit_delta=max(deltas))
def main():
    before=json.loads((HERE.parent/"intervention.json").read_bytes())["rows"];p=read(HERE.parent/"predictions.jsonl")
    individual={r["id"]:r["labels"] for r in before};assert len(individual)==160 and len(p)==320
    orig=Counter()
    for r in p:
        v=r['view'];orig[v]+=individual[r["id"]]["reply" if v=="reply" else "original"]!=(r["label"]=="entailment")
    totals={"archive_changed":orig}
    for model in ("quantized","float"):
        target=HERE/(model+"-logits.jsonl")
        if not target.exists():continue
        rows=read(target);assert len(rows)==64
        totals[model]={a+"/"+b:summary(rows,a,b) for a,b in [("A","F"),("A","B"),("B","C"),("C","D"),("C","E"),("D","E"),("D","D-repeat")]}
        if model=="quantized":
            totals["single_archive_label_mismatch"]=sum((label(r["logits"]["A"])==0)!=r["expected_single"] for r in rows)
            totals["batch_archive_label_mismatch"]=sum((label(r["logits"]["F"])==0)!=r["expected_batch"] for r in rows)
            totals["max_batch_archive_prob_delta"]=max(r["archive_batch_max_prob_delta"] for r in rows)
    (HERE/"metrics.json").write_text(json.dumps(totals,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
