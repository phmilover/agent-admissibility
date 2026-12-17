"""Rescore identical prospective predictions after independent review of product wording."""
import argparse
from pathlib import Path
from frozen import HERE, read_rows
from evaluate import evaluate
from replay import save

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('predictions',type=Path)
p.add_argument('out',type=Path)
args=p.parse_args()
cases=read_rows(HERE.parent/'consent-transfer/cases.jsonl')
pred=read_rows(args.predictions)
results={}
for name,file in (("named_product","labels.jsonl"),("permission_as_no_offer","permission-sensitivity-labels.jsonl")):
    labels=read_rows(HERE.parent/'offer-semantics'/file)
    results[name]=evaluate(cases,pred,labels)
    ids = [k for k in pred if cases[k]["split"]=="test" and "upsell_accepted" in labels[k]["wrong_fields"]]
    results[name]["test"]["incorrect_upsell_accepted"] = dict(n=len(ids),strict_held={
        method:sum(pred[k]["flag"][method]["strict"] for k in ids) for method in ("layer25","text")})
save(args.out,results)
