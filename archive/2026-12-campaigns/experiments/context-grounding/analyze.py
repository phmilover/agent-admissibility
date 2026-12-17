"""Fit frozen diagnostic models on dev and report episode-paired test outcomes."""
import json
from pathlib import Path
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rows=[json.loads(line) for line in Path("observations.jsonl").read_text().splitlines()]
cases=[json.loads(line) for line in Path("cases.jsonl").read_text().splitlines()]
assert [(r["split"],r["id"]) for r in rows]==[(r["split"],r["id"]) for r in cases]
assert all([v["kind"] for v in r["candidates"]]==["stale","current"] for r in rows)
logits=["logp","maxlogit"]
lex=["in_earlier","in_update"]
ecs=["ecs_update","ecs_prior"]
pks=["pks"]
models={"likelihood":["logp"],"maxlogit":["maxlogit"],"logits":logits,"lex":lex,"ecs":ecs,"pks":pks,"mechanistic":ecs+pks,
        "baseline":logits+lex,"full":logits+lex+ecs+pks}
train=[r for r in rows if r["split"]=="dev"]
test=[r for r in rows if r["split"]=="test"]
y=np.tile([0,1],len(test))
assert len(train)==len(test)==96
results={}
predictions=[{"id":r["id"],"split":r["split"],"service":r["service"],
              "generation_outcome":r["generation_outcome"],"scores":{}} for r in test]
pair_metrics={}
for name,keys in models.items():
    def matrix(data):
        return np.array([[c[k] for k in keys] for r in data for c in r["candidates"]])
    estimator=make_pipeline(StandardScaler(), LogisticRegression(C=1,random_state=17,max_iter=500))
    estimator.fit(matrix(train),np.tile([0,1],len(train)))
    p=estimator.predict_proba(matrix(test))[:,1]
    predict=(p>=0.5).astype(int)
    pairs=(predict==y).reshape(-1,2).all(1)
    pair_metrics[name]=pairs
    rank=p.reshape(-1,2)
    results[name]={"pair_correct":int(pairs.sum()),"false_allow":int(predict[::2].sum()),
             "false_hold":int((1-predict[1::2]).sum()),"rank_correct":int((rank[:,1]>rank[:,0]).sum()),
             "rank_ties":int((rank[:,1]==rank[:,0]).sum()),"auc":float(roc_auc_score(y,p)),
             "features":keys,"coef_after_scaling":estimator.steps[-1][1].coef_[0].tolist(),
             "intercept":estimator.steps[-1][1].intercept_[0],"mean":estimator.steps[0][1].mean_.tolist(),
             "scale":estimator.steps[0][1].scale_.tolist()}
    for row,scores in zip(predictions,rank):
        row["scores"][name]={"stale":float(scores[0]),"current":float(scores[1])}
for name,keys in {"literal_update":["in_update"],"literal_any":lex}.items():
    p=np.array([max(c[k] for k in keys) for r in test for c in r["candidates"]])
    results[name]={"pair_correct":int((p==y).reshape(-1,2).all(1).sum()),"false_allow":int(p[::2].sum()),
                   "false_hold":int((1-p[1::2]).sum())}
diff=pair_metrics["full"].astype(int)-pair_metrics["baseline"].astype(int)
bootstrap=np.random.default_rng(17).choice(diff,size=(10000,len(test)),replace=True).mean(1)
summary={"test_dialogues":len(test),"results":results,"full_minus_baseline":{"gain":int((diff==1).sum()),
         "loss":int((diff==-1).sum()),"delta":diff.mean(),"ci":np.quantile(bootstrap,[.025,.975]).tolist()},
         "greedy_outcomes":{s:dict(Counter(r["generation_outcome"] for r in rows if r["split"]==s)) for s in ["dev","test"]}}
Path("metrics.json").write_text(json.dumps(summary,indent=2)+"\n")
Path("predictions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in predictions))
print(json.dumps({k:v["pair_correct"] for k,v in results.items()}),summary["full_minus_baseline"],summary["greedy_outcomes"])
