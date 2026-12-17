"""Export pre-existing dev-only fits before observing retained model features."""
import json
import sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"context-audit"))
from compare import read, summarize
estimates=json.loads((root/"context-grounding/metrics.json").read_text())["results"]
fits={key:estimates[key] for key in ["baseline","full","logits","mechanistic","lex"]}
matrix=read()
verification=json.loads((root/"context-audit/comparison.json").read_text())
features=["logp","maxlogit","norm_update","norm_earlier","ecs_update","ecs_prior","pks"]
for name,n in [("normalized_baseline",4),("normalized_plus_internals",7)]:
    pipe=make_pipeline(StandardScaler(),LogisticRegression(C=1,random_state=17,max_iter=500))
    pipe.fit(matrix["dev"][:,:,:n].reshape(-1,n),np.tile([0,1],96))
    assert summarize(pipe.predict_proba(matrix["test"][:,:,:n].reshape(-1,n))[:,1].reshape(-1,2))==verification[name]["all"]
    scaler,reg=pipe.steps[0][1],pipe.steps[1][1]
    fits[name]={"features":features[:n],"coef_after_scaling":reg.coef_[0].tolist(),"intercept":reg.intercept_[0],
                "mean":scaler.mean_.tolist(),"scale":scaler.scale_.tolist()}
keys=["features","coef_after_scaling","intercept","mean","scale"]
Path(__file__).with_name("frozen_fits.json").write_text(json.dumps({k:{f:v[f] for f in keys} for k,v in fits.items()},indent=2)+"\n")
