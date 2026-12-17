"""Publish text risks for every potential finish before native-call availability."""
import json
from pathlib import Path
import sys
import numpy as np
from frozen import HERE, read_rows, score_text

cases = read_rows(Path(sys.argv[1]))
config = json.loads((HERE / "model.json").read_text())
texts = [r["messages"][-1] for r in cases.values()]
assert all(r["role"]=="user" for r in texts)
with np.load(HERE / "weights.npz",allow_pickle=False) as w:
    risk = score_text([r["content"] for r in texts],config,w)
for k,x in zip(cases,risk,strict=True):
    print(json.dumps({"id":k,"risk":float(x),"hold_strict":bool(x>config["cutoffs"]["text"]["strict"]),
                      "hold_recall90":bool(x>=config["cutoffs"]["text"]["recall90"])}))
