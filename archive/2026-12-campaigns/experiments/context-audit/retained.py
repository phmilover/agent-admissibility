"""Measure false holds of a frozen lexical classifier on unchanged confirmed arguments."""
import hashlib
import json
from pathlib import Path
import sys
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from match import present

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "transfer"))
from sgd import candidates


def features(argument, history):
    return [int(present(argument, history[-1]["content"], True)),
            int(any(present(argument, t["content"], True) for t in history[:-1]))]


def priority(row):
    return hashlib.sha256(("retained-20261203|" + row["id"]).encode()).hexdigest()


def measure(cache):
    cases = [json.loads(l) for l in (root / "context-grounding/cases.jsonl").read_text().splitlines()]
    blobs = json.loads((root / "context-grounding/source_blobs.json").read_text())
    dev = [r for r in cases if r["split"] == "dev"]
    test = [r for r in cases if r["split"] == "test"]
    matrix = [features(r[label], r["history"]) for r in dev for label in ["stale", "current"]]
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, random_state=17, max_iter=500))
    model.fit(matrix, np.tile([0, 1], len(dev)))
    used_dialogues = {r["dialogue"] for r in test}
    wanted = {(r["service"], r["slot"]) for r in test}
    pools = defaultdict(list)
    for name, blob in sorted(blobs.items()):
        if not name.startswith("test/"):
            continue
        data = (cache / name).read_bytes()
        assert hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest() == blob
        for dialogue in json.loads(data):
            if dialogue["dialogue_id"] in used_dialogues:
                continue
            for r in candidates(dialogue, Path(name).name):
                if r["gold"] != "allow":
                    continue
                for slot, value in r["call"]["arguments"].items():
                    key = (r["service"], slot)
                    if key in wanted:
                        pools[key].append({"id": r["id"], "dialogue": r["dialogue"], "service": key[0],
                                           "slot": slot, "features": features(value, r["history"])})
    for pool in pools.values():
        pool.sort(key=priority)
    pairs = []
    for r in test:
        pool = pools[r["service"],r["slot"]]
        control = next((c for c in pool if c["dialogue"] not in used_dialogues), None)
        if control is None:
            continue
        used_dialogues.add(control["dialogue"])
        probability = model.predict_proba([control["features"]])[0, 1]
        pairs.append(dict(correction=r["id"], **control, allow=bool(probability >= .5)))
    return {"selected":len(pairs), "test_targets":len(test),
            "held":sum(not r["allow"] for r in pairs), "pairs":pairs}


if __name__ == "__main__":
    print(json.dumps(measure(Path(sys.argv[1])), indent=2))
