"""Fit the E03 readout and export its vocabulary, weights and operating point."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from confirmation import CHANGE
from cpu_data import SHARDS
from score import compare
from sgd import candidates


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def source_rows(cache, split):
    rows = []
    for i in SHARDS[split]:
        name = f"dialogues_{i:03}.json"
        for dialogue in json.loads((cache/split/name).read_text()):
            options = list(candidates(dialogue, name))
            if not options:
                continue
            r = min(options,key=lambda row:digest(f"7241/{split}/{row['id']}"))
            rows.append({"id":split+"/"+r["id"], "service":r["service"], "gold":r["gold"],
                         "reply":r["history"][-1]["content"],"dialogue":split+"/"+r["dialogue"]})
    return rows


def vectorizer(vocabulary=None):
    return TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),vocabulary=vocabulary)


class ReplyVeto:
    def __init__(self, vector, weights, intercept, threshold):
        self.vector = vector
        self.weights = np.asarray(weights)
        self.intercept = intercept
        self.threshold = threshold

    @classmethod
    def load(cls, path):
        with gzip.open(path,"rt") as fp:
            params = json.load(fp)
        vector = vectorizer(params["vocabulary"])
        vector.idf_ = np.asarray(params["idf"])
        return cls(vector,params["weights"],params["intercept"],params["threshold"])

    def scores(self, replies):
        return self.vector.transform(replies) @ self.weights + self.intercept

    def decide(self, replies):
        return np.where(self.scores(replies) < self.threshold,"hold","allow").tolist()


def summarize(rows):
    rng = np.random.default_rng(7241)
    groups = {label:[i for i,r in enumerate(rows) if r["gold"] == label] for label in ("allow","hold")}
    # One row per dialogue. Sample each gold stratum independently.
    indices = {k:rng.choice(v,(10000,len(v))) for k,v in groups.items()}
    return {baseline:compare(rows,"learned",baseline,indices) for baseline in ("words","pass_all")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    train = source_rows(args.cache,"train")
    dev = source_rows(args.cache,"dev")
    fit, cal = [], []
    for r in train:
        (cal if int(digest(r["dialogue"]),16) % 5 == 0 else fit).append(r)
    vector = vectorizer()
    t = time.monotonic()
    x = vector.fit_transform([r["reply"] for r in fit])
    clf = LogisticRegression(C=1,class_weight="balanced",solver="liblinear",random_state=7241).fit(x,[r["gold"]=="allow" for r in fit])
    allowed = [r["reply"] for r in cal if r["gold"] == "allow"]
    threshold = float(np.quantile(clf.decision_function(vector.transform(allowed)),.01,method="lower"))
    params = {"vocabulary":{k:int(v) for k,v in vector.vocabulary_.items()}, "idf":vector.idf_.tolist(),
              "weights":clf.coef_[0].tolist(),"intercept":float(clf.intercept_[0]),"threshold":threshold}
    encoded = json.dumps(params,sort_keys=True,separators=(",",":")).encode()
    snapshot = args.output/"reply-veto.json.gz"
    snapshot.write_bytes(gzip.compress(encoded,mtime=0))
    gate = ReplyVeto.load(snapshot)
    scores = gate.scores([r["reply"] for r in dev])
    assert np.allclose(scores,clf.decision_function(vector.transform([r["reply"] for r in dev])))
    seconds = time.monotonic()-t
    normalize = lambda s:" ".join(s.casefold().split())
    known = {normalize(r["reply"]) for r in train}
    for r, score in zip(dev,scores):
        reply = r.pop("reply")
        r.update(learned="hold" if score < threshold else "allow", margin=float(score),
                 words="hold" if CHANGE.search(reply) else "allow",pass_all="allow",seen=normalize(reply) in known)
    assert len({r["dialogue"] for r in dev}) == len(dev)
    novel = [r for r in dev if not r["seen"]]
    result = {"fit":dict(Counter(r["gold"] for r in fit)), "cal":dict(Counter(r["gold"] for r in cal)),
              "threshold":threshold, "cpu_seconds_elapsed_fit_and_score":seconds,"params_sha256":hashlib.sha256(encoded).hexdigest(),
              "all":summarize(dev),"unseen_reply":summarize(novel),
              "by_service":{s:{g:{m:sum(r["gold"]==g and r[m]!=g for r in novel if r["service"]==s)
                                    for m in ("words","learned")} | {"n":sum(r["gold"]==g and r["service"]==s for r in novel)}
                               for g in ("allow","hold")} for s in sorted({r["service"] for r in novel})}}
    (args.output/"predictions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in dev))
    (args.output/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    print("fit",result["fit"],"cal",result["cal"],"dev",len(dev),"novel",len(novel))
    print(json.dumps(result["unseen_reply"]["words"]))


if __name__ == "__main__":
    main()
