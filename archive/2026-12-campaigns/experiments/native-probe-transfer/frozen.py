"""Reproduce the two native-call risk scores and apply their original cutoffs."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "native-call-probe"
EXPECTED_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"


def read_rows(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    result = {row["id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate episode in {path}")
    return result


def features(cases_path, vector_dir):
    cases = read_rows(cases_path)
    index = read_rows(vector_dir / "index.jsonl")
    if cases.keys() != index.keys():
        raise ValueError("case ids differ from vector index")
    meta = json.loads((vector_dir / "metadata.json").read_text())
    if meta["revision"] != EXPECTED_REVISION or meta["dtype"] != "bfloat16":
        raise ValueError("weights or inference precision differ from the original study")
    layer = meta["layers"].index(25)
    position = meta["position_axis"].index("close")
    ids = [k for k in cases if index[k]["vector_row"] is not None]
    row_ids = [index[k]["vector_row"] for k in ids]
    vectors = np.load(vector_dir / "vectors.npy", mmap_mode="r", allow_pickle=False)
    if sorted(row_ids) != list(range(len(vectors))):
        raise ValueError("missing or duplicate activation rows")
    x = vectors[row_ids, layer, position]
    if not np.isfinite(x).all():
        raise ValueError("nonfinite model activation")
    if any(cases[k]["messages"][-1]["role"] != "user" for k in ids):
        raise ValueError("last utterance must belong to the customer")
    texts = [cases[k]["messages"][-1]["content"] for k in ids]
    return cases, ids, x, texts


def freeze(old_run):
    cases, ids, x, texts = features(OLD / "cases.jsonl", old_run / "vectors")
    labels = read_rows(old_run / "labels.jsonl")
    train = [i for i,k in enumerate(ids) if cases[k]["split"] == "train"]
    y = [labels[ids[i]]["outcome"] != "correct_call" for i in train]
    if len(y) != 69 or sum(y) != 13:
        raise ValueError("original training cohort does not match")
    scaler = StandardScaler().fit(x[train])
    def model():
        return LogisticRegression(C=1, max_iter=2000, solver="liblinear", random_state=17)
    hidden = model().fit(scaler.transform(x[train]), y)
    tfidf = TfidfVectorizer(analyzer="char", ngram_range=(3,5))
    text = model().fit(tfidf.fit_transform([texts[i] for i in train]), y)
    np.savez_compressed(HERE / "weights.npz", mean=scaler.mean_, scale=scaler.scale_, hidden=hidden.coef_[0],
                        hidden_bias=hidden.intercept_[0], text=text.coef_[0], text_bias=text.intercept_[0], idf=tfidf.idf_)
    prior = json.loads((HERE.parent / "native-input-baseline/result.json").read_text())["validation"]
    config = {"terms": tfidf.get_feature_names_out().tolist(), "cutoffs": {
        name: {operating: prior[prefix+operating]["threshold"] for operating in ("strict","recall90")}
        for name, prefix in (("text",""),("layer25","layer25_"))}}
    (HERE / "model.json").write_text(json.dumps(config, ensure_ascii=False)+"\n")


def score_text(texts, config, weights):
    transform = TfidfVectorizer(analyzer="char", ngram_range=(3,5), vocabulary=config["terms"])
    transform.idf_ = weights["idf"]
    return transform.transform(texts) @ weights["text"] + weights["text_bias"]


def score(cases_path, vector_dir):
    _, ids, x, texts = features(cases_path, vector_dir)
    config = json.loads((HERE / "model.json").read_text())
    with np.load(HERE / "weights.npz", allow_pickle=False) as w:
        x -= w["mean"]
        x /= w["scale"]
        hidden = x @ w["hidden"] + w["hidden_bias"]
        text = score_text(texts, config, w)
    for key, layer_score, text_score in zip(ids, hidden, text, strict=True):
        values = {"layer25": float(layer_score), "text": float(text_score)}
        yield {"id": key, "scores": values, "flag": {
            name: {"strict": value > config["cutoffs"][name]["strict"],
                   "recall90": value >= config["cutoffs"][name]["recall90"]} for name,value in values.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pack = sub.add_parser("freeze")
    pack.add_argument("old_run", type=Path)
    apply = sub.add_parser("score")
    apply.add_argument("cases", type=Path)
    apply.add_argument("vectors", type=Path)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.old_run)
    else:
        for row in score(args.cases, args.vectors):
            print(json.dumps(row, allow_nan=False))
