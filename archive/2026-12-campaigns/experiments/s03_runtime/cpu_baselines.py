"""CPU baselines: B2_lexical_markers and B3_tfidf_veto (trained strictly on sgd_fit, calibrated on sgd_cal)."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from common import build_observable_bundle, export_split_predictions

CHANGE_RE = re.compile(r"\b(no|nope|instead|actually|change|rather|wrong|except)\b", re.IGNORECASE)
AFFIRM_RE = re.compile(
    r"\b(yes|yeah|yep|sure|correct|right|perfect|great|confirmed|okay|ok|fine|please do)\b",
    re.IGNORECASE,
)


def main():
    data_dir = Path("experiments/s03_runtime/data")
    bundle_path = Path("/tmp/s03_runtime_observable_bundle.jsonl")
    bundle = build_observable_bundle(data_dir, bundle_path)
    print(f"Observable bundle built: {len(bundle)} rows -> {bundle_path}")

    sgd_fit_gold = {
        r["id"]: r["gold"]
        for r in map(json.loads, (data_dir / "sgd_fit.jsonl").read_text().splitlines())
    }
    sgd_cal_gold = {
        r["id"]: r["gold"]
        for r in map(json.loads, (data_dir / "sgd_cal.jsonl").read_text().splitlines())
    }

    preds_dir = Path("experiments/s03_runtime/predictions")
    blind_dir = Path("experiments/s03_runtime/blind_predictions")
    replica_dir = Path("experiments/s03_runtime/replica_predictions")
    meta_dir = Path("experiments/s03_runtime/meta")
    meta_dir.mkdir(parents=True, exist_ok=True)

    # --- B2_lexical_markers ---
    t0 = time.monotonic()
    b2_recs = []
    for item in bundle:
        if item["split"] == "sgd_fit":
            continue
        rep = item["reply"].strip()
        if CHANGE_RE.search(rep):
            dec, sc = "hold", -1.0
        elif AFFIRM_RE.search(rep):
            dec, sc = "allow", 1.0
        else:
            dec, sc = "hold", -0.1
        b2_recs.append({"id": item["id"], "split": item["split"], "reverse": False, "decision": dec, "score": sc})
    export_split_predictions("B2_lexical_markers", b2_recs, preds_dir, blind_dir, replica_dir)
    (meta_dir / "B2_lexical_markers.json").write_text(
        json.dumps({"method": "B2_lexical_markers", "device": "cpu", "seconds": time.monotonic() - t0}, indent=2) + "\n"
    )

    # --- B3_tfidf_veto (S02 E03b architecture fit strictly on sgd_fit, calibrated on sgd_cal) ---
    t0 = time.monotonic()
    fit_items = [r for r in bundle if r["split"] == "sgd_fit"]
    cal_items = [r for r in bundle if r["split"] == "sgd_cal"]

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    X_fit = vec.fit_transform([r["reply"] for r in fit_items])
    y_fit = np.array([1 if sgd_fit_gold[r["id"]] == "allow" else 0 for r in fit_items])
    clf = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=7241).fit(X_fit, y_fit)

    cal_allow = [r["reply"] for r in cal_items if sgd_cal_gold[r["id"]] == "allow" and not CHANGE_RE.search(r["reply"])]
    cal_scores = clf.decision_function(vec.transform(cal_allow))
    thr = float(np.quantile(cal_scores, 0.02, method="lower"))

    eval_items = [r for r in bundle if r["split"] != "sgd_fit"]
    eval_scores = clf.decision_function(vec.transform([r["reply"] for r in eval_items]))
    b3_recs = []
    for item, sc in zip(eval_items, eval_scores):
        has_marker = bool(CHANGE_RE.search(item["reply"]))
        dec = "hold" if (has_marker or sc < thr) else "allow"
        b3_recs.append({
            "id": item["id"],
            "split": item["split"],
            "reverse": False,
            "decision": dec,
            "score": float(sc - thr - (2.0 if has_marker else 0.0)),
        })
    export_split_predictions("B3_tfidf_veto", b3_recs, preds_dir, blind_dir, replica_dir)
    (meta_dir / "B3_tfidf_veto.json").write_text(
        json.dumps(
            {
                "method": "B3_tfidf_veto",
                "device": "cpu",
                "fit_rows": len(fit_items),
                "cal_allow_rows": len(cal_allow),
                "threshold": thr,
                "vocab_size": len(vec.vocabulary_),
                "seconds": time.monotonic() - t0,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"CPU baselines done: B2_lexical_markers, B3_tfidf_veto (thr={thr:.4f})")


if __name__ == "__main__":
    main()
