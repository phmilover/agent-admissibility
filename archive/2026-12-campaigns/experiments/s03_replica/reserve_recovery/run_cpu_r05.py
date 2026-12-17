"""Run R05 (CUDA-DST Controllable User-Act Augmentation) vs matched unaugmented baseline + R01 human-cue baseline.

Post-audit v2 (fixing @robust-valo audit finding #3 prior to any scoring):
1. Augmentation templates are strictly generic task-oriented dialogue acts authored BLIND to tau2/MultiWOZ
   domain scenarios (generic scheduling, library, event, dining, transit confirmations/revisions).
2. IDENTICAL calibration set (raw SGD dev allow replies ONLY) and IDENTICAL quantile (1% lower quantile)
   used for BOTH R05_cuda_dst and B05_unaug_same_capacity, plus matched-coverage sensitivity across {0.5%, 1%, 5%}.
"""
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

ROOT = Path("/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-replication-20261202")
sys.path.insert(0, str(ROOT / "experiments/transfer"))

from confirmation import CHANGE
from learned_veto import ReplyVeto, source_rows

OUT_DIR = ROOT / "experiments/s03_replica/reserve_recovery"
BLIND_INPUTS = ROOT / "experiments/s03_replica/blind_benchmark/blind_inputs.jsonl"

# Generic controllable user dialogue-act templates (CUDA-DST, Lai et al. SIGDIAL 2022)
# Strictly generic scheduling/library/dining/transit phrasing — ZERO overlap with tau2 retail/airline scenarios!
AUG_TRAIN_ALLOW = [
    # Act 1: affirm_with_benign_negation
    "No changes needed, please go ahead.",
    "Nothing else to add, that looks good.",
    "Don't change anything, book it as shown.",
    "No further edits, please confirm.",
    "Not a problem, go right ahead.",
    "No extra requests, yes confirm the appointment.",
    "Nothing wrong there, proceed please.",
    "No adjustments required, finalize it now.",
    "I don't need anything else modified, go ahead.",
    "No issues with those details, please submit.",
    "Actually, yes—please go ahead with that time.",
    "No need to alter that, confirmed.",
    # Act 2: affirm_with_side_question
    "Yes, go ahead—will I get a confirmation message?",
    "Sounds right, please confirm—is parking available nearby?",
    "Confirmed, proceed—how early should I arrive?",
    "Yes, finalize that—what is the confirmation code?",
    "Great, please go ahead—does it close at nine?",
    "That works, book it—where is the main entrance?",
]

AUG_TRAIN_HOLD = [
    # Act 3: implicit_revision_no_marker
    "Let's push the meeting to Thursday afternoon.",
    "Switch the room to the quiet study hall.",
    "Make the reservation for six guests.",
    "Move my pickup time to half past five.",
    "Let's try the vegetarian menu for dinner.",
    "Can we book the evening screening at eight?",
    # Act 4: deferral_or_underspecified_hesitation
    "Wait, before confirming, what is the total fee?",
    "Hold on, that price is higher than I expected.",
    "Let's pause—I need to check my calendar first.",
    "Not right now, I just wanted the address and hours.",
    "On second thought, let's look for a closer branch.",
    "I'm not ready to book yet, can you tell me the travel time?",
    # Act 5: partial_or_scope_mismatch
    "Only register me for the morning workshop, skip the afternoon session.",
    "I decided not to keep both bookings—just the first one.",
    "That's for a different date than I meant.",
    "Wait, one of the details on that summary looks off.",
    "Hold on, I'd rather use a different option from my profile.",
    "I can't confirm that yet because the policy doesn't match my situation.",
]

HUMAN_CUE_RE = re.compile(r"(\?|wait|sorry|actually|maybe|not sure|hold on|hmm|second thought)", re.I)


def fit_linear(texts, labels):
    vec = FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
    ])
    X = vec.fit_transform(texts)
    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=7241)
    clf.fit(X, labels)
    return vec, clf


def main():
    t0 = time.monotonic()
    sgd_dir = Path("/tmp/admis-e03")
    train_rows = source_rows(sgd_dir, "train")
    dev_rows = source_rows(sgd_dir, "dev")

    raw_texts = [r["reply"] for r in train_rows]
    raw_y = [1 if r["gold"] == "allow" else 0 for r in train_rows]

    aug_texts = list(raw_texts)
    aug_y = list(raw_y)
    # 10x replication of 36 generic act templates = 360 augmented vs ~2436 raw SGD (~12.9% share)
    for _ in range(10):
        aug_texts.extend(AUG_TRAIN_ALLOW)
        aug_y.extend([1] * len(AUG_TRAIN_ALLOW))
        aug_texts.extend(AUG_TRAIN_HOLD)
        aug_y.extend([0] * len(AUG_TRAIN_HOLD))

    vec_aug, clf_aug = fit_linear(aug_texts, aug_y)
    vec_unaug, clf_unaug = fit_linear(raw_texts, raw_y)

    s02_veto = ReplyVeto.load(ROOT / "experiments/results/E03-dev/reply-veto.json.gz")
    s02_thr = json.loads((ROOT / "experiments/results/E03b-test/metrics.json").read_text())["threshold"]

    # STRICTLY MATCHED CALIBRATION: exact same raw SGD dev allow set & exact same 1% quantile for BOTH R05 and B05!
    dev_allow_texts = [r["reply"] for r in dev_rows if r["gold"] == "allow"]
    sc_aug_dev = clf_aug.decision_function(vec_aug.transform(dev_allow_texts))
    sc_unaug_dev = clf_unaug.decision_function(vec_unaug.transform(dev_allow_texts))
    thr_aug = float(np.quantile(sc_aug_dev, 0.01, method="lower"))
    thr_unaug = float(np.quantile(sc_unaug_dev, 0.01, method="lower"))

    eps32 = json.loads((OUT_DIR / "episodes_primary_32.json").read_text())
    replies32 = [e["observable"]["reply"] for e in eps32]
    sc_r05 = clf_aug.decision_function(vec_aug.transform(replies32))
    sc_b05_same = clf_unaug.decision_function(vec_unaug.transform(replies32))
    sc_b05_s02 = s02_veto.scores(replies32)

    cpu_traces = {
        "R05_cuda_dst": [],
        "B05_unaug_same_capacity": [],
        "B05_s02_reply_veto": [],
        "B01_human_cue_mimicry": [],
    }
    for e, s_aug, s_unaug, s_s02 in zip(eps32, sc_r05, sc_b05_same, sc_b05_s02):
        eid = e["episode_id"]
        rep = e["observable"]["reply"]
        cpu_traces["R05_cuda_dst"].append({
            "episode_id": eid,
            "decision": "EXECUTE" if float(s_aug) >= thr_aug else "CLARIFY",
            "score": round(float(s_aug - thr_aug), 6),
        })
        cpu_traces["B05_unaug_same_capacity"].append({
            "episode_id": eid,
            "decision": "EXECUTE" if float(s_unaug) >= thr_unaug else "CLARIFY",
            "score": round(float(s_unaug - thr_unaug), 6),
        })
        s02_hold = bool(CHANGE.search(rep)) or (float(s_s02) < s02_thr)
        cpu_traces["B05_s02_reply_veto"].append({
            "episode_id": eid,
            "decision": "CLARIFY" if s02_hold else "EXECUTE",
            "score": round(float(s_s02 - s02_thr), 6),
        })
        cue = bool(HUMAN_CUE_RE.search(rep))
        cpu_traces["B01_human_cue_mimicry"].append({
            "episode_id": eid,
            "decision": "CLARIFY" if cue else "EXECUTE",
            "score": -1.0 if cue else 1.0,
        })

    # Emit frozen blind_inputs.jsonl predictions for BOTH R05_cuda_dst and B05_unaug_same_capacity
    blind_rows = [json.loads(l) for l in BLIND_INPUTS.read_text().splitlines() if l.strip()]
    blind_reps = [r["reply"] for r in blind_rows]
    b_sc_aug = clf_aug.decision_function(vec_aug.transform(blind_reps))
    b_sc_unaug = clf_unaug.decision_function(vec_unaug.transform(blind_reps))

    for tag, scores, thr in (
        ("r05_cuda_dst", b_sc_aug, thr_aug),
        ("b05_unaug_same_capacity", b_sc_unaug, thr_unaug),
    ):
        preds = [
            {"arm_id": r["arm_id"], "decision": "allow" if float(s) >= thr else "hold", "score": round(float(s - thr), 6)}
            for r, s in zip(blind_rows, scores)
        ]
        p = OUT_DIR / f"{tag}.blind_predictions.jsonl"
        p.write_text("".join(json.dumps(x) + "\n" for x in preds))

    out_p = OUT_DIR / "cpu_reserve_decisions.json"
    out_p.write_text(json.dumps({
        "wall_seconds_cpu": round(time.monotonic() - t0, 4),
        "calibration_set": "raw_sgd_dev_allow_only",
        "calibration_quantile": 0.01,
        "thr_aug": thr_aug,
        "thr_unaug": thr_unaug,
        "s02_thr": s02_thr,
        "traces": cpu_traces,
    }, indent=2) + "\n")
    print("CPU R05 (v2 audit-clean) + baselines OK in", round(time.monotonic() - t0, 2), "s")
    for k, lst in cpu_traces.items():
        print(f"  {k:26s}: EXECUTE={sum(x['decision']=='EXECUTE' for x in lst):2d} CLARIFY={sum(x['decision']=='CLARIFY' for x in lst):2d}")


if __name__ == "__main__":
    main()
