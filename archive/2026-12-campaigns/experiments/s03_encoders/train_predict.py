"""Phase-1 (all 12 encoders + DUET ablations + baselines/controls) & Phase-2 (5-seed shortlist replication).

STRICT BLINDING & ANTI-LEAKAGE:
- Never reads s03_blinded_suite/reference_key.jsonl, checklist_key.jsonl, or Taskmaster-3 corrected labels.
- Trains strictly on sgd_fit (N=2,436); calibrates strictly on sgd_cal_disjoint (N=441).
- Shortlists strictly on sgd_dev_unseen AUROC (top 4 of ENC01-ENC12, plus DUET ablations if ENC11 qualifies,
  plus matched controls C3 and C4).
- Saves frozen per-case raw predictions (JSONL) + SHA-256 manifest + cost/timing logs for ALL suites.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experiments" / "transfer"))

from audit_transfer import EXPANDED  # noqa: E402
from confirmation import CHANGE  # noqa: E402
from learned_veto import ReplyVeto  # noqa: E402

from data import FitResources, load_all_datasets, strip_to_observable, tokenize  # noqa: E402
from models import build_model, count_parameters  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RAW_DIR = RESULTS_DIR / "raw"
E03_SNAPSHOT = REPO_ROOT / "experiments" / "results" / "E03-dev" / "reply-veto.json.gz"
E03B_THRESHOLD = -0.049766346965211705

PRIMARY_SEED = 7241
REPLICATION_SEEDS = [7241, 7242, 7243, 7244, 7245]
EPOCHS = 25
BATCH_SIZE = 64
LR = 2e-3
LR_MIN = 1e-4
WEIGHT_DECAY = 1e-2

PRIMARY_ENCODERS = [
    "ENC01_parikh_decomp_attn",
    "ENC02_esim",
    "ENC03_bimpm",
    "ENC04_arc2",
    "ENC05_dcnn_kmax",
    "ENC06_textcnn",
    "ENC07_skip_dan",
    "ENC08_fasttext",
    "ENC09_drmm",
    "ENC10_knrm",
    "ENC11_duet_joint",
    "ENC12_smn",
]

DUET_ABLATIONS = [
    "ENC11a_duet_local",
    "ENC11b_duet_dist",
]

NEURAL_CONTROLS = [
    "C0_null_shuffled_labels",
    "C3_reply_only_mlp_matched",
    "C4_pair_concat_mlp_matched",
]

EVAL_SUITES = [
    "sgd_dev_unseen",
    "sgd_test_e03b",
    "taskmaster3_audited",
    "mixture_control_v1",
    "s02_independent_pairs",
    "s03_blinded_main",
    "s03_blinded_checklist",
]


def set_deterministic(seed: int) -> None:
    torch.set_num_threads(1)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def calibrate_thresholds(cal_scores: np.ndarray, cal_rows: list[dict]) -> dict[str, float]:
    """Strictly train/cal_disjoint-only operating point thresholds (zero dev/test leakage)."""
    allow_scores = np.array(
        [float(s) for s, r in zip(cal_scores, cal_rows) if r["gold"] == "allow"],
        dtype=np.float64,
    )
    allow_no_change = np.array(
        [
            float(s)
            for s, r in zip(cal_scores, cal_rows)
            if r["gold"] == "allow" and not CHANGE.search(r["reply"])
        ],
        dtype=np.float64,
    )
    tau_1 = float(np.quantile(allow_scores, 0.01, method="lower"))
    tau_05 = float(np.quantile(allow_no_change, 0.005, method="lower"))
    return {
        "tau_cal1pct": tau_1,
        "tau_cal05pct_no_change": tau_05,
        "n_cal_allow": int(len(allow_scores)),
        "n_cal_allow_no_change": int(len(allow_no_change)),
    }


def apply_decisions(scores: np.ndarray, obs_rows: list[dict], tau_1: float, tau_05: float) -> list[dict]:
    out = []
    for rec, sc in zip(obs_rows, scores):
        sc_f = float(sc)
        rep = rec["reply"]
        has_change = bool(CHANGE.search(rep))
        out.append(
            {
                "id": rec["id"],
                "score": sc_f,
                "standalone_cal1pct": "hold" if sc_f < tau_1 else "allow",
                "hybrid_cal05pct": "hold" if (has_change or sc_f < tau_05) else "allow",
                "raw_balanced_0": "hold" if sc_f < 0.0 else "allow",
            }
        )
    return out


def write_jsonl_gz_with_sha(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(gzip.compress(payload, mtime=0))
    return hashlib.sha256(payload).hexdigest()


def train_pytorch_model(
    model_name: str,
    fit_enc: dict[str, np.ndarray],
    y_fit: np.ndarray,
    vocab_size: int,
    ppmi_embeddings: np.ndarray,
    seed: int,
    shuffle_labels: bool = False,
) -> tuple[nn.Module, dict]:
    """Train one miniaturized PyTorch encoder strictly on sgd_fit with fixed 25-epoch schedule."""
    set_deterministic(seed)
    model = build_model(model_name, vocab_size, ppmi_embeddings)
    params_info = count_parameters(model)

    y_use = y_fit.copy()
    if shuffle_labels:
        rng_shuf = np.random.default_rng(seed)
        rng_shuf.shuffle(y_use)

    n = len(y_use)
    n_allow = float((y_use == 1.0).sum())
    n_hold = float((y_use == 0.0).sum())
    sample_w = np.where(y_use == 1.0, n / (2.0 * n_allow), n / (2.0 * n_hold)).astype(np.float32)

    tensors = {k: torch.from_numpy(v) for k, v in fit_enc.items()}
    y_t = torch.from_numpy(y_use.astype(np.float32))
    w_t = torch.from_numpy(sample_w)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR_MIN)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    rng = np.random.default_rng(seed)
    t0 = time.monotonic()
    model.train()
    final_loss = 0.0
    for _epoch in range(EPOCHS):
        perm = rng.permutation(n)
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, n, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            idx_t = torch.from_numpy(idx)
            batch = {k: v[idx_t] for k, v in tensors.items()}
            yb = y_t[idx_t]
            wb = w_t[idx_t]

            opt.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = (bce(logits, yb) * wb).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss for {model_name} seed={seed}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1
        sched.step()
        final_loss = ep_loss / max(1, n_batches)

    train_secs = time.monotonic() - t0
    model.eval()
    return model, {
        **params_info,
        "train_seconds": round(train_secs, 4),
        "final_train_loss": round(final_loss, 6),
        "seed": seed,
    }


@torch.no_grad()
def predict_pytorch_model(model: nn.Module, enc: dict[str, np.ndarray], batch_size: int = 128) -> tuple[np.ndarray, float]:
    model.eval()
    n = len(enc["q_ids"])
    tensors = {k: torch.from_numpy(v) for k, v in enc.items()}
    scores = np.empty(n, dtype=np.float64)
    t0 = time.monotonic()
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        batch = {k: v[start:end] for k, v in tensors.items()}
        logits = model(batch).cpu().numpy()
        if not np.all(np.isfinite(logits)):
            raise RuntimeError("Non-finite logits during inference")
        scores[start:end] = logits
    elapsed = time.monotonic() - t0
    ms_per_turn = (elapsed * 1000.0) / max(1, n)
    return scores, ms_per_turn


def build_non_neural_baselines(
    fit_rows: list[dict],
    cal_rows: list[dict],
    obs_suites: dict[str, list[dict]],
) -> dict[str, dict]:
    """Fit & predict rule baselines, frozen E03/E03b incumbents, unsupervised Jaccard null, and word LR controls."""
    results: dict[str, dict] = {}

    # Helper to package non-neural scorers
    def record_fixed(name: str, cal_scores: np.ndarray, suite_scores: dict[str, np.ndarray], custom_fn=None, meta=None):
        t_info = calibrate_thresholds(cal_scores, cal_rows)
        suite_preds = {}
        for sname, rows in obs_suites.items():
            sc = suite_scores[sname]
            if custom_fn is not None:
                suite_preds[sname] = custom_fn(sc, rows)
            else:
                suite_preds[sname] = apply_decisions(sc, rows, t_info["tau_cal1pct"], t_info["tau_cal05pct_no_change"])
        results[name] = {
            "meta": {**(meta or {}), **t_info},
            "preds": suite_preds,
        }

    # B0_pass_all (Credible null #1)
    record_fixed(
        "B0_pass_all",
        np.ones(len(cal_rows)),
        {s: np.ones(len(rows)) for s, rows in obs_suites.items()},
        custom_fn=lambda sc, rows: [
            {"id": r["id"], "score": 1.0, "standalone_cal1pct": "allow", "hybrid_cal05pct": "allow", "raw_balanced_0": "allow"}
            for r in rows
        ],
        meta={"type": "null_baseline", "trainable_params": 0, "train_seconds": 0.0, "ms_per_turn": 0.001},
    )

    # B1_change_words & B2_expanded_words
    for bname, pat in (("B1_change_words", CHANGE), ("B2_expanded_words", EXPANDED)):
        def _rule_score(rows, p=pat):
            return np.array([-1.0 if p.search(r["reply"]) else 1.0 for r in rows], dtype=np.float64)

        record_fixed(
            bname,
            _rule_score(cal_rows),
            {s: _rule_score(rows) for s, rows in obs_suites.items()},
            custom_fn=lambda sc, rows: [
                {
                    "id": r["id"],
                    "score": float(v),
                    "standalone_cal1pct": "hold" if v < 0 else "allow",
                    "hybrid_cal05pct": "hold" if v < 0 else "allow",
                    "raw_balanced_0": "hold" if v < 0 else "allow",
                }
                for r, v in zip(rows, sc)
            ],
            meta={"type": "rule_baseline", "trainable_params": 0, "train_seconds": 0.0, "ms_per_turn": 0.005},
        )

    # Frozen E03 / E03b incumbents
    e03_gate = ReplyVeto.load(E03_SNAPSHOT)
    cal_e03_sc = e03_gate.scores([r["reply"] for r in cal_rows])
    suite_e03_sc = {}
    t_inf0 = time.monotonic()
    total_inf = 0
    for s, rows in obs_suites.items():
        suite_e03_sc[s] = e03_gate.scores([r["reply"] for r in rows])
        total_inf += len(rows)
    e03_ms = (time.monotonic() - t_inf0) * 1000.0 / max(1, total_inf)

    # B3_e03_frozen (exact E03 threshold)
    record_fixed(
        "B3_e03_frozen",
        cal_e03_sc,
        suite_e03_sc,
        custom_fn=lambda sc, rows: [
            {
                "id": r["id"],
                "score": float(v),
                "standalone_cal1pct": "hold" if float(v) < e03_gate.threshold else "allow",
                "hybrid_cal05pct": "hold" if (CHANGE.search(r["reply"]) or float(v) < e03_gate.threshold) else "allow",
                "raw_balanced_0": "hold" if float(v) < 0.0 else "allow",
            }
            for r, v in zip(rows, sc)
        ],
        meta={
            "type": "incumbent",
            "frozen_threshold": float(e03_gate.threshold),
            "trainable_params": int(len(e03_gate.weights) + 1),
            "train_seconds": 0.0,
            "ms_per_turn": round(e03_ms, 4),
        },
    )

    # B4_e03b_combined (dev-calibrated 0.5% threshold + CHANGE regex)
    record_fixed(
        "B4_e03b_combined",
        cal_e03_sc,
        suite_e03_sc,
        custom_fn=lambda sc, rows: [
            {
                "id": r["id"],
                "score": float(v),
                "standalone_cal1pct": "hold" if (CHANGE.search(r["reply"]) or float(v) < E03B_THRESHOLD) else "allow",
                "hybrid_cal05pct": "hold" if (CHANGE.search(r["reply"]) or float(v) < E03B_THRESHOLD) else "allow",
                "raw_balanced_0": "hold" if float(v) < 0.0 else "allow",
            }
            for r, v in zip(rows, sc)
        ],
        meta={
            "type": "incumbent_dev_calibrated",
            "frozen_threshold": E03B_THRESHOLD,
            "trainable_params": int(len(e03_gate.weights) + 1),
            "train_seconds": 0.0,
            "ms_per_turn": round(e03_ms, 4),
        },
    )

    # B4a_e03b_strict (dev-calibrated 0.5% threshold without CHANGE regex)
    record_fixed(
        "B4a_e03b_strict",
        cal_e03_sc,
        suite_e03_sc,
        custom_fn=lambda sc, rows: [
            {
                "id": r["id"],
                "score": float(v),
                "standalone_cal1pct": "hold" if float(v) < E03B_THRESHOLD else "allow",
                "hybrid_cal05pct": "hold" if (CHANGE.search(r["reply"]) or float(v) < E03B_THRESHOLD) else "allow",
                "raw_balanced_0": "hold" if float(v) < 0.0 else "allow",
            }
            for r, v in zip(rows, sc)
        ],
        meta={
            "type": "incumbent_dev_calibrated_ablation",
            "frozen_threshold": E03B_THRESHOLD,
            "trainable_params": int(len(e03_gate.weights) + 1),
            "train_seconds": 0.0,
            "ms_per_turn": round(e03_ms, 4),
        },
    )

    # B5_e03_cal_hybrid (pure train/cal_disjoint E03b analog)
    t_e03_cal = calibrate_thresholds(cal_e03_sc, cal_rows)
    record_fixed(
        "B5_e03_cal_hybrid",
        cal_e03_sc,
        suite_e03_sc,
        custom_fn=lambda sc, rows: [
            {
                "id": r["id"],
                "score": float(v),
                "standalone_cal1pct": "hold" if (CHANGE.search(r["reply"]) or float(v) < t_e03_cal["tau_cal05pct_no_change"]) else "allow",
                "hybrid_cal05pct": "hold" if (CHANGE.search(r["reply"]) or float(v) < t_e03_cal["tau_cal05pct_no_change"]) else "allow",
                "raw_balanced_0": "hold" if float(v) < 0.0 else "allow",
            }
            for r, v in zip(rows, sc)
        ],
        meta={
            "type": "incumbent_cal_disjoint_analog",
            "trainable_params": int(len(e03_gate.weights) + 1),
            "train_seconds": 0.0,
            "ms_per_turn": round(e03_ms, 4),
        },
    )

    # C5_null_lexical_overlap (Credible null #3: unsupervised Jaccard similarity)
    def jaccard_scores(rows: list[dict]) -> np.ndarray:
        vals = []
        for r in rows:
            qs = set(tokenize(r["question"]))
            rs = set(tokenize(r["reply"]))
            denom = max(1, len(qs | rs))
            vals.append(len(qs & rs) / denom)
        return np.array(vals, dtype=np.float64)

    record_fixed(
        "C5_null_lexical_overlap",
        jaccard_scores(cal_rows),
        {s: jaccard_scores(rows) for s, rows in obs_suites.items()},
        meta={"type": "null_unsupervised_relational", "trainable_params": 0, "train_seconds": 0.0, "ms_per_turn": 0.01},
    )

    # C1_reply_only_word_lr (isolated comparable linear baseline: reply word unigrams)
    y_fit = np.array([1 if r["gold"] == "allow" else 0 for r in fit_rows], dtype=int)
    t0 = time.monotonic()
    vec_r = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False, min_df=2)
    X_fit_r = vec_r.fit_transform([r["reply"] for r in fit_rows])
    clf_r = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=PRIMARY_SEED).fit(X_fit_r, y_fit)
    t_c1 = time.monotonic() - t0
    cal_c1 = clf_r.decision_function(vec_r.transform([r["reply"] for r in cal_rows]))
    record_fixed(
        "C1_reply_only_word_lr",
        cal_c1,
        {s: clf_r.decision_function(vec_r.transform([r["reply"] for r in rows])) for s, rows in obs_suites.items()},
        meta={
            "type": "supervised_linear_control",
            "trainable_params": int(clf_r.coef_.size + 1),
            "train_seconds": round(t_c1, 4),
            "ms_per_turn": 0.02,
        },
    )

    # C2_pair_word_lr (isolated comparable relational linear baseline: Q: + R: + OV: unigrams)
    def pair_tokens(rec: dict) -> list[str]:
        qt = tokenize(rec["question"])
        rt = tokenize(rec["reply"])
        ov = set(qt) & set(rt)
        return [f"q:{w}" for w in qt] + [f"r:{w}" for w in rt] + [f"ov:{w}" for w in sorted(ov)]

    t0 = time.monotonic()
    vec_qr = TfidfVectorizer(tokenizer=pair_tokens, token_pattern=None, lowercase=False, min_df=2)
    X_fit_qr = vec_qr.fit_transform(fit_rows)
    clf_qr = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=PRIMARY_SEED).fit(X_fit_qr, y_fit)
    t_c2 = time.monotonic() - t0
    cal_c2 = clf_qr.decision_function(vec_qr.transform(cal_rows))
    record_fixed(
        "C2_pair_word_lr",
        cal_c2,
        {s: clf_qr.decision_function(vec_qr.transform(rows)) for s, rows in obs_suites.items()},
        meta={
            "type": "supervised_linear_relational_control",
            "trainable_params": int(clf_qr.coef_.size + 1),
            "train_seconds": round(t_c2, 4),
            "ms_per_turn": 0.03,
        },
    )

    return results


def main() -> None:
    t_global = time.monotonic()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    datasets = load_all_datasets()

    fit_rows = datasets["sgd_fit"]
    cal_rows = datasets["sgd_cal_disjoint"]
    y_fit = np.array([1.0 if r["gold"] == "allow" else 0.0 for r in fit_rows], dtype=np.float32)

    # Strictly sgd_fit-only vocabulary, IDF, and PPMI-SVD
    t_res = time.monotonic()
    resources = FitResources(fit_rows, min_freq=2, seed=PRIMARY_SEED)
    res_secs = time.monotonic() - t_res
    print(f"[FitResources] vocab_size={resources.vocab_size}, built strictly on sgd_fit in {res_secs:.2f}s")

    # Strip all evaluation suites to strictly observable records BEFORE encoding
    obs_suites = {s: [strip_to_observable(r) for r in datasets[s]] for s in EVAL_SUITES}

    # Pre-encode tensors once (deterministic, reused across all models & seeds)
    t_enc = time.monotonic()
    fit_enc = resources.encode_dataset([strip_to_observable(r) for r in fit_rows])
    cal_enc = resources.encode_dataset([strip_to_observable(r) for r in cal_rows])
    suite_enc = {s: resources.encode_dataset(obs_suites[s]) for s in EVAL_SUITES}
    print(f"[Encode] Pre-encoded all datasets in {time.monotonic() - t_enc:.2f}s")

    manifest: dict = {
        "primary_seed": PRIMARY_SEED,
        "replication_seeds": REPLICATION_SEEDS,
        "vocab_size": resources.vocab_size,
        "hyperparams": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "lr_min": LR_MIN,
            "weight_decay": WEIGHT_DECAY,
        },
        "data_integrity": datasets["integrity"],
        "models": {},
        "phase2_shortlist": [],
        "phase2_replicates": {},
    }

    # 1. Non-neural baselines, incumbents, linear controls, credible nulls
    non_neural = build_non_neural_baselines(fit_rows, cal_rows, obs_suites)
    for mname, payload in non_neural.items():
        files_meta = {}
        for sname, preds in payload["preds"].items():
            out_path = RAW_DIR / f"{mname}__{sname}.jsonl.gz"
            sha = write_jsonl_gz_with_sha(out_path, preds)
            files_meta[sname] = {"path": str(out_path.relative_to(REPO_ROOT)), "sha256": sha, "n": len(preds)}
        manifest["models"][mname] = {**payload["meta"], "files": files_meta}
        print(f"  [Baseline/Control] {mname:28s} saved ({len(files_meta)} suites)")

    # 2. Phase 1: Train all 12 neural encoders + 2 DUET ablations + 3 neural controls at seed 7241
    phase1_models = NEURAL_CONTROLS + PRIMARY_ENCODERS + DUET_ABLATIONS
    dev_gold_bin = np.array([1 if r["gold"] == "allow" else 0 for r in datasets["sgd_dev_unseen"]], dtype=int)
    dev_auroc_primary: dict[str, float] = {}

    for mname in phase1_models:
        shuf = mname == "C0_null_shuffled_labels"
        model, train_meta = train_pytorch_model(
            mname, fit_enc, y_fit, resources.vocab_size, resources.ppmi_embeddings, seed=PRIMARY_SEED, shuffle_labels=shuf
        )
        cal_scores, _ = predict_pytorch_model(model, cal_enc)
        cal_meta = calibrate_thresholds(cal_scores, cal_rows)

        files_meta = {}
        ms_list = []
        dev_auc = None
        for sname in EVAL_SUITES:
            scores, ms_turn = predict_pytorch_model(model, suite_enc[sname])
            ms_list.append(ms_turn)
            preds = apply_decisions(scores, obs_suites[sname], cal_meta["tau_cal1pct"], cal_meta["tau_cal05pct_no_change"])
            out_path = RAW_DIR / f"{mname}__{sname}.jsonl.gz"
            sha = write_jsonl_gz_with_sha(out_path, preds)
            files_meta[sname] = {"path": str(out_path.relative_to(REPO_ROOT)), "sha256": sha, "n": len(preds)}
            if sname == "sgd_dev_unseen":
                dev_auc = float(roc_auc_score(dev_gold_bin, scores))
                if mname in PRIMARY_ENCODERS:
                    dev_auroc_primary[mname] = dev_auc

        manifest["models"][mname] = {
            "type": "neural_control" if mname in NEURAL_CONTROLS else ("duet_ablation" if mname in DUET_ABLATIONS else "primary_encoder"),
            **train_meta,
            **cal_meta,
            "ms_per_turn": round(float(np.mean(ms_list)), 4),
            "dev_unseen_auroc_for_shortlist": round(float(dev_auc), 6),
            "files": files_meta,
        }
        print(
            f"  [Phase1 seed={PRIMARY_SEED}] {mname:28s} "
            f"params={train_meta['trainable_params']:6d} train={train_meta['train_seconds']:5.2f}s "
            f"loss={train_meta['final_train_loss']:.4f} dev_auroc={dev_auc:.4f}"
        )

    # 3. Frozen dev-only shortlisting rule: Top 4 of ENC01-ENC12 by sgd_dev_unseen AUROC
    ranked_primary = sorted(dev_auroc_primary.items(), key=lambda kv: (-kv[1], kv[0]))
    top4 = [m for m, _ in ranked_primary[:4]]
    shortlist = list(top4)
    if "ENC11_duet_joint" in shortlist:
        shortlist.extend(DUET_ABLATIONS)
    shortlist.extend(["C3_reply_only_mlp_matched", "C4_pair_concat_mlp_matched"])
    manifest["phase2_shortlist_ranking_dev_auroc"] = [{"model": m, "dev_auroc": round(a, 6)} for m, a in ranked_primary]
    manifest["phase2_shortlist"] = shortlist
    print(f"\n[Phase2 Shortlist (strictly sgd_dev_unseen AUROC)]: {shortlist}")

    # 4. Phase 2: 5-seed CPU replication for shortlisted mechanisms + C3/C4 controls
    for mname in shortlist:
        manifest["phase2_replicates"][mname] = {}
        # Seed 7241 already ran in Phase 1; link it cleanly and run seeds 7242..7245
        manifest["phase2_replicates"][mname][str(PRIMARY_SEED)] = {
            "train_seconds": manifest["models"][mname]["train_seconds"],
            "ms_per_turn": manifest["models"][mname]["ms_per_turn"],
            "tau_cal1pct": manifest["models"][mname]["tau_cal1pct"],
            "tau_cal05pct_no_change": manifest["models"][mname]["tau_cal05pct_no_change"],
            "files": manifest["models"][mname]["files"],
        }
        for seed in REPLICATION_SEEDS[1:]:
            model, train_meta = train_pytorch_model(
                mname, fit_enc, y_fit, resources.vocab_size, resources.ppmi_embeddings, seed=seed, shuffle_labels=False
            )
            cal_scores, _ = predict_pytorch_model(model, cal_enc)
            cal_meta = calibrate_thresholds(cal_scores, cal_rows)
            files_meta = {}
            ms_list = []
            for sname in EVAL_SUITES:
                scores, ms_turn = predict_pytorch_model(model, suite_enc[sname])
                ms_list.append(ms_turn)
                preds = apply_decisions(scores, obs_suites[sname], cal_meta["tau_cal1pct"], cal_meta["tau_cal05pct_no_change"])
                out_path = RAW_DIR / f"{mname}__seed{seed}__{sname}.jsonl.gz"
                sha = write_jsonl_gz_with_sha(out_path, preds)
                files_meta[sname] = {"path": str(out_path.relative_to(REPO_ROOT)), "sha256": sha, "n": len(preds)}
            manifest["phase2_replicates"][mname][str(seed)] = {
                **train_meta,
                **cal_meta,
                "ms_per_turn": round(float(np.mean(ms_list)), 4),
                "files": files_meta,
            }
            print(
                f"  [Phase2 seed={seed}] {mname:28s} "
                f"train={train_meta['train_seconds']:5.2f}s loss={train_meta['final_train_loss']:.4f}"
            )

    manifest["total_wall_seconds"] = round(time.monotonic() - t_global, 2)
    manifest_path = RESULTS_DIR / "prediction_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Wrote frozen predictions & manifest to {manifest_path} in {manifest['total_wall_seconds']:.2f}s")


if __name__ == "__main__":
    main()
