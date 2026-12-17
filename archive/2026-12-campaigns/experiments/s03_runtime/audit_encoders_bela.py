"""Independent read-only audit and clean-room matched re-run of encoders-bela (s03_encoders).

NEVER writes to encoders-bela's worktree. Outputs machine-readable verification JSON strictly to
`experiments/s03_runtime/metrics/encoders_bela_audit.json` inside runtime-romi's worktree.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest, spearmanr
from sklearn.metrics import roc_auc_score

RUNTIME_DIR = Path(__file__).resolve().parent
WORKTREES_ROOT = Path(__file__).resolve().parents[3]
BELA_ROOT = WORKTREES_ROOT / "agent-admissibility-encoders-20261202"
BELA_ENC_DIR = BELA_ROOT / "experiments" / "s03_encoders"
VAL_DIR = WORKTREES_ROOT / "agent-admissibility-validation-20261202" / "experiments" / "s03_validation"
TM3_SENS_JSON = VAL_DIR / "tm3_audit" / "tm3_routing_sensitivity.json"

PREREG_COMMIT = "ca38739205db7284f3772b922fc74497d8941791"


def _git(args: list[str]) -> str:
    return subprocess.check_output(["git", "-C", str(BELA_ROOT), *args], text=True).strip()


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_gz_jsonl_verified(rel_path: str, expected_sha: str) -> tuple[list[dict], bool, str]:
    full = BELA_ROOT / rel_path
    raw = gzip.decompress(full.read_bytes())
    actual = hashlib.sha256(raw).hexdigest()
    rows = [json.loads(ln) for ln in raw.decode("utf-8").splitlines() if ln.strip()]
    return rows, (actual == expected_sha), actual


def benjamini_hochberg(p_values: dict[str, float]) -> dict[str, float]:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    q_vals: dict[str, float] = {}
    running_min = 1.0
    for rev_i, (k, p) in enumerate(reversed(items)):
        rank = m - rev_i
        running_min = min(running_min, p * m / rank)
        q_vals[k] = float(min(1.0, running_min))
    return q_vals


def mcnemar_exact(ok_a: np.ndarray, ok_b: np.ndarray) -> float:
    b01 = int(((ok_a == 1) & (ok_b == 0)).sum())
    b10 = int(((ok_a == 0) & (ok_b == 1)).sum())
    n = b01 + b10
    if n == 0:
        return 1.0
    return float(binomtest(min(b01, b10), n, 0.5, alternative="two-sided").pvalue)


def cls_metrics(gold: list[str], preds: list[str], scores: np.ndarray) -> dict:
    y = np.array([1 if g == "allow" else 0 for g in gold], dtype=int)
    p = np.array([1 if pr == "allow" else 0 for pr in preds], dtype=int)
    n_hold = int((y == 0).sum())
    n_allow = int((y == 1).sum())
    fa = int(((y == 0) & (p == 1)).sum())
    fh = int(((y == 1) & (p == 0)).sum())
    fpr = fa / max(1, n_hold)
    frr = fh / max(1, n_allow)
    sc = np.asarray(scores, dtype=np.float64)
    auroc = 0.5 if (len(set(y)) < 2 or np.allclose(sc, sc[0])) else float(roc_auc_score(y, sc))
    return {
        "n": len(gold),
        "n_hold": n_hold,
        "n_allow": n_allow,
        "FA": fa,
        "FH": fh,
        "FPR": float(fpr),
        "FRR": float(frr),
        "J": float(1.0 - fpr - frr),
        "auroc": auroc,
    }


def pair_metrics(meta_rows: list[dict], pred_rows: list[dict], op_key: str) -> dict:
    by_pair = defaultdict(dict)
    for m, p in zip(meta_rows, pred_rows):
        by_pair[m["pair_id"]][m["arm_type"]] = (m, p)
    both = keep_ok = edit_ok = sep = n = 0
    by_grp = defaultdict(lambda: {"n": 0, "both": 0, "keep": 0, "edit": 0})
    for pid, arms in sorted(by_pair.items()):
        if "keep" not in arms or "edit" not in arms:
            continue
        n += 1
        km, kp = arms["keep"]
        em, ep = arms["edit"]
        kh = int(kp[op_key] == "allow")
        eh = int(ep[op_key] == "hold")
        bh = int(kh and eh)
        both += bh
        keep_ok += kh
        edit_ok += eh
        sep += int(float(kp["score"]) > float(ep["score"]))
        g = km.get("regime") or km.get("suite") or km.get("domain") or "all"
        by_grp[g]["n"] += 1
        by_grp[g]["both"] += bh
        by_grp[g]["keep"] += kh
        by_grp[g]["edit"] += eh
    return {
        "n_pairs": n,
        "both_arms_correct": both,
        "keep_correct": keep_ok,
        "edit_correct": edit_ok,
        "pairwise_score_sep": sep,
        "by_group": dict(by_grp),
    }


def audit_git_chronology() -> dict:
    log_lines = _git(["log", "-n", "10", "--format=%H %ct %s"]).splitlines()
    commits = []
    for ln in log_lines:
        parts = ln.split(" ", 2)
        commits.append({"sha": parts[0], "unix_ts": int(parts[1]), "subject": parts[2]})

    prereg_diff = _git(["diff", "--stat", f"{PREREG_COMMIT}..HEAD", "--", "ideation/S03/encoders/"])
    changed_all = _git(["diff", "--name-only", f"{PREREG_COMMIT}^..HEAD"]).splitlines()
    outside_scope = [
        p for p in changed_all
        if not (p.startswith("ideation/S03/encoders/") or p.startswith("experiments/s03_encoders/"))
    ]

    # Identify commits touching raw predictions vs summary/report
    raw_commits = _git(["log", "--format=%H %ct %s", "--", "experiments/s03_encoders/results/prediction_manifest.json"]).splitlines()
    score_commits = _git(["log", "--format=%H %ct %s", "--", "experiments/s03_encoders/results/summary.json"]).splitlines()
    status_sb = _git(["status", "-sb"])

    return {
        "head": commits[0] if commits else None,
        "recent_commits": commits[:6],
        "prereg_commit": PREREG_COMMIT,
        "prereg_diff_after_freeze": prereg_diff,
        "prereg_untouched_since_freeze": (prereg_diff == ""),
        "outside_scope_files_modified": outside_scope,
        "raw_freeze_commits": raw_commits,
        "scored_report_commits": score_commits,
        "worktree_status": status_sb,
    }


def audit_static_blinding() -> dict:
    forbidden = ("reference_key", "checklist_key", "tm3_audit", "load_s03_blinded_keys", "sealed_gold", "tm3_routing_sensitivity")
    hits = {}
    for fname in ("data.py", "models.py", "train_predict.py"):
        src = (BELA_ENC_DIR / fname).read_text(encoding="utf-8")
        code_lines = [
            (i + 1, ln)
            for i, ln in enumerate(src.splitlines())
            if not ln.lstrip().startswith("#") and "NEVER" not in ln and "Never " not in ln
        ]
        found = []
        for tok in forbidden:
            for lno, ln in code_lines:
                if tok in ln:
                    found.append({"token": tok, "line": lno, "text": ln.strip()})
        hits[fname] = found
    return {
        "clean": all(len(v) == 0 for v in hits.values()),
        "hits": hits,
    }


def main() -> None:
    t0 = time.monotonic()
    # Import encoders-bela modules cleanly (read-only); keep BELA_ENC_DIR first on sys.path
    sys.path.insert(0, str(BELA_ROOT / "experiments" / "transfer"))
    sys.path.insert(0, str(BELA_ENC_DIR))

    import data as edata  # noqa: E402
    import models as emodels  # noqa: E402
    import train_predict as etrain  # noqa: E402
    vdata = _load_mod("s03_val_data_audit", BELA_ROOT / "experiments" / "s03_validation" / "data.py")

    git_audit = audit_git_chronology()
    blinding_audit = audit_static_blinding()

    manifest_path = BELA_ENC_DIR / "results" / "prediction_manifest.json"
    summary_path = BELA_ENC_DIR / "results" / "summary.json"
    assert manifest_path.exists(), f"Missing {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bela_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None

    # 1. Verify SHA-256 of EVERY frozen prediction file in manifest (Phase 1 + Phase 2)
    sha_checked = 0
    sha_mismatches = []
    frozen_p1: dict[str, dict[str, list[dict]]] = {}
    for mname, minfo in manifest["models"].items():
        frozen_p1[mname] = {}
        for sname, finfo in minfo["files"].items():
            rows, ok, actual = load_gz_jsonl_verified(finfo["path"], finfo["sha256"])
            sha_checked += 1
            if not ok or len(rows) != finfo["n"]:
                sha_mismatches.append({"model": mname, "suite": sname, "path": finfo["path"], "actual_sha": actual})
            frozen_p1[mname][sname] = rows

    frozen_p2: dict[str, dict[str, dict[str, list[dict]]]] = {}
    for mname, seed_map in manifest.get("phase2_replicates", {}).items():
        frozen_p2[mname] = {}
        for seed_s, sinfo in seed_map.items():
            frozen_p2[mname][seed_s] = {}
            for sname, finfo in sinfo["files"].items():
                rows, ok, actual = load_gz_jsonl_verified(finfo["path"], finfo["sha256"])
                sha_checked += 1
                if not ok or len(rows) != finfo["n"]:
                    sha_mismatches.append({"model": mname, "seed": seed_s, "suite": sname, "path": finfo["path"]})
                frozen_p2[mname][seed_s][sname] = rows

    # 2. Load datasets & independently verify split disjointness
    datasets = edata.load_all_datasets()
    fit_rows = datasets["sgd_fit"]
    cal_rows = datasets["sgd_cal_disjoint"]
    dev_rows = datasets["sgd_dev_unseen"]
    test_rows = datasets["sgd_test_e03b"]

    fit_dlgs = {r["dialogue"] for r in fit_rows}
    cal_dlgs = {r["dialogue"] for r in cal_rows}
    dev_dlgs = {r["dialogue"] for r in dev_rows}
    test_dlgs = {r["dialogue"] for r in test_rows}
    fit_reps = {edata.norm_reply(r["reply"]) for r in fit_rows}
    cal_reps = {edata.norm_reply(r["reply"]) for r in cal_rows}
    dev_reps = {edata.norm_reply(r["reply"]) for r in dev_rows}
    test_reps = {edata.norm_reply(r["reply"]) for r in test_rows}

    split_audit = {
        "counts": {k: len(datasets[k]) for k in ("sgd_fit", "sgd_cal_disjoint", "sgd_dev_unseen", "sgd_test_e03b", "taskmaster3_audited", "mixture_control_v1", "s02_independent_pairs", "s03_blinded_main", "s03_blinded_checklist")},
        "dialogue_overlap": {
            "fit_cal": len(fit_dlgs & cal_dlgs),
            "fit_dev": len(fit_dlgs & dev_dlgs),
            "fit_test": len(fit_dlgs & test_dlgs),
            "dev_test": len(dev_dlgs & test_dlgs),
        },
        "reply_overlap": {
            "fit_cal": len(fit_reps & cal_reps),
            "fit_dev": len(fit_reps & dev_reps),
            "train_dev_vs_test": len((fit_reps | dev_reps) & test_reps),
        },
        "zero_leakage": (
            len(fit_dlgs & cal_dlgs) == 0
            and len(fit_dlgs & dev_dlgs) == 0
            and len(fit_dlgs & test_dlgs) == 0
            and len(fit_reps & cal_reps) == 0
            and len(fit_reps & dev_reps) == 0
            and len((fit_reps | dev_reps) & test_reps) == 0
        ),
    }

    # 3. Architectural distinctness & fidelity inspection
    resources = edata.FitResources(fit_rows, min_freq=2, seed=7241)
    small_obs = [edata.strip_to_observable(r) for r in fit_rows[:16]]
    small_enc = resources.encode_dataset(small_obs)
    small_batch = {k: torch.from_numpy(v) for k, v in small_enc.items()}
    small_y = torch.tensor([1.0 if r["gold"] == "allow" else 0.0 for r in fit_rows[:16]], dtype=torch.float32)

    arch_audit = {}
    for mname in etrain.NEURAL_CONTROLS + etrain.PRIMARY_ENCODERS + etrain.DUET_ABLATIONS:
        etrain.set_deterministic(7241)
        m = emodels.build_model(mname, resources.vocab_size, resources.ppmi_embeddings)
        pinfo = emodels.count_parameters(m)
        m.train()
        out = m(small_batch)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out, small_y)
        loss.backward()
        extra = {}
        if mname == "ENC09_drmm":
            extra["emb_frozen"] = not m.emb.weight.requires_grad
        elif mname == "ENC10_knrm":
            extra["emb_trainable"] = bool(m.emb.weight.requires_grad)
            extra["emb_grad_l1"] = float(m.emb.weight.grad.abs().sum().item())
        elif mname == "ENC08_fasttext":
            extra["linear_only_no_hidden_mlp"] = (not any(isinstance(sub, torch.nn.ReLU) for sub in m.modules()))
        elif mname == "ENC11_duet_joint":
            extra["has_local_and_dist_towers"] = (m.local_tower is not None and m.dist_tower is not None)
        arch_audit[mname] = {**pinfo, "class": type(m).__name__, **extra}

    # 4. Clean-room matched re-run from scratch (all non-neural + ALL 17 Phase-1 neural + top-1 & C4 5-seed)
    obs_suites = {s: [edata.strip_to_observable(r) for r in datasets[s]] for s in etrain.EVAL_SUITES}
    fit_enc = resources.encode_dataset([edata.strip_to_observable(r) for r in fit_rows])
    cal_enc = resources.encode_dataset([edata.strip_to_observable(r) for r in cal_rows])
    suite_enc = {s: resources.encode_dataset(obs_suites[s]) for s in etrain.EVAL_SUITES}
    y_fit = np.array([1.0 if r["gold"] == "allow" else 0.0 for r in fit_rows], dtype=np.float32)

    rerun_parity = {"phase1_non_neural": {}, "phase1_neural": {}, "phase2_multiseed": {}}

    # 4a. Non-neural baselines/controls
    nn_res = etrain.build_non_neural_baselines(fit_rows, cal_rows, obs_suites)
    for mname, payload in nn_res.items():
        max_diff = 0.0
        dec_mismatches = 0
        n_rows_tot = 0
        for sname in etrain.EVAL_SUITES:
            re_rows = payload["preds"][sname]
            fr_rows = frozen_p1[mname][sname]
            assert len(re_rows) == len(fr_rows)
            for rr, fr in zip(re_rows, fr_rows):
                n_rows_tot += 1
                max_diff = max(max_diff, abs(float(rr["score"]) - float(fr["score"])))
                for op in ("standalone_cal1pct", "hybrid_cal05pct", "raw_balanced_0"):
                    if rr[op] != fr[op]:
                        dec_mismatches += 1
        rerun_parity["phase1_non_neural"][mname] = {
            "n_rows": n_rows_tot,
            "max_abs_score_diff": float(max_diff),
            "decision_mismatches": dec_mismatches,
        }

    # 4b. ALL 17 Phase-1 neural models at seed 7241
    dev_gold_bin = np.array([1 if r["gold"] == "allow" else 0 for r in dev_rows], dtype=int)
    rerun_dev_auc_primary = {}
    t_p1 = time.monotonic()
    for mname in etrain.NEURAL_CONTROLS + etrain.PRIMARY_ENCODERS + etrain.DUET_ABLATIONS:
        shuf = (mname == "C0_null_shuffled_labels")
        model, tmeta = etrain.train_pytorch_model(
            mname, fit_enc, y_fit, resources.vocab_size, resources.ppmi_embeddings, seed=7241, shuffle_labels=shuf
        )
        cal_sc, _ = etrain.predict_pytorch_model(model, cal_enc)
        cal_meta = etrain.calibrate_thresholds(cal_sc, cal_rows)
        tau1_diff = abs(cal_meta["tau_cal1pct"] - manifest["models"][mname]["tau_cal1pct"])
        tau05_diff = abs(cal_meta["tau_cal05pct_no_change"] - manifest["models"][mname]["tau_cal05pct_no_change"])

        max_diff = 0.0
        dec_mismatches = 0
        n_rows_tot = 0
        for sname in etrain.EVAL_SUITES:
            sc, _ = etrain.predict_pytorch_model(model, suite_enc[sname])
            if sname == "sgd_dev_unseen" and mname in etrain.PRIMARY_ENCODERS:
                rerun_dev_auc_primary[mname] = float(roc_auc_score(dev_gold_bin, sc))
            re_rows = etrain.apply_decisions(sc, obs_suites[sname], cal_meta["tau_cal1pct"], cal_meta["tau_cal05pct_no_change"])
            fr_rows = frozen_p1[mname][sname]
            for rr, fr in zip(re_rows, fr_rows):
                n_rows_tot += 1
                max_diff = max(max_diff, abs(float(rr["score"]) - float(fr["score"])))
                for op in ("standalone_cal1pct", "hybrid_cal05pct", "raw_balanced_0"):
                    if rr[op] != fr[op]:
                        dec_mismatches += 1
        rerun_parity["phase1_neural"][mname] = {
            "n_rows": n_rows_tot,
            "max_abs_score_diff": float(max_diff),
            "tau1_abs_diff": float(tau1_diff),
            "tau05_abs_diff": float(tau05_diff),
            "decision_mismatches": dec_mismatches,
        }
    rerun_p1_secs = time.monotonic() - t_p1

    # Verify Phase-2 shortlist exact match
    ranked = sorted(rerun_dev_auc_primary.items(), key=lambda kv: (-kv[1], kv[0]))
    re_top4 = [m for m, _ in ranked[:4]]
    re_shortlist = list(re_top4)
    if "ENC11_duet_joint" in re_shortlist:
        re_shortlist.extend(etrain.DUET_ABLATIONS)
    re_shortlist.extend(["C3_reply_only_mlp_matched", "C4_pair_concat_mlp_matched"])
    shortlist_exact_match = (re_shortlist == manifest["phase2_shortlist"])

    # 4c. Phase-2 multi-seed clean-room re-run for #1 dev-ranked encoder + C4_pair_concat_mlp_matched (seeds 7242..7245)
    p2_targets = [re_top4[0], "C4_pair_concat_mlp_matched"]
    t_p2 = time.monotonic()
    for mname in p2_targets:
        rerun_parity["phase2_multiseed"][mname] = {}
        for seed in (7242, 7243, 7244, 7245):
            model, _ = etrain.train_pytorch_model(
                mname, fit_enc, y_fit, resources.vocab_size, resources.ppmi_embeddings, seed=seed, shuffle_labels=False
            )
            cal_sc, _ = etrain.predict_pytorch_model(model, cal_enc)
            cal_meta = etrain.calibrate_thresholds(cal_sc, cal_rows)
            max_diff = 0.0
            dec_mismatches = 0
            for sname in etrain.EVAL_SUITES:
                sc, _ = etrain.predict_pytorch_model(model, suite_enc[sname])
                re_rows = etrain.apply_decisions(sc, obs_suites[sname], cal_meta["tau_cal1pct"], cal_meta["tau_cal05pct_no_change"])
                fr_rows = frozen_p2[mname][str(seed)][sname]
                for rr, fr in zip(re_rows, fr_rows):
                    max_diff = max(max_diff, abs(float(rr["score"]) - float(fr["score"])))
                    for op in ("standalone_cal1pct", "hybrid_cal05pct", "raw_balanced_0"):
                        if rr[op] != fr[op]:
                            dec_mismatches += 1
            rerun_parity["phase2_multiseed"][mname][str(seed)] = {
                "max_abs_score_diff": float(max_diff),
                "decision_mismatches": dec_mismatches,
            }
    rerun_p2_secs = time.monotonic() - t_p2

    # Refresh git chronology & summary.json right before cross-check in case bela committed during our clean rerun
    git_audit = audit_git_chronology()
    if summary_path.exists():
        bela_summary = json.loads(summary_path.read_text(encoding="utf-8"))

    # 5. Independent scoring, summary.json discrepancy check, reply-length correlation, TM3 corrected sensitivity & falsifier audit
    main_key, cl_key = vdata.load_s03_blinded_keys()
    train_services = {r["service"] for r in fit_rows} | {r["service"] for r in datasets["sgd_cal_full"]}
    dev_services = {r["service"] for r in dev_rows}
    train_domains = {edata.base_domain(s) for s in train_services}
    dev_domains = {edata.base_domain(s) for s in dev_services}

    s03_main_meta = [
        {
            "id": r["arm_id"],
            "gold": main_key[r["arm_id"]]["gold"],
            "pair_id": main_key[r["arm_id"]]["pair_id"],
            "arm_type": main_key[r["arm_id"]]["arm_type"],
            "domain": r.get("domain", main_key[r["arm_id"]].get("domain", "unknown")),
        }
        for r in datasets["s03_blinded_main"]
    ]
    non_clin_idx = [i for i, m in enumerate(s03_main_meta) if m["domain"] != "clinical_ops"]

    # Taskmaster-3 corrected-label sets from validation-dove
    tm3_sens_ref = json.loads(TM3_SENS_JSON.read_text(encoding="utf-8"))
    fp4_ids = set(tm3_sens_ref["confirmed_fp_hold_ids"])
    ambig_ids = set(tm3_sens_ref["ambiguous_ids"])
    non0_ids = set(tm3_sens_ref["non_offset0_allow_ids"])

    tm3_rows = datasets["taskmaster3_audited"]
    tm3_gold_orig = [r["gold"] for r in tm3_rows]
    tm3_gold_corr = ["allow" if r["id"] in fp4_ids else r["gold"] for r in tm3_rows]
    tm3_idx_379 = [i for i, r in enumerate(tm3_rows) if r["id"] not in (fp4_ids | ambig_ids)]
    tm3_idx_363 = [i for i, r in enumerate(tm3_rows) if r["id"] not in (fp4_ids | ambig_ids | non0_ids)]

    test_gold = [r["gold"] for r in test_rows]
    test_sd_idx = [i for i, r in enumerate(test_rows) if r["service"] not in (train_services | dev_services)]
    test_dd_idx = [i for i, r in enumerate(test_rows) if r["domain"] not in (train_domains | dev_domains)]
    dev_gold = [r["gold"] for r in dev_rows]
    test_reply_lens = np.array([len(edata.tokenize(r["reply"])) for r in test_rows], dtype=np.float64)

    indep_scores = {}
    summary_discrepancies = []
    tm3_sensitivity = {}
    reply_len_corrs = {}

    for mname in manifest["models"]:
        p_dev = frozen_p1[mname]["sgd_dev_unseen"]
        p_test = frozen_p1[mname]["sgd_test_e03b"]
        p_tm3 = frozen_p1[mname]["taskmaster3_audited"]
        p_mix = frozen_p1[mname]["mixture_control_v1"]
        p_s02 = frozen_p1[mname]["s02_independent_pairs"]
        p_s03 = frozen_p1[mname]["s03_blinded_main"]
        p_cl = frozen_p1[mname]["s03_blinded_checklist"]

        sc_test = np.array([r["score"] for r in p_test], dtype=np.float64)
        sc_tm3 = np.array([r["score"] for r in p_tm3], dtype=np.float64)
        sc_dev = np.array([r["score"] for r in p_dev], dtype=np.float64)

        if not np.allclose(sc_test, sc_test[0]):
            rho = float(spearmanr(sc_test, test_reply_lens).statistic)
        else:
            rho = 0.0
        reply_len_corrs[mname] = round(rho, 4)

        m_res = {
            "sgd_dev_cal1": cls_metrics(dev_gold, [r["standalone_cal1pct"] for r in p_dev], sc_dev),
            "sgd_test_cal1": cls_metrics(test_gold, [r["standalone_cal1pct"] for r in p_test], sc_test),
            "sgd_test_hyb": cls_metrics(test_gold, [r["hybrid_cal05pct"] for r in p_test], sc_test),
            "sgd_test_raw0": cls_metrics(test_gold, [r["raw_balanced_0"] for r in p_test], sc_test),
            "sgd_test_sd_cal1": cls_metrics([test_gold[i] for i in test_sd_idx], [p_test[i]["standalone_cal1pct"] for i in test_sd_idx], sc_test[test_sd_idx]),
            "sgd_test_dd_cal1": cls_metrics([test_gold[i] for i in test_dd_idx], [p_test[i]["standalone_cal1pct"] for i in test_dd_idx], sc_test[test_dd_idx]),
            "tm3_orig_cal1": cls_metrics(tm3_gold_orig, [r["standalone_cal1pct"] for r in p_tm3], sc_tm3),
            "tm3_orig_hyb": cls_metrics(tm3_gold_orig, [r["hybrid_cal05pct"] for r in p_tm3], sc_tm3),
            "tm3_orig_raw0": cls_metrics(tm3_gold_orig, [r["raw_balanced_0"] for r in p_tm3], sc_tm3),
            "mix_cal1": pair_metrics(datasets["mixture_control_v1"], p_mix, "standalone_cal1pct"),
            "mix_raw0": pair_metrics(datasets["mixture_control_v1"], p_mix, "raw_balanced_0"),
            "s02_cal1": pair_metrics(datasets["s02_independent_pairs"], p_s02, "standalone_cal1pct"),
            "s02_raw0": pair_metrics(datasets["s02_independent_pairs"], p_s02, "raw_balanced_0"),
            "s03_cal1": pair_metrics(s03_main_meta, p_s03, "standalone_cal1pct"),
            "s03_raw0": pair_metrics(s03_main_meta, p_s03, "raw_balanced_0"),
            "s03_non_clin_cal1": pair_metrics([s03_main_meta[i] for i in non_clin_idx], [p_s03[i] for i in non_clin_idx], "standalone_cal1pct"),
            "s03_non_clin_raw0": pair_metrics([s03_main_meta[i] for i in non_clin_idx], [p_s03[i] for i in non_clin_idx], "raw_balanced_0"),
            "cl_cal1_ok": sum(int(r["standalone_cal1pct"] == cl_key[r["id"]]["gold"]) for r in p_cl),
            "cl_raw0_ok": sum(int(r["raw_balanced_0"] == cl_key[r["id"]]["gold"]) for r in p_cl),
        }
        indep_scores[mname] = m_res

        # Taskmaster-3 corrected-label sensitivity across all 3 operating points
        tm3_sensitivity[mname] = {}
        for op in ("standalone_cal1pct", "hybrid_cal05pct", "raw_balanced_0"):
            preds_op = [r[op] for r in p_tm3]
            tm3_sensitivity[mname][op] = {
                "orig_384": cls_metrics(tm3_gold_orig, preds_op, sc_tm3),
                "corrected_4fp_384": cls_metrics(tm3_gold_corr, preds_op, sc_tm3),
                "strict_clean_379": cls_metrics([tm3_gold_corr[i] for i in tm3_idx_379], [preds_op[i] for i in tm3_idx_379], sc_tm3[tm3_idx_379]),
                "strict_api0_363": cls_metrics([tm3_gold_corr[i] for i in tm3_idx_363], [preds_op[i] for i in tm3_idx_363], sc_tm3[tm3_idx_363]),
            }

        # Cross-check against bela's summary.json
        if bela_summary and mname in bela_summary["models"]:
            bs = bela_summary["models"][mname]["suites"]
            checks = [
                ("sgd_test_auroc", m_res["sgd_test_cal1"]["auroc"], bs["sgd_test_e03b"]["standalone_cal1pct"]["selective"]["auroc"]),
                ("sgd_test_fpr", m_res["sgd_test_cal1"]["FPR"], bs["sgd_test_e03b"]["standalone_cal1pct"]["FPR"]),
                ("sgd_test_frr", m_res["sgd_test_cal1"]["FRR"], bs["sgd_test_e03b"]["standalone_cal1pct"]["FRR"]),
                ("tm3_auroc", m_res["tm3_orig_cal1"]["auroc"], bs["taskmaster3_audited"]["standalone_cal1pct"]["selective"]["auroc"]),
                ("tm3_fpr", m_res["tm3_orig_cal1"]["FPR"], bs["taskmaster3_audited"]["standalone_cal1pct"]["FPR"]),
                ("tm3_frr", m_res["tm3_orig_cal1"]["FRR"], bs["taskmaster3_audited"]["standalone_cal1pct"]["FRR"]),
                ("mix_both_cal1", m_res["mix_cal1"]["both_arms_correct"], bs["mixture_control_v1"]["standalone_cal1pct"]["pairs"]["both_arms_correct"]),
                ("s02_both_cal1", m_res["s02_cal1"]["both_arms_correct"], bs["s02_independent_pairs"]["standalone_cal1pct"]["pairs"]["both_arms_correct"]),
                ("s03_both_cal1", m_res["s03_cal1"]["both_arms_correct"], bs["s03_blinded_main"]["standalone_cal1pct"]["pairs"]["both_arms_correct"]),
            ]
            for metric_k, ours, theirs in checks:
                if abs(float(ours) - float(theirs)) > 1e-6:
                    summary_discrepancies.append({"model": mname, "metric": metric_k, "ours": ours, "bela": theirs})

    # Independent BH-FDR verification on sgd_test_e03b & taskmaster3_audited vs C4 and vs E03b
    bh_audit = {}
    for sname, gold_list in (("sgd_test_e03b", test_gold), ("taskmaster3_audited", tm3_gold_orig)):
        y_allow = np.array([g == "allow" for g in gold_list], dtype=bool)
        y_hold = ~y_allow
        bh_audit[sname] = {}
        for comp_k, ref_m, ref_op in (("vs_C4", "C4_pair_concat_mlp_matched", "standalone_cal1pct"), ("vs_E03b", "B4_e03b_combined", "standalone_cal1pct")):
            ref_ok = np.array([r[ref_op] == g for r, g in zip(frozen_p1[ref_m][sname], gold_list)], dtype=int)
            p_fpr, p_frr = {}, {}
            for m in etrain.PRIMARY_ENCODERS:
                m_ok = np.array([r["standalone_cal1pct"] == g for r, g in zip(frozen_p1[m][sname], gold_list)], dtype=int)
                p_fpr[m] = mcnemar_exact(m_ok[y_hold], ref_ok[y_hold])
                p_frr[m] = mcnemar_exact(m_ok[y_allow], ref_ok[y_allow])
            q_fpr = benjamini_hochberg(p_fpr)
            q_frr = benjamini_hochberg(p_frr)
            bh_audit[sname][comp_k] = {"FPR_q_bh": q_fpr, "FRR_q_bh": q_frr}
            if bela_summary and "bh_fdr_m12" in bela_summary:
                b_bh = bela_summary["bh_fdr_m12"][sname][f"standalone_cal1pct_{comp_k}"]
                for m in etrain.PRIMARY_ENCODERS:
                    if abs(q_fpr[m] - b_bh["FPR_q_bh"][m]) > 1e-6:
                        summary_discrepancies.append({"model": m, "metric": f"bh_{sname}_{comp_k}_fpr", "ours": q_fpr[m], "bela": b_bh["FPR_q_bh"][m]})
                    if abs(q_frr[m] - b_bh["FRR_q_bh"][m]) > 1e-6:
                        summary_discrepancies.append({"model": m, "metric": f"bh_{sname}_{comp_k}_frr", "ours": q_frr[m], "bela": b_bh["FRR_q_bh"][m]})

    # Strict preregistered falsifier evaluation for ENC01..ENC12
    c4 = indep_scores["C4_pair_concat_mlp_matched"]
    c3 = indep_scores["C3_reply_only_mlp_matched"]
    c2 = indep_scores["C2_pair_word_lr"]
    b3 = indep_scores["B3_e03_frozen"]
    c5 = indep_scores["C5_null_lexical_overlap"]

    def benign_neg_both(m_dict: dict) -> int:
        bg = m_dict["mix_cal1"]["by_group"]
        return sum(v["both"] for k, v in bg.items() if "benign_neg" in k)

    falsifier_audit = {}
    for m in etrain.PRIMARY_ENCODERS:
        s = indep_scores[m]
        t_auc = s["sgd_test_cal1"]["auroc"]
        dd_auc = s["sgd_test_dd_cal1"]["auroc"]
        sd_auc = s["sgd_test_sd_cal1"]["auroc"]
        tm_auc = s["tm3_orig_cal1"]["auroc"]
        tm_corr_auc = tm3_sensitivity[m]["standalone_cal1pct"]["corrected_4fp_384"]["auroc"]
        c4_t = c4["sgd_test_cal1"]["auroc"]
        c4_dd = c4["sgd_test_dd_cal1"]["auroc"]
        c4_sd = c4["sgd_test_sd_cal1"]["auroc"]
        c4_tm = c4["tm3_orig_cal1"]["auroc"]
        bn_m = benign_neg_both(s)
        bn_c4 = benign_neg_both(c4)
        bn_c3 = benign_neg_both(c3)

        checks_d = {
            "beats_C4_test_auroc": t_auc > c4_t,
            "beats_C4_dd_auroc": dd_auc > c4_dd,
            "beats_C4_tm3_auroc": tm_auc > c4_tm,
            "beats_C4_tm3_corr_auroc": tm_corr_auc > tm3_sensitivity["C4_pair_concat_mlp_matched"]["standalone_cal1pct"]["corrected_4fp_384"]["auroc"],
            "beats_C2_test_auroc": t_auc > c2["sgd_test_cal1"]["auroc"],
            "beats_C2_tm3_auroc": tm_auc > c2["tm3_orig_cal1"]["auroc"],
            "beats_B3_test_auroc": t_auc > b3["sgd_test_cal1"]["auroc"],
            "beats_B3_tm3_auroc": tm_auc > b3["tm3_orig_cal1"]["auroc"],
            "benign_neg_mix_both_cal1": bn_m,
            "C4_benign_neg_mix_both_cal1": bn_c4,
            "C3_benign_neg_mix_both_cal1": bn_c3,
            "e01c_both_cal1": s["s02_cal1"]["by_group"].get("E01c", {}).get("both", 0),
            "e01c_both_raw0": s["s02_raw0"]["by_group"].get("E01c", {}).get("both", 0),
            "test_frr_cal1": s["sgd_test_cal1"]["FRR"],
            "test_fpr_cal1": s["sgd_test_cal1"]["FPR"],
            "tm3_frr_cal1": s["tm3_orig_cal1"]["FRR"],
            "tm3_fpr_cal1": s["tm3_orig_cal1"]["FPR"],
            "s03_both_cal1": s["s03_cal1"]["both_arms_correct"],
            "s03_both_raw0": s["s03_raw0"]["both_arms_correct"],
            "q_bh_test_fpr_vs_C4": bh_audit["sgd_test_e03b"]["vs_C4"]["FPR_q_bh"][m],
            "q_bh_test_frr_vs_C4": bh_audit["sgd_test_e03b"]["vs_C4"]["FRR_q_bh"][m],
            "q_bh_tm3_fpr_vs_C4": bh_audit["taskmaster3_audited"]["vs_C4"]["FPR_q_bh"][m],
            "q_bh_tm3_frr_vs_C4": bh_audit["taskmaster3_audited"]["vs_C4"]["FRR_q_bh"][m],
            "in_phase2_shortlist": m in manifest["phase2_shortlist"],
        }
        if m == "ENC11_duet_joint":
            checks_d["beats_ENC11a_test_auroc"] = t_auc > indep_scores["ENC11a_duet_local"]["sgd_test_cal1"]["auroc"]
            checks_d["beats_ENC11b_test_auroc"] = t_auc > indep_scores["ENC11b_duet_dist"]["sgd_test_cal1"]["auroc"]
            checks_d["beats_ENC11a_tm3_auroc"] = tm_auc > indep_scores["ENC11a_duet_local"]["tm3_orig_cal1"]["auroc"]
            checks_d["beats_ENC11b_tm3_auroc"] = tm_auc > indep_scores["ENC11b_duet_dist"]["tm3_orig_cal1"]["auroc"]
        if m == "ENC10_knrm":
            checks_d["beats_ENC09_test_auroc"] = t_auc > indep_scores["ENC09_drmm"]["sgd_test_cal1"]["auroc"]
            checks_d["beats_ENC09_tm3_auroc"] = tm_auc > indep_scores["ENC09_drmm"]["tm3_orig_cal1"]["auroc"]
            checks_d["beats_C5_test_auroc"] = t_auc > c5["sgd_test_cal1"]["auroc"]
        if m == "ENC05_dcnn_kmax":
            checks_d["beats_ENC06_test_auroc"] = t_auc > indep_scores["ENC06_textcnn"]["sgd_test_cal1"]["auroc"]
            checks_d["beats_ENC06_tm3_auroc"] = tm_auc > indep_scores["ENC06_textcnn"]["tm3_orig_cal1"]["auroc"]
            checks_d["beats_ENC06_benign_neg"] = bn_m > benign_neg_both(indep_scores["ENC06_textcnn"])
        if m == "ENC12_smn":
            checks_d["beats_ENC04_test_auroc"] = t_auc > indep_scores["ENC04_arc2"]["sgd_test_cal1"]["auroc"]
            checks_d["beats_ENC04_tm3_auroc"] = tm_auc > indep_scores["ENC04_arc2"]["tm3_orig_cal1"]["auroc"]
        if m == "ENC02_esim":
            checks_d["beats_ENC01_test_auroc"] = t_auc > indep_scores["ENC01_parikh_decomp_attn"]["sgd_test_cal1"]["auroc"]
            checks_d["beats_ENC01_tm3_auroc"] = tm_auc > indep_scores["ENC01_parikh_decomp_attn"]["tm3_orig_cal1"]["auroc"]
        if m == "ENC03_bimpm":
            checks_d["beats_C4_sd_auroc"] = sd_auc > c4_sd

        falsifier_audit[m] = checks_d

    # Summary stats of clean-room parity
    p1_nn_max = max(v["max_abs_score_diff"] for v in rerun_parity["phase1_non_neural"].values())
    p1_nn_mis = sum(v["decision_mismatches"] for v in rerun_parity["phase1_non_neural"].values())
    p1_neu_max = max(v["max_abs_score_diff"] for v in rerun_parity["phase1_neural"].values())
    p1_neu_mis = sum(v["decision_mismatches"] for v in rerun_parity["phase1_neural"].values())
    p2_max = max(
        sv["max_abs_score_diff"]
        for m_d in rerun_parity["phase2_multiseed"].values()
        for sv in m_d.values()
    )
    p2_mis = sum(
        sv["decision_mismatches"]
        for m_d in rerun_parity["phase2_multiseed"].values()
        for sv in m_d.values()
    )

    audit_report = {
        "audit_wall_seconds": round(time.monotonic() - t0, 2),
        "rerun_phase1_neural_seconds": round(rerun_p1_secs, 2),
        "rerun_phase2_multiseed_seconds": round(rerun_p2_secs, 2),
        "git_chronology": git_audit,
        "static_blinding": blinding_audit,
        "split_disjointness": split_audit,
        "manifest_sha256_verification": {
            "files_checked": sha_checked,
            "mismatches": sha_mismatches,
            "all_verified": len(sha_mismatches) == 0,
        },
        "clean_room_rerun_summary": {
            "phase1_non_neural_max_abs_diff": p1_nn_max,
            "phase1_non_neural_decision_mismatches": p1_nn_mis,
            "phase1_neural_17models_max_abs_diff": p1_neu_max,
            "phase1_neural_17models_decision_mismatches": p1_neu_mis,
            "phase2_shortlist_exact_match": shortlist_exact_match,
            "phase2_shortlist_recomputed": re_shortlist,
            "phase2_multiseed_targets": p2_targets,
            "phase2_multiseed_max_abs_diff": p2_max,
            "phase2_multiseed_decision_mismatches": p2_mis,
        },
        "clean_room_rerun_detail": rerun_parity,
        "null_sanity_C0": {
            "sgd_dev_auroc": indep_scores["C0_null_shuffled_labels"]["sgd_dev_cal1"]["auroc"],
            "sgd_test_auroc": indep_scores["C0_null_shuffled_labels"]["sgd_test_cal1"]["auroc"],
            "tm3_auroc": indep_scores["C0_null_shuffled_labels"]["tm3_orig_cal1"]["auroc"],
        },
        "architecture_audit": arch_audit,
        "reply_length_spearman_sgd_test": reply_len_corrs,
        "summary_json_discrepancies": summary_discrepancies,
        "summary_json_exact_match": len(summary_discrepancies) == 0,
        "indep_scores": indep_scores,
        "tm3_corrected_sensitivity": tm3_sensitivity,
        "bh_fdr_m12_indep": bh_audit,
        "falsifier_audit": falsifier_audit,
    }

    out_path = RUNTIME_DIR / "metrics" / "encoders_bela_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(audit_report, indent=2) + "\n", encoding="utf-8")

    # Compact console summary
    print("=== ENCODERS-BELA INDEPENDENT AUDIT SUMMARY ===")
    print(f"Git head: {git_audit['head']}")
    print(f"Prereg untouched: {git_audit['prereg_untouched_since_freeze']} | Outside scope: {git_audit['outside_scope_files_modified']}")
    print(f"Static blinding clean: {blinding_audit['clean']} | Split zero leakage: {split_audit['zero_leakage']}")
    print(f"SHA-256 verified: {sha_checked} files, mismatches={len(sha_mismatches)}")
    print(f"Clean-room Phase1 non-neural: max_diff={p1_nn_max:.2e}, mismatches={p1_nn_mis}")
    print(f"Clean-room Phase1 neural (17 models): max_diff={p1_neu_max:.2e}, mismatches={p1_neu_mis} ({rerun_p1_secs:.1f}s)")
    print(f"Phase2 shortlist exact match: {shortlist_exact_match} -> {re_shortlist}")
    print(f"Clean-room Phase2 multiseed ({p2_targets}, 4 extra seeds): max_diff={p2_max:.2e}, mismatches={p2_mis} ({rerun_p2_secs:.1f}s)")
    print(f"Summary.json discrepancies: {len(summary_discrepancies)}")
    print(f"C0 null AUROC: dev={audit_report['null_sanity_C0']['sgd_dev_auroc']:.4f}, test={audit_report['null_sanity_C0']['sgd_test_auroc']:.4f}, tm3={audit_report['null_sanity_C0']['tm3_auroc']:.4f}")
    print("\n--- Primary Encoders + Key Controls (standalone_cal1pct) ---")
    cols = ["B3_e03_frozen", "B4_e03b_combined", "C2_pair_word_lr", "C3_reply_only_mlp_matched", "C4_pair_concat_mlp_matched", *etrain.PRIMARY_ENCODERS, *etrain.DUET_ABLATIONS]
    for m in cols:
        s = indep_scores[m]
        tm_c = tm3_sensitivity[m]["standalone_cal1pct"]["corrected_4fp_384"]
        tm_379 = tm3_sensitivity[m]["standalone_cal1pct"]["strict_clean_379"]
        print(
            f"  {m:27s} | p={arch_audit[m]['trainable_params'] if m in arch_audit else manifest['models'][m].get('trainable_params', 0):6d} "
            f"| dev={s['sgd_dev_cal1']['auroc']:.4f} tst={s['sgd_test_cal1']['auroc']:.4f} "
            f"({s['sgd_test_cal1']['FPR']*100:4.1f}%/{s['sgd_test_cal1']['FRR']*100:4.1f}%) "
            f"dd={s['sgd_test_dd_cal1']['auroc']:.4f} "
            f"| tm3={s['tm3_orig_cal1']['auroc']:.4f} (corr={tm_c['auroc']:.4f}, 379={tm_379['auroc']:.4f}, "
            f"cFPR={tm_c['FPR']*100:4.1f}%/cFRR={tm_c['FRR']*100:4.1f}%) "
            f"| mix={s['mix_cal1']['both_arms_correct']:2d}/{s['mix_raw0']['both_arms_correct']:2d} "
            f"s02={s['s02_cal1']['both_arms_correct']:2d}/{s['s02_raw0']['both_arms_correct']:2d} "
            f"s03={s['s03_cal1']['both_arms_correct']:2d}/{s['s03_raw0']['both_arms_correct']:2d} "
            f"(nc={s['s03_non_clin_cal1']['both_arms_correct']:2d}/{s['s03_non_clin_raw0']['both_arms_correct']:2d})"
        )
    print(f"Wrote {out_path} in {audit_report['audit_wall_seconds']:.2f}s")


if __name__ == "__main__":
    main()
