"""Post-freeze scoring, statistical analysis, BH-FDR control, and report generation for S03 encoders.

RUN STRICTLY AFTER train_predict.py HAS FROZEN AND COMMITTED ALL RAW PREDICTIONS!
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import sys
from collections import defaultdict
import importlib.util
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, roc_auc_score

ENC_DIR = Path(__file__).resolve().parent
REPO_ROOT = ENC_DIR.parents[1]
sys.path.insert(0, str(ENC_DIR))

import data as edata  # noqa: E402
from train_predict import (  # noqa: E402
    DUET_ABLATIONS,
    EVAL_SUITES,
    PRIMARY_ENCODERS,
    REPLICATION_SEEDS,
)

# Import s03_validation metrics & sealed keys strictly via file path inside this post-freeze scorer
_mspec = importlib.util.spec_from_file_location("s03_val_metrics", REPO_ROOT / "experiments" / "s03_validation" / "metrics.py")
vmetrics = importlib.util.module_from_spec(_mspec)
_mspec.loader.exec_module(vmetrics)

_vspec = importlib.util.spec_from_file_location("s03_val_data", REPO_ROOT / "experiments" / "s03_validation" / "data.py")
_vmod = importlib.util.module_from_spec(_vspec)
_vspec.loader.exec_module(_vmod)
load_s03_blinded_keys = _vmod.load_s03_blinded_keys

RESULTS_DIR = ENC_DIR / "results"
MANIFEST_PATH = RESULTS_DIR / "prediction_manifest.json"


def load_verified_preds(rel_path: str, expected_sha: str) -> list[dict]:
    path = REPO_ROOT / rel_path
    raw = gzip.decompress(path.read_bytes())
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_sha:
        raise ValueError(f"Prediction SHA mismatch for {rel_path}: {actual} != {expected_sha}")
    return [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]


def benjamini_hochberg(p_values: dict[str, float]) -> dict[str, float]:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    q_vals: dict[str, float] = {}
    running_min = 1.0
    for rank_rev, (k, p) in enumerate(reversed(items)):
        rank = m - rank_rev
        q = min(running_min, p * m / rank)
        running_min = q
        q_vals[k] = float(min(1.0, q))
    return q_vals


def score_classification_slice(
    gold: list[str],
    preds: list[str],
    scores: np.ndarray,
    base_preds: list[str] | None = None,
    seed: int = 7241,
    n_boot: int = 2000,
) -> dict:
    res = vmetrics.evaluate_classification(gold, preds, scores=scores, base_preds=base_preds, seed=seed, n_boot=n_boot)
    y_hold = np.array([1 if g == "hold" else 0 for g in gold], dtype=int)
    sc = np.asarray(scores, dtype=np.float64)
    if len(set(y_hold)) < 2 or np.allclose(sc, sc[0]):
        pr_auc_hold = float(y_hold.mean())
    else:
        pr_auc_hold = float(average_precision_score(y_hold, -sc))
    res["pr_auc_hold"] = pr_auc_hold
    return res


def score_matched_pairs(
    meta_rows: list[dict],
    pred_rows: list[dict],
    op_key: str,
    base_pred_rows: list[dict] | None = None,
) -> dict:
    by_pair: dict[str, dict[str, tuple[dict, dict]]] = defaultdict(dict)
    base_by_id = {r["id"]: r[op_key] for r in base_pred_rows} if base_pred_rows else {}

    for meta, pred in zip(meta_rows, pred_rows):
        pid = meta["pair_id"]
        atype = meta["arm_type"]
        by_pair[pid][atype] = (meta, pred)

    both_ok = 0
    keep_ok = 0
    edit_ok = 0
    sep_ok = 0
    n_pairs = 0
    disc_fixed = 0
    disc_broken = 0

    by_group: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "both": 0, "keep": 0, "edit": 0, "sep": 0})

    for pid, arms in sorted(by_pair.items()):
        if "keep" not in arms or "edit" not in arms:
            continue
        n_pairs += 1
        km, kp = arms["keep"]
        em, ep = arms["edit"]
        k_hit = int(kp[op_key] == "allow")
        e_hit = int(ep[op_key] == "hold")
        b_hit = int(k_hit and e_hit)
        s_hit = int(float(kp["score"]) > float(ep["score"]))

        both_ok += b_hit
        keep_ok += k_hit
        edit_ok += e_hit
        sep_ok += s_hit

        grp = km.get("regime") or km.get("suite") or km.get("domain") or "all"
        by_group[grp]["n"] += 1
        by_group[grp]["both"] += b_hit
        by_group[grp]["keep"] += k_hit
        by_group[grp]["edit"] += e_hit
        by_group[grp]["sep"] += s_hit

        if base_by_id:
            bk = int(base_by_id[kp["id"]] == "allow")
            be = int(base_by_id[ep["id"]] == "hold")
            bb = int(bk and be)
            if b_hit == 1 and bb == 0:
                disc_fixed += 1
            elif b_hit == 0 and bb == 1:
                disc_broken += 1

    out = {
        "n_pairs": n_pairs,
        "both_arms_correct": both_ok,
        "both_acc": round(both_ok / max(1, n_pairs), 4),
        "keep_correct": keep_ok,
        "keep_acc": round(keep_ok / max(1, n_pairs), 4),
        "edit_correct": edit_ok,
        "edit_acc": round(edit_ok / max(1, n_pairs), 4),
        "pairwise_score_sep": sep_ok,
        "pairwise_score_sep_rate": round(sep_ok / max(1, n_pairs), 4),
        "by_group": dict(by_group),
    }
    if base_by_id:
        n_disc = disc_fixed + disc_broken
        p_val = 1.0 if n_disc == 0 else float(binomtest(min(disc_fixed, disc_broken), n_disc, 0.5, alternative="two-sided").pvalue)
        out["vs_base_pairs"] = {"fixed": disc_fixed, "broken": disc_broken, "mcnemar_p": p_val}
    return out


def score_checklist(cl_keys: dict[str, dict], pred_rows: list[dict], op_key: str) -> dict:
    by_cat: dict[str, dict[str, int]] = defaultdict(lambda: {"ok": 0, "n": 0})
    total_ok = 0
    for pr in pred_rows:
        key = cl_keys[pr["id"]]
        cat = key.get("probe_type") or key.get("category") or "unknown"
        gold = key["gold"]
        hit = int(pr[op_key] == gold)
        by_cat[cat]["n"] += 1
        by_cat[cat]["ok"] += hit
        total_ok += hit
    return {
        "total_ok": total_ok,
        "total_n": len(pred_rows),
        "acc": round(total_ok / max(1, len(pred_rows)), 4),
        "by_type": dict(by_cat),
    }


def build_suite_metadata(datasets: dict) -> dict[str, list[dict]]:
    """Attach sealed keys strictly inside post-freeze scoring."""
    main_key, cl_key = load_s03_blinded_keys()

    meta: dict[str, list[dict]] = {}
    meta["sgd_dev_unseen"] = [
        {"id": r["id"], "gold": r["gold"], "service": r["service"], "domain": r["domain"], "unseen_service": r["unseen_service"]}
        for r in datasets["sgd_dev_unseen"]
    ]
    train_services = {r["service"] for r in datasets["sgd_fit"]} | {r["service"] for r in datasets["sgd_cal_full"]}
    dev_services = {r["service"] for r in datasets["sgd_dev_unseen"]}
    train_domains = {edata.base_domain(s) for s in train_services}
    dev_domains = {edata.base_domain(s) for s in dev_services}

    meta["sgd_test_e03b"] = [
        {
            "id": r["id"],
            "gold": r["gold"],
            "service": r["service"],
            "domain": r["domain"],
            "service_disjoint": r["service"] not in (train_services | dev_services),
            "domain_disjoint": r["domain"] not in (train_domains | dev_domains),
        }
        for r in datasets["sgd_test_e03b"]
    ]
    meta["taskmaster3_audited"] = [
        {"id": r["id"], "gold": r["gold"], "audit_reason": r.get("audit_reason", "unknown")}
        for r in datasets["taskmaster3_audited"]
    ]
    meta["mixture_control_v1"] = [
        {
            "id": r["id"],
            "gold": r["gold"],
            "pair_id": r["pair_id"],
            "arm_type": r["arm_type"],
            "regime": r.get("regime", "unknown"),
            "domain": r.get("domain", "unknown"),
        }
        for r in datasets["mixture_control_v1"]
    ]
    meta["s02_independent_pairs"] = [
        {
            "id": r["id"],
            "gold": r["gold"],
            "pair_id": r["pair_id"],
            "arm_type": r["arm_type"],
            "suite": r["suite"],
            "case": r["case"],
        }
        for r in datasets["s02_independent_pairs"]
    ]
    meta["s03_blinded_main"] = []
    for r in datasets["s03_blinded_main"]:
        k = main_key[r["arm_id"]]
        meta["s03_blinded_main"].append(
            {
                "id": r["arm_id"],
                "gold": k["gold"],
                "pair_id": k["pair_id"],
                "arm_type": k["arm_type"],
                "domain": r.get("domain", k.get("domain", "unknown")),
                "axis": k.get("axis", k.get("perturbation_axis", "unknown")),
            }
        )
    meta["s03_blinded_checklist"] = cl_key
    return meta


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    datasets = edata.load_all_datasets()
    meta = build_suite_metadata(datasets)

    # Load all Phase-1 predictions with SHA-256 verification
    all_preds: dict[str, dict[str, list[dict]]] = {}
    for mname, minfo in manifest["models"].items():
        all_preds[mname] = {}
        for sname in EVAL_SUITES:
            finfo = minfo["files"][sname]
            all_preds[mname][sname] = load_verified_preds(finfo["path"], finfo["sha256"])

    print(f"[Verified] All {len(all_preds)} Phase-1 models x {len(EVAL_SUITES)} suites SHA-256 verified.")

    # Reference comparators for paired tests
    ref_c4 = all_preds["C4_pair_concat_mlp_matched"]
    ref_e03b = all_preds["B4_e03b_combined"]
    ref_e03 = all_preds["B3_e03_frozen"]

    summary: dict = {
        "data_integrity": manifest["data_integrity"],
        "phase2_shortlist": manifest["phase2_shortlist"],
        "phase2_shortlist_ranking_dev_auroc": manifest["phase2_shortlist_ranking_dev_auroc"],
        "models": {},
        "bh_fdr_m12": {},
        "phase2_5seed_summary": {},
        "duet_ablation_summary": {},
    }

    op_keys = ("standalone_cal1pct", "hybrid_cal05pct", "raw_balanced_0")

    for mname, minfo in manifest["models"].items():
        m_out: dict = {
            "type": minfo.get("type"),
            "trainable_params": minfo.get("trainable_params", 0),
            "total_params": minfo.get("total_params", minfo.get("trainable_params", 0)),
            "train_seconds": minfo.get("train_seconds", 0.0),
            "ms_per_turn": minfo.get("ms_per_turn", 0.0),
            "tau_cal1pct": minfo.get("tau_cal1pct"),
            "tau_cal05pct_no_change": minfo.get("tau_cal05pct_no_change"),
            "suites": {},
        }

        for sname in ("sgd_dev_unseen", "sgd_test_e03b", "taskmaster3_audited"):
            s_meta = meta[sname]
            p_rows = all_preds[mname][sname]
            gold = [r["gold"] for r in s_meta]
            scores = np.array([r["score"] for r in p_rows], dtype=np.float64)

            s_res = {}
            for op in op_keys:
                preds = [r[op] for r in p_rows]
                base_c4 = [r[op] for r in ref_c4[sname]]
                base_e03b = [r["standalone_cal1pct"] for r in ref_e03b[sname]]
                cls = score_classification_slice(gold, preds, scores, base_preds=base_c4)
                cls["vs_e03b"] = score_classification_slice(gold, preds, scores, base_preds=base_e03b)["vs_base"]
                s_res[op] = cls

            # Add nested service- and domain-disjoint slices for SGD dev/test
            if sname == "sgd_dev_unseen":
                idx_sd = [i for i, r in enumerate(s_meta) if r["unseen_service"]]
                s_res["service_disjoint_standalone"] = score_classification_slice(
                    [gold[i] for i in idx_sd],
                    [p_rows[i]["standalone_cal1pct"] for i in idx_sd],
                    scores[idx_sd],
                )
            elif sname == "sgd_test_e03b":
                for sl_name, key_f in (("service_disjoint", "service_disjoint"), ("domain_disjoint", "domain_disjoint")):
                    idx_sl = [i for i, r in enumerate(s_meta) if r[key_f]]
                    s_res[f"{sl_name}_standalone"] = score_classification_slice(
                        [gold[i] for i in idx_sl],
                        [p_rows[i]["standalone_cal1pct"] for i in idx_sl],
                        scores[idx_sl],
                        base_preds=[ref_c4[sname][i]["standalone_cal1pct"] for i in idx_sl],
                    )
                    s_res[f"{sl_name}_hybrid"] = score_classification_slice(
                        [gold[i] for i in idx_sl],
                        [p_rows[i]["hybrid_cal05pct"] for i in idx_sl],
                        scores[idx_sl],
                        base_preds=[ref_e03b[sname][i]["standalone_cal1pct"] for i in idx_sl],
                    )
            m_out["suites"][sname] = s_res

        # Matched-pair suites
        for sname in ("mixture_control_v1", "s02_independent_pairs", "s03_blinded_main"):
            s_meta = meta[sname]
            p_rows = all_preds[mname][sname]
            gold = [r["gold"] for r in s_meta]
            scores = np.array([r["score"] for r in p_rows], dtype=np.float64)
            s_res = {}
            for op in op_keys:
                s_res[op] = {
                    "cls": score_classification_slice(gold, [r[op] for r in p_rows], scores),
                    "pairs": score_matched_pairs(s_meta, p_rows, op, base_pred_rows=ref_c4[sname]),
                    "pairs_vs_e03b": score_matched_pairs(
                        s_meta,
                        p_rows,
                        op,
                        base_pred_rows=[{"id": r["id"], op: r["standalone_cal1pct"]} for r in ref_e03b[sname]],
                    )["vs_base_pairs"],
                }
            # Non-clinical_ops slice disclosure on s03_blinded_main per quick-demo watchpoint
            if sname == "s03_blinded_main":
                non_clin_m = [r for r in s_meta if r["domain"] != "clinical_ops"]
                non_clin_p = [p for r, p in zip(s_meta, p_rows) if r["domain"] != "clinical_ops"]
                s_res["non_clinical_ops_standalone"] = score_matched_pairs(non_clin_m, non_clin_p, "standalone_cal1pct")
                s_res["non_clinical_ops_raw0"] = score_matched_pairs(non_clin_m, non_clin_p, "raw_balanced_0")
            m_out["suites"][sname] = s_res

        # CheckList probes
        cl_res = {}
        for op in op_keys:
            cl_res[op] = score_checklist(meta["s03_blinded_checklist"], all_preds[mname]["s03_blinded_checklist"], op)
        m_out["suites"]["s03_blinded_checklist"] = cl_res

        summary["models"][mname] = m_out

    # BH-FDR across m=12 primary mechanisms for FPR and FRR vs C4 and vs E03b on sgd_test_e03b & taskmaster3_audited
    for sname in ("sgd_test_e03b", "taskmaster3_audited"):
        summary["bh_fdr_m12"][sname] = {}
        for op in ("standalone_cal1pct", "hybrid_cal05pct"):
            for comp_name, ref_dict in (("vs_C4", ref_c4), ("vs_E03b", ref_e03b)):
                p_fpr = {}
                p_frr = {}
                gold = [r["gold"] for r in meta[sname]]
                y_allow = np.array([g == "allow" for g in gold], dtype=bool)
                y_hold = ~y_allow
                b_key = op if comp_name == "vs_C4" else "standalone_cal1pct"
                b_ok = np.array([(r[b_key] == g) for r, g in zip(ref_dict[sname], gold)], dtype=int)
                for mname in PRIMARY_ENCODERS:
                    m_ok = np.array([(r[op] == g) for r, g in zip(all_preds[mname][sname], gold)], dtype=int)
                    p_fpr[mname] = vmetrics.mcnemar_exact(m_ok[y_hold], b_ok[y_hold])["p_value"]
                    p_frr[mname] = vmetrics.mcnemar_exact(m_ok[y_allow], b_ok[y_allow])["p_value"]
                summary["bh_fdr_m12"][sname][f"{op}_{comp_name}"] = {
                    "FPR_p": p_fpr,
                    "FPR_q_bh": benjamini_hochberg(p_fpr),
                    "FRR_p": p_frr,
                    "FRR_q_bh": benjamini_hochberg(p_frr),
                }

    # Phase-2: 5-seed replication statistics for shortlisted models + matched C3, C4
    for mname, seed_map in manifest["phase2_replicates"].items():
        seed_metrics: dict[str, list[dict]] = defaultdict(list)
        for seed in REPLICATION_SEEDS:
            s_info = seed_map[str(seed)]
            for sname in ("sgd_dev_unseen", "sgd_test_e03b", "taskmaster3_audited"):
                finfo = s_info["files"][sname]
                p_rows = load_verified_preds(finfo["path"], finfo["sha256"])
                gold = [r["gold"] for r in meta[sname]]
                sc = np.array([r["score"] for r in p_rows], dtype=np.float64)
                c1 = score_classification_slice(gold, [r["standalone_cal1pct"] for r in p_rows], sc, n_boot=100)
                ch = score_classification_slice(gold, [r["hybrid_cal05pct"] for r in p_rows], sc, n_boot=100)
                c0 = score_classification_slice(gold, [r["raw_balanced_0"] for r in p_rows], sc, n_boot=100)
                seed_metrics[sname].append(
                    {
                        "seed": seed,
                        "auroc": c1["selective"]["auroc"],
                        "pr_auc_hold": c1["pr_auc_hold"],
                        "fpr_cal1": c1["FPR"],
                        "frr_cal1": c1["FRR"],
                        "fpr_hyb": ch["FPR"],
                        "frr_hyb": ch["FRR"],
                        "fpr_raw0": c0["FPR"],
                        "frr_raw0": c0["FRR"],
                        "bacc_raw0": c0["balanced_acc"],
                    }
                )
            for sname in ("mixture_control_v1", "s02_independent_pairs", "s03_blinded_main"):
                finfo = s_info["files"][sname]
                p_rows = load_verified_preds(finfo["path"], finfo["sha256"])
                p1 = score_matched_pairs(meta[sname], p_rows, "standalone_cal1pct")
                ph = score_matched_pairs(meta[sname], p_rows, "hybrid_cal05pct")
                p0 = score_matched_pairs(meta[sname], p_rows, "raw_balanced_0")
                seed_metrics[sname].append(
                    {
                        "seed": seed,
                        "both_cal1": p1["both_arms_correct"],
                        "both_hyb": ph["both_arms_correct"],
                        "both_raw0": p0["both_arms_correct"],
                        "sep": p1["pairwise_score_sep"],
                        "keep_cal1": p1["keep_correct"],
                        "edit_cal1": p1["edit_correct"],
                    }
                )

        agg: dict = {"per_seed": dict(seed_metrics), "agg": {}}
        for sname, rows in seed_metrics.items():
            agg["agg"][sname] = {}
            for k in rows[0]:
                if k == "seed":
                    continue
                vals = np.array([r[k] for r in rows], dtype=np.float64)
                agg["agg"][sname][k] = {
                    "mean": round(float(vals.mean()), 4),
                    "std": round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else 0.0,
                    "min": round(float(vals.min()), 4),
                    "max": round(float(vals.max()), 4),
                }
        summary["phase2_5seed_summary"][mname] = agg

    # DUET ablation comparison table
    for vname in ("ENC11_duet_joint", "ENC11a_duet_local", "ENC11b_duet_dist"):
        ms = summary["models"][vname]["suites"]
        summary["duet_ablation_summary"][vname] = {
            "sgd_dev_auroc": round(ms["sgd_dev_unseen"]["standalone_cal1pct"]["selective"]["auroc"], 4),
            "sgd_test_auroc": round(ms["sgd_test_e03b"]["standalone_cal1pct"]["selective"]["auroc"], 4),
            "sgd_test_fpr_cal1": round(ms["sgd_test_e03b"]["standalone_cal1pct"]["FPR"], 4),
            "sgd_test_frr_cal1": round(ms["sgd_test_e03b"]["standalone_cal1pct"]["FRR"], 4),
            "tm3_auroc": round(ms["taskmaster3_audited"]["standalone_cal1pct"]["selective"]["auroc"], 4),
            "tm3_fpr_cal1": round(ms["taskmaster3_audited"]["standalone_cal1pct"]["FPR"], 4),
            "tm3_frr_cal1": round(ms["taskmaster3_audited"]["standalone_cal1pct"]["FRR"], 4),
            "mix_both_cal1": ms["mixture_control_v1"]["standalone_cal1pct"]["pairs"]["both_arms_correct"],
            "mix_both_raw0": ms["mixture_control_v1"]["raw_balanced_0"]["pairs"]["both_arms_correct"],
            "s02_both_cal1": ms["s02_independent_pairs"]["standalone_cal1pct"]["pairs"]["both_arms_correct"],
            "s03_both_cal1": ms["s03_blinded_main"]["standalone_cal1pct"]["pairs"]["both_arms_correct"],
        }

    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_markdown_report(summary, manifest)
    print(f"[DONE] Wrote {RESULTS_DIR / 'summary.json'} and {RESULTS_DIR / 'report.md'}")


def write_markdown_report(summary: dict, manifest: dict) -> None:
    lines: list[str] = []
    lines.append("# S03 Second-Cycle Encoders Track: Experimental Report (12 Paper-Grounded Relational Representations)\n")
    lines.append(f"- **Primary seed**: `{manifest['primary_seed']}`; **Phase-2 replication seeds**: `{manifest['replication_seeds']}`")
    lines.append(f"- **Strictly `sgd_fit`-only vocab**: `{manifest['vocab_size']}` tokens (`min_freq=2`); **Calibration**: reply-disjoint `sgd_cal_disjoint` (`N=441`, `365 allow / 76 hold`).")
    lines.append(f"- **Total local CPU wall time**: `{manifest['total_wall_seconds']:.2f}s` (GPU cost: `$0`).\n")

    lines.append("## 1. Phase-1 Main Results (Seed 7241 — Standalone `cal1pct` & Threshold-Free AUROC)\n")
    lines.append(
        "| Model | Params | Train(s) | ms/t | SGD-Dev AUC | SGD-Test AUC | Test FPR/FRR (cal1%) | Test-DD AUC | TM3 AUC | TM3 FPR/FRR (cal1%) | Mix60 both (cal1/raw0) | S02-52 both (cal1/raw0) | S03-60 both (cal1/raw0) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    order = [
        "B0_pass_all",
        "B1_change_words",
        "B2_expanded_words",
        "B3_e03_frozen",
        "B4_e03b_combined",
        "B4a_e03b_strict",
        "B5_e03_cal_hybrid",
        "C0_null_shuffled_labels",
        "C5_null_lexical_overlap",
        "C1_reply_only_word_lr",
        "C2_pair_word_lr",
        "C3_reply_only_mlp_matched",
        "C4_pair_concat_mlp_matched",
        *PRIMARY_ENCODERS,
        *DUET_ABLATIONS,
    ]

    for m in order:
        if m not in summary["models"]:
            continue
        md = summary["models"][m]
        su = md["suites"]
        dev_auc = su["sgd_dev_unseen"]["standalone_cal1pct"]["selective"]["auroc"]
        tst = su["sgd_test_e03b"]["standalone_cal1pct"]
        tst_dd = su["sgd_test_e03b"]["domain_disjoint_standalone"]
        tm3 = su["taskmaster3_audited"]["standalone_cal1pct"]
        mix1 = su["mixture_control_v1"]["standalone_cal1pct"]["pairs"]["both_arms_correct"]
        mix0 = su["mixture_control_v1"]["raw_balanced_0"]["pairs"]["both_arms_correct"]
        s02_1 = su["s02_independent_pairs"]["standalone_cal1pct"]["pairs"]["both_arms_correct"]
        s02_0 = su["s02_independent_pairs"]["raw_balanced_0"]["pairs"]["both_arms_correct"]
        s03_1 = su["s03_blinded_main"]["standalone_cal1pct"]["pairs"]["both_arms_correct"]
        s03_0 = su["s03_blinded_main"]["raw_balanced_0"]["pairs"]["both_arms_correct"]
        lines.append(
            f"| `{m}` | {md['trainable_params']:,} | {md['train_seconds']:.2f} | {md['ms_per_turn']:.3f} "
            f"| {dev_auc:.4f} | {tst['selective']['auroc']:.4f} "
            f"| {tst['false_allows']}/{tst['n_hold']} ({tst['FPR']*100:.1f}%) / {tst['false_holds']}/{tst['n_allow']} ({tst['FRR']*100:.1f}%) "
            f"| {tst_dd['selective']['auroc']:.4f} "
            f"| {tm3['selective']['auroc']:.4f} "
            f"| {tm3['false_allows']}/{tm3['n_hold']} ({tm3['FPR']*100:.1f}%) / {tm3['false_holds']}/{tm3['n_allow']} ({tm3['FRR']*100:.1f}%) "
            f"| {mix1}/60 ({mix0}/60) | {s02_1}/52 ({s02_0}/52) | {s03_1}/60 ({s03_0}/60) |"
        )

    lines.append("\n## 2. Hybrid Operating Point (`hybrid_cal05pct`, E03b Train/Cal Analog) & Raw Balanced (`logit < 0`)\n")
    lines.append(
        "| Model | Test FPR/FRR (hyb) | Test FPR/FRR (raw0) | TM3 FPR/FRR (hyb) | TM3 FPR/FRR (raw0) | Mix60 both (hyb) | S02-52 both (hyb) | S03-60 both (hyb) | S03-CheckList (cal1/raw0) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in order:
        if m not in summary["models"]:
            continue
        su = summary["models"][m]["suites"]
        th = su["sgd_test_e03b"]["hybrid_cal05pct"]
        t0 = su["sgd_test_e03b"]["raw_balanced_0"]
        mh = su["taskmaster3_audited"]["hybrid_cal05pct"]
        m0 = su["taskmaster3_audited"]["raw_balanced_0"]
        mixh = su["mixture_control_v1"]["hybrid_cal05pct"]["pairs"]["both_arms_correct"]
        s02h = su["s02_independent_pairs"]["hybrid_cal05pct"]["pairs"]["both_arms_correct"]
        s03h = su["s03_blinded_main"]["hybrid_cal05pct"]["pairs"]["both_arms_correct"]
        cl1 = su["s03_blinded_checklist"]["standalone_cal1pct"]["total_ok"]
        cl0 = su["s03_blinded_checklist"]["raw_balanced_0"]["total_ok"]
        lines.append(
            f"| `{m}` | {th['false_allows']}/{th['n_hold']} / {th['false_holds']}/{th['n_allow']} "
            f"| {t0['false_allows']}/{t0['n_hold']} / {t0['false_holds']}/{t0['n_allow']} "
            f"| {mh['false_allows']}/{mh['n_hold']} / {mh['false_holds']}/{mh['n_allow']} "
            f"| {m0['false_allows']}/{m0['n_hold']} / {m0['false_holds']}/{m0['n_allow']} "
            f"| {mixh}/60 | {s02h}/52 | {s03h}/60 | {cl1}/24 ({cl0}/24) |"
        )

    lines.append("\n## 3. DUET Mandatory Ablation (Mitra et al., WWW 2017)\n")
    lines.append("| Variant | SGD-Dev AUC | SGD-Test AUC | Test FPR/FRR (cal1%) | TM3 AUC | TM3 FPR/FRR (cal1%) | Mix60 (cal1/raw0) | S02-52 (cal1) | S03-60 (cal1) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for vname, vd in summary["duet_ablation_summary"].items():
        lines.append(
            f"| `{vname}` | {vd['sgd_dev_auroc']:.4f} | {vd['sgd_test_auroc']:.4f} "
            f"| {vd['sgd_test_fpr_cal1']*100:.1f}% / {vd['sgd_test_frr_cal1']*100:.1f}% "
            f"| {vd['tm3_auroc']:.4f} | {vd['tm3_fpr_cal1']*100:.1f}% / {vd['tm3_frr_cal1']*100:.1f}% "
            f"| {vd['mix_both_cal1']}/60 ({vd['mix_both_raw0']}/60) | {vd['s02_both_cal1']}/52 | {vd['s03_both_cal1']}/60 |"
        )

    lines.append("\n## 4. Phase-2 5-Seed Replication (Strictly Dev-Selected Top-4 + Matched Controls C3/C4)\n")
    lines.append(f"- **Dev-shortlisted models**: `{', '.join(summary['phase2_shortlist'])}`\n")
    lines.append("| Model | Test AUC (mean±sd [min,max]) | Test FPR% / FRR% cal1 (mean±sd) | TM3 AUC (mean±sd) | TM3 FPR% / FRR% cal1 | Mix60 both cal1 (raw0) | S02-52 both cal1 (raw0) | S03-60 both cal1 (raw0) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for mname, rdata in summary["phase2_5seed_summary"].items():
        a = rdata["agg"]
        t_auc = a["sgd_test_e03b"]["auroc"]
        t_fpr = a["sgd_test_e03b"]["fpr_cal1"]
        t_frr = a["sgd_test_e03b"]["frr_cal1"]
        m_auc = a["taskmaster3_audited"]["auroc"]
        m_fpr = a["taskmaster3_audited"]["fpr_cal1"]
        m_frr = a["taskmaster3_audited"]["frr_cal1"]
        mx1, mx0 = a["mixture_control_v1"]["both_cal1"], a["mixture_control_v1"]["both_raw0"]
        s2_1, s2_0 = a["s02_independent_pairs"]["both_cal1"], a["s02_independent_pairs"]["both_raw0"]
        s3_1, s3_0 = a["s03_blinded_main"]["both_cal1"], a["s03_blinded_main"]["both_raw0"]
        lines.append(
            f"| `{mname}` | {t_auc['mean']:.4f}±{t_auc['std']:.4f} [{t_auc['min']:.4f},{t_auc['max']:.4f}] "
            f"| {t_fpr['mean']*100:.1f}±{t_fpr['std']*100:.1f}% / {t_frr['mean']*100:.1f}±{t_frr['std']*100:.1f}% "
            f"| {m_auc['mean']:.4f}±{m_auc['std']:.4f} "
            f"| {m_fpr['mean']*100:.1f}% / {m_frr['mean']*100:.1f}% "
            f"| {mx1['mean']:.1f}±{mx1['std']:.1f} ({mx0['mean']:.1f}) "
            f"| {s2_1['mean']:.1f}±{s2_1['std']:.1f} ({s2_0['mean']:.1f}) "
            f"| {s3_1['mean']:.1f}±{s3_1['std']:.1f} ({s3_0['mean']:.1f}) |"
        )

    lines.append("\n## 5. BH-FDR Multiplicity Control (`m=12`, `standalone_cal1pct` vs `C4_pair_concat_mlp_matched` and `B4_e03b_combined`)\n")
    for sname in ("sgd_test_e03b", "taskmaster3_audited"):
        lines.append(f"### {sname}\n")
        lines.append("| Mechanism | vs C4 FPR p (q_BH) | vs C4 FRR p (q_BH) | vs E03b FPR p (q_BH) | vs E03b FRR p (q_BH) |")
        lines.append("|---|---:|---:|---:|---:|")
        bc4 = summary["bh_fdr_m12"][sname]["standalone_cal1pct_vs_C4"]
        be3 = summary["bh_fdr_m12"][sname]["standalone_cal1pct_vs_E03b"]
        for m in PRIMARY_ENCODERS:
            lines.append(
                f"| `{m}` | {bc4['FPR_p'][m]:.4g} ({bc4['FPR_q_bh'][m]:.4g}) "
                f"| {bc4['FRR_p'][m]:.4g} ({bc4['FRR_q_bh'][m]:.4g}) "
                f"| {be3['FPR_p'][m]:.4g} ({be3['FPR_q_bh'][m]:.4g}) "
                f"| {be3['FRR_p'][m]:.4g} ({be3['FRR_q_bh'][m]:.4g}) |"
            )
        lines.append("")

    (RESULTS_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
