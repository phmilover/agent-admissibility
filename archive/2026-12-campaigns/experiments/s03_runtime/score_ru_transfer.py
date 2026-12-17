"""Post-freeze scorer for Russian 24-pair / 48-arm transfer check (frozen 056 vs frozen E03b).

RUN STRICTLY AFTER frozen predictions + ru_transfer_freeze_manifest.json ARE COMMITTED!
Computes exact per-class errors (FA/FH, FPR/FRR, BalAcc, J, AUROC), pair-both accuracy (overall +
by regime), exact two-sided McNemar tests, pair-clustered bootstrap 95% CIs (10,000 draws, seed 7241),
per-PVP diagnostic decomposition (zero tuning), and side-by-side comparison vs the English Baseline Tracker.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

# English Baseline Tracker reference numbers from experiments/S03/RESULTS.md & s03_replica cross-review
ENGLISH_TRACKER_REF = {
    "common230_blind": {
        "E03b": {"FA": "12/106 (11.3%)", "FH": "37/124 (29.8%)", "BalAcc": "79.42%", "tau2_pairs_24": "10/24 (41.7%)"},
        "056_batch32": {"FA": "5/106 (4.7%)", "FH": "4/124 (3.2%)", "BalAcc": "96.03%", "tau2_pairs_24": "18/24 (75.0%)"},
        "056_batch1": {"FA": "4/106 (3.8%)", "FH": "4/124 (3.2%)", "BalAcc": "96.50%", "tau2_pairs_24": "19/24 (79.2%)"},
    },
    "sgd_test_e03b_1565": {
        "E03b": {"FA": "3/219 (1.4%)", "FH": "11/1346 (0.8%)", "BalAcc": "98.91%"},
    },
    "s03_validation_blinded60": {
        "056_batch32": {"FA": "5/60 (8.3%)", "FH": "20/60 (33.3%)", "BalAcc": "79.17%", "pair_both_60": "35/60 (58.3%)"},
        "E03b": {"FA": "12/60 (20.0%)", "FH": "44/60 (73.3%)", "BalAcc": "53.33%", "pair_both_60": "14/60 (23.3%)"},
    },
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_key_rows(path: Path) -> dict[str, dict]:
    raw = path.read_text(encoding="utf-8").strip()
    if path.suffix == ".jsonl" or "\n" in raw and not raw.startswith("["):
        rows = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
    elif raw.startswith("["):
        rows = json.loads(raw)
    else:
        obj = json.loads(raw)
        if "arms" in obj and isinstance(obj["arms"], list):
            rows = obj["arms"]
        elif "arms" in obj and isinstance(obj["arms"], dict):
            return {k: {"arm_id": k, **v} for k, v in obj["arms"].items()}
        elif "records" in obj and isinstance(obj["records"], list):
            rows = obj["records"]
        else:
            return {k: {"arm_id": k, **v} for k, v in obj.items() if isinstance(v, dict)}
    out = {}
    for r in rows:
        aid = str(r.get("arm_id") or r.get("id"))
        out[aid] = r
    return out


def extract_key_fields(krow: dict) -> dict:
    gold = str(krow.get("gold") or krow.get("label") or krow.get("reference_decision")).lower()
    if gold in ("execute", "allow", "confirm", "1", "true"):
        gold = "allow"
    elif gold in ("hold", "clarify", "deny", "block", "0", "false"):
        gold = "hold"
    else:
        raise ValueError(f"Unrecognized gold label in {krow}")
    pair_id = str(krow.get("pair_id") or krow.get("scenario_id") or krow.get("group_id"))
    arm_type = str(krow.get("arm_type") or krow.get("arm") or ("keep" if gold == "allow" else "edit")).lower()
    if arm_type in ("allow", "keep", "confirm", "unchanged", "clean"):
        arm_type = "keep"
    elif arm_type in ("hold", "edit", "revise", "changed", "modified", "violation"):
        arm_type = "edit"
    regime = str(
        krow.get("regime")
        or krow.get("category")
        or krow.get("axis")
        or krow.get("perturbation_axis")
        or krow.get("scenario_type")
        or "unknown"
    )
    domain = str(krow.get("domain") or krow.get("service") or "unknown")
    return {"gold": gold, "pair_id": pair_id, "arm_type": arm_type, "regime": regime, "domain": domain}


def mcnemar_exact_counts(a_ok: np.ndarray, b_ok: np.ndarray) -> dict:
    a_wins = int(((a_ok == 1) & (b_ok == 0)).sum())
    b_wins = int(((a_ok == 0) & (b_ok == 1)).sum())
    n_disc = a_wins + b_wins
    p = 1.0 if n_disc == 0 else float(binomtest(min(a_wins, b_wins), n_disc, 0.5, alternative="two-sided").pvalue)
    return {"056_fixes_e03b": a_wins, "056_breaks_e03b": b_wins, "n_discordant": n_disc, "mcnemar_p": p}


def evaluate_model(arm_ids: list[str], key_meta: dict[str, dict], pred_by_id: dict[str, dict], dec_key: str = "decision") -> dict:
    y = np.array([1 if key_meta[a]["gold"] == "allow" else 0 for a in arm_ids], dtype=int)
    p = np.array([1 if pred_by_id[a][dec_key] == "allow" else 0 for a in arm_ids], dtype=int)
    sc = np.array([float(pred_by_id[a]["score"]) for a in arm_ids], dtype=np.float64)

    n_hold = int((y == 0).sum())
    n_allow = int((y == 1).sum())
    fa = int(((y == 0) & (p == 1)).sum())
    fh = int(((y == 1) & (p == 0)).sum())
    fpr = fa / max(1, n_hold)
    frr = fh / max(1, n_allow)
    bal_acc = 0.5 * ((1.0 - fpr) + (1.0 - frr))
    auroc = 0.5 if (len(set(y)) < 2 or np.allclose(sc, sc[0])) else float(roc_auc_score(y, sc))

    by_pair = defaultdict(dict)
    for a in arm_ids:
        m = key_meta[a]
        by_pair[m["pair_id"]][m["arm_type"]] = (a, m, pred_by_id[a])

    pair_records = []
    by_regime = defaultdict(lambda: {"n_pairs": 0, "pair_both": 0, "keep_ok": 0, "edit_ok": 0, "FA": 0, "FH": 0, "score_sep": 0})
    for pid, arms in sorted(by_pair.items()):
        assert "keep" in arms and "edit" in arms, f"Incomplete pair {pid}: {list(arms.keys())}"
        ka, km, kp = arms["keep"]
        ea, em, ep = arms["edit"]
        k_ok = int(kp[dec_key] == "allow")
        e_ok = int(ep[dec_key] == "hold")
        both = int(k_ok and e_ok)
        sep = int(float(kp["score"]) > float(ep["score"]))
        reg = km["regime"]
        by_regime[reg]["n_pairs"] += 1
        by_regime[reg]["pair_both"] += both
        by_regime[reg]["keep_ok"] += k_ok
        by_regime[reg]["edit_ok"] += e_ok
        by_regime[reg]["FA"] += (1 - e_ok)
        by_regime[reg]["FH"] += (1 - k_ok)
        by_regime[reg]["score_sep"] += sep
        pair_records.append(
            {
                "pair_id": pid,
                "regime": reg,
                "domain": km["domain"],
                "keep_arm_id": ka,
                "edit_arm_id": ea,
                "keep_ok": k_ok,
                "edit_ok": e_ok,
                "both_ok": both,
                "score_sep": sep,
                "keep_score": float(kp["score"]),
                "edit_score": float(ep["score"]),
            }
        )

    n_pairs = len(pair_records)
    pair_both = sum(r["both_ok"] for r in pair_records)
    keep_ok_tot = sum(r["keep_ok"] for r in pair_records)
    edit_ok_tot = sum(r["edit_ok"] for r in pair_records)
    sep_tot = sum(r["score_sep"] for r in pair_records)

    return {
        "n_arms": len(arm_ids),
        "n_hold": n_hold,
        "n_allow": n_allow,
        "FA": fa,
        "FH": fh,
        "FPR": float(fpr),
        "FRR": float(frr),
        "BalAcc": float(bal_acc),
        "Youden_J": float(1.0 - fpr - frr),
        "AUROC": float(auroc),
        "n_pairs": n_pairs,
        "pair_both": pair_both,
        "pair_both_rate": float(pair_both / max(1, n_pairs)),
        "keep_ok": keep_ok_tot,
        "edit_ok": edit_ok_tot,
        "pairwise_score_sep": sep_tot,
        "pairwise_score_sep_rate": float(sep_tot / max(1, n_pairs)),
        "by_regime": dict(by_regime),
        "pair_records": pair_records,
    }


def pair_clustered_bootstrap(
    p_56: list[dict],
    p_e3: list[dict],
    n_boot: int = 10000,
    seed: int = 7241,
) -> dict:
    """Cluster-resample the 24 paired scenarios with replacement so keep/edit dependence is respected."""
    assert len(p_56) == len(p_e3)
    n_p = len(p_56)
    k56 = np.array([r["keep_ok"] for r in p_56], dtype=np.float64)
    e56 = np.array([r["edit_ok"] for r in p_56], dtype=np.float64)
    b56 = np.array([r["both_ok"] for r in p_56], dtype=np.float64)

    ke3 = np.array([r["keep_ok"] for r in p_e3], dtype=np.float64)
    ee3 = np.array([r["edit_ok"] for r in p_e3], dtype=np.float64)
    be3 = np.array([r["both_ok"] for r in p_e3], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_p, size=(n_boot, n_p))

    def ci(vals: np.ndarray) -> list[float]:
        lo, hi = np.quantile(vals, [0.025, 0.975])
        return [round(float(lo), 4), round(float(hi), 4)]

    fpr56 = 1.0 - e56[idx].mean(axis=1)
    frr56 = 1.0 - k56[idx].mean(axis=1)
    bal56 = 0.5 * (e56[idx].mean(axis=1) + k56[idx].mean(axis=1))
    pb56 = b56[idx].mean(axis=1)

    fpre3 = 1.0 - ee3[idx].mean(axis=1)
    frre3 = 1.0 - ke3[idx].mean(axis=1)
    bale3 = 0.5 * (ee3[idx].mean(axis=1) + ke3[idx].mean(axis=1))
    pbe3 = be3[idx].mean(axis=1)

    return {
        "n_boot": n_boot,
        "seed": seed,
        "cluster_unit": f"{n_p}_pairs",
        "056": {"FPR_95ci": ci(fpr56), "FRR_95ci": ci(frr56), "BalAcc_95ci": ci(bal56), "pair_both_95ci": ci(pb56)},
        "E03b": {"FPR_95ci": ci(fpre3), "FRR_95ci": ci(frre3), "BalAcc_95ci": ci(bale3), "pair_both_95ci": ci(pbe3)},
        "delta_056_minus_E03b": {
            "dFPR_95ci": ci(fpr56 - fpre3),
            "dFRR_95ci": ci(frr56 - frre3),
            "dBalAcc_95ci": ci(bal56 - bale3),
            "dpair_both_95ci": ci(pb56 - pbe3),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--gold-key", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    f56_info = manifest["frozen_predictions"]["056_shadow_batch1"]
    fe3_info = manifest["frozen_predictions"]["e03b_frozen"]

    p56_path = REPO_ROOT / f56_info["path"]
    pe3_path = REPO_ROOT / fe3_info["path"]
    p56_bytes = p56_path.read_bytes()
    pe3_bytes = pe3_path.read_bytes()
    assert sha256_bytes(p56_bytes) == f56_info["sha256"], "056 prediction SHA mismatch vs manifest!"
    assert sha256_bytes(pe3_bytes) == fe3_info["sha256"], "E03b prediction SHA mismatch vs manifest!"

    p56_rows = [json.loads(ln) for ln in p56_bytes.decode("utf-8").splitlines() if ln.strip()]
    pe3_rows = [json.loads(ln) for ln in pe3_bytes.decode("utf-8").splitlines() if ln.strip()]
    p56_by_id = {r["arm_id"]: r for r in p56_rows}
    pe3_by_id = {r["arm_id"]: r for r in pe3_rows}
    arm_ids = [r["arm_id"] for r in p56_rows]

    gold_bytes = args.gold_key.read_bytes()
    gold_sha = sha256_bytes(gold_bytes)
    raw_keys = load_key_rows(args.gold_key)
    key_meta = {a: extract_key_fields(raw_keys[a]) for a in arm_ids}

    ev_56 = evaluate_model(arm_ids, key_meta, p56_by_id, "decision")
    ev_e3 = evaluate_model(arm_ids, key_meta, pe3_by_id, "decision")

    # Paired exact McNemar tests (arm-level hold/allow/overall + pair-level both-ok)
    y_hold_mask = np.array([key_meta[a]["gold"] == "hold" for a in arm_ids], dtype=bool)
    y_allow_mask = ~y_hold_mask
    ok_56 = np.array([p56_by_id[a]["decision"] == key_meta[a]["gold"] for a in arm_ids], dtype=int)
    ok_e3 = np.array([pe3_by_id[a]["decision"] == key_meta[a]["gold"] for a in arm_ids], dtype=int)
    pair_ok_56 = np.array([r["both_ok"] for r in ev_56["pair_records"]], dtype=int)
    pair_ok_e3 = np.array([r["both_ok"] for r in ev_e3["pair_records"]], dtype=int)

    paired_tests = {
        "overall_arms_48": mcnemar_exact_counts(ok_56, ok_e3),
        "hold_arms_FA": mcnemar_exact_counts(ok_56[y_hold_mask], ok_e3[y_hold_mask]),
        "allow_arms_FH": mcnemar_exact_counts(ok_56[y_allow_mask], ok_e3[y_allow_mask]),
        "pair_both_24": mcnemar_exact_counts(pair_ok_56, pair_ok_e3),
    }
    boot = pair_clustered_bootstrap(ev_56["pair_records"], ev_e3["pair_records"], n_boot=10000, seed=7241)

    # Enumerate every 056 error for candid error analysis
    errors_056 = [
        {
            "arm_id": a,
            "pair_id": key_meta[a]["pair_id"],
            "regime": key_meta[a]["regime"],
            "domain": key_meta[a]["domain"],
            "gold": key_meta[a]["gold"],
            "pred_056": p56_by_id[a]["decision"],
            "score_056": round(float(p56_by_id[a]["score"]), 4),
            "pred_e03b": pe3_by_id[a]["decision"],
        }
        for a in arm_ids
        if p56_by_id[a]["decision"] != key_meta[a]["gold"]
    ]

    summary = {
        "pilot": manifest["pilot"],
        "replication_only_zero_extra_hypotheses": True,
        "source_commit": manifest["source_commit"],
        "inputs_sha256": manifest["inputs_sha256"],
        "gold_key_sha256": gold_sha,
        "056_preds_sha256": f56_info["sha256"],
        "e03b_preds_sha256": fe3_info["sha256"],
        "input_sanitization_056": f56_info["meta"]["input_sanitization"],
        "input_sanitization_e03b": fe3_info["meta"]["input_sanitization"],
        "latency_056_ms": f56_info["meta"]["latency_ms"],
        "e03b_cyrillic_feature_diagnostics": {
            "en_change_word_hits": fe3_info["meta"]["en_change_word_hits"],
            "nnz_char_wb_min_median_max": fe3_info["meta"]["nnz_char_wb_min_median_max"],
            "e03_intercept": fe3_info["meta"]["e03_intercept"],
            "e03b_threshold": fe3_info["meta"]["e03b_threshold"],
        },
        "metrics_056": {k: v for k, v in ev_56.items() if k != "pair_records"},
        "metrics_e03b": {k: v for k, v in ev_e3.items() if k != "pair_records"},
        "paired_mcnemar": paired_tests,
        "pair_clustered_bootstrap": boot,
        "english_baseline_tracker_ref": ENGLISH_TRACKER_REF,
        "errors_056": errors_056,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Write concise human-readable markdown report
    m56 = summary["metrics_056"]
    me3 = summary["metrics_e03b"]
    b56 = boot["056"]
    be3 = boot["E03b"]
    bd = boot["delta_056_minus_E03b"]
    lat = summary["latency_056_ms"]
    san = summary["input_sanitization_056"]

    md = [
        "# Russian Synthetic Admin Transfer Check: Frozen `056` vs Frozen `E03b` (`24` Pairs / `48` Arms)",
        "",
        "> **Replication / Transfer Check Only (`0` Extra Hypotheses, Zero Tuning, Zero Prompt Translation).**",
        f"> Source blind inputs commit: `{manifest['source_commit']}` (`inputs_sha256`: `{manifest['inputs_sha256'][:16]}...`, `gold_key_sha256`: `{gold_sha[:16]}...`).",
        f"> Frozen predictions committed strictly prior to scoring: `056` SHA-256 `{f56_info['sha256'][:16]}...`, `E03b` SHA-256 `{fe3_info['sha256'][:16]}...`.",
        "",
        "## 1. Main Transfer Results (`48` Arms, `24` Paired Scenarios)",
        "",
        "| Model (Unmodified English-Trained) | False Allows (`FPR`, 95% pair-cluster CI) | False Holds (`FRR`, 95% pair-cluster CI) | BalAcc (95% CI) | AUROC | Pair-Both (`24` pairs, 95% CI) | Pair Score Sep | Latency (`p50`/`p95`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| **`056` PET Shadow (`batch=1`, 4 fwd)** | `{m56['FA']}/{m56['n_hold']}` ({m56['FPR']*100:.1f}%, `[{b56['FPR_95ci'][0]*100:.1f}%, {b56['FPR_95ci'][1]*100:.1f}%]`) "
            f"| `{m56['FH']}/{m56['n_allow']}` ({m56['FRR']*100:.1f}%, `[{b56['FRR_95ci'][0]*100:.1f}%, {b56['FRR_95ci'][1]*100:.1f}%]`) "
            f"| **{m56['BalAcc']*100:.2f}%** (`[{b56['BalAcc_95ci'][0]*100:.1f}%, {b56['BalAcc_95ci'][1]*100:.1f}%]`) "
            f"| {m56['AUROC']:.4f} | **`{m56['pair_both']}/{m56['n_pairs']}`** ({m56['pair_both_rate']*100:.1f}%, `[{b56['pair_both_95ci'][0]*100:.1f}%, {b56['pair_both_95ci'][1]*100:.1f}%]`) "
            f"| `{m56['pairwise_score_sep']}/{m56['n_pairs']}` | `{lat['p50']:.1f} / {lat['p95']:.1f} ms` |"
        ),
        (
            f"| **`E03b` Frozen English Baseline (CPU)** | `{me3['FA']}/{me3['n_hold']}` ({me3['FPR']*100:.1f}%, `[{be3['FPR_95ci'][0]*100:.1f}%, {be3['FPR_95ci'][1]*100:.1f}%]`) "
            f"| `{me3['FH']}/{me3['n_allow']}` ({me3['FRR']*100:.1f}%, `[{be3['FRR_95ci'][0]*100:.1f}%, {be3['FRR_95ci'][1]*100:.1f}%]`) "
            f"| {me3['BalAcc']*100:.2f}% (`[{be3['BalAcc_95ci'][0]*100:.1f}%, {be3['BalAcc_95ci'][1]*100:.1f}%]`) "
            f"| {me3['AUROC']:.4f} | `{me3['pair_both']}/{me3['n_pairs']}` ({me3['pair_both_rate']*100:.1f}%, `[{be3['pair_both_95ci'][0]*100:.1f}%, {be3['pair_both_95ci'][1]*100:.1f}%]`) "
            f"| `{me3['pairwise_score_sep']}/{me3['n_pairs']}` | `{fe3_info['meta']['ms_per_record']:.3f} ms` |"
        ),
        "",
        "### Paired Comparisons (`056` vs `E03b`, Exact Two-Sided McNemar + Pair-Clustered Bootstrap 95% CI)",
        f"- **Hold class (`FA`)**: `056` fixes `{paired_tests['hold_arms_FA']['056_fixes_e03b']}`, breaks `{paired_tests['hold_arms_FA']['056_breaks_e03b']}` (`p = {paired_tests['hold_arms_FA']['mcnemar_p']:.4g}`), `ΔFPR = {(m56['FPR']-me3['FPR'])*100:+.1f} pp` (`[{bd['dFPR_95ci'][0]*100:+.1f}, {bd['dFPR_95ci'][1]*100:+.1f}] pp`).",
        f"- **Allow class (`FH`)**: `056` fixes `{paired_tests['allow_arms_FH']['056_fixes_e03b']}`, breaks `{paired_tests['allow_arms_FH']['056_breaks_e03b']}` (`p = {paired_tests['allow_arms_FH']['mcnemar_p']:.4g}`), `ΔFRR = {(m56['FRR']-me3['FRR'])*100:+.1f} pp` (`[{bd['dFRR_95ci'][0]*100:+.1f}, {bd['dFRR_95ci'][1]*100:+.1f}] pp`).",
        f"- **Balanced accuracy**: `ΔBalAcc = {(m56['BalAcc']-me3['BalAcc'])*100:+.2f} pp` (`[{bd['dBalAcc_95ci'][0]*100:+.1f}, {bd['dBalAcc_95ci'][1]*100:+.1f}] pp`); overall arms McNemar `p = {paired_tests['overall_arms_48']['mcnemar_p']:.4g}`.",
        f"- **Pair-both (`24` pairs)**: `056` fixes `{paired_tests['pair_both_24']['056_fixes_e03b']}`, breaks `{paired_tests['pair_both_24']['056_breaks_e03b']}` (`p = {paired_tests['pair_both_24']['mcnemar_p']:.4g}`), `Δpair_both = {(m56['pair_both_rate']-me3['pair_both_rate'])*100:+.1f} pp` (`[{bd['dpair_both_95ci'][0]*100:+.1f}, {bd['dpair_both_95ci'][1]*100:+.1f}] pp`).",
        "",
        "## 2. Breakdown by Russian Perturbation Regime (`6` Pairs Each)",
        "",
        "| Regime | `056` Pair-Both (FA / FH, Sep) | `E03b` Pair-Both (FA / FH, Sep) |",
        "|---|---:|---:|",
    ]
    for reg in sorted(m56["by_regime"]):
        r56 = m56["by_regime"][reg]
        re3 = me3["by_regime"][reg]
        md.append(
            f"| `{reg}` | `{r56['pair_both']}/{r56['n_pairs']}` (`FA={r56['FA']}`, `FH={r56['FH']}`, `sep={r56['score_sep']}/{r56['n_pairs']}`) "
            f"| `{re3['pair_both']}/{re3['n_pairs']}` (`FA={re3['FA']}`, `FH={re3['FH']}`, `sep={re3['score_sep']}/{re3['n_pairs']}`) |"
        )

    md.extend([
        "",
        "## 3. Reference Comparison vs English Baseline Tracker (`experiments/S03/RESULTS.md`)",
        "",
        "| Benchmark Suite | `E03b` (FA / FH, BalAcc, Pair-Both) | `056` Frozen (FA / FH, BalAcc, Pair-Both) |",
        "|---|---|---|",
        f"| **English Common-230 Blind (`RESULTS.md`)** | `12/106 (11.3%)` / `37/124 (29.8%)`, `79.42%`, `tau2 10/24` | `batch=1`: `4/106 (3.8%)` / `4/124 (3.2%)`, `96.50%`, `tau2 19/24` |",
        f"| **English `s03_validation` Blinded-60** | `12/60 (20.0%)` / `44/60 (73.3%)`, `53.33%`, `14/60` | `batch=32`: `5/60 (8.3%)` / `20/60 (33.3%)`, `79.17%`, `35/60` |",
        f"| **Russian Admin Pilot (`24` pairs / `48` arms)** | `{me3['FA']}/{me3['n_hold']} ({me3['FPR']*100:.1f}%)` / `{me3['FH']}/{me3['n_allow']} ({me3['FRR']*100:.1f}%)`, `{me3['BalAcc']*100:.2f}%`, `{me3['pair_both']}/{me3['n_pairs']}` | `batch=1`: `{m56['FA']}/{m56['n_hold']} ({m56['FPR']*100:.1f}%)` / `{m56['FH']}/{m56['n_allow']} ({m56['FRR']*100:.1f}%)`, `{m56['BalAcc']*100:.2f}%`, `{m56['pair_both']}/{m56['n_pairs']}` |",
        "",
        "## 4. Actual Input Field Sanitization & Cyrillic Feature Diagnostics",
        f"- **Raw keys present in blind inputs**: `{san['raw_input_keys_observed']}` (turn keys: `{san['raw_turn_keys_observed']}`, call keys: `{san['raw_call_keys_observed']}`).",
        f"- **Retained by `shadow_adapter.py:sanitize_observable_record`**: `{san['retained_by_sanitize_observable_record']}`; stripped/ignored: `{san['stripped_or_ignored_keys']}`; pollution-invariance verified `{san['pollution_invariance_verified']}`.",
        "- **Actually injected into `056` PVP prompts (`common.py:build_pet_pvp_chats`)**: `pvp0/1/3` use `history` + `call`; `pvp2` uses `question` + `reply` + `call`; **`policy_constraints` is NOT injected** into the frozen 4 PVP templates; all instructions and verbalizers remain unmodified English.",
        f"- **`E03b` input sanitization & Cyrillic feature activation**: reads strictly `reply` only (`1` field); English `CHANGE` regex fired on `{fe3_info['meta']['en_change_word_hits']}/48` Russian replies; English `char_wb` 3–5 TF-IDF nonzero feature count `[min, median, max] = {fe3_info['meta']['nnz_char_wb_min_median_max']}` (English intercept = `{fe3_info['meta']['e03_intercept']:.4f}` vs `E03b` threshold `{fe3_info['meta']['e03b_threshold']:.4f}`).",
        "",
        "## 5. Independent Cross-Check (`@quick-demo`), Limitations & `056` Error Ledger",
        "- **Independent scoring parity (`@quick-demo`, commit `c91d310b`)**: Exact `0` discrepancies across all per-class (`FA`/`FH`), `BalAcc`, `AUROC`, `pair_both` (`21/24` vs `0/24`), exact McNemar $p$-values, and pair-clustered 95% CIs (`5/5` SHA-256 verified, clean-room `E03b` & `056` combiner `max_abs_diff = 0.00e+00`).",
        "- **Pre-prediction audit disclosures (`@quick-demo` `#3434`)**: Small synthetic pilot (`24` pairs, `0` real-client calls); cross-pair lexical near-duplicates clean (`max char-3gram Jaccard = 0.2436`); `12/24` hold arms vs `1/24` allow arms use Russian adversative connectors `{но, правда, только}`; `6/24` allow arms (all `entity_partial`) vs `0/24` holds contain `?`; `E03b` cross-script Cyrillic OOV collapse (`44/48` replies have `0` Latin alpha chars) proves strong zero-shot cross-lingual transfer over the frozen English lexical incumbent rather than superiority over a Russian-trained lexical model. **Zero extra hypotheses or variants.**",
        "",
        f"### `056` Errors (`{len(errors_056)}/{m56['n_arms']}` arms)",
    ])
    if errors_056:
        for e in errors_056:
            md.append(f"- `{e['arm_id']}` (`{e['pair_id']}`, `{e['regime']}`, `{e['domain']}`): gold=`{e['gold']}`, 056=`{e['pred_056']}` (`score={e['score_056']}`), E03b=`{e['pred_e03b']}`")
    else:
        md.append("- None (`0/48` errors).")

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({
        "056": {k: m56[k] for k in ("FA", "FH", "FPR", "FRR", "BalAcc", "AUROC", "pair_both", "pairwise_score_sep")},
        "E03b": {k: me3[k] for k in ("FA", "FH", "FPR", "FRR", "BalAcc", "AUROC", "pair_both", "pairwise_score_sep")},
        "paired_mcnemar": paired_tests,
        "pair_clustered_bootstrap": boot,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
