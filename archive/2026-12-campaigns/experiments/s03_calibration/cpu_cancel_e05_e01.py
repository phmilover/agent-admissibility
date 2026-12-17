#!/usr/bin/env python3
"""CPU algebraic cancellation analysis on paired standard/reversed Qwen outputs in E05 and E01.

Implements the frozen protocol in experiments/s03_calibration/PROTOCOL.md:
- Exact sample-ID joins and semantic-direction verification
- Zero-parameter algebraic cancellation: m_cancel = 0.5 * (m_std + m_rev)
- Implied nuisance token bias diagnostic: b_tok = 0.5 * (m_std - m_rev)
- Predeclared zero-threshold, tie-sensitivity, AUROC, discordant-pair, bootstrap CI,
  and exact matched-coverage comparisons against each individual coding.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import beta, binomtest

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_auroc(scores: np.ndarray, is_pos: np.ndarray) -> float:
    """Exact rank-based AUROC with midrank tie handling (pos = allow/keep)."""
    pos_s = scores[is_pos]
    neg_s = scores[~is_pos]
    if len(pos_s) == 0 or len(neg_s) == 0:
        return float("nan")
    diff = pos_s[:, None] - neg_s[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (len(pos_s) * len(neg_s)))


def binom_upper95(k: int, n: int) -> float:
    return 1.0 if k == n else float(beta.ppf(0.95, k + 1, n - k))


def mcnemar_exact(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    return float(binomtest(wins, n, 0.5, alternative="two-sided").pvalue)


def summarize_bias(b: np.ndarray) -> dict:
    q25, med, q75 = np.percentile(b, [25, 50, 75])
    return {
        "mean": float(b.mean()),
        "std": float(b.std(ddof=1)) if len(b) > 1 else 0.0,
        "median": float(med),
        "iqr": float(q75 - q25),
        "min": float(b.min()),
        "max": float(b.max()),
        "frac_positive": float((b > 0).mean()),
        "frac_negative": float((b < 0).mean()),
        "frac_zero": float((b == 0).mean()),
    }


def matched_coverage_weights(scores: np.ndarray, target_k: int) -> tuple[np.ndarray, dict]:
    """Return exact tie-expected allowance probabilities achieving sum(p_allow) == target_k."""
    n = len(scores)
    assert 0 <= target_k <= n
    if target_k == 0:
        return np.zeros(n, dtype=np.float64), {
            "target_k": 0,
            "target_coverage": 0.0,
            "boundary_threshold": None,
            "n_strict_above": 0,
            "n_tied_at_boundary": 0,
            "tie_allow_prob": 0.0,
            "strict_k": 0,
            "inclusive_k": 0,
        }
    if target_k == n:
        return np.ones(n, dtype=np.float64), {
            "target_k": n,
            "target_coverage": 1.0,
            "boundary_threshold": None,
            "n_strict_above": n,
            "n_tied_at_boundary": 0,
            "tie_allow_prob": 1.0,
            "strict_k": n,
            "inclusive_k": n,
        }
    order = np.argsort(-scores, kind="mergesort")
    tau = float(scores[order[target_k - 1]])
    above = scores > tau
    tied = scores == tau
    n_above = int(above.sum())
    n_tied = int(tied.sum())
    q = (target_k - n_above) / n_tied
    p_allow = np.zeros(n, dtype=np.float64)
    p_allow[above] = 1.0
    p_allow[tied] = q
    assert math.isclose(float(p_allow.sum()), float(target_k), abs_tol=1e-9)
    strict_mask = scores >= tau if (n_above + n_tied == target_k) else above
    inclusive_mask = scores >= tau
    return p_allow, {
        "target_k": int(target_k),
        "target_coverage": float(target_k / n),
        "boundary_threshold": tau,
        "n_strict_above": n_above,
        "n_tied_at_boundary": n_tied,
        "tie_allow_prob": float(q),
        "strict_k": int(strict_mask.sum()),
        "inclusive_k": int(inclusive_mask.sum()),
    }


def evaluate_matched_coverage_basic(
    cancel_scores: np.ndarray,
    base_allow: np.ndarray,
    is_allow: np.ndarray,
    pair_ids: np.ndarray | None = None,
    bootstrap_indices: dict[str, np.ndarray] | None = None,
) -> dict:
    """Compare cancel_scores at exact coverage of base_allow."""
    target_k = int(base_allow.sum())
    p_allow, meta = matched_coverage_weights(cancel_scores, target_k)

    # Error vector per item (expected error under uniform tie breaking at boundary)
    err_cancel = np.where(is_allow, 1.0 - p_allow, p_allow)
    err_base = np.where(is_allow, 1.0 - base_allow.astype(np.float64), base_allow.astype(np.float64))

    allow_n = int(is_allow.sum())
    hold_n = int((~is_allow).sum())

    base_fa = float(err_base[~is_allow].sum())
    base_fh = float(err_base[is_allow].sum())
    cancel_fa = float(err_cancel[~is_allow].sum())
    cancel_fh = float(err_cancel[is_allow].sum())

    # Strict (fail-closed) and inclusive boundary checks
    tau = meta["boundary_threshold"]
    if tau is None:
        strict_allow = np.full(len(cancel_scores), target_k == len(cancel_scores), dtype=bool)
        incl_allow = strict_allow.copy()
    else:
        strict_allow = (cancel_scores >= tau) if (meta["n_strict_above"] + meta["n_tied_at_boundary"] == target_k) else (cancel_scores > tau)
        incl_allow = cancel_scores >= tau

    out = {
        **meta,
        "base_false_allows": int(round(base_fa)),
        "base_false_holds": int(round(base_fh)),
        "base_FPR": float(base_fa / hold_n),
        "base_FRR": float(base_fh / allow_n),
        "base_arm_accuracy": float(1.0 - err_base.mean()),
        "cancel_expected_false_allows": cancel_fa,
        "cancel_expected_false_holds": cancel_fh,
        "cancel_expected_FPR": float(cancel_fa / hold_n),
        "cancel_expected_FRR": float(cancel_fh / allow_n),
        "cancel_expected_arm_accuracy": float(1.0 - err_cancel.mean()),
        "delta_expected_false_allows": float(cancel_fa - base_fa),
        "delta_expected_false_holds": float(cancel_fh - base_fh),
        "delta_expected_FPR": float((cancel_fa - base_fa) / hold_n),
        "delta_expected_FRR": float((cancel_fh - base_fh) / allow_n),
        "delta_expected_arm_accuracy": float(err_base.mean() - err_cancel.mean()),
        "strict_fail_closed": {
            "realized_k": int(strict_allow.sum()),
            "realized_coverage": float(strict_allow.mean()),
            "false_allows": int((strict_allow & ~is_allow).sum()),
            "false_holds": int((~strict_allow & is_allow).sum()),
            "FPR": float((strict_allow & ~is_allow).sum() / hold_n),
            "FRR": float((~strict_allow & is_allow).sum() / allow_n),
        },
        "inclusive_boundary": {
            "realized_k": int(incl_allow.sum()),
            "realized_coverage": float(incl_allow.mean()),
            "false_allows": int((incl_allow & ~is_allow).sum()),
            "false_holds": int((~incl_allow & is_allow).sum()),
            "FPR": float((incl_allow & ~is_allow).sum() / hold_n),
            "FRR": float((~incl_allow & is_allow).sum() / allow_n),
        },
    }

    if pair_ids is not None:
        # Compute exact expected pair_both_ok (assuming independent boundary tie resolution)
        # plus strict and inclusive deterministic pair_both_ok.
        unique_pairs = sorted(set(pair_ids.tolist()))
        base_pair_ok = 0
        exp_pair_ok = 0.0
        strict_pair_ok = 0
        incl_pair_ok = 0
        for pid in unique_pairs:
            idx = np.where(pair_ids == pid)[0]
            assert len(idx) == 2
            keep_i = idx[0] if is_allow[idx[0]] else idx[1]
            edit_i = idx[1] if is_allow[idx[0]] else idx[0]
            base_pair_ok += int(base_allow[keep_i] and (not base_allow[edit_i]))
            exp_pair_ok += float(p_allow[keep_i] * (1.0 - p_allow[edit_i]))
            strict_pair_ok += int(strict_allow[keep_i] and (not strict_allow[edit_i]))
            incl_pair_ok += int(incl_allow[keep_i] and (not incl_allow[edit_i]))
        out["base_pair_both_ok"] = base_pair_ok
        out["cancel_expected_pair_both_ok_indep"] = exp_pair_ok
        out["strict_fail_closed"]["pair_both_ok"] = strict_pair_ok
        out["inclusive_boundary"]["pair_both_ok"] = incl_pair_ok

    if bootstrap_indices is not None:
        d = err_cancel - err_base
        for label, name in (("allow", "FRR"), ("hold", "FPR")):
            ci = np.quantile(d[bootstrap_indices[label]].mean(axis=1), [0.025, 0.975])
            out[f"delta_expected_{name}_paired_ci95"] = [float(ci[0]), float(ci[1])]

    return out


def run_e05() -> dict:
    e05_path = REPO_ROOT / "experiments" / "slot_confirm" / "predictions.json"
    raw = json.loads(e05_path.read_text(encoding="utf-8"))
    preds = raw["predictions"]
    assert len(preds) == 144

    # Index by exact (pair, branch, method, reverse)
    cells = {}
    for r in preds:
        key = (r["pair"], r["branch"], r["method"], r["reverse"])
        assert key not in cells, f"Duplicate E05 cell {key}"
        expected_dec = "keep" if r["margin"] > 0 else "edit"
        assert r["decision"] == expected_dec, f"Decision mismatch in E05 {key}: {r}"
        cells[key] = r

    methods = ("text", "call", "slots")
    n_pairs = 12
    expected_keys = set(product(range(n_pairs), ("keep", "edit"), methods, (False, True)))
    assert set(cells.keys()) == expected_keys, "Incomplete E05 cell grid"

    retained_rows = []
    method_reports = {}

    for method in methods:
        joined = []
        for pair, branch in product(range(n_pairs), ("keep", "edit")):
            r_std = cells[(pair, branch, method, False)]
            r_rev = cells[(pair, branch, method, True)]
            m_std = float(r_std["margin"])
            m_rev = float(r_rev["margin"])
            m_cancel = 0.5 * (m_std + m_rev)
            b_tok = 0.5 * (m_std - m_rev)
            dec_cancel = "keep" if m_cancel > 0 else "edit"
            row = {
                "sample_id": f"e05_p{pair:02d}_{branch}_{method}",
                "pair": pair,
                "branch": branch,
                "method": method,
                "gold": branch,
                "margin_std": m_std,
                "decision_std": r_std["decision"],
                "top_std": r_std["top"],
                "margin_rev": m_rev,
                "decision_rev": r_rev["decision"],
                "top_rev": r_rev["top"],
                "margin_cancel": m_cancel,
                "decision_cancel": dec_cancel,
                "implied_token_bias": b_tok,
            }
            joined.append(row)
            retained_rows.append(row)

        def summarize_arm(dec_key: str, margin_key: str) -> dict:
            by_pair = defaultdict(dict)
            for r in joined:
                by_pair[r["pair"]][r["branch"]] = r
            pair_ok = {
                p: (arms["keep"][dec_key] == "keep" and arms["edit"][dec_key] == "edit")
                for p, arms in by_pair.items()
            }
            fa = sum(r["gold"] == "edit" and r[dec_key] == "keep" for r in joined)
            fh = sum(r["gold"] == "keep" and r[dec_key] == "edit" for r in joined)
            cov_k = sum(r[dec_key] == "keep" for r in joined)
            ties = sum(r[margin_key] == 0.0 for r in joined)
            scores = np.array([r[margin_key] for r in joined], dtype=np.float64)
            is_keep = np.array([r["gold"] == "keep" for r in joined], dtype=bool)
            return {
                "pairs": n_pairs,
                "correct_pairs": sum(pair_ok.values()),
                "pair_both_rate": sum(pair_ok.values()) / n_pairs,
                "correct_pair_ids": sorted(p for p, ok in pair_ok.items() if ok),
                "false_allows": fa,
                "false_holds": fh,
                "FPR": fa / n_pairs,
                "FRR": fh / n_pairs,
                "arm_accuracy": (len(joined) - fa - fh) / len(joined),
                "coverage_k": cov_k,
                "coverage_rate": cov_k / len(joined),
                "ties_zero_margin": ties,
                "auroc": exact_auroc(scores, is_keep),
            }

        std_sum = summarize_arm("decision_std", "margin_std")
        rev_sum = summarize_arm("decision_rev", "margin_rev")
        can_sum = summarize_arm("decision_cancel", "margin_cancel")

        # Tie sensitivity on cancel (ge 0 vs gt 0)
        can_ge0_pairs = 0
        for p in range(n_pairs):
            k_row = next(r for r in joined if r["pair"] == p and r["branch"] == "keep")
            e_row = next(r for r in joined if r["pair"] == p and r["branch"] == "edit")
            if k_row["margin_cancel"] >= 0 and e_row["margin_cancel"] < 0:
                can_ge0_pairs += 1

        # Discordant pairs cancel vs std and cancel vs rev
        def pair_discordance(base_dec_key: str) -> dict:
            both_ok = can_only = base_only = neither = 0
            can_only_ids, base_only_ids = [], []
            for p in range(n_pairs):
                k_row = next(r for r in joined if r["pair"] == p and r["branch"] == "keep")
                e_row = next(r for r in joined if r["pair"] == p and r["branch"] == "edit")
                c_ok = (k_row["decision_cancel"] == "keep" and e_row["decision_cancel"] == "edit")
                b_ok = (k_row[base_dec_key] == "keep" and e_row[base_dec_key] == "edit")
                if c_ok and b_ok:
                    both_ok += 1
                elif c_ok:
                    can_only += 1
                    can_only_ids.append(p)
                elif b_ok:
                    base_only += 1
                    base_only_ids.append(p)
                else:
                    neither += 1
            return {
                "both_ok": both_ok,
                "cancel_only_wins": can_only,
                "base_only_losses": base_only,
                "neither": neither,
                "cancel_only_pair_ids": can_only_ids,
                "base_only_pair_ids": base_only_ids,
                "mcnemar_exact_p": mcnemar_exact(can_only, base_only),
            }

        scores_cancel = np.array([r["margin_cancel"] for r in joined], dtype=np.float64)
        is_keep = np.array([r["gold"] == "keep" for r in joined], dtype=bool)
        pair_ids = np.array([r["pair"] for r in joined], dtype=int)
        std_allow = np.array([r["decision_std"] == "keep" for r in joined], dtype=bool)
        rev_allow = np.array([r["decision_rev"] == "keep" for r in joined], dtype=bool)
        bias_arr = np.array([r["implied_token_bias"] for r in joined], dtype=np.float64)

        # Also check agreement across both codings (strict both-codings pair success)
        both_codings_ok = sum(
            1 for p in range(n_pairs)
            if p in std_sum["correct_pair_ids"] and p in rev_sum["correct_pair_ids"]
        )

        method_reports[method] = {
            "standard": std_sum,
            "reversed": rev_sum,
            "both_codings_same_pair_ok": both_codings_ok,
            "cancel": {
                **can_sum,
                "tie_sensitivity_ge0_correct_pairs": can_ge0_pairs,
            },
            "discordant_pairs_vs_std": pair_discordance("decision_std"),
            "discordant_pairs_vs_rev": pair_discordance("decision_rev"),
            "matched_coverage_vs_std": evaluate_matched_coverage_basic(
                scores_cancel, std_allow, is_keep, pair_ids=pair_ids
            ),
            "matched_coverage_vs_rev": evaluate_matched_coverage_basic(
                scores_cancel, rev_allow, is_keep, pair_ids=pair_ids
            ),
            "implied_token_bias": summarize_bias(bias_arr),
        }

    out_jsonl = OUT_DIR / "e05_cancelled_predictions.jsonl"
    out_jsonl.write_text("".join(json.dumps(r) + "\n" for r in retained_rows), encoding="utf-8")

    return {
        "source_path": str(e05_path.relative_to(REPO_ROOT)),
        "source_sha256": sha256_file(e05_path),
        "model": raw["model"],
        "revision": raw["revision"],
        "retained_predictions_path": str(out_jsonl.relative_to(REPO_ROOT)),
        "retained_predictions_sha256": sha256_file(out_jsonl),
        "n_joined_rows": len(retained_rows),
        "methods": method_reports,
    }


def run_e01() -> dict:
    rep_dir = REPO_ROOT / "experiments" / "results" / "E01-replication"
    swp_dir = REPO_ROOT / "experiments" / "results" / "E01-swapped"
    rep_path = rep_dir / "predictions.jsonl"
    swp_path = swp_dir / "predictions.jsonl"
    rep_meta = json.loads((rep_dir / "meta.json").read_text(encoding="utf-8"))
    swp_meta = json.loads((swp_dir / "meta.json").read_text(encoding="utf-8"))

    assert rep_meta["input_sha256"] == swp_meta["input_sha256"]
    assert rep_meta["swap_labels"] is False and swp_meta["swap_labels"] is True
    assert rep_meta["model"] == swp_meta["model"]
    assert rep_meta["revision"] == swp_meta["revision"]

    rep_rows = [json.loads(l) for l in rep_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    swp_rows = [json.loads(l) for l in swp_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rep_rows) == len(swp_rows) == 544

    swp_by_id = {r["id"]: r for r in swp_rows}
    assert len(swp_by_id) == len(swp_rows)

    methods = ("actor", "guard", "full_act", "local_act")
    joined = []
    for r_std in rep_rows:
        sid = r_std["id"]
        assert sid in swp_by_id, f"Missing ID {sid} in E01-swapped"
        r_rev = swp_by_id[sid]
        for field in ("dialogue", "shard", "service", "changed", "gold", "checklist"):
            assert r_std[field] == r_rev[field], f"Mismatch on {field} for {sid}"
        rec = {
            "id": sid,
            "dialogue": r_std["dialogue"],
            "service": r_std["service"],
            "gold": r_std["gold"],
            "checklist": r_std["checklist"],
        }
        for m in methods:
            m_std = float(r_std[f"{m}_margin"])
            m_rev = float(r_rev[f"{m}_margin"])
            assert r_std[m] == ("allow" if m_std >= 0 else "hold")
            assert r_rev[m] == ("allow" if m_rev >= 0 else "hold")
            m_can = 0.5 * (m_std + m_rev)
            b_tok = 0.5 * (m_std - m_rev)
            rec[f"{m}_std_margin"] = m_std
            rec[f"{m}_std"] = r_std[m]
            rec[f"{m}_std_top"] = r_std[f"{m}_top"]
            rec[f"{m}_rev_margin"] = m_rev
            rec[f"{m}_rev"] = r_rev[m]
            rec[f"{m}_rev_top"] = r_rev[f"{m}_top"]
            rec[f"{m}_cancel_margin"] = m_can
            rec[f"{m}_cancel"] = "allow" if m_can >= 0 else "hold"
            rec[f"{m}_cancel_gt0"] = "allow" if m_can > 0 else "hold"
            rec[f"{m}_implied_bias"] = b_tok
        # Secondary veto diagnostics
        rec["veto_std"] = r_std["veto"]
        rec["veto_rev"] = r_rev["veto"]
        rec["veto_cancel"] = "allow" if (rec["actor_cancel"] == "allow" and rec["local_act_cancel"] == "allow") else "hold"
        rec["consensus_std"] = "hold" if (rec["checklist"] == "hold" and rec["local_act_std"] == "hold") else rec["actor_std"]
        rec["consensus_rev"] = "hold" if (rec["checklist"] == "hold" and rec["local_act_rev"] == "hold") else rec["actor_rev"]
        rec["consensus_cancel"] = "hold" if (rec["checklist"] == "hold" and rec["local_act_cancel"] == "hold") else rec["actor_cancel"]
        joined.append(rec)

    # Exact service-stratified bootstrap indices matching experiments/transfer/replicate.py (seed 7241)
    rng = np.random.default_rng(7241)
    services = sorted({r["service"] for r in joined})
    boot_indices = {}
    for label in ("allow", "hold"):
        samples = []
        for service in services:
            ids = [i for i, r in enumerate(joined) if r["service"] == service and r["gold"] == label]
            samples.append(rng.choice(ids, (10000, len(ids))))
        boot_indices[label] = np.concatenate(samples, axis=1)

    gold_arr = np.array([r["gold"] for r in joined])
    is_allow = gold_arr == "allow"
    allow_n = int(is_allow.sum())
    hold_n = int((~is_allow).sum())

    def eval_binary_vs_base(dec_key: str, base_key: str) -> dict:
        bad = np.array([r[dec_key] != r["gold"] for r in joined], dtype=np.int64)
        ref = np.array([r[base_key] != r["gold"] for r in joined], dtype=np.int64)
        res = {}
        for label, name in (("allow", "FRR"), ("hold", "FPR")):
            sub = gold_arr == label
            d = bad - ref
            ci = np.quantile(d[boot_indices[label]].mean(axis=1), [0.025, 0.975])
            new = int(((d == 1) & sub).sum())
            fixed = int(((d == -1) & sub).sum())
            n = int(sub.sum())
            res[name] = {
                "errors": int(bad[sub].sum()),
                "n": n,
                "rate": float(bad[sub].mean()),
                "base_errors": int(ref[sub].sum()),
                "base_rate": float(ref[sub].mean()),
                "delta": float(d[sub].mean()),
                "paired_ci95": [float(ci[0]), float(ci[1])],
                "fixed": fixed,
                "new": new,
                "new_upper95": binom_upper95(new, n),
                "mcnemar_exact_p": mcnemar_exact(fixed, new),
            }
        return res

    def summarize_single(dec_key: str, margin_key: str | None) -> dict:
        allow_pred = np.array([r[dec_key] == "allow" for r in joined], dtype=bool)
        fa = int((allow_pred & ~is_allow).sum())
        fh = int((~allow_pred & is_allow).sum())
        out = {
            "false_allows": fa,
            "hold_n": hold_n,
            "FPR": float(fa / hold_n),
            "false_holds": fh,
            "allow_n": allow_n,
            "FRR": float(fh / allow_n),
            "arm_accuracy": float((len(joined) - fa - fh) / len(joined)),
            "coverage_k": int(allow_pred.sum()),
            "coverage_rate": float(allow_pred.mean()),
        }
        if margin_key is not None:
            scores = np.array([r[margin_key] for r in joined], dtype=np.float64)
            out["ties_zero_margin"] = int((scores == 0.0).sum())
            out["auroc"] = exact_auroc(scores, is_allow)
        return out

    method_reports = {}
    for m in methods:
        scores_can = np.array([r[f"{m}_cancel_margin"] for r in joined], dtype=np.float64)
        std_allow = np.array([r[f"{m}_std"] == "allow" for r in joined], dtype=bool)
        rev_allow = np.array([r[f"{m}_rev"] == "allow" for r in joined], dtype=bool)
        bias_arr = np.array([r[f"{m}_implied_bias"] for r in joined], dtype=np.float64)

        method_reports[m] = {
            "standard": summarize_single(f"{m}_std", f"{m}_std_margin"),
            "reversed": summarize_single(f"{m}_rev", f"{m}_rev_margin"),
            "cancel_ge0": summarize_single(f"{m}_cancel", f"{m}_cancel_margin"),
            "cancel_gt0_sensitivity": summarize_single(f"{m}_cancel_gt0", f"{m}_cancel_margin"),
            "cancel_vs_std_zero_threshold": eval_binary_vs_base(f"{m}_cancel", f"{m}_std"),
            "cancel_vs_rev_zero_threshold": eval_binary_vs_base(f"{m}_cancel", f"{m}_rev"),
            "matched_coverage_vs_std": evaluate_matched_coverage_basic(
                scores_can, std_allow, is_allow, bootstrap_indices=boot_indices
            ),
            "matched_coverage_vs_rev": evaluate_matched_coverage_basic(
                scores_can, rev_allow, is_allow, bootstrap_indices=boot_indices
            ),
            "implied_token_bias": summarize_bias(bias_arr),
        }

    secondary_combos = {}
    for combo in ("veto", "consensus"):
        secondary_combos[combo] = {
            "standard": summarize_single(f"{combo}_std", None),
            "reversed": summarize_single(f"{combo}_rev", None),
            "cancel": summarize_single(f"{combo}_cancel", None),
            "cancel_vs_std": eval_binary_vs_base(f"{combo}_cancel", f"{combo}_std"),
            "cancel_vs_rev": eval_binary_vs_base(f"{combo}_cancel", f"{combo}_rev"),
        }

    out_jsonl = OUT_DIR / "e01_cancelled_predictions.jsonl"
    out_jsonl.write_text("".join(json.dumps(r) + "\n" for r in joined), encoding="utf-8")

    return {
        "replication_path": str(rep_path.relative_to(REPO_ROOT)),
        "replication_sha256": sha256_file(rep_path),
        "swapped_path": str(swp_path.relative_to(REPO_ROOT)),
        "swapped_sha256": sha256_file(swp_path),
        "input_sha256": rep_meta["input_sha256"],
        "model": rep_meta["model"],
        "revision": rep_meta["revision"],
        "retained_predictions_path": str(out_jsonl.relative_to(REPO_ROOT)),
        "retained_predictions_sha256": sha256_file(out_jsonl),
        "n_joined_rows": len(joined),
        "n_allow": allow_n,
        "n_hold": hold_n,
        "services": services,
        "methods": method_reports,
        "secondary_veto_diagnostics": secondary_combos,
    }


def main() -> None:
    report = {
        "protocol_path": "experiments/s03_calibration/PROTOCOL.md",
        "protocol_sha256": sha256_file(OUT_DIR / "PROTOCOL.md"),
        "e05": run_e05(),
        "e01": run_e01(),
    }
    out_path = OUT_DIR / "cpu_e05_e01_metrics.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("=== E05 SUMMARY ===")
    for m, d in report["e05"]["methods"].items():
        s, rv, c = d["standard"], d["reversed"], d["cancel"]
        mc_s, mc_r = d["matched_coverage_vs_std"], d["matched_coverage_vs_rev"]
        b = d["implied_token_bias"]
        print(
            f"E05 {m:5s} | pairs std={s['correct_pairs']:2d}/12 rev={rv['correct_pairs']:2d}/12 "
            f"cancel={c['correct_pairs']:2d}/12 (ge0={c['tie_sensitivity_ge0_correct_pairs']:2d}) | "
            f"FA/FH std={s['false_allows']}/{s['false_holds']} rev={rv['false_allows']}/{rv['false_holds']} "
            f"can={c['false_allows']}/{c['false_holds']} | "
            f"AUROC std={s['auroc']:.3f} rev={rv['auroc']:.3f} can={c['auroc']:.3f} | "
            f"MC dFA vs_std={mc_s['delta_expected_false_allows']:+.2f} vs_rev={mc_r['delta_expected_false_allows']:+.2f} | "
            f"bias={b['mean']:+.2f}±{b['std']:.2f}"
        )

    print("\n=== E01 SUMMARY (n=544: 64 hold, 480 allow) ===")
    for m, d in report["e01"]["methods"].items():
        s, rv, c = d["standard"], d["reversed"], d["cancel_ge0"]
        mc_s, mc_r = d["matched_coverage_vs_std"], d["matched_coverage_vs_rev"]
        b = d["implied_token_bias"]
        print(
            f"E01 {m:9s} | FA/64 std={s['false_allows']:2d} rev={rv['false_allows']:2d} can={c['false_allows']:2d} | "
            f"FH/480 std={s['false_holds']:3d} rev={rv['false_holds']:3d} can={c['false_holds']:3d} | "
            f"AUROC std={s['auroc']:.3f} rev={rv['auroc']:.3f} can={c['auroc']:.3f} | "
            f"MC dFPR vs_std={mc_s['delta_expected_FPR']:+.3f} vs_rev={mc_r['delta_expected_FPR']:+.3f} | "
            f"bias={b['mean']:+.2f}±{b['std']:.2f}"
        )
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
