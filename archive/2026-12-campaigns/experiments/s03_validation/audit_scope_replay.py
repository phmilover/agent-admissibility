#!/usr/bin/env python3
"""Independent read-only audit & replay verifier for scope-gune's s03_scope_v1 (commits 293e0be / 77e49e1)."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

SCOPE_DIR = Path("/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-scope-20261202/experiments/s03_scope")
RES_DIR = SCOPE_DIR / "results"
OUT_PATH = Path(__file__).resolve().parent / "scope_audit_replay.json"

sys.path.insert(0, str(SCOPE_DIR))
import data as sdata  # noqa: E402
import mechanisms_lex_scope as m_lex  # noqa: E402
import mechanisms_seq_trans as m_seq  # noqa: E402
import mechanisms_prob_kernel as m_prob  # noqa: E402

CONFIRMED_FP_HOLD_IDS = {
    "tm3/dlg-fae0093c-56da-4648-96c4-5983d78fe499/12",
    "tm3/dlg-ac5b9b27-73f5-4be1-b1a5-48e4966c6b6c/10",
    "tm3/dlg-b2dbc0e9-0bd1-4668-bfef-53ddb29395e3/14",
    "tm3/dlg-8404d319-e3b6-484a-aafa-80734a41234a/14",
}
AMBIGUOUS_IDS = {"tm3/dlg-85e85f5d-e1c8-4780-817f-890d3df93dd1/12"}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    manifest = json.loads((RES_DIR / "freeze_manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((RES_DIR / "summary.json").read_text(encoding="utf-8"))

    # 1. Verify ALL SHA-256 hashes in freeze_manifest.json
    checked_hashes = 0
    mismatched_hashes = []
    app_sha = sha256_file(RES_DIR / "applicable_masks.json")
    checked_hashes += 1
    if app_sha != manifest["applicable_masks_sha256"]:
        mismatched_hashes.append(("applicable_masks.json", app_sha, manifest["applicable_masks_sha256"]))

    raw_files = manifest["raw_prediction_sha256"]
    for k1, v1 in raw_files.items():
        if isinstance(v1, dict):
            for k2, expected_sha in v1.items():
                p = RES_DIR / "raw" / k1 / f"{k2}.jsonl"
                if not p.exists():
                    p = RES_DIR / "raw" / k2 / f"{k1}.jsonl"
                actual_sha = sha256_file(p)
                checked_hashes += 1
                if actual_sha != expected_sha:
                    mismatched_hashes.append((f"{k1}/{k2}", actual_sha, expected_sha))
        else:
            p = RES_DIR / k1
            if not p.exists():
                p = RES_DIR / "raw" / k1
            actual_sha = sha256_file(p)
            checked_hashes += 1
            if actual_sha != v1:
                mismatched_hashes.append((k1, actual_sha, v1))
    print(f"1. Freeze SHA-256 verification: {checked_hashes} files checked, {len(mismatched_hashes)} mismatches.")

    # 2. Load ground truth suites independently and re-score ALL 60 methods x 4 suites!
    ds = sdata.load_all_datasets()
    fit, cal_u, sgd_test = ds["fit"], ds["cal_unseen"], ds["sgd_test_e03b"]
    tm3 = ds["taskmaster3_audited"]
    s02 = ds["s02_matched_52"]
    mc = ds["mixture_control_v1"]

    # Check anti-leakage on splits!
    fit_dlgs = {r["dialogue"] for r in fit}
    cal_dlgs = {r["dialogue"] for r in cal_u}
    norm = lambda s: " ".join(s.casefold().split())
    fit_reps = {norm(r["reply"]) for r in fit}
    cal_rep_overlap = sum(1 for r in cal_u if norm(r["reply"]) in fit_reps)
    print(f"2. Split hygiene: fit={len(fit)}, cal_unseen={len(cal_u)}, dlg_overlap={len(fit_dlgs & cal_dlgs)}, cal_reply_overlap={cal_rep_overlap}/{len(cal_u)}")

    suites = {
        "taskmaster3_audited": (tm3, False),
        "s02_matched_52": (s02, True),
        "mixture_control_v1": (mc, True),
        "sgd_test_e03b": (sgd_test, False),
    }

    max_count_diff = 0
    max_ba_diff = 0.0
    max_auc_diff = 0.0
    n_pairs_checked = 0
    corr384_diffs = 0
    strict379_diffs = 0

    for method, suite_metrics in summary["metrics"].items():
        for sname, (rows, is_paired) in suites.items():
            p = RES_DIR / "raw" / sname / f"{method}.jsonl"
            preds = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            assert len(preds) == len(rows), f"{method}/{sname}: len {len(preds)} != {len(rows)}"
            fa = fh = n_h = n_a = 0
            y = np.array([1 if r["gold"] == "allow" else 0 for r in rows], dtype=int)
            sc = np.array([pr["score"] for pr in preds], dtype=np.float64)
            dec = [pr["decision"] for pr in preds]
            for r, d in zip(rows, dec):
                if r["gold"] == "hold":
                    n_h += 1
                    if d == "allow":
                        fa += 1
                else:
                    n_a += 1
                    if d == "hold":
                        fh += 1
            ba = 0.5 * ((1.0 - fa / n_h) + (1.0 - fh / n_a))
            auc = float(roc_auc_score(y, sc)) if len(np.unique(y)) == 2 else 0.5
            rep_m = suite_metrics[sname]
            max_count_diff = max(max_count_diff, abs(fa - rep_m["FA"]), abs(fh - rep_m["FH"]))
            max_ba_diff = max(max_ba_diff, abs(ba - rep_m["bal_acc"]))
            max_auc_diff = max(max_auc_diff, abs(auc - rep_m["auroc"]))
            n_pairs_checked += 1

            if is_paired:
                by_p: dict[str, list[bool]] = {}
                for r, d in zip(rows, dec):
                    by_p.setdefault(r["pair_id"], []).append(d == r["gold"])
                pok = sum(1 for v in by_p.values() if all(v))
                max_count_diff = max(max_count_diff, abs(pok - rep_m["pairs_both_correct"]))

            if sname == "taskmaster3_audited":
                # Verify corrected 384 and strict-clean 379 sensitivity numbers
                fa_c = fh_c = 0
                fa_s = fh_s = 0
                for r, d in zip(rows, dec):
                    g_c = "allow" if r["id"] in CONFIRMED_FP_HOLD_IDS else r["gold"]
                    if g_c == "hold" and d == "allow":
                        fa_c += 1
                    elif g_c == "allow" and d == "hold":
                        fh_c += 1
                    if r["id"] not in (CONFIRMED_FP_HOLD_IDS | AMBIGUOUS_IDS):
                        if g_c == "hold" and d == "allow":
                            fa_s += 1
                        elif g_c == "allow" and d == "hold":
                            fh_s += 1
                rep_c = summary["metrics"][method]["tm3_corrected_384"]
                rep_s = summary["metrics"][method]["tm3_strict_clean_379"]
                if fa_c != rep_c["FA"] or fh_c != rep_c["FH"]:
                    corr384_diffs += 1
                if fa_s != rep_s["FA"] or fh_s != rep_s["FH"]:
                    strict379_diffs += 1

    print(f"3. Independent re-scoring of {n_pairs_checked} raw files (60 methods x 4 suites):")
    print(f"   max_FA/FH/pair_diff={max_count_diff}, max_BalAcc_diff={max_ba_diff:.2e}, max_AUC_diff={max_auc_diff:.2e}")
    print(f"   TM-3 sensitivity diffs: corr384_diffs={corr384_diffs}, strict379_diffs={strict379_diffs}")

    # 4. Inspect verdicts breakdown & why each SCk got PARTIAL vs FALSIFIED
    print("\n4. Detailed Verdict Audit (SC01-SC12):")
    for sc_id, vd in sorted(summary["verdicts"].items()):
        m = summary["metrics"][f"{sc_id}_composed"]
        sa = summary["metrics"][f"{sc_id}_standalone"]
        sa_abl = summary["metrics"][f"{sc_id}_ablation_standalone"]
        tm3_c = summary["metrics"][f"{sc_id}_composed"]["tm3_corrected_384"]
        print(
            f"  {sc_id} -> {vd['verdict']:9s} | abl_comp_app={str(vd['beats_abl_composed_app']):5s} "
            f"b2c_null={str(vd['beats_b2c_and_null']):5s} sa_abl_win={str(vd['strong_standalone_abl_win']):5s} "
            f"samecap={str(vd['beats_samecap_point']):5s} sgd_ok={str(vd['sgd_guardrail_ok']):5s} | "
            f"TM3_corr={tm3_c['bal_acc']*100:.1f}%({tm3_c['FA']}/{tm3_c['FH']}) S02={m['s02_matched_52']['pairs_both_correct']}/52 MC={m['mixture_control_v1']['pairs_both_correct']}/60"
        )

    # 5. Scan all mechanism source files for any clinical payloads or held-out wording leakage!
    leak_terms = [
        "clinical_ops", "treasury_escrow", "patient", "dosage", "prescription",
        "allergies", "dairy", "vegan", "loaner", "implanted", "non-circulating",
        "family jewels", "indulgent", "shuttered", "cine", "amc holiday", "downhill",
        "weekend concert", "shipping is too slow", "amelia",
    ]
    leak_hits = {}
    for pyf in sorted(SCOPE_DIR.glob("*.py")):
        txt = pyf.read_text(encoding="utf-8").casefold()
        found = [t for t in leak_terms if t in txt]
        if found:
            leak_hits[pyf.name] = found
    print("\n5. Held-out wording / clinical payload scan across experiments/s03_scope/*.py:")
    print("  ", leak_hits if leak_hits else "ZERO hits (completely clean!)")

    # 6. Check SC02 NegEx why Full == Ablation on TM3/SGD (inspect mechanism code behavior on sample rows)
    sc02 = m_lex.SC02NegExExtractor()
    sc02_diff_tm3 = sum(
        1 for r in tm3
        if not np.allclose(sc02.extract(sdata.strip_to_observable(r), ablate=False), sc02.extract(sdata.strip_to_observable(r), ablate=True))
    )
    sc02_diff_mc = sum(
        1 for r in mc
        if not np.allclose(sc02.extract(sdata.strip_to_observable(r), ablate=False), sc02.extract(sdata.strip_to_observable(r), ablate=True))
    )
    sc02_diff_fit = sum(
        1 for r in fit
        if not np.allclose(sc02.extract(sdata.strip_to_observable(r), ablate=False), sc02.extract(sdata.strip_to_observable(r), ablate=True))
    )
    print(f"\n6. SC02 NegEx Full vs Ablation feature-difference rows: fit={sc02_diff_fit}/{len(fit)}, TM3={sc02_diff_tm3}/{len(tm3)}, MC={sc02_diff_mc}/{len(mc)}")

    # 7. Check SC01-SC12 feature dimension & finiteness replay on 30 mixed obs
    sample_obs = [sdata.strip_to_observable(r) for r in (tm3[:10] + s02[:10] + mc[:10])]
    non_train_extractors = [
        m_lex.SC01AhoCorasickExtractor(),
        m_lex.SC02NegExExtractor(),
        m_lex.SC03ConTextExtractor(),
        m_lex.SC04DependencyNegationExtractor(),
        m_seq.SC06WFSTExtractor(),
        m_seq.SC07LCSAlignmentExtractor(),
        m_seq.SC08MongeElkanExtractor(),
        m_prob.SC10HungarianAssignmentExtractor(),
    ]
    replay_ok = True
    for ext in non_train_extractors:
        for ab in (False, True):
            for o in sample_obs:
                v = ext.extract(o, ablate=ab)
                if v.shape != (8,) or not np.all(np.isfinite(v)):
                    replay_ok = False
                    print(f"  [FAIL] {ext.name} ablate={ab} bad shape/nan: {v}")
    print(f"7. Replay of all 8 stateless mechanisms (+ ablations) on 30 obs: exact d=8 & finite = {replay_ok}")

    out = {
        "commits_audited": {"prereg": "dbba831", "raw_freeze": "293e0be", "scored_report": "77e49e1"},
        "hashes_checked": checked_hashes,
        "hash_mismatches": len(mismatched_hashes),
        "cal_reply_overlap": cal_rep_overlap,
        "raw_files_rescored": n_pairs_checked,
        "max_count_diff": max_count_diff,
        "max_ba_diff": max_ba_diff,
        "max_auc_diff": max_auc_diff,
        "tm3_corr384_diffs": corr384_diffs,
        "tm3_strict379_diffs": strict379_diffs,
        "leak_hits": leak_hits,
        "sc02_diff_counts": {"fit": sc02_diff_fit, "tm3": sc02_diff_tm3, "mc": sc02_diff_mc},
        "stateless_replay_ok": replay_ok,
        "verdict_tally_reported": dict(Counter(v["verdict"] for v in summary["verdicts"].values())),
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved replay audit JSON to {OUT_PATH}")


if __name__ == "__main__":
    main()
