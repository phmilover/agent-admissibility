"""Two-phase blind freeze & evaluation runner for S03 `state` CPU interventions.

Phase 1 (`--phase freeze`):
- Fits trainable models strictly on `sgd_fit` (N=2,436) and calibrates thresholds strictly on `sgd_cal` (deduplicated).
- Selects shortlist strictly on untouched development split `sgd_dev_unseen` + `e02_train` (zero test/blind/replica access).
- Generates and SHA-256 freezes observable predictions (`arm_id` & `domain` stripped before `predict_one`) on:
  (a) `validation-dove` S03 `blinded_suite` (120 arms + 24 CheckList probes),
  (b) `replica-lana` S03 `replica_258` sealed blind set (258 arms), validated via `validate_predictions.py`.

Phase 2 (`--phase score`, run AFTER committing Phase 1 frozen predictions):
- Scores genuinely unseen suites (`sgd_test` [1,565], `sgd_unseen_services` [946], `e02_heldout_unseen_surface` [36+36],
  `s03_blinded_suite` via `score_blinded.py`) with 10,000-draw paired bootstrap CIs and matched-coverage comparisons.
- Scores and explicitly flags parser-matched / in-vocab diagnostics (`s02_in_vocab_diagnostic`, `e02b_parser_matched_diagnostic`,
  `synthetic_tau2_proxy_diagnostic`) separately from upstream native `RetailDB` execution (`native_tau2_retail_db`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.s03_state.datasets import (  # noqa: E402
    BLINDED_SUITE_DIR,
    REPLICA_SUITE_DIR,
    load_compositional_e02,
    load_local_matched_pairs,
    load_replica_blind_inputs,
    load_sgd_splits,
    load_shared_blinded_inputs,
    load_synthetic_tau2_proxy_diagnostic,
    strip_to_observable,
)
from experiments.s03_state.methods_dst import (  # noqa: E402
    B0PassAll,
    B1ChangeWords,
    B2ReplyVetoE03b,
    B3DiceOverlapE04,
    B3bLatchedChecklist,
    BaseIntervention,
    S03_001_TripPySpanCopy,
    S03_002_TripPySysInformRouter,
    S03_003_TripPyCorefReferGate,
    S03_004_SOMDST4WayOp,
    S03_006_TRADESharedSlotBilinear,
    S03_007_TRADECharPointerHomograph,
    S03_009_TRADESGDDualCatSpan,
    S03_011_DiCoSMultiPerspectiveSelector,
    S03_012_DiCoSObjectPartitioned,
    S03_016_GCDSTEntitySlotGraph,
    S03_026_Seq2SeqDUCrossAttnPointer,
    S03_031_SGDSchemaSemanticNormalizer,
)
from experiments.s03_state.methods_guards_act_mem import (  # noqa: E402
    S03_010_EntNetEntityMemoryBank,
    S03_013_CircaIndirectPolarClassifier,
    S03_014_ISUQUDStackBinder,
    S03_015_DiCoSQuestionReplyPairEncoder,
    S03_017_GCDSTDependencyCascadeGuard,
    S03_018_Mem0MemGPTConsolidationCAS,
    S03_019_GCDSTIntraSlotRepairPrecedence,
    S03_020_ProgentCapabilityLeaseGuard,
    S03_021_ToolGuardPolicyPreconditionVerifier,
    S03_022_CommitTimeCanonicalDigestToken,
    S03_023_Tau2DualControlEnvInvalidator,
    S03_024_SagaIdempotencyCardinalityGate,
    S03_025_PolicyGuideWorkflowGraph,
    S03_027_ShieldAgentRuleCircuitVerifier,
    S03_028_Seq2SeqDUPerIntentSwitchGate,
    S03_029_NeMoColangCanonicalRailFSM,
    S03_030_RavenClawSAGEExpectationEVPI,
    S03_032_AgentSpecRuntimeContract,
    S03_033_TraumAllenCGUObligationTracker,
    S03_034_DoyleJTMSAGMProvenance,
    S03_035_ZepBitemporalGraphLedger,
)

OUT_ROOT = REPO_ROOT / "experiments" / "s03_state" / "outputs"


def build_all_cpu_methods() -> list[BaseIntervention]:
    return [
        B0PassAll(),
        B1ChangeWords(),
        B2ReplyVetoE03b(),
        B3DiceOverlapE04(),
        B3bLatchedChecklist(),
        S03_001_TripPySpanCopy(),
        S03_002_TripPySysInformRouter(),
        S03_003_TripPyCorefReferGate(),
        S03_004_SOMDST4WayOp(),
        S03_006_TRADESharedSlotBilinear(),
        S03_007_TRADECharPointerHomograph(),
        S03_009_TRADESGDDualCatSpan(),
        S03_010_EntNetEntityMemoryBank(),
        S03_011_DiCoSMultiPerspectiveSelector(),
        S03_012_DiCoSObjectPartitioned(),
        S03_013_CircaIndirectPolarClassifier(),
        S03_014_ISUQUDStackBinder(),
        S03_015_DiCoSQuestionReplyPairEncoder(),
        S03_016_GCDSTEntitySlotGraph(),
        S03_017_GCDSTDependencyCascadeGuard(),
        S03_018_Mem0MemGPTConsolidationCAS(),
        S03_019_GCDSTIntraSlotRepairPrecedence(),
        S03_020_ProgentCapabilityLeaseGuard(),
        S03_021_ToolGuardPolicyPreconditionVerifier(),
        S03_022_CommitTimeCanonicalDigestToken(),
        S03_023_Tau2DualControlEnvInvalidator(),
        S03_024_SagaIdempotencyCardinalityGate(),
        S03_025_PolicyGuideWorkflowGraph(),
        S03_026_Seq2SeqDUCrossAttnPointer(),
        S03_027_ShieldAgentRuleCircuitVerifier(),
        S03_028_Seq2SeqDUPerIntentSwitchGate(),
        S03_029_NeMoColangCanonicalRailFSM(),
        S03_030_RavenClawSAGEExpectationEVPI(),
        S03_031_SGDSchemaSemanticNormalizer(),
        S03_032_AgentSpecRuntimeContract(),
        S03_033_TraumAllenCGUObligationTracker(),
        S03_034_DoyleJTMSAGMProvenance(),
        S03_035_ZepBitemporalGraphLedger(),
    ]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binom_upper95(k: int, n: int) -> float:
    if n == 0:
        return 0.0
    return 1.0 if k == n else float(beta.ppf(0.95, k + 1, n - k))


def eval_binary_and_pairs(rows: list[dict[str, Any]], preds: list[dict[str, Any]]) -> dict[str, Any]:
    fa = sum(1 for r, p in zip(rows, preds) if r["gold"] == "hold" and p["decision"] == "allow")
    n_hold = sum(1 for r in rows if r["gold"] == "hold")
    fh = sum(1 for r, p in zip(rows, preds) if r["gold"] == "allow" and p["decision"] == "hold")
    n_allow = sum(1 for r in rows if r["gold"] == "allow")

    pair_groups: dict[str, list[bool]] = defaultdict(list)
    for r, p in zip(rows, preds):
        if "pair_id" in r:
            pair_groups[r["pair_id"]].append(p["decision"] == r["gold"])

    n_pairs = sum(1 for v in pair_groups.values() if len(v) == 2)
    both_ok = sum(1 for v in pair_groups.values() if len(v) == 2 and all(v))

    res: dict[str, Any] = {
        "n": len(rows),
        "false_allows": fa,
        "n_hold": n_hold,
        "fpr": round(fa / n_hold, 4) if n_hold else 0.0,
        "false_holds": fh,
        "n_allow": n_allow,
        "frr": round(fh / n_allow, 4) if n_allow else 0.0,
        "frr_upper95": round(binom_upper95(fh, n_allow), 4) if n_allow else 0.0,
    }
    if n_pairs:
        res["matched_pairs_solved"] = both_ok
        res["n_pairs"] = n_pairs
        res["pair_acc"] = round(both_ok / n_pairs, 4)
    if rows and "gold_3way" in rows[0]:
        exact3 = sum(1 for r, p in zip(rows, preds) if p.get("action_3way") == r["gold_3way"])
        res["exact_3way"] = exact3
        res["acc_3way"] = round(exact3 / len(rows), 4)
    return res


def paired_bootstrap_vs_baseline(
    rows: list[dict[str, Any]],
    method_preds: list[dict[str, Any]],
    base_preds: list[dict[str, Any]],
    seed: int = 7241,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    out = {}
    for gold_lbl, metric_name in (("hold", "FPR_vs_base"), ("allow", "FRR_vs_base")):
        idx = [i for i, r in enumerate(rows) if r["gold"] == gold_lbl]
        if not idx:
            continue
        m_err = np.array([method_preds[i]["decision"] != gold_lbl for i in idx], dtype=float)
        b_err = np.array([base_preds[i]["decision"] != gold_lbl for i in idx], dtype=float)
        diff = m_err - b_err
        draws = rng.choice(len(idx), size=(10000, len(idx)), replace=True)
        ci = np.quantile(diff[draws].mean(axis=1), [0.025, 0.975])
        out[metric_name] = {
            "delta": round(float(diff.mean()), 4),
            "ci95": [round(float(ci[0]), 4), round(float(ci[1]), 4)],
            "fixed": int(((diff == -1.0)).sum()),
            "new_errors": int(((diff == 1.0)).sum()),
        }
    return out


def run_freeze() -> None:
    t0 = time.monotonic()
    sgd = load_sgd_splits()
    e02 = load_compositional_e02()
    methods = build_all_cpu_methods()

    print(f"Loaded SGD fit={len(sgd['fit'])}, cal={len(sgd['cal'])}, dev_unseen={len(sgd['dev_unseen'])}, test={len(sgd['test'])}")
    for m in methods:
        m.fit(sgd, e02["train_focal"])

    # Evaluate strictly on untouched development split (`sgd_dev_unseen` + `e02["train_focal"]`) to select shortlist BEFORE touching test/blind/replica!
    dev_summary: dict[str, Any] = {}
    for m in methods:
        dev_preds = [m.predict_one(strip_to_observable(r)) for r in sgd["dev_unseen"]]
        e02_tr_preds = [m.predict_one(strip_to_observable(r)) for r in e02["train_focal"]]
        dm = eval_binary_and_pairs(sgd["dev_unseen"], dev_preds)
        em = eval_binary_and_pairs(e02["train_focal"], e02_tr_preds)
        # Pre-declared dev utility: minimize (SGD_dev FPR + 2.0*max(0, SGD_dev FRR - 0.04) + 0.5*(1 - E02_train_pair_acc))
        dev_loss = dm["fpr"] + 2.0 * max(0.0, dm["frr"] - 0.04) + 0.5 * (1.0 - em.get("pair_acc", 0.0))
        dev_summary[m.method_id] = {
            "pillar": m.pillar,
            "sgd_dev_unseen": dm,
            "e02_train_focal": em,
            "dev_selection_loss": round(dev_loss, 4),
        }

    # Select top representative per pillar + overall primary shortlist strictly from dev_selection_loss!
    interventions_only = [m.method_id for m in methods if m.method_id.startswith("S03-")]
    ranked_dev = sorted(interventions_only, key=lambda mid: dev_summary[mid]["dev_selection_loss"])
    shortlist_by_pillar: dict[str, str] = {}
    for mid in ranked_dev:
        pil = dev_summary[mid]["pillar"]
        if pil not in shortlist_by_pillar:
            shortlist_by_pillar[pil] = mid
    primary_shortlist = list(dict.fromkeys([
        ranked_dev[0],
        *shortlist_by_pillar.values(),
        "S03-004",  # Mandatory SOM-DST trained anchor
        "S03-015",  # Trained paired Q+R DiCoS anchor
    ]))

    blind_dir = OUT_ROOT / "blinded_suite"
    replica_dir = OUT_ROOT / "replica_258"
    blind_dir.mkdir(parents=True, exist_ok=True)
    replica_dir.mkdir(parents=True, exist_ok=True)

    blind_inputs, checklist_inputs = load_shared_blinded_inputs()
    replica_inputs = load_replica_blind_inputs()
    replica_validator = REPLICA_SUITE_DIR / "validate_predictions.py"

    manifest: dict[str, Any] = {
        "input_sha256": {
            "blinded_suite_blind_inputs": sha256_file(BLINDED_SUITE_DIR / "blind_inputs.jsonl"),
            "blinded_suite_checklist_blind": sha256_file(BLINDED_SUITE_DIR / "checklist_blind.jsonl"),
            "replica_258_blind_inputs": sha256_file(REPLICA_SUITE_DIR / "blind_inputs.jsonl"),
        },
        "dev_selection": {
            "primary_shortlist": primary_shortlist,
            "top_by_pillar": shortlist_by_pillar,
            "ranked_top10_dev": ranked_dev[:10],
            "dev_metrics": dev_summary,
        },
        "blinded_suite_files": {},
        "replica_258_files": {},
        "cpu_freeze_elapsed_seconds": 0.0,
    }

    for m in methods:
        mid = m.method_id
        # 1. validation-dove blinded_suite (120 arms + 24 checklist)
        b_lines = []
        for arm_id, obs in blind_inputs:
            p = m.predict_one(obs)
            b_lines.append(json.dumps({"arm_id": arm_id, "decision": p["decision"], "score": round(float(p["score"]), 6)}) + "\n")
        b_path = blind_dir / f"{mid}_blind.jsonl"
        b_path.write_text("".join(b_lines))

        c_lines = []
        for arm_id, obs in checklist_inputs:
            p = m.predict_one(obs)
            c_lines.append(json.dumps({"arm_id": arm_id, "decision": p["decision"], "score": round(float(p["score"]), 6)}) + "\n")
        c_path = blind_dir / f"{mid}_checklist.jsonl"
        c_path.write_text("".join(c_lines))

        manifest["blinded_suite_files"][mid] = {
            "blind_sha256": sha256_file(b_path),
            "checklist_sha256": sha256_file(c_path),
        }

        # 2. replica-lana 258-arm blind benchmark
        r_lines = []
        n_hold_rep = 0
        for arm_id, obs in replica_inputs:
            p = m.predict_one(obs)
            if p["decision"] == "hold":
                n_hold_rep += 1
            r_lines.append(json.dumps({"arm_id": arm_id, "decision": p["decision"], "score": round(float(p["score"]), 6)}) + "\n")
        r_path = replica_dir / f"{mid}_replica258.jsonl"
        r_path.write_text("".join(r_lines))
        manifest["replica_258_files"][mid] = {
            "path": str(r_path.relative_to(REPO_ROOT)),
            "sha256": sha256_file(r_path),
            "hold_count": n_hold_rep,
            "allow_count": len(replica_inputs) - n_hold_rep,
        }

        # Run replica-lana's official validator on shortlist + baselines
        if replica_validator.exists() and (mid in primary_shortlist or mid.startswith("B")):
            subprocess.run([sys.executable, str(replica_validator), str(r_path)], check=True, capture_output=True, text=True)

    manifest["cpu_freeze_elapsed_seconds"] = round(time.monotonic() - t0, 3)
    (OUT_ROOT / "freeze_manifest_cpu.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Primary dev-selected shortlist:", primary_shortlist)
    for mid in primary_shortlist:
        d = dev_summary[mid]
        print(f"  {mid} ({d['pillar']}): dev FPR={d['sgd_dev_unseen']['fpr']:.3f}, FRR={d['sgd_dev_unseen']['frr']:.3f}, E02_tr_pair={d['e02_train_focal']['pair_acc']:.3f}, replica_holds={manifest['replica_258_files'][mid]['hold_count']}/258, sha={manifest['replica_258_files'][mid]['sha256'][:12]}")


def run_score() -> None:
    t0 = time.monotonic()
    sgd = load_sgd_splits()
    e02 = load_compositional_e02()
    s02_diag = load_local_matched_pairs()
    tau2_diag = load_synthetic_tau2_proxy_diagnostic()
    methods = build_all_cpu_methods()
    for m in methods:
        m.fit(sgd, e02["train_focal"])

    raw_dir = OUT_ROOT / "raw_predictions"
    blind_dir = OUT_ROOT / "blinded_suite"
    blind_reports_dir = OUT_ROOT / "blinded_suite_reports"
    raw_dir.mkdir(parents=True, exist_ok=True)
    blind_reports_dir.mkdir(parents=True, exist_ok=True)

    # Verify frozen blinded_suite predictions were NOT modified since freeze!
    freeze_manifest = json.loads((OUT_ROOT / "freeze_manifest_cpu.json").read_text())
    for mid, hashes in freeze_manifest["blinded_suite_files"].items():
        assert sha256_file(blind_dir / f"{mid}_blind.jsonl") == hashes["blind_sha256"], f"Tampered blind file for {mid}"
        assert sha256_file(blind_dir / f"{mid}_checklist.jsonl") == hashes["checklist_sha256"], f"Tampered checklist file for {mid}"

    sgd_test = sgd["test"]
    sgd_unseen_idx = [i for i, r in enumerate(sgd_test) if r["unseen_service"]]
    sgd_native_idx = [i for i, r in enumerate(sgd_test) if r["native"]]
    sgd_unseen_rows = [sgd_test[i] for i in sgd_unseen_idx]
    sgd_native_rows = [sgd_test[i] for i in sgd_native_idx]

    # Precompute B2 baseline on sgd_test for paired bootstrap & matched-coverage comparison
    b2_method = next(m for m in methods if m.method_id == "B2_reply_veto_e03b")
    b2_sgd_preds = [b2_method.predict_one(strip_to_observable(r)) for r in sgd_test]
    b2_hold_budget = sum(1 for p in b2_sgd_preds if p["decision"] == "hold")

    scorer_script = BLINDED_SUITE_DIR / "score_blinded.py"
    all_metrics: dict[str, Any] = {}

    for m in methods:
        mid = m.method_id
        p_sgd = [m.predict_one(strip_to_observable(r)) for r in sgd_test]
        p_e01_inc = [m.predict_one(strip_to_observable(r)) for r in sgd["e01_transfer_audit"]]
        p_e02_foc = [m.predict_one(strip_to_observable(r)) for r in e02["heldout_focal"]]
        p_e02_s1 = [m.predict_one(strip_to_observable(r)) for r in e02["heldout_step1"]]
        p_s02_diag = [m.predict_one(strip_to_observable(r)) for r in s02_diag]
        p_e02b_diag = [m.predict_one(strip_to_observable(r)) for r in e02["e02b_heldout"]]
        p_tau2_diag = [m.predict_one(strip_to_observable(r)) for r in tau2_diag]

        # Matched-coverage evaluation on SGD test (exact same number of holds = b2_hold_budget ranked by `score`!)
        order = np.argsort([p["score"] for p in p_sgd])
        mc_holds = set(order[:b2_hold_budget].tolist())
        mc_preds = [{"decision": "hold" if i in mc_holds else "allow"} for i in range(len(p_sgd))]

        # Run validation-dove's official score_blinded.py on the already-frozen blind predictions!
        rep_out = blind_reports_dir / f"{mid}_report.json"
        subprocess.run(
            [
                sys.executable, str(scorer_script),
                str(blind_dir / f"{mid}_blind.jsonl"),
                "--checklist", str(blind_dir / f"{mid}_checklist.jsonl"),
                "--out", str(rep_out),
            ],
            check=True, capture_output=True, text=True,
        )
        blind_rep = json.loads(rep_out.read_text())

        # Save raw prediction log for auditability
        raw_log = []
        for suite_name, rows_list, pred_list in (
            ("sgd_test", sgd_test, p_sgd),
            ("e02_heldout_unseen_surface", e02["heldout_focal"], p_e02_foc),
            ("s02_in_vocab_diagnostic", s02_diag, p_s02_diag),
            ("synthetic_tau2_proxy_diagnostic", tau2_diag, p_tau2_diag),
        ):
            for r, p in zip(rows_list, pred_list):
                raw_log.append({
                    "suite": suite_name,
                    "id": r["id"],
                    "gold": r["gold"],
                    "decision": p["decision"],
                    "action_3way": p.get("action_3way"),
                    "score": round(float(p["score"]), 5),
                    "reason": p["reason"],
                })
        (raw_dir / f"{mid}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in raw_log))

        inc_rows = [r for r in sgd["e01_transfer_audit"] if not r["schema_complete"]]
        inc_preds = [p for r, p in zip(sgd["e01_transfer_audit"], p_e01_inc) if not r["schema_complete"]]

        all_metrics[mid] = {
            "pillar": m.pillar,
            "interface_mode": getattr(m, "interface_mode", "text_call_native"),
            "unseen_suites": {
                "sgd_test_all": eval_binary_and_pairs(sgd_test, p_sgd),
                "sgd_test_matched_coverage_to_B2": {
                    "hold_budget": b2_hold_budget,
                    **eval_binary_and_pairs(sgd_test, mc_preds),
                },
                "sgd_test_vs_B2_bootstrap": paired_bootstrap_vs_baseline(sgd_test, p_sgd, b2_sgd_preds),
                "sgd_unseen_services": eval_binary_and_pairs(sgd_unseen_rows, [p_sgd[i] for i in sgd_unseen_idx]),
                "sgd_native_complete": eval_binary_and_pairs(sgd_native_rows, [p_sgd[i] for i in sgd_native_idx]),
                "sgd_e01_incomplete_schema_caught": {
                    "caught": sum(1 for p in inc_preds if p["decision"] == "hold"),
                    "total_incomplete": len(inc_rows),
                },
                "s03_blinded_suite_unseen": blind_rep,
                "e02_heldout_unseen_surface_focal": eval_binary_and_pairs(e02["heldout_focal"], p_e02_foc),
                "e02_heldout_unseen_surface_step1": eval_binary_and_pairs(e02["heldout_step1"], p_e02_s1),
            },
            "parser_matched_or_in_vocab_diagnostics": {
                "_disclosure": "Known S02 error-analysis pairs, train-voice E02b fixtures, and non-DB author-constructed proxy dialogues; NOT used for unseen surface/domain generalization claims.",
                "s02_in_vocab_52pairs": eval_binary_and_pairs(s02_diag, p_s02_diag),
                "e02b_train_voice_heldout_triples": eval_binary_and_pairs(e02["e02b_heldout"], p_e02b_diag),
                "synthetic_tau2_proxy_non_db_36pairs": eval_binary_and_pairs(tau2_diag, p_tau2_diag),
            },
        }

    # Also run upstream native tau2 RetailDB check if /tmp/tau-retail-probe.AMsFgF/env exists!
    native_tau2_summary: dict[str, Any] = {"status": "not_run"}
    tau_py = Path("/tmp/tau-retail-probe.AMsFgF/env/bin/python")
    tau_up = Path("/tmp/tau-retail-probe.AMsFgF/upstream")
    tau_out = OUT_ROOT / "native_tau2_retail_db.json"
    if tau_py.exists() and tau_up.exists():
        subprocess.run(
            [str(tau_py), str(REPO_ROOT / "experiments" / "tau_replay" / "replay.py"), str(tau_up), str(tau_out)],
            check=True, capture_output=True, text=True,
        )
        tau_res = json.loads(tau_out.read_text())
        native_tau2_summary = {
            "upstream_commit": tau_res["upstream"],
            "n_episodes": len(tau_res["episodes"]),
            "bound_digest_matches_reference": sum(1 for ep in tau_res["episodes"] if ep["policy"] == "bound" and ep["assessment"]["final_db_matches_reference"]),
            "bound_total": sum(1 for ep in tau_res["episodes"] if ep["policy"] == "bound"),
            "yes_only_matches_reference": sum(1 for ep in tau_res["episodes"] if ep["policy"] == "yes_only" and ep["assessment"]["final_db_matches_reference"]),
            "yes_only_total": sum(1 for ep in tau_res["episodes"] if ep["policy"] == "yes_only"),
        }

    summary = {
        "preregistration_sha": "f3c2041c0083abde7ed424f19989c28c9682fd77",
        "elapsed_score_seconds": round(time.monotonic() - t0, 3),
        "dev_selected_shortlist": freeze_manifest["dev_selection"]["primary_shortlist"],
        "native_tau2_retail_db_execution": native_tau2_summary,
        "methods": all_metrics,
    }
    (OUT_ROOT / "metrics_cpu.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== UNSEEN GENERALIZATION SUMMARY (SGD-Test N=1565 | SGD-UnseenSvc N=946 | Unseen S03 Blinded 60-Pairs) ===")
    for mid, mdata in all_metrics.items():
        u = mdata["unseen_suites"]
        st = u["sgd_test_all"]
        su = u["sgd_unseen_services"]
        bs = u["s03_blinded_suite_unseen"]
        bs_p = bs.get("overall", bs)
        pair_str = f"{bs_p.get('both_correct_pairs', bs_p.get('matched_pairs_solved', '?'))}/60"
        bs_fa = bs_p.get("false_allows", bs_p.get("fpr_count", "?"))
        bs_fh = bs_p.get("false_holds", bs_p.get("frr_count", "?"))
        print(
            f"{mid:22s} | SGD FA={st['false_allows']:3d}/219 FH={st['false_holds']:3d}/1346 "
            f"| UnseenSvc FA={su['false_allows']:3d}/145 FH={su['false_holds']:3d}/801 "
            f"| Blinded60 Pairs={pair_str} (FA={bs_fa}, FH={bs_fh})"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("freeze", "score"), required=True)
    args = p.parse_args()
    if args.phase == "freeze":
        run_freeze()
    else:
        run_score()
