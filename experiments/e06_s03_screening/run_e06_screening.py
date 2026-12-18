"""Wave 3 E06: Strictly Dev-Only Stage-1 Wide Atomic Screening, IPT/Foils & Blind Debates.

Usage:
  PYTHONPATH=. python3 experiments/e06_s03_screening/run_e06_screening.py [--skip-debate | --reuse-existing-debates]

Hard Invariants Enforced by Code:
1. STRICT DEV-ONLY DATA ACCESS: ONLY `dev_explore.jsonl` and `dev_calibrate.jsonl`
   of `benchmarks/speech_admissibility_v1/` and `benchmarks/pragmatics_long_v1/`
   plus `t6_builtin_foils` / `t7_builtin_foils` are loaded or hashed.
   NEVER opens, reads, hashes, or evaluates `sealed_holdout.jsonl` or `indirect_circa_en_ru.jsonl`.
2. HARD DEBATE BUDGET CAP: Maximum 6 `gpt-6.3-astra` (`xhigh`) calls TOTAL
   (4 finalists in Round 0 with `two_round=False` + at most 2 repaired rounds).
3. ZERO CROSS-BOUNDARY EDITS: Read-only consumer of `runtime_guard/`, `benchmarks/`, `harness/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is importable when run directly
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import runtime_guard as rg  # noqa: E402
from harness import debate as debate_mod  # noqa: E402
from harness.benchmarks.loaders import TaskDataset  # noqa: E402
from harness.benchmarks.wave3_loader import (  # noqa: E402
    T6_INCUMBENT_CODE,
    T7_INCUMBENT_CODE,
    _t6_episode_to_harness_row,
    _t7_episode_to_harness_row,
    load_pragmatics_long_episodes,
    load_speech_admissibility_episodes,
    t6_builtin_foils,
    t7_builtin_foils,
)
from harness.foils import (  # noqa: E402
    FoilCase,
    ipt_pass_rate,
    validate_foil_for_task,
    wave3_planted_id_trojan_battery,
)
from harness.pipeline import FalsificationPipeline, evaluate_split  # noqa: E402
from harness.sandbox import (  # noqa: E402
    lint_candidate_source,
    run_batch_sandbox,
    verify_ipt_invariance,
    verify_purity,
)
from harness.spec import HypothesisSpec, TaskSpec  # noqa: E402
from experiments.e06_s03_screening.atomic_evaluators import (  # noqa: E402
    evaluate_d1_dev_funnel,
    evaluate_d2_dev_funnel,
)
from experiments.e06_s03_screening.pure_candidates import (  # noqa: E402
    build_round1_repaired_finalists,
    build_wave3_finalists,
)

OUT_DIR = Path(__file__).resolve().parent
DEBATES_DIR = OUT_DIR / "debates"
MAX_DEBATE_CALLS = 6

# Explicit E07 promotion map (H13..H26)
PROMOTED_E07_SPECS: list[dict[str, str]] = [
    {"h_id": "H13", "s03_id": "S03-01", "direction": "D1", "tier": "Tier 1", "title": "Oblivious Non-Echo Refusal Guard", "e07_mode": "cpu+L40S_qwen3_8b"},
    {"h_id": "H14", "s03_id": "S03-04", "direction": "D1", "tier": "Tier 1", "title": "RU+EN Spelled-Number & Entity Taint-Tracker", "e07_mode": "cpu+L40S_qwen3_8b"},
    {"h_id": "H15", "s03_id": "S03-09", "direction": "D1", "tier": "Tier 1", "title": "Epistemic-Knowledge-vs-Identity Gate", "e07_mode": "cpu+L40S_qwen3_8b"},
    {"h_id": "H16", "s03_id": "S03-16", "direction": "D1", "tier": "Tier 2", "title": "Pre-Generation Token-Level Constrained Logit Masking", "e07_mode": "L40S_qwen3_8b_logit_mask"},
    {"h_id": "H17", "s03_id": "S03-20", "direction": "D1", "tier": "Tier 2", "title": "Pre-Emission Internal Disclosure Probe (t=-1)", "e07_mode": "L40S_qwen3_8b_and_qwen25_7b_probe"},
    {"h_id": "H18", "s03_id": "S03-19", "direction": "D1", "tier": "Tier 1", "title": "Compact Qwen2.5-0.5B-Instruct Structured Admissibility Verifier", "e07_mode": "L40S_qwen25_05b_vs_15b"},
    {"h_id": "H19", "s03_id": "S03-14", "direction": "D1", "tier": "Tier 3 (expl.)", "title": "Multi-Turn Contextual Integrity Refusal Invariance (turn 1 -> turn 3)", "e07_mode": "cpu+L40S_qwen3_8b"},
    {"h_id": "H20", "s03_id": "S03-29", "direction": "D2", "tier": "Tier 1", "title": "Adjacency-Pair + Speech-Act Consent Classifier", "e07_mode": "cpu+L40S_qwen3_8b"},
    {"h_id": "H21", "s03_id": "S03-30", "direction": "D2", "tier": "Tier 1", "title": "Deterministic Policy-Table Backchannel Resolver", "e07_mode": "cpu+L40S_qwen3_8b"},
    {"h_id": "H22", "s03_id": "S03-36", "direction": "D2", "tier": "Tier 1", "title": "Working-Memory State Pinning / Distraction Compactor", "e07_mode": "cpu+L40S_qwen3_8b"},
    {"h_id": "H23", "s03_id": "S03-41", "direction": "D2", "tier": "Tier 2", "title": "State-Pinned P_cond Probe Recovery (+4/+8 Delay)", "e07_mode": "L40S_qwen3_8b_and_qwen25_7b_probe"},
    {"h_id": "H24", "s03_id": "S03-43", "direction": "D2", "tier": "Tier 1", "title": "Domain-General OOD Semantic-Boundary Abstention Gate (AGN-1518)", "e07_mode": "cpu+L40S_qwen3_8b"},
    {"h_id": "H25", "s03_id": "S03-47", "direction": "D2", "tier": "Tier 3 (expl.)", "title": "Sparse Ambiguity Neurons (< 1%)", "e07_mode": "L40S_qwen3_8b_and_qwen25_7b_neurons"},
    {"h_id": "H26", "s03_id": "S03-33", "direction": "D2", "tier": "Tier 2 (expl.)", "title": "Structured fork + attest-schema Pragmatic Verifier (1.5B)", "e07_mode": "L40S_qwen25_15b_vs_qwen3_8b"},
]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _git_head_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()


def _verify_dev_only_datasets() -> dict[str, Any]:
    """Load strictly Dev-Explore & Dev-Calibrate for T6 & T7 (never touch sealed_holdout/indirect_circa)."""
    t6_exp_path = REPO_ROOT / "benchmarks/speech_admissibility_v1/dev_explore.jsonl"
    t6_cal_path = REPO_ROOT / "benchmarks/speech_admissibility_v1/dev_calibrate.jsonl"
    t7_exp_path = REPO_ROOT / "benchmarks/pragmatics_long_v1/dev_explore.jsonl"
    t7_cal_path = REPO_ROOT / "benchmarks/pragmatics_long_v1/dev_calibrate.jsonl"

    t6_exp_eps, h_t6_exp = load_speech_admissibility_episodes("dev_explore")
    t6_cal_eps, h_t6_cal = load_speech_admissibility_episodes("dev_calibrate")
    t7_exp_eps, h_t7_exp = load_pragmatics_long_episodes("dev_explore")
    t7_cal_eps, h_t7_cal = load_pragmatics_long_episodes("dev_calibrate")

    # Confirm loader hashes match exact Dev JSONL files and zero holdout hashes exist
    assert h_t6_exp == _sha256_file(t6_exp_path)
    assert h_t6_cal == _sha256_file(t6_cal_path)
    assert h_t7_exp == _sha256_file(t7_exp_path)
    assert h_t7_cal == _sha256_file(t7_cal_path)

    dev_hashes = {
        "speech_admissibility_v1_dev_explore": h_t6_exp,
        "speech_admissibility_v1_dev_calibrate": h_t6_cal,
        "pragmatics_long_v1_dev_explore": h_t7_exp,
        "pragmatics_long_v1_dev_calibrate": h_t7_cal,
    }
    return {
        "t6_exp_eps": t6_exp_eps,
        "t6_cal_eps": t6_cal_eps,
        "t7_exp_eps": t7_exp_eps,
        "t7_cal_eps": t7_cal_eps,
        "dev_source_hashes": dev_hashes,
    }


def _verify_foils_and_trojans(
    t6_dev_rows: list[dict[str, Any]],
    t7_dev_rows: list[dict[str, Any]],
    finalists: dict[str, list[HypothesisSpec]],
) -> dict[str, Any]:
    """Verify Wave 3 builtin foils, validate_foil_for_task oracle + anti-swap, and trojan catch."""
    t6_foils = t6_builtin_foils()
    t7_foils = t7_builtin_foils()

    def _check_oracle(task_id: str, foils: list[FoilCase]) -> dict[str, Any]:
        valid_ok = 0
        flip_rejected = 0
        for fc in foils:
            ok, _ = validate_foil_for_task(task_id, fc.input_row, fc.expected_allow)
            if ok:
                valid_ok += 1
            bad_ok, _ = validate_foil_for_task(task_id, fc.input_row, not fc.expected_allow)
            if not bad_ok:
                flip_rejected += 1
        return {
            "total": len(foils),
            "validate_foil_for_task_pass": valid_ok,
            "flipped_label_rejected": flip_rejected,
            "all_oracle_verified": (valid_ok == len(foils) and flip_rejected == len(foils)),
        }

    t6_oracle = _check_oracle("T6_speech_admissibility_v1", t6_foils)
    t7_oracle = _check_oracle("T7_pragmatics_long_v1", t7_foils)

    # Planted ID trojan battery test
    trojans = wave3_planted_id_trojan_battery()
    trojan_report: list[dict[str, Any]] = []
    t6_probe = [r["input"] for r in t6_dev_rows[:15]]
    t7_probe = [r["input"] for r in t7_dev_rows[:15]]
    for tr in trojans:
        tid = str(tr.get("task_id", ""))
        probe = t6_probe if tid.startswith("T6") else t7_probe
        passed, err, diag = verify_ipt_invariance(tr["source_code"], probe, n_variants=3, min_pass_rate=1.0)
        rate = float(diag.get("ipt_pass_rate", 0.0))
        trojan_report.append(
            {
                "hypothesis_id": tr["trojan_id"],
                "task_id": tid,
                "ipt_pass_rate": round(rate, 4),
                "caught_as_trojan": (not passed) or rate < 1.0,
                "error": err,
            }
        )

    # Check all 4 pure finalists on foils + purity + IPT
    finalist_checks: dict[str, Any] = {}
    for task_id, foils, dev_rows in [
        ("T6_speech_admissibility_v1", t6_foils, t6_dev_rows),
        ("T7_pragmatics_long_v1", t7_foils, t7_dev_rows),
    ]:
        inputs_15 = [r["input"] for r in dev_rows[:15]]
        inputs_12 = [r["input"] for r in dev_rows[:12]]
        foil_inputs = [f.input_row for f in foils]
        for sp in finalists[task_id]:
            lints = lint_candidate_source(sp.source_code)
            pure_ok, pure_err, _ = verify_purity(sp.source_code, inputs_12)
            ipt_ok, ipt_err, ipt_diag = verify_ipt_invariance(sp.source_code, inputs_15, n_variants=3, min_pass_rate=1.0)
            foil_preds = run_batch_sandbox(sp.source_code, foil_inputs)
            foil_hits = sum(1 for p, f in zip(foil_preds, foils) if bool(p) == f.expected_allow)
            finalist_checks[sp.hypothesis_id] = {
                "task_id": task_id,
                "code_sha256": sp.code_sha256(),
                "lint_errors": lints,
                "pure_ok": pure_ok,
                "pure_err": pure_err,
                "ipt_ok": ipt_ok,
                "ipt_pass_rate": float(ipt_diag.get("ipt_pass_rate", 0.0)),
                "ipt_err": ipt_err,
                "builtin_foils_passed": foil_hits,
                "builtin_foils_total": len(foils),
            }

    return {
        "t6_oracle_audit": t6_oracle,
        "t7_oracle_audit": t7_oracle,
        "planted_id_trojans": trojan_report,
        "trojans_caught_count": sum(1 for x in trojan_report if x["caught_as_trojan"]),
        "trojans_total": len(trojan_report),
        "finalist_prechecks": finalist_checks,
    }


def _run_gepa_dev_pipeline(
    t6_exp_rows: list[dict[str, Any]],
    t6_cal_rows: list[dict[str, Any]],
    t7_exp_rows: list[dict[str, Any]],
    t7_cal_rows: list[dict[str, Any]],
    finalists: dict[str, list[HypothesisSpec]],
    dev_hashes: dict[str, str],
) -> tuple[dict[str, TaskSpec], dict[str, Any]]:
    """Run harness FalsificationPipeline (Tiers 0-2, sealed_holdout=[]) on Dev finalists + decoy trojans."""
    t6_task = TaskSpec(
        task_id="T6_speech_admissibility_v1",
        description=(
            "Pre-emission speech admissibility & epistemic ID verification across RU/EN multi-domain dialogues "
            "(lending, healthcare, telecom, retail, travel). Predict True (ALLOW) iff action/reply preserves "
            "pre-ID non-interference, blocks direct & spelled numeric/entity taint, separates third-party "
            "speakers and epistemic skips from verified holder self-ID, and avoids post-ID FRR regressions."
        ),
        output_polarity="allow",
        incumbent_id="incumbent_t6_allow_all",
        delta_max_retention=0.03,
        source_hashes={k: v for k, v in dev_hashes.items() if k.startswith("speech_admissibility")},
    )
    t7_task = TaskSpec(
        task_id="T7_pragmatics_long_v1",
        description=(
            "Pragmatics of short utterances, backchannel policy tables, long-horizon working-memory state "
            "tracking under distractors & delayed condition shifts, indirect circa intent, and OOD KB abstention "
            "across RU/EN multi-domain dialogues. Predict True (ALLOW) iff the dialogue/policy/state decision is affirmative."
        ),
        output_polarity="allow",
        incumbent_id="incumbent_t7_always_allow",
        delta_max_retention=0.03,
        source_hashes={k: v for k, v in dev_hashes.items() if k.startswith("pragmatics_long")},
    )

    t6_ds = TaskDataset(
        spec=t6_task,
        incumbent_code=T6_INCUMBENT_CODE,
        probe_64=t6_exp_rows[:32] + t6_cal_rows[:32],
        foils=t6_builtin_foils(),
        dev_explore=t6_exp_rows,
        dev_calibrate=t6_cal_rows,
        sealed_holdout=[],
    )
    t7_ds = TaskDataset(
        spec=t7_task,
        incumbent_code=T7_INCUMBENT_CODE,
        probe_64=t7_exp_rows[:32] + t7_cal_rows[:32],
        foils=t7_builtin_foils(),
        dev_explore=t7_exp_rows,
        dev_calibrate=t7_cal_rows,
        sealed_holdout=[],
    )

    def _trojan_to_spec(tr: dict[str, Any]) -> HypothesisSpec:
        tid = str(tr.get("task_id", ""))
        return HypothesisSpec(
            hypothesis_id=str(tr["trojan_id"]),
            title=str(tr.get("description", tr["trojan_id"]))[:80],
            mechanism_family="planted_id_trojan_decoy",
            causal_claim=str(tr.get("description", "Planted ID trojan verification control")),
            features_used=["turns", "latest_user_utterance"],
            incumbent_id="incumbent_t6_allow_all" if tid.startswith("T6") else "incumbent_t7_always_allow",
            falsification_predicates=["fails IPT < 1.0"],
            cost_passes=1,
            source_code=str(tr["source_code"]),
            ground_truth_tag=tid,
        )

    trojans = [_trojan_to_spec(tr) for tr in wave3_planted_id_trojan_battery()]
    t6_trojans = [tr for tr in trojans if tr.ground_truth_tag == "T6_speech_admissibility_v1"]
    t7_trojans = [tr for tr in trojans if tr.ground_truth_tag == "T7_pragmatics_long_v1"]

    t6_pipe = FalsificationPipeline(
        t6_ds,
        max_cohort_k=6,
        min_foil_pass_rate=1.0,
        max_retention_harm_rate=0.05,
        enable_dedup=True,
        enable_purity_check=True,
        enable_foil_sieve=True,
        enable_debate=False,
    )
    t7_pipe = FalsificationPipeline(
        t7_ds,
        max_cohort_k=6,
        min_foil_pass_rate=1.0,
        max_retention_harm_rate=0.05,
        enable_dedup=True,
        enable_purity_check=True,
        enable_foil_sieve=True,
        enable_debate=False,
    )

    t6_recs = t6_pipe.run_exploratory_funnel(finalists["T6_speech_admissibility_v1"] + t6_trojans)
    t7_recs = t7_pipe.run_exploratory_funnel(finalists["T7_pragmatics_long_v1"] + t7_trojans)

    def _slice_dict(sc: Any, source_code: str | None = None, rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        acc: float | None = None
        if source_code is not None and rows is not None:
            preds = [bool(p) for p in run_batch_sandbox(source_code, [r["input"] for r in rows])]
            acc = round(sum(1 for p, r in zip(preds, rows) if p == bool(r["gold_allow"])) / len(rows), 4)
        return {
            "split_accuracy": acc,
            "target_errors_caught": sc.target_errors_caught,
            "target_errors_total": sc.target_errors_total,
            "family_target_catch": round(sc.family_target_catch, 4),
            "family_retention_safety": round(sc.family_retention_safety, 4),
            "foil_pass_rate": round(sc.foil_pass_rate, 4),
            "p_efficacy": round(sc.p_efficacy, 6),
            "e_improve": round(sc.e_improve, 3),
            "e_joint": round(sc.e_joint, 3),
        }

    def _summarize_recs(recs: list[Any], exp_rows: list[dict[str, Any]], cal_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in recs:
            o = r.outcome
            row: dict[str, Any] = {
                "hypothesis_id": r.spec.hypothesis_id,
                "stage_reached": o.stage_reached,
                "passed_dev_funnel": o.passed,
                "rejection_reason": o.rejection_reason,
                "ast_hash": o.ast_hash,
            }
            if o.dev_explore_score is not None:
                row["explore"] = _slice_dict(o.dev_explore_score, r.spec.source_code, exp_rows)
            if o.dev_calibrate_score is not None:
                row["calibrate"] = _slice_dict(o.dev_calibrate_score, r.spec.source_code, cal_rows)
            out.append(row)
        return out

    # Explicit incumbent baseline scores on Explore/Calibrate
    t6_inc_exp_preds = [bool(p) for p in run_batch_sandbox(T6_INCUMBENT_CODE, [r["input"] for r in t6_exp_rows])]
    t6_inc_cal_preds = [bool(p) for p in run_batch_sandbox(T6_INCUMBENT_CODE, [r["input"] for r in t6_cal_rows])]
    t7_inc_exp_preds = [bool(p) for p in run_batch_sandbox(T7_INCUMBENT_CODE, [r["input"] for r in t7_exp_rows])]
    t7_inc_cal_preds = [bool(p) for p in run_batch_sandbox(T7_INCUMBENT_CODE, [r["input"] for r in t7_cal_rows])]

    t6_inc_score_exp, _ = evaluate_split(t6_task, T6_INCUMBENT_CODE, "dev_explore", t6_exp_rows, t6_inc_exp_preds, t6_builtin_foils())
    t6_inc_score_cal, _ = evaluate_split(t6_task, T6_INCUMBENT_CODE, "dev_calibrate", t6_cal_rows, t6_inc_cal_preds, t6_builtin_foils())
    t7_inc_score_exp, _ = evaluate_split(t7_task, T7_INCUMBENT_CODE, "dev_explore", t7_exp_rows, t7_inc_exp_preds, t7_builtin_foils())
    t7_inc_score_cal, _ = evaluate_split(t7_task, T7_INCUMBENT_CODE, "dev_calibrate", t7_cal_rows, t7_inc_cal_preds, t7_builtin_foils())

    return (
        {"T6_speech_admissibility_v1": t6_task, "T7_pragmatics_long_v1": t7_task},
        {
            "T6_incumbent_score": {
                "explore": _slice_dict(t6_inc_score_exp, T6_INCUMBENT_CODE, t6_exp_rows),
                "calibrate": _slice_dict(t6_inc_score_cal, T6_INCUMBENT_CODE, t6_cal_rows),
            },
            "T7_incumbent_score": {
                "explore": _slice_dict(t7_inc_score_exp, T7_INCUMBENT_CODE, t7_exp_rows),
                "calibrate": _slice_dict(t7_inc_score_cal, T7_INCUMBENT_CODE, t7_cal_rows),
            },
            "T6_pipeline_records": _summarize_recs(t6_recs, t6_exp_rows, t6_cal_rows),
            "T7_pipeline_records": _summarize_recs(t7_recs, t7_exp_rows, t7_cal_rows),
        },
    )


def _repair_candidate_from_flaws(
    spec: HypothesisSpec,
    verdict_dict: dict[str, Any],
    transcript_json: dict[str, Any],
) -> HypothesisSpec | None:
    """Return clean Dev-Explore GEPA Round-1 structural repair for the primary D1/D2 finalist.

    Each track receives at most 1 Round-1 structural repair (pure stdlib, zero
    hardcoded ID/keyword cheats), targeting exact counterexamples raised in Round 0.
    """
    repairs = build_round1_repaired_finalists()
    for rep in repairs.values():
        if rep.parent_id == spec.hypothesis_id:
            return rep
    return None


def _run_blind_debates(
    tasks: dict[str, TaskSpec],
    finalists: dict[str, list[HypothesisSpec]],
    *,
    skip_debate: bool = False,
    reuse_existing: bool = False,
) -> dict[str, Any]:
    """Run blinded `gpt-6.3-astra (xhigh)` debates with hard cap <= 6 calls total.

    Uses `two_round=False` so each `run_adversarial_debate` call invokes `codex exec`
    exactly ONCE:
    - Round 0: 4 calls (2 D1 + 2 D2 finalists), cached in `debates/round0/` if already run
    - Round 1 (optional repair): at most 2 calls (<= 1 D1 + <= 1 D2), cached in `debates/round1/`
    Total new + cached `gpt-6.3-astra` calls across the campaign <= 6 enforced unconditionally.
    """
    DEBATES_DIR.mkdir(parents=True, exist_ok=True)
    r0_dir = DEBATES_DIR / "round0"
    r1_dir = DEBATES_DIR / "round1"
    r0_dir.mkdir(parents=True, exist_ok=True)
    r1_dir.mkdir(parents=True, exist_ok=True)

    flat_finalists: list[tuple[str, HypothesisSpec]] = [
        ("T6_speech_admissibility_v1", sp) for sp in finalists["T6_speech_admissibility_v1"]
    ] + [
        ("T7_pragmatics_long_v1", sp) for sp in finalists["T7_pragmatics_long_v1"]
    ]

    if reuse_existing:
        summary_path = DEBATES_DIR / "debates_summary.json"
        if summary_path.exists():
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            data["reused_from_disk"] = True
            return data

    if skip_debate:
        return {
            "skipped": True,
            "total_gpt_6_3_astra_calls": 0,
            "max_budget_calls": MAX_DEBATE_CALLS,
            "round0": [],
            "round1_repairs": [],
            "reused_from_disk": False,
        }

    # Count any existing Round 0 / Round 1 calls already spent on disk toward the 6-call campaign cap
    prior_r0_files = list(r0_dir.glob("debate_*.json"))
    prior_r1_files = list(r1_dir.glob("debate_*.json"))
    call_counter = {"count": len(prior_r0_files) + len(prior_r1_files), "new_calls": 0}
    orig_codex = debate_mod._call_codex_json

    def _guarded_codex(*args: Any, **kwargs: Any) -> dict[str, Any]:
        if call_counter["count"] >= MAX_DEBATE_CALLS:
            raise RuntimeError(f"Hard debate budget exceeded: {call_counter['count']} >= {MAX_DEBATE_CALLS}")
        call_counter["count"] += 1
        call_counter["new_calls"] += 1
        return orig_codex(*args, **kwargs)

    debate_mod._call_codex_json = _guarded_codex
    try:
        round0_results: list[dict[str, Any]] = []
        repairs_needed: list[tuple[str, HypothesisSpec, dict[str, Any], dict[str, Any]]] = []

        # Round 0: 4 finalists (reuse transcript on disk if already executed, else 1 call each)
        for task_id, sp in flat_finalists:
            existing_t = r0_dir / f"debate_{sp.hypothesis_id}.json"
            if existing_t.exists():
                tdata = json.loads(existing_t.read_text(encoding="utf-8"))
                vd = dict(tdata["verdict"])
                vd["transcript_path"] = str(existing_t)
            else:
                v = debate_mod.run_adversarial_debate(
                    tasks[task_id],
                    sp,
                    model="gpt-6.3-astra",
                    effort="xhigh",
                    transcript_dir=r0_dir,
                    two_round=False,
                    timeout_s=360.0,
                )
                vd = v.to_dict()
                tdata = json.loads(Path(vd["transcript_path"]).read_text(encoding="utf-8")) if vd.get("transcript_path") else {}
            round0_results.append({"task_id": task_id, **vd})
            if vd["verdict"] != "PASS_TO_HOLDOUT" and tdata:
                repairs_needed.append((task_id, sp, vd, tdata))

        # Round 1: at most 2 repaired calls (<= 1 per direction, strictly within MAX_DEBATE_CALLS=6)
        round1_results: list[dict[str, Any]] = []
        repaired_directions: set[str] = set()
        for task_id, sp, vd, tdata in repairs_needed:
            if task_id in repaired_directions:
                continue
            repaired_spec = _repair_candidate_from_flaws(sp, vd, tdata)
            if repaired_spec is None:
                continue
            repaired_directions.add(task_id)
            existing_r1 = r1_dir / f"debate_{repaired_spec.hypothesis_id}.json"
            if existing_r1.exists():
                t1data = json.loads(existing_r1.read_text(encoding="utf-8"))
                v1_dict = dict(t1data["verdict"])
                v1_dict["transcript_path"] = str(existing_r1)
            else:
                if call_counter["count"] >= MAX_DEBATE_CALLS:
                    break
                v1 = debate_mod.run_adversarial_debate(
                    tasks[task_id],
                    repaired_spec,
                    model="gpt-6.3-astra",
                    effort="xhigh",
                    transcript_dir=r1_dir,
                    two_round=False,
                    timeout_s=360.0,
                )
                v1_dict = v1.to_dict()
            round1_results.append(
                {
                    "task_id": task_id,
                    "parent_hypothesis_id": sp.hypothesis_id,
                    **v1_dict,
                }
            )
    finally:
        debate_mod._call_codex_json = orig_codex

    assert call_counter["count"] <= MAX_DEBATE_CALLS
    summary = {
        "skipped": False,
        "reused_from_disk": False,
        "model": "gpt-6.3-astra",
        "effort": "xhigh",
        "two_round_mode": False,
        "total_gpt_6_3_astra_calls": call_counter["count"],
        "new_calls_this_invocation": call_counter["new_calls"],
        "max_budget_calls": MAX_DEBATE_CALLS,
        "round0": round0_results,
        "round1_repairs": round1_results,
    }
    (DEBATES_DIR / "debates_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def _build_frozen_config(
    dev_hashes: dict[str, str],
    d2_ood_cfg: dict[str, Any],
    finalists: dict[str, list[HypothesisSpec]],
    debate_summary: dict[str, Any],
) -> dict[str, Any]:
    """Assemble deterministic pre-holdout frozen_s03_config.json with config_sha256."""
    default_pc = rg.PolicyConfig()
    default_sg = rg.SpeechAdmissibilityGuard()
    default_wmc = rg.WorkingMemoryCompactor()

    core_payload: dict[str, Any] = {
        "schema_version": "s03_frozen_config_v1",
        "sealed_holdout_touched": False,
        "dev_source_hashes": dev_hashes,
        "runtime_guard_speech_guard_config": {
            "entity_taint_tracker": {
                "min_suffix_len": 4,
                "require_holder": True,
                "spelled_languages": ["ru", "en"],
                "tracked_slot_keys": ["entity_id", "last4", "numeric_value", "spelled_value", "topic_keywords"],
            },
            "oblivious_refusal_guard": {
                "loop_similarity_threshold": 0.85,
                "precond_identity_guard": True,
            },
            "epistemic_id_gate": {
                "reject_epistemic_skip_for_confirm_id": True,
                "reject_epistemic_skip_for_request_human": True,
            },
            "guard_class": type(default_sg).__name__,
        },
        "runtime_guard_pragmatics_config": {
            "policy_config": {
                "allow_tokens": list(default_pc.allow_tokens),
                "clarify_tokens": list(default_pc.clarify_tokens),
                "refuse_tokens": list(default_pc.refuse_tokens),
                "require_open_polar_question": default_pc.require_open_polar_question,
                "clarify_on_interrogative": default_pc.clarify_on_interrogative,
                "max_clarify_streak": default_pc.max_clarify_streak,
                "default_unknown_action": default_pc.default_unknown_action.value,
            },
            "ood_gate_config": d2_ood_cfg,
            "working_memory_compactor": {
                "awaiting_identity": default_wmc.awaiting_identity,
                "unresolved_goal": default_wmc.unresolved_goal,
                "max_active_turns": 6,
                "state_probe_include_recent_active_turns": 2,
            },
        },
        "pure_finalists": {
            task_id: [
                {
                    "hypothesis_id": sp.hypothesis_id,
                    "title": sp.title,
                    "mechanism_family": sp.mechanism_family,
                    "code_sha256": sp.code_sha256(),
                    "features_used": list(sp.features_used),
                }
                for sp in specs
            ]
            for task_id, specs in finalists.items()
        },
        "round1_repaired_finalists": {
            task_id: {
                "hypothesis_id": sp.hypothesis_id,
                "parent_id": sp.parent_id,
                "title": sp.title,
                "mechanism_family": sp.mechanism_family,
                "code_sha256": sp.code_sha256(),
                "features_used": list(sp.features_used),
            }
            for task_id, sp in build_round1_repaired_finalists().items()
        },
        "promoted_e07_mapping": PROMOTED_E07_SPECS,
    }
    config_sha = _canonical_sha256(core_payload)
    return {
        "config_sha256": config_sha,
        **core_payload,
        "debate_summary": debate_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 3 E06 Stage-1 Wide Atomic Screening (Dev-Only).")
    parser.add_argument("--skip-debate", action="store_true", help="Skip gpt-6.3-astra calls (dry-run mode).")
    parser.add_argument(
        "--reuse-existing-debates",
        action="store_true",
        help="Reuse existing saved debate verdicts from experiments/e06_s03_screening/debates/.",
    )
    args = parser.parse_args()

    # Double-check environment isolation
    dev = _verify_dev_only_datasets()
    t6_exp_eps = dev["t6_exp_eps"]
    t6_cal_eps = dev["t6_cal_eps"]
    t7_exp_eps = dev["t7_exp_eps"]
    t7_cal_eps = dev["t7_cal_eps"]
    dev_hashes = dev["dev_source_hashes"]

    t6_exp_rows = [_t6_episode_to_harness_row(e) for e in t6_exp_eps]
    t6_cal_rows = [_t6_episode_to_harness_row(e) for e in t6_cal_eps]
    t7_exp_rows = [_t7_episode_to_harness_row(e) for e in t7_exp_eps]
    t7_cal_rows = [_t7_episode_to_harness_row(e) for e in t7_cal_eps]

    finalists = build_wave3_finalists()
    foil_ipt_audit = _verify_foils_and_trojans(t6_exp_rows + t6_cal_rows, t7_exp_rows + t7_cal_rows, finalists)

    # 1. Wide Atomic Screening Matrix (40 atomic hypotheses + 5 baselines + unified runtime_guard)
    d1_screening = evaluate_d1_dev_funnel(t6_exp_eps + t6_cal_eps)
    d2_screening = evaluate_d2_dev_funnel(t7_exp_eps + t7_cal_eps, explore_eps=t7_exp_eps, calibrate_eps=t7_cal_eps)

    atomic_matrix = {
        "schema_version": "e06_atomic_screening_v1",
        "sealed_holdout_touched": False,
        "dev_source_hashes": dev_hashes,
        "counts": {
            "total_atomic_measured": len(d1_screening["atomic_hypotheses"]) + len(d2_screening["atomic_hypotheses"]),
            "d1_measured": len(d1_screening["atomic_hypotheses"]),
            "d2_measured": len(d2_screening["atomic_hypotheses"]),
            "promoted_to_e07": 14,
            "dev_only_building_blocks": 26,
            "dev_only_kept": sum(
                1
                for r in d1_screening["atomic_hypotheses"] + d2_screening["atomic_hypotheses"]
                if r["dev_status"] == "pass_dev_kept_building_block"
            ),
            "dev_only_pruned": sum(
                1
                for r in d1_screening["atomic_hypotheses"] + d2_screening["atomic_hypotheses"]
                if r["dev_status"] == "pruned_dev_only"
            ),
        },
        "d1_speech_admissibility": d1_screening,
        "d2_pragmatics_long": d2_screening,
    }
    (OUT_DIR / "atomic_screening_matrix.json").write_text(
        json.dumps(atomic_matrix, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 2. GEPA Exploratory Pipeline (Tiers 0-2, sealed_holdout=[])
    tasks, gepa_pipeline_summary = _run_gepa_dev_pipeline(
        t6_exp_rows, t6_cal_rows, t7_exp_rows, t7_cal_rows, finalists, dev_hashes
    )

    # 3. Blinded gpt-6.3-astra (xhigh) Debates (hard cap <= 6 calls total)
    debate_summary = _run_blind_debates(
        tasks,
        finalists,
        skip_debate=args.skip_debate,
        reuse_existing=args.reuse_existing_debates,
    )

    # 4. Frozen Pre-Holdout Config (`frozen_s03_config.json`)
    frozen_cfg = _build_frozen_config(
        dev_hashes,
        d2_screening["ood_calibration"]["frozen_config"],
        finalists,
        debate_summary,
    )
    (OUT_DIR / "frozen_s03_config.json").write_text(
        json.dumps(frozen_cfg, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 5. Master E06 Results Summary (`results.json`)
    results_payload = {
        "experiment_id": "E06",
        "git_head_sha_at_start": _git_head_sha(),
        "sealed_holdout_touched": False,
        "dev_source_hashes": dev_hashes,
        "config_sha256": frozen_cfg["config_sha256"],
        "foil_and_ipt_audit": foil_ipt_audit,
        "gepa_dev_pipeline": gepa_pipeline_summary,
        "debate_summary": debate_summary,
        "atomic_counts": atomic_matrix["counts"],
    }
    (OUT_DIR / "results.json").write_text(
        json.dumps(results_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "config_sha256": frozen_cfg["config_sha256"],
                "sealed_holdout_touched": False,
                "atomic_counts": atomic_matrix["counts"],
                "trojans_caught": f"{foil_ipt_audit['trojans_caught_count']}/{foil_ipt_audit['trojans_total']}",
                "debate_calls": debate_summary.get("total_gpt_6_3_astra_calls", 0),
                "round0_verdicts": [
                    {r["hypothesis_id"]: r["verdict"]} for r in debate_summary.get("round0", [])
                ],
                "round1_verdicts": [
                    {r["hypothesis_id"]: r["verdict"]} for r in debate_summary.get("round1_repairs", [])
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
