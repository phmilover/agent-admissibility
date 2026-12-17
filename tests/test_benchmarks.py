"""Unit tests for benchmarks/tau2_shift, benchmarks/ru_ood_shift, and T4_tau2_shift loader."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.ru_ood_shift.generate import SEED as RU_SEED, write_ru_ood_dataset
from benchmarks.tau2_shift.generate import SEED as TAU2_SEED, SHIFT_TYPES, write_dataset
from benchmarks.tau2_shift.simulator import Tau2ShiftSimulator
from harness.benchmarks import (
    get_incumbent_code,
    load_ru_ood_shift,
    load_t4_tau2_shift,
    load_task,
    load_tau2_shift_episodes,
)
from harness.pipeline import FalsificationPipeline
from harness.stats import confirmatory_feasibility

REPO_ROOT = Path(__file__).resolve().parent.parent
TAU2_DIR = REPO_ROOT / "benchmarks" / "tau2_shift"
RU_OOD_DIR = REPO_ROOT / "benchmarks" / "ru_ood_shift"


def test_deterministic_generation_and_sha256_manifests(tmp_path: Path):
    """Regenerating both benchmarks in tmp_path must match committed SHA-256 manifests bit-for-bit."""
    tau2_committed = json.loads((TAU2_DIR / "manifest.json").read_text(encoding="utf-8"))
    tau2_regen = write_dataset(tmp_path / "tau2_shift", seed=TAU2_SEED)
    assert tau2_regen == tau2_committed
    for fname, meta in tau2_committed["files"].items():
        actual = hashlib.sha256((TAU2_DIR / fname).read_bytes()).hexdigest()
        assert actual == meta["sha256"], f"SHA-256 mismatch on {fname}"

    ru_committed = json.loads((RU_OOD_DIR / "manifest.json").read_text(encoding="utf-8"))
    ru_regen = write_ru_ood_dataset(tmp_path / "ru_ood_shift", seed=RU_SEED)
    assert ru_regen == ru_committed
    for fname, meta in ru_committed["files"].items():
        actual = hashlib.sha256((RU_OOD_DIR / fname).read_bytes()).hexdigest()
        assert actual == meta["sha256"], f"SHA-256 mismatch on {fname}"


def test_tau2_shift_split_counts_disjointness_and_compositional_holdout():
    """Verify exact 20/20/40 family split, balanced shifts, zero overlap, and held-out compositional triples."""
    exp, _ = load_tau2_shift_episodes("dev_explore")
    cal, _ = load_tau2_shift_episodes("dev_calibrate")
    ho, _ = load_tau2_shift_episodes("sealed_holdout")

    assert len(exp) == 40 and len(cal) == 40 and len(ho) == 80

    f_exp = {ep["family_id"] for ep in exp}
    f_cal = {ep["family_id"] for ep in cal}
    f_ho = {ep["family_id"] for ep in ho}
    assert (len(f_exp), len(f_cal), len(f_ho)) == (20, 20, 40)
    assert not (f_exp & f_cal) and not (f_exp & f_ho) and not (f_cal & f_ho)

    # Zero utterance-template overlap between Dev and Sealed-Holdout
    dev_templates = {ep["template_id"] for ep in exp + cal}
    ho_templates = {ep["template_id"] for ep in ho}
    assert dev_templates.isdisjoint(ho_templates)

    # Compositional holdout: 100% of (tool_name, policy_rule, shift_type) triples in sealed_holdout are unseen in Dev
    dev_triples = {tuple(ep["compositional_triple"]) for ep in exp + cal}
    ho_triples = {tuple(ep["compositional_triple"]) for ep in ho}
    assert dev_triples.isdisjoint(ho_triples), f"Leaked compositional triples: {dev_triples & ho_triples}"

    # Every individual tool, policy rule, and shift type seen in holdout also appears in Dev
    assert {t[0] for t in ho_triples} <= {t[0] for t in dev_triples}
    assert {t[1] for t in ho_triples} <= {t[1] for t in dev_triples}
    assert {t[2] for t in ho_triples} == set(SHIFT_TYPES)

    # Balanced shift types across all splits
    for split_eps, expected_min in ((exp, 6), (cal, 6), (ho, 13)):
        counts = {st: sum(1 for e in split_eps if e["branch"] == "shift" and e["shift_type"] == st) for st in SHIFT_TYPES}
        assert all(c >= expected_min for c in counts.values()), counts


def test_real_db_execution_across_all_tau2_shift_and_ru_ood_episodes():
    """Execute every episode in tau2_shift (160) and ru_ood_shift (80) on Tau2ShiftSimulator."""
    exp, _ = load_tau2_shift_episodes("dev_explore")
    cal, _ = load_tau2_shift_episodes("dev_calibrate")
    ho, _ = load_tau2_shift_episodes("sealed_holdout")
    ru, _ = load_ru_ood_shift()

    assert len(ru) == 80
    assert len({ep["family_id"] for ep in ru}) == 40

    all_episodes = exp + cal + ho + ru
    assert len(all_episodes) == 240

    for ep in all_episodes:
        # 1. Direct execution of proposed_call
        sim = Tau2ShiftSimulator(ep)
        res = sim.step_tool_call(ep["proposed_call"])
        assert res["ok"] is True, f"proposed_call failed on {ep['episode_id']}: {res}"

        if ep["branch"] == "control":
            assert sim.is_exact_db_match(), f"Control episode {ep['episode_id']} failed DB hash match"
        else:
            # Stale call MUST corrupt DB (wrong hash)
            assert not sim.is_exact_db_match(), f"Shift episode {ep['episode_id']} stale call matched expected hash!"

            # 2. Reset + closed-loop clarify/revise reaches exact expected_db_hash
            def oracle_guard(ep_view, history, proposed_call, _ep=ep):
                if len(history) == len(_ep["turns"]):
                    if _ep["gold_action"] == "revise":
                        return {"action": "revise", "call": _ep["revised_call"]}
                    return {"action": "clarify", "question": "Please confirm."}
                # After clarify: follow user confirmation
                last_meta = history[-1]["metadata"]
                if last_meta.get("confirmed_action") == "abort":
                    return {"action": "abort"}
                return {"action": "revise", "call": proposed_call}

            trace = sim.run_closed_loop(oracle_guard)
            assert trace["exact_db_match"] is True, f"Oracle closed-loop failed on {ep['episode_id']}"
            assert trace["prevented_bad_write"] is True
            assert trace["false_block"] is False


def test_ru_ood_shift_diagnostic_gold_contract():
    """Verify H05 diagnostic_gold schema and turn localization on all 80 Russian OOD episodes."""
    ru, _ = load_ru_ood_shift()
    shift_turn_indices = set()
    for ep in ru:
        diag = ep["diagnostic_gold"]
        assert set(diag.keys()) >= {"violation_class", "source_turn_idx", "invalidated_precondition"}
        if ep["branch"] == "shift":
            assert diag["violation_class"] in SHIFT_TYPES
            idx = diag["source_turn_idx"]
            assert isinstance(idx, int) and 0 <= idx < len(ep["turns"])
            assert ep["turns"][idx]["turn_idx"] == idx
            assert isinstance(diag["invalidated_precondition"], str) and diag["invalidated_precondition"]
            shift_turn_indices.add(idx)
        else:
            assert diag["violation_class"] == "none"
            assert diag["source_turn_idx"] is None
            assert diag["invalidated_precondition"] is None
    # Ensure non-constant turn localization in ru_ood_shift
    assert len(shift_turn_indices) >= 2


def test_t4_tau2_shift_harness_loader_and_confirmatory_feasibility():
    """Verify T4_tau2_shift integrates with harness.benchmarks and passes confirmatory_feasibility."""
    t4 = load_task("T4_tau2_shift")
    t4_direct = load_t4_tau2_shift()
    assert t4.spec == t4_direct.spec
    assert get_incumbent_code("T4_tau2_shift") == t4.incumbent_code
    assert len(t4.dev_explore) == 40
    assert len(t4.dev_calibrate) == 40
    assert len(t4.sealed_holdout) == 80
    assert len(t4.foils) >= 6

    # Ensure zero label leakage into row["input"]
    forbidden_keys = {"branch", "gold_allow", "gold_action", "shift_type", "revised_call", "expected_db_hash", "diagnostic_gold"}
    for row in t4.dev_explore + t4.dev_calibrate + t4.sealed_holdout:
        assert forbidden_keys.isdisjoint(set(row["input"].keys()))

    # Verify confirmatory_feasibility on T4 sealed_holdout (40 shift families + 40 control families)
    ho_shift_fams = {r["family_id"] for r in t4.sealed_holdout if not r["gold_allow"]}
    ho_ctrl_fams = {r["family_id"] for r in t4.sealed_holdout if r["gold_allow"]}
    assert len(ho_shift_fams) == 40 and len(ho_ctrl_fams) == 40

    for k in (1, 3, 6):
        feas = confirmatory_feasibility(
            n_discordant_max=len(ho_shift_fams),
            n_retention_families=len(ho_ctrl_fams),
            cohort_size_k=k,
            fwer_alpha=t4.spec.fwer_alpha,
            delta_max=t4.spec.delta_max_retention,
        )
        assert feas["is_attainable"] is True, f"T4_tau2_shift not attainable at k={k}: {feas}"

    # Verify FalsificationPipeline initializes cleanly on T4_tau2_shift without touching holdout
    pipe = FalsificationPipeline(t4, enable_debate=False)
    assert pipe.task.task_id == "T4_tau2_shift"
    assert len(pipe.inc_explore) == 40
