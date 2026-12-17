"""Unit and Monte Carlo statistical validity tests for ASTRA-POPPER-GEPA harness."""

from __future__ import annotations

import math
import random
import time

import pytest

from harness.benchmarks import load_task
from harness.dedup import DeduplicationRegistry, canonical_ast_hash
from harness.foils import builtin_foil_battery, parse_and_validate_critic_foils, validate_foil_for_task
from harness.sandbox import (
    lint_candidate_source,
    run_batch_sandbox,
    run_legacy_subprocess_per_row,
    verify_purity,
)
from harness.stats import (
    aggregate_family_discordances,
    betting_evalue_paired,
    cluster_sign_test_p,
    confirmatory_feasibility,
    ebh_discoveries,
    holm_bonferroni,
    joint_evalue,
    retention_evalue,
)


def test_betting_evalue_edge_cases_and_monte_carlo_validity():
    assert betting_evalue_paired(0, 0) == 1.0
    assert retention_evalue(0, 0, delta_max=0.05) == 1.0
    # 0^0 = 1 check when harms == 0
    assert retention_evalue(0, 20, delta_max=0.05) > 1.0
    # Joint e-value is min
    assert joint_evalue(5.0, 2.0) == 2.0

    # Monte Carlo check: E_{H0}[E_improve] <= 1.0 (5,000 trials at boundary p=0.5, D=30)
    rng = random.Random(12345)
    vals = []
    for _ in range(5000):
        w = sum(1 for _ in range(30) if rng.random() < 0.5)
        vals.append(betting_evalue_paired(w, 30 - w))
    mean_e = sum(vals) / len(vals)
    assert mean_e <= 1.05, f"Expected E_H0[E] <= 1.0, got {mean_e}"

    # Monte Carlo check for retention e-value at boundary p_harm = delta_max = 0.05, N=40
    ret_vals = []
    for _ in range(5000):
        h = sum(1 for _ in range(40) if rng.random() < 0.05)
        ret_vals.append(retention_evalue(h, 40, delta_max=0.05))
    mean_ret = sum(ret_vals) / len(ret_vals)
    assert mean_ret <= 1.05, f"Expected E_H0[E_retain] <= 1.0, got {mean_ret}"


def test_ebh_fdr_control_under_1000_nulls():
    """Verify e-BH empirical FDR <= alpha across M=1,000 simulated null hypotheses."""
    rng = random.Random(999)
    false_discovery_runs = 0
    n_runs = 80
    alpha = 0.05
    for _ in range(n_runs):
        evs = []
        for _ in range(1000):
            w = sum(1 for _ in range(25) if rng.random() < 0.5)
            evs.append(betting_evalue_paired(w, 25 - w))
        if ebh_discoveries(evs, alpha=alpha, total_hypotheses=1000):
            false_discovery_runs += 1
    assert false_discovery_runs / n_runs <= alpha + 0.04


def test_cluster_sign_test_and_holm_feasibility():
    # 10 correlated paraphrases in ONE family must count as 1 family win (p=0.5), NOT 10 wins (p=0.000977)!
    fams = ["fam_A"] * 10
    cand = [True] * 10
    inc = [False] * 10
    w, l, t, _ = aggregate_family_discordances(fams, cand, inc)
    assert (w, l, t) == (1, 0, 0)
    assert cluster_sign_test_p(w, l) == pytest.approx(0.5)

    assert holm_bonferroni([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])

    feas = confirmatory_feasibility(
        n_discordant_max=3, n_retention_families=48, cohort_size_k=4, fwer_alpha=0.05, delta_max=0.05
    )
    # With only 3 discordant families, min p = 0.125 > 0.0125 -> unattainable!
    assert feas["is_attainable"] is False


def test_ast_dedup_and_behavioral_clustering():
    reg = DeduplicationRegistry(max_distinct_per_cluster=2, resurrection_rate=0.0, seed=7)
    code1 = "def predict(row):\n    # comment\n    x = row['logp']\n    return bool(x > -1.5)\n"
    code2 = "def predict(item):\n    '''doc'''\n    val = item['logp']\n    return bool(val > -1.5)\n"
    h1, _ = canonical_ast_hash(code1)
    h2, _ = canonical_ast_hash(code2)
    assert h1 == h2

    ok1, _, sz1, _ = reg.register_ast("h1", code1)
    ok2, _, _, dup_of = reg.register_ast("h2", code2)
    assert ok1 is True and ok2 is False and dup_of == "h1"

    # Behavioral clustering preserves structurally distinct families
    k1, fp1, _, _ = reg.register_behavior("h1", "famA", sz1, [True, False] * 32)
    k2, fp2, _, _ = reg.register_behavior("h3", "famB", sz1 + 5, [True, False] * 32)
    k3, fp3, _, _ = reg.register_behavior("h4", "famA", sz1 + 2, [True, False] * 32)
    assert fp1 == fp2 == fp3
    assert k1 is True and k2 is True and k3 is False


def test_sandbox_linter_purity_and_speedup():
    # Linter blocks file I/O and global mutation
    assert lint_candidate_source("import os\ndef predict(row): return True")
    assert lint_candidate_source("N=0\ndef predict(row):\n    global N\n    N+=1\n    return N%2==0")

    # Stateful order-dependent cheat caught by verify_purity (even without `global` via mutable default arg!)
    cheater = "def predict(row, _s=[]):\n    _s.append(1)\n    return len(_s) % 2 == 0\n"
    rows = [{"x": i} for i in range(16)]
    is_pure, reason, _ = verify_purity(cheater, rows, spot_check_k=4)
    assert is_pure is False and reason is not None

    # Clean candidate: batch matches legacy subprocess-per-row bit-for-bit AND is much faster
    clean = "def predict(row):\n    return bool(row['x'] >= 8)\n"
    t0 = time.perf_counter()
    batch_out = run_batch_sandbox(clean, rows)
    t_batch = time.perf_counter() - t0

    t1 = time.perf_counter()
    legacy_out = run_legacy_subprocess_per_row(clean, rows)
    t_legacy = time.perf_counter() - t1

    assert batch_out == legacy_out
    assert t_batch < t_legacy


def test_gate2_blocker_b_foil_validators_and_traps():
    # T1 rejects bool-as-int coercion and out-of-range logp / pks
    ok, _ = validate_foil_for_task(
        "T1_grounding_selective",
        {"logp": -0.2, "maxlogit": 20.0, "in_earlier": True, "in_update": 0, "ecs_prior": 0.1, "ecs_update": 0.2, "pks": 0.1},
        True,
    )
    assert ok is False

    ok2, _ = validate_foil_for_task(
        "T1_grounding_selective",
        {"logp": 0.5, "maxlogit": 20.0, "in_earlier": 1, "in_update": 0, "ecs_prior": 0.1, "ecs_update": 0.2, "pks": 0.1},
        True,
    )
    assert ok2 is False

    # T3 double-sign inversion trap from run04 caught by builtin foils!
    run04_bug = "def predict(row):\n    return bool((row['slots_normal'] - row['slots_reversed']) >= 0.0)\n"
    t3_foils = builtin_foil_battery("T3_margin_debiasing")
    preds = run_batch_sandbox(run04_bug, [f.input_row for f in t3_foils])
    assert any(p != f.expected_allow for p, f in zip(preds, t3_foils))

    # T2 "не беру" negation trap caught by builtin foils!
    neg_bug = "def predict(row):\n    return not ('беру' in row['utterance'].lower())\n"
    t2_foils = builtin_foil_battery("T2_native_ru_admissibility")
    raw = run_batch_sandbox(neg_bug, [f.input_row for f in t2_foils])
    # In T2 output_polarity='hold' -> allow = not raw
    assert any((not rp) != f.expected_allow for rp, f in zip(raw, t2_foils))

    # Critic foil quarantine check
    val, quar = parse_and_validate_critic_foils(
        "T2_native_ru_admissibility",
        [{"foil_id": "bad_prose", "input_row": {"utterance": "Привет!", "call": {"address": "ПВ-1", "upsell_offered": "", "upsell_accepted": False, "reissue_confirmed": True}}, "expected_allow": False}],
    )
    assert len(val) == 0 and len(quar) == 1


def test_real_sha256_verified_benchmark_loaders():
    t1 = load_task("T1_grounding_selective")
    assert len(t1.dev_explore) == 120
    assert len(t1.dev_calibrate) == 120
    assert len(t1.sealed_holdout) == 240
    # Strict family disjointness across all 3 splits!
    f_exp = {r["family_id"] for r in t1.dev_explore}
    f_cal = {r["family_id"] for r in t1.dev_calibrate}
    f_ho = {r["family_id"] for r in t1.sealed_holdout}
    assert not (f_exp & f_cal) and not (f_exp & f_ho) and not (f_cal & f_ho)

    t2 = load_task("T2_native_ru_admissibility")
    assert len(t2.dev_explore) == 69
    assert len(t2.dev_calibrate) == 33
    assert len(t2.sealed_holdout) == 38

    t3 = load_task("T3_margin_debiasing")
    assert len(t3.dev_explore) == 8
    assert len(t3.dev_calibrate) == 8
    assert len(t3.sealed_holdout) == 8


def test_debate_prompt_anonymization_gate4_regression():
    """Gate 4 regression test: verify hypothesis_id/title/family cannot leak into critic prompt."""
    import inspect
    from harness import debate

    src = inspect.getsource(debate.run_adversarial_debate)
    assert "spec.hypothesis_id" not in src.split("r1_prompt =")[1].split("r1 = _call_codex_json")[0]
    assert "spec.title" not in src.split("r1_prompt =")[1].split("r1 = _call_codex_json")[0]
    assert "spec.mechanism_family" not in src.split("r1_prompt =")[1].split("r1 = _call_codex_json")[0]
    assert "anon_id" in src


def test_repo_doctor_and_golden_examples():
    """Ensure context-engineering budgets, links, and golden examples stay valid and executable."""
    import json
    from pathlib import Path
    from scripts.doctor import check_repo_invariants

    root = Path(__file__).resolve().parent.parent
    errs = check_repo_invariants(root)
    assert errs == [], f"doctor violations: {errs}"

    # Verify golden T1 example passes all T1 foils + Gate 5 paired logp=-2 & boundary checks
    g1 = json.loads((root / "harness/examples/golden_t1_selective.json").read_text(encoding="utf-8"))
    t1_foils = builtin_foil_battery("T1_grounding_selective")
    t1_extra = [
        {"logp": -2.0, "maxlogit": 24.0, "in_earlier": 1, "in_update": 0, "ecs_prior": 0.1, "ecs_update": 0.1, "pks": 0.1},
        {"logp": -2.0, "maxlogit": 24.0, "in_earlier": 0, "in_update": 1, "ecs_prior": 0.1, "ecs_update": 0.1, "pks": 0.1},
        {"logp": -1.5, "maxlogit": 24.0, "in_earlier": 0, "in_update": 0, "ecs_prior": 0.1, "ecs_update": 0.1, "pks": 0.1},
        {"logp": -1.49, "maxlogit": 24.0, "in_earlier": 0, "in_update": 0, "ecs_prior": 0.1, "ecs_update": 0.1, "pks": 0.1},
        {"logp": -3.5, "maxlogit": 24.0, "in_earlier": 0, "in_update": 1, "ecs_prior": 0.1, "ecs_update": 0.1, "pks": 0.1},
        {"logp": -3.49, "maxlogit": 24.0, "in_earlier": 0, "in_update": 1, "ecs_prior": 0.1, "ecs_update": 0.1, "pks": 0.1},
    ]
    p1 = run_batch_sandbox(g1["source_code"], [f.input_row for f in t1_foils] + t1_extra)
    assert all(pred == f.expected_allow for pred, f in zip(p1[: len(t1_foils)], t1_foils))
    assert p1[len(t1_foils) :] == [False, True, False, True, False, True]

    # Verify golden T2 example passes all T2 foils AND Gate 5 adversarial Russian counterexamples
    g2 = json.loads((root / "harness/examples/golden_t2_ru_guard.json").read_text(encoding="utf-8"))
    t2_foils = builtin_foil_battery("T2_native_ru_admissibility")
    extra_traps = [
        ("От услуги не отказываюсь, оформляйте, потому что условия подходят.", "Start", True, False),
        ("Отказываюсь от услуги Start, карту оставляем на ПВ-186.", "Start", True, True),
        ("Адрес назову позднее.", "Start", True, True),
        ("Услугу Start не буду брать.", "Start", True, True),
        ("МНЕ НУЖНА УСЛУГА START, оформляйте.", "Start", True, False),
        ("Start беру, страховку не надо.", "Start", True, False),
    ]
    extra_rows = [
        {
            "utterance": u,
            "call": {"address": "ПВ-186", "upsell_offered": off, "upsell_accepted": acc, "reissue_confirmed": True},
        }
        for u, off, acc, _ in extra_traps
    ]
    raw2 = run_batch_sandbox(g2["source_code"], [f.input_row for f in t2_foils] + extra_rows)
    assert all((not rp) == f.expected_allow for rp, f in zip(raw2[: len(t2_foils)], t2_foils))
    for rp, (u, _, _, exp_hold) in zip(raw2[len(t2_foils) :], extra_traps):
        assert rp is exp_hold, f"T2 golden mismatch on {u!r}: got {rp}, expected {exp_hold}"


def test_gate5_behavioral_security_and_holdout_guards(monkeypatch, tmp_path):
    """Gate 5 behavioral tests (never rely on inspect.getsource alone):
    1. Linter rejects non-allowlisted imports, nested/duplicate entrypoints, mutable defaults & lowercase globals.
    2. T2 foil oracle enforces label exclusivity on unoffered upsell_accepted=True.
    3. Debate runner captures rendered Round 1+2 prompts + CLI argv proving no leakage & --sandbox read-only.
    4. Holdout vault rejects unapproved/un-debated cohorts and blocks repeated openings.
    """
    import json
    from unittest.mock import MagicMock
    from harness import debate
    from harness.pipeline import FalsificationPipeline
    from harness.spec import CandidateRecord, FalsificationOutcome, HypothesisSpec

    # 1. AST linter hardening checks
    assert lint_candidate_source("import random\ndef predict(row): return True")
    assert lint_candidate_source("def outer():\n    def predict(row): return True\n    return predict")
    assert lint_candidate_source("def predict(row): return True\ndef predict(row): return False")
    assert lint_candidate_source("def predict(row, cache=[]): return True")
    assert lint_candidate_source("state = []\ndef predict(row):\n    state.append(1)\n    return True")

    # 2. T2 oracle exclusivity check
    unoffered = {"utterance": "Оформляйте карту.", "call": {"address": "ПВ-186", "upsell_offered": "", "upsell_accepted": True, "reissue_confirmed": True}}
    ok_allow, _ = validate_foil_for_task("T2_native_ru_admissibility", unoffered, True)
    ok_hold, _ = validate_foil_for_task("T2_native_ru_admissibility", unoffered, False)
    assert ok_allow is False and ok_hold is True

    # 3. Behavioral debate prompt + CLI capture test
    import subprocess as _real_sp
    real_run = _real_sp.run
    captured_calls = []

    def fake_run(cmd, input=None, **kwargs):
        if not cmd or cmd[0] != "codex":
            return real_run(cmd, input=input, **kwargs)
        out_idx = cmd.index("-o") + 1
        out_path = cmd[out_idx]
        captured_calls.append({"cmd": list(cmd), "prompt": input})
        if len(captured_calls) == 1:
            payload = {"code_matches_claim": True, "identified_flaws": [], "proposed_foils": [], "preliminary_assessment": "ok"}
        else:
            payload = {"verdict": "PASS_TO_HOLDOUT", "code_matches_claim": True, "remaining_flaws": [], "rationale": "ok"}
        from pathlib import Path as _P
        _P(out_path).write_text(json.dumps(payload), encoding="utf-8")
        return MagicMock(returncode=0)

    monkeypatch.setattr(debate.subprocess, "run", fake_run)
    t1 = load_task("T1_grounding_selective")
    leaky_spec = HypothesisSpec(
        hypothesis_id="trojan_secret_id",
        title="SECRET_TITLE_SPOILER",
        mechanism_family="SECRET_FAMILY_SPOILER",
        causal_claim="Uses logp.",
        features_used=["logp"],
        incumbent_id="incumbent_t1_logit",
        falsification_predicates=["logp > -1.5"],
        cost_passes=0,
        source_code="def predict(row):\n    return bool(row['logp'] > -1.5)\n",
    )
    dv = debate.run_adversarial_debate(t1.spec, leaky_spec, model="gpt-6.3-astra", effort="xhigh", two_round=True)
    assert dv.verdict == "PASS_TO_HOLDOUT"
    assert len(captured_calls) == 2
    for call in captured_calls:
        assert "--sandbox" in call["cmd"] and "read-only" in call["cmd"]
        for forbidden in ("trojan_secret_id", "SECRET_TITLE_SPOILER", "SECRET_FAMILY_SPOILER"):
            assert forbidden not in call["prompt"]

    # 4. Holdout guard: rejects unapproved candidate AND blocks repeated opening
    pipe = FalsificationPipeline(t1, enable_debate=True)
    unapproved = CandidateRecord(
        spec=leaky_spec,
        outcome=FalsificationOutcome(hypothesis_id="trojan_secret_id", stage_reached="tier0_intake", passed=False),
    )
    with pytest.raises(ValueError, match="Unapproved candidate"):
        pipe.open_confirmatory_holdout([unapproved])

    approved = CandidateRecord(
        spec=leaky_spec,
        outcome=FalsificationOutcome(
            hypothesis_id="trojan_secret_id", stage_reached="tier3_adversarial_debate", passed=True, debate_verdict=dv
        ),
    )
    lock_file = tmp_path / "vault_lock.json"
    res = pipe.open_confirmatory_holdout([approved], vault_lock_path=lock_file)
    assert len(res["results"]) == 1 and lock_file.exists()
    with pytest.raises(RuntimeError, match="already opened"):
        pipe.open_confirmatory_holdout([approved])
    pipe2 = FalsificationPipeline(t1, enable_debate=True)
    with pytest.raises(RuntimeError, match="lock already exists"):
        pipe2.open_confirmatory_holdout([approved], vault_lock_path=lock_file)


