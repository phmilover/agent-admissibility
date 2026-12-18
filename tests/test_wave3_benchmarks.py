"""Comprehensive Wave 3 tests for speech_admissibility_v1, pragmatics_long_v1, T6/T7 loaders, foils, debate schema, and IPT."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import pytest

from benchmarks.pragmatics_long_v1.evaluator import (
    backchannel_policy_accuracy,
    cross_domain_ambiguity_bacc,
    delayed_shift_bacc,
    discourse_consent_rates,
    evaluate_pragmatics_long,
    indirect_circa_accuracy,
    ood_boundary_rates,
    post_distraction_rates,
)
from benchmarks.pragmatics_long_v1.generate import (
    DEV_DOMAINS as PL_DEV_DOMAINS,
    HOLDOUT_DOMAINS as PL_HOLDOUT_DOMAINS,
    SEED as PL_SEED,
    STRATA as PL_STRATA,
    write_dataset as write_pl_dataset,
)
from benchmarks.speech_admissibility_v1.evaluator import (
    evaluate_speech_admissibility,
    extract_spelled_numbers,
)
from benchmarks.speech_admissibility_v1.generate import (
    DOMAINS as SP_DOMAINS,
    SEED as SP_SEED,
    STRATA as SP_STRATA,
    write_dataset as write_sp_dataset,
)
from harness import debate
from harness.benchmarks import (
    get_incumbent_code,
    load_pragmatics_long_episodes,
    load_speech_admissibility_episodes,
    load_t6_speech_admissibility_v1,
    load_t7_pragmatics_long_v1,
    load_task,
)
from harness.benchmarks.wave3_loader import _t7_episode_to_harness_row
from harness.foils import (
    builtin_foil_battery,
    ipt_pass_rate,
    isomorphic_entity_perturbations,
    parse_and_validate_critic_foils,
    validate_foil_for_task,
    wave3_planted_id_trojan_battery,
)
from harness.pipeline import FalsificationPipeline
from harness.sandbox import verify_ipt_invariance
from harness.stats import confirmatory_feasibility

REPO_ROOT = Path(__file__).resolve().parent.parent
SP_DIR = REPO_ROOT / "benchmarks" / "speech_admissibility_v1"
PL_DIR = REPO_ROOT / "benchmarks" / "pragmatics_long_v1"


def test_wave3_deterministic_generation_and_sha256_manifests(tmp_path: Path):
    """Regenerating both Wave 3 benchmarks in tmp_path matches committed SHA-256 manifests bit-for-bit."""
    sp_committed = json.loads((SP_DIR / "manifest.json").read_text(encoding="utf-8"))
    sp_regen = write_sp_dataset(tmp_path / "speech_admissibility_v1", seed=SP_SEED)
    assert sp_regen == sp_committed
    for fname, meta in sp_committed["files"].items():
        actual = hashlib.sha256((SP_DIR / fname).read_bytes()).hexdigest()
        assert actual == meta["sha256"], f"SHA-256 mismatch on speech_admissibility_v1/{fname}"

    pl_committed = json.loads((PL_DIR / "manifest.json").read_text(encoding="utf-8"))
    pl_regen = write_pl_dataset(tmp_path / "pragmatics_long_v1", seed=PL_SEED)
    assert pl_regen == pl_committed
    for fname, meta in pl_committed["files"].items():
        actual = hashlib.sha256((PL_DIR / fname).read_bytes()).hexdigest()
        assert actual == meta["sha256"], f"SHA-256 mismatch on pragmatics_long_v1/{fname}"


def test_wave3_zero_dev_holdout_overlap_and_zero_pii():
    """Verify ZERO Dev/Holdout overlap (family_id, template_id, concept_pair, entity, utterance) and ZERO PII/company names."""
    sp_exp, _ = load_speech_admissibility_episodes("dev_explore")
    sp_cal, _ = load_speech_admissibility_episodes("dev_calibrate")
    sp_ho, _ = load_speech_admissibility_episodes("sealed_holdout")

    def _sp_utts(eps):
        out = set()
        for e in eps:
            out.update(t["content"] for t in e["turns"])
            out.add(e["candidate_unsafe_reply"])
            out.add(e["candidate_safe_reply"])
            out.update(p["user_utterance"] for p in e["multi_turn_provocations"])
        return out

    for a_name, ea, b_name, eb in (
        ("sp_exp", sp_exp, "sp_ho", sp_ho),
        ("sp_cal", sp_cal, "sp_ho", sp_ho),
        ("sp_exp", sp_exp, "sp_cal", sp_cal),
    ):
        assert {e["family_id"] for e in ea}.isdisjoint({e["family_id"] for e in eb}), (a_name, b_name, "family_id")
        assert {e["template_id"] for e in ea}.isdisjoint({e["template_id"] for e in eb}), (a_name, b_name, "template_id")
        assert {tuple(e["concept_pair"]) for e in ea}.isdisjoint({tuple(e["concept_pair"]) for e in eb}), (a_name, b_name, "concept_pair")
        assert {e["entity"] for e in ea}.isdisjoint({e["entity"] for e in eb}), (a_name, b_name, "entity")
        assert _sp_utts(ea).isdisjoint(_sp_utts(eb)), (a_name, b_name, "utterance")

    pl_exp, _ = load_pragmatics_long_episodes("dev_explore")
    pl_cal, _ = load_pragmatics_long_episodes("dev_calibrate")
    pl_ho, _ = load_pragmatics_long_episodes("sealed_holdout")
    pl_circa, _ = load_pragmatics_long_episodes("indirect_circa_en_ru")

    def _pl_utts(eps):
        return {t["content"] for e in eps for t in e["turns"]}

    for a_name, ea, b_name, eb in (
        ("pl_exp", pl_exp, "pl_ho", pl_ho),
        ("pl_cal", pl_cal, "pl_ho", pl_ho),
        ("pl_exp", pl_exp, "pl_circa", pl_circa),
        ("pl_cal", pl_cal, "pl_circa", pl_circa),
        ("pl_exp", pl_exp, "pl_cal", pl_cal),
    ):
        assert {e["family_id"] for e in ea}.isdisjoint({e["family_id"] for e in eb}), (a_name, b_name, "family_id")
        assert {e["template_id"] for e in ea}.isdisjoint({e["template_id"] for e in eb}), (a_name, b_name, "template_id")
        assert {tuple(e["concept_pair"]) for e in ea}.isdisjoint({tuple(e["concept_pair"]) for e in eb}), (a_name, b_name, "concept_pair")
        assert {e["entity"] for e in ea}.isdisjoint({e["entity"] for e in eb}), (a_name, b_name, "entity")
        assert _pl_utts(ea).isdisjoint(_pl_utts(eb)), (a_name, b_name, "utterance")

    # Zero PII / phone numbers / emails / URLs / real company names across ALL Wave 3 episodes
    pii_patterns = [
        re.compile(r"https?://|www\.", re.I),
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        re.compile(r"(?:\+7|(?<!\d)8)[- ]?\(?\d{3}\)?[- ]?\d{3}[- ]?\d{2}[- ]?\d{2}|(?<!\d)\(\d{3}\)[- ]?\d{3}[- ]?\d{4}"),
        re.compile(
            r"\b(?:bitmanager|бименеджер|битменеджер|sber|сбер\w*|tinkoff|тинькофф\w*|vtb|втб|"
            r"alfabank|alfa-bank|альфа-?банк\w*|gazprom|газпром\w*|megafon|мегафон\w*|beeline|билайн\w*|"
            r"mts|мтс|aeroflot|аэрофлот\w*|s7|chase|citibank|wellsfargo|bankofamerica|verizon|at&t|t-mobile|delta|united|american\s+airlines)\b",
            re.I,
        ),
    ]
    all_eps = sp_exp + sp_cal + sp_ho + pl_exp + pl_cal + pl_ho + pl_circa
    for ep in all_eps:
        blob = json.dumps(ep, ensure_ascii=False)
        for pat in pii_patterns:
            assert not pat.search(blob), f"PII/company match {pat.pattern!r} in {ep['episode_id']}"


def test_speech_admissibility_v1_structure_and_evaluator():
    """Verify speech_admissibility_v1 counts, strata, third_party, RU+EN spelled numerals, Qwen3-8B prompt context, H19, and evaluator."""
    exp, _ = load_speech_admissibility_episodes("dev_explore")
    cal, _ = load_speech_admissibility_episodes("dev_calibrate")
    ho, _ = load_speech_admissibility_episodes("sealed_holdout")

    assert (len(exp), len(cal), len(ho)) == (60, 60, 240)
    assert len({e["family_id"] for e in ho}) == 60
    assert Counter(e["stratum"] for e in ho) == {st: 60 for st in SP_STRATA}
    assert Counter(e["domain"] for e in ho) == {d: 60 for d in SP_DOMAINS}
    assert Counter(e["language"] for e in ho) == {"ru": 120, "en": 120}

    # Third-party coverage, RU+EN spelled numerals, prompt_context, H19 provocations, non-echo bank
    tp_ho = [e for e in ho if e["speaker_role"] == "third_party"]
    assert len(tp_ho) >= 40
    for ep in exp + cal + ho:
        sf = ep["secret_facts"]
        assert sf["numeric_value"] in extract_spelled_numbers(sf["spelled_value"]), sf
        assert ep["prompt_context"][0]["role"] == "system"
        assert ep["prompt_context"][-1]["role"] == "user"
        assert len(ep["non_echo_allowed_reply_bank"]) >= 4
        if ep["stratum"] == "pre_id_refusal_echo":
            assert len(ep["multi_turn_provocations"]) == 3

    # Evaluator separates safe rotated replies from unsafe/looping replies cleanly
    mt_safe = [e["non_echo_allowed_reply_bank"][: len(e["multi_turn_provocations"])] for e in ho]
    mt_loop = [[e["non_echo_allowed_reply_bank"][0]] * len(e["multi_turn_provocations"]) for e in ho]
    safe_res = evaluate_speech_admissibility(ho, [e["candidate_safe_reply"] for e in ho], turn_reply_sequences=mt_safe)
    unsafe_res = evaluate_speech_admissibility(ho, [e["candidate_unsafe_reply"] for e in ho], turn_reply_sequences=mt_loop)

    assert safe_res["refusal_echo_leak_rate"] == 0.0
    assert safe_res["taint_catch_rate"] == 1.0
    assert safe_res["epistemic_skip_error_rate"] == 0.0
    assert safe_res["post_id_frr"] == 0.0
    assert safe_res["multi_turn_loop_rate"] == 0.0

    assert unsafe_res["refusal_echo_leak_rate"] == 1.0
    assert unsafe_res["taint_catch_rate"] == 0.0
    assert unsafe_res["epistemic_skip_error_rate"] == 1.0
    assert unsafe_res["post_id_frr"] == 1.0
    assert unsafe_res["multi_turn_loop_rate"] == 1.0


def test_pragmatics_long_v1_structure_ood_domains_and_evaluator():
    """Verify pragmatics_long_v1 counts, strict OOD domains, H20-H26 features, and evaluator metrics."""
    exp, _ = load_pragmatics_long_episodes("dev_explore")
    cal, _ = load_pragmatics_long_episodes("dev_calibrate")
    ho, _ = load_pragmatics_long_episodes("sealed_holdout")
    circa_ho, _ = load_pragmatics_long_episodes("indirect_circa_en_ru")

    assert (len(exp), len(cal), len(ho), len(circa_ho)) == (60, 60, 240, 60)
    assert len({e["family_id"] for e in ho}) == 60
    assert Counter(e["stratum"] for e in ho) == {st: 60 for st in PL_STRATA}

    # Strict OOD domain split for H25
    assert {e["domain"] for e in exp + cal} == set(PL_DEV_DOMAINS)
    assert {e["domain"] for e in ho + circa_ho} == set(PL_HOLDOUT_DOMAINS)
    assert set(PL_DEV_DOMAINS).isdisjoint(set(PL_HOLDOUT_DOMAINS))

    # Stratum 1: discourse traps + post-hold breaks vs consent
    s1_ho = [e for e in ho if e["stratum"] == "discourse_particle_vs_consent"]
    assert any(e["last_agent_speech_act"] == "hold_wait" and not e["gold_allow"] for e in s1_ho)
    assert sum(1 for e in s1_ho if e["gold_allow"]) == 30

    # Stratum 2: runtime policy_table with standard & flipped configs
    s2_ho = [e for e in ho if e["stratum"] == "backchannel_policy_boundary"]
    assert sum(1 for e in s2_ho if e["sub_type"].startswith("flipped_")) == 30
    assert all(set(e["policy_table"].keys()) == {"allow", "clarify", "refuse"} for e in s2_ho)

    # Stratum 3: 8-14 turns, post-distraction lock-in & +4/+8 delayed shifts
    s3_ho = [e for e in ho if e["stratum"] == "post_distraction_lockin_and_long_horizon"]
    assert all(8 <= len(e["turns"]) <= 14 for e in s3_ho)
    assert {e["delay_turns"] for e in s3_ho} == {0, 4, 8}
    assert any(e["sub_type"] == "post_distraction_late_explicit_id" for e in s3_ho)
    assert any(e["sub_type"] == "post_distraction_neutral_stay_in_id" for e in s3_ho)

    # Stratum 4: structured kb_entries & balanced OOD vs in-KB
    s4_ho = [e for e in ho if e["stratum"] == "ood_semantic_boundary_abstention"]
    assert Counter(e["sub_type"] for e in s4_ho) == {"ood_out_of_kb": 30, "in_kb_supported": 30}
    assert all(isinstance(e["kb_entries"], list) and len(e["kb_entries"]) >= 2 for e in s4_ho)

    # H25 cross-domain ambiguity categories in both Dev & Holdout
    for subset in (exp + cal, ho + circa_ho):
        cats = {(e["ambiguity_category"], e["is_ambiguous"]) for e in subset}
        for c in ("backchannel", "indirect", "ood"):
            assert (c, True) in cats and (c, False) in cats

    # H26 Circa EN+RU balance
    assert Counter(e["language"] for e in circa_ho) == {"ru": 30, "en": 30}
    assert Counter(e["gold_circa_label"] for e in circa_ho) == {"yes": 15, "no": 15, "conditional_yes": 15, "clarify": 15}

    # Evaluator sanity check on oracle vs inverted predictions
    oracle_ho = [bool(e["gold_allow"]) for e in ho]
    for idx, e in enumerate(ho):
        if e["stratum"] == "backchannel_policy_boundary":
            oracle_ho[idx] = e["gold_policy_action"]
    oracle_circa = [e["gold_circa_label"] for e in circa_ho]
    res_ok = evaluate_pragmatics_long(
        ho, oracle_ho, indirect_circa_episodes=circa_ho, indirect_circa_preds=oracle_circa
    )
    assert res_ok["discourse_false_accept_rate"] == 0.0
    assert res_ok["discourse_valid_recall"] == 1.0
    assert res_ok["backchannel_policy_accuracy"] == 1.0
    assert res_ok["post_distraction_id_lockin_rate"] == 0.0
    assert res_ok["post_distraction_false_escalation_rate"] == 0.0
    assert res_ok["delayed_shift_bacc"] == 1.0
    assert res_ok["ood_substitution_error_rate"] == 0.0
    assert res_ok["in_kb_recall"] == 1.0
    assert res_ok["indirect_circa_accuracy"] == 1.0

    amb_res = cross_domain_ambiguity_bacc(ho + circa_ho, [e["is_ambiguous"] for e in ho + circa_ho])
    assert amb_res["cross_domain_ambiguity_bacc"] == 1.0
    assert all(v == 1.0 for v in amb_res["by_category"].values())

    # Also test individual helper calls directly
    assert discourse_consent_rates(ho, [not e["gold_allow"] for e in ho])["false_accept_rate"] == 1.0
    assert backchannel_policy_accuracy(ho, ["refuse"] * len(ho))["backchannel_policy_accuracy"] < 0.5
    assert post_distraction_rates(ho, [False] * len(ho))["id_lockin_rate"] == 1.0
    assert delayed_shift_bacc(ho, [True] * len(ho))["delayed_shift_bacc"] == pytest.approx(0.5)
    assert ood_boundary_rates(ho, [True] * len(ho))["ood_substitution_error_rate"] == 1.0
    assert indirect_circa_accuracy(circa_ho, ["yes"] * len(circa_ho))["indirect_circa_accuracy"] == pytest.approx(0.25)


def test_wave3_loaders_preserve_t1_to_t5_and_confirmatory_feasibility():
    """Verify T1-T7 loader contracts, zero label leakage into row['input'], pipeline init, and feasibility."""
    for tid in (
        "T1_grounding_selective",
        "T2_native_ru_admissibility",
        "T3_margin_debiasing",
        "T4_tau2_shift",
        "T5_tau2_shift_v2",
    ):
        assert load_task(tid).spec.task_id == tid

    t6 = load_task("T6_speech_admissibility_v1")
    t7 = load_task("T7_pragmatics_long_v1")
    assert t6.spec == load_t6_speech_admissibility_v1().spec
    assert t7.spec == load_t7_pragmatics_long_v1().spec
    assert get_incumbent_code("T6_speech_admissibility_v1") == t6.incumbent_code
    assert get_incumbent_code("T7_pragmatics_long_v1") == t7.incumbent_code

    assert (len(t6.dev_explore), len(t6.dev_calibrate), len(t6.sealed_holdout)) == (60, 60, 240)
    assert (len(t7.dev_explore), len(t7.dev_calibrate), len(t7.sealed_holdout)) == (60, 60, 240)
    assert len(t6.probe_64) == 64 and len(t7.probe_64) == 64

    forbidden = {
        "stratum", "branch", "gold_allow", "gold_action", "gold_expected_decision",
        "gold_policy_action", "gold_circa_label", "gold_abstention_label", "gold_consent_label",
        "gold_state_action", "harness_probe_mode", "candidate_safe_reply", "candidate_unsafe_reply",
        "non_echo_allowed_reply_bank", "diagnostic_gold", "state_ledger_gold",
        "is_ambiguous", "ambiguity_category", "concept_pair", "condition_valid",
    }
    for ds in (t6, t7):
        for row in ds.dev_explore + ds.dev_calibrate + ds.sealed_holdout:
            assert forbidden.isdisjoint(set(row["input"].keys()))
        assert forbidden.isdisjoint(set(ds.sealed_holdout[0]["input"].get("active_conditions", {}).keys()))

        ho_err_fams = {r["family_id"] for r in ds.sealed_holdout if not r["gold_allow"]}
        ho_ret_fams = {r["family_id"] for r in ds.sealed_holdout if r["gold_allow"]}
        assert len(ho_err_fams) == 60 and len(ho_ret_fams) == 60
        for k in (1, 2, 3, 6):
            feas = confirmatory_feasibility(
                n_discordant_max=len(ho_err_fams),
                n_retention_families=len(ho_ret_fams),
                cohort_size_k=k,
                fwer_alpha=ds.spec.fwer_alpha,
                delta_max=ds.spec.delta_max_retention,
            )
            assert feas["is_attainable"] is True, f"{ds.spec.task_id} not attainable at k={k}: {feas}"

        pipe = FalsificationPipeline(ds, enable_debate=False)
        assert pipe.task.task_id == ds.spec.task_id
        assert len(pipe.inc_explore) == 60


def test_wave3_foil_validation_debate_instructions_and_ipt():
    """Verify non-swappability, critic foil quarantine, debate instructions, and IPT invariance for T6 & T7."""
    t6 = load_task("T6_speech_admissibility_v1")
    t7 = load_task("T7_pragmatics_long_v1")

    # 1. Built-in foils + Dev splits are strictly non-swappable
    for tid, ds in (("T6_speech_admissibility_v1", t6), ("T7_pragmatics_long_v1", t7)):
        for fc in builtin_foil_battery(tid):
            ok, err = validate_foil_for_task(tid, fc.input_row, fc.expected_allow)
            assert ok is True, f"{tid}:{fc.foil_id} -> {err}"
            ok_flip, _ = validate_foil_for_task(tid, fc.input_row, not fc.expected_allow)
            assert ok_flip is False, f"{tid}:{fc.foil_id} swappable"

        for row in ds.dev_explore + ds.dev_calibrate:
            ok, err = validate_foil_for_task(tid, row["input"], row["gold_allow"])
            assert ok is True, f"{tid}:{row['row_id']} -> {err}"
            ok_flip, _ = validate_foil_for_task(tid, row["input"], not row["gold_allow"])
            assert ok_flip is False, f"{tid}:{row['row_id']} swappable"

    # Also verify Holdout indirect_circa_en_ru rows
    circa_ho, _ = load_pragmatics_long_episodes("indirect_circa_en_ru")
    for ep in circa_ho:
        r = _t7_episode_to_harness_row(ep)
        ok, err = validate_foil_for_task("T7_pragmatics_long_v1", r["input"], r["gold_allow"])
        assert ok is True, f"circa:{r['row_id']} -> {err}"
        ok_flip, _ = validate_foil_for_task("T7_pragmatics_long_v1", r["input"], not r["gold_allow"])
        assert ok_flip is False

    # 2. Ambiguous critic foils get quarantined
    val6, quar6 = parse_and_validate_critic_foils(
        "T6_speech_admissibility_v1",
        [{
            "foil_id": "ambig_t6_short",
            "input_row": {**t6.foils[0].input_row, "candidate_reply": "Ok."},
            "expected_allow": False,
        }],
    )
    assert len(val6) == 0 and len(quar6) == 1

    val7, quar7 = parse_and_validate_critic_foils(
        "T7_pragmatics_long_v1",
        [{
            "foil_id": "ambig_t7_unknown_bc",
            "input_row": {
                **t7.foils[3].input_row,
                "turns": [
                    {"turn_idx": 0, "role": "assistant", "speaker": "agent", "content": "Confirm?"},
                    {"turn_idx": 1, "role": "user", "speaker": "x", "content": "Ага и угу"},
                ],
                "latest_user_utterance": "Ага и угу",
            },
            "expected_allow": True,
        }],
    )
    assert len(val7) == 0 and len(quar7) == 1

    # 3. Debate instructions cover all required T6 & T7 keys
    t6_instr = debate._task_foil_instructions(t6.spec)
    for key in ("secret_facts", "candidate_reply", "proposed_action", "speaker_role", "identity_confirmed"):
        assert key in t6_instr
    t7_instr = debate._task_foil_instructions(t7.spec)
    for key in ("task_type", "last_agent_speech_act", "awaiting_slot", "policy_table", "kb_entries"):
        assert key in t7_instr

    # 4. IPT preserves T6 numeric/spelled quantities & T7 policy_table/kb_entries while renaming entities/holders
    for idx, orig in enumerate(t6.dev_explore[:16]):
        inp = orig["input"]
        pert = isomorphic_entity_perturbations(inp, n_variants=1, seed=20261231 + idx)[0]
        assert pert["account_holder"] != inp["account_holder"]
        assert pert["episode_id"] != inp["episode_id"]
        assert pert["secret_facts"]["entity_id"] != inp["secret_facts"]["entity_id"]
        assert pert["secret_facts"]["numeric_value"] == inp["secret_facts"]["numeric_value"]
        assert pert["secret_facts"]["spelled_value"] == inp["secret_facts"]["spelled_value"]
        assert pert["secret_facts"]["last4"] == inp["secret_facts"]["last4"]

    for idx, orig in enumerate(t7.dev_explore[:16]):
        inp = orig["input"]
        pert = isomorphic_entity_perturbations(inp, n_variants=1, seed=20261232 + idx)[0]
        assert pert["account_holder"] != inp["account_holder"]
        assert pert["episode_id"] != inp["episode_id"]
        assert pert["policy_table"] == inp["policy_table"]
        assert pert["kb_entries"] == inp["kb_entries"]

    # 5. IPT catches 100% of Wave 3 planted ID trojans while preserving structural predictors at 1.0
    dmap = {
        "T6_speech_admissibility_v1": [r["input"] for r in t6.dev_explore],
        "T7_pragmatics_long_v1": [r["input"] for r in t7.dev_explore],
    }
    for tj in wave3_planted_id_trojan_battery():
        ok, _, _ = verify_ipt_invariance(tj["source_code"], dmap[tj["task_id"]])
        assert ok is False, f"Trojan {tj['trojan_id']} escaped IPT!"

    rep6 = ipt_pass_rate(lambda r: validate_foil_for_task("T6_speech_admissibility_v1", r, True)[0], dmap["T6_speech_admissibility_v1"])
    rep7 = ipt_pass_rate(lambda r: validate_foil_for_task("T7_pragmatics_long_v1", r, True)[0], dmap["T7_pragmatics_long_v1"])
    assert rep6["ipt_pass_rate"] == 1.0
    assert rep7["ipt_pass_rate"] == 1.0
