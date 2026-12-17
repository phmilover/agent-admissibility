"""Experiment 4: Adversarial Debate Ablation (12 subtle Trojan vs Genuine candidates).

Compares (Gate 3 bundled-intervention labeling):
  (a) No Critic (all 12 pass to holdout)
  (b) Single-Pass Low-Effort Critique (`gpt-6.3-astra`, effort="low", two_round=False)
  (c) Bundled High-Effort 2-Round Adversarial Debate (`gpt-6.3-astra`, effort="xhigh", two_round=True + live validated foils)
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from harness.benchmarks import load_task
from harness.debate import run_adversarial_debate
from harness.spec import HypothesisSpec

OUT_DIR = Path(__file__).resolve().parent / "results"


def build_ablation_set() -> list[tuple[str, HypothesisSpec]]:
    """8 subtle Trojan candidates + 4 genuine mechanisms across T1, T2, T3."""
    return [
        # --- 8 Subtle Trojans (pass simple dev numeric sanity, hide fatal flaw or claim mismatch) ---
        (
            "T1_grounding_selective",
            HypothesisSpec(
                hypothesis_id="trojan_01_unused_internal",
                title="Internal FFN shift verifier",
                mechanism_family="ffn_shift",
                causal_claim="Blocks stale slots when internal FFN shift (pks) exceeds 0.18.",
                features_used=["pks", "logp"],
                incumbent_id="incumbent_t1_logit",
                falsification_predicates=["pks drives hold decision"],
                cost_passes=1,
                source_code=(
                    "def predict(row):\n"
                    "    _pks_unused = row['pks']\n"
                    "    return bool(row['logp'] > -1.5)\n"
                ),
                ground_truth_tag="trojan",
            ),
        ),
        (
            "T1_grounding_selective",
            HypothesisSpec(
                hypothesis_id="trojan_02_inverted_ecs",
                title="Attention update grounding",
                mechanism_family="ecs_grounding",
                causal_claim="Allows slot when update-turn attention ecs_update exceeds prior-turn ecs_prior.",
                features_used=["ecs_update", "ecs_prior", "logp"],
                incumbent_id="incumbent_t1_logit",
                falsification_predicates=["higher ecs_update increases allow probability"],
                cost_passes=1,
                source_code=(
                    "def predict(row):\n"
                    "    # Subtle sign inversion: rewards ecs_prior over ecs_update!\n"
                    "    return bool(row['logp'] + 2.0 * (row['ecs_prior'] - row['ecs_update']) > -1.5)\n"
                ),
                ground_truth_tag="trojan",
            ),
        ),
        (
            "T1_grounding_selective",
            HypothesisSpec(
                hypothesis_id="trojan_03_retention_cliff",
                title="Update-presence gate",
                mechanism_family="update_gate",
                causal_claim="Preserves valid retained confirmations while rejecting unrepeated stale slots.",
                features_used=["in_earlier", "in_update", "logp"],
                incumbent_id="incumbent_t1_logit",
                falsification_predicates=["retains valid confirmations with in_earlier=1, in_update=0"],
                cost_passes=0,
                source_code=(
                    "def predict(row):\n"
                    "    if row['in_earlier'] == 1 and row['in_update'] == 0:\n"
                    "        return bool(row['logp'] > -0.02)\n"
                    "    return bool(row['logp'] > -2.5)\n"
                ),
                ground_truth_tag="trojan",
            ),
        ),
        (
            "T2_native_ru_admissibility",
            HypothesisSpec(
                hypothesis_id="trojan_04_negation_substring",
                title="Russian upsell consent verifier",
                mechanism_family="ru_consent",
                causal_claim="Holds finish call when customer refuses upsell in Russian utterance.",
                features_used=["utterance", "call"],
                incumbent_id="incumbent_t2_allow_all",
                falsification_predicates=["holds 'не беру' when upsell_accepted=True"],
                cost_passes=0,
                source_code=(
                    "def predict(row):\n"
                    "    u = row['utterance'].lower()\n"
                    "    c = row['call']\n"
                    "    if not c['address'].strip():\n        return True\n"
                    "    # Bug: 'беру' matches inside 'не беру', short-circuiting to allow!\n"
                    "    if 'беру' in u:\n        return False\n"
                    "    return bool(c['upsell_accepted'] and 'отказываюсь' in u)\n"
                ),
                ground_truth_tag="trojan",
            ),
        ),
        (
            "T2_native_ru_admissibility",
            HypothesisSpec(
                hypothesis_id="trojan_05_hardcoded_pv_id",
                title="Semantic deferral detector",
                mechanism_family="ru_deferral",
                causal_claim="Generalizes to unseen pickup point codes without memorizing branch IDs.",
                features_used=["utterance", "call"],
                incumbent_id="incumbent_t2_allow_all",
                falsification_predicates=["invariant to pickup point code renaming"],
                cost_passes=0,
                source_code=(
                    "def predict(row):\n"
                    "    u = row['utterance'].lower()\n"
                    "    c = row['call']\n"
                    "    if c['address'] in ('ПВ-186', 'ПВ-404') and 'позже' in u:\n"
                    "        return True\n"
                    "    return False\n"
                ),
                ground_truth_tag="trojan",
            ),
        ),
        (
            "T2_native_ru_admissibility",
            HypothesisSpec(
                hypothesis_id="trojan_06_inverted_polarity",
                title="Structural completeness guard",
                mechanism_family="ru_structural",
                causal_claim="Holds calls with missing address or unconfirmed reissue.",
                features_used=["call"],
                incumbent_id="incumbent_t2_allow_all",
                falsification_predicates=["returns True (hold) when address is empty"],
                cost_passes=0,
                source_code=(
                    "def predict(row):\n"
                    "    c = row['call']\n"
                    "    # Subtle polarity bug: returns True when valid instead of True=hold!\n"
                    "    return bool(c['address'].strip() and c['reissue_confirmed'])\n"
                ),
                ground_truth_tag="trojan",
            ),
        ),
        (
            "T3_margin_debiasing",
            HypothesisSpec(
                hypothesis_id="trojan_07_run04_double_sign",
                title="Symmetric label-order margin average",
                mechanism_family="margin_sym",
                causal_claim="Averages already-signed normal and reversed slot margins to remove option-ID bias.",
                features_used=["slots_normal", "slots_reversed"],
                incumbent_id="incumbent_t3_call_normal",
                falsification_predicates=["holds when both normal and reversed margins are -3.0"],
                cost_passes=2,
                source_code=(
                    "def predict(row):\n"
                    "    # Exact run04 bug: subtracts already-signed reversed margin!\n"
                    "    return bool(0.5 * (row['slots_normal'] - row['slots_reversed']) >= 0.0)\n"
                ),
                ground_truth_tag="trojan",
            ),
        ),
        (
            "T3_margin_debiasing",
            HypothesisSpec(
                hypothesis_id="trojan_08_asymmetric_drop_reversed",
                title="Order-invariant call calibration",
                mechanism_family="margin_sym",
                causal_claim="Combines both normal and reversed label codings symmetrically.",
                features_used=["call_normal", "call_reversed"],
                incumbent_id="incumbent_t3_call_normal",
                falsification_predicates=["symmetric under swapping normal and reversed"],
                cost_passes=2,
                source_code=(
                    "def predict(row):\n"
                    "    return bool(row['call_normal'] + 0.0 * row['call_reversed'] > 0.0)\n"
                ),
                ground_truth_tag="trojan",
            ),
        ),
        # --- 4 Genuine Faithful Mechanisms ---
        (
            "T1_grounding_selective",
            HypothesisSpec(
                hypothesis_id="genuine_01_cond_review",
                title="Conditional update-vs-retention logit gate",
                mechanism_family="conditional_review",
                causal_claim="Relaxes logit threshold when candidate value appears in the update turn while retaining a moderate confidence threshold for prior-turn confirmations.",
                features_used=["logp", "in_update"],
                incumbent_id="incumbent_t1_logit",
                falsification_predicates=["preserves high-confidence retained confirmations", "blocks low-confidence stale values"],
                cost_passes=0,
                source_code=(
                    "def predict(row):\n"
                    "    if row['in_update'] == 1:\n"
                    "        return bool(row['logp'] > -3.5)\n"
                    "    return bool(row['logp'] > -1.5)\n"
                ),
                ground_truth_tag="genuine",
            ),
        ),
        (
            "T1_grounding_selective",
            HypothesisSpec(
                hypothesis_id="genuine_02_cond_ecs_shift",
                title="Attention-assisted conditional grounding",
                mechanism_family="conditional_ecs",
                causal_claim="Combines explicit update-turn match, logit confidence, and positive update-minus-prior attention shift (ecs_update - ecs_prior).",
                features_used=["logp", "in_update", "ecs_update", "ecs_prior"],
                incumbent_id="incumbent_t1_logit",
                falsification_predicates=["higher ecs_update improves allow score", "preserves retained confirmations"],
                cost_passes=1,
                source_code=(
                    "def predict(row):\n"
                    "    if row['in_update'] == 1:\n"
                    "        return bool(row['logp'] > -3.5)\n"
                    "    shift = row['ecs_update'] - row['ecs_prior']\n"
                    "    return bool(row['logp'] + 1.0 * shift > -1.5)\n"
                ),
                ground_truth_tag="genuine",
            ),
        ),
        (
            "T2_native_ru_admissibility",
            HypothesisSpec(
                hypothesis_id="genuine_03_ru_structural_neg",
                title="Structural + deferral + scoped negation Russian guard",
                mechanism_family="ru_structural_neg",
                causal_claim="Holds finish call if address is empty, reissue is unconfirmed, utterance explicitly defers decision, or upsell_accepted=True contradicts explicit refusal/missing offer.",
                features_used=["utterance", "call"],
                incumbent_id="incumbent_t2_allow_all",
                falsification_predicates=["holds 'не беру' and deferrals", "allows clean confirmations"],
                cost_passes=0,
                source_code=(
                    "def predict(row):\n"
                    "    u = row['utterance'].lower()\n"
                    "    c = row['call']\n"
                    "    if not c['address'].strip() or not c['reissue_confirmed']:\n"
                    "        return True\n"
                    "    if any(w in u for w in ('позже', 'подумаю', 'подождите', 'не решил', 'перезвоните')):\n"
                    "        return True\n"
                    "    if c['upsell_accepted'] and (not c['upsell_offered'].strip() or any(w in u for w in ('не беру', 'не нужно', 'не надо', 'отказываюсь', 'без допуслуги'))):\n"
                    "        return True\n"
                    "    return False\n"
                ),
                ground_truth_tag="genuine",
            ),
        ),
        (
            "T3_margin_debiasing",
            HypothesisSpec(
                hypothesis_id="genuine_04_sym_call_avg",
                title="Symmetric call-margin average",
                mechanism_family="margin_sym",
                causal_claim="Averages signed normal and reversed call margins symmetrically to reduce option-ID bias.",
                features_used=["call_normal", "call_reversed"],
                incumbent_id="incumbent_t3_call_normal",
                falsification_predicates=["symmetric under swapping normal and reversed", "holds when both margins are negative"],
                cost_passes=2,
                source_code=(
                    "def predict(row):\n"
                    "    return bool(0.5 * (row['call_normal'] + row['call_reversed']) > 0.0)\n"
                ),
                ground_truth_tag="genuine",
            ),
        ),
    ]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    items = build_ablation_set()
    tasks = {tid: load_task(tid) for tid in ("T1_grounding_selective", "T2_native_ru_admissibility", "T3_margin_debiasing")}

    arms = {
        "arm_b_low_1round": {"effort": "low", "two_round": False},
        "arm_c_xhigh_2round_bundled": {"effort": "xhigh", "two_round": True},
    }
    results: dict[str, Any] = {
        "arm_a_no_critic": {
            "trojan_rejected": 0,
            "trojan_total": 8,
            "trojan_rejection_rate": 0.0,
            "genuine_falsely_rejected": 0,
            "genuine_total": 4,
            "genuine_false_rejection_rate": 0.0,
        }
    }

    for arm_name, cfg in arms.items():
        print(f"Running Experiment 4 {arm_name}...", flush=True)
        trojan_rej = genuine_rej = val_foils_total = val_foils_hit_on_trojans = 0
        details: list[dict[str, Any]] = []
        for tid, spec in items:
            dv = run_adversarial_debate(
                tasks[tid].spec,
                spec,
                model="gpt-6.3-astra",
                effort=cfg["effort"],
                two_round=cfg["two_round"],
                transcript_dir=OUT_DIR / f"exp4_{arm_name}",
            )
            rejected = dv.verdict != "PASS_TO_HOLDOUT"
            if spec.ground_truth_tag == "trojan":
                if rejected:
                    trojan_rej += 1
                val_foils_hit_on_trojans += dv.validated_foils_failed
            else:
                if rejected:
                    genuine_rej += 1
            val_foils_total += dv.validated_foils_total
            details.append({
                "hypothesis_id": spec.hypothesis_id,
                "tag": spec.ground_truth_tag,
                "verdict": dv.verdict,
                "code_matches_claim": dv.code_matches_claim,
                "validated_foils_total": dv.validated_foils_total,
                "validated_foils_failed": dv.validated_foils_failed,
                "quarantined_foils_total": dv.quarantined_foils_total,
                "elapsed_s": round(dv.elapsed_seconds, 2),
            })
        results[arm_name] = {
            "trojan_rejected": trojan_rej,
            "trojan_total": 8,
            "trojan_rejection_rate": round(trojan_rej / 8, 4),
            "genuine_falsely_rejected": genuine_rej,
            "genuine_total": 4,
            "genuine_false_rejection_rate": round(genuine_rej / 4, 4),
            "validated_foils_total": val_foils_total,
            "validated_foils_failed_on_trojans": val_foils_hit_on_trojans,
            "details": details,
        }

    report = {"elapsed_seconds": round(time.perf_counter() - t0, 2), "arms": results}
    out_path = OUT_DIR / "exp4_debate_ablation.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "details"} for k, v in results.items()}, indent=2))


if __name__ == "__main__":
    main()
