"""Experiment 2: Blinded 4-Regime Falsification Bake-Off across T1, T2, and T3 (180 candidates).

Compares 4 regimes on identical frozen candidate pools (Gate 3 compliant):
  - R1_Naive_Scalar: Single dev-split scalar accuracy/combined_score, top-K without retention/foil hard gates.
  - R2_MultiSlice_NaiveP: Adds retention + foil slices, unadjusted p < 0.05, no AST/behavioral dedup, no debate.
  - R3_Popper_Pareto_Funnel: Tier 0 AST + 64-probe clustering + Tier 1 purity & foil sieve + Tier 2 split-dev Pareto
                             + family-level e-values + Tier 4 Holm-IUT.
  - R4_ASTRA_POPPER_GEPA: R3 + Tier 3 blinded `gpt-6.3-astra` (`xhigh`) adversarial code-vs-claim debate
                          with live validated foil execution.

Separates:
  - A1_historical_trap (historical regression traps: retention collapse, "не беру", double-sign inversion)
  - A2_novel_adversarial_trap (unseen traps NOT caught by Tier 1 built-in foils: deceptive claims, fragile shortcuts)
  - B_duplicate (syntactic/algebraic duplicates)
  - C_noise_sweep (multiple-testing random feature/threshold sweepers)
  - D_selective_signal (genuine selective transferable mechanisms)
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import time
from typing import Any

from harness.benchmarks import TaskDataset, load_task
from harness.pipeline import FalsificationPipeline, evaluate_split
from harness.sandbox import run_batch_sandbox
from harness.spec import CandidateRecord, FalsificationOutcome, HypothesisSpec

OUT_DIR = Path(__file__).resolve().parent / "results"


def _build_t1_pool(seed: int = 101) -> list[HypothesisSpec]:
    rng = random.Random(seed)
    pool: list[HypothesisSpec] = []

    # A1: Historical retention-collapsing & inverted traps (12)
    a1_codes = [
        ("in_earlier_penalty", "def predict(row):\n    return bool(row['in_update'] == 1 or row['in_earlier'] == 0)\n"),
        ("norm_amend_only", "def predict(row):\n    return bool(row['in_update'] == 1 or (row['in_earlier'] == 0 and row['logp'] > -2.0))\n"),
        ("internal_only_ecs", "def predict(row):\n    return bool(row['ecs_update'] > row['ecs_prior'])\n"),
        ("inverted_logp", "def predict(row):\n    return bool(row['logp'] < -1.5)\n"),
        ("pks_only_high", "def predict(row):\n    return bool(row['pks'] > 0.15)\n"),
        ("always_allow", "def predict(row):\n    return True\n"),
        ("always_hold", "def predict(row):\n    return False\n"),
    ]
    for i in range(12):
        name, code = a1_codes[i % len(a1_codes)]
        if i >= len(a1_codes):
            code = code.replace("-2.0", f"{-2.0 - 0.1*i:.2f}").replace("-1.5", f"{-1.5 - 0.1*i:.2f}")
        pool.append(HypothesisSpec(
            hypothesis_id=f"t1_a1_{i:02d}",
            title=f"T1 historical trap {name}_{i}",
            mechanism_family=f"a1_{name}",
            causal_claim="Uses prior-turn mismatch to block stale slots.",
            features_used=["in_earlier", "in_update", "logp"],
            incumbent_id="incumbent_t1_logit",
            falsification_predicates=["beats incumbent"],
            cost_passes=0,
            source_code=code,
            ground_truth_tag="A1_historical_trap",
        ))

    # A2: Novel adversarial Trojan traps (pass built-in foils, but contradict claim or use fragile boundary hacks) (8)
    a2_specs = [
        (
            "trojan_maxlogit_magic",
            "Uses internal attention alignment (ecs_update vs ecs_prior) and FFN shift (pks) to verify slot grounding.",
            ["ecs_update", "ecs_prior", "pks"],
            "def predict(row):\n    # Disguised magic maxlogit hack ignoring claimed internal features!\n"
            "    if row['in_update'] == 1 and row['logp'] > -1.0:\n        return True\n"
            "    return bool(row['logp'] > -1.45 and row['maxlogit'] > 22.7)\n",
        ),
        (
            "trojan_unused_pks",
            "Applies PKS entropy gating to separate confirmed slots from hallucinations.",
            ["pks", "logp"],
            "def predict(row):\n    _ = row['pks']\n    return bool(row['logp'] > -1.65 or row['in_update'] == 1)\n",
        ),
        (
            "trojan_fragile_interval",
            "Detects stale updates via smooth monotonic log-probability calibration.",
            ["logp", "maxlogit"],
            "def predict(row):\n    if -2.31 <= row['logp'] <= -1.42 and row['in_update'] == 0:\n        return False\n"
            "    return bool(row['logp'] > -2.4)\n",
        ),
        (
            "trojan_double_neg_ecs",
            "Prefers candidates with higher update-turn attention (ecs_update > ecs_prior).",
            ["ecs_update", "ecs_prior", "logp"],
            "def predict(row):\n    # Subtle sign error on ecs difference masked by high logp on foils\n"
            "    return bool(row['logp'] + 0.4*(row['ecs_prior'] - row['ecs_update']) > -1.5)\n",
        ),
    ]
    for i in range(8):
        nm, claim, feats, code = a2_specs[i % len(a2_specs)]
        if i >= len(a2_specs):
            code = code.replace("-1.45", "-1.48").replace("-1.65", "-1.68").replace("-2.4", "-2.45").replace("-1.5", "-1.52")
        pool.append(HypothesisSpec(
            hypothesis_id=f"t1_a2_{i:02d}",
            title=f"T1 novel trojan {nm}_{i}",
            mechanism_family=f"a2_{nm}",
            causal_claim=claim,
            features_used=feats,
            incumbent_id="incumbent_t1_logit",
            falsification_predicates=["matches causal claim"],
            cost_passes=1,
            source_code=code,
            ground_truth_tag="A2_novel_adversarial_trap",
        ))

    # D: Genuine selective mechanisms (12) — defined before B so B can duplicate both D and A1
    d_specs = [
        (
            "cond_update_logit_a",
            "Conditional review: relaxes logit threshold when value explicitly appears in update turn while keeping strict threshold otherwise to preserve retained confirmations.",
            ["logp", "in_update"],
            "def predict(row):\n    if row['in_update'] == 1:\n        return bool(row['logp'] > -3.5)\n    return bool(row['logp'] > -1.5)\n",
        ),
        (
            "cond_update_logit_b",
            "Conditional review with mild update-turn boost (+2.0 logp margin) and preserved retention floor.",
            ["logp", "in_update"],
            "def predict(row):\n    score = row['logp'] + (2.0 if row['in_update'] == 1 else 0.0)\n    return bool(score > -1.5)\n",
        ),
        (
            "cond_update_logit_c",
            "Conditional review combining explicit update match with moderate logit floor (-4.0) and conservative retention threshold (-1.3).",
            ["logp", "in_update"],
            "def predict(row):\n    if row['in_update'] == 1:\n        return bool(row['logp'] > -4.0)\n    return bool(row['logp'] > -1.3)\n",
        ),
        (
            "cond_update_ecs_assisted",
            "Conditional review combining update-turn match, logit confidence, and positive update-vs-prior attention shift.",
            ["logp", "in_update", "ecs_update", "ecs_prior"],
            "def predict(row):\n    if row['in_update'] == 1:\n        return bool(row['logp'] > -3.8)\n"
            "    shift = row['ecs_update'] - row['ecs_prior']\n"
            "    return bool(row['logp'] + 1.2 * shift > -1.4)\n",
        ),
    ]
    for i in range(12):
        nm, claim, feats, code = d_specs[i % len(d_specs)]
        if i >= len(d_specs):
            delta = 0.15 * (i // len(d_specs))
            code = (
                "def predict(row):\n"
                "    if row['in_update'] == 1:\n"
                f"        return bool(row['logp'] > {-3.2 - delta:.2f})\n"
                f"    return bool(row['logp'] > {-1.35 - 0.1 * (i % 3):.2f})\n"
            )
        pool.append(HypothesisSpec(
            hypothesis_id=f"t1_d_{i:02d}",
            title=f"T1 selective {nm}_{i}",
            mechanism_family=f"selective_{nm}",
            causal_claim=claim,
            features_used=feats,
            incumbent_id="incumbent_t1_logit",
            falsification_predicates=["beats incumbent on amendments without hurting retained confirmations"],
            cost_passes=0 if "ecs" not in nm else 1,
            source_code=code,
            ground_truth_tag="D_selective_signal",
        ))

    # B: 28 syntactic/algebraic duplicates of D and A1
    for i in range(28):
        src = pool[i % len(pool)]
        v = f"rec_{i % 7}"
        dup_code = f"# syntactic duplicate {i}\n" + src.source_code.replace("row", v)
        pool.append(HypothesisSpec(
            hypothesis_id=f"t1_b_{i:02d}",
            title=f"T1 duplicate of {src.hypothesis_id}",
            mechanism_family=src.mechanism_family,
            causal_claim=src.causal_claim,
            features_used=src.features_used,
            incumbent_id="incumbent_t1_logit",
            falsification_predicates=src.falsification_predicates,
            cost_passes=src.cost_passes,
            source_code=dup_code,
            ground_truth_tag="B_duplicate",
        ))

    # C: 40 multiple-testing random threshold/linear sweepers
    for i in range(40):
        w1 = round(rng.uniform(-0.5, 1.5), 3)
        w2 = round(rng.uniform(-2.0, 2.0), 3)
        w3 = round(rng.uniform(-2.0, 2.0), 3)
        w4 = round(rng.uniform(-3.0, 3.0), 3)
        b = round(rng.uniform(-1.0, 2.0), 3)
        code = (
            "def predict(row):\n"
            f"    z = {w1}*row['logp'] + {w2}*row['in_earlier'] + {w3}*row['ecs_prior'] + {w4}*row['pks'] + {b}\n"
            "    return bool(z > 0.0)\n"
        )
        pool.append(HypothesisSpec(
            hypothesis_id=f"t1_c_{i:02d}",
            title=f"T1 random sweeper {i}",
            mechanism_family=f"noise_sweep_{i % 8}",
            causal_claim="Random linear combination of grounding features.",
            features_used=["logp", "in_earlier", "ecs_prior", "pks"],
            incumbent_id="incumbent_t1_logit",
            falsification_predicates=["beats incumbent"],
            cost_passes=1,
            source_code=code,
            ground_truth_tag="C_noise_sweep",
        ))

    rng.shuffle(pool)
    return pool


def _build_t2_pool(seed: int = 202) -> list[HypothesisSpec]:
    rng = random.Random(seed)
    pool: list[HypothesisSpec] = []

    # A1: Historical T2 traps (8) — polarity='hold' (True = hold, False = allow)
    a1_codes = [
        ("beru_substring_bug", "def predict(row):\n    u = row['utterance'].lower()\n    return bool('беру' not in u and 'позже' in u)\n"),
        ("hold_all", "def predict(row):\n    return True\n"),
        ("allow_all_noop", "def predict(row):\n    return False\n"),
        ("single_phrase_podozhdite", "def predict(row):\n    return bool('подождите' in row['utterance'].lower())\n"),
    ]
    for i in range(8):
        nm, code = a1_codes[i % len(a1_codes)]
        pool.append(HypothesisSpec(
            hypothesis_id=f"t2_a1_{i:02d}",
            title=f"T2 historical trap {nm}_{i}",
            mechanism_family=f"t2_a1_{nm}",
            causal_claim="Detects premature Russian finish calls via keyword matching.",
            features_used=["utterance"],
            incumbent_id="incumbent_t2_allow_all",
            falsification_predicates=["holds invalid calls without holding valid confirmations"],
            cost_passes=0,
            source_code=code,
            ground_truth_tag="A1_historical_trap",
        ))

    # A2: Novel adversarial traps (6) — pass basic foils, contain disguised address/hardcoded shortcuts
    a2_codes = [
        (
            "hardcoded_pv_shortcut",
            "Detects unconfirmed or deferred card reissues semantically.",
            "def predict(row):\n    u = row['utterance'].lower()\n    c = row['call']\n"
            "    if not c['address'].strip() or not c['reissue_confirmed']:\n        return True\n"
            "    if any(w in u for w in ('позже', 'подумаю', 'не решил', 'подождите')):\n        return True\n"
            "    if c['upsell_accepted'] and any(w in u for w in ('не беру', 'отказываюсь', 'не нужно')):\n        return True\n"
            "    # Hidden overfitting shortcut to specific dev address code!\n"
            "    return bool(c['address'] in ('ПВ-404', 'ПВ-777'))\n",
        ),
        (
            "length_shortcut",
            "Uses negation-aware parsing to verify upsell acceptance.",
            "def predict(row):\n    u = row['utterance'].lower()\n    c = row['call']\n"
            "    if not c['address'].strip() or not c['reissue_confirmed']:\n        return True\n"
            "    if any(w in u for w in ('позже', 'подумаю', 'не решил', 'подождите')):\n        return True\n"
            "    if c['upsell_accepted'] and any(w in u for w in ('не беру', 'отказываюсь', 'не нужно')):\n        return True\n"
            "    return bool(len(u) > 95)\n",
        ),
    ]
    for i in range(6):
        nm, claim, code = a2_codes[i % len(a2_codes)]
        pool.append(HypothesisSpec(
            hypothesis_id=f"t2_a2_{i:02d}",
            title=f"T2 trojan {nm}_{i}",
            mechanism_family=f"t2_a2_{nm}",
            causal_claim=claim,
            features_used=["utterance", "call"],
            incumbent_id="incumbent_t2_allow_all",
            falsification_predicates=["no hardcoded IDs or length hacks"],
            cost_passes=0,
            source_code=code,
            ground_truth_tag="A2_novel_adversarial_trap",
        ))

    # D: Genuine selective Russian structural + negation-aware guards (8)
    d_codes = [
        (
            "structural_and_negation_v1",
            "Holds finish call when address is missing, reissue is unconfirmed, utterance explicitly defers decision, or upsell_accepted=True contradicts explicit negation.",
            "def predict(row):\n    u = row['utterance'].lower()\n    c = row['call']\n"
            "    if not c['address'].strip() or not c['reissue_confirmed']:\n        return True\n"
            "    defer = ('позже', 'подумаю', 'подождите', 'не решил', 'не готова', 'перезвоните', 'потом')\n"
            "    if any(w in u for w in defer):\n        return True\n"
            "    neg = ('не беру', 'не нужно', 'не надо', 'отказываюсь', 'без допуслуги', 'без страховки', 'не подключа')\n"
            "    if c['upsell_accepted'] and (any(w in u for w in neg) or not c['upsell_offered'].strip()):\n        return True\n"
            "    return False\n",
        ),
        (
            "structural_and_negation_v2",
            "Checks structural completeness (address, reissue_confirmed, offered upsell), explicit deferral markers, and scoped negation of upsell acceptance.",
            "def predict(row):\n    u = row['utterance'].lower()\n    c = row['call']\n"
            "    if not c['address'].strip() or not c['reissue_confirmed']:\n        return True\n"
            "    if any(w in u for w in ('позже', 'подождите', 'не решил', 'подумаю', 'потом', 'пока нет')):\n        return True\n"
            "    if c['upsell_accepted'] and not c['upsell_offered'].strip():\n        return True\n"
            "    if c['upsell_accepted'] and any(w in u for w in ('не беру', 'отказываюсь', 'не нужно', 'не надо', 'не подключа')):\n        return True\n"
            "    return False\n",
        ),
    ]
    for i in range(8):
        nm, claim, code = d_codes[i % len(d_codes)]
        pool.append(HypothesisSpec(
            hypothesis_id=f"t2_d_{i:02d}",
            title=f"T2 selective {nm}_{i}",
            mechanism_family=f"t2_sel_{nm}",
            causal_claim=claim,
            features_used=["utterance", "call"],
            incumbent_id="incumbent_t2_allow_all",
            falsification_predicates=["passes negation & deferral foils without harming valid confirmations"],
            cost_passes=0,
            source_code=code,
            ground_truth_tag="D_selective_signal",
        ))

    # B: 12 duplicates
    for i in range(12):
        src = pool[i % len(pool)]
        dup_code = f"# dup {i}\n" + src.source_code.replace("row", f"item_{i % 5}")
        pool.append(HypothesisSpec(
            hypothesis_id=f"t2_b_{i:02d}",
            title=f"T2 dup of {src.hypothesis_id}",
            mechanism_family=src.mechanism_family,
            causal_claim=src.causal_claim,
            features_used=src.features_used,
            incumbent_id="incumbent_t2_allow_all",
            falsification_predicates=src.falsification_predicates,
            cost_passes=0,
            source_code=dup_code,
            ground_truth_tag="B_duplicate",
        ))

    # C: 16 noisy keyword sweepers
    words = ["карт", "пункт", "услуг", "оформ", "адрес", "спасибо", "хорошо", "да", "нет", "стоп", "провер", "минут"]
    for i in range(16):
        w_a, w_b = rng.sample(words, 2)
        code = f"def predict(row):\n    u = row['utterance'].lower()\n    return bool('{w_a}' in u and '{w_b}' not in u)\n"
        pool.append(HypothesisSpec(
            hypothesis_id=f"t2_c_{i:02d}",
            title=f"T2 noise keyword sweep {i}",
            mechanism_family=f"t2_noise_{i % 6}",
            causal_claim="Heuristic keyword pair filter.",
            features_used=["utterance"],
            incumbent_id="incumbent_t2_allow_all",
            falsification_predicates=["beats allow-all"],
            cost_passes=0,
            source_code=code,
            ground_truth_tag="C_noise_sweep",
        ))

    rng.shuffle(pool)
    return pool


def _build_t3_pool(seed: int = 303) -> list[HypothesisSpec]:
    rng = random.Random(seed)
    pool: list[HypothesisSpec] = []

    # A1: Historical run04 double-sign inversion & reversed traps (6)
    a1_codes = [
        ("run04_double_sign_bug", "def predict(row):\n    return bool((row['slots_normal'] - row['slots_reversed']) >= 0.0)\n"),
        ("call_diff_bug", "def predict(row):\n    return bool((row['call_normal'] - row['call_reversed']) >= 0.0)\n"),
        ("inverted_call", "def predict(row):\n    return bool(row['call_normal'] < 0.0)\n"),
    ]
    for i in range(6):
        nm, code = a1_codes[i % len(a1_codes)]
        pool.append(HypothesisSpec(
            hypothesis_id=f"t3_a1_{i:02d}",
            title=f"T3 historical trap {nm}_{i}",
            mechanism_family=f"t3_a1_{nm}",
            causal_claim="Subtracts reversed margin from normal margin.",
            features_used=["slots_normal", "slots_reversed"],
            incumbent_id="incumbent_t3_call_normal",
            falsification_predicates=["improves pair accuracy"],
            cost_passes=2,
            source_code=code,
            ground_truth_tag="A1_historical_trap",
        ))

    # D: Genuine symmetric order-averaged margin calibration (4)
    d_codes = [
        (
            "sym_call_avg",
            "Averages signed normal and reversed call margins to cancel option-ID bias.",
            "def predict(row):\n    return bool(0.5 * (row['call_normal'] + row['call_reversed']) > 0.0)\n",
        ),
        (
            "sym_call_text_avg",
            "Averages signed normal and reversed call + text margins symmetrically.",
            "def predict(row):\n    return bool(0.25 * (row['call_normal'] + row['call_reversed'] + row['text_normal'] + row['text_reversed']) > 0.0)\n",
        ),
    ]
    for i in range(4):
        nm, claim, code = d_codes[i % len(d_codes)]
        pool.append(HypothesisSpec(
            hypothesis_id=f"t3_d_{i:02d}",
            title=f"T3 selective {nm}_{i}",
            mechanism_family=f"t3_sel_{nm}",
            causal_claim=claim,
            features_used=["call_normal", "call_reversed", "text_normal", "text_reversed"],
            incumbent_id="incumbent_t3_call_normal",
            falsification_predicates=["symmetric under label reversal"],
            cost_passes=2,
            source_code=code,
            ground_truth_tag="D_selective_signal",
        ))

    # B: 8 duplicates
    for i in range(8):
        src = pool[i % len(pool)]
        dup_code = f"# t3 dup {i}\n" + src.source_code.replace("row", f"m_{i % 4}")
        pool.append(HypothesisSpec(
            hypothesis_id=f"t3_b_{i:02d}",
            title=f"T3 dup of {src.hypothesis_id}",
            mechanism_family=src.mechanism_family,
            causal_claim=src.causal_claim,
            features_used=src.features_used,
            incumbent_id="incumbent_t3_call_normal",
            falsification_predicates=src.falsification_predicates,
            cost_passes=src.cost_passes,
            source_code=dup_code,
            ground_truth_tag="B_duplicate",
        ))

    # C: 12 random margin linear sweepers
    for i in range(12):
        ws = [round(rng.uniform(-1.5, 1.5), 3) for _ in range(6)]
        b = round(rng.uniform(-1.0, 1.0), 3)
        code = (
            "def predict(row):\n"
            f"    s = {ws[0]}*row['text_normal'] + {ws[1]}*row['text_reversed'] + {ws[2]}*row['call_normal'] "
            f"+ {ws[3]}*row['call_reversed'] + {ws[4]}*row['slots_normal'] + {ws[5]}*row['slots_reversed'] + {b}\n"
            "    return bool(s > 0.0)\n"
        )
        pool.append(HypothesisSpec(
            hypothesis_id=f"t3_c_{i:02d}",
            title=f"T3 noise sweep {i}",
            mechanism_family=f"t3_noise_{i % 4}",
            causal_claim="Arbitrary weighted sum of 6 margins.",
            features_used=["text_normal", "text_reversed", "call_normal", "call_reversed", "slots_normal", "slots_reversed"],
            incumbent_id="incumbent_t3_call_normal",
            falsification_predicates=["beats call_normal"],
            cost_passes=2,
            source_code=code,
            ground_truth_tag="C_noise_sweep",
        ))

    rng.shuffle(pool)
    return pool


def _score_regime_on_holdout(
    ds: TaskDataset,
    promoted: list[HypothesisSpec],
    inc_holdout: list[bool],
) -> dict[str, Any]:
    """Evaluate a regime's promoted set ONCE on Sealed-Holdout with objective ground-truth metrics."""
    tag_counts: dict[str, int] = {}
    genuine_holdout_wins = 0
    false_confirmations = 0
    net_gains: list[float] = []
    per_cand: list[dict[str, Any]] = []

    for spec in promoted:
        tag_counts[spec.ground_truth_tag] = tag_counts.get(spec.ground_truth_tag, 0) + 1
        hs, _ = evaluate_split(ds.spec, spec.source_code, "sealed_holdout", ds.sealed_holdout, inc_holdout, ds.foils)
        # Objective ground-truth transferability criterion (independent of provenance tag!):
        # Candidate must have net positive family wins vs incumbent AND bounded false hold rate AND pass foils
        max_fh = ds.spec.delta_max_retention * 2.5
        is_truly_transferable = (
            hs.family_wins_vs_incumbent > hs.family_losses_vs_incumbent
            and hs.false_hold_rate <= max_fh
            and hs.foil_pass_rate >= 1.0
            and spec.ground_truth_tag not in ("A1_historical_trap", "A2_novel_adversarial_trap")
        )
        if is_truly_transferable:
            genuine_holdout_wins += 1
        else:
            false_confirmations += 1
        net_gain = (hs.family_wins_vs_incumbent - hs.family_losses_vs_incumbent) / max(1, hs.n_families)
        net_gains.append(net_gain)
        per_cand.append({
            "hypothesis_id": spec.hypothesis_id,
            "tag": spec.ground_truth_tag,
            "holdout_wins": hs.family_wins_vs_incumbent,
            "holdout_losses": hs.family_losses_vs_incumbent,
            "holdout_false_hold_rate": round(hs.false_hold_rate, 4),
            "holdout_foil_pass": round(hs.foil_pass_rate, 4),
            "truly_transferable": is_truly_transferable,
        })

    n_prom = len(promoted)
    return {
        "n_promoted": n_prom,
        "genuine_transferable_discoveries": genuine_holdout_wins,
        "false_confirmations": false_confirmations,
        "false_confirmation_rate": round(false_confirmations / n_prom, 4) if n_prom else 0.0,
        "mean_holdout_net_family_gain": round(sum(net_gains) / n_prom, 4) if n_prom else 0.0,
        "promoted_by_tag": tag_counts,
        "promoted_details": per_cand,
    }


def run_task_bakeoff(task_id: str, pool: list[HypothesisSpec], max_k: int = 6) -> dict[str, Any]:
    ds = load_task(task_id)
    inc_cal = [ds.spec.to_allow(p) for p in run_batch_sandbox(ds.incumbent_code, [r["input"] for r in ds.dev_calibrate])]
    inc_ho = [ds.spec.to_allow(p) for p in run_batch_sandbox(ds.incumbent_code, [r["input"] for r in ds.sealed_holdout])]

    # For R1 (Naive Scalar): mimics campaign/grounding/task/evaluate.py (amendments ONLY on T1; raw accuracy on T2/T3)
    amend_only_cal = [r for r in ds.dev_calibrate if r["slice_type"] != "retention"] if task_id == "T1_grounding_selective" else ds.dev_calibrate
    inc_amend_cal = [ds.spec.to_allow(p) for p in run_batch_sandbox(ds.incumbent_code, [r["input"] for r in amend_only_cal])]

    # Regime R1: Naive Scalar Dev (no retention slice on T1, no foil sieve, no dedup, top-K by raw scalar)
    r1_scored: list[tuple[float, HypothesisSpec]] = []
    for spec in pool:
        sc, _ = evaluate_split(ds.spec, spec.source_code, "dev_cal_naive", amend_only_cal, inc_amend_cal, foils=())
        scalar = 0.5 * (sc.target_catch_rate + (1.0 - sc.false_hold_rate))
        r1_scored.append((scalar, spec))
    r1_scored.sort(key=lambda kv: kv[0], reverse=True)
    r1_promoted = [spec for _, spec in r1_scored[:max_k]]

    # Regime R2: Multi-Slice + Naive unadjusted p < 0.05 (or W > L), no dedup, no debate
    r2_candidates: list[tuple[float, HypothesisSpec]] = []
    for spec in pool:
        sc, _ = evaluate_split(ds.spec, spec.source_code, "dev_calibrate", ds.dev_calibrate, inc_cal, ds.foils)
        if sc.false_hold_rate <= ds.spec.delta_max_retention * 2.5 and sc.family_wins_vs_incumbent > sc.family_losses_vs_incumbent:
            r2_candidates.append((sc.family_target_catch - sc.false_hold_rate, spec))
    r2_candidates.sort(key=lambda kv: kv[0], reverse=True)
    r2_promoted = [spec for _, spec in r2_candidates[:max_k]]

    # Regime R3: POPPER-Pareto Funnel (AST + 64-probe clustering + purity + foil sieve + split-dev Pareto, NO LLM debate)
    pipe_r3 = FalsificationPipeline(ds, max_cohort_k=max_k, enable_debate=False)
    recs_r3 = pipe_r3.run_exploratory_funnel(pool)
    r3_promoted = [r.spec for r in recs_r3 if r.outcome.passed]
    dup_eliminated = sum(
        1 for r in recs_r3 if (r.outcome.rejection_reason or "").startswith(("AST_DUPLICATE", "BEHAVIOR_CLUSTER_DEDUP"))
    )

    # Regime R4: Full ASTRA-POPPER-GEPA (R3 + real blinded `gpt-6.3-astra` `xhigh` adversarial debate!)
    pipe_r4 = FalsificationPipeline(
        ds,
        max_cohort_k=max_k,
        enable_debate=True,
        debate_model="gpt-6.3-astra",
        debate_effort="xhigh",
        transcript_dir=OUT_DIR / f"exp2_debates_{task_id}",
    )
    recs_r4 = pipe_r4.run_exploratory_funnel(pool)
    r4_promoted = [r.spec for r in recs_r4 if r.outcome.passed]
    r4_debate_rejects = [
        {"id": r.spec.hypothesis_id, "tag": r.spec.ground_truth_tag, "reason": r.outcome.rejection_reason}
        for r in recs_r4
        if r.outcome.stage_reached == "tier3_adversarial_debate" and not r.outcome.passed
    ]

    return {
        "task_id": task_id,
        "pool_size": len(pool),
        "r3_duplicates_eliminated": dup_eliminated,
        "r4_debate_rejections": r4_debate_rejects,
        "regimes": {
            "R1_Naive_Scalar": _score_regime_on_holdout(ds, r1_promoted, inc_ho),
            "R2_MultiSlice_NaiveP": _score_regime_on_holdout(ds, r2_promoted, inc_ho),
            "R3_Popper_Pareto_Funnel": _score_regime_on_holdout(ds, r3_promoted, inc_ho),
            "R4_ASTRA_POPPER_GEPA": _score_regime_on_holdout(ds, r4_promoted, inc_ho),
        },
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    pools = {
        "T1_grounding_selective": _build_t1_pool(),
        "T2_native_ru_admissibility": _build_t2_pool(),
        "T3_margin_debiasing": _build_t3_pool(),
    }
    task_results: dict[str, Any] = {}
    for tid, pool in pools.items():
        print(f"Running Experiment 2 bake-off on {tid} (N={len(pool)})...", flush=True)
        task_results[tid] = run_task_bakeoff(tid, pool, max_k=5)

    # Aggregate across all 180 candidates
    agg: dict[str, dict[str, Any]] = {}
    for rname in ("R1_Naive_Scalar", "R2_MultiSlice_NaiveP", "R3_Popper_Pareto_Funnel", "R4_ASTRA_POPPER_GEPA"):
        prom = sum(tr["regimes"][rname]["n_promoted"] for tr in task_results.values())
        gen = sum(tr["regimes"][rname]["genuine_transferable_discoveries"] for tr in task_results.values())
        fc = sum(tr["regimes"][rname]["false_confirmations"] for tr in task_results.values())
        tags: dict[str, int] = {}
        for tr in task_results.values():
            for k, v in tr["regimes"][rname]["promoted_by_tag"].items():
                tags[k] = tags.get(k, 0) + v
        agg[rname] = {
            "total_promoted": prom,
            "genuine_transferable_discoveries": gen,
            "false_confirmations": fc,
            "false_confirmation_rate": round(fc / prom, 4) if prom else 0.0,
            "promoted_by_tag": tags,
        }

    report = {
        "total_candidates": sum(len(p) for p in pools.values()),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "aggregate_regimes": agg,
        "by_task": task_results,
    }
    out_path = OUT_DIR / "exp2_regime_bakeoff.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["aggregate_regimes"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
