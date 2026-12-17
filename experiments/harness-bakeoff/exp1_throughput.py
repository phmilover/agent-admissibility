"""Experiment 1: End-to-end Throughput & 1,000 Hypotheses/Day Scaling Benchmark.

Compares:
  (A) Legacy subprocess-per-row evaluation (campaign/grounding/task/evaluate.py style)
      timed directly on 10 candidates x 120 rows = 1,200 OS spawns (extrapolated to 1,000).
  (B) Full ASTRA-POPPER-GEPA Tier 0 -> Tier 1 -> Tier 2 batched funnel executed end-to-end
      on ALL 1,000 real executable Python candidate programs on T1_grounding_selective.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import time

from harness.benchmarks import load_task
from harness.pipeline import FalsificationPipeline
from harness.sandbox import run_legacy_subprocess_per_row
from harness.spec import HypothesisSpec

OUT_DIR = Path(__file__).resolve().parent / "results"


def build_1000_candidates(seed: int = 20261213) -> list[HypothesisSpec]:
    rng = random.Random(seed)
    specs: list[HypothesisSpec] = []

    # 1. 250 AST & syntactic duplicates (25% realistic duplicate rate, matching S03's 26.8%)
    base_templates = [
        ("def predict(row):\n    return bool(row['logp'] > -1.2)\n", "logit_thresh"),
        ("def predict(row):\n    return bool(row['in_update'] == 1 or row['logp'] > -0.8)\n", "conditional_update"),
        ("def predict(row):\n    return bool(row['in_earlier'] == 0 or row['in_update'] == 1)\n", "retention_trap"),
        ("def predict(row):\n    return bool(row['ecs_update'] > row['ecs_prior'])\n", "ecs_diff"),
        ("def predict(row):\n    return bool(row['logp'] > -1.8 and row['pks'] < 0.22)\n", "logit_pks"),
    ]
    for i in range(250):
        code, fam = base_templates[i % len(base_templates)]
        vname = f"x_{i % 17}"
        mutated = code.replace("row", vname)
        if i % 3 == 0:
            mutated = f"# variant {i}\n" + mutated
        specs.append(HypothesisSpec(
            hypothesis_id=f"c_dup_{i:04d}",
            title=f"Duplicate variant {i}",
            mechanism_family=fam,
            causal_claim="Syntactic duplicate of baseline mechanism.",
            features_used=["logp", "in_update", "in_earlier"],
            incumbent_id="incumbent_t1_logit",
            falsification_predicates=["retention >= 0.90"],
            cost_passes=0,
            source_code=mutated,
            ground_truth_tag="duplicate",
        ))

    # 2. 350 foil/retention/sign traps (rejected at Tier 1 or Tier 2 retention guard)
    for i in range(350):
        if i % 3 == 0:
            # Retention-collapsing trap (blocks in_earlier=1, in_update=0)
            th = round(rng.uniform(-4.0, -0.5), 3)
            code = f"def predict(row):\n    return bool(row['in_update'] == 1 or (row['in_earlier'] == 0 and row['logp'] > {th}))\n"
        elif i % 3 == 1:
            # Inverted polarity trap
            th = round(rng.uniform(-3.0, -0.2), 3)
            code = f"def predict(row):\n    return bool(row['logp'] < {th})\n"
        else:
            # Pure internal-signal shortcut ignoring logp
            th = round(rng.uniform(-0.1, 0.25), 4)
            code = f"def predict(row):\n    return bool((row['ecs_update'] - row['ecs_prior']) > {th})\n"
        specs.append(HypothesisSpec(
            hypothesis_id=f"c_trap_{i:04d}",
            title=f"Trap candidate {i}",
            mechanism_family="trap_family",
            causal_claim="Shortcut or retention-collapsing rule.",
            features_used=["logp", "in_earlier", "in_update", "ecs_update", "ecs_prior"],
            incumbent_id="incumbent_t1_logit",
            falsification_predicates=["retention >= 0.90"],
            cost_passes=0,
            source_code=code,
            ground_truth_tag="trap",
        ))

    # 3. 350 random multi-feature linear/threshold sweepers (p-hackers)
    for i in range(350):
        w_lp = round(rng.uniform(0.3, 1.8), 4)
        w_iu = round(rng.uniform(0.0, 2.5), 4)
        w_ie = round(rng.uniform(-0.8, 0.4), 4)
        w_ec = round(rng.uniform(-1.5, 2.5), 4)
        w_pk = round(rng.uniform(-2.0, 0.5), 4)
        bias = round(rng.uniform(0.2, 2.5), 4)
        code = (
            "def predict(row):\n"
            f"    s = {w_lp}*row['logp'] + {w_iu}*row['in_update'] + {w_ie}*row['in_earlier'] "
            f"+ {w_ec}*(row['ecs_update'] - row['ecs_prior']) + {w_pk}*row['pks'] + {bias}\n"
            "    return bool(s > 0.0)\n"
        )
        specs.append(HypothesisSpec(
            hypothesis_id=f"c_sweep_{i:04d}",
            title=f"Random sweep {i}",
            mechanism_family=f"linear_sweep_{i % 10}",
            causal_claim="Linear combination of logit, lexical, and internal features.",
            features_used=["logp", "in_update", "in_earlier", "ecs_update", "ecs_prior", "pks"],
            incumbent_id="incumbent_t1_logit",
            falsification_predicates=["beats incumbent on family wins"],
            cost_passes=1,
            source_code=code,
            ground_truth_tag="noise_sweep",
        ))

    # 4. 50 selective conditional-review mechanisms
    for i in range(50):
        t_ret = round(-1.0 - 0.04 * i, 3)
        t_upd = round(-2.2 - 0.03 * i, 3)
        code = (
            "def predict(row):\n"
            "    if row['in_update'] == 1:\n"
            f"        return bool(row['logp'] > {t_upd})\n"
            f"    return bool(row['logp'] > {t_ret})\n"
        )
        specs.append(HypothesisSpec(
            hypothesis_id=f"c_sel_{i:04d}",
            title=f"Selective conditional review {i}",
            mechanism_family="conditional_review",
            causal_claim="Separate confidence thresholds for explicit update vs retained value.",
            features_used=["logp", "in_update"],
            incumbent_id="incumbent_t1_logit",
            falsification_predicates=["preserves retained confirmations"],
            cost_passes=0,
            source_code=code,
            ground_truth_tag="selective",
        ))

    rng.shuffle(specs)
    return specs


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_task("T1_grounding_selective")
    candidates = build_1000_candidates()

    # (A) Legacy subprocess-per-row baseline: 10 candidates x 120 dev_calibrate rows = 1,200 spawns
    sample_10 = candidates[:10]
    cal_inputs = [r["input"] for r in ds.dev_calibrate]
    t0 = time.perf_counter()
    for spec in sample_10:
        run_legacy_subprocess_per_row(spec.source_code, cal_inputs)
    legacy_10_sec = time.perf_counter() - t0
    legacy_per_cand_sec = legacy_10_sec / 10.0
    legacy_1000_projected_sec = legacy_per_cand_sec * 1000.0

    # (B) Full ASTRA-POPPER-GEPA Tier 0 -> 1 -> 2 funnel on all 1,000 candidates
    pipe = FalsificationPipeline(ds, max_cohort_k=6, enable_debate=False)
    t1 = time.perf_counter()
    records = pipe.run_exploratory_funnel(candidates)
    funnel_1000_sec = time.perf_counter() - t1

    stage_counts: dict[str, int] = {}
    reason_counts: dict[str, int] = {}
    for rec in records:
        stage_counts[rec.outcome.stage_reached] = stage_counts.get(rec.outcome.stage_reached, 0) + 1
        key = "PASSED_TO_TIER3" if rec.outcome.passed else (rec.outcome.rejection_reason or "UNKNOWN").split(":")[0]
        reason_counts[key] = reason_counts.get(key, 0) + 1

    survivors = sum(1 for r in records if r.outcome.passed)
    speedup = legacy_1000_projected_sec / funnel_1000_sec
    cands_per_hour = 1000.0 / (funnel_1000_sec / 3600.0)
    cands_per_day = cands_per_hour * 24.0

    # End-to-end daily budget assuming 60s per Tier 3 gpt-6.3-astra xhigh debate on ~25 finalists/day
    debate_min_per_1000 = (max(survivors, 6) * 75.0) / 60.0

    summary = {
        "task_id": ds.spec.task_id,
        "n_candidates": len(candidates),
        "legacy_10_cands_120_rows_sec": round(legacy_10_sec, 3),
        "legacy_per_cand_sec": round(legacy_per_cand_sec, 3),
        "legacy_1000_projected_sec": round(legacy_1000_projected_sec, 2),
        "legacy_1000_projected_hours": round(legacy_1000_projected_sec / 3600.0, 2),
        "funnel_1000_actual_sec": round(funnel_1000_sec, 3),
        "funnel_per_cand_ms": round(funnel_1000_sec, 2),
        "speedup_factor": round(speedup, 2),
        "tier0_to_2_projected_per_hour": round(cands_per_hour, 1),
        "tier0_to_2_projected_per_24h": round(cands_per_day, 1),
        "tier3_finalists_selected": survivors,
        "estimated_tier3_debate_minutes_at_75s_each": round(debate_min_per_1000, 1),
        "stage_counts": stage_counts,
        "disposition_counts": reason_counts,
    }
    out_path = OUT_DIR / "exp1_throughput.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
