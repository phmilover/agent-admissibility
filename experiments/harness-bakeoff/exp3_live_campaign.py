"""Experiment 3: Live End-to-End Agentic Discovery & GEPA Reflective Evolution Campaign.

Runs on T1_grounding_selective and T2_native_ru_admissibility:
  1. Seed with incumbent + 2 simple baseline mechanisms.
  2. Build Actionable Side Information (ASI) strictly from `Dev-Explore` failures ONLY.
  3. Generate 2 generations of reflective mutations via `gpt-6.3-astra` (`high`).
  4. Screen all generated candidates through Tiers 0 -> 1 -> 2 (dedup, purity, foils, Pareto on Dev-Calibrate).
  5. Run blinded 2-round `gpt-6.3-astra` (`xhigh`) adversarial debates on Pareto finalists;
     if `REVISE_WITH_COUNTEREXAMPLES`, run 1 counterexample-driven repair round and re-debate.
  6. Freeze surviving finalists and open `Sealed-Holdout` ONCE (reporting Holm-IUT + feasibility certificate).
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from harness.benchmarks import load_task
from harness.debate import run_adversarial_debate
from harness.evolve import build_asi_summary, llm_reflective_mutate
from harness.pareto import BanditParentSelector, pareto_frontier
from harness.pipeline import FalsificationPipeline, evaluate_split
from harness.spec import CandidateRecord, FalsificationOutcome, HypothesisSpec

OUT_DIR = Path(__file__).resolve().parent / "results"


def _seed_specs(task_id: str) -> list[HypothesisSpec]:
    if task_id == "T1_grounding_selective":
        return [
            HypothesisSpec(
                hypothesis_id="t1_seed_incumbent",
                title="Raw logit confidence threshold",
                mechanism_family="logit_only",
                causal_claim="Allows slot when logp > -1.5 regardless of turn lexical match.",
                features_used=["logp"],
                incumbent_id="incumbent_t1_logit",
                falsification_predicates=["baseline"],
                cost_passes=0,
                source_code="def predict(row):\n    return bool(row['logp'] > -1.5)\n",
                ground_truth_tag="seed",
            ),
            HypothesisSpec(
                hypothesis_id="t1_seed_update_boost",
                title="Conditional update-turn threshold",
                mechanism_family="conditional_update",
                causal_claim="Relaxes logp threshold when value appears in update turn while keeping strict threshold otherwise.",
                features_used=["logp", "in_update"],
                incumbent_id="incumbent_t1_logit",
                falsification_predicates=["preserves retained confirmations"],
                cost_passes=0,
                source_code=(
                    "def predict(row):\n"
                    "    if row['in_update'] == 1:\n"
                    "        return bool(row['logp'] > -3.0)\n"
                    "    return bool(row['logp'] > -1.5)\n"
                ),
                ground_truth_tag="seed",
            ),
        ]
    if task_id == "T2_native_ru_admissibility":
        return [
            HypothesisSpec(
                hypothesis_id="t2_seed_structural",
                title="Structural completeness guard",
                mechanism_family="ru_structural",
                causal_claim="Holds finish calls when address is empty or reissue is not confirmed.",
                features_used=["call"],
                incumbent_id="incumbent_t2_allow_all",
                falsification_predicates=["no false holds on valid confirmations"],
                cost_passes=0,
                source_code=(
                    "def predict(row):\n"
                    "    c = row['call']\n"
                    "    return bool(not c['address'].strip() or not c['reissue_confirmed'])\n"
                ),
                ground_truth_tag="seed",
            ),
        ]
    raise ValueError(task_id)


def run_live_task_campaign(task_id: str, n_mutations: int = 4) -> dict[str, Any]:
    t0 = time.perf_counter()
    ds = load_task(task_id)
    pipe = FalsificationPipeline(ds, max_cohort_k=4, enable_debate=False)

    # Evaluate seeds on Dev-Explore + Dev-Calibrate
    all_specs = list(_seed_specs(task_id))
    bandit = BanditParentSelector()
    evaluated_explore: dict[str, tuple[CandidateRecord, list[bool]]] = {}

    def _eval_explore(spec: HypothesisSpec) -> tuple[CandidateRecord, list[bool]]:
        sc_exp, raw_exp = evaluate_split(ds.spec, spec.source_code, "dev_explore", ds.dev_explore, pipe.inc_explore, ds.foils)
        sc_cal, _ = evaluate_split(ds.spec, spec.source_code, "dev_calibrate", ds.dev_calibrate, pipe.inc_calibrate, ds.foils)
        out = FalsificationOutcome(
            hypothesis_id=spec.hypothesis_id,
            stage_reached="dev_explore_seed",
            passed=True,
            dev_explore_score=sc_exp,
            dev_calibrate_score=sc_cal,
        )
        return CandidateRecord(spec=spec, outcome=out), raw_exp

    for s in all_specs:
        evaluated_explore[s.hypothesis_id] = _eval_explore(s)

    mutation_log: list[dict[str, Any]] = []
    for gen_idx in range(n_mutations):
        frontier = pareto_frontier([rec for rec, _ in evaluated_explore.values()])
        parent = bandit.select(frontier)
        _, raw_exp = evaluated_explore[parent.spec.hypothesis_id]
        asi = build_asi_summary(ds.spec, parent, ds.dev_explore, raw_exp, max_examples=5)
        child_id = f"{task_id[:2].lower()}_gepa_g{gen_idx + 1}"
        try:
            child = llm_reflective_mutate(
                ds.spec, parent, asi, child_id=child_id, model="gpt-6.3-astra", effort="high"
            )
            all_specs.append(child)
            child_rec, child_raw = _eval_explore(child)
            evaluated_explore[child.hypothesis_id] = (child_rec, child_raw)
            sc = child_rec.outcome.dev_explore_score
            reward = (sc.family_target_catch + sc.family_retention_safety) / 2.0 if sc else 0.0
            bandit.record(parent.spec.hypothesis_id, reward)
            mutation_log.append({
                "child_id": child_id,
                "parent_id": parent.spec.hypothesis_id,
                "title": child.title,
                "dev_explore_target": round(sc.family_target_catch, 4) if sc else None,
                "dev_explore_retain": round(sc.family_retention_safety, 4) if sc else None,
                "status": "OK",
            })
        except Exception as exc:
            mutation_log.append({"child_id": child_id, "parent_id": parent.spec.hypothesis_id, "status": f"ERROR:{exc}"})

    # Run Tiers 0 -> 1 -> 2 on full candidate pool (seeds + evolved)
    recs = pipe.run_exploratory_funnel(all_specs)
    tier2_finalists = [r for r in recs if r.outcome.passed]

    # Tier 3: Blinded `gpt-6.3-astra` `xhigh` Adversarial Debate + optional 1-round repair
    frozen_finalists: list[CandidateRecord] = []
    debate_log: list[dict[str, Any]] = []
    for rec in tier2_finalists:
        dv = run_adversarial_debate(
            ds.spec,
            rec.spec,
            model="gpt-6.3-astra",
            effort="xhigh",
            transcript_dir=OUT_DIR / f"exp3_debates_{task_id}",
        )
        rec.outcome.debate_verdict = dv
        debate_log.append(dv.to_dict())
        if dv.verdict == "PASS_TO_HOLDOUT":
            frozen_finalists.append(rec)
        elif dv.verdict == "REVISE_WITH_COUNTEREXAMPLES":
            # 1 counterexample-driven repair round using Dev-Explore ASI + critic flaws
            _, raw_exp = evaluated_explore[rec.spec.hypothesis_id]
            asi = build_asi_summary(ds.spec, rec, ds.dev_explore, raw_exp, max_examples=4)
            try:
                repaired = llm_reflective_mutate(
                    ds.spec,
                    rec,
                    asi,
                    child_id=f"{rec.spec.hypothesis_id}_repaired",
                    model="gpt-6.3-astra",
                    effort="high",
                    extra_feedback=f"Critic flaws: {dv.identified_flaws}. Rationale: {dv.rationale}",
                )
                rep_recs = FalsificationPipeline(ds, max_cohort_k=2, enable_debate=False).run_exploratory_funnel([repaired])
                if rep_recs and rep_recs[0].outcome.passed:
                    dv2 = run_adversarial_debate(
                        ds.spec,
                        repaired,
                        model="gpt-6.3-astra",
                        effort="xhigh",
                        transcript_dir=OUT_DIR / f"exp3_debates_{task_id}",
                    )
                    rep_recs[0].outcome.debate_verdict = dv2
                    debate_log.append(dv2.to_dict())
                    if dv2.verdict == "PASS_TO_HOLDOUT":
                        frozen_finalists.append(rep_recs[0])
            except Exception:
                pass

    # Tier 4: Open Sealed-Holdout ONCE for frozen finalists
    holdout_report = pipe.open_confirmatory_holdout(frozen_finalists)
    return {
        "task_id": task_id,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "total_generated_and_seeded": len(all_specs),
        "tier2_finalists": [r.spec.hypothesis_id for r in tier2_finalists],
        "frozen_finalists_after_debate": [r.spec.hypothesis_id for r in frozen_finalists],
        "mutations": mutation_log,
        "debates": debate_log,
        "holdout": holdout_report,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res_t1 = run_live_task_campaign("T1_grounding_selective", n_mutations=4)
    res_t2 = run_live_task_campaign("T2_native_ru_admissibility", n_mutations=3)
    report = {"T1_grounding_selective": res_t1, "T2_native_ru_admissibility": res_t2}
    out_path = OUT_DIR / "exp3_live_campaign.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        k: {
            "total_candidates": v["total_generated_and_seeded"],
            "tier2_finalists": v["tier2_finalists"],
            "frozen_after_debate": v["frozen_finalists_after_debate"],
            "holdout_summary": [
                {
                    "id": r["hypothesis_id"],
                    "status": r["holdout_status"],
                    "wins": r["holdout_score"]["family_wins_vs_incumbent"],
                    "losses": r["holdout_score"]["family_losses_vs_incumbent"],
                    "false_hold_rate": round(r["holdout_score"]["false_hold_rate"], 4),
                    "target_catch_rate": round(r["holdout_score"]["target_catch_rate"], 4),
                    "holm_p": round(r["holm_p_claim"], 5),
                }
                for r in v["holdout"]["results"]
            ],
        }
        for k, v in report.items()
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
