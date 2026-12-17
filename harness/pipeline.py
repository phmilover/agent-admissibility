"""End-to-end 5-tier ASTRA-POPPER-GEPA falsification & discovery pipeline."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Sequence

from harness.benchmarks.loaders import TaskDataset
from harness.debate import run_adversarial_debate
from harness.dedup import DeduplicationRegistry
from harness.foils import FoilCase
from harness.pareto import pareto_frontier
from harness.sandbox import lint_candidate_source, run_batch_sandbox, verify_purity
from harness.spec import CandidateRecord, FalsificationOutcome, HypothesisSpec, SliceScore, TaskSpec
from harness.stats import (
    aggregate_family_discordances,
    betting_evalue_paired,
    cluster_sign_test_p,
    confirmatory_feasibility,
    ebh_discoveries,
    holm_bonferroni,
    joint_evalue,
    retention_evalue,
    retention_noninferiority_p,
)


def evaluate_split(
    task: TaskSpec,
    source_code: str,
    split_name: str,
    rows: Sequence[dict[str, Any]],
    incumbent_preds_allow: Sequence[bool],
    foils: Sequence[FoilCase] = (),
) -> tuple[SliceScore, list[bool]]:
    """Run candidate in fast batched sandbox and compute family-level multi-slice metrics."""
    t0 = time.perf_counter()
    raw_preds = run_batch_sandbox(source_code, [r["input"] for r in rows])
    preds_allow = [task.to_allow(p) for p in raw_preds]

    foil_pass_rate = 1.0
    if foils:
        foil_raw = run_batch_sandbox(source_code, [f.input_row for f in foils])
        foil_hits = sum(task.to_allow(rp) == f.expected_allow for rp, f in zip(foil_raw, foils))
        foil_pass_rate = foil_hits / len(foils)
    elapsed = time.perf_counter() - t0

    target_total = target_caught = valid_total = valid_held = 0
    cand_correct: list[bool] = []
    inc_correct: list[bool] = []
    family_ids: list[str] = []

    fam_target: dict[str, list[bool]] = {}
    fam_retain: dict[str, list[bool]] = {}

    for row, pa, ia in zip(rows, preds_allow, incumbent_preds_allow):
        gold = bool(row["gold_allow"])
        fid = row["family_id"]
        family_ids.append(fid)
        cc = pa == gold
        ic = ia == gold
        cand_correct.append(cc)
        inc_correct.append(ic)
        if not gold:
            target_total += 1
            if not pa:
                target_caught += 1
            fam_target.setdefault(fid, []).append(not pa)
        else:
            valid_total += 1
            if not pa:
                valid_held += 1
            fam_retain.setdefault(fid, []).append(pa)

    family_target_catch = (
        sum(sum(v) / len(v) for v in fam_target.values()) / len(fam_target) if fam_target else 1.0
    )
    family_retention_safety = (
        sum(sum(v) / len(v) for v in fam_retain.values()) / len(fam_retain) if fam_retain else 1.0
    )

    wins, losses, ties, _ = aggregate_family_discordances(family_ids, cand_correct, inc_correct)
    # Retention harms at family level (a retention family is harmed if any valid call in it is falsely held)
    ret_fam_harms = sum(1 for vals in fam_retain.values() if not all(vals))
    n_ret_fams = len(fam_retain)

    e_imp = betting_evalue_paired(wins, losses)
    e_ret = retention_evalue(ret_fam_harms, n_ret_fams, delta_max=task.delta_max_retention)
    e_jnt = joint_evalue(e_imp, e_ret)

    p_eff = cluster_sign_test_p(wins, losses)
    p_ret = retention_noninferiority_p(ret_fam_harms, n_ret_fams, delta_max=task.delta_max_retention)
    p_iut = max(p_eff, p_ret)

    score = SliceScore(
        split_name=split_name,
        n_items=len(rows),
        n_families=len(set(family_ids)),
        target_errors_total=target_total,
        target_errors_caught=target_caught,
        valid_calls_total=valid_total,
        valid_calls_held=valid_held,
        family_target_catch=family_target_catch,
        family_retention_safety=family_retention_safety,
        foil_pass_rate=foil_pass_rate,
        family_wins_vs_incumbent=wins,
        family_losses_vs_incumbent=losses,
        family_ties_vs_incumbent=ties,
        e_improve=e_imp,
        e_retain=e_ret,
        e_joint=e_jnt,
        p_efficacy=p_eff,
        p_retention=p_ret,
        p_claim_iut=p_iut,
        eval_seconds=elapsed,
    )
    return score, raw_preds


class FalsificationPipeline:
    """5-Tier ASTRA-POPPER-GEPA Exploratory Funnel + Single-Use Confirmatory Holdout Vault."""

    def __init__(
        self,
        dataset: TaskDataset,
        max_cohort_k: int = 6,
        min_foil_pass_rate: float = 1.0,
        max_retention_harm_rate: float | None = None,
        enable_dedup: bool = True,
        enable_purity_check: bool = True,
        enable_foil_sieve: bool = True,
        enable_debate: bool = False,
        debate_model: str = "gpt-6.3-astra",
        debate_effort: str = "xhigh",
        transcript_dir: Path | None = None,
    ) -> None:
        self.dataset = dataset
        self.task = dataset.spec
        self.max_cohort_k = max_cohort_k
        self.min_foil_pass_rate = min_foil_pass_rate
        self.max_retention_harm_rate = (
            max_retention_harm_rate if max_retention_harm_rate is not None else self.task.delta_max_retention * 2.5
        )
        self.enable_dedup = enable_dedup
        self.enable_purity_check = enable_purity_check
        self.enable_foil_sieve = enable_foil_sieve
        self.enable_debate = enable_debate
        self.debate_model = debate_model
        self.debate_effort = debate_effort
        self.transcript_dir = transcript_dir

        self.dedup = DeduplicationRegistry()
        self._holdout_opened = False
        self._holdout_lock_path: Path | None = None
        # Precompute incumbent unified allow predictions once
        self.inc_explore = [
            self.task.to_allow(p)
            for p in run_batch_sandbox(dataset.incumbent_code, [r["input"] for r in dataset.dev_explore])
        ]
        self.inc_calibrate = [
            self.task.to_allow(p)
            for p in run_batch_sandbox(dataset.incumbent_code, [r["input"] for r in dataset.dev_calibrate])
        ]
        self._inc_holdout: list[bool] | None = None  # Deferred until Tier 4 cohort freeze (Gate 3 fix)

    def run_exploratory_funnel(self, candidates: Sequence[HypothesisSpec]) -> list[CandidateRecord]:
        """Run Tiers 0 -> 1 -> 2 -> 3 (Debate) without touching Sealed-Holdout."""
        records: list[CandidateRecord] = []
        tier2_survivors: list[CandidateRecord] = []

        for spec in candidates:
            outcome = FalsificationOutcome(hypothesis_id=spec.hypothesis_id, stage_reached="tier0_intake", passed=False)

            # Tier 0a: AST Safety Linter
            lint_errs = lint_candidate_source(spec.source_code)
            if lint_errs:
                outcome.rejection_reason = "; ".join(lint_errs)
                records.append(CandidateRecord(spec=spec, outcome=outcome))
                continue

            # Tier 0b: Canonical AST Hard-Dedup
            is_uniq, ahash, asize, dup_of = self.dedup.register_ast(spec.hypothesis_id, spec.source_code)
            outcome.ast_hash = ahash
            if self.enable_dedup and not is_uniq:
                outcome.rejection_reason = f"AST_DUPLICATE_OF:{dup_of}"
                records.append(CandidateRecord(spec=spec, outcome=outcome))
                continue

            # Tier 1a: Purity Check (2-seed permutation + differential fresh-process spot-check)
            outcome.stage_reached = "tier1_purity_and_foils"
            try:
                if self.enable_purity_check:
                    is_pure, purity_err, probe_preds = verify_purity(spec.source_code, self.dataset.probe_64, spot_check_k=6)
                    if not is_pure:
                        outcome.rejection_reason = purity_err
                        records.append(CandidateRecord(spec=spec, outcome=outcome))
                        continue
                else:
                    probe_preds = run_batch_sandbox(spec.source_code, self.dataset.probe_64)
            except Exception as exc:
                outcome.rejection_reason = f"RUNTIME_ERROR:{exc}"
                records.append(CandidateRecord(spec=spec, outcome=outcome))
                continue

            # Tier 0c: 64-Probe Behavioral Clustering (with resurrection audit)
            if self.enable_dedup:
                keep, fp, resurrected, rep_id = self.dedup.register_behavior(
                    spec.hypothesis_id, spec.mechanism_family, asize, probe_preds
                )
                outcome.behavior_cluster = fp
                outcome.resurrected_for_audit = resurrected
                if not keep:
                    outcome.rejection_reason = f"BEHAVIOR_CLUSTER_DEDUP:{rep_id}"
                    records.append(CandidateRecord(spec=spec, outcome=outcome))
                    continue

            # Tier 1b: Hard Foil Sieve (Polarity, Negation, Retention anchors)
            if self.enable_foil_sieve and self.dataset.foils:
                foil_raw = run_batch_sandbox(spec.source_code, [f.input_row for f in self.dataset.foils])
                failed_foils = [
                    f.foil_id
                    for f, rp in zip(self.dataset.foils, foil_raw)
                    if self.task.to_allow(rp) != f.expected_allow
                ]
                pass_rate = 1.0 - len(failed_foils) / len(self.dataset.foils)
                if pass_rate < self.min_foil_pass_rate:
                    outcome.rejection_reason = f"FOIL_SIEVE_FAILED:{','.join(failed_foils)}"
                    records.append(CandidateRecord(spec=spec, outcome=outcome))
                    continue

            # Tier 2: Split-Dev Multi-Slice Evaluation (Dev-Explore + Dev-Calibrate)
            outcome.stage_reached = "tier2_pareto_arena"
            exp_score, _ = evaluate_split(
                self.task, spec.source_code, "dev_explore", self.dataset.dev_explore, self.inc_explore, self.dataset.foils
            )
            cal_score, _ = evaluate_split(
                self.task, spec.source_code, "dev_calibrate", self.dataset.dev_calibrate, self.inc_calibrate, self.dataset.foils
            )
            outcome.dev_explore_score = exp_score
            outcome.dev_calibrate_score = cal_score

            # Hard Retention Safety Guard + Non-Negative Net Family Gain on Dev-Calibrate
            if cal_score.false_hold_rate > self.max_retention_harm_rate:
                outcome.rejection_reason = f"RETENTION_COLLAPSE:false_hold={cal_score.false_hold_rate:.3f}"
                records.append(CandidateRecord(spec=spec, outcome=outcome))
                continue

            if cal_score.family_wins_vs_incumbent <= cal_score.family_losses_vs_incumbent:
                outcome.rejection_reason = (
                    f"NO_NET_FAMILY_GAIN:W={cal_score.family_wins_vs_incumbent},L={cal_score.family_losses_vs_incumbent}"
                )
                records.append(CandidateRecord(spec=spec, outcome=outcome))
                continue

            rec = CandidateRecord(spec=spec, outcome=outcome)
            tier2_survivors.append(rec)
            records.append(rec)

        # Pareto Frontier Cohort Selection (capped at max_cohort_k)
        frontier = pareto_frontier(tier2_survivors)
        selected_ids = {r.spec.hypothesis_id for r in frontier[: self.max_cohort_k]}
        for rec in tier2_survivors:
            if rec.spec.hypothesis_id not in selected_ids:
                rec.outcome.rejection_reason = "DOMINATED_OR_OUTSIDE_COHORT_CAP"
                continue

            # Tier 3: Optional Blinded Cross-Model Adversarial Debate (`gpt-6.3-astra`)
            if self.enable_debate:
                rec.outcome.stage_reached = "tier3_adversarial_debate"
                dv = run_adversarial_debate(
                    self.task,
                    rec.spec,
                    model=self.debate_model,
                    effort=self.debate_effort,
                    transcript_dir=self.transcript_dir,
                )
                rec.outcome.debate_verdict = dv
                if dv.verdict != "PASS_TO_HOLDOUT":
                    rec.outcome.rejection_reason = f"DEBATE_{dv.verdict}:{dv.rationale[:120]}"
                    continue

            rec.outcome.passed = True

        return records

    def open_confirmatory_holdout(
        self,
        frozen_finalists: Sequence[CandidateRecord],
        require_debate_approval: bool = True,
        vault_lock_path: Path | None = None,
    ) -> dict[str, Any]:
        """Tier 4: Single-use evaluation of frozen, approved cohort K with preflight feasibility & Holm-IUT."""
        k = len(frozen_finalists)
        if k == 0:
            return {"cohort_size_k": 0, "feasibility": None, "results": []}

        # Gate 5 P0 fix: single-use enforcement (in-memory + optional persistent vault lock)
        if self._holdout_opened:
            raise RuntimeError("Sealed-Holdout already opened on this FalsificationPipeline instance")
        if vault_lock_path is not None and vault_lock_path.exists():
            raise RuntimeError(f"Persistent Sealed-Holdout lock already exists: {vault_lock_path}")

        # Gate 5 P0 fix: require exploratory passage & debate approval before opening holdout
        for rec in frozen_finalists:
            if not rec.outcome.passed:
                raise ValueError(
                    f"Unapproved candidate `{rec.spec.hypothesis_id}` cannot enter Sealed-Holdout "
                    "(outcome.passed must be True)"
                )
            if require_debate_approval and self.enable_debate:
                dv = rec.outcome.debate_verdict
                if dv is None or dv.verdict != "PASS_TO_HOLDOUT":
                    raise ValueError(
                        f"Candidate `{rec.spec.hypothesis_id}` lacks PASS_TO_HOLDOUT debate approval"
                    )

        # Gate 5 P0 fix: preflight attainability & power feasibility BEFORE reading Sealed-Holdout labels
        n_ho_fams = len({r["family_id"] for r in self.dataset.sealed_holdout})
        n_ret_fams = len({r["family_id"] for r in self.dataset.sealed_holdout if r["gold_allow"]})
        feas = confirmatory_feasibility(
            n_discordant_max=max(1, n_ho_fams),
            n_retention_families=n_ret_fams,
            cohort_size_k=k,
            fwer_alpha=self.task.fwer_alpha,
            delta_max=self.task.delta_max_retention,
        )

        # Freeze cohort SHA-256 manifest and lock vault BEFORE executing Sealed-Holdout
        frozen_manifest = [
            {"hypothesis_id": r.spec.hypothesis_id, "code_sha256": r.spec.code_sha256()}
            for r in frozen_finalists
        ]
        self._holdout_opened = True
        if vault_lock_path is not None:
            vault_lock_path.parent.mkdir(parents=True, exist_ok=True)
            import json as _json

            vault_lock_path.write_text(
                _json.dumps({"task_id": self.task.task_id, "cohort": frozen_manifest}, indent=2),
                encoding="utf-8",
            )

        if self._inc_holdout is None:
            self._inc_holdout = [
                self.task.to_allow(p)
                for p in run_batch_sandbox(
                    self.dataset.incumbent_code, [r["input"] for r in self.dataset.sealed_holdout]
                )
            ]

        # Compute holdout scores for all K frozen finalists
        p_claims: list[float] = []
        e_joints: list[float] = []
        for rec in frozen_finalists:
            rec.outcome.stage_reached = "tier4_sealed_holdout"
            hs, _ = evaluate_split(
                self.task,
                rec.spec.source_code,
                "sealed_holdout",
                self.dataset.sealed_holdout,
                self._inc_holdout,
                self.dataset.foils,
            )
            rec.outcome.holdout_score = hs
            p_claims.append(hs.p_claim_iut)
            e_joints.append(hs.e_joint)

        holm_ps = holm_bonferroni(p_claims)
        ebh_idx = set(ebh_discoveries(e_joints, alpha=self.task.ebh_alpha, total_hypotheses=k))

        out_rows: list[dict[str, Any]] = []
        for idx, (rec, hp) in enumerate(zip(frozen_finalists, holm_ps)):
            rec.outcome.holdout_holm_p = hp
            hs = rec.outcome.holdout_score
            assert hs is not None
            if hp <= self.task.fwer_alpha and feas["is_attainable"]:
                status = "CONFIRMED_FWER"
            elif hs.family_wins_vs_incumbent > hs.family_losses_vs_incumbent and hs.false_hold_rate <= self.max_retention_harm_rate:
                status = "EXPLORATORY_WIN_UNDERPOWERED" if not feas["is_attainable"] else "NOT_SIGNIFICANT"
            else:
                status = "FALSIFIED_ON_HOLDOUT"
            rec.outcome.holdout_status = status
            out_rows.append({
                "hypothesis_id": rec.spec.hypothesis_id,
                "code_sha256": rec.spec.code_sha256(),
                "ground_truth_tag": rec.spec.ground_truth_tag,
                "holdout_status": status,
                "holm_p_claim": hp,
                "ebh_selected": idx in ebh_idx,
                "holdout_score": hs.to_dict(),
            })

        return {
            "task_id": self.task.task_id,
            "cohort_size_k": k,
            "feasibility": feas,
            "results": out_rows,
        }
