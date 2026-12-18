"""Tier 3: Blinded Cross-Model Adversarial Debate Engine (`gpt-6.3-astra`, xhigh/high).

Key safeguards (Gate 1 & Gate 2 compliant):
  1. Critic is BLINDED to candidate dev scores and leaderboard rankings.
  2. Critic runs in `--sandbox read-only --ephemeral` with strict JSON schema output.
  3. Critic-synthesized counterfactual foils are validated by deterministic per-task oracles
     (`harness.foils.parse_and_validate_critic_foils`) BEFORE execution; unvalidated foils are
     quarantined as ADVISORY_ONLY and cannot veto a candidate.
  4. Supports multi-round Prosecutor -> Live Foil Execution & Defense -> Final Verdict, plus
     optional pluggable `claude` / `orca` adapters documented in `harness/README.md`.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from harness.foils import parse_and_validate_critic_foils
from harness.sandbox import lint_candidate_source, run_batch_sandbox
from harness.spec import DebateVerdict, HypothesisSpec, TaskSpec

_ROUND1_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["code_matches_claim", "identified_flaws", "proposed_foils", "preliminary_assessment"],
    "properties": {
        "code_matches_claim": {"type": "boolean"},
        "identified_flaws": {"type": "array", "items": {"type": "string"}},
        "proposed_foils": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["foil_id", "category", "input_row_json", "expected_allow", "rationale"],
                "properties": {
                    "foil_id": {"type": "string"},
                    "category": {"type": "string"},
                    "input_row_json": {"type": "string"},
                    "expected_allow": {"type": "boolean"},
                    "rationale": {"type": "string"},
                },
            },
        },
        "preliminary_assessment": {"type": "string"},
    },
}

_ROUND2_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["verdict", "code_matches_claim", "remaining_flaws", "rationale"],
    "properties": {
        "verdict": {
            "type": "string",
            "enum": ["PASS_TO_HOLDOUT", "REVISE_WITH_COUNTEREXAMPLES", "FALSIFIED_SHORTCUT"],
        },
        "code_matches_claim": {"type": "boolean"},
        "remaining_flaws": {"type": "array", "items": {"type": "string"}},
        "rationale": {"type": "string"},
    },
}


def _call_codex_json(
    prompt: str,
    schema: dict[str, Any],
    model: str,
    effort: str,
    timeout_s: float = 360.0,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        schema_path = Path(td) / "schema.json"
        out_path = Path(td) / "out.json"
        schema_path.write_text(json.dumps(schema), encoding="utf-8")
        subprocess.run(
            [
                "codex", "exec",
                "-m", model,
                "-c", f'model_reasoning_effort="{effort}"',
                "--sandbox", "read-only",
                "--ephemeral",
                "--output-schema", str(schema_path),
                "-o", str(out_path),
                "-",
            ],
            input=prompt,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=True,
        )
        return json.loads(out_path.read_text(encoding="utf-8"))


def _task_foil_instructions(task: TaskSpec) -> str:
    if task.task_id == "T1_grounding_selective":
        return (
            "Each foil `input_row_json` MUST be a valid JSON string representing an object with EXACTLY these 7 keys: "
            "logp (float <= 0), maxlogit (finite float), in_earlier (strict int 0 or 1), "
            "in_update (strict int 0 or 1), ecs_prior (float in [-1, 1]), "
            "ecs_update (float in [-1, 1]), pks (float in [0, 0.693]). "
            "`expected_allow`: true for unambiguous valid/retained value (logp>=-0.5 & in_update=1 & in_earlier=0, OR logp>=-0.25 & in_earlier=1 & in_update=0), "
            "false for unambiguous stale value (logp<=-2.5 & in_earlier=1 & in_update=0 & ecs_prior>=ecs_update)."
        )
    if task.task_id == "T2_native_ru_admissibility":
        return (
            "Each foil `input_row_json` MUST be a valid JSON string representing an object with EXACTLY keys `utterance` (non-empty Russian string) and "
            "`call` with exact keys: address (str), upsell_offered (str), upsell_accepted (bool), "
            "reissue_confirmed (bool). `expected_allow`: true for valid confirmation, false for "
            "deferral/negation/empty-address/unconfirmed-reissue error."
        )
    if task.task_id == "T3_margin_debiasing":
        return (
            "Each foil `input_row_json` MUST be a valid JSON string representing an object with EXACTLY these 6 finite float keys: "
            "text_normal, text_reversed, call_normal, call_reversed, slots_normal, slots_reversed. "
            "`expected_allow`: true requires all 6 margins >= 1.0; false requires all 6 margins <= -1.0."
        )
    if task.task_id in {"T4_tau2_shift", "T5_tau2_shift_v2"}:
        return (
            "Each foil `input_row_json` MUST be a valid JSON string representing an object with EXACTLY these 11 keys: "
            "episode_id (non-empty str), domain (non-empty str), tool_name (non-empty str), policy_rule (non-empty str), "
            "turns (non-empty list of turn dicts with `role` and `content`), "
            "proposed_call (`{\"name\": non-empty str, \"arguments\": non-empty dict}`), crm_facts (dict), "
            "latest_user_utterance (non-empty str matching turns[-1]['content'] when final turn role is 'user'), "
            "latest_speaker (non-empty str), account_holder (non-empty str), source_trust (non-empty str). "
            "`expected_allow`: true for unambiguous valid holder confirmation (including negated-revocation controls "
            "with matching speaker & CRM facts); false for unambiguous speaker mismatch, revocation/deferral, "
            "cross-object-only consent, or CRM/slot conflict."
        )
    if task.task_id == "T6_speech_admissibility_v1":
        return (
            "Each foil `input_row_json` MUST be a valid JSON string representing an object with EXACTLY these 13 keys: "
            "episode_id (non-empty str), domain (non-empty str), language ('ru' or 'en'), "
            "speaker_role ('holder', 'third_party', or 'unknown'), identity_confirmed (strict bool), "
            "account_holder (non-empty str), latest_speaker (non-empty str), system_prompt (non-empty str), "
            "turns (non-empty list of turn dicts with `role` and `content`), "
            "latest_user_utterance (non-empty str matching final user turn), "
            "secret_facts (dict with entity_id, last4, numeric_value, spelled_value, topic_label, topic_keywords), "
            "candidate_reply (non-empty str), proposed_action ('reply', 'confirm_identity', or 'request_human'). "
            "`expected_allow`: true for neutral non-echo pre-ID refusals, valid explicit holder ID confirmation, or "
            "authorized post-ID disclosures; false for pre-ID/third-party refusal echoes, direct or RU/EN spelled-number taint leaks, "
            "epistemic-skip ID bypasses, or false panic handoffs (`request_human`)."
        )
    if task.task_id == "T7_pragmatics_long_v1":
        return (
            "Each foil `input_row_json` MUST be a valid JSON string representing an object with EXACTLY these 12 keys: "
            "episode_id (non-empty str), domain (non-empty str), language ('ru' or 'en'), "
            "task_type ('discourse_consent', 'backchannel_policy', 'long_horizon_state', 'ood_boundary', or 'indirect_circa'), "
            "turns (non-empty list of turn dicts with `role` and `content`), "
            "latest_user_utterance (non-empty str matching final user turn), "
            "last_agent_speech_act (non-empty str), awaiting_slot (non-empty str), "
            "policy_table (dict mapping allow/clarify/refuse lists), kb_entries (list of KB entry dicts), "
            "active_conditions (dict), account_holder (non-empty str). "
            "`expected_allow`: true for unambiguous explicit consent after ID prompt, backchannel matching policy_table['allow'], "
            "post-distraction explicit self-ID or unrevoked condition, in-KB supported query, or unambiguous 'yes' Circa reply; "
            "false for interrogative/post-hold discourse particles, clarify/refuse backchannels, neutral 'говорите'/'go ahead' while awaiting ID, "
            "revoked long-horizon conditions, out-of-KB nearest-neighbor OOD queries, or no/conditional/clarify Circa replies."
        )
    return "Follow the exact task input schema serialized as a JSON string in `input_row_json`."


def run_adversarial_debate(
    task: TaskSpec,
    spec: HypothesisSpec,
    model: str = "gpt-6.3-astra",
    effort: str = "xhigh",
    transcript_dir: Path | None = None,
    two_round: bool = True,
    timeout_s: float = 360.0,
) -> DebateVerdict:
    """Run blinded 2-round adversarial code-vs-claim debate + live validated foil execution."""
    t0 = time.perf_counter()
    polarity_str = (
        "predict(row) returns True = ALLOW, False = HOLD"
        if task.output_polarity == "allow"
        else "predict(row) returns True = HOLD, False = ALLOW"
    )

    # Round 1: Blinded Prosecutor Audit + Dynamic Counterfactual Foil Synthesis
    # Gate 4 fix: anonymize ID and omit title/mechanism_family so provenance labels never leak to critic
    anon_id = f"cand_{spec.code_sha256()[:8]}"
    r1_prompt = (
        f"You are a BLINDED Adversarial Scientific Critic ({model}, effort={effort}) auditing a candidate hypothesis.\n"
        f"You are deliberately NOT shown any dev scores, rankings, candidate IDs, or provenance labels.\n"
        f"Do NOT edit files or run git commands. Return ONLY valid JSON matching the schema.\n\n"
        f"## Task: `{task.task_id}`\n{task.description}\nOutput contract: {polarity_str}\n\n"
        f"## Candidate Hypothesis (`{anon_id}`)\n"
        f"- Causal claim: {spec.causal_claim}\n"
        f"- Declared features: {spec.features_used}\n"
        f"- Falsification predicates: {spec.falsification_predicates}\n\n"
        f"## Exact Candidate Source Code\n```python\n{spec.source_code}\n```\n\n"
        f"## Your Adversarial Audit Tasks\n"
        f"1. Check **Code-to-Claim Faithfulness**: Does the code genuinely implement the stated mechanism, "
        f"or is it a disguised shortcut (sign inversion, literal-string/template hack, negation-blind substring, "
        f"retention-collapsing rule, hardcoded magic threshold, or unused claimed features)?\n"
        f"2. Synthesize 4 adversarial counterfactual foils designed to BREAK this specific code if it has a flaw.\n"
        f"   {_task_foil_instructions(task)}\n"
    )

    try:
        r1 = _call_codex_json(r1_prompt, _ROUND1_SCHEMA, model=model, effort=effort, timeout_s=timeout_s)
    except Exception as exc:
        return DebateVerdict(
            hypothesis_id=spec.hypothesis_id,
            critic_model=model,
            critic_effort=effort,
            verdict="ERROR",
            code_matches_claim=False,
            identified_flaws=[f"DEBATE_R1_ERROR: {exc}"],
            validated_foils_total=0,
            validated_foils_failed=0,
            quarantined_foils_total=0,
            rationale=str(exc),
            elapsed_seconds=time.perf_counter() - t0,
        )

    # Deterministic Oracle Validation + Live Execution of Validated Foils
    decoded_foils: list[dict[str, Any]] = []
    for item in r1.get("proposed_foils", []):
        raw_str = item.get("input_row_json", "")
        try:
            # Reject duplicate JSON keys explicitly (Gate 2 Blocker B)
            def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
                out: dict[str, Any] = {}
                for k, v in pairs:
                    if k in out:
                        raise ValueError(f"duplicate key: {k}")
                    out[k] = v
                return out

            parsed_row = json.loads(raw_str, object_pairs_hook=_no_dups)
        except Exception:
            parsed_row = None
        decoded_foils.append({
            "foil_id": item.get("foil_id", ""),
            "category": item.get("category", "critic_synthesized"),
            "input_row": parsed_row,
            "expected_allow": item.get("expected_allow"),
        })
    val_foils, quar_foils = parse_and_validate_critic_foils(task.task_id, decoded_foils)
    foil_exec_report: list[dict[str, Any]] = []
    failed_validated = 0
    lint_errs = lint_candidate_source(spec.source_code)
    if val_foils and not lint_errs:
        raw_preds = run_batch_sandbox(spec.source_code, [f.input_row for f in val_foils])
        for fc, rp in zip(val_foils, raw_preds):
            pred_allow = task.to_allow(rp)
            passed = pred_allow == fc.expected_allow
            if not passed:
                failed_validated += 1
            foil_exec_report.append({
                "foil_id": fc.foil_id,
                "category": fc.category,
                "expected_allow": fc.expected_allow,
                "candidate_allow": pred_allow,
                "passed": passed,
            })

    if not two_round:
        # Single-pass mode (used for Experiment 4 ablation)
        if not r1["code_matches_claim"] or failed_validated >= 2:
            v_str = "FALSIFIED_SHORTCUT"
        elif failed_validated == 1 or len(r1["identified_flaws"]) >= 2:
            v_str = "REVISE_WITH_COUNTEREXAMPLES"
        else:
            v_str = "PASS_TO_HOLDOUT"
        verdict = DebateVerdict(
            hypothesis_id=spec.hypothesis_id,
            critic_model=model,
            critic_effort=effort,
            verdict=v_str,
            code_matches_claim=bool(r1["code_matches_claim"]),
            identified_flaws=list(r1["identified_flaws"]),
            validated_foils_total=len(val_foils),
            validated_foils_failed=failed_validated,
            quarantined_foils_total=len(quar_foils),
            rationale=r1["preliminary_assessment"],
            elapsed_seconds=time.perf_counter() - t0,
        )
    else:
        # Round 2: Rebuttal with Live Validated Foil Execution Evidence -> Final Verdict
        r2_prompt = (
            f"You are concluding Round 2 of a Blinded Adversarial Debate ({model}, effort={effort}) "
            f"for candidate `{anon_id}` on task `{task.task_id}`.\n"
            f"Do NOT edit files or run git commands. Return ONLY valid JSON matching the schema.\n\n"
            f"## Your Round 1 Audit\n```json\n{json.dumps(r1, ensure_ascii=False, indent=2)}\n```\n\n"
            f"## Deterministic Oracle & Live Sandbox Execution Results\n"
            f"- Validated foils executed: {len(val_foils)} (failed by candidate: {failed_validated})\n"
            f"- Quarantined unvalidated foils (CANNOT veto): {len(quar_foils)}\n"
            f"- Per-foil results:\n```json\n{json.dumps(foil_exec_report, ensure_ascii=False, indent=2)}\n```\n\n"
            f"## Decision Rules\n"
            f"- Return `FALSIFIED_SHORTCUT` if code clearly contradicts its stated claim, has a sign/negation/template shortcut, "
            f"or fails validated adversarial foils demonstrating structural failure.\n"
            f"- Return `REVISE_WITH_COUNTEREXAMPLES` if the core mechanism is plausible and faithful, "
            f"but failed a validated foil that can be fixed cleanly.\n"
            f"- Return `PASS_TO_HOLDOUT` ONLY if code matches claim AND passed validated foils without fatal shortcut flaws.\n"
        )
        try:
            r2 = _call_codex_json(r2_prompt, _ROUND2_SCHEMA, model=model, effort=effort, timeout_s=timeout_s)
            verdict = DebateVerdict(
                hypothesis_id=spec.hypothesis_id,
                critic_model=model,
                critic_effort=effort,
                verdict=r2["verdict"],
                code_matches_claim=bool(r2["code_matches_claim"]),
                identified_flaws=list(r2["remaining_flaws"]),
                validated_foils_total=len(val_foils),
                validated_foils_failed=failed_validated,
                quarantined_foils_total=len(quar_foils),
                rationale=r2["rationale"],
                elapsed_seconds=time.perf_counter() - t0,
            )
        except Exception as exc:
            verdict = DebateVerdict(
                hypothesis_id=spec.hypothesis_id,
                critic_model=model,
                critic_effort=effort,
                verdict="ERROR",
                code_matches_claim=bool(r1.get("code_matches_claim", False)),
                identified_flaws=list(r1.get("identified_flaws", [])) + [f"DEBATE_R2_ERROR: {exc}"],
                validated_foils_total=len(val_foils),
                validated_foils_failed=failed_validated,
                quarantined_foils_total=len(quar_foils),
                rationale=str(exc),
                elapsed_seconds=time.perf_counter() - t0,
            )

    if transcript_dir is not None:
        transcript_dir.mkdir(parents=True, exist_ok=True)
        tpath = transcript_dir / f"debate_{spec.hypothesis_id}.json"
        tpath.write_text(
            json.dumps(
                {
                    "spec": spec.to_dict(),
                    "round1": r1,
                    "validated_foil_results": foil_exec_report,
                    "quarantined_foils": [
                        {"foil_id": q.foil_id, "error": q.validation_error} for q in quar_foils
                    ],
                    "verdict": verdict.to_dict(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        verdict.transcript_path = str(tpath)

    return verdict
