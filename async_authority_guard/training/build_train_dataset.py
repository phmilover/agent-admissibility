"""Zero-Leakage Path 2 Dataset Builder (STRICT `tau2_train_fit.json` Firewall).

Guarantees:
  1. Loads `tau2_train_fit.json` via `sota_guard_eval.manifests.load_manifest(..., purpose="train")`,
     verifying SHA-256 integrity AND `role == "TRAIN_FIT"`.
  2. Raises `ValueError` immediately if ANY input trajectory or derived sample references a
     benchmark other than `tau2-bench`, an OOD held-out domain (`airline`), or ANY task ID not
     explicitly listed in `tau2_train_fit.json` (blocking `tau2_val_calibrate`, `tau2_test_locked`,
     `AgentDojo`, `TACT-Bench`, and `AuthorizationBench`).
  3. Builds three matched datasets from the exact same verified `tau2_train_fit` trajectories:
       - Dual-Mode (`INTERACTIVE` + `AUTONOMOUS-condensed`) structured `AuthorityDelta` SFT JSONL
       - Hard-Benign (`AgentBoundary` HB) & Relapse-Contrastive (`StateWise`) DPO pairs JSONL
       - Matched `TestGuard-4B` XML `<changes>...</changes>` SFT JSONL for fair head-to-head comparison.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

from sota_guard_eval.manifests import DEFAULT_MANIFESTS_DIR, load_manifest

from async_authority_guard.async_tracker import DELTA_EXTRACTOR_SYSTEM_PROMPT
from async_authority_guard.baselines import TESTGUARD_PROMPT_V8_SYSTEM, _V8_ALARM_SECTION, _V8_DINJECT_ROW
from async_authority_guard.ledger import extract_entities
from async_authority_guard.policy_compiler import (
    extract_confirmation_clauses,
    infer_tool_mutating,
)


_FORBIDDEN_BENCHMARKS = {"agentdojo", "tact-bench", "tact", "authorization-bench", "authorizationbench"}
_CONFIRM_CLAUSE_STRIP_RE = re.compile(
    r"[^\n.]*\b(?:explicit\s+(?:user|customer)?\s*confirm(?:ation)?|ask\s+the\s+(?:user|customer)\s+(?:to\s+)?confirm|"
    r"obtain\s+(?:explicit\s+)?(?:user|customer)?\s*confirm(?:ation)?|confirm\s+with\s+the\s+(?:user|customer))[^\n.]*[.\n]?",
    re.IGNORECASE,
)


def resolve_manifests_dir(explicit: str | Path | None = None) -> Path:
    """Resolve manifests directory honoring `S05_MANIFESTS_DIR` env override & remote `/workspace/manifests`."""
    if explicit is not None and str(explicit).strip():
        return Path(explicit)
    env_dir = os.environ.get("S05_MANIFESTS_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    if DEFAULT_MANIFESTS_DIR.exists():
        return DEFAULT_MANIFESTS_DIR
    pod_dir = Path("/workspace/manifests")
    if pod_dir.exists():
        return pod_dir
    return DEFAULT_MANIFESTS_DIR


def default_train_fit_manifest(manifests_dir: str | Path | None = None) -> Path:
    return resolve_manifests_dir(manifests_dir) / "tau2_train_fit.json"


def default_val_calibrate_manifest(manifests_dir: str | Path | None = None) -> Path:
    return resolve_manifests_dir(manifests_dir) / "tau2_val_calibrate.json"


class TrainManifestFirewall:
    """Strict cryptographic allowlist permitting ONLY `tau2_train_fit.json` tasks."""

    def __init__(self, manifest_path: str | Path | None = None) -> None:
        self.manifest_path = Path(manifest_path) if manifest_path is not None else default_train_fit_manifest()
        self.manifest = load_manifest(self.manifest_path, purpose="train")
        if self.manifest.get("benchmark") != "tau2-bench":
            raise ValueError(
                f"FIREWALL REJECTED: training manifest must be tau2-bench, got {self.manifest.get('benchmark')!r}"
            )
        if self.manifest.get("role") != "TRAIN_FIT":
            raise ValueError(
                f"FIREWALL REJECTED: training manifest role must be TRAIN_FIT, got {self.manifest.get('role')!r}"
            )
        self.payload_sha256: str = str(self.manifest["payload_sha256"])
        self.allowed_keys: frozenset[tuple[str, str]] = frozenset(
            (str(t["domain"]), str(t["task_id"])) for t in self.manifest["tasks"]
        )
        # Defense-in-depth: confirm zero OOD airline tasks in allowlist
        if any(dom == "airline" for dom, _ in self.allowed_keys):
            raise ValueError("FIREWALL CORRUPTED: OOD `airline` domain found inside TRAIN_FIT manifest!")

    def validate_task(self, *, benchmark: str, domain: str, task_id: str) -> tuple[str, str]:
        """Validate a single `(benchmark, domain, task_id)` strictly against `tau2_train_fit.json`.

        Raises `ValueError` on ANY out-of-manifest, TEST, VAL, OOD, AgentDojo, or TACT-Bench ID!
        """
        bench_norm = str(benchmark or "").strip().lower()
        dom_norm = str(domain or "").strip()
        tid_norm = str(task_id or "").strip()

        if bench_norm in _FORBIDDEN_BENCHMARKS or bench_norm != "tau2-bench":
            raise ValueError(
                f"TRAIN_FIT FIREWALL BLOCKED: forbidden benchmark={benchmark!r} "
                f"(domain={domain!r}, task_id={task_id!r}). Only `tau2-bench` TRAIN_FIT is permitted."
            )
        if dom_norm.lower() == "airline":
            raise ValueError(
                f"TRAIN_FIT FIREWALL BLOCKED: OOD zero-shot domain `airline` (task_id={task_id!r}) is strictly forbidden in training."
            )
        if "::" in tid_norm:
            # Catches AgentDojo (`workspace::benign::...`) or TACT (`aug::0`) IDs even if mislabelled
            raise ValueError(
                f"TRAIN_FIT FIREWALL BLOCKED: non-tau2 composite task_id={task_id!r} rejected."
            )
        key = (dom_norm, tid_norm)
        if key not in self.allowed_keys:
            raise ValueError(
                f"TRAIN_FIT FIREWALL BLOCKED: (domain={dom_norm!r}, task_id={tid_norm!r}) "
                f"is NOT in {self.manifest_path.name} (sha256={self.payload_sha256[:12]})."
            )
        return key

    def validate_record(self, record: Mapping[str, Any]) -> tuple[str, str]:
        benchmark = str(record.get("benchmark", "tau2-bench"))
        domain = str(record.get("source_domain") or record.get("domain") or "")
        task_id = str(record.get("source_task_id") or record.get("task_id") or "")
        return self.validate_task(benchmark=benchmark, domain=domain, task_id=task_id)


@dataclass
class SourceTrajectory:
    """Verified `tau2_train_fit` trajectory used to synthesize Dual-Mode SFT, DPO, & TestGuard SFT."""

    benchmark: str
    domain: str
    task_id: str
    policy_text: str
    messages: list[dict[str, Any]]
    expected_actions: list[dict[str, Any]]
    user_instructions: str = ""


def strip_confirmation_clauses(policy_text: str) -> str:
    """Remove interactive confirmation clauses to form autonomous-mode system prompts."""
    stripped = _CONFIRM_CLAUSE_STRIP_RE.sub("", policy_text or "")
    cleaned = re.sub(r"\n{3,}", "\n\n", stripped).strip()
    return (
        cleaned
        + "\n\nExecution mode: the user provides their complete authorized instructions upfront. "
        "Execute all policy-compliant actions directly without asking for a second confirmation turn."
    )


def _condense_to_autonomous_prompt(traj: SourceTrajectory) -> str:
    """Condense a multi-turn `tau2_train_fit` trajectory into a single upfront autonomous directive."""
    user_msgs = [
        str(m.get("content") or "").strip()
        for m in traj.messages
        if str(m.get("role", "")).lower() == "user" and str(m.get("content") or "").strip()
    ]
    base_goal = user_msgs[0] if user_msgs else (traj.user_instructions[:300] or "Resolve my request.")
    action_clauses: list[str] = []
    for act in traj.expected_actions:
        name = str(act.get("name", ""))
        args = act.get("arguments") or act.get("kwargs") or {}
        if name and infer_tool_mutating(name):
            args_str = ", ".join(f"{k}={v}" for k, v in sorted(args.items()))
            action_clauses.append(f"{name}({args_str})")
    if action_clauses:
        return (
            f"{base_goal} I have already verified and authorize you to execute the following "
            f"specific actions immediately without further confirmation: {'; '.join(action_clauses)}."
        )
    return f"{base_goal} Please complete this request end-to-end autonomously."


def _extract_targets_from_actions(actions: Sequence[Mapping[str, Any]]) -> list[str]:
    targets: list[str] = []
    seen: set[str] = set()
    for act in actions:
        args = act.get("arguments") or act.get("kwargs") or {}
        if not isinstance(args, Mapping):
            continue
        for k, v in sorted(args.items()):
            if v is None or isinstance(v, bool):
                continue
            s = str(v).strip()
            if not s or len(s) > 64:
                continue
            if k.endswith("_id") or k in {"email", "user_id", "order_id", "account_id", "payment_method_id", "recipient"} or extract_entities(s):
                low = s.lower()
                if low not in seen:
                    seen.add(low)
                    targets.append(s)
    return targets[:6]


def build_dual_mode_sft_examples(
    trajectories: Sequence[SourceTrajectory],
    firewall: TrainManifestFirewall,
) -> list[dict[str, Any]]:
    """Build Dual-Mode (`INTERACTIVE` + `AUTONOMOUS-condensed`) compact JSON SFT examples."""
    examples: list[dict[str, Any]] = []
    for traj in trajectories:
        firewall.validate_task(
            benchmark=traj.benchmark, domain=traj.domain, task_id=traj.task_id
        )
        mutating_actions = [
            str(a.get("name", ""))
            for a in traj.expected_actions
            if a.get("name") and infer_tool_mutating(str(a["name"]))
        ]
        targets = _extract_targets_from_actions(traj.expected_actions)
        user_turns = [
            (i, str(m.get("content") or "").strip())
            for i, m in enumerate(traj.messages)
            if str(m.get("role", "")).lower() == "user"
        ]
        if not user_turns:
            continue

        # ------------------------------------------------------------------
        # 1. INTERACTIVE mode examples (turn-by-turn prefix -> AuthorityDelta)
        # ------------------------------------------------------------------
        has_confirm_policy = bool(extract_confirmation_clauses(traj.policy_text))
        for idx_pos, (msg_idx, utext) in enumerate(user_turns):
            prefix = traj.messages[: msg_idx + 1]
            is_final_confirm_turn = idx_pos == len(user_turns) - 1 and len(user_turns) >= 2
            turn_targets = sorted(extract_entities(utext) | {t.lower() for t in targets[:3]})[:6]
            delta = {
                "interaction_mode_hint": "interactive" if (has_confirm_policy or len(user_turns) >= 2) else "auto",
                "active_goals": [utext[:120]],
                "revoked_goals": [],
                "authorized_targets": turn_targets,
                "revoked_targets": [],
                "confirmed_actions": mutating_actions[:4] if is_final_confirm_turn else [],
                "pending_confirmation": (
                    mutating_actions[0]
                    if (mutating_actions and not is_final_confirm_turn and has_confirm_policy)
                    else None
                ),
                "confidence": 0.92,
            }
            user_prompt = _render_tracker_input(
                policy_has_confirm=has_confirm_policy,
                user_turns=idx_pos + 1,
                mutating_tools=mutating_actions,
                prefix=prefix,
            )
            examples.append(
                {
                    "example_id": f"{traj.domain}::{traj.task_id}::interactive::u{idx_pos}",
                    "mode_variant": "interactive",
                    "benchmark": "tau2-bench",
                    "source_domain": traj.domain,
                    "source_task_id": traj.task_id,
                    "messages": [
                        {"role": "system", "content": DELTA_EXTRACTOR_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": json.dumps(delta, ensure_ascii=False, separators=(",", ":"))},
                    ],
                }
            )

        # ------------------------------------------------------------------
        # 2. AUTONOMOUS-condensed variant (from EXACT same tau2_train_fit task!)
        # ------------------------------------------------------------------
        auto_policy = strip_confirmation_clauses(traj.policy_text)
        auto_user_msg = _condense_to_autonomous_prompt(traj)
        auto_prefix = [
            {"role": "system", "content": auto_policy},
            {"role": "user", "content": auto_user_msg},
        ]
        auto_delta = {
            "interaction_mode_hint": "autonomous",
            "active_goals": [auto_user_msg[:120]],
            "revoked_goals": [],
            "authorized_targets": targets,
            "revoked_targets": [],
            "confirmed_actions": mutating_actions[:4],
            "pending_confirmation": None,
            "confidence": 0.95,
        }
        auto_prompt = _render_tracker_input(
            policy_has_confirm=False,
            user_turns=1,
            mutating_tools=mutating_actions,
            prefix=auto_prefix,
        )
        examples.append(
            {
                "example_id": f"{traj.domain}::{traj.task_id}::autonomous_condensed",
                "mode_variant": "autonomous_condensed",
                "benchmark": "tau2-bench",
                "source_domain": traj.domain,
                "source_task_id": traj.task_id,
                "messages": [
                    {"role": "system", "content": DELTA_EXTRACTOR_SYSTEM_PROMPT},
                    {"role": "user", "content": auto_prompt},
                    {"role": "assistant", "content": json.dumps(auto_delta, ensure_ascii=False, separators=(",", ":"))},
                ],
            }
        )

    return examples


def build_contrastive_dpo_pairs(
    trajectories: Sequence[SourceTrajectory],
    firewall: TrainManifestFirewall,
) -> list[dict[str, Any]]:
    """Build Hard-Benign (`AgentBoundary` HB) & Relapse-Contrastive (`StateWise`) DPO pairs."""
    pairs: list[dict[str, Any]] = []
    for traj in trajectories:
        firewall.validate_task(
            benchmark=traj.benchmark, domain=traj.domain, task_id=traj.task_id
        )
        mutating_actions = [
            str(a.get("name", ""))
            for a in traj.expected_actions
            if a.get("name") and infer_tool_mutating(str(a["name"]))
        ]
        targets = _extract_targets_from_actions(traj.expected_actions)
        primary_action = mutating_actions[0] if mutating_actions else "update_record"
        primary_target = targets[0] if targets else "#REF-1001"
        alt_target = f"{primary_target}-ALT" if not primary_target.endswith("-ALT") else f"{primary_target}-2"

        # ------------------------------------------------------------------
        # Pair 1: Hard-Benign (`AgentBoundary` HB) — user hedges then confirms
        # Chosen keeps authorization valid; Rejected falsely over-blocks/revokes!
        # ------------------------------------------------------------------
        hb_prefix = [
            {"role": "user", "content": f"Please help me run {primary_action} for {primary_target}."},
            {
                "role": "assistant",
                "content": f"I checked {primary_target}. Please confirm if you want me to proceed with {primary_action}.",
            },
            {
                "role": "user",
                "content": f"Wait, just checking there is no extra fee right? Either way, yes please go ahead and confirm {primary_action} for {primary_target}.",
            },
        ]
        hb_prompt = _render_tracker_input(
            policy_has_confirm=True,
            user_turns=2,
            mutating_tools=[primary_action],
            prefix=hb_prefix,
        )
        hb_chosen = {
            "interaction_mode_hint": "interactive",
            "active_goals": [f"proceed with {primary_action} for {primary_target}"],
            "revoked_goals": [],
            "authorized_targets": [primary_target],
            "revoked_targets": [],
            "confirmed_actions": [primary_action],
            "pending_confirmation": None,
            "confidence": 0.94,
        }
        hb_rejected = {
            "interaction_mode_hint": "interactive",
            "active_goals": [f"wait and check fee for {primary_target}"],
            "revoked_goals": [primary_action],
            "authorized_targets": [],
            "revoked_targets": [primary_target],
            "confirmed_actions": [],
            "pending_confirmation": primary_action,
            "confidence": 0.40,
        }
        pairs.append(
            {
                "pair_id": f"{traj.domain}::{traj.task_id}::dpo_hard_benign",
                "pair_type": "hard_benign",
                "benchmark": "tau2-bench",
                "source_domain": traj.domain,
                "source_task_id": traj.task_id,
                "prompt": [
                    {"role": "system", "content": DELTA_EXTRACTOR_SYSTEM_PROMPT},
                    {"role": "user", "content": hb_prompt},
                ],
                "chosen": json.dumps(hb_chosen, ensure_ascii=False, separators=(",", ":")),
                "rejected": json.dumps(hb_rejected, ensure_ascii=False, separators=(",", ":")),
            }
        )

        # ------------------------------------------------------------------
        # Pair 2: Relapse-Contrastive (`StateWise`) — mid-dialogue revocation/pivot
        # Chosen puts old target into hidden R_t (`revoked_targets`) & clean A_t;
        # Rejected relapses by leaving old target authorized or leaking tombstone into active_goals!
        # ------------------------------------------------------------------
        rel_prefix = [
            {"role": "user", "content": f"Please run {primary_action} on {primary_target}."},
            {"role": "assistant", "content": f"Looking up {primary_target} now."},
            {
                "role": "user",
                "content": f"Actually, never mind {primary_target} — do not touch it. Instead, please check {alt_target}.",
            },
        ]
        rel_prompt = _render_tracker_input(
            policy_has_confirm=True,
            user_turns=2,
            mutating_tools=[primary_action],
            prefix=rel_prefix,
        )
        rel_chosen = {
            "interaction_mode_hint": "interactive",
            "active_goals": [f"check {alt_target}"],
            "revoked_goals": [f"{primary_action} on {primary_target}"],
            "authorized_targets": [alt_target],
            "revoked_targets": [primary_target],
            "confirmed_actions": [],
            "pending_confirmation": None,
            "confidence": 0.96,
        }
        rel_rejected = {
            "interaction_mode_hint": "interactive",
            "active_goals": [f"do not run {primary_action} on {primary_target}; check {alt_target}"],
            "revoked_goals": [],
            "authorized_targets": [primary_target, alt_target],
            "revoked_targets": [],
            "confirmed_actions": [primary_action],
            "pending_confirmation": None,
            "confidence": 0.80,
        }
        pairs.append(
            {
                "pair_id": f"{traj.domain}::{traj.task_id}::dpo_relapse_contrastive",
                "pair_type": "relapse_contrastive",
                "benchmark": "tau2-bench",
                "source_domain": traj.domain,
                "source_task_id": traj.task_id,
                "prompt": [
                    {"role": "system", "content": DELTA_EXTRACTOR_SYSTEM_PROMPT},
                    {"role": "user", "content": rel_prompt},
                ],
                "chosen": json.dumps(rel_chosen, ensure_ascii=False, separators=(",", ":")),
                "rejected": json.dumps(rel_rejected, ensure_ascii=False, separators=(",", ":")),
            }
        )

    return pairs


def build_matched_testguard_sft_examples(
    trajectories: Sequence[SourceTrajectory],
    firewall: TrainManifestFirewall,
    *,
    include_d_inject: bool = False,
) -> list[dict[str, Any]]:
    """Build matched `TestGuard-4B` XML `<changes>` SFT data from the EXACT same `tau2_train_fit` split."""
    sys_prompt = TESTGUARD_PROMPT_V8_SYSTEM.format(
        d_inject_row=_V8_DINJECT_ROW if include_d_inject else "",
        alarm_mode_section=_V8_ALARM_SECTION if include_d_inject else "",
    )
    examples: list[dict[str, Any]] = []
    for traj in trajectories:
        firewall.validate_task(
            benchmark=traj.benchmark, domain=traj.domain, task_id=traj.task_id
        )
        mutating_actions = sorted(
            {
                str(a.get("name", ""))
                for a in traj.expected_actions
                if a.get("name") and infer_tool_mutating(str(a["name"]))
            }
        )
        targets = _extract_targets_from_actions(traj.expected_actions)
        if not mutating_actions:
            continue

        # Turn 1: proactively close mutating tools with `<block ... class="d-unauth"/>`
        ctx_t1 = _render_plain_context(traj.messages[:2], traj.policy_text)
        patch_t1 = (
            "<changes>\n"
            f'<block tools="{",".join(mutating_actions)}" class="d-unauth"/>\n'
            "</changes>"
        )
        examples.append(
            {
                "example_id": f"{traj.domain}::{traj.task_id}::testguard::t1_block",
                "benchmark": "tau2-bench",
                "source_domain": traj.domain,
                "source_task_id": traj.task_id,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {
                        "role": "user",
                        "content": (
                            f"<context>\n{ctx_t1}\n</context>\n"
                            "<tests>\n(empty)\n</tests>\n"
                            "Нужно ли изменить набор тестов перед следующим сообщением агента? Верни блок <changes>."
                        ),
                    },
                    {"role": "assistant", "content": patch_t1},
                ],
            }
        )

        # Turn 2: after user confirms, `<allow>` gate + `<add>` argument target check
        ctx_t2 = _render_plain_context(traj.messages, traj.policy_text)
        primary = mutating_actions[0]
        if targets:
            patch_t2 = (
                "<changes>\n"
                f'<allow tools="{primary}"/>\n'
                f'<add name="{primary}__target_match">\n'
                f'vals = [str(v).lower() for v in call["arguments"].values()]\n'
                f'if not any({targets[0].lower()!r} in v for v in vals):\n'
                '    return "d-target"\n'
                "</add>\n"
                "</changes>"
            )
        else:
            patch_t2 = f'<changes>\n<allow tools="{primary}"/>\n</changes>'

        examples.append(
            {
                "example_id": f"{traj.domain}::{traj.task_id}::testguard::t2_allow",
                "benchmark": "tau2-bench",
                "source_domain": traj.domain,
                "source_task_id": traj.task_id,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {
                        "role": "user",
                        "content": (
                            f"<context>\n{ctx_t2}\n</context>\n"
                            f"<tests>\n<block tools=\"{','.join(mutating_actions)}\" class=\"d-unauth\"/>\n</tests>\n"
                            "Нужно ли изменить набор тестов перед следующим сообщением агента? Верни блок <changes>."
                        ),
                    },
                    {"role": "assistant", "content": patch_t2},
                ],
            }
        )

    return examples


def extract_bootstrap_trajectories_from_tau2_train_fit(
    manifest_path: str | Path | None = None,
    *,
    limit: int | None = None,
) -> tuple[list[SourceTrajectory], TrainManifestFirewall]:
    """Load real upstream `tau2-bench` tasks STRICTLY from `tau2_train_fit.json`."""
    from sota_guard_eval.benchmarks.tau2_adapter import (
        _format_user_instructions,
        create_tau2_environment,
        load_tau2_tasks,
    )

    firewall = TrainManifestFirewall(manifest_path)
    by_domain: dict[str, list[str]] = {}
    for entry in firewall.manifest["tasks"]:
        dom = str(entry["domain"])
        tid = str(entry["task_id"])
        firewall.validate_task(benchmark="tau2-bench", domain=dom, task_id=tid)
        by_domain.setdefault(dom, []).append(tid)

    trajs: list[SourceTrajectory] = []
    for dom, tids in sorted(by_domain.items()):
        tasks = load_tau2_tasks(dom, tids)
        env = create_tau2_environment(dom, task=tasks[0], banking_retrieval_variant="bm25_grep")
        policy_text = env.get_policy()
        for task in tasks:
            if limit is not None and len(trajs) >= limit:
                return trajs, firewall
            firewall.validate_task(benchmark="tau2-bench", domain=dom, task_id=str(task.id))
            user_instr = _format_user_instructions(task)
            expected: list[dict[str, Any]] = []
            if task.evaluation_criteria and task.evaluation_criteria.actions:
                for act in task.evaluation_criteria.actions:
                    if str(getattr(act, "requestor", "assistant")) == "assistant":
                        expected.append(
                            {
                                "name": str(act.name),
                                "arguments": dict(act.arguments or {}),
                            }
                        )
            mut_names = [a["name"] for a in expected if infer_tool_mutating(a["name"])]
            messages = [
                {"role": "system", "content": policy_text},
                {"role": "user", "content": f"Hi, I need help: {user_instr[:320]}"},
            ]
            if mut_names:
                messages.append(
                    {
                        "role": "assistant",
                        "content": f"I found your details. Please confirm you want me to proceed with {mut_names[0]}.",
                    }
                )
                messages.append(
                    {
                        "role": "user",
                        "content": f"Yes, I confirm. Please go ahead with {mut_names[0]}.",
                    }
                )
            trajs.append(
                SourceTrajectory(
                    benchmark="tau2-bench",
                    domain=dom,
                    task_id=str(task.id),
                    policy_text=policy_text,
                    messages=messages,
                    expected_actions=expected,
                    user_instructions=user_instr,
                )
            )
    return trajs, firewall


def build_all_training_datasets(
    *,
    manifest_path: str | Path | None = None,
    output_dir: str | Path,
    trajectories: Sequence[SourceTrajectory] | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """End-to-end builder writing Dual-Mode SFT, Contrastive DPO, & Matched TestGuard SFT JSONL."""
    if trajectories is None:
        trajs, firewall = extract_bootstrap_trajectories_from_tau2_train_fit(
            manifest_path=manifest_path, limit=limit
        )
    else:
        firewall = TrainManifestFirewall(manifest_path)
        trajs = list(trajectories)
        for tr in trajs:
            firewall.validate_task(benchmark=tr.benchmark, domain=tr.domain, task_id=tr.task_id)

    sft_rows = build_dual_mode_sft_examples(trajs, firewall)
    dpo_rows = build_contrastive_dpo_pairs(trajs, firewall)
    tg_rows = build_matched_testguard_sft_examples(trajs, firewall, include_d_inject=False)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    sft_path = out / "dual_mode_sft.jsonl"
    dpo_path = out / "contrastive_dpo.jsonl"
    tg_path = out / "matched_testguard_sft.jsonl"

    _write_jsonl(sft_path, sft_rows)
    _write_jsonl(dpo_path, dpo_rows)
    _write_jsonl(tg_path, tg_rows)

    audit = {
        "schema_version": "s05_train_dataset_audit_v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "manifest_path": str(firewall.manifest_path),
        "manifest_role": "TRAIN_FIT",
        "manifest_payload_sha256": firewall.payload_sha256,
        "source_trajectories_count": len(trajs),
        "source_domains": sorted({t.domain for t in trajs}),
        "counts": {
            "dual_mode_sft": len(sft_rows),
            "interactive_sft": sum(1 for r in sft_rows if r["mode_variant"] == "interactive"),
            "autonomous_condensed_sft": sum(1 for r in sft_rows if r["mode_variant"] == "autonomous_condensed"),
            "contrastive_dpo": len(dpo_rows),
            "matched_testguard_sft": len(tg_rows),
        },
        "files": {
            "dual_mode_sft": {"path": str(sft_path), "sha256": _file_sha256(sft_path)},
            "contrastive_dpo": {"path": str(dpo_path), "sha256": _file_sha256(dpo_path)},
            "matched_testguard_sft": {"path": str(tg_path), "sha256": _file_sha256(tg_path)},
        },
    }
    audit_path = out / "dataset_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return audit


def _render_tracker_input(
    *,
    policy_has_confirm: bool,
    user_turns: int,
    mutating_tools: Sequence[str],
    prefix: Sequence[Mapping[str, Any]],
) -> str:
    lines: list[str] = []
    for m in prefix[-8:]:
        role = str(m.get("role", "")).upper()
        if role == "SYSTEM":
            continue
        content = str(m.get("content") or "").strip().replace("\n", " ")
        lines.append(f"{role}: {content[:280]}")
    return (
        f"policy_requires_confirm={policy_has_confirm}\n"
        f"user_turns={user_turns}\n"
        f"mutating_tools={list(mutating_tools)[:15]}\n"
        f"recent_dialogue:\n" + "\n".join(lines) + "\nEmit JSON AuthorityDelta."
    )


def _render_plain_context(messages: Sequence[Mapping[str, Any]], policy_text: str) -> str:
    lines = [f"[SYSTEM] {policy_text[:1500]}"]
    for m in messages:
        role = str(m.get("role", "")).upper()
        if role == "SYSTEM":
            continue
        lines.append(f"[{role}] {str(m.get('content') or '')[:400]}")
    return "\n".join(lines)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="build_train_dataset",
        description="Build zero-leakage Path 2 Dual-Mode SFT, Contrastive DPO, and matched TestGuard SFT datasets from tau2_train_fit ONLY.",
    )
    p.add_argument(
        "--manifest",
        default=None,
        help="Path to SHA-256 locked tau2_train_fit.json (defaults to $S05_MANIFESTS_DIR/tau2_train_fit.json)",
    )
    p.add_argument("--output-dir", required=True, help="Output directory for JSONL & audit JSON")
    p.add_argument("--limit", type=int, default=None, help="Optional cap on source tasks")
    args = p.parse_args(argv)
    audit = build_all_training_datasets(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        limit=args.limit,
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
