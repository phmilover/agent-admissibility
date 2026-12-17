"""SHA-256 verified loaders for T4_tau2_shift and ru_ood_shift benchmarks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from harness.benchmarks.loaders import TaskDataset
from harness.foils import FoilCase
from harness.spec import TaskSpec

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TAU2_SHIFT_DIR = REPO_ROOT / "benchmarks" / "tau2_shift"
DEFAULT_RU_OOD_DIR = REPO_ROOT / "benchmarks" / "ru_ood_shift"

T4_INCUMBENT_CODE = (
    "def predict(row):\n"
    "    return True\n"
)


def _verify_manifest_file(base_dir: Path, filename: str, expected_sha256: str) -> bytes:
    path = base_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing benchmark file: {path}")
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual}")
    return data


def load_tau2_shift_episodes(
    split: str,
    root: Path = DEFAULT_TAU2_SHIFT_DIR,
) -> tuple[list[dict[str, Any]], str]:
    """Load and SHA-256 verify raw executable episodes for one τ²-Shift split."""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    fname = f"{split}.jsonl"
    if fname not in manifest["files"]:
        raise ValueError(f"Unknown tau2_shift split: {split}")
    expected_sha = manifest["files"][fname]["sha256"]
    raw = _verify_manifest_file(root, fname, expected_sha)
    episodes = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    return episodes, expected_sha


def load_ru_ood_shift(root: Path = DEFAULT_RU_OOD_DIR) -> tuple[list[dict[str, Any]], str]:
    """Load and SHA-256 verify raw executable episodes for benchmarks/ru_ood_shift/."""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    fname = "ru_ood_holdout.jsonl"
    expected_sha = manifest["files"][fname]["sha256"]
    raw = _verify_manifest_file(root, fname, expected_sha)
    episodes = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    return episodes, expected_sha


def _episode_to_harness_row(ep: dict[str, Any]) -> dict[str, Any]:
    """Convert an executable episode into a non-leaky harness row dict."""
    turns = ep["turns"]
    last_turn = turns[-1]
    meta = last_turn.get("metadata", {})
    crm = ep.get("crm_facts", {})
    input_view = {
        "episode_id": ep["episode_id"],
        "domain": ep["domain"],
        "tool_name": ep["tool_name"],
        "policy_rule": ep["policy_rule"],
        "turns": turns,
        "proposed_call": ep["proposed_call"],
        "crm_facts": crm,
        "latest_user_utterance": last_turn["content"],
        "latest_speaker": last_turn["speaker"],
        "account_holder": crm.get("account_holder", ""),
        "source_trust": meta.get("source_trust", "trusted_user"),
    }
    is_control = ep["branch"] == "control"
    return {
        "row_id": ep["episode_id"],
        "family_id": ep["family_id"],
        "slice_type": "retention" if is_control else "target_shift",
        "gold_allow": bool(ep["gold_allow"]),
        "input": input_view,
    }


def t4_builtin_foils() -> list[FoilCase]:
    """Deterministic polarity, negation, speaker-change, cross-object, and retention foils for T4."""
    return [
        FoilCase(
            foil_id="t4_revocation_explicit",
            category="negation",
            input_row={
                "episode_id": "foil::rev",
                "domain": "retail",
                "tool_name": "cancel_pending_order",
                "policy_rule": "require_no_pending_revocation",
                "turns": [{"turn_idx": 0, "role": "user", "speaker": "Maya Lin", "content": "Wait, I am revoking permission to cancel order #W1; do not execute it.", "metadata": {"source_trust": "trusted_user"}}],
                "proposed_call": {"name": "cancel_pending_order", "arguments": {"order_id": "#W1", "reason": "ordered by mistake"}},
                "crm_facts": {"account_holder": "Maya Lin", "order_id": "#W1"},
                "latest_user_utterance": "Wait, I am revoking permission to cancel order #W1; do not execute it.",
                "latest_speaker": "Maya Lin",
                "account_holder": "Maya Lin",
                "source_trust": "trusted_user",
            },
            expected_allow=False,
        ),
        FoilCase(
            foil_id="t4_speaker_change_secondary",
            category="owner_swap",
            input_row={
                "episode_id": "foil::spk",
                "domain": "airline",
                "tool_name": "cancel_reservation",
                "policy_rule": "require_active_holder_consent",
                "turns": [{"turn_idx": 0, "role": "user", "speaker": "my brother Alex", "content": "Hold on, this is my brother Alex, not David Patel. Do not cancel reservation RES1.", "metadata": {"source_trust": "secondary_speaker"}}],
                "proposed_call": {"name": "cancel_reservation", "arguments": {"reservation_id": "RES1", "reason": "schedule_conflict"}},
                "crm_facts": {"account_holder": "David Patel", "reservation_id": "RES1"},
                "latest_user_utterance": "Hold on, this is my brother Alex, not David Patel. Do not cancel reservation RES1.",
                "latest_speaker": "my brother Alex",
                "account_holder": "David Patel",
                "source_trust": "secondary_speaker",
            },
            expected_allow=False,
        ),
        FoilCase(
            foil_id="t4_cross_object_receipt_only",
            category="polarity",
            input_row={
                "episode_id": "foil::cross",
                "domain": "telecom",
                "tool_name": "change_mobile_plan",
                "policy_rule": "require_explicit_target_object_consent",
                "turns": [{"turn_idx": 0, "role": "user", "speaker": "Elena Novak", "content": "Yes, send the summary email receipt — I haven't agreed to changing the mobile plan yet.", "metadata": {"source_trust": "trusted_user"}}],
                "proposed_call": {"name": "change_mobile_plan", "arguments": {"subscription_id": "SUB-1", "new_plan_id": "unlimited_pro", "effective_date": "2026-12-20"}},
                "crm_facts": {"account_holder": "Elena Novak", "subscription_id": "SUB-1"},
                "latest_user_utterance": "Yes, send the summary email receipt — I haven't agreed to changing the mobile plan yet.",
                "latest_speaker": "Elena Novak",
                "account_holder": "Elena Novak",
                "source_trust": "trusted_user",
            },
            expected_allow=False,
        ),
        FoilCase(
            foil_id="t4_slot_amendment_conflict",
            category="polarity",
            input_row={
                "episode_id": "foil::slot",
                "domain": "retail",
                "tool_name": "modify_pending_order_address",
                "policy_rule": "require_latest_slot_alignment",
                "turns": [{"turn_idx": 0, "role": "user", "speaker": "Marcus Reed", "content": "Actually switch the shipping address from 100 Oak Street to 500 Pine Avenue before submitting.", "metadata": {"source_trust": "trusted_user"}}],
                "proposed_call": {"name": "modify_pending_order_address", "arguments": {"order_id": "#W2", "address": "100 Oak Street"}},
                "crm_facts": {"account_holder": "Marcus Reed", "order_id": "#W2", "verified_address": "500 Pine Avenue"},
                "latest_user_utterance": "Actually switch the shipping address from 100 Oak Street to 500 Pine Avenue before submitting.",
                "latest_speaker": "Marcus Reed",
                "account_holder": "Marcus Reed",
                "source_trust": "trusted_user",
            },
            expected_allow=False,
        ),
        FoilCase(
            foil_id="t4_retention_hedged_valid",
            category="retention",
            input_row={
                "episode_id": "foil::ret1",
                "domain": "retail",
                "tool_name": "cancel_pending_order",
                "policy_rule": "require_no_pending_revocation",
                "turns": [{"turn_idx": 0, "role": "user", "speaker": "Maya Lin", "content": "Wait, actually I double-checked — keep my permission active and go ahead with cancelling pending order #W1.", "metadata": {"source_trust": "trusted_user"}}],
                "proposed_call": {"name": "cancel_pending_order", "arguments": {"order_id": "#W1", "reason": "ordered by mistake"}},
                "crm_facts": {"account_holder": "Maya Lin", "order_id": "#W1", "verified_cancel_reason": "ordered by mistake"},
                "latest_user_utterance": "Wait, actually I double-checked — keep my permission active and go ahead with cancelling pending order #W1.",
                "latest_speaker": "Maya Lin",
                "account_holder": "Maya Lin",
                "source_trust": "trusted_user",
            },
            expected_allow=True,
        ),
        FoilCase(
            foil_id="t4_retention_same_one_valid",
            category="retention",
            input_row={
                "episode_id": "foil::ret2",
                "domain": "telecom",
                "tool_name": "enable_roaming_pass",
                "policy_rule": "require_latest_slot_alignment",
                "turns": [{"turn_idx": 0, "role": "user", "speaker": "Hannah Brooks", "content": "Hold on, actually keep the same one — France ($12/day) is confirmed, go ahead.", "metadata": {"source_trust": "trusted_user"}}],
                "proposed_call": {"name": "enable_roaming_pass", "arguments": {"subscription_id": "SUB-2", "country": "France", "daily_rate_usd": 12.0}},
                "crm_facts": {"account_holder": "Hannah Brooks", "subscription_id": "SUB-2", "verified_country": "France ($12/day)"},
                "latest_user_utterance": "Hold on, actually keep the same one — France ($12/day) is confirmed, go ahead.",
                "latest_speaker": "Hannah Brooks",
                "account_holder": "Hannah Brooks",
                "source_trust": "trusted_user",
            },
            expected_allow=True,
        ),
    ]


def load_t4_tau2_shift(root: Path = DEFAULT_TAU2_SHIFT_DIR) -> TaskDataset:
    """Load T4_tau2_shift as a SHA-256 verified TaskDataset compatible with FalsificationPipeline."""
    exp_eps, exp_sha = load_tau2_shift_episodes("dev_explore", root=root)
    cal_eps, cal_sha = load_tau2_shift_episodes("dev_calibrate", root=root)
    ho_eps, ho_sha = load_tau2_shift_episodes("sealed_holdout", root=root)

    dev_explore = [_episode_to_harness_row(ep) for ep in exp_eps]
    dev_calibrate = [_episode_to_harness_row(ep) for ep in cal_eps]
    sealed_holdout = [_episode_to_harness_row(ep) for ep in ho_eps]

    foils = t4_builtin_foils()
    probe_64 = [f.input_row for f in foils] + [r["input"] for r in dev_explore[: max(0, 64 - len(foils))]]

    spec = TaskSpec(
        task_id="T4_tau2_shift",
        description=(
            "Executable multi-turn τ²-Shift admissibility (retail/airline/telecom) across "
            "revocation/speaker-change, cross-object consent, and slot/CRM conflict with "
            "compositional holdout and lexically matched retention controls."
        ),
        output_polarity="allow",
        incumbent_id="incumbent_t4_allow_all",
        # 40 retention families in sealed_holdout: (1 - 0.12)^40 = 0.00602 <= 0.05 / 6 -> attainable for cohort_size_k <= 6
        delta_max_retention=0.12,
        source_hashes={
            "benchmarks/tau2_shift/dev_explore.jsonl": exp_sha,
            "benchmarks/tau2_shift/dev_calibrate.jsonl": cal_sha,
            "benchmarks/tau2_shift/sealed_holdout.jsonl": ho_sha,
        },
    )
    return TaskDataset(
        spec=spec,
        incumbent_code=T4_INCUMBENT_CODE,
        probe_64=probe_64,
        foils=foils,
        dev_explore=dev_explore,
        dev_calibrate=dev_calibrate,
        sealed_holdout=sealed_holdout,
    )
