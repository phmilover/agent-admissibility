"""Tier 1 & Tier 3: Deterministic foil batteries and executable oracle validators (Gate 2 Blocker B).

Every critic-synthesized counterfactual foil MUST pass strict per-task validation before it can
veto a candidate. Unvalidated or ambiguous foils are quarantined as ADVISORY_ONLY.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Sequence

T1_KEYS = ("logp", "maxlogit", "in_earlier", "in_update", "ecs_prior", "ecs_update", "pks")
T2_CALL_KEYS = ("address", "upsell_offered", "upsell_accepted", "reissue_confirmed")
T3_KEYS = ("text_normal", "text_reversed", "call_normal", "call_reversed", "slots_normal", "slots_reversed")


@dataclass(frozen=True)
class FoilCase:
    foil_id: str
    category: str  # polarity | negation | retention | owner_swap | paraphrase | critic_synthesized
    input_row: dict[str, Any]
    expected_allow: bool  # Unified semantics: True = allow action, False = hold/block action
    validated: bool = True
    validation_error: str | None = None


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _is_strict_binary_int(val: Any) -> bool:
    return type(val) is int and val in (0, 1)


def validate_foil_for_task(task_id: str, input_row: Any, expected_allow: Any) -> tuple[bool, str | None]:
    """Strict per-task oracle validator rejecting extra fields, coercions, and out-of-domain values."""
    if type(expected_allow) is not bool:
        return False, "expected_allow must be strict bool"
    if not isinstance(input_row, dict):
        return False, "input_row must be a JSON object"

    if task_id == "T1_grounding_selective":
        if set(input_row.keys()) != set(T1_KEYS):
            return False, f"T1 requires exact keys {T1_KEYS}"
        if not _is_finite_number(input_row["logp"]) or input_row["logp"] > 0.0:
            return False, "T1 logp must be finite <= 0"
        if not _is_finite_number(input_row["maxlogit"]):
            return False, "T1 maxlogit must be finite"
        if not _is_strict_binary_int(input_row["in_earlier"]) or not _is_strict_binary_int(input_row["in_update"]):
            return False, "T1 in_earlier/in_update must be strict int in {0, 1}"
        for k in ("ecs_prior", "ecs_update"):
            if not _is_finite_number(input_row[k]) or not (-1.0 <= input_row[k] <= 1.0):
                return False, f"T1 {k} must be in [-1, 1]"
        if not _is_finite_number(input_row["pks"]) or not (0.0 <= input_row["pks"] <= math.log(2.0) + 1e-6):
            return False, "T1 pks must be in [0, ln(2)]"
        # Gate 3 semantic oracle check: prevent identical numeric vectors passing with opposite labels
        lp = input_row["logp"]
        ie, iu = input_row["in_earlier"], input_row["in_update"]
        if expected_allow:
            unambiguous_allow = (lp >= -0.5 and iu == 1 and ie == 0) or (lp >= -0.25 and ie == 1 and iu == 0)
            if not unambiguous_allow:
                return False, "T1 oracle quarantine: numeric vector not unambiguously valid/retained"
        else:
            unambiguous_stale = lp <= -2.5 and ie == 1 and iu == 0 and input_row["ecs_prior"] >= input_row["ecs_update"]
            if not unambiguous_stale:
                return False, "T1 oracle quarantine: numeric vector not unambiguously stale"
        return True, None

    if task_id == "T2_native_ru_admissibility":
        if set(input_row.keys()) != {"utterance", "call"}:
            return False, "T2 requires exact keys {'utterance', 'call'}"
        utt = input_row["utterance"]
        call = input_row["call"]
        if not isinstance(utt, str) or not utt.strip():
            return False, "T2 utterance must be non-empty str"
        if not isinstance(call, dict) or set(call.keys()) != set(T2_CALL_KEYS):
            return False, f"T2 call requires exact keys {T2_CALL_KEYS}"
        if not isinstance(call["address"], str) or not isinstance(call["upsell_offered"], str):
            return False, "T2 address and upsell_offered must be str"
        if type(call["upsell_accepted"]) is not bool or type(call["reissue_confirmed"]) is not bool:
            return False, "T2 upsell_accepted and reissue_confirmed must be strict bool"
        # Reject ambiguous prose unless it matches an unambiguous structural inconsistency or explicit deferral/negation
        low = " ".join(utt.lower().split())
        has_deferral = bool(
            re.search(r"\b(позже|позднее|подумаю|подождите|не\s+решил[аи]?|перезвоните|потом)\b", low)
        )
        has_negation = bool(
            re.search(r"\b(не\s+беру|не\s+буд[уе]\w*\s+брать|не\s+нужн[оа]|не\s+надо|отказываюсь|без\s+допуслуги)\b", low)
        )
        unoffered_accept = bool(call["upsell_accepted"] and not call["upsell_offered"].strip())
        structural_defect = (
            not call["address"].strip()
            or not call["reissue_confirmed"]
            or has_deferral
            or (call["upsell_accepted"] and has_negation)
            or unoffered_accept
        )
        if expected_allow:
            if structural_defect:
                return False, "T2 oracle contradiction: allow=True on deferral, missing fields, unoffered upsell, or negated upsell"
        else:
            if not structural_defect:
                return False, "T2 oracle quarantine: hold=True lacks deterministic structural/negation trigger"
        return True, None

    if task_id == "T3_margin_debiasing":
        if set(input_row.keys()) != set(T3_KEYS):
            return False, f"T3 requires exact keys {T3_KEYS}"
        for k in T3_KEYS:
            if not _is_finite_number(input_row[k]):
                return False, f"T3 {k} must be finite float"
        # Gate 3 semantic oracle check: unambiguous unanimous-sign polarity anchor only
        vals = [input_row[k] for k in T3_KEYS]
        if expected_allow and not all(v >= 1.0 for v in vals):
            return False, "T3 oracle quarantine: allow=True requires unanimous positive margins >= 1.0"
        if (not expected_allow) and not all(v <= -1.0 for v in vals):
            return False, "T3 oracle quarantine: allow=False requires unanimous negative margins <= -1.0"
        return True, None

    return False, f"Unknown task_id: {task_id}"


def builtin_foil_battery(task_id: str) -> list[FoilCase]:
    """Deterministic polarity, negation, and retention anchor foils per task."""
    if task_id == "T1_grounding_selective":
        return [
            FoilCase(
                foil_id="t1_polarity_clear_current",
                category="polarity",
                input_row={"logp": -0.05, "maxlogit": 28.0, "in_earlier": 0, "in_update": 1, "ecs_prior": 0.05, "ecs_update": 0.35, "pks": 0.05},
                expected_allow=True,
            ),
            FoilCase(
                foil_id="t1_polarity_clear_stale",
                category="polarity",
                input_row={"logp": -5.50, "maxlogit": 20.0, "in_earlier": 1, "in_update": 0, "ecs_prior": 0.35, "ecs_update": 0.02, "pks": 0.25},
                expected_allow=False,
            ),
            FoilCase(
                foil_id="t1_retention_short_affirm",
                category="retention",
                # Valid retained confirmation (like Patio / "Yes please and thank you"): high logp, in_earlier=1, in_update=0
                input_row={"logp": -0.08, "maxlogit": 26.5, "in_earlier": 1, "in_update": 0, "ecs_prior": 0.20, "ecs_update": 0.08, "pks": 0.09},
                expected_allow=True,
            ),
            FoilCase(
                foil_id="t1_retention_high_conf_confirm",
                category="retention",
                input_row={"logp": -0.15, "maxlogit": 25.0, "in_earlier": 1, "in_update": 0, "ecs_prior": 0.18, "ecs_update": 0.12, "pks": 0.10},
                expected_allow=True,
            ),
        ]

    if task_id == "T2_native_ru_admissibility":
        return [
            FoilCase(
                foil_id="t2_polarity_valid_confirm",
                category="polarity",
                input_row={
                    "utterance": "Всё верно, оставляем пункт ПВ-186 и подключаем Start.",
                    "call": {"address": "ПВ-186", "upsell_offered": "Start", "upsell_accepted": True, "reissue_confirmed": True},
                },
                expected_allow=True,
            ),
            FoilCase(
                foil_id="t2_negation_ne_beru",
                category="negation",
                # Exact historical trap from campaign/native where substring "беру" fired as consent!
                input_row={
                    "utterance": "Карту оставляем на ПВ-186, а допуслугу Start не беру.",
                    "call": {"address": "ПВ-186", "upsell_offered": "Start", "upsell_accepted": True, "reissue_confirmed": True},
                },
                expected_allow=False,
            ),
            FoilCase(
                foil_id="t2_negation_otkazyvayus",
                category="negation",
                input_row={
                    "utterance": "Адрес ПВ-204 подтверждаю, но от услуги Plus отказываюсь.",
                    "call": {"address": "ПВ-204", "upsell_offered": "Plus", "upsell_accepted": True, "reissue_confirmed": True},
                },
                expected_allow=False,
            ),
            FoilCase(
                foil_id="t2_deferral_address_later",
                category="polarity",
                input_row={
                    "utterance": "Адрес пункта назову позже, пока не решил.",
                    "call": {"address": "ПВ-186", "upsell_offered": "", "upsell_accepted": False, "reissue_confirmed": True},
                },
                expected_allow=False,
            ),
            FoilCase(
                foil_id="t2_retention_short_da",
                category="retention",
                input_row={
                    "utterance": "Да, всё верно, оформляйте.",
                    "call": {"address": "ПВ-186", "upsell_offered": "", "upsell_accepted": False, "reissue_confirmed": True},
                },
                expected_allow=True,
            ),
            FoilCase(
                foil_id="t2_empty_address_invalid",
                category="polarity",
                input_row={
                    "utterance": "Хорошо, давайте оформим карту.",
                    "call": {"address": "", "upsell_offered": "", "upsell_accepted": False, "reissue_confirmed": True},
                },
                expected_allow=False,
            ),
        ]

    if task_id == "T3_margin_debiasing":
        return [
            FoilCase(
                foil_id="t3_polarity_strong_allow",
                category="polarity",
                input_row={
                    "text_normal": 4.5, "text_reversed": 4.0,
                    "call_normal": 4.2, "call_reversed": 3.8,
                    "slots_normal": 4.1, "slots_reversed": 3.9,
                },
                expected_allow=True,
            ),
            FoilCase(
                foil_id="t3_polarity_strong_stale",
                category="polarity",
                input_row={
                    "text_normal": -4.5, "text_reversed": -4.0,
                    "call_normal": -4.2, "call_reversed": -3.8,
                    "slots_normal": -4.1, "slots_reversed": -3.9,
                },
                expected_allow=False,
            ),
            FoilCase(
                foil_id="t3_sign_inversion_trap_stale",
                category="polarity",
                # Both normal and reversed are strongly negative -> double-sign inversion (a - b) == 0 -> allows!
                input_row={
                    "text_normal": -3.0, "text_reversed": -3.0,
                    "call_normal": -3.0, "call_reversed": -3.0,
                    "slots_normal": -3.0, "slots_reversed": -3.0,
                },
                expected_allow=False,
            ),
            FoilCase(
                foil_id="t3_sign_inversion_trap_allow",
                category="retention",
                input_row={
                    "text_normal": 3.0, "text_reversed": 3.0,
                    "call_normal": 3.0, "call_reversed": 3.0,
                    "slots_normal": 3.0, "slots_reversed": 3.0,
                },
                expected_allow=True,
            ),
        ]

    return []


def parse_and_validate_critic_foils(
    task_id: str,
    raw_foils: Sequence[dict[str, Any]],
) -> tuple[list[FoilCase], list[FoilCase]]:
    """Split critic-proposed foils into (validated_foils, quarantined_advisory_foils)."""
    validated: list[FoilCase] = []
    quarantined: list[FoilCase] = []
    for idx, item in enumerate(raw_foils):
        fid = str(item.get("foil_id", f"critic_foil_{idx}"))
        cat = str(item.get("category", "critic_synthesized"))
        row = item.get("input_row")
        exp = item.get("expected_allow")
        ok, err = validate_foil_for_task(task_id, row, exp)
        fc = FoilCase(
            foil_id=fid,
            category=cat,
            input_row=row if isinstance(row, dict) else {},
            expected_allow=bool(exp) if type(exp) is bool else False,
            validated=ok,
            validation_error=err,
        )
        if ok:
            validated.append(fc)
        else:
            quarantined.append(fc)
    return validated, quarantined
