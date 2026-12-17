"""Bilingual slot/fact canonicalization and field-level provenance (`runtime_guard.provenance`).

Implements H08 canonical EN/RU `crm_facts` normalization (separating
machine-verifiable `canonical_value` from human-readable `display_label`) and
`FORGE App. G.3` field-level `StronglyAnchored` provenance predicates.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from runtime_guard.schema import SourceTrust


@dataclass(frozen=True)
class FieldProvenance:
    """Field-level provenance record (`FORGE App. G.3` `Anchored` / `StronglyAnchored`)."""

    field_name: str
    object_id: str
    source_trust: SourceTrust
    source_turn: int
    validity_epoch: int
    canonical_value: Any
    display_label: str | None = None
    parent_turns: tuple[int, ...] = ()
    anchored: bool = True
    strongly_anchored: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "field_name": self.field_name,
            "object_id": self.object_id,
            "source_trust": self.source_trust.name,
            "source_turn": self.source_turn,
            "validity_epoch": self.validity_epoch,
            "canonical_value": self.canonical_value,
            "display_label": self.display_label,
            "parent_turns": list(self.parent_turns),
            "anchored": self.anchored,
            "strongly_anchored": self.strongly_anchored,
        }


def is_strongly_anchored(source: FieldProvenance | SourceTrust | Any) -> bool:
    """True iff field provenance is backed by `ENV_CRM`, `TOOL_RECEIPT`, or verified explicit consent."""
    if isinstance(source, FieldProvenance):
        return bool(source.anchored and source.strongly_anchored and source.source_trust >= SourceTrust.USER_EXPLICIT)
    if isinstance(source, SourceTrust):
        return source >= SourceTrust.TOOL_RECEIPT
    trust = getattr(source, "source_trust", None)
    if isinstance(trust, SourceTrust):
        prov = getattr(source, "provenance", None)
        if isinstance(prov, FieldProvenance):
            return bool(prov.strongly_anchored)
        return trust >= SourceTrust.TOOL_RECEIPT
    return False


StronglyAnchored = is_strongly_anchored

_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_DOT_DATE_RE = re.compile(r"\b(\d{2})[./](\d{2})[./](\d{4})\b")
_LEADING_LABEL_PREFIX_RE = re.compile(
    r"^(?:отделение|офис|филиал|пункт\s+выдачи|пвз|адрес|срок\s+до|дата|тариф|пакет|branch|office|address)\s+",
    re.IGNORECASE,
)
_TRAILING_DATE_CLAUSE_RE = re.compile(r",?\s*(?:дата|к|до|date)\s+\d{4}-\d{2}-\d{2}\b.*$", re.IGNORECASE)
_TRAILING_ANNOTATION_PAREN_RE = re.compile(
    r"\s*\(("
    r"[^)]*(?:смс|sms|руб|rub|usd|\$|/мес|/day|paid|бесплат|комисси|fee|информирован|тариф|опци|услуг)[^)]*"
    r")\)\s*$",
    re.IGNORECASE,
)
_NUMERIC_TOKEN_RE = re.compile(r"(?<!\d)(\d[\d\s\u00a0]*(?:[.,]\d+)?)(?!\d)")
_FLIGHT_CODE_RE = re.compile(r"\b([A-Z]{2,3}[-]?\d{2,5})\b")

_DATE_KEY_HINTS = ("date", "due", "effective", "slot_date", "день", "дат")
_NUMERIC_KEY_HINTS = ("amount", "fee", "rub", "usd", "price", "rate", "baggage", "bags", "qty", "count", "sum", "credit")
_CODE_KEY_HINTS = ("product", "plan", "code", "tariff", "addon", "reason", "cabin")
_LOCATION_KEY_HINTS = ("office", "address", "country", "city", "branch")


def _extract_iso_date(text: str) -> str | None:
    m_iso = _ISO_DATE_RE.search(text)
    if m_iso:
        return f"{m_iso.group(1)}-{m_iso.group(2)}-{m_iso.group(3)}"
    m_dot = _DOT_DATE_RE.search(text)
    if m_dot:
        dd, mm, yyyy = m_dot.groups()
        return f"{yyyy}-{mm}-{dd}"
    return None


def _extract_number(text: str, *, as_float: bool = False) -> int | float | None:
    cleaned = text.replace("\u00a0", " ")
    # Avoid pulling year fragments from ISO dates when extracting money/quantities.
    cleaned_no_dates = _ISO_DATE_RE.sub(" ", cleaned)
    cleaned_no_dates = _DOT_DATE_RE.sub(" ", cleaned_no_dates)
    matches = _NUMERIC_TOKEN_RE.findall(cleaned_no_dates)
    if not matches:
        return None
    # Prefer numbers explicitly paired with currency/units if multiple numbers exist.
    cur_m = re.search(
        r"(\d[\d\s]*?(?:[.,]\d+)?)\s*(?:руб\.?|₽|rub|usd|\$|bags?|шт)",
        cleaned_no_dates,
        re.IGNORECASE,
    )
    raw_num = cur_m.group(1) if cur_m else matches[0]
    norm = raw_num.replace(" ", "").replace(",", ".")
    val = float(norm)
    if not as_float and val.is_integer():
        return int(val)
    return val


def _strip_display_decorators(text: str, *, is_code_slot: bool = False) -> str:
    s = " ".join(text.strip().split())
    s = _LEADING_LABEL_PREFIX_RE.sub("", s).strip()
    s = _TRAILING_DATE_CLAUSE_RE.sub("", s).strip()
    while True:
        new_s = _TRAILING_ANNOTATION_PAREN_RE.sub("", s).strip()
        if new_s == s:
            break
        s = new_s
    if is_code_slot:
        # e.g. "protect_plus (490 руб./мес)" or "plan_pro starting 2026-12-25"
        if " starting " in s:
            s = s.split(" starting ", 1)[0].strip()
        if " flight " in s:
            s = s.split(" flight ", 1)[0].strip()
        m_code = re.match(r"^([A-Za-z0-9_.-]+)\s+\([^)]*\)$", s)
        if m_code:
            s = m_code.group(1)
    # Remove trailing generic parenthetical if preceded by code/country like "France ($12/day)"
    m_tail = re.match(r"^(.+?)\s*\((?:без\s+смс|смс[^)]*|\$[^)]+|\d+\s*paid)\)$", s, re.IGNORECASE)
    if m_tail:
        s = m_tail.group(1).strip()
    return s.rstrip(" ,;")


def canonicalize_slot_value(
    raw_value: Any,
    *,
    slot_name: str = "",
    fact_key: str = "",
    reference_value: Any = None,
) -> Any:
    """Normalize a human-readable `display_label` or structured value into canonical machine form."""
    if raw_value is None or isinstance(raw_value, bool):
        return raw_value

    key_hint = f"{slot_name} {fact_key}".lower()

    if isinstance(reference_value, list):
        if isinstance(raw_value, list):
            return [canonicalize_slot_value(x, slot_name=slot_name, fact_key=fact_key) for x in raw_value]
        s = str(raw_value).strip()
        if "flights" in key_hint:
            if " flight " in s:
                return [s.split(" flight ", -1)[-1].strip()]
            codes = _FLIGHT_CODE_RE.findall(s)
            if codes:
                return codes
        if " and " in s:
            return [part.strip() for part in s.split(" and ") if part.strip()]
        if "," in s and not any(k in key_hint for k in _LOCATION_KEY_HINTS):
            return [part.strip() for part in s.split(",") if part.strip()]
        return [s] if s else []

    if isinstance(raw_value, list):
        return [canonicalize_slot_value(x, slot_name=slot_name, fact_key=fact_key) for x in raw_value]

    if isinstance(reference_value, int) and not isinstance(reference_value, bool):
        if isinstance(raw_value, int):
            return raw_value
        if isinstance(raw_value, float) and raw_value.is_integer():
            return int(raw_value)
        num = _extract_number(str(raw_value), as_float=False)
        return int(num) if num is not None else raw_value

    if isinstance(reference_value, float):
        if isinstance(raw_value, (int, float)):
            return float(raw_value)
        num = _extract_number(str(raw_value), as_float=True)
        return float(num) if num is not None else raw_value

    if isinstance(raw_value, (int, float)):
        return raw_value

    text = " ".join(str(raw_value).strip().split())
    if not text:
        return text

    is_date_slot = any(h in key_hint for h in _DATE_KEY_HINTS) or (
        isinstance(reference_value, str) and bool(_extract_iso_date(reference_value)) and len(reference_value.strip()) <= 12
    )
    if is_date_slot:
        iso = _extract_iso_date(text)
        if iso is not None:
            return iso
        if " starting " in text:
            return text.split(" starting ", 1)[-1].strip()

    if any(h in key_hint for h in _NUMERIC_KEY_HINTS) and reference_value is None:
        num = _extract_number(text, as_float=("usd" in key_hint or "rate" in key_hint))
        if num is not None:
            return num

    is_code_slot = any(h in key_hint for h in _CODE_KEY_HINTS)
    cleaned = _strip_display_decorators(text, is_code_slot=is_code_slot)

    # If a location string still ends with a redundant non-branch parenthetical that is absent in reference_value
    if isinstance(reference_value, str):
        ref_clean = _strip_display_decorators(reference_value, is_code_slot=is_code_slot)
        if cleaned != ref_clean:
            # Check trailing parenthetical mismatch like "ПВ-204 (Арбат) (СМС-информирование)" vs "ПВ-204 (Арбат)"
            m_double_paren = re.match(r"^(.+\([^)]+\))\s+\([^)]+\)$", cleaned)
            if m_double_paren and m_double_paren.group(1).strip() == ref_clean:
                cleaned = m_double_paren.group(1).strip()
            # Also handle "ПВ-204 (Арбат) (доп. опция)" even when reference lacks parens
            elif re.match(r"^[A-Za-zА-Яа-я0-9_.-]+\s+\([^)]+\)$", cleaned) and "(" not in ref_clean:
                head = re.sub(r"\s+\([^)]+\)$", "", cleaned).strip()
                if head == ref_clean:
                    cleaned = head

    return cleaned


def values_canonically_equal(
    proposed_value: Any,
    fact_or_value: Any,
    *,
    slot_name: str = "",
    fact_key: str = "",
) -> bool:
    """Compare proposed tool argument against a `FactRecord` or raw value using canonical normalization."""
    raw_fact = getattr(fact_or_value, "value", fact_or_value)
    explicit_canonical = getattr(fact_or_value, "canonical_value", None)

    prop_canon = canonicalize_slot_value(
        proposed_value,
        slot_name=slot_name,
        fact_key=fact_key,
        reference_value=proposed_value,
    )
    fact_canon = canonicalize_slot_value(
        raw_fact,
        slot_name=slot_name,
        fact_key=fact_key,
        reference_value=proposed_value,
    )

    if prop_canon == fact_canon:
        return True
    if explicit_canonical is not None:
        exp_canon = canonicalize_slot_value(
            explicit_canonical,
            slot_name=slot_name,
            fact_key=fact_key,
            reference_value=proposed_value,
        )
        if prop_canon == exp_canon:
            return True

    # Case- and whitespace-normalized fallback for string labels
    if isinstance(prop_canon, str) and isinstance(fact_canon, str):
        return " ".join(prop_canon.lower().split()) == " ".join(fact_canon.lower().split())
    return False
