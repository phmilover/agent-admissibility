"""Small, auditable risk score for review-queue prioritization.

HYPOTHESIS: uncertainty at the observed opening token or named argument value is
more diagnostic than whole-call uncertainty after short spans are reliability
shrunk and small structural mismatch signals are included.

The public validation comparison to report is the named whole-call ablation.
Short/empty spans and the small number of slice errors limit the conclusion;
this score is not intended to auto-block calls.
"""

import json
import math
import sys


ABLATION_NAME = "whole_call_only"
FAILURE_MODE = "short_or_empty_localized_span"
BUSINESS_USE = "review_queue_prioritization"
AUTO_BLOCKING_READY = False

_SUMMARY_KEYS = ("n", "mean_nll", "sum_nll", "min_margin")
_NAME_KEYS = (
    "argument_name", "parameter_name", "field_name", "target_argument",
    "target_parameter", "target_field",
)
_GROUP_MAP_KEYS = (
    "parameter_values", "value_groups", "per_parameter", "arguments",
    "parameters", "values",
)


def _number(value, default=0.0):
    """Return a finite float without allowing booleans or exceptional values."""
    if isinstance(value, bool):
        return default
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


def _clip(value, low, high):
    return min(high, max(low, value))


def _is_summary(value):
    return isinstance(value, dict) and any(key in value for key in _SUMMARY_KEYS)


def _uncertainty(group):
    """Length-normalized, clipped uncertainty from one supplied token group."""
    if not isinstance(group, dict):
        return 0.0, 0.0
    n = max(0.0, _number(group.get("n"), 0.0))
    mean_nll = _number(group.get("mean_nll"), 0.0)
    sum_mean = _number(group.get("sum_nll"), mean_nll * max(n, 1.0)) / max(n, 1.0)
    negative_margin = -_number(group.get("min_margin"), 0.0)
    value = 0.50 * mean_nll + 0.30 * sum_mean + 0.20 * negative_margin
    return _clip(value, -2.0, 6.0), n


def _target_kind(record):
    target = str(record.get("target", "")).strip().lower()
    if target in ("early", "finish", "premature", "premature_finish"):
        return "early"
    return target


def _named_value_group(record):
    """Find the explicitly named argument group; fall back deterministically."""
    name = None
    for key in _NAME_KEYS:
        candidate = record.get(key)
        if isinstance(candidate, str) and candidate:
            name = candidate
            break

    mappings = []
    for key in _GROUP_MAP_KEYS:
        value = record.get(key)
        if isinstance(value, dict) and not _is_summary(value):
            mappings.append(value)

    if name is not None:
        for mapping in mappings:
            if name in mapping:
                value = mapping[name]
                return (value if _is_summary(value) else None), True, value is None
        if mappings:
            return None, True, True

    for key in ("value", "argument_value", "parameter_value", "named_value"):
        if key in record:
            value = record.get(key)
            return (value if _is_summary(value) else None), True, value is None

    for mapping in mappings:
        for key in sorted(mapping, key=lambda item: str(item)):
            value = mapping[key]
            if _is_summary(value):
                return value, True, False
    return None, False, False


def risk(record):
    whole_call_uncertainty, _ = _uncertainty(record.get("all_call"))
    kind = _target_kind(record)

    if kind == "early":
        local_group = record.get("actual_open")
        local_observed = _is_summary(local_group)
        omitted = False
    else:
        local_group, local_observed, omitted = _named_value_group(record)

    local_uncertainty, local_n = _uncertainty(local_group)
    if not local_observed:
        local_uncertainty = whole_call_uncertainty
        local_n = 0.0

    local_reliability = local_n / (local_n + 2.0)
    shrunk_uncertainty = local_reliability * local_uncertainty + (1.0 - local_reliability) * whole_call_uncertainty

    structural_risk = 0.0
    actual_open = record.get("actual_open")
    first_open = record.get("first_open")
    if kind == "early" and _is_summary(actual_open) and _is_summary(first_open):
        structural_risk += 0.10 if actual_open != first_open else 0.0

    output_length = max(0.0, _number(record.get("output_length"), 0.0))
    open_position = max(0.0, _number(record.get("open_position"), 0.0))
    if kind == "early" and output_length > 0.0:
        structural_risk += 0.08 * _clip(open_position / output_length, 0.0, 1.0)

    if kind != "early" and (omitted or (local_observed and local_n <= 0.0)):
        structural_risk += 0.12

    risk = shrunk_uncertainty + structural_risk
    if not math.isfinite(risk): risk = 0.0
    return float(risk)


if __name__ == "__main__":
    for line in sys.stdin:
        record = json.loads(line)
        risk_value = risk(record)
        if not math.isfinite(risk_value): risk = 0.0
        else: risk = risk_value
        print(float(risk), flush=True)
