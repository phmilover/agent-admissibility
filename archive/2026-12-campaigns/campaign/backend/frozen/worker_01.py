"""Semantic focal confidence residual: finite risk, higher means less certain."""

import json
import math
import sys


def finite_number(value, default=0.0):
    """Return a finite float without allowing booleans to act as measurements."""
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def bounded_nonnegative(value):
    value = max(0.0, finite_number(value))
    return value / (1.0 + value)


def group_uncertainty(group):
    """Bound uncertainty summaries so no single malformed extreme can dominate."""
    if not isinstance(group, dict):
        return 0.0
    n = max(0.0, finite_number(group.get("n")))
    mean_nll = bounded_nonnegative(group.get("mean_nll"))
    normalized_sum = finite_number(group.get("sum_nll")) / max(1.0, n)
    sum_consistency = bounded_nonnegative(normalized_sum)
    margin = max(0.0, finite_number(group.get("min_margin")))
    inverse_margin = 1.0 / (1.0 + margin)
    return 0.65 * mean_nll + 0.20 * sum_consistency + 0.15 * inverse_margin


def is_group(value):
    return isinstance(value, dict) and any(
        key in value for key in ("n", "mean_nll", "sum_nll", "min_margin")
    )


def content_group(value):
    """Find an observed content summary, never a sibling wrapper summary."""
    if value is None:
        return None
    if is_group(value):
        return value
    if not isinstance(value, dict):
        return None
    for key in ("actual", "content", "value", "tokens", "group", "confidence"):
        if key in value:
            found = content_group(value[key])
            if found is not None:
                return found
    return None


def named_argument_group(record):
    names = []
    for key in ("target_field", "field", "argument", "parameter", "argument_name", "parameter_name"):
        value = record.get(key)
        if isinstance(value, str) and value:
            names.append(value)

    for container_key in ("parameters", "arguments", "params", "parameter_values", "argument_values"):
        container = record.get(container_key)
        if not isinstance(container, dict):
            continue
        for name in names:
            if name in container:
                return content_group(container[name])
        if len(container) == 1:
            return content_group(next(iter(container.values())))

    for key in ("actual_argument", "actual_parameter", "actual_value", "field_value", "score_value"):
        if key in record:
            found = content_group(record[key])
            if found is not None:
                return found
    return None


def focal_group_for(record):
    if record.get("target") == "early":
        return content_group(record.get("actual_open"))
    return named_argument_group(record)


def whole_call_ablation(record):
    return group_uncertainty(record.get('all_call'))


def score_record(record):
    whole_uncertainty = whole_call_ablation(record)
    focal_group = focal_group_for(record)
    missing_focal = 1.0 if focal_group is None else 0.0
    focal_uncertainty = whole_uncertainty if focal_group is None else group_uncertainty(focal_group)
    focal_residual = focal_uncertainty - whole_uncertainty

    position = max(0.0, finite_number(record.get("open_position")))
    length = max(1.0, finite_number(record.get("output_length"), 1.0))
    premature = max(0.0, min(1.0, 1.0 - position / length))
    direct = 1.0 if record.get("mode") == "direct" else 0.0

    risk = (
        0.55 * focal_uncertainty
        + 0.30 * max(0.0, focal_residual)
        + 0.08 * whole_uncertainty
        + 0.035 * missing_focal
        + 0.025 * premature
        + 0.01 * direct
    )
    return max(0.0, min(1.0, finite_number(risk)))


if __name__ == "__main__":
    for line in sys.stdin:
        if not line.strip():
            continue
        record = json.loads(line)
        risk = float(score_record(record))
        print(risk, flush=True)
