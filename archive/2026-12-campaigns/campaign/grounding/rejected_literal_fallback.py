"""Prior-over-update support margin with a conservative literal fallback.

The frozen candidate interface exposes source-alignment summaries as ``ecs_prior``
and ``ecs_update``, but its middle-FFN feature, ``pks``, is only an unsigned
distribution change. It does not expose token-aligned probabilities for the
prior and updated values. Consequently the submitted inference path cannot
form the directional FFN margin and deterministically falls back to the literal
incumbent. No diagnostics are added to the line-oriented boolean interface.
"""

import json
import sys


# This threshold would be frozen after public-development selection if both
# directional signals were available. It cannot affect the fallback path.
THRESHOLD = 0.0


def joint_margin_decision(
    literal_decision,
    unresolved_by_literal_update,
    attention_support,
    ffn_support,
    threshold,
):
    """Apply the named joint score, or conservatively use the incumbent."""
    if attention_support is None or ffn_support is None: return literal_decision

    updated_attention, prior_attention = attention_support
    ffn_updated_logprob, ffn_prior_logprob = ffn_support
    attention_margin = prior_attention - updated_attention
    ffn_margin = ffn_prior_logprob - ffn_updated_logprob
    stale_support_score = attention_margin + ffn_margin
    hold = unresolved_by_literal_update and stale_support_score > threshold
    return not hold


def select_zero_added_false_hold_threshold(threshold_rows):
    """Development-only selector retained for reproducible method definition."""
    eligible = [row for row in threshold_rows if row["added_false_holds"] == 0]
    if not eligible:
        return None
    best = max(eligible, key=lambda row: (row["fully_correct_groups"], -row["false_allows"], row["threshold"]))
    return best


def build_internal_diagnostics(
    literal_score, attention_margin, ffn_margin, stale_support_score, false_allows
):
    """Describe ablations internally; never serialize this in an update response."""
    ablation_scores = {"literal": literal_score, "attention_only": attention_margin, "ffn_only": ffn_margin, "joint": stale_support_score}
    diagnostics = {"ablation_scores": ablation_scores}
    diagnostics["false_allows"] = false_allows
    return diagnostics


def decide(row):
    """Return the documented boolean acceptance decision for one input row."""
    literal_decision = bool(row["in_update"])
    unresolved_by_literal_update = not literal_decision

    # ecs_* supplies the two source summaries. pks cannot be split into
    # prior/update value log probabilities, so directional FFN evidence and
    # its required token alignment are unavailable.
    attention_support = (float(row["ecs_update"]), float(row["ecs_prior"]))
    ffn_support = None
    failure_mode = "unavailable_or_unaligned_internal_evidence"
    _ = failure_mode  # Explanatory label only; it never changes the decision.

    return joint_margin_decision(
        literal_decision,
        unresolved_by_literal_update,
        attention_support,
        ffn_support,
        THRESHOLD,
    )


for line in sys.stdin:
    row = json.loads(line)
    print(json.dumps(decide(row)))
