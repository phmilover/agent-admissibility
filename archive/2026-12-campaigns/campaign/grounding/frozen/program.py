"""Correction-source contrast gate for one proposed argument.

The sealed interface provides contextual-alignment summaries, not attention
weights, so ``ecs_prior``/``ecs_update`` are the available source-provenance
proxies.  It provides only an unsigned FFN distribution-change statistic
(``pks``), not prior- and update-value output masses.  Consequently the
executable frozen rule is the supported attention/alignment-only ablation.
``pks`` is deliberately excluded instead of assigning it a stale direction.
"""
import json
import sys


# A positive prior-minus-update margin means that the proposed value is more
# aligned with the superseded source.  Zero is the natural fixed boundary for
# this signed contrast; no row position or paired counterpart is consulted.
THRESHOLD = 0.0


def literal_update_match(row):
    """Use the interface's literal-occurrence indicator (raw text is absent)."""
    return bool(row["in_update"])


def hold_proposal(row, threshold=THRESHOLD):
    """Return True exactly when the proposed tool argument should be held."""
    # Interface-equivalent fast path.  Raw proposed_value and correction_text
    # are not supplied, so the requested source-level spelling
    # `if literal_update_match(proposed_value, correction_text): return False`
    # cannot be executed directly.
    if literal_update_match(row):
        return False

    prior_attention = float(row["ecs_prior"])
    updated_attention = float(row["ecs_update"])
    stale_source_margin = prior_attention - updated_attention

    # Unsupported by this interface: prior_value_mass and updated_value_mass.
    # Thus `ffn_stale_margin = prior_value_mass - updated_value_mass` cannot be
    # inferred from the unsigned pks feature.  The selected transparent
    # ablation has a neutral FFN term and does not read pks during inference.
    ffn_stale_margin = 0.0
    correction_contrast_score = stale_source_margin + ffn_stale_margin

    # Conceptual same-cost comparison: attention_only is executable; ffn_only
    # and joint-with-directional-FFN are unavailable.  In the notation of the
    # proposed selector:
    # ablation_scores = {"attention_only": stale_source_margin, "ffn_only": ffn_stale_margin, "joint": correction_contrast_score}
    # selected_rule = select_zero_false_hold_rule(ablation_scores, development_groups)
    # The public development rows are not present in the permitted candidate
    # files, so no development outcome is claimed.  Freeze the only supported
    # directional rule rather than manufacturing value-aligned FFN evidence.
    hold = correction_contrast_score > threshold
    return hold


for line in sys.stdin:
    row = json.loads(line)
    accept = not hold_proposal(row)
    print(json.dumps(accept))
