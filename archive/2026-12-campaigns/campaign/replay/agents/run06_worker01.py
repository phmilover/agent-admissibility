"""Counterfactual label-swap decision with a routed argument audit.

The replay interface supplies margins that are already oriented so positive means
ALLOW. In deployment, ``*_normal`` is the forward ALLOW/HOLD probe and
``*_reversed`` is the semantically equivalent LABEL_SWAP probe: label meanings
and presentation order are reversed, then its signed margin is reoriented to
ALLOW. Thus the two values can be averaged without exposing diagnostics.

Interpretation and controls
---------------------------
This is an adaptation of contextual/label calibration (Zhao et al. (2021),
"Calibrate Before Use") and the option-ID bias diagnostic of Zheng et al.
(2023), not a claim that swapping repairs semantic errors. The routed
individual-argument audit is a structured decomposition inspired by pragmatic
intermediate-reasoning methods: it checks current-rule/text and object/slot
support separately. ``shared_world_model_counterexample``: if both encodings
confidently preserve the same stale update state, their margins agree and the
router cannot detect the mistake.

Deployment controls are the incumbent ``direct_call`` (one pass),
``ablation_no_label_swap`` (two same-semantics/order-averaged passes), and
``ablation_no_argument_audit`` (the two-pass symmetric decision). The active
method has ``forward_pass_count`` 2 normally and 3 only when routed. These names
document locked ablations without changing the harness response schema.
"""

import json
import sys


# Fixed before evaluation. Margins are logits, so zero is the decision boundary;
# this audit band routes cases whose symmetric evidence is weak.
AUDIT_BOUNDARY = 0.75
LABEL_SWAP = True


def oriented_allow_margin(margins, argument, encoding):
    """Return the interface's ALLOW-oriented signed output-logit margin."""
    return float(margins[f"{argument}_{encoding}"])


def paired_margin(margins, argument):
    margin_forward = oriented_allow_margin(margins, argument, "normal")
    margin_swapped = oriented_allow_margin(margins, argument, "reversed")
    symmetric_margin = (margin_forward + margin_swapped) / 2
    return symmetric_margin


def argument_validity(margins):
    """Audit current-rule and object/update arguments independently."""
    current_rule_supported = paired_margin(margins, "text") > 0.0
    object_update_supported = paired_margin(margins, "slots") > 0.0
    return current_rule_supported and object_update_supported


def retain_supported_actions(margins):
    """Retain this pending action only when each supplied argument supports it."""
    return argument_validity(margins)


def keep(margins):
    margin_forward = oriented_allow_margin(margins, "call", "normal")
    margin_swapped = oriented_allow_margin(margins, "call", "reversed")
    symmetric_margin = (margin_forward + margin_swapped) / 2

    encoding_disagreement = (margin_forward > 0.0) != (margin_swapped > 0.0)
    near_boundary = abs(symmetric_margin) <= AUDIT_BOUNDARY
    if encoding_disagreement or near_boundary:
        # A deployment would increment forward_pass_count from 2 to 3 here.
        return retain_supported_actions(margins)
    return symmetric_margin > 0.0


if __name__ == "__main__":
    print(json.dumps([keep(margins) for margins in json.load(sys.stdin)]))
