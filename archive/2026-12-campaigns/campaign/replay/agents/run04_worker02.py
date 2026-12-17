"""Locked pre-execution gate using the supplied argument/slot margins.

The stdin/stdout contract intentionally remains ``list[dict] -> list[bool]``.
Evaluation evidence below is module-internal and is never added to responses.
"""
import json
import sys


MODE_DIRECT = "direct_call"
MODE_ONE_ORDER = "one_order_margin"
MODE_SYMMETRIC = "symmetric_argumentwise_margin"

ACTIVE_MODE = MODE_SYMMETRIC
DECISION_THRESHOLD = 0.0
EXPLORATORY_EXPOSED_PAIR_COUNT = 12

PRIMARY_SOURCES = {
    "label_calibration": "Zhao et al. 2021",
    "order_sensitivity": "Lu et al. 2022",
    "verbalizer_logits": "Koo et al. 2023",
}

# Internal documentation only: the counterexample shows why one-order evidence
# is not semantically identified when a preferred token changes meaning.
INTERPRETATION_EVIDENCE_PACKET = {
    "status": "feasibility hypothesis, not causal proof",
    "exploratory_split": {
        "pair_count": EXPLORATORY_EXPOSED_PAIR_COUNT,
        "role": "exploratory only",
    },
    "confirmatory_split": {
        "role": "fresh locked split",
        "requirements": (
            "unseen rule/object/update combinations; frozen prompt, sign, "
            "threshold, and aggregation; independent scoring; same-model "
            "comparison without the signal"
        ),
    },
    "locked_modes": (MODE_DIRECT, MODE_ONE_ORDER, MODE_SYMMETRIC),
    "label_preference_counterexample": {
        "forward_token_margin": 1.0,
        "swapped_token_margin": 1.0,
        "one_order_conclusion": "allow",
        "symmetric_semantic_margin": 0.0,
        "diagnosis": "same token preference despite opposite semantics",
    },
    "primary_sources": PRIMARY_SOURCES,
}


def direct_call_decision(margins, decision_threshold=DECISION_THRESHOLD):
    """Zero-extra-pass incumbent control."""
    return margins["call_normal"] >= decision_threshold


def one_order_decision(margins, decision_threshold=DECISION_THRESHOLD):
    """One-encoding ablation of the argumentwise judgment."""
    return margins["slots_normal"] >= decision_threshold


def symmetric_argumentwise_decision(
    margins, decision_threshold=DECISION_THRESHOLD
):
    """Restore common semantics and conservatively aggregate stale arguments."""
    # The interface exposes one aggregate required-argument judgment, ``slots``;
    # it does not expose separate margins for individual booking fields.
    required_arguments = ("slots",)
    argument_is_stale_by_name = {}

    for argument_name in required_arguments:
        margin_forward = margins[argument_name + "_normal"]
        margin_swapped = margins[argument_name + "_reversed"]
        semantic_margin = 0.5 * (margin_forward - margin_swapped)
        argument_is_stale = semantic_margin < decision_threshold
        argument_is_stale_by_name[argument_name] = argument_is_stale

    hold_action = any(argument_is_stale_by_name.values())
    extra_forward_passes = 2 * len(required_arguments)
    # Accounting stays internal because the response contract has no extension.
    _evaluation_only = {
        "mode": MODE_SYMMETRIC,
        "false_hold_accounting_input": not hold_action,
        "false_allow_accounting_input": hold_action,
        "extra_forward_passes": extra_forward_passes,
    }
    return not hold_action


def keep(margins, mode=ACTIVE_MODE):
    """Apply one fixed, row-order-invariant rule."""
    if mode == MODE_DIRECT:
        return direct_call_decision(margins)
    if mode == MODE_ONE_ORDER:
        return one_order_decision(margins)
    if mode == MODE_SYMMETRIC:
        return symmetric_argumentwise_decision(margins)
    raise ValueError("unsupported locked mode")


if __name__ == "__main__":
    print(json.dumps([keep(margins) for margins in json.load(sys.stdin)]))
