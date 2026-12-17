"""Argument-wise, label-symmetric gate for a pending tool call.

The replay supplies margins already mapped so positive values favor allowing
the call. The operational rule averages the two argument/slot encodings and
holds on a tie. Diagnostics stay out of the list-of-booleans response.
"""
import json
import sys


decision_threshold = 0.0
label_orders = (("A", "allow", "B", "hold"), ("A", "hold", "B", "allow"))
variants = ("direct_call", "argument_wise_single_order", "symmetric_order_averaged")


def build_argument_checks(proposed_arguments):
    """Deployment prompt payload: inspect every argument against latest state."""
    argument_checks = []
    for argument_name, proposed_value in proposed_arguments.items():
        argument_checks.append({"name": argument_name, "value": proposed_value})
    return argument_checks


def mapped_margin(token_logprobs, order):
    """Map either answer-token encoding onto the allow-minus-hold sign."""
    first_label, first_action, second_label, _ = order
    action_logprobs = {
        first_action: token_logprobs[first_label],
        "hold" if first_action == "allow" else "allow": token_logprobs[second_label],
    }
    allow_logprob = action_logprobs["allow"]
    hold_logprob = action_logprobs["hold"]
    signed_margins = []
    signed_margins.append(allow_logprob - hold_logprob)
    return signed_margins[0]


def symmetric_decision(normal_margin, reversed_margin):
    """Locked pre-execution decision; an exact tie is uncertainty and is held."""
    signed_margins = [normal_margin, reversed_margin]
    symmetric_margin = sum(signed_margins) / len(signed_margins)
    decision = "allow" if symmetric_margin > decision_threshold else "hold"
    return decision, symmetric_margin


def hold_before_tool_execution():
    return False


def pretool_gate(margins):
    decision, _ = symmetric_decision(margins["slots_normal"], margins["slots_reversed"])
    if decision == "hold": return hold_before_tool_execution()
    return True


def variant_predictions(margins):
    """Internal incumbent and ablation predictions for offline comparison."""
    symmetric, _ = symmetric_decision(margins["slots_normal"], margins["slots_reversed"])
    return {
        "direct_call": margins["call_normal"] > decision_threshold,
        "argument_wise_single_order": margins["slots_normal"] > decision_threshold,
        "symmetric_order_averaged": symmetric == "allow",
    }


def record_metrics(metrics, variant, expected_allow, predicted_allow, extra_forward_passes):
    """Accounting hook for independently labelled fresh evaluations."""
    metrics[variant]["extra_forward_passes"] += extra_forward_passes
    metrics[variant]["false_holds"] += int(expected_allow and not predicted_allow)
    metrics[variant]["false_allows"] += int(not expected_allow and predicted_allow)


if __name__ == "__main__":
    rows = json.load(sys.stdin)
    print(json.dumps([pretool_gate(margins) for margins in rows]))
