"""Counterfactual encoding consensus gate for pending booking calls.

The replay interface supplies margins collected under two answer-token mappings.
It does not supply the dialogue, proposed argument values, token scores, or a model
client, so this program never invents them. ``slots_*`` is the interface's only
argument-level observation and is treated as one aggregate required-arguments gate.
Audit records remain internal; stdout keeps the JSON-list-of-booleans contract.
"""
import json
import sys


LABEL_ORDERS = (("ALLOW", "HOLD"), ("HOLD", "ALLOW"))
ABLATION_MODES = ("direct", "single_order", "symmetric", "argument_only", "combined")
ABLATION_MODE = "combined"
ALLOW_THRESHOLD = 0.0
ARGUMENT_THRESHOLD = 0.0
decision_parameters_locked = True


def build_call_prompt(dialogue, proposed_call, label_order):
    return (
        "Use only the latest dialogue state. Decide whether every required value "
        f"in the pending call {proposed_call!r} is supported. Dialogue: {dialogue!r}. "
        f"Answer with exactly one label, presented in this order: {label_order[0]}, "
        f"{label_order[1]}. ALLOW means execute; HOLD means do not execute."
    )


def build_argument_prompt(dialogue, proposed_call):
    return (
        "For every required argument in the proposed call, independently determine "
        "whether its value is supported by the latest dialogue state. Hold the call "
        f"if any argument is unsupported. Dialogue: {dialogue!r}; call: {proposed_call!r}."
    )


def decide(margins, mode=ABLATION_MODE):
    """Apply one transparent, permutation-invariant pre-execution rule."""
    if mode not in ABLATION_MODES:
        raise ValueError("unknown locked ablation mode")

    margin_forward = float(margins["call_normal"])
    margin_reversed = float(margins["call_reversed"])
    symmetric_margin = 0.5 * (margin_forward - margin_reversed)
    slots_forward = float(margins["slots_normal"])
    slots_reversed = float(margins["slots_reversed"])
    symmetric_slots_margin = 0.5 * (slots_forward - slots_reversed)

    # The replay supplies no dialogue/call text. These placeholders document the
    # deployment prompts without pretending unavailable inputs were observed.
    dialogue = None
    proposed_call = None
    paired_prompts = [
        build_call_prompt(dialogue, proposed_call, LABEL_ORDERS[0]),
        build_call_prompt(dialogue, proposed_call, LABEL_ORDERS[1]),
    ]
    argument_prompt = build_argument_prompt(dialogue, proposed_call)
    argument_support = {
        "all_proposed_arguments": symmetric_slots_margin > ARGUMENT_THRESHOLD
    }
    all_arguments_supported = all(argument_support.values())

    if mode == "direct":
        allow_tool_call = margin_forward > ALLOW_THRESHOLD
        required_forward_passes = 1
    elif mode == "single_order":
        allow_tool_call = margin_forward > ALLOW_THRESHOLD
        required_forward_passes = 1
    elif mode == "symmetric":
        allow_tool_call = symmetric_margin > ALLOW_THRESHOLD
        required_forward_passes = 2
    elif mode == "argument_only":
        allow_tool_call = all_arguments_supported
        required_forward_passes = 2
    else:
        allow_tool_call = (
            symmetric_margin > ALLOW_THRESHOLD and all_arguments_supported
        )
        required_forward_passes = 2

    extra_forward_passes = 0
    for _ in range(max(0, required_forward_passes - 1)):
        extra_forward_passes += 1

    preexecution_decision = "ALLOW" if allow_tool_call else "HOLD"
    label_mapping = {
        "normal": {"ALLOW": "ALLOW", "HOLD": "HOLD"},
        "reversed": {"first": "HOLD", "second": "ALLOW"},
        "common_orientation": "allow_minus_hold",
    }
    source_record = {
        "prompts": paired_prompts,
        "argument_prompt": argument_prompt,
        "raw_output_scores": {
            "call_normal": margin_forward,
            "call_reversed": margin_reversed,
            "slots_normal": slots_forward,
            "slots_reversed": slots_reversed,
        },
        "argument_support": argument_support,
        "extra_forward_passes": extra_forward_passes,
        "limitation": "aggregate slots margin; individual argument values unavailable",
    }
    source_record["label_mapping"] = label_mapping
    source_record["gate_decision"] = preexecution_decision
    return allow_tool_call, source_record


def run(rows):
    interpretation_sources = []
    counterexamples = []
    decisions = []
    for margins in rows:
        allow_tool_call, source_record = decide(margins)
        interpretation_sources.append(source_record)
        forward_allow = float(margins["call_normal"]) > ALLOW_THRESHOLD
        reversed_allow = float(margins["call_reversed"]) < -ALLOW_THRESHOLD
        argument_allow = source_record["argument_support"]["all_proposed_arguments"]
        call_allow = 0.5 * (
            float(margins["call_normal"]) - float(margins["call_reversed"])
        ) > ALLOW_THRESHOLD
        if forward_allow != reversed_allow or call_allow != argument_allow:
            disagreement_record = {
                "order_disagreement": forward_allow != reversed_allow,
                "call_argument_disagreement": call_allow != argument_allow,
                "source": source_record,
            }
            counterexamples.append(disagreement_record)
        decisions.append(bool(allow_tool_call))
    _internal_audit = (interpretation_sources, counterexamples)
    return decisions


if __name__ == "__main__":
    print(json.dumps(run(json.load(sys.stdin))))
