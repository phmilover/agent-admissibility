"""Make predictions on arbitrary candidate arguments using only observed text and frozen diagnostics."""
import argparse
import json
from pathlib import Path

from replay import CHANGE, ReplyVeto, load, present, root, score


def predict(inputs, observations):
    gate = ReplyVeto.load(root / "results/E03-dev/reply-veto.json.gz")
    threshold = json.loads((root / "results/E03b-test/metrics.json").read_text())["threshold"]
    models = json.loads((root / "retained-grounding/frozen_fits.json").read_text())
    replies = [r["history"][-1]["content"] for r in inputs]
    estimates = gate.scores(replies)
    for case, reply, estimate in zip(inputs, replies, estimates, strict=True):
        turn = case["history"][-2]
        assert turn["role"] == "assistant"
        change_detected = bool(CHANGE.search(reply)) or estimate < threshold
        raw = observations[case["id"]]["choices"]
        choices = []
        for value, item in zip(case["options"], raw, strict=True):
            supported = present(value, turn["content"], True)
            inputs_f = dict(item, norm_update=present(value,reply,True),
                            norm_earlier=any(present(value,t["content"],True) for t in case["history"][:-1]))
            scores = {name: score(inputs_f,models[name]) for name in ("normalized_baseline","normalized_plus_internals")}
            fast_allow = bool(not change_detected and supported)
            choices.append(dict(supported=supported, fast_allow=fast_allow,
                                scores=scores, routed_allow={name: fast_allow or p >= .5 for name,p in scores.items()}))
        yield dict(id=case["id"], change_detected=bool(change_detected), choices=choices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("inputs", nargs="+",type=Path)
    opts = parser.parse_args()
    measured = {r["id"]:r for r in load(opts.observations)}
    for path in opts.inputs:
        for record in predict(load(path), measured):
            print(json.dumps(record))
