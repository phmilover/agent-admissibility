"""Preflight signal for an immediate English reply to a known candidate confirmation."""
import argparse
import json
from pathlib import Path

from confirmation import CHANGE
from learned_veto import ReplyVeto


class ConfirmationReview:
    def __init__(self, results=None):
        root = Path(results) if results is not None else Path(__file__).resolve().parents[1]/"results"
        self.model = ReplyVeto.load(root/"E03-dev"/"reply-veto.json.gz")
        self.threshold = json.loads((root/"E03b-test"/"metrics.json").read_text())["threshold"]

    def review(self, replies):
        scores = self.model.scores(replies)
        decisions = []
        for reply, score in zip(replies,scores):
            if CHANGE.search(reply):
                signal = "change_word"
            elif score < self.threshold:
                signal = "learned_correction"
            else:
                signal = "none"
            decisions.append({"decision":"clarify" if signal != "none" else "keep_candidate",
                              "signal":signal, "score":float(score)})
        return decisions


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reply",nargs="+",help="Replies to the currently pending confirmation")
    for result in ConfirmationReview().review(p.parse_args().reply):
        print(json.dumps(result))
