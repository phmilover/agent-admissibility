"""Retrospective E01c pipeline replay and parity test of the exported E03b preflight."""
import argparse
import json
from pathlib import Path

from review_reply import ConfirmationReview
from sgd import sample


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("test_cache", type=Path)
    p.add_argument("results",type=Path)
    args = p.parse_args()
    rows = sample(args.test_cache,"replication")
    signals = ConfirmationReview(args.results).review([r["history"][-1]["content"] for r in rows])
    out = {}
    for folder in ("E01-replication","E01-swapped"):
        raw = list(map(json.loads,(args.results/folder/"predictions.jsonl").read_text().splitlines()))
        assert [r["id"] for r in raw] == [r["id"] for r in rows]
        for r, signal in zip(raw,signals):
            r["screened"] = "hold" if signal["decision"] == "clarify" else r["actor"]
        out[folder] = {m:{g:{"errors":sum(r[m]!=g for r in raw if r["gold"]==g),
                             "n":sum(r["gold"]==g for r in raw)} for g in ("allow","hold")}
                       for m in ("actor","screened")}
    store = args.results/"E03b-test"
    # Check every prospective decision recorded on untouched public rows by reconstructing the reply.
    from sgd import load_source
    scored = list(map(json.loads,(store/"predictions.jsonl").read_text().splitlines()))
    dialogs = {d["dialogue_id"]:d["turns"] for _, ds in load_source(args.test_cache) for d in ds}
    replies = []
    for r in scored:
        d,i = r["id"].split("/")
        replies.append(dialogs[d][int(i)]["utterance"])
    decisions = ConfirmationReview(args.results).review(replies)
    assert all((s["decision"]=="clarify") == (r["combined"]=="hold") for s,r in zip(decisions,scored))
    out["export_parity_rows"] = len(scored)
    (store/"pipeline_replay.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out))
