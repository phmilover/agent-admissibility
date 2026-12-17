"""Score E01c under both answer codings and compare the lexical veto alone."""
import argparse
import json
from pathlib import Path

import numpy as np

from confirmation import CHANGE, consensus_veto
from score import compare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    source = list(map(json.loads, args.data.read_text().splitlines()))
    for split in ("E01-replication", "E01-swapped"):
        directory = args.results/split
        rows = list(map(json.loads, (directory/"predictions.jsonl").read_text().splitlines()))
        assert [r["id"] for r in rows] == [r["id"] for r in source]
        for r, original in zip(rows, source):
            reply = original["history"][-1]["content"]
            r["consensus"] = consensus_veto(r["actor"], reply, lambda: r["local_act"])
            r["change_words"] = "hold" if CHANGE.search(reply) else r["actor"]
        rng = np.random.default_rng(7241)
        services = sorted({r["service"] for r in rows})
        indices = {}
        for label in ("allow", "hold"):
            samples = []
            for service in services:
                ids = [i for i, r in enumerate(rows) if r["service"] == service and r["gold"] == label]
                samples.append(rng.choice(ids, (10000, len(ids))))
            indices[label] = np.concatenate(samples, axis=1)
        methods = ("actor", "guard", "local_act", "checklist", "change_words", "consensus")
        metrics = {m: compare(rows, m, "actor", indices) for m in methods}
        output = {"vs_actor": metrics, "vs_change_words": compare(rows, "consensus", "change_words", indices),
                  "consensus_counts_by_service": {s: {k: sum(r["consensus"] != k for r in rows
                        if r["service"] == s and r["gold"] == k) for k in ("allow", "hold")} for s in services},
                  "needing_local_call": sum(r["actor"] == "allow" and r["checklist"] == "hold" for r in rows)}
        (directory/"metrics.json").write_text(json.dumps(output, indent=2)+"\n")
        (directory/"scored.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        for m in methods:
            c = metrics[m]
            print(split, m, "false allow", c["FPR"]["errors"], "false hold", c["FRR"]["errors"],
                  "added hold U95", round(c["FRR"]["new_upper95"],4))


if __name__ == "__main__":
    main()
