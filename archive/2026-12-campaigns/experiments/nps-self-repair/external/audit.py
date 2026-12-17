"""Audit a pinned Taskmaster-1 spoken file; export prefixes and judgments separately."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from collections import Counter

DIGEST = "cd3bc4e968487315d412c044d30af2bf0a4b33c3ef8b74c589f1e1fa832bf72f"
CUES = [
    r'changed my mind|change my mind|on second thought|I meant|make that|scratch that',
    r'instead of|change (?:it|that|my|the time) (?:to|from)|actually.{0,10}(?:let.s do|make it)',
    r'stick with|stay with|original (?:time|plan|one|choice|size|order)|keep (?:my|the) (?:original|same)',
    r'no.{0,30}(?:not (?:a |the )?(?:regular|two|three|four|five|iced|hot|medium|large|small)|i said)|(?:two|three|four|five|medium|large|small),? not (?:two|three|four|five|medium|large|small)',
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = args.corpus.read_bytes()
    assert hashlib.sha256(data).hexdigest() == DIGEST
    dialogues = json.loads(data)
    cue = re.compile("|".join(CUES), re.I)
    candidates = {}
    user_turns = hits = 0
    for d in dialogues:
        turns = d["utterances"]
        users = [u for u in turns if u["speaker"] == "USER"]
        user_turns += len(users)
        matches = sum(bool(cue.search(u["text"])) for u in users)
        if matches:
            hits += matches
            prefix = d["conversation_id"][4:12]
            assert prefix not in candidates
            candidates[prefix] = d
    with Path(__file__).with_name("review.tsv").open() as f:
        review = list(csv.DictReader(f, delimiter="\t"))
    assert len({r["id_prefix"] for r in review}) == len(review)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out/"prefixes.jsonl").open("w") as dst:
        for r in review:
            d = candidates[r["id_prefix"]]
            turns = d["utterances"]
            end = int(r["cut"])
            assert [u["index"] for u in turns] == list(range(len(turns)))
            assert turns[end]["speaker"] == "USER"
            if r["outcome"] == "exclude":
                continue
            assert turns[int(r["prior_turn"])]["speaker"] == "USER"
            assert int(r["prior_turn"]) < int(r["other_turn"]) <= end
            assert (r["target"] == r["prior"]) == (r["outcome"] == "retain")
            out = {"id": d["conversation_id"], "slot": r["slot"], "turns": [
                {"role": u["speaker"], "text": u["text"]} for u in turns[:end + 1]]}
            print(json.dumps(out, ensure_ascii=False), file=dst)
    print(json.dumps(dict(dialogues=len(dialogues), user_turns=user_turns, cue_turns=hits,
                          cue_dialogues=len(candidates), reviewed=len(review),
                          decisions=Counter(r["outcome"] for r in review)), indent=2))


if __name__ == "__main__":
    main()
