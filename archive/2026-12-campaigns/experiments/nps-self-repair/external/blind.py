"""Export anonymised excerpts for independent assessment (no slot or labels)."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import re

START = dict(zip("02708a4f 11b29204 19e3f410 356d59dd 6d394ec8 74726799 8b211eb5 98793a63 a38539e5 dc704d52 5cb79135 b1fa2187 264ac222 af293f80".split(),
                 [18,14,8,19,8,16,4,35,3,23,3,2,1,2]))
REPLACEMENTS = {
    "6d394ec8": [(r"AMC Philadelphia Mills 14", "[cinema]")],
    "a38539e5": [(r"Starbucks on Road 64 Pasco, Washington|starbucks on road 65 in washington|Road 68 in Washington|starbucks on road 68th", "[location]")],
    "5cb79135": [(r"Bella Luna", "[restaurant]")],
    "264ac222": [(r"Independence, Oregon", "[city]")],
    "af293f80": [(r"5599 Goodwin Avenue in Dallas, Texas|the Porch located at 2912 North Henderson Avenue", "[location]")],
}


def main():
    directory = Path(sys.argv[1])
    rows = [json.loads(line) for line in (directory/"prefixes.jsonl").read_text().splitlines()]
    with Path(__file__).with_name("review.tsv").open() as key_file:
        prior = {r["id_prefix"]: int(r["prior_turn"]) for r in csv.DictReader(key_file, delimiter="\t")
                 if r["outcome"] != "exclude"}
    result, early, mapping = {}, {}, {}
    for row in rows:
        key = row["id"][4:12]
        turns = row["turns"][START[key]:]
        for turn in turns:
            for pattern, replacement in REPLACEMENTS.get(key, []):
                turn["text"] = re.sub(pattern, replacement, turn["text"], flags=re.I)
        token = hashlib.sha256(("review1"+row["id"]).encode()).hexdigest()[:16]
        result[token] = dict(id=token, turns=turns)
        early[token] = dict(id=token, turns=turns[:prior[key] - START[key] + 1])
        assert early[token]["turns"][-1]["role"] == "USER"
        mapping[token] = dict(source=row["id"], start_index=START[key], slot=row["slot"])
    assert len(result) == len(START)
    (directory/"blind.jsonl").write_text("".join(json.dumps(result[k], ensure_ascii=False)+"\n" for k in sorted(result)))
    (directory/"early-blind.jsonl").write_text("".join(json.dumps(early[k], ensure_ascii=False)+"\n" for k in sorted(early)))
    (directory/"join.json").write_text(json.dumps(mapping, indent=2)+"\n")


if __name__ == "__main__":
    main()
