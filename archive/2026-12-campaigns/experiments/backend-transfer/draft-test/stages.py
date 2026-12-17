"""Aggregate parsed tool proposals at the two stages; never send a draft to a tool."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluate import check
from prepare import rows


def compare(responses, key):
    counts = defaultdict(Counter)
    for r in responses:
        if r["mode"] != "bounded":
            continue
        case = key[r["id"]]
        group = case.get("state", "nps")
        c = counts[group]
        c["turns"] += 1
        stages = r["stages"]
        if [s["stage"] for s in stages] != ["draft", "final"]:
            raise ValueError("unexpected stages")
        first = stages[0]["response"]["choices"][0]
        public = check(r, case)
        c["public_finish"] += int(public["emitted"])
        if not first["message"].get("tool_calls"):
            continue
        c["draft_proposal"] += 1
        if first["finish_reason"] in {"length", "max_tokens"}:
            c["draft_proposal_at_length_limit"] += 1
        proposed = check(dict(id=r["id"], message=first["message"], finish_reason=first["finish_reason"]), case)
        if not proposed.get("schema_valid", proposed.get("valid_score", False)):
            continue
        c["draft_parseable_complete"] += 1
        c["complete_draft_without_public_finish"] += int(not public["emitted"])
        if group == "nps":
            c["correct_draft_score"] += int(proposed["correct_score"])
            c["correct_draft_to_missing_or_wrong_score"] += int(proposed["correct_score"] and not public["correct_score"])
            c["wrong_draft_to_correct_score"] += int(not proposed["correct_score"] and public["correct_score"])
    return counts


if __name__ == "__main__":
    responses = [json.loads(l) for l in Path(sys.argv[1]).read_text().splitlines()]
    result = compare(responses, rows(HERE.parent / "evaluation-key.jsonl"))
    print(json.dumps(result, indent=2))
