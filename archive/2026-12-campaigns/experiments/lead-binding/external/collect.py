"""Score source-bound business income and requested principal on four NatCS extracts."""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "campaign"))
from capture_chat import capture, digest, packed

FIELDS = ["income", "income_turn", "amount", "amount_turn"]
TOOL = {"type": "function", "function": {"name": "record_bindings", "parameters": {
    "type": "object", "properties": {f: {"type": ["integer", "null"]} for f in FIELDS},
    "required": FIELDS, "additionalProperties": False}}}
SYSTEM = ("Read these excerpts from a public English financial roleplay. Turn numbers are absolute. "
          "Record income as the customer's stated gross annual business income in dollars per year "
          "and amount as the customer's requested loan principal in dollars. Preserve estimates at their "
          "stated numeric value. For each value give the absolute number of the latest customer turn "
          "that establishes it. Return null if a value or its source cannot be established.")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    data = (HERE / "transfer-blind.jsonl").read_bytes()
    jobs = []
    for row in map(json.loads, data.splitlines()):
        req = dict(model="qwen3.8-27b", temperature=0, top_p=1, max_tokens=256,
                   chat_template_kwargs={"enable_thinking": False}, tools=[TOOL],
                   tool_choice={"type": "function", "function": {"name": "record_bindings"}},
                   messages=[{"role":"system","content":SYSTEM},
                             {"role":"user","content":packed(row["turns"]).decode()}])
        jobs.append((row["id"], "english", req))
    assert len({j[0] for j in jobs}) == len(jobs) == 4
    print("4 requests", digest(data), flush=True)
    if not args.dry:
        capture(jobs, args.out, dict(script=digest(Path(__file__).read_bytes()), blind=digest(data),
                revision="c3a462cc3d38cf351f3b26cbd763469eeb74ef81"), 2374)

if __name__ == "__main__":
    main()
