"""Export text-only turns for an independent reviewer, without scores, splits or gold."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", type=Path)
    parser.add_argument("generated", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cases = {r["id"]: r["messages"] for line in args.cases.read_text().splitlines() if (r := json.loads(line))}
    with args.out.open("x") as out:
        for line in args.generated.read_text().splitlines():
            r = json.loads(line)
            if r["parsed"]["kind"] in {"empty", "text"}:
                row = {"id":r["id"], "history":cases[r["id"]], "assistant_reply":r["parsed"].get("content", "")}
                out.write(json.dumps(row,ensure_ascii=False)+"\n")


if __name__ == "__main__":
    main()
