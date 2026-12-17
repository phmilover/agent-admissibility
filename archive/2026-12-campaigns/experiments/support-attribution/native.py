"""Run paired public decisions for synthetic support cases through the existing adapter."""
import argparse
import asyncio
import json
from pathlib import Path
import sys
import tempfile

from contract import SYSTEM, TOOL

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backend-transfer" / "harness"))
import paired


def with_scenario(source, destination):
    cases = []
    for line in source.read_text().splitlines():
        case = json.loads(line)
        if set(case) != {"id", "messages"} or any(set(m) != {"role", "content"} for m in case["messages"]):
            raise ValueError("expected only synthetic id and dialogue")
        cases.append(dict(**case, scenario="support"))
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("empty or duplicate support cohort")
    destination.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--url", default="http://127.0.0.1:18084/v1")
    p.add_argument("--model", default="qwen3.8-27b")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--budget", type=int, default=100)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    paired.SCENARIOS = {"support": (SYSTEM, TOOL)}
    with tempfile.TemporaryDirectory() as temp:
        prepared = Path(temp) / "native.jsonl"
        with_scenario(args.cases, prepared)
        args.cases = prepared
        sys.exit(asyncio.run(paired.run(args)))
