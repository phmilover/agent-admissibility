"""Replay the platform's real checkpoint correction against a local in-memory thread."""
import argparse
import ast
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REVISION = "21e6de6be58c4aac9f5a2f6143f48958325c90df"


def initialize_platform(platform):
    revision = subprocess.check_output(["git", "-C", platform, "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Expected {REVISION}, found {revision}")
    transport = platform / "transport"
    # Use only the committed, synthetic settings from the platform's tests.
    assignments = ast.parse((transport / "tests/conftest.py").read_text()).body
    settings = next(n.value for n in assignments if isinstance(n, ast.Assign)
                    and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "_TEST_ENV")
    os.environ.update(ast.literal_eval(settings))
    sys.path[:0] = [str(transport / "tests"), str(transport / "src"), str(platform / "campaigns/src")]


async def replay():
    from test_interrupt_sync import Client, _state
    import agent_client

    totals = Counter()
    for line in (HERE / "fixtures/plans.jsonl").read_text().splitlines():
        case = json.loads(line)
        planned, spoken = case["planned_text"], case["heard_text"]
        message = {"type": "ai", "id": case["id"], "content": planned}
        client = Client([_state(message)])
        with patch.object(agent_client, "_client", client):
            result = await agent_client.correct_interrupted_turn("local-thread", spoken, poll_delay=0)
        if not result:
            raise ValueError(f"Correction failed for {case['id']}")
        expected = [] if spoken == planned else [
            ("local-thread", {"messages": [{"role": "ai", "content": spoken, "id": case["id"]}]})
        ]
        if client.threads.updates != expected:
            raise ValueError(f"Unexpected checkpoint update for {case['id']}")
        totals["rewritten_to_prefix" if expected else "already_complete"] += 1
    print(json.dumps(dict(totals), sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", type=Path)
    initialize_platform(parser.parse_args().platform.resolve())
    asyncio.run(replay())
