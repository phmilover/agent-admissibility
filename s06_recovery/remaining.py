"""Find the first unfinished cell of a stopped sequential S06 shard."""
import argparse
import json
from pathlib import Path

from .data import TRAIN, manifest
from .night import InfrastructureError, PROFILE, partition, schedule, task_order, valid_cell


def remaining(out):
    if not any((out / f).exists() for f in ("complete.json", "stopped.json")):
        raise ValueError("Check only a stopped run")
    plan = json.loads((out / "plan.json").read_text())
    tasks, seeds = task_order(manifest(TRAIN)[1]), [101, 102, 103, 104]
    start, stop = plan["start_episode"], plan["stop_episode"]
    expected = partition(tasks, seeds, start, stop)
    if plan["profile"] != PROFILE or plan["schedule_sha256"] != expected["schedule_sha256"]:
        raise ValueError("Wrong profile or schedule")
    first = stop
    for number, (seed, i, domain, tid, arm) in enumerate(schedule(tasks, seeds)[start:stop], start):
        path = out / "cells" / f"s{seed}-t{i:03d}" / f"{arm}_episodes.jsonl"
        if not path.exists() or not path.stat().st_size:
            first = min(first, number)
            continue
        try:
            valid_cell(path, (domain, tid, seed))
        except InfrastructureError:
            first = min(first, number)
            continue
        if first != stop:
            raise ValueError("Non-contiguous results. Inspect manually to avoid duplicates")
    return first, stop


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    a, b = remaining(parser.parse_args().out)
    print(a, b)
