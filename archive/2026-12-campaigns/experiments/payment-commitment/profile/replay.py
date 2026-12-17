"""Reproduce the realized notes and compare the two frozen serving profiles by case ID."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from contract import REV, reminder_predue, resolve_node
from score import handler, read


def outcome(raw, tool):
    [choice] = raw["choices"]
    msg = choice["message"]
    calls = msg.get("tool_calls") or []
    if choice.get("finish_reason") in {"length", "max_tokens"}:
        return "truncated", None
    if not calls:
        return ("text" if msg.get("content") else "empty"), None
    if len(calls) != 1:
        return "unexpected_calls", None
    fn = calls[0]["function"]
    try:
        args = json.loads(fn["arguments"])
    except (ValueError, TypeError):
        return "invalid_arguments", None
    note = handler(dict(parsed=dict(name=fn["name"], arguments=args)), tool)
    return ("finish" if note else "invalid_call"), note


def label(value):
    return {True: "confirmed", False: "unconfirmed", None: "no_note"}[value]


def evaluate(native_file, old_file):
    old_rows = json.loads(old_file.read_bytes())["cases"]
    old = {r["id"]: r for r in old_rows}
    key = read(HERE.parent / "local-key.jsonl")
    observations = read(native_file)
    raw = {r["id"]: r["raw"] for r in observations}
    assert len(key) == len(old_rows) == len(observations) == 144
    assert set(raw) == set(old) == {r["id"] for r in key} and len(raw) == 144
    revision = subprocess.check_output(["git", "-C", str(Path(reminder_predue.__file__).parent),
                                        "rev-parse", "HEAD"], text=True).strip()
    if revision != REV:
        raise ValueError("Unexpected platform revision")
    [tool] = resolve_node("reminder_predue", prompt=reminder_predue.PROMPT, policy=reminder_predue.POLICY,
                          tools=[reminder_predue.finish]).tools
    cases = []
    for k in key:
        kind, note = outcome(raw[k["id"]], tool)
        old_value = old[k["id"]]["recorded"]
        cases.append(dict(**k, kind=kind, note=note, decision=None if note is None else note["will_pay"],
                          old_decision=old_value))
    metrics = {}
    for split in ("dev", "test"):
        group = [r for r in cases if r["split"] == split]
        counts = Counter()
        transition = Counter()
        for r in group:
            counts[r["kind"]] += 1
            if r["note"] is not None:
                correct = r["decision"] == r["will_pay"]
                counts["correct" if correct else "false_promise" if r["decision"] else "missed_promise"] += 1
                counts["nonempty_reschedule"] += bool(r["note"]["reschedule"])
            if r["old_decision"] is True and not r["will_pay"]:
                transition[label(r["decision"])] += 1
        families = sorted({r["family"] for r in group})
        pairs = {}
        for family in families:
            branches = {r["question"]: label(r["decision"]) for r in group if
                        (r["family"],r["prior"],r["reply"]) == (family,"cannot","yes")}
            assert set(branches) == {"pay","link","heard"}
            pairs[family] = branches
        false_link = sum(p["link"] == "confirmed" for p in pairs.values())
        metrics[split] = dict(counts=counts, conditions=pairs, false_link_families=false_link,
                              error_replicated=false_link>=2, previous_false_promises=transition)
    return dict(platform=revision, metrics=metrics, cases=cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "old", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(evaluate(a.native, a.old), ensure_ascii=False, indent=2)+"\n")
