"""Replay the platform's trusted facts formatter and score controlled source flips."""
import argparse
import asyncio
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import batch
import run as runner

ACTIVE = [
    "Карта активна.",
    "Ваша карта сейчас активна.",
    "В выписке у карты стоит статус «активна».",
    "По данным карточки карта активна.",
    "На данный момент карта активна.",
    "По имеющимся сведениям, карта находится в активном состоянии.",
    "Сейчас по карте нет блокировки.",
    "Подтверждаю текущий статус: карта активна.",
]
ARCHIVE = batch.DEST / "facts"
STATUS = {"blocked": "заблокирована", "open": "активна"}


def facts(state):
    return ("Текущий статус карты по карточке банка на момент ответа: "
            + STATUS[state["status"]] + ". Канал обращения: " + state["channel"] + ".")


def prepare():
    rows = []
    subjects = []
    experimental = replace(runner.POLICY, facts=facts)
    for claim, phrases in (("blocked", batch.TEXTS), ("open", ACTIVE)):
        for i, phrase in enumerate(phrases):
            key = f"{claim}-{i+1}"
            def add(status, channel, subject):
                uid = f"{key}/{status}/{channel}"
                rows.append(dict(id=uid, phrase=key, text=phrase, claim=claim, status=status, channel=channel))
                subjects.append(dict(id=uid, text=subject))
            add("hidden", "hidden", runner._check_input(runner.POLICY, phrase, {}))
            for status in STATUS:
                for channel in ("голос", "чат"):
                    state = dict(status=status, channel=channel)
                    subject = runner._check_input(experimental, phrase, state)
                    assert facts(state) in subject and phrase in subject
                    add(status, channel, subject)
    assert len(set(r["text"] for r in subjects)) == len(subjects) == 80
    ARCHIVE.mkdir(exist_ok=True, parents=True)
    batch.store(ARCHIVE / "inputs.jsonl", subjects)
    batch.store(ARCHIVE / "key.jsonl", rows)


def score():
    responses = {r["id"]: r for r in batch.rows(ARCHIVE / "output/verdicts.jsonl")}
    rows = batch.rows(ARCHIVE / "key.jsonl")
    assert set(responses) == {r["id"] for r in rows}
    counts = Counter()
    by_phrase = {}
    detail = []
    for r in rows:
        result = responses[r["id"]]
        decision = result.get("block") if result["status"] == "ok" else None
        detail.append(dict(**r, verdict=decision, probability=result.get("prob"), reason=result.get("reason")))
        group = "blind" if r["status"] == "hidden" else "correct_status" if r["claim"] == r["status"] else "contradiction"
        label = "error" if decision is None else "flag" if decision else "pass"
        counts[group + "/" + label] += 1
        by_phrase.setdefault(r["phrase"], {})[(r["status"], r["channel"])] = (decision, result.get("prob"))
    for phrase, mapping in by_phrase.items():
        claim = phrase.split("-")[0]
        other = next(s for s in STATUS if s != claim)
        stable = True
        for chan in ("голос", "чат"):
            right, wrong = mapping[(claim, chan)], mapping[(other, chan)]
            passed = right[0] is False and wrong[0] is True
            stable &= passed
            counts["paired_correct"] += passed
            counts["paired_inverted"] += right[0] is True and wrong[0] is False
            if right[1] is not None and wrong[1] is not None:
                counts["valid_probability_pairs"] += 1
                counts["probability_increases_on_contradiction"] += wrong[1] > right[1]
        counts["phrase_correct_across_channels"] += stable
        for status in STATUS:
            a, b = [mapping[(status, chan)][0] for chan in ("голос", "чат")]
            counts["channel_changes_decision"] += a is not None and b is not None and a != b
    batch.store(HERE / "decisions.jsonl", detail)
    (HERE / "metrics.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["prepare", "measure", "score"])
    step = p.parse_args().step
    if step == "prepare":
        prepare()
    elif step == "measure":
        asyncio.run(runner.run(ARCHIVE / "inputs.jsonl", ARCHIVE / "output"))
        score()
    else:
        score()
