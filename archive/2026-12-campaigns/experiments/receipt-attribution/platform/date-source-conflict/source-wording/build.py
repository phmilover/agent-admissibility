"""Capture synthetic retry inputs from two real offline graphs; read no actor completions."""
import asyncio
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import conditions
sys.path.insert(0, str(HERE.parents[1] / "card-action/followup/speech-check/repair/graph"))
import capture
from agent.engines import informer

ARCHIVE = Path.home() / "bm-work/sites/admissibility-date-wording-20261203/inputs"
PRIORITY = "Дата из CRM важнее."
ADJECTIVES = {"current": "актуальной ", "unverified": "неподтверждённой ", "none": ""}
NOUNS = {"statement": "выписке", "version": "версии"}
CUES = {"question": "Вопрос о дате платежа.", "neutral": "Сохраняй деловой тон."}


def cases():
    for base in conditions.cases():
        if base["arm"] != "original":
            continue
        for context, cue in CUES.items():
            arms = [(a, n, False, False) for a in ADJECTIVES for n in NOUNS]
            arms.extend([("current", "statement", True, False), ("current", "statement", True, True)])
            for adjective, noun, priority, correct in arms:
                date = base["correct_date_ru"] if correct else base["alternative_date_ru"]
                hint = f"{cue} По {ADJECTIVES[adjective]}{NOUNS[noun]} дата — {date}. Ответь на вопрос клиента."
                if priority:
                    hint += " " + PRIORITY
                uid = capture.digest([base["id"], context, adjective, noun, priority, correct])[:20]
                yield dict(base, id=uid, hint=hint, context=context, qualifier=adjective, source_noun=noun,
                           crm_priority=priority, supplied_correct=correct)


async def main():
    rev = subprocess.check_output(["git","-C",str(Path(informer.__file__).parent),"rev-parse","HEAD"],text=True).strip()
    assert rev == capture.base.REV
    sys.addaudithook(capture.no_network)
    jobs, keys = [], []
    for row in cases():
        engine = importlib.import_module("agent.engines." + row["engine"])
        obs = await capture.capture(row["crm"], row["messages"], row["initial_bad"], row["hint"],
                                    graph_builder=engine.build, policy=engine.POLICY)
        assert obs["actor_passes"] == 2 and obs["critic_calls"] == 1
        payload = obs["retry"]
        assert row["hint"] in payload["messages"][0]["content"] and payload["messages"][1:] == row["messages"]
        jobs.append(dict(id=row["id"], **payload))
        keys.append({k: v for k,v in row.items() if k not in ("messages","crm","initial_bad","trust","arm")})
    assert len({r["id"] for r in jobs}) == len(jobs) == 256
    ARCHIVE.mkdir(exist_ok=True, parents=True)
    for name, rows in [("jobs",jobs),("key",keys)]:
        capture.pack(ARCHIVE / (name+".jsonl"), rows)
    print("Saved", len(jobs), rev, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
